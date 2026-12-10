"""Bilingual (English + Chinese) composable voice commands & spoken punctuation.

Safety principle:
- Editing, navigation, and key-press actions — including multi-step command chains
  such as "全選、複製、再貼上" or "select all, copy, then paste" — ONLY fire when
  EVERY clause in the utterance resolves to a known command. Any non-command word
  causes the entire utterance to be transcribed literally as normal text.
- Spoken punctuation (comma, question mark, 逗号/逗號, 句号/句號, new line, 换行/換行, etc.)
  works both standalone and inline inside dictated sentences.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceAction:
    kind: str  # "key" | "delete_last" | "clear_all" | "copy_all" | "delete_line" | "paste_last" | "cancel_dictation" | "stop_dictation"
    label: str
    key: str = ""
    ctrl: bool = False
    shift: bool = False
    repeat: int = 1


# Normalize utterances by stripping surrounding whitespace & sentence punctuation
_STRIP_PUNCT_RE = re.compile(r"^[\s\.,!?;:，。！？；：、\"'“”‘’「」]+|[\s\.,!?;:，。！？；：、\"'“”‘’「」]+$")

# Polite leading prefixes allowed ONLY when the entire remainder is valid command(s)
_POLITE_PREFIX_RE = re.compile(r"^(?:(?:please|can you|could you)\s+|(?:幫我|帮我|請幫我|请帮我|請|请)\s*)")

# Connectors used to split multi-step command chains (e.g. "全選、複製、再貼上" / "select all and copy then paste")
# Bare 再 must not split the standalone paste-last commands 再贴一次 / 再貼一次 (the negative lookahead).
_CHAIN_SPLIT_RE = re.compile(
    r"\s*(?:[、，,;；]+|\band\s+then\b|\bthen\b|\band\b|然後再|然后再|接著再|接着再|之後再|之后再|然後|然后|接著|接着|之後|之后|最後|最后|再(?!贴一次|貼一次)|並|并)\s*"
)

MAX_CHAIN_STEPS = 8

_NUMBER_WORDS: dict[str, int] = {
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

STANDALONE_COMMANDS: dict[str, VoiceAction] = {
    # Enter / Submit
    "enter": VoiceAction("key", "↵ Enter", key="enter"),
    "press enter": VoiceAction("key", "↵ Enter", key="enter"),
    "hit enter": VoiceAction("key", "↵ Enter", key="enter"),
    "send message": VoiceAction("key", "↵ Enter", key="enter"),
    "send it": VoiceAction("key", "↵ Enter", key="enter"),
    "submit": VoiceAction("key", "↵ Enter", key="enter"),
    "回车": VoiceAction("key", "↵ 回车", key="enter"),
    "按回车": VoiceAction("key", "↵ 回车", key="enter"),
    "发送": VoiceAction("key", "↵ 发送", key="enter"),
    "发出去": VoiceAction("key", "↵ 发送", key="enter"),
    "发送消息": VoiceAction("key", "↵ 发送", key="enter"),
    "确认发送": VoiceAction("key", "↵ 发送", key="enter"),
    "传送": VoiceAction("key", "↵ 传送", key="enter"),
    "传出去": VoiceAction("key", "↵ 传送", key="enter"),
    "送出": VoiceAction("key", "↵ 送出", key="enter"),
    "送出去": VoiceAction("key", "↵ 送出", key="enter"),
    "送出讯息": VoiceAction("key", "↵ 送出", key="enter"),
    "传送讯息": VoiceAction("key", "↵ 传送", key="enter"),
    "确认送出": VoiceAction("key", "↵ 送出", key="enter"),
    "回車": VoiceAction("key", "↵ 回車", key="enter"),
    "按回車": VoiceAction("key", "↵ 回車", key="enter"),
    "發送": VoiceAction("key", "↵ 發送", key="enter"),
    "發出去": VoiceAction("key", "↵ 發送", key="enter"),
    "傳送": VoiceAction("key", "↵ 傳送", key="enter"),
    "傳出去": VoiceAction("key", "↵ 傳送", key="enter"),
    "送出訊息": VoiceAction("key", "↵ 送出", key="enter"),
    "傳送訊息": VoiceAction("key", "↵ 傳送", key="enter"),
    "確認送出": VoiceAction("key", "↵ 送出", key="enter"),
    # Space
    "space": VoiceAction("key", "␣ Space", key="space"),
    "spacebar": VoiceAction("key", "␣ Space", key="space"),
    "space bar": VoiceAction("key", "␣ Space", key="space"),
    "press space": VoiceAction("key", "␣ Space", key="space"),
    "hit space": VoiceAction("key", "␣ Space", key="space"),
    "空格": VoiceAction("key", "␣ 空格", key="space"),
    "按空格": VoiceAction("key", "␣ 空格", key="space"),
    "空白键": VoiceAction("key", "␣ 空格", key="space"),
    "按空白键": VoiceAction("key", "␣ 空格", key="space"),
    "空白鍵": VoiceAction("key", "␣ 空白鍵", key="space"),
    "按空白鍵": VoiceAction("key", "␣ 空白鍵", key="space"),
    # Backspace / Delete char
    "backspace": VoiceAction("key", "⌫ Backspace", key="backspace"),
    "press backspace": VoiceAction("key", "⌫ Backspace", key="backspace"),
    "delete character": VoiceAction("key", "⌫ Backspace", key="backspace"),
    "delete last character": VoiceAction("key", "⌫ Backspace", key="backspace"),
    "delete": VoiceAction("key", "⌫ Delete", key="backspace"),
    "delete it": VoiceAction("key", "⌫ Delete", key="backspace"),
    "退格": VoiceAction("key", "⌫ 退格", key="backspace"),
    "退一下": VoiceAction("key", "⌫ 退格", key="backspace"),
    "回删": VoiceAction("key", "⌫ 退格", key="backspace"),
    "回刪": VoiceAction("key", "⌫ 退格", key="backspace"),
    "删掉": VoiceAction("key", "⌫ 删除", key="backspace"),
    "删除": VoiceAction("key", "⌫ 删除", key="backspace"),
    "删一下": VoiceAction("key", "⌫ 删除", key="backspace"),
    "删一个字": VoiceAction("key", "⌫ 退格", key="backspace"),
    "删除一个字": VoiceAction("key", "⌫ 退格", key="backspace"),
    "删掉一个字": VoiceAction("key", "⌫ 退格", key="backspace"),
    "刪掉": VoiceAction("key", "⌫ 刪除", key="backspace"),
    "刪除": VoiceAction("key", "⌫ 刪除", key="backspace"),
    "刪一下": VoiceAction("key", "⌫ 刪除", key="backspace"),
    "刪一個字": VoiceAction("key", "⌫ 退格", key="backspace"),
    "刪除一個字": VoiceAction("key", "⌫ 退格", key="backspace"),
    "刪掉一個字": VoiceAction("key", "⌫ 退格", key="backspace"),
    # Delete word
    "delete word": VoiceAction("key", "⌫ Delete word", key="backspace", ctrl=True),
    "delete last word": VoiceAction("key", "⌫ Delete word", key="backspace", ctrl=True),
    "delete previous word": VoiceAction("key", "⌫ Delete word", key="backspace", ctrl=True),
    "删词": VoiceAction("key", "⌫ 删词", key="backspace", ctrl=True),
    "删掉上一个词": VoiceAction("key", "⌫ 删词", key="backspace", ctrl=True),
    "删除上一个词": VoiceAction("key", "⌫ 删词", key="backspace", ctrl=True),
    "刪詞": VoiceAction("key", "⌫ 刪詞", key="backspace", ctrl=True),
    "刪掉上一個詞": VoiceAction("key", "⌫ 刪詞", key="backspace", ctrl=True),
    "刪除上一個詞": VoiceAction("key", "⌫ 刪詞", key="backspace", ctrl=True),
    # Delete line
    "delete line": VoiceAction("delete_line", "⌫ Deleted line"),
    "delete this line": VoiceAction("delete_line", "⌫ Deleted line"),
    "clear line": VoiceAction("delete_line", "⌫ Deleted line"),
    "删掉这一行": VoiceAction("delete_line", "⌫ 删除该行"),
    "删除这一行": VoiceAction("delete_line", "⌫ 删除该行"),
    "删掉这行": VoiceAction("delete_line", "⌫ 删除该行"),
    "整行删掉": VoiceAction("delete_line", "⌫ 删除该行"),
    "这行不要": VoiceAction("delete_line", "⌫ 删除该行"),
    "刪掉這一行": VoiceAction("delete_line", "⌫ 刪除該行"),
    "刪除這一行": VoiceAction("delete_line", "⌫ 刪除該行"),
    "刪掉這行": VoiceAction("delete_line", "⌫ 刪除該行"),
    "整行刪掉": VoiceAction("delete_line", "⌫ 刪除該行"),
    "這行不要": VoiceAction("delete_line", "⌫ 刪除該行"),
    # Delete last dictated phrase ("Scratch that" / "Delete that")
    "delete that": VoiceAction("delete_last", "⌫ Deleted last phrase"),
    "scratch that": VoiceAction("delete_last", "⌫ Scratched last phrase"),
    "erase that": VoiceAction("delete_last", "⌫ Deleted last phrase"),
    "forget that": VoiceAction("delete_last", "⌫ Deleted last phrase"),
    "rub that out": VoiceAction("delete_last", "⌫ Deleted last phrase"),
    "delete last sentence": VoiceAction("delete_last", "⌫ Deleted last phrase"),
    "删掉刚才那句": VoiceAction("delete_last", "⌫ 删除上一句"),
    "刚才那句删掉": VoiceAction("delete_last", "⌫ 删除上一句"),
    "刚刚那句删掉": VoiceAction("delete_last", "⌫ 删除上一句"),
    "刚才讲错了": VoiceAction("delete_last", "⌫ 删除上一句"),
    "刚刚讲错了": VoiceAction("delete_last", "⌫ 删除上一句"),
    "讲错了重来": VoiceAction("delete_last", "⌫ 删除上一句"),
    "说错了重来": VoiceAction("delete_last", "⌫ 删除上一句"),
    "不对重来": VoiceAction("delete_last", "⌫ 删除上一句"),
    "删除上一句": VoiceAction("delete_last", "⌫ 删除上一句"),
    "删掉上一句": VoiceAction("delete_last", "⌫ 删除上一句"),
    "删掉那句": VoiceAction("delete_last", "⌫ 删除上一句"),
    "那句不要": VoiceAction("delete_last", "⌫ 删除上一句"),
    "那句不要了": VoiceAction("delete_last", "⌫ 删除上一句"),
    "这句不要": VoiceAction("delete_last", "⌫ 删除上一句"),
    "这句不要了": VoiceAction("delete_last", "⌫ 删除上一句"),
    "重讲": VoiceAction("delete_last", "⌫ 重讲上一句"),
    "重说": VoiceAction("delete_last", "⌫ 重说上一句"),
    "重来一遍": VoiceAction("delete_last", "⌫ 重来上一句"),
    "刪掉剛才那句": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "刪掉剛纔那句": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "剛才那句刪掉": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "剛剛那句刪掉": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "剛才講錯了": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "剛剛講錯了": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "講錯了重來": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "說錯了重來": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "不對重來": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "刪除上一句": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "刪掉上一句": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "刪掉那句": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "這句不要": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "這句不要了": VoiceAction("delete_last", "⌫ 刪除上一句"),
    "重講": VoiceAction("delete_last", "⌫ 重講上一句"),
    "重說": VoiceAction("delete_last", "⌫ 重說上一句"),
    "重來一遍": VoiceAction("delete_last", "⌫ 重來上一句"),
    # Re-paste last dictated transcript from history ring buffer
    "paste last": VoiceAction("paste_last", "↻ Re-pasted last"),
    "repaste": VoiceAction("paste_last", "↻ Re-pasted last"),
    "re-paste": VoiceAction("paste_last", "↻ Re-pasted last"),
    "paste again": VoiceAction("paste_last", "↻ Re-pasted last"),
    "paste last sentence": VoiceAction("paste_last", "↻ Re-pasted last"),
    "重贴": VoiceAction("paste_last", "↻ 重贴上一句"),
    "重贴上一句": VoiceAction("paste_last", "↻ 重贴上一句"),
    "再贴一次": VoiceAction("paste_last", "↻ 重贴上一句"),
    "贴上刚才那句": VoiceAction("paste_last", "↻ 重贴上一句"),
    "重貼": VoiceAction("paste_last", "↻ 重貼上一句"),
    "重貼上一句": VoiceAction("paste_last", "↻ 重貼上一句"),
    "再貼一次": VoiceAction("paste_last", "↻ 重貼上一句"),
    "貼上剛才那句": VoiceAction("paste_last", "↻ 重貼上一句"),
    # Undo / Redo
    "undo": VoiceAction("key", "↩ Undo", key="z", ctrl=True),
    "undo that": VoiceAction("key", "↩ Undo", key="z", ctrl=True),
    "undo last": VoiceAction("key", "↩ Undo", key="z", ctrl=True),
    "control z": VoiceAction("key", "↩ Undo", key="z", ctrl=True),
    "ctrl z": VoiceAction("key", "↩ Undo", key="z", ctrl=True),
    "撤销": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "撤销上一步": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "撤回去": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "还原": VoiceAction("key", "↩ 还原", key="z", ctrl=True),
    "还原一下": VoiceAction("key", "↩ 还原", key="z", ctrl=True),
    "退回一步": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "退回上一步": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "回到上一步": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "返回上一步": VoiceAction("key", "↩ 撤销", key="z", ctrl=True),
    "复原": VoiceAction("key", "↩ 复原", key="z", ctrl=True),
    "复原一下": VoiceAction("key", "↩ 复原", key="z", ctrl=True),
    "复原上一步": VoiceAction("key", "↩ 复原", key="z", ctrl=True),
    "撤銷": VoiceAction("key", "↩ 撤銷", key="z", ctrl=True),
    "撤銷上一步": VoiceAction("key", "↩ 撤銷", key="z", ctrl=True),
    "還原": VoiceAction("key", "↩ 還原", key="z", ctrl=True),
    "還原一下": VoiceAction("key", "↩ 還原", key="z", ctrl=True),
    "復原": VoiceAction("key", "↩ 復原", key="z", ctrl=True),
    "復原一下": VoiceAction("key", "↩ 復原", key="z", ctrl=True),
    "復原上一步": VoiceAction("key", "↩ 復原", key="z", ctrl=True),
    "redo": VoiceAction("key", "↪ Redo", key="z", ctrl=True, shift=True),
    "redo that": VoiceAction("key", "↪ Redo", key="z", ctrl=True, shift=True),
    "重做": VoiceAction("key", "↪ 重做", key="z", ctrl=True, shift=True),
    # Clipboard & File actions
    "copy": VoiceAction("key", "⧉ Copy", key="c", ctrl=True),
    "copy that": VoiceAction("key", "⧉ Copy", key="c", ctrl=True),
    "copy it": VoiceAction("key", "⧉ Copy", key="c", ctrl=True),
    "control c": VoiceAction("key", "⧉ Copy", key="c", ctrl=True),
    "ctrl c": VoiceAction("key", "⧉ Copy", key="c", ctrl=True),
    "复制": VoiceAction("key", "⧉ 复制", key="c", ctrl=True),
    "复制一下": VoiceAction("key", "⧉ 复制", key="c", ctrl=True),
    "复制起来": VoiceAction("key", "⧉ 复制", key="c", ctrl=True),
    "拷贝": VoiceAction("key", "⧉ 拷贝", key="c", ctrl=True),
    "複製": VoiceAction("key", "⧉ 複製", key="c", ctrl=True),
    "複製一下": VoiceAction("key", "⧉ 複製", key="c", ctrl=True),
    "複製起來": VoiceAction("key", "⧉ 複製", key="c", ctrl=True),
    "拷貝": VoiceAction("key", "⧉ 拷貝", key="c", ctrl=True),
    "copy all": VoiceAction("copy_all", "⧉ Copied all"),
    "全部复制": VoiceAction("copy_all", "⧉ 全部复制"),
    "全部複製": VoiceAction("copy_all", "⧉ 全部複製"),
    "cut": VoiceAction("key", "✂ Cut", key="x", ctrl=True),
    "cut that": VoiceAction("key", "✂ Cut", key="x", ctrl=True),
    "cut it": VoiceAction("key", "✂ Cut", key="x", ctrl=True),
    "control x": VoiceAction("key", "✂ Cut", key="x", ctrl=True),
    "ctrl x": VoiceAction("key", "✂ Cut", key="x", ctrl=True),
    "剪切": VoiceAction("key", "✂ 剪切", key="x", ctrl=True),
    "剪下来": VoiceAction("key", "✂ 剪切", key="x", ctrl=True),
    "剪下": VoiceAction("key", "✂ 剪下", key="x", ctrl=True),
    "剪下來": VoiceAction("key", "✂ 剪下", key="x", ctrl=True),
    "paste": VoiceAction("key", "📋 Paste", key="v", ctrl=True),
    "paste that": VoiceAction("key", "📋 Paste", key="v", ctrl=True),
    "paste it": VoiceAction("key", "📋 Paste", key="v", ctrl=True),
    "control v": VoiceAction("key", "📋 Paste", key="v", ctrl=True),
    "ctrl v": VoiceAction("key", "📋 Paste", key="v", ctrl=True),
    "粘贴": VoiceAction("key", "📋 粘贴", key="v", ctrl=True),
    "贴上": VoiceAction("key", "📋 贴上", key="v", ctrl=True),
    "贴上去": VoiceAction("key", "📋 贴上", key="v", ctrl=True),
    "贴一下": VoiceAction("key", "📋 贴上", key="v", ctrl=True),
    "贴出来": VoiceAction("key", "📋 贴上", key="v", ctrl=True),
    "貼上": VoiceAction("key", "📋 貼上", key="v", ctrl=True),
    "貼上去": VoiceAction("key", "📋 貼上", key="v", ctrl=True),
    "貼一下": VoiceAction("key", "📋 貼上", key="v", ctrl=True),
    "貼出來": VoiceAction("key", "📋 貼上", key="v", ctrl=True),
    "粘貼": VoiceAction("key", "📋 粘貼", key="v", ctrl=True),
    "save file": VoiceAction("key", "💾 Save", key="s", ctrl=True),
    "save it": VoiceAction("key", "💾 Save", key="s", ctrl=True),
    "control s": VoiceAction("key", "💾 Save", key="s", ctrl=True),
    "ctrl s": VoiceAction("key", "💾 Save", key="s", ctrl=True),
    "保存文件": VoiceAction("key", "💾 保存", key="s", ctrl=True),
    "保存一下": VoiceAction("key", "💾 保存", key="s", ctrl=True),
    "存一下": VoiceAction("key", "💾 保存", key="s", ctrl=True),
    "存档": VoiceAction("key", "💾 存档", key="s", ctrl=True),
    "储存档案": VoiceAction("key", "💾 储存", key="s", ctrl=True),
    "存檔": VoiceAction("key", "💾 存檔", key="s", ctrl=True),
    "儲存檔案": VoiceAction("key", "💾 儲存", key="s", ctrl=True),
    "find in page": VoiceAction("key", "🔍 Find", key="f", ctrl=True),
    "open search": VoiceAction("key", "🔍 Find", key="f", ctrl=True),
    "control f": VoiceAction("key", "🔍 Find", key="f", ctrl=True),
    "ctrl f": VoiceAction("key", "🔍 Find", key="f", ctrl=True),
    "搜寻一下": VoiceAction("key", "🔍 搜寻", key="f", ctrl=True),
    "搜尋一下": VoiceAction("key", "🔍 搜尋", key="f", ctrl=True),
    "press escape": VoiceAction("key", "⎋ Escape", key="esc"),
    "escape": VoiceAction("key", "⎋ Escape", key="esc"),
    # Selection / Clear / Tab
    "select all": VoiceAction("key", "Select All", key="a", ctrl=True),
    "highlight all": VoiceAction("key", "Select All", key="a", ctrl=True),
    "control a": VoiceAction("key", "Select All", key="a", ctrl=True),
    "ctrl a": VoiceAction("key", "Select All", key="a", ctrl=True),
    "全选": VoiceAction("key", "全选", key="a", ctrl=True),
    "全选起来": VoiceAction("key", "全选", key="a", ctrl=True),
    "全部选起来": VoiceAction("key", "全选", key="a", ctrl=True),
    "全部选取": VoiceAction("key", "全选", key="a", ctrl=True),
    "通通选起来": VoiceAction("key", "全选", key="a", ctrl=True),
    "全選": VoiceAction("key", "全選", key="a", ctrl=True),
    "全選起來": VoiceAction("key", "全選", key="a", ctrl=True),
    "全部選起來": VoiceAction("key", "全選", key="a", ctrl=True),
    "全部選取": VoiceAction("key", "全選", key="a", ctrl=True),
    "通通選起來": VoiceAction("key", "全選", key="a", ctrl=True),
    "clear all": VoiceAction("clear_all", "⌫ Cleared all"),
    "delete all": VoiceAction("clear_all", "⌫ Cleared all"),
    "wipe it": VoiceAction("clear_all", "⌫ Cleared all"),
    "start over": VoiceAction("clear_all", "⌫ Cleared all"),
    "清空": VoiceAction("clear_all", "⌫ 清空"),
    "全部清空": VoiceAction("clear_all", "⌫ 清空"),
    "清空全部": VoiceAction("clear_all", "⌫ 清空"),
    "全部删除": VoiceAction("clear_all", "⌫ 清空"),
    "全部刪除": VoiceAction("clear_all", "⌫ 清空"),
    "全部删掉": VoiceAction("clear_all", "⌫ 清空"),
    "全部刪掉": VoiceAction("clear_all", "⌫ 清空"),
    "全部清掉": VoiceAction("clear_all", "⌫ 清空"),
    "整个清掉": VoiceAction("clear_all", "⌫ 清空"),
    "整個清掉": VoiceAction("clear_all", "⌫ 清空"),
    "全部重来": VoiceAction("clear_all", "⌫ 清空"),
    "全部重來": VoiceAction("clear_all", "⌫ 清空"),
    "全删了": VoiceAction("clear_all", "⌫ 清空"),
    "全刪了": VoiceAction("clear_all", "⌫ 清空"),
    "通通删掉": VoiceAction("clear_all", "⌫ 清空"),
    "通通刪掉": VoiceAction("clear_all", "⌫ 清空"),
    "删除全部": VoiceAction("clear_all", "⌫ 清空"),
    "刪除全部": VoiceAction("clear_all", "⌫ 清空"),
    "tab": VoiceAction("key", "⇥ Tab", key="tab"),
    "press tab": VoiceAction("key", "⇥ Tab", key="tab"),
    "制表符": VoiceAction("key", "⇥ Tab", key="tab"),
    "製表符": VoiceAction("key", "⇥ Tab", key="tab"),
    # Cursor & Page Navigation
    "go to start": VoiceAction("key", "⇤ Home", key="home"),
    "start of line": VoiceAction("key", "⇤ Home", key="home"),
    "行首": VoiceAction("key", "⇤ 行首", key="home"),
    "移到开头": VoiceAction("key", "⇤ 行首", key="home"),
    "跳到开头": VoiceAction("key", "⇤ 行首", key="home"),
    "移到開頭": VoiceAction("key", "⇤ 行首", key="home"),
    "跳到開頭": VoiceAction("key", "⇤ 行首", key="home"),
    "go to end": VoiceAction("key", "⇥ End", key="end"),
    "end of line": VoiceAction("key", "⇥ End", key="end"),
    "行尾": VoiceAction("key", "⇥ 行尾", key="end"),
    "移到结尾": VoiceAction("key", "⇥ 行尾", key="end"),
    "跳到结尾": VoiceAction("key", "⇥ 行尾", key="end"),
    "移到結尾": VoiceAction("key", "⇥ 行尾", key="end"),
    "跳到結尾": VoiceAction("key", "⇥ 行尾", key="end"),
    "go to top": VoiceAction("key", "⤒ Top", key="home", ctrl=True),
    "scroll to top": VoiceAction("key", "⤒ Top", key="home", ctrl=True),
    "回到顶部": VoiceAction("key", "⤒ 顶部", key="home", ctrl=True),
    "拉到最上面": VoiceAction("key", "⤒ 顶部", key="home", ctrl=True),
    "滑到最上面": VoiceAction("key", "⤒ 顶部", key="home", ctrl=True),
    "移到最上面": VoiceAction("key", "⤒ 顶部", key="home", ctrl=True),
    "跳到最上面": VoiceAction("key", "⤒ 顶部", key="home", ctrl=True),
    "回到頂部": VoiceAction("key", "⤒ 頂部", key="home", ctrl=True),
    "go to bottom": VoiceAction("key", "⤓ Bottom", key="end", ctrl=True),
    "scroll to bottom": VoiceAction("key", "⤓ Bottom", key="end", ctrl=True),
    "移到底部": VoiceAction("key", "⤓ 底部", key="end", ctrl=True),
    "拉到底部": VoiceAction("key", "⤓ 底部", key="end", ctrl=True),
    "拉到最下面": VoiceAction("key", "⤓ 底部", key="end", ctrl=True),
    "滑到最下面": VoiceAction("key", "⤓ 底部", key="end", ctrl=True),
    "移到最下面": VoiceAction("key", "⤓ 底部", key="end", ctrl=True),
    "跳到最下面": VoiceAction("key", "⤓ 底部", key="end", ctrl=True),
    "page up": VoiceAction("key", "⇞ Page Up", key="pageup"),
    "scroll up": VoiceAction("key", "⇞ Page Up", key="pageup"),
    "上一页": VoiceAction("key", "⇞ 上一页", key="pageup"),
    "向上翻页": VoiceAction("key", "⇞ 上一页", key="pageup"),
    "往上滑": VoiceAction("key", "⇞ 上一页", key="pageup"),
    "往上翻": VoiceAction("key", "⇞ 上一页", key="pageup"),
    "往上滚": VoiceAction("key", "⇞ 上一页", key="pageup"),
    "往上卷": VoiceAction("key", "⇞ 上一页", key="pageup"),
    "上一頁": VoiceAction("key", "⇞ 上一頁", key="pageup"),
    "向上翻頁": VoiceAction("key", "⇞ 上一頁", key="pageup"),
    "往上捲": VoiceAction("key", "⇞ 上一頁", key="pageup"),
    "page down": VoiceAction("key", "⇟ Page Down", key="pagedown"),
    "scroll down": VoiceAction("key", "⇟ Page Down", key="pagedown"),
    "下一页": VoiceAction("key", "⇟ 下一页", key="pagedown"),
    "向下翻页": VoiceAction("key", "⇟ 下一页", key="pagedown"),
    "往下滑": VoiceAction("key", "⇟ 下一页", key="pagedown"),
    "往下翻": VoiceAction("key", "⇟ 下一页", key="pagedown"),
    "往下滚": VoiceAction("key", "⇟ 下一页", key="pagedown"),
    "往下卷": VoiceAction("key", "⇟ 下一页", key="pagedown"),
    "下一頁": VoiceAction("key", "⇟ 下一頁", key="pagedown"),
    "向下翻頁": VoiceAction("key", "⇟ 下一頁", key="pagedown"),
    "往下捲": VoiceAction("key", "⇟ 下一頁", key="pagedown"),
    "move left": VoiceAction("key", "← Left", key="left"),
    "move right": VoiceAction("key", "→ Right", key="right"),
    "move up": VoiceAction("key", "↑ Up", key="up"),
    "move down": VoiceAction("key", "↓ Down", key="down"),
    "往左移": VoiceAction("key", "← 左", key="left"),
    "往右移": VoiceAction("key", "→ 右", key="right"),
    "往上移": VoiceAction("key", "↑ 上", key="up"),
    "往下移": VoiceAction("key", "↓ 下", key="down"),
    # Hands-free stop & non-destructive cancel
    "stop dictation": VoiceAction("stop_dictation", "⏹ Dictation OFF"),
    "stop listening": VoiceAction("stop_dictation", "⏹ Dictation OFF"),
    "pause dictation": VoiceAction("stop_dictation", "⏹ Dictation OFF"),
    "turn off dictation": VoiceAction("stop_dictation", "⏹ Dictation OFF"),
    "停止听写": VoiceAction("stop_dictation", "⏹ 停止听写"),
    "暂停听写": VoiceAction("stop_dictation", "⏹ 暂停听写"),
    "关闭听写": VoiceAction("stop_dictation", "⏹ 关闭听写"),
    "停止语音": VoiceAction("stop_dictation", "⏹ 停止听写"),
    "停止聽寫": VoiceAction("stop_dictation", "⏹ 停止聽寫"),
    "暫停聽寫": VoiceAction("stop_dictation", "⏹ 暫停聽寫"),
    "關閉聽寫": VoiceAction("stop_dictation", "⏹ 關閉聽寫"),
    "停止語音": VoiceAction("stop_dictation", "⏹ 停止聽寫"),
    "cancel dictation": VoiceAction("cancel_dictation", "✕ Cancelled"),
    "abort dictation": VoiceAction("cancel_dictation", "✕ Cancelled"),
    "取消听写": VoiceAction("cancel_dictation", "✕ 取消听写"),
    "取消聽寫": VoiceAction("cancel_dictation", "✕ 取消聽寫"),
}

# Chain-only actions (usable inside multi-step chains like "全選、複製、移到結尾、換行、貼上" without touching clipboard)
CHAIN_ONLY_COMMANDS: dict[str, VoiceAction] = {
    "new line": VoiceAction("key", "↵ New line", key="enter", shift=True),
    "next line": VoiceAction("key", "↵ New line", key="enter", shift=True),
    "换行": VoiceAction("key", "↵ 换行", key="enter", shift=True),
    "换一行": VoiceAction("key", "↵ 换行", key="enter", shift=True),
    "空一行": VoiceAction("key", "↵ 空一行", key="enter", shift=True),
    "換行": VoiceAction("key", "↵ 換行", key="enter", shift=True),
    "換一行": VoiceAction("key", "↵ 換行", key="enter", shift=True),
    "空兩行": VoiceAction("key", "↵ 空兩行", key="enter", shift=True, repeat=2),
    "空两行": VoiceAction("key", "↵ 空两行", key="enter", shift=True, repeat=2),
}

# Standalone punctuation (triggers even for single-word terms risky inline, like "period" or "分段")
STANDALONE_PUNCTUATION: dict[str, str] = {
    "period": ".",
    "full stop": ".",
    "comma": ",",
    "question mark": "?",
    "exclamation mark": "!",
    "exclamation point": "!",
    "colon": ":",
    "semicolon": ";",
    "ellipsis": "...",
    "dot dot dot": "...",
    "dash": "-",
    "hyphen": "-",
    "slash": "/",
    "backslash": "\\",
    "at sign": "@",
    "hashtag": "#",
    "hash sign": "#",
    "open quote": '"',
    "close quote": '"',
    "open parenthesis": "(",
    "close parenthesis": ")",
    "left paren": "(",
    "right paren": ")",
    "new line": "\n",
    "next line": "\n",
    "new paragraph": "\n\n",
    # Chinese punctuation (symmetric Simplified & Traditional)
    "句号": "。",
    "句號": "。",
    "逗号": "，",
    "逗號": "，",
    "问号": "？",
    "問號": "？",
    "感叹号": "！",
    "感嘆號": "！",
    "惊叹号": "！",
    "驚嘆號": "！",
    "叹号": "！",
    "嘆號": "！",
    "歎號": "！",
    "顿号": "、",
    "頓號": "、",
    "冒号": "：",
    "冒號": "：",
    "分号": "；",
    "分號": "；",
    "省略号": "……",
    "省略號": "……",
    "删节号": "……",
    "刪節號": "……",
    "破折号": "——",
    "破折號": "——",
    "左括号": "（",
    "左括號": "（",
    "右括号": "）",
    "右括號": "）",
    "左引号": "“",
    "右引号": "”",
    "左引號": "「",
    "右引號": "」",
    "左书名号": "《",
    "左書名號": "《",
    "右书名号": "》",
    "右書名號": "》",
    "换行": "\n",
    "换一行": "\n",
    "換行": "\n",
    "換一行": "\n",
    "空一行": "\n",
    "空两行": "\n\n",
    "空兩行": "\n\n",
    "新段落": "\n\n",
    "分段": "\n\n",
}

# Unambiguous inline English punctuation phrases (longest first)
# Trailing classes include CJK punctuation so "question mark。" does not leave a doubled 。
_EN_TRAIL = r"[\.,!?;:，。！？；：、]*"
_INLINE_EN_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\s*\bnew paragraph\b" + _EN_TRAIL + r"\s*", re.IGNORECASE), "\n\n"),
    (re.compile(r"\s*\b(?:new line|next line)\b" + _EN_TRAIL + r"\s*", re.IGNORECASE), "\n"),
    (re.compile(r"\s*\b(?:exclamation mark|exclamation point)\b" + _EN_TRAIL, re.IGNORECASE), "!"),
    (re.compile(r"\s*\bquestion mark\b" + _EN_TRAIL, re.IGNORECASE), "?"),
    (re.compile(r"\s*\bfull stop\b" + _EN_TRAIL, re.IGNORECASE), "."),
    (re.compile(r"\s*\bsemicolon\b" + _EN_TRAIL, re.IGNORECASE), ";"),
    (re.compile(r"\s*\bcolon\b" + _EN_TRAIL, re.IGNORECASE), ":"),
    (re.compile(r"\s*\bcomma\b" + _EN_TRAIL, re.IGNORECASE), ","),
    (re.compile(r"\s*\b(?:ellipsis|dot dot dot)\b" + _EN_TRAIL, re.IGNORECASE), "..."),
    (re.compile(r"\b(?:open quote|begin quote)\b\s*", re.IGNORECASE), '"'),
    (re.compile(r"\s*\b(?:close quote|end quote)\b", re.IGNORECASE), '"'),
    (re.compile(r"\b(?:open parenthesis|left paren)\b\s*", re.IGNORECASE), "("),
    (re.compile(r"\s*\b(?:close parenthesis|right paren)\b", re.IGNORECASE), ")"),
    (re.compile(r"\s*\b(?:hashtag|hash sign)\b\s*", re.IGNORECASE), " #"),
    (re.compile(r"\s*\bat sign\b\s*", re.IGNORECASE), "@"),
]

# Unambiguous inline Chinese punctuation terms (longest first; note "分段" is standalone-only to avoid false positives)
# Leading consumption is whitespace-only: consuming preceding sentence punctuation would eat a real
# 。/， (e.g. "你好。逗号世界"); duplicated punctuation is collapsed by the cleanup pass instead.
# The suffix guard keeps technical vocabulary intact ("换行符", "逗号键", "新段落标题" stay literal).
_ZH_GUARD = r"(?!键|鍵|符|字符|字元|标题|標題)"
_INLINE_ZH_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\s*新段落" + _ZH_GUARD + r"[，。！？；：、\s]*"), "\n\n"),
    (re.compile(r"\s*(?:空兩行|空两行)" + _ZH_GUARD + r"[，。！？；：、\s]*"), "\n\n"),
    (re.compile(r"\s*(?:換一行|换一行|空一行|換行|换行)" + _ZH_GUARD + r"[，。！？；：、\s]*"), "\n"),
    (re.compile(r"\s*(?:驚嘆號|惊叹号|感嘆號|感叹号)" + _ZH_GUARD + r"[，。！？；：、]?"), "！"),
    (re.compile(r"\s*(?:刪節號|删节号|省略號|省略号)" + _ZH_GUARD + r"[，。！？；：、]?"), "……"),
    (re.compile(r"\s*(?:破折號|破折号)" + _ZH_GUARD + r"[，。！？；：、]?"), "——"),
    (re.compile(r"\s*(?:左書名號|左书名号)" + _ZH_GUARD + r"\s*"), "《"),
    (re.compile(r"\s*(?:右書名號|右书名号)" + _ZH_GUARD + r"[，。！？；：、]?"), "》"),
    (re.compile(r"\s*(?:左括號|左括号)" + _ZH_GUARD + r"\s*"), "（"),
    (re.compile(r"\s*(?:右括號|右括号)" + _ZH_GUARD + r"[，。！？；：、]?"), "）"),
    (re.compile(r"\s*左引號" + _ZH_GUARD + r"\s*"), "「"),
    (re.compile(r"\s*右引號" + _ZH_GUARD + r"[，。！？；：、]?"), "」"),
    (re.compile(r"\s*左引号" + _ZH_GUARD + r"\s*"), "“"),
    (re.compile(r"\s*右引号" + _ZH_GUARD + r"[，。！？；：、]?"), "”"),
    (re.compile(r"\s*(?:句號|句号)" + _ZH_GUARD + r"[，。！？；：、]?"), "。"),
    (re.compile(r"\s*(?:逗號|逗号)" + _ZH_GUARD + r"[，。！？；：、]?"), "，"),
    (re.compile(r"\s*(?:問號|问号)" + _ZH_GUARD + r"[，。！？；：、]?"), "？"),
    (re.compile(r"\s*(?:頓號|顿号)" + _ZH_GUARD + r"[，。！？；：、]?"), "、"),
    (re.compile(r"\s*(?:冒號|冒号)" + _ZH_GUARD + r"[，。！？；：、]?"), "："),
    (re.compile(r"\s*(?:分號|分号)" + _ZH_GUARD + r"[，。！？；：、]?"), "；"),
]


def _normalize_command(text: str) -> str:
    cleaned = _STRIP_PUNCT_RE.sub("", text.strip())
    return " ".join(cleaned.lower().split())


MAX_REPEAT = 20


def _parse_count(token: str) -> int | None:
    if token.isdigit():
        # Regex \d matches Unicode Nd digits (fullwidth, Arabic-Indic, ...); normalize
        # them to ASCII first so zero-stripping/capping below is digit-script agnostic.
        try:
            normalized = "".join(str(unicodedata.decimal(ch)) for ch in token)
        except (ValueError, TypeError):
            return None
        # Avoid int() on arbitrarily long digit strings (ValueError past ~4300 digits):
        # anything with more significant digits than the cap saturates at the cap.
        # A spoken count of 0 is NOT a command (None -> clause fails safe to literal).
        significant = normalized.lstrip("0")
        if not significant:
            return None
        if len(significant) > 2:
            return MAX_REPEAT
        return min(int(significant), MAX_REPEAT)
    return _NUMBER_WORDS.get(token)


def _parse_single_clause(norm: str, allow_chain_only: bool = False) -> VoiceAction | None:
    if not norm:
        return None
    if norm in STANDALONE_COMMANDS:
        return STANDALONE_COMMANDS[norm]
    if allow_chain_only and norm in CHAIN_ONLY_COMMANDS:
        return CHAIN_ONLY_COMMANDS[norm]

    # Counted backspace: "backspace 3", "backspace five", "退格 3", "退格兩次", "刪掉三個字"
    m = re.fullmatch(
        r"(?:backspace|退格|删掉|刪掉|删除|刪除|删|刪)\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten|[一二两兩三四五六七八九十])\s*(?:times|chars?|characters?|次|个字|個字)?",
        norm,
    )
    if m:
        count = _parse_count(m.group(1))
        if count is not None:
            return VoiceAction("key", f"⌫ Backspace ×{count}", key="backspace", repeat=count)

    # Counted word delete: "delete 3 words", "删掉两个词", "刪掉三個詞"
    m = re.fullmatch(
        r"(?:delete\s+(?:last\s+)?|删掉|刪掉|删除|刪除|删|刪)\s*(\d+|one|two|three|four|five|six|seven|eight|nine|ten|[一二两兩三四五六七八九十])\s*(?:words?|个词|個詞)",
        norm,
    )
    if m:
        count = _parse_count(m.group(1))
        if count is not None:
            return VoiceAction("key", f"⌫ Delete words ×{count}", key="backspace", ctrl=True, repeat=count)

    # Counted arrow, page, and undo/redo moves
    _num = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|[一二两兩三四五六七八九十])"
    counted_patterns: tuple[tuple[str, str, str, bool, bool], ...] = (
        (rf"(?:往左移|往左|move left)\s*{_num}\s*(?:times|chars?|步|次|格|个字|個字)?", "← Left", "left", False, False),
        (rf"(?:往右移|往右|move right)\s*{_num}\s*(?:times|chars?|步|次|格|个字|個字)?", "→ Right", "right", False, False),
        (rf"(?:(?:往上移|上移|move up)\s*{_num}\s*(?:times|lines?|步|次|行)?|up\s*{_num}\s*(?:times|lines?))", "↑ Up", "up", False, False),
        (rf"(?:(?:往下移|下移|move down)\s*{_num}\s*(?:times|lines?|步|次|行)?|down\s*{_num}\s*(?:times|lines?))", "↓ Down", "down", False, False),
        (rf"(?:上一页|上一頁|往上滑|往上翻|往上滚|往上卷|往上捲|page up|scroll up)\s*{_num}\s*(?:times|pages?|次|页|頁)?", "⇞ Page Up", "pageup", False, False),
        (rf"(?:下一页|下一頁|往下滑|往下翻|往下滚|往下卷|往下捲|page down|scroll down)\s*{_num}\s*(?:times|pages?|次|页|頁)?", "⇟ Page Down", "pagedown", False, False),
        (rf"(?:undo|撤销|撤銷|复原|復原|还原|還原)\s*{_num}\s*(?:times|steps?|次|步)?", "↩ Undo", "z", True, False),
        (rf"(?:redo|重做)\s*{_num}\s*(?:times|steps?|次|步)?", "↪ Redo", "z", True, True),
        (rf"(?:space(?:bar| bar)?|空格|空白键|空白鍵)\s*{_num}\s*(?:times|次|格)?", "␣ Space", "space", False, False),
    )
    for pat, label, key, ctrl, shift in counted_patterns:
        m = re.fullmatch(pat, norm)
        if m:
            token = next((g for g in m.groups() if g is not None), "")
            count = _parse_count(token)
            if count is not None:
                return VoiceAction("key", f"{label} ×{count}", key=key, ctrl=ctrl, shift=shift, repeat=count)

    return None


def parse_voice_commands(text: str) -> list[VoiceAction]:
    """Parse a standalone command or a composable multi-step command chain.

    All-or-nothing safety: returns an empty list unless EVERY clause in the chain
    resolves to a recognized command (preventing accidental execution inside prose).
    """
    norm = _normalize_command(text)
    if not norm:
        return []

    # Strip optional polite prefix ("幫我", "請", "please") only if remainder parses cleanly.
    # Iterate so doubled prefixes ("please please copy", "please can you copy") also resolve.
    candidate = norm
    for _ in range(3):
        stripped = _POLITE_PREFIX_RE.sub("", candidate).strip()
        if not stripped or stripped == candidate:
            break
        candidate = stripped

    single = _parse_single_clause(candidate, allow_chain_only=False)
    if single is not None:
        return [single]

    # Try splitting into composable command chain (e.g. "全選、複製、再貼上" / "select all and copy then paste")
    parts = [p for p in (_normalize_command(part) for part in _CHAIN_SPLIT_RE.split(candidate)) if p]
    if len(parts) < 2 or len(parts) > MAX_CHAIN_STEPS:
        return []

    actions: list[VoiceAction] = []
    for part in parts:
        act = _parse_single_clause(part, allow_chain_only=True)
        if act is None:
            return []
        actions.append(act)
    return actions


def parse_voice_command(text: str) -> VoiceAction | None:
    """Backward-compatible single-command helper returning the action if exactly one matched."""
    actions = parse_voice_commands(text)
    return actions[0] if len(actions) == 1 else None


def apply_spoken_punctuation(text: str) -> str:
    """Convert standalone or inline English/Chinese spoken punctuation into symbols."""
    norm = _normalize_command(text)
    # Standalone fast-path only when there is no leading punctuation to preserve:
    # "... full stop" must keep its ellipsis (inline rules below handle the rest).
    collapsed = " ".join(text.strip().lower().split())
    has_leading_punct = bool(collapsed) and collapsed[0] in ".,!?;:，。！？；：、\"'“”‘’「」"
    if norm in STANDALONE_PUNCTUATION and not has_leading_punct:
        return STANDALONE_PUNCTUATION[norm]

    out = text
    for pattern, repl in _INLINE_EN_RULES:
        out = pattern.sub(repl, out)
    for pattern, repl in _INLINE_ZH_RULES:
        out = pattern.sub(repl, out)

    # Clean up duplicated punctuation while preserving ellipses ("..." and "……")
    out = re.sub(r"([,!?;:])\1+", r"\1", out)
    out = re.sub(r"(?<!\.)\.\.(?!\.)", ".", out)
    out = re.sub(r"([，。！？；：、])\1+", r"\1", out)
    out = re.sub(r" +([,\.!?;:])", r"\1", out)
    out = re.sub(r" +([(])", r"\1", out)
    out = re.sub(r"([，。！？；：、])[ \t]+", r"\1", out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    # A leading hashtag rule replacement (" #tag") must not leave a leading space at string start.
    out = out.lstrip(" \t")
    return out
