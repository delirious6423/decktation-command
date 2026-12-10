#!/usr/bin/env python3
"""Ultra-lightweight, zero-polling Wayland LayerShell HUD for Deckvox.

Speaks the Wayland wire protocol (wl_compositor, wl_shm, wl_seat, zwlr_layer_shell_v1)
directly over the compositor Unix socket and renders multi-line wrapped pills via system
libcairo + libpangocairo (ctypes). Zero compilation, zero external Python dependencies,
zero GPU/Mesa overhead, zero SSD cache writes, and ~25 MB RSS (vs ~166 MB for OpenGL qml6).

UX & Rendering Architecture:
- Allocates a single fixed-size transparent ARGB32 Wayland LayerShell canvas (960x220) once
  while visible and draws the variable-size centered pill inside it via Cairo. This eliminates
  per-character synchronous Wayland `set_size` roundtrips, `memfd` reallocations, and edge jitter.
- Anchors to `top` by default (32 px margin, completely clear of KDE's 44 px bottom taskbar,
  bottom chat boxes, and the Steam On-Screen Keyboard), or `bottom` (56 px margin).
- Renders a real-time 4-bar audio RMS meter (`rms`: 0..8) during `listening`/`speaking` states.
- Exposes thumb-friendly 38 px interactive `↻ Paste` and `✕ Clear` pills (46 px padded `wl_region`
  hitboxes) while keeping 100% of the remaining surface click-through and zero-focus (`ZWLR_KB_NONE`).

IPC protocol:
  Reads newline-delimited JSON objects from stdin:
    {"visible": true, "state": "committed", "text": "Hello", "hint": "",
     "can_clear": true, "can_repaste": true, "rms": 4, "position": "top"}
  Writes newline-delimited action events to stdout when interactive pills are clicked/tapped:
    {"action": "clear_last"}
    {"action": "paste_last"}
  Exits cleanly on stdin EOF or SIGTERM/SIGINT.
"""

from __future__ import annotations

import array
import ctypes
import json
import math
import mmap
import os
import select
import signal
import socket
import struct
import sys
import time

# Wayland constants
WL_DISPLAY_ID = 1
WL_SHM_FORMAT_ARGB8888 = 0
ZWLR_LAYER_OVERLAY = 3
ZWLR_ANCHOR_TOP = 1
ZWLR_ANCHOR_BOTTOM = 2
ZWLR_KB_NONE = 0
WL_SEAT_CAP_POINTER = 1
WL_SEAT_CAP_TOUCH = 4
BTN_LEFT = 0x110

CLEAR_LABEL = "✕ Clear"
REPASTE_LABEL = "↻ Paste"
HIT_SLOP_PX = 4

# Fixed transparent canvas dimensions eliminate per-word resize roundtrips & memfd churn
HUD_CANVAS_W = 960
HUD_CANVAS_H = 224
HUD_TOP_MARGIN = 32
HUD_BOTTOM_MARGIN = 56

# Cairo / Pango constants
CAIRO_FORMAT_ARGB32 = 0
CAIRO_OPERATOR_CLEAR = 0
CAIRO_OPERATOR_OVER = 2
PANGO_SCALE = 1024
PANGO_ELLIPSIZE_START = 1
PANGO_WRAP_WORD_CHAR = 2
HUD_MAX_TEXT_WIDTH = 680
HUD_MAX_TEXT_LINES = 4

PULSING_STATES = frozenset({"loading", "listening", "speaking", "polishing"})
RMS_BAR_WEIGHTS = (0.55, 0.90, 1.00, 0.72)

STATE_ACCENTS: dict[str, tuple[float, float, float]] = {
    "loading": (0x22 / 255.0, 0xD3 / 255.0, 0xEE / 255.0),
    "speaking": (0x4A / 255.0, 0xDE / 255.0, 0x80 / 255.0),
    "polishing": (0xFB / 255.0, 0xBF / 255.0, 0x24 / 255.0),
    "committed": (0x38 / 255.0, 0xBD / 255.0, 0xF8 / 255.0),
    "command": (0xA7 / 255.0, 0x8B / 255.0, 0xFA / 255.0),
    "error": (0xF8 / 255.0, 0x71 / 255.0, 0x71 / 255.0),
}
DEFAULT_ACCENT = (0x34 / 255.0, 0xD3 / 255.0, 0x99 / 255.0)

STATE_BADGES: dict[str, str] = {
    "loading": "LOAD",
    "speaking": "VOICE",
    "polishing": "ASR",
    "committed": "SENT",
    "command": "CMD",
    "error": "ERR",
}


def _pack_wl_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    pad = (4 - (len(raw) % 4)) % 4
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def _pack_msg(obj_id: int, opcode: int, payload: bytes = b"") -> bytes:
    size = 8 + len(payload)
    return struct.pack("<II", obj_id, (size << 16) | opcode) + payload


def pad_hit_rect(
    rect: tuple[int, int, int, int] | None,
    *,
    slop: int = HIT_SLOP_PX,
    max_w: int = HUD_CANVAS_W,
    max_h: int = HUD_CANVAS_H,
) -> tuple[int, int, int, int] | None:
    """Expand an interactive button rectangle by `slop` pixels for Wayland wl_region and touch hit-testing."""
    if rect is None:
        return None
    bx, by, bw, bh = rect
    x0 = max(0, bx - slop)
    y0 = max(0, by - slop)
    x1 = min(max_w, bx + bw + slop)
    y1 = min(max_h, by + bh + slop)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


class _CairoPango:
    """Minimal ctypes bindings to system libcairo + libpangocairo + libpango."""

    def __init__(self) -> None:
        self.cairo = ctypes.CDLL("libcairo.so.2")
        self.pc = ctypes.CDLL("libpangocairo-1.0.so.0")
        self.pango = ctypes.CDLL("libpango-1.0.so.0")
        self.gobj = ctypes.CDLL("libgobject-2.0.so.0")

        c_vp = ctypes.c_void_p
        c_d = ctypes.c_double
        c_i = ctypes.c_int

        self.cairo.cairo_image_surface_create_for_data.argtypes = [c_vp, c_i, c_i, c_i, c_i]
        self.cairo.cairo_image_surface_create_for_data.restype = c_vp
        self.cairo.cairo_surface_destroy.argtypes = [c_vp]
        self.cairo.cairo_surface_flush.argtypes = [c_vp]
        self.cairo.cairo_create.argtypes = [c_vp]
        self.cairo.cairo_create.restype = c_vp
        self.cairo.cairo_destroy.argtypes = [c_vp]
        self.cairo.cairo_set_operator.argtypes = [c_vp, c_i]
        self.cairo.cairo_paint.argtypes = [c_vp]
        self.cairo.cairo_set_source_rgba.argtypes = [c_vp, c_d, c_d, c_d, c_d]
        self.cairo.cairo_set_line_width.argtypes = [c_vp, c_d]
        self.cairo.cairo_new_sub_path.argtypes = [c_vp]
        self.cairo.cairo_arc.argtypes = [c_vp, c_d, c_d, c_d, c_d, c_d]
        self.cairo.cairo_close_path.argtypes = [c_vp]
        self.cairo.cairo_fill.argtypes = [c_vp]
        self.cairo.cairo_fill_preserve.argtypes = [c_vp]
        self.cairo.cairo_stroke.argtypes = [c_vp]
        self.cairo.cairo_move_to.argtypes = [c_vp, c_d, c_d]

        self.pc.pango_cairo_create_layout.argtypes = [c_vp]
        self.pc.pango_cairo_create_layout.restype = c_vp
        self.pc.pango_cairo_show_layout.argtypes = [c_vp, c_vp]

        self.pango.pango_font_description_from_string.argtypes = [ctypes.c_char_p]
        self.pango.pango_font_description_from_string.restype = c_vp
        self.pango.pango_font_description_free.argtypes = [c_vp]
        self.pango.pango_layout_set_font_description.argtypes = [c_vp, c_vp]
        self.pango.pango_layout_set_text.argtypes = [c_vp, ctypes.c_char_p, c_i]
        self.pango.pango_layout_set_width.argtypes = [c_vp, c_i]
        self.pango.pango_layout_set_height.argtypes = [c_vp, c_i]
        self.pango.pango_layout_set_wrap.argtypes = [c_vp, c_i]
        self.pango.pango_layout_set_ellipsize.argtypes = [c_vp, c_i]
        self.pango.pango_layout_get_pixel_size.argtypes = [c_vp, ctypes.POINTER(c_i), ctypes.POINTER(c_i)]

        self.gobj.g_object_unref.argtypes = [c_vp]

        self.font_badge = self.pango.pango_font_description_from_string(b"Sans Bold 8.5")
        self.font_btn = self.pango.pango_font_description_from_string(b"Sans Bold 9.5")
        self.font_text = self.pango.pango_font_description_from_string(b"Sans Medium 12")
        self.font_text_italic = self.pango.pango_font_description_from_string(b"Sans Italic 12")
        self.font_text_bold = self.pango.pango_font_description_from_string(b"Sans SemiBold 12")

    def close(self) -> None:
        for attr in ("font_badge", "font_btn", "font_text", "font_text_italic", "font_text_bold"):
            desc = getattr(self, attr, None)
            if desc:
                self.pango.pango_font_description_free(desc)
                setattr(self, attr, None)

    def _rounded_rect(self, cr: int, x: float, y: float, w: float, h: float, r: float) -> None:
        r = min(r, w / 2.0, h / 2.0)
        self.cairo.cairo_new_sub_path(cr)
        self.cairo.cairo_arc(cr, x + w - r, y + r, r, -math.pi / 2.0, 0.0)
        self.cairo.cairo_arc(cr, x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
        self.cairo.cairo_arc(cr, x + r, y + h - r, r, math.pi / 2.0, math.pi)
        self.cairo.cairo_arc(cr, x + r, y + r, r, math.pi, 1.5 * math.pi)
        self.cairo.cairo_close_path(cr)

    def _measure_action_btn(self, cr: int, label: str) -> tuple[int, int]:
        c_layout = self.pc.pango_cairo_create_layout(cr)
        self.pango.pango_layout_set_font_description(c_layout, self.font_btn)
        c_bytes = label.encode("utf-8")
        self.pango.pango_layout_set_text(c_layout, c_bytes, len(c_bytes))
        cw, ch = ctypes.c_int(), ctypes.c_int()
        self.pango.pango_layout_get_pixel_size(c_layout, ctypes.byref(cw), ctypes.byref(ch))
        self.gobj.g_object_unref(c_layout)
        # Thumb-friendly 38 px visual button height (46 px with HIT_SLOP_PX)
        return int(cw.value + 22), max(38, int(ch.value + 14))

    def measure_pill(
        self,
        state: str,
        text: str,
        hint: str,
        can_clear: bool = False,
        can_repaste: bool = False,
        show_rms: bool = False,
    ) -> tuple[int, int]:
        """Compute desired (pill_width, pill_height) in logical pixels for the current HUD state."""
        dummy = bytearray(16)
        surf = self.cairo.cairo_image_surface_create_for_data(
            (ctypes.c_ubyte * 16).from_buffer(dummy), CAIRO_FORMAT_ARGB32, 2, 2, 8
        )
        cr = self.cairo.cairo_create(surf)
        try:
            badge_label = STATE_BADGES.get(state, "LIVE")
            b_layout = self.pc.pango_cairo_create_layout(cr)
            self.pango.pango_layout_set_font_description(b_layout, self.font_badge)
            b_bytes = badge_label.encode("utf-8")
            self.pango.pango_layout_set_text(b_layout, b_bytes, len(b_bytes))
            bw, bh = ctypes.c_int(), ctypes.c_int()
            self.pango.pango_layout_get_pixel_size(b_layout, ctypes.byref(bw), ctypes.byref(bh))
            self.gobj.g_object_unref(b_layout)

            actions_extra = 0
            action_h = 0
            if can_repaste:
                rw, rh = self._measure_action_btn(cr, REPASTE_LABEL)
                actions_extra += 10 + rw
                action_h = max(action_h, rh)
            if can_clear:
                cw, ch = self._measure_action_btn(cr, CLEAR_LABEL)
                actions_extra += (8 if can_repaste else 10) + cw
                action_h = max(action_h, ch)

            indicator_w = 20 if show_rms else 11
            badge_w = bw.value + 14
            chrome_w = 20 + indicator_w + 12 + badge_w + 12 + actions_extra + 20
            max_text_w = max(140, min(HUD_MAX_TEXT_WIDTH, HUD_CANVAS_W - chrome_w))

            display_text = text if text else (hint if hint else "Listening...")
            t_layout = self.pc.pango_cairo_create_layout(cr)
            font = (
                self.font_text_italic
                if (state == "listening" and text)
                else (self.font_text_bold if state == "committed" else self.font_text)
            )
            self.pango.pango_layout_set_font_description(t_layout, font)
            self.pango.pango_layout_set_width(t_layout, int(max_text_w * PANGO_SCALE))
            self.pango.pango_layout_set_wrap(t_layout, PANGO_WRAP_WORD_CHAR)
            self.pango.pango_layout_set_height(t_layout, -HUD_MAX_TEXT_LINES)
            self.pango.pango_layout_set_ellipsize(t_layout, PANGO_ELLIPSIZE_START)
            t_bytes = display_text.encode("utf-8")
            self.pango.pango_layout_set_text(t_layout, t_bytes, len(t_bytes))
            tw, th = ctypes.c_int(), ctypes.c_int()
            self.pango.pango_layout_get_pixel_size(t_layout, ctypes.byref(tw), ctypes.byref(th))
            self.gobj.g_object_unref(t_layout)

            text_w = min(max_text_w, tw.value)
            total_w = max(300, min(HUD_CANVAS_W, chrome_w + text_w))
            total_h = max(56, min(HUD_CANVAS_H, max(bh.value + 10, th.value, action_h) + 24))
            return int(total_w), int(total_h)
        finally:
            self.cairo.cairo_destroy(cr)
            self.cairo.cairo_surface_destroy(surf)

    def _draw_action_pill(
        self,
        cr: int,
        label: str,
        right_edge: float,
        pill_y: float,
        pill_h: float,
        *,
        hovered: bool,
        rgb: tuple[float, float, float],
        text_rgb: tuple[float, float, float],
    ) -> tuple[float, tuple[int, int, int, int]]:
        c_layout = self.pc.pango_cairo_create_layout(cr)
        self.pango.pango_layout_set_font_description(c_layout, self.font_btn)
        c_bytes = label.encode("utf-8")
        self.pango.pango_layout_set_text(c_layout, c_bytes, len(c_bytes))
        cw, ch = ctypes.c_int(), ctypes.c_int()
        self.pango.pango_layout_get_pixel_size(c_layout, ctypes.byref(cw), ctypes.byref(ch))

        btn_w = float(cw.value + 22)
        btn_h = float(max(38, ch.value + 14))
        btn_x = right_edge - btn_w
        btn_y = pill_y + (pill_h - btn_h) / 2.0
        rect = (int(btn_x), int(btn_y), int(math.ceil(btn_w)), int(math.ceil(btn_h)))

        self._rounded_rect(cr, btn_x, btn_y, btn_w, btn_h, btn_h / 2.0)
        fill_a = 0.32 if hovered else 0.17
        self.cairo.cairo_set_source_rgba(cr, rgb[0], rgb[1], rgb[2], fill_a)
        self.cairo.cairo_fill_preserve(cr)
        self.cairo.cairo_set_source_rgba(cr, rgb[0], rgb[1], rgb[2], 0.58)
        self.cairo.cairo_set_line_width(cr, 1.1)
        self.cairo.cairo_stroke(cr)

        self.cairo.cairo_set_source_rgba(cr, text_rgb[0], text_rgb[1], text_rgb[2], 1.0)
        self.cairo.cairo_move_to(cr, btn_x + 11.0, btn_y + (btn_h - ch.value) / 2.0)
        self.pc.pango_cairo_show_layout(cr, c_layout)
        self.gobj.g_object_unref(c_layout)
        return btn_x, rect

    def render(
        self,
        buf: mmap.mmap,
        canvas_w: int,
        canvas_h: int,
        pill_w: int,
        pill_h: int,
        anchor_top: bool,
        state: str,
        text: str,
        hint: str,
        dot_alpha: float,
        rms_level: int = -1,
        can_clear: bool = False,
        clear_hovered: bool = False,
        can_repaste: bool = False,
        repaste_hovered: bool = False,
    ) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, tuple[int, int, int, int]]:
        stride = canvas_w * 4
        c_buf = (ctypes.c_ubyte * (stride * canvas_h)).from_buffer(buf)
        surf = self.cairo.cairo_image_surface_create_for_data(
            c_buf, CAIRO_FORMAT_ARGB32, canvas_w, canvas_h, stride
        )
        cr = self.cairo.cairo_create(surf)
        clear_rect: tuple[int, int, int, int] | None = None
        repaste_rect: tuple[int, int, int, int] | None = None
        pill_x = float((canvas_w - pill_w) // 2)
        pill_y = 2.0 if anchor_top else float(max(0, canvas_h - pill_h - 2))
        pill_box = (int(pill_x), int(pill_y), int(pill_w), int(pill_h))
        try:
            self.cairo.cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR)
            self.cairo.cairo_paint(cr)
            self.cairo.cairo_set_operator(cr, CAIRO_OPERATOR_OVER)

            ar, ag, ab = STATE_ACCENTS.get(state, DEFAULT_ACCENT)

            # Pill background (#EB11151E) + accent border
            self._rounded_rect(cr, pill_x + 1.0, pill_y + 1.0, pill_w - 2.0, pill_h - 2.0, 18.0)
            self.cairo.cairo_set_source_rgba(cr, 0x11 / 255.0, 0x15 / 255.0, 0x1E / 255.0, 0xEB / 255.0)
            self.cairo.cairo_fill_preserve(cr)
            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 0.72)
            self.cairo.cairo_set_line_width(cr, 1.5)
            self.cairo.cairo_stroke(cr)

            show_rms = rms_level >= 0 and state in ("listening", "speaking")
            center_y = pill_y + pill_h / 2.0
            if show_rms:
                # 4-bar live audio RMS meter (20 px total width)
                lvl = max(0, min(8, rms_level)) / 8.0
                bar_x0 = pill_x + 20.0
                for idx, weight in enumerate(RMS_BAR_WEIGHTS):
                    scaled = min(1.0, lvl * weight * 1.15)
                    bh_px = 5.0 + scaled * 17.0
                    bx = bar_x0 + idx * 5.2
                    by = center_y - bh_px / 2.0
                    self._rounded_rect(cr, bx, by, 3.2, bh_px, 1.6)
                    if rms_level == 0:
                        self.cairo.cairo_set_source_rgba(cr, 0x64 / 255.0, 0x74 / 255.0, 0x8B / 255.0, 0.75)
                    else:
                        self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 0.95)
                    self.cairo.cairo_fill(cr)
                indicator_end_x = bar_x0 + 20.0
            else:
                # Pulsing status dot
                dot_x = pill_x + 20.0 + 5.5
                self.cairo.cairo_new_sub_path(cr)
                self.cairo.cairo_arc(cr, dot_x, center_y, 5.5, 0.0, 2.0 * math.pi)
                self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, max(0.25, min(1.0, dot_alpha)))
                self.cairo.cairo_fill(cr)
                indicator_end_x = pill_x + 20.0 + 11.0

            # Badge pill
            badge_label = STATE_BADGES.get(state, "LIVE")
            b_layout = self.pc.pango_cairo_create_layout(cr)
            self.pango.pango_layout_set_font_description(b_layout, self.font_badge)
            b_bytes = badge_label.encode("utf-8")
            self.pango.pango_layout_set_text(b_layout, b_bytes, len(b_bytes))
            bw, bh = ctypes.c_int(), ctypes.c_int()
            self.pango.pango_layout_get_pixel_size(b_layout, ctypes.byref(bw), ctypes.byref(bh))

            badge_x = indicator_end_x + 12.0
            badge_w = float(bw.value + 14)
            badge_h = float(bh.value + 8)
            badge_y = center_y - badge_h / 2.0

            self._rounded_rect(cr, badge_x, badge_y, badge_w, badge_h, 6.0)
            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 0.18)
            self.cairo.cairo_fill(cr)

            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 1.0)
            self.cairo.cairo_move_to(cr, badge_x + 7.0, badge_y + 4.0)
            self.pc.pango_cairo_show_layout(cr, b_layout)
            self.gobj.g_object_unref(b_layout)

            # Optional interactive action pills on the right (Clear + Re-paste)
            right_cursor = pill_x + pill_w - 14.0
            if can_clear:
                right_cursor, clear_rect = self._draw_action_pill(
                    cr,
                    CLEAR_LABEL,
                    right_cursor,
                    pill_y,
                    pill_h,
                    hovered=clear_hovered,
                    rgb=(0xF8 / 255.0, 0x71 / 255.0, 0x71 / 255.0),
                    text_rgb=(0xFE / 255.0, 0xCA / 255.0, 0xCA / 255.0),
                )
                right_cursor -= 8.0
            if can_repaste:
                right_cursor, repaste_rect = self._draw_action_pill(
                    cr,
                    REPASTE_LABEL,
                    right_cursor,
                    pill_y,
                    pill_h,
                    hovered=repaste_hovered,
                    rgb=(0x38 / 255.0, 0xBD / 255.0, 0xF8 / 255.0),
                    text_rgb=(0xBA / 255.0, 0xE6 / 255.0, 0xFD / 255.0),
                )
                right_cursor -= 8.0

            text_limit_right = right_cursor - 6.0 if (can_clear or can_repaste) else (pill_x + pill_w - 20.0)

            # Main text (wrapped up to 4 lines, start-elided so newest spoken tail stays visible)
            display_text = text if text else (hint if hint else "Listening...")
            text_x = badge_x + badge_w + 12.0
            max_text_w = max(80.0, text_limit_right - text_x)

            t_layout = self.pc.pango_cairo_create_layout(cr)
            font = (
                self.font_text_italic
                if (state == "listening" and text)
                else (self.font_text_bold if state == "committed" else self.font_text)
            )
            self.pango.pango_layout_set_font_description(t_layout, font)
            self.pango.pango_layout_set_width(t_layout, int(max_text_w * PANGO_SCALE))
            self.pango.pango_layout_set_wrap(t_layout, PANGO_WRAP_WORD_CHAR)
            self.pango.pango_layout_set_height(t_layout, -HUD_MAX_TEXT_LINES)
            self.pango.pango_layout_set_ellipsize(t_layout, PANGO_ELLIPSIZE_START)
            t_bytes = display_text.encode("utf-8")
            self.pango.pango_layout_set_text(t_layout, t_bytes, len(t_bytes))
            tw, th = ctypes.c_int(), ctypes.c_int()
            self.pango.pango_layout_get_pixel_size(t_layout, ctypes.byref(tw), ctypes.byref(th))

            if not text:
                tr, tg, tb = 0x94 / 255.0, 0xA3 / 255.0, 0xB8 / 255.0
            elif state == "listening":
                tr, tg, tb = 0xCB / 255.0, 0xD5 / 255.0, 0xE1 / 255.0
            else:
                tr, tg, tb = 0xF8 / 255.0, 0xFA / 255.0, 0xFC / 255.0

            self.cairo.cairo_set_source_rgba(cr, tr, tg, tb, 1.0)
            self.cairo.cairo_move_to(cr, text_x, center_y - th.value / 2.0)
            self.pc.pango_cairo_show_layout(cr, t_layout)
            self.gobj.g_object_unref(t_layout)

            self.cairo.cairo_surface_flush(surf)
            return clear_rect, repaste_rect, pill_box
        finally:
            self.cairo.cairo_destroy(cr)
            self.cairo.cairo_surface_destroy(surf)


class _ShmBuffer:
    def __init__(self, wl: WaylandHud, width: int, height: int) -> None:
        self.wl = wl
        self.width = width
        self.height = height
        self.stride = width * 4
        self.size = self.stride * height
        self.fd = os.memfd_create("deckvox-hud", os.MFD_CLOEXEC)
        os.ftruncate(self.fd, self.size)
        self.mm = mmap.mmap(self.fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.pool_id = wl.alloc_id()
        self.buf_id = wl.alloc_id()
        self.busy = False

        wl.send_with_fd(wl.shm_id, 0, struct.pack("<Ii", self.pool_id, self.size), self.fd)
        wl.send(
            self.pool_id,
            0,
            struct.pack("<IiiiiI", self.buf_id, 0, width, height, self.stride, WL_SHM_FORMAT_ARGB8888),
        )
        wl.send(self.pool_id, 1)
        wl.buffers[self.buf_id] = self

    def destroy(self) -> None:
        self.wl.buffers.pop(self.buf_id, None)
        try:
            self.wl.send(self.buf_id, 0)
        except Exception:
            pass
        try:
            self.mm.close()
        except Exception:
            pass
        try:
            os.close(self.fd)
        except Exception:
            pass


class WaylandHud:
    """Zero-polling Wayland LayerShell client driven by stdin JSON lines."""

    def __init__(self) -> None:
        disp = os.environ.get("WAYLAND_DISPLAY")
        rt = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        if not disp:
            raise RuntimeError("WAYLAND_DISPLAY is not set")
        sock_path = disp if os.path.isabs(disp) else os.path.join(rt, disp)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(sock_path)

        self.gfx = _CairoPango()
        self._next_id = 2
        self._free_ids: list[int] = []
        self._rx_buf = b""
        self.globals: dict[str, tuple[int, int]] = {}
        self.buffers: dict[int, _ShmBuffer] = {}
        self._pool_bufs: list[_ShmBuffer] = []

        self.compositor_id = 0
        self.shm_id = 0
        self.layer_shell_id = 0
        self.seat_id = 0
        self.pointer_id = 0
        self.touch_id = 0
        self.surface_id = 0
        self.layer_surface_id = 0
        self.configured = False
        self.closed = False

        pos_env = os.environ.get("DICTATION_HUD_POSITION", "top").strip().lower()
        self.position = "bottom" if pos_env == "bottom" else "top"
        self._mapped_position = self.position
        self.width = HUD_CANVAS_W
        self.height = HUD_CANVAS_H
        self.visible = False
        self.state = "idle"
        self.text = ""
        self.hint = ""
        self.rms_level = -1
        self.can_clear = False
        self.can_repaste = False
        self._clear_btn_rect: tuple[int, int, int, int] | None = None
        self._repaste_btn_rect: tuple[int, int, int, int] | None = None
        self._last_input_rects: tuple[tuple[int, int, int, int], ...] = ()
        self._last_pill_box: tuple[int, int, int, int] | None = None
        self._clear_hovered = False
        self._repaste_hovered = False
        self._pointer_in_surface = False
        self._pointer_x = -1.0
        self._pointer_y = -1.0
        self._needs_redraw = False
        self._pulse_t0 = time.monotonic()

        self._init_wayland()

    def alloc_id(self) -> int:
        if self._free_ids:
            return self._free_ids.pop()
        oid = self._next_id
        self._next_id += 1
        return oid

    def send(self, obj_id: int, opcode: int, payload: bytes = b"") -> None:
        self.sock.sendall(_pack_msg(obj_id, opcode, payload))

    def send_with_fd(self, obj_id: int, opcode: int, payload: bytes, fd: int) -> None:
        msg = _pack_msg(obj_id, opcode, payload)
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))]
        self.sock.sendmsg([msg], anc)

    def _roundtrip(self) -> None:
        cb_id = self.alloc_id()
        self.send(WL_DISPLAY_ID, 0, struct.pack("<I", cb_id))
        done = False
        while not done and not self.closed:
            for oid, op, payload in self._read_events():
                if oid == cb_id and op == 0:
                    done = True
                else:
                    self._dispatch(oid, op, payload)

    def _read_events(self) -> list[tuple[int, int, bytes]]:
        data = self.sock.recv(8192)
        if not data:
            self.closed = True
            return []
        self._rx_buf += data
        events: list[tuple[int, int, bytes]] = []
        while len(self._rx_buf) >= 8:
            oid, sz_op = struct.unpack_from("<II", self._rx_buf, 0)
            sz = sz_op >> 16
            op = sz_op & 0xFFFF
            if sz < 8:
                # Corrupt stream: no valid frame boundary exists. Treat as fatal/closed
                # (rather than wedging forever on unconsumed bytes) so the daemon's
                # exit-based fallback to the QML HUD engages.
                self.closed = True
                self._rx_buf = b""
                break
            if len(self._rx_buf) < sz:
                break
            events.append((oid, op, self._rx_buf[8:sz]))
            self._rx_buf = self._rx_buf[sz:]
        return events

    def _dispatch(self, oid: int, op: int, payload: bytes) -> None:
        # Every payload is length-checked before unpacking: a truncated/malformed
        # message must never raise struct.error out of the event loop.
        if oid == WL_DISPLAY_ID and op == 0:
            if len(payload) < 12:
                return
            err_obj, code, slen = struct.unpack_from("<III", payload, 0)
            msg = payload[12 : 12 + max(0, slen - 1)].decode(errors="ignore")
            raise RuntimeError(f"Wayland protocol error on obj={err_obj} code={code}: {msg}")
        if oid == WL_DISPLAY_ID and op == 1:
            if len(payload) < 4:
                return
            deleted_id = struct.unpack_from("<I", payload, 0)[0]
            if deleted_id >= 2 and len(self._free_ids) < 256:
                self._free_ids.append(deleted_id)
            return
        if oid == self._registry_id and op == 0:
            if len(payload) < 8:
                return
            name, slen = struct.unpack_from("<II", payload, 0)
            ver_off = 8 + ((slen + 3) & ~3)
            if slen == 0 or ver_off + 4 > len(payload):
                return
            iface = payload[8 : 8 + max(0, slen - 1)].decode(errors="ignore")
            ver = struct.unpack_from("<I", payload, ver_off)[0]
            self.globals[iface] = (name, ver)
        elif oid == self.layer_surface_id and op == 0:
            if len(payload) < 12:
                return
            serial, _w, _h = struct.unpack_from("<III", payload, 0)
            self.send(self.layer_surface_id, 6, struct.pack("<I", serial))
            self.configured = True
        elif oid == self.layer_surface_id and op == 1:
            self.closed = True
        elif oid in self.buffers and op == 0:
            self.buffers[oid].busy = False
        elif oid == self.seat_id and op == 0 and len(payload) >= 4:
            caps = struct.unpack_from("<I", payload, 0)[0]
            if (caps & WL_SEAT_CAP_POINTER) and self.pointer_id == 0:
                self.pointer_id = self.alloc_id()
                self.send(self.seat_id, 0, struct.pack("<I", self.pointer_id))
            if (caps & WL_SEAT_CAP_TOUCH) and self.touch_id == 0:
                self.touch_id = self.alloc_id()
                self.send(self.seat_id, 2, struct.pack("<I", self.touch_id))
        elif oid == self.pointer_id:
            if op == 0 and len(payload) >= 16:  # enter
                _serial, surf, fx, fy = struct.unpack_from("<IIii", payload, 0)
                self._pointer_in_surface = surf == self.surface_id
                self._pointer_x = fx / 256.0
                self._pointer_y = fy / 256.0
                self._update_hover()
            elif op == 1:  # leave
                self._pointer_in_surface = False
                self._update_hover()
            elif op == 2 and len(payload) >= 12:  # motion
                _t, fx, fy = struct.unpack_from("<Iii", payload, 0)
                self._pointer_x = fx / 256.0
                self._pointer_y = fy / 256.0
                self._update_hover()
            elif op == 3 and len(payload) >= 16:  # button
                _serial, _t, btn, st = struct.unpack_from("<IIII", payload, 0)
                if btn == BTN_LEFT and st == 1 and self._pointer_in_surface:
                    if self.can_clear and self._point_in_clear_btn(self._pointer_x, self._pointer_y):
                        self._trigger_clear()
                    elif getattr(self, "can_repaste", False) and self._point_in_repaste_btn(
                        self._pointer_x, self._pointer_y
                    ):
                        self._trigger_repaste()
        elif oid == self.touch_id and op == 0 and len(payload) >= 24:  # touch_down
            _serial, _t, surf, _tid, fx, fy = struct.unpack_from("<IIIiii", payload, 0)
            if surf == self.surface_id:
                tx, ty = fx / 256.0, fy / 256.0
                if self.can_clear and self._point_in_clear_btn(tx, ty):
                    self._trigger_clear()
                elif getattr(self, "can_repaste", False) and self._point_in_repaste_btn(tx, ty):
                    self._trigger_repaste()

    @staticmethod
    def _point_in_padded_rect(rect: tuple[int, int, int, int] | None, x: float, y: float) -> bool:
        if rect is None:
            return False
        bx, by, bw, bh = rect
        return (bx - HIT_SLOP_PX) <= x <= (bx + bw + HIT_SLOP_PX) and (
            by - HIT_SLOP_PX
        ) <= y <= (by + bh + HIT_SLOP_PX)

    def _point_in_clear_btn(self, x: float, y: float) -> bool:
        return self._point_in_padded_rect(self._clear_btn_rect, x, y)

    def _point_in_repaste_btn(self, x: float, y: float) -> bool:
        return self._point_in_padded_rect(getattr(self, "_repaste_btn_rect", None), x, y)

    def _update_hover(self) -> None:
        now_clear = (
            self.can_clear
            and self._pointer_in_surface
            and self._point_in_clear_btn(self._pointer_x, self._pointer_y)
        )
        now_repaste = (
            getattr(self, "can_repaste", False)
            and self._pointer_in_surface
            and self._point_in_repaste_btn(self._pointer_x, self._pointer_y)
        )
        old_repaste = getattr(self, "_repaste_hovered", False)
        if now_clear != self._clear_hovered or now_repaste != old_repaste:
            self._clear_hovered = now_clear
            self._repaste_hovered = now_repaste
            self._needs_redraw = True

    def _emit_action(self, action_name: str) -> None:
        try:
            sys.stdout.write(json.dumps({"action": action_name}) + "\n")
            sys.stdout.flush()
        except OSError:
            pass

    def _trigger_clear(self) -> None:
        self._emit_action("clear_last")
        self.can_clear = False
        self._clear_hovered = False
        self._needs_redraw = True

    def _trigger_repaste(self) -> None:
        self._emit_action("paste_last")
        self._repaste_hovered = False
        self._needs_redraw = True

    def _set_input_regions(self, rects: tuple[tuple[int, int, int, int], ...]) -> None:
        """Register exact padded interactive rectangles on wl_surface (empty = 100% click-through)."""
        if self.surface_id == 0:
            return
        region_id = self.alloc_id()
        self.send(self.compositor_id, 1, struct.pack("<I", region_id))
        for rx, ry, rw, rh in rects:
            self.send(region_id, 1, struct.pack("<iiii", rx, ry, rw, rh))
        self.send(self.surface_id, 5, struct.pack("<I", region_id))
        self.send(region_id, 0)
        self._last_input_rects = rects

    def _bind(self, iface: str, max_ver: int) -> int:
        if iface not in self.globals:
            raise RuntimeError(f"Wayland compositor does not support {iface}")
        name, ver = self.globals[iface]
        use_ver = min(ver, max_ver)
        oid = self.alloc_id()
        payload = struct.pack("<I", name) + _pack_wl_str(iface) + struct.pack("<II", use_ver, oid)
        self.send(self._registry_id, 0, payload)
        return oid

    def _init_wayland(self) -> None:
        self._registry_id = self.alloc_id()
        self.send(WL_DISPLAY_ID, 1, struct.pack("<I", self._registry_id))
        self._roundtrip()

        self.compositor_id = self._bind("wl_compositor", 4)
        self.shm_id = self._bind("wl_shm", 1)
        self.layer_shell_id = self._bind("zwlr_layer_shell_v1", 4)
        if "wl_seat" in self.globals:
            self.seat_id = self._bind("wl_seat", 5)
            self._roundtrip()

    def _apply_anchor_and_margin(self) -> None:
        if self.layer_surface_id == 0:
            return
        if self.position == "bottom":
            self.send(self.layer_surface_id, 1, struct.pack("<I", ZWLR_ANCHOR_BOTTOM))
            self.send(self.layer_surface_id, 3, struct.pack("<iiii", 0, 0, HUD_BOTTOM_MARGIN, 0))
        else:
            self.send(self.layer_surface_id, 1, struct.pack("<I", ZWLR_ANCHOR_TOP))
            self.send(self.layer_surface_id, 3, struct.pack("<iiii", HUD_TOP_MARGIN, 0, 0, 0))
        self._mapped_position = self.position

    def _map_surface(self) -> None:
        if self.surface_id != 0:
            return
        self.configured = False
        self.width = HUD_CANVAS_W
        self.height = HUD_CANVAS_H
        self.surface_id = self.alloc_id()
        self.send(self.compositor_id, 0, struct.pack("<I", self.surface_id))
        self._set_input_regions(())

        self.layer_surface_id = self.alloc_id()
        payload = (
            struct.pack("<IIII", self.layer_surface_id, self.surface_id, 0, ZWLR_LAYER_OVERLAY)
            + _pack_wl_str("deckvox-hud")
        )
        self.send(self.layer_shell_id, 0, payload)
        self._apply_anchor_and_margin()
        self.send(self.layer_surface_id, 2, struct.pack("<i", -1))
        self.send(self.layer_surface_id, 4, struct.pack("<I", ZWLR_KB_NONE))
        self.send(self.layer_surface_id, 0, struct.pack("<II", self.width, self.height))
        self.send(self.surface_id, 6)
        self._roundtrip()

    def _unmap_surface(self) -> None:
        if self.layer_surface_id != 0:
            try:
                self.send(self.layer_surface_id, 7)
            except Exception:
                pass
            self.layer_surface_id = 0
        if self.surface_id != 0:
            try:
                self.send(self.surface_id, 0)
            except Exception:
                pass
            self.surface_id = 0
        self.configured = False
        self._clear_btn_rect = None
        self._repaste_btn_rect = None
        self._last_input_rects = ()
        self._last_pill_box = None
        self._clear_hovered = False
        self._repaste_hovered = False
        self._pointer_in_surface = False
        self._clear_buffers()

    def _clear_buffers(self) -> None:
        for b in self._pool_bufs:
            b.destroy()
        self._pool_bufs.clear()

    def _acquire_buffer(self, w: int, h: int) -> _ShmBuffer | None:
        if self._pool_bufs and (self._pool_bufs[0].width != w or self._pool_bufs[0].height != h):
            self._clear_buffers()
        for b in self._pool_bufs:
            if not b.busy:
                return b
        if len(self._pool_bufs) < 2:
            b = _ShmBuffer(self, w, h)
            self._pool_bufs.append(b)
            return b
        # Both pool buffers are still compositor-busy: defer the redraw instead of
        # redrawing into (and re-attaching) a buffer the compositor has not released.
        return None

    def _redraw(self) -> None:
        if not self.visible:
            self._unmap_surface()
            return

        if self.surface_id == 0:
            self._map_surface()
        elif self.position != self._mapped_position:
            self._apply_anchor_and_margin()

        if self.closed or not self.configured:
            if not self.closed:
                self._needs_redraw = True
            return

        show_rms = self.rms_level >= 0 and self.state in ("listening", "speaking")
        pill_w, pill_h = self.gfx.measure_pill(
            self.state,
            self.text,
            self.hint,
            can_clear=self.can_clear,
            can_repaste=self.can_repaste,
            show_rms=show_rms,
        )

        if self.state in PULSING_STATES and not show_rms:
            period = 0.48 if self.state == "speaking" else 1.10
            phase = ((time.monotonic() - self._pulse_t0) / period) * 2.0 * math.pi
            dot_alpha = 0.65 + 0.35 * math.cos(phase)
        else:
            dot_alpha = 1.0

        buf = self._acquire_buffer(self.width, self.height)
        if buf is None:
            # Deferral must reschedule: run() re-checks _needs_redraw after the next
            # Wayland batch (the buffer release that frees a pool buffer).
            self._needs_redraw = True
            return
        self._clear_btn_rect, self._repaste_btn_rect, pill_box = self.gfx.render(
            buf.mm,
            self.width,
            self.height,
            pill_w,
            pill_h,
            self.position != "bottom",
            self.state,
            self.text,
            self.hint,
            dot_alpha,
            rms_level=self.rms_level,
            can_clear=self.can_clear,
            clear_hovered=self._clear_hovered,
            can_repaste=self.can_repaste,
            repaste_hovered=self._repaste_hovered,
        )

        padded_rects: list[tuple[int, int, int, int]] = []
        for raw_rect in (self._repaste_btn_rect, self._clear_btn_rect):
            padded = pad_hit_rect(raw_rect, max_w=self.width, max_h=self.height)
            if padded is not None:
                padded_rects.append(padded)
        rects_tuple = tuple(padded_rects)
        if rects_tuple != self._last_input_rects:
            self._set_input_regions(rects_tuple)

        # Compute minimal damage union of old and current pill boxes
        if self._last_pill_box is not None:
            ox, oy, ow, oh = self._last_pill_box
            nx, ny, nw, nh = pill_box
            dx0 = max(0, min(ox, nx) - 2)
            dy0 = max(0, min(oy, ny) - 2)
            dx1 = min(self.width, max(ox + ow, nx + nw) + 2)
            dy1 = min(self.height, max(oy + oh, ny + nh) + 2)
            dmg = (dx0, dy0, max(1, dx1 - dx0), max(1, dy1 - dy0))
        else:
            dmg = (0, 0, self.width, self.height)
        self._last_pill_box = pill_box

        buf.busy = True
        self.send(self.surface_id, 1, struct.pack("<Iii", buf.buf_id, 0, 0))
        self.send(self.surface_id, 2, struct.pack("<iiii", *dmg))
        self.send(self.surface_id, 6)
        # Successful attach consumes any pending deferred-redraw flag (setters live only
        # in _redraw's deferral branches; release/configure events wake run() to retry).
        self._needs_redraw = False

    @staticmethod
    def _safe_text(value: object) -> str:
        """Coerce to str and replace lone surrogates (which crash later UTF-8 encodes)."""
        text = str(value or "")
        return text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")

    def apply_state(self, data: dict[str, object]) -> None:
        was_visible = self.visible
        self.visible = bool(data.get("visible", False))
        self.state = self._safe_text(data.get("state") or "idle")
        self.text = self._safe_text(data.get("text") or "")
        self.hint = self._safe_text(data.get("hint") or "")
        self.can_clear = bool(data.get("can_clear", False))
        self.can_repaste = bool(data.get("can_repaste", False))
        raw_rms = data.get("rms")
        # json.loads accepts NaN/Infinity tokens; int() on those raises — reject non-finite.
        # Huge ints (10**400) overflow math.isfinite's float conversion — range-check ints directly.
        if isinstance(raw_rms, bool):
            self.rms_level = -1
        elif isinstance(raw_rms, int):
            self.rms_level = raw_rms if -(2**31) <= raw_rms < 2**31 else -1
        elif isinstance(raw_rms, float) and math.isfinite(raw_rms):
            self.rms_level = int(raw_rms)
        else:
            self.rms_level = -1
        pos = str(data.get("position") or "").strip().lower()
        if pos in ("top", "bottom"):
            self.position = pos
        if not self.can_clear:
            self._clear_hovered = False
        if not self.can_repaste:
            self._repaste_hovered = False
        if self.visible and not was_visible:
            self._pulse_t0 = time.monotonic()
        self._redraw()

    def run(self) -> None:
        wl_fd = self.sock.fileno()
        in_fd = sys.stdin.fileno()
        os.set_blocking(in_fd, False)
        in_buf = b""
        pulse_interval = 0.05
        next_pulse = time.monotonic() + pulse_interval

        while not self.closed:
            show_rms = self.rms_level >= 0 and self.state in ("listening", "speaking")
            pulsing = self.visible and (self.state in PULSING_STATES) and not show_rms
            timeout = max(0.0, next_pulse - time.monotonic()) if pulsing else None
            r, _, _ = select.select([wl_fd, in_fd], [], [], timeout)

            if wl_fd in r:
                for oid, op, payload in self._read_events():
                    self._dispatch(oid, op, payload)
                if self.closed:
                    break
                if self._needs_redraw:
                    self._needs_redraw = False
                    self._redraw()

            if in_fd in r:
                try:
                    chunk = os.read(in_fd, 4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    # EOF: honor a final unterminated line instead of discarding it.
                    if in_buf.strip():
                        try:
                            parsed = json.loads(in_buf.decode("utf-8", errors="replace"))
                            if isinstance(parsed, dict):
                                self.apply_state(parsed)
                        except Exception:
                            pass
                    break
                in_buf += chunk
                latest: dict[str, object] | None = None
                while b"\n" in in_buf:
                    line, in_buf = in_buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        parsed = json.loads(line.decode("utf-8"))
                        if isinstance(parsed, dict):
                            latest = parsed
                    except Exception:
                        pass
                if latest is not None:
                    self.apply_state(latest)
                    next_pulse = time.monotonic() + pulse_interval

            if pulsing and time.monotonic() >= next_pulse:
                self._redraw()
                next_pulse = time.monotonic() + pulse_interval

    def close(self) -> None:
        self._unmap_surface()
        self.gfx.close()
        try:
            self.sock.close()
        except Exception:
            pass


def main() -> None:
    try:
        hud = WaylandHud()
    except (RuntimeError, OSError) as exc:
        print(f"wayland_hud: cannot start ({exc})", file=sys.stderr)
        raise SystemExit(1) from exc

    def _on_signal(_signum: int, _frame: object) -> None:
        hud.closed = True
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        hud.run()
    finally:
        hud.close()


if __name__ == "__main__":
    main()
