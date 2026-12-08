#!/usr/bin/env python3
"""Ultra-lightweight, zero-polling Wayland LayerShell HUD for Deckvox.

Speaks the Wayland wire protocol (wl_compositor, wl_shm, wl_seat, zwlr_layer_shell_v1)
directly over the compositor Unix socket and renders multi-line wrapped pills via system
libcairo + libpangocairo (ctypes). Zero compilation, zero external Python dependencies,
zero GPU/Mesa overhead, zero SSD cache writes, and ~25 MB RSS (vs ~166 MB for OpenGL qml6).

IPC protocol:
  Reads newline-delimited JSON objects from stdin:
    {"visible": true, "state": "committed", "text": "Hello", "hint": "", "can_clear": true}
  Writes newline-delimited action events to stdout when interactive pills are clicked/tapped:
    {"action": "clear_last"}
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
ZWLR_ANCHOR_BOTTOM = 2
ZWLR_KB_NONE = 0
WL_SEAT_CAP_POINTER = 1
WL_SEAT_CAP_TOUCH = 4
BTN_LEFT = 0x110
CLEAR_LABEL = "✕ Clear"

# Cairo / Pango constants
CAIRO_FORMAT_ARGB32 = 0
CAIRO_OPERATOR_CLEAR = 0
CAIRO_OPERATOR_OVER = 2
PANGO_SCALE = 1024
PANGO_ELLIPSIZE_START = 1
PANGO_WRAP_WORD_CHAR = 2
HUD_MAX_TEXT_WIDTH = 740
HUD_MAX_TEXT_LINES = 4

PULSING_STATES = frozenset({"loading", "listening", "speaking", "polishing"})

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
        self.font_text = self.pango.pango_font_description_from_string(b"Sans Medium 12")
        self.font_text_italic = self.pango.pango_font_description_from_string(b"Sans Italic 12")
        self.font_text_bold = self.pango.pango_font_description_from_string(b"Sans SemiBold 12")

    def close(self) -> None:
        for attr in ("font_badge", "font_text", "font_text_italic", "font_text_bold"):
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

    def _measure_clear_btn(self, cr: int) -> tuple[int, int]:
        c_layout = self.pc.pango_cairo_create_layout(cr)
        self.pango.pango_layout_set_font_description(c_layout, self.font_badge)
        c_bytes = CLEAR_LABEL.encode("utf-8")
        self.pango.pango_layout_set_text(c_layout, c_bytes, len(c_bytes))
        cw, ch = ctypes.c_int(), ctypes.c_int()
        self.pango.pango_layout_get_pixel_size(c_layout, ctypes.byref(cw), ctypes.byref(ch))
        self.gobj.g_object_unref(c_layout)
        return int(cw.value + 18), max(26, int(ch.value + 10))

    def measure_pill(self, state: str, text: str, hint: str, can_clear: bool = False) -> tuple[int, int]:
        """Compute desired (width, height) in logical pixels for the current HUD state."""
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

            clear_extra = 0
            clear_h = 0
            if can_clear:
                cw, clear_h = self._measure_clear_btn(cr)
                clear_extra = 12 + cw

            badge_w = bw.value + 14
            max_text_w = min(HUD_MAX_TEXT_WIDTH, 960 - (22 + 11 + 12 + badge_w + 12 + clear_extra + 22))
            max_text_w = max(160, max_text_w)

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
            # Left pad 22 + dot 11 + gap 12 + badge_w + gap 12 + text_w + optional clear pill + right pad 22
            total_w = max(300, min(960, 22 + 11 + 12 + badge_w + 12 + text_w + clear_extra + 22))
            total_h = max(54, min(220, max(bh.value + 10, th.value, clear_h) + 28))
            return int(total_w), int(total_h)
        finally:
            self.cairo.cairo_destroy(cr)
            self.cairo.cairo_surface_destroy(surf)

    def render(
        self,
        buf: mmap.mmap,
        width: int,
        height: int,
        state: str,
        text: str,
        hint: str,
        dot_alpha: float,
        can_clear: bool = False,
        clear_hovered: bool = False,
    ) -> tuple[int, int, int, int] | None:
        stride = width * 4
        c_buf = (ctypes.c_ubyte * (stride * height)).from_buffer(buf)
        surf = self.cairo.cairo_image_surface_create_for_data(
            c_buf, CAIRO_FORMAT_ARGB32, width, height, stride
        )
        cr = self.cairo.cairo_create(surf)
        clear_rect: tuple[int, int, int, int] | None = None
        try:
            # Clear to full transparency
            self.cairo.cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR)
            self.cairo.cairo_paint(cr)
            self.cairo.cairo_set_operator(cr, CAIRO_OPERATOR_OVER)

            ar, ag, ab = STATE_ACCENTS.get(state, DEFAULT_ACCENT)

            # Pill background (#EB11151E) + accent border
            self._rounded_rect(cr, 1.0, 1.0, width - 2.0, height - 2.0, 18.0)
            self.cairo.cairo_set_source_rgba(cr, 0x11 / 255.0, 0x15 / 255.0, 0x1E / 255.0, 0xEB / 255.0)
            self.cairo.cairo_fill_preserve(cr)
            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 0.72)
            self.cairo.cairo_set_line_width(cr, 1.5)
            self.cairo.cairo_stroke(cr)

            # Pulsing status dot
            dot_x = 22.0 + 5.5
            dot_y = height / 2.0
            self.cairo.cairo_new_sub_path(cr)
            self.cairo.cairo_arc(cr, dot_x, dot_y, 5.5, 0.0, 2.0 * math.pi)
            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, max(0.25, min(1.0, dot_alpha)))
            self.cairo.cairo_fill(cr)

            # Badge pill
            badge_label = STATE_BADGES.get(state, "LIVE")
            b_layout = self.pc.pango_cairo_create_layout(cr)
            self.pango.pango_layout_set_font_description(b_layout, self.font_badge)
            b_bytes = badge_label.encode("utf-8")
            self.pango.pango_layout_set_text(b_layout, b_bytes, len(b_bytes))
            bw, bh = ctypes.c_int(), ctypes.c_int()
            self.pango.pango_layout_get_pixel_size(b_layout, ctypes.byref(bw), ctypes.byref(bh))

            badge_x = 22.0 + 11.0 + 12.0
            badge_w = float(bw.value + 14)
            badge_h = float(bh.value + 8)
            badge_y = (height - badge_h) / 2.0

            self._rounded_rect(cr, badge_x, badge_y, badge_w, badge_h, 6.0)
            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 0.18)
            self.cairo.cairo_fill(cr)

            self.cairo.cairo_set_source_rgba(cr, ar, ag, ab, 1.0)
            self.cairo.cairo_move_to(cr, badge_x + 7.0, badge_y + 4.0)
            self.pc.pango_cairo_show_layout(cr, b_layout)
            self.gobj.g_object_unref(b_layout)

            # Optional interactive Clear pill on the right
            right_reserved = 22.0
            if can_clear:
                c_layout = self.pc.pango_cairo_create_layout(cr)
                self.pango.pango_layout_set_font_description(c_layout, self.font_badge)
                c_bytes = CLEAR_LABEL.encode("utf-8")
                self.pango.pango_layout_set_text(c_layout, c_bytes, len(c_bytes))
                cw, ch = ctypes.c_int(), ctypes.c_int()
                self.pango.pango_layout_get_pixel_size(c_layout, ctypes.byref(cw), ctypes.byref(ch))

                btn_w = float(cw.value + 18)
                btn_h = float(max(26, ch.value + 10))
                btn_x = width - 16.0 - btn_w
                btn_y = (height - btn_h) / 2.0
                right_reserved = (width - btn_x) + 12.0
                clear_rect = (int(btn_x), int(btn_y), int(math.ceil(btn_w)), int(math.ceil(btn_h)))

                self._rounded_rect(cr, btn_x, btn_y, btn_w, btn_h, btn_h / 2.0)
                fill_a = 0.30 if clear_hovered else 0.16
                self.cairo.cairo_set_source_rgba(cr, 0xF8 / 255.0, 0x71 / 255.0, 0x71 / 255.0, fill_a)
                self.cairo.cairo_fill_preserve(cr)
                self.cairo.cairo_set_source_rgba(cr, 0xF8 / 255.0, 0x71 / 255.0, 0x71 / 255.0, 0.55)
                self.cairo.cairo_set_line_width(cr, 1.0)
                self.cairo.cairo_stroke(cr)

                self.cairo.cairo_set_source_rgba(cr, 0xFE / 255.0, 0xCA / 255.0, 0xCA / 255.0, 1.0)
                self.cairo.cairo_move_to(cr, btn_x + 9.0, btn_y + (btn_h - ch.value) / 2.0)
                self.pc.pango_cairo_show_layout(cr, c_layout)
                self.gobj.g_object_unref(c_layout)

            # Main text (left-elided so the newest spoken tail stays visible)
            display_text = text if text else (hint if hint else "Listening...")
            text_x = badge_x + badge_w + 12.0
            max_text_w = max(80.0, width - text_x - right_reserved)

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
            self.cairo.cairo_move_to(cr, text_x, (height - th.value) / 2.0)
            self.pc.pango_cairo_show_layout(cr, t_layout)
            self.gobj.g_object_unref(t_layout)

            self.cairo.cairo_surface_flush(surf)
            return clear_rect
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

        # wl_shm.create_pool(id, fd, size)
        wl.send_with_fd(wl.shm_id, 0, struct.pack("<Ii", self.pool_id, self.size), self.fd)
        # wl_shm_pool.create_buffer(id, offset, width, height, stride, format)
        wl.send(
            self.pool_id,
            0,
            struct.pack("<IiiiiI", self.buf_id, 0, width, height, self.stride, WL_SHM_FORMAT_ARGB8888),
        )
        # Pool can be destroyed immediately after buffer creation per Wayland spec
        wl.send(self.pool_id, 1)
        wl.buffers[self.buf_id] = self

    def destroy(self) -> None:
        self.wl.buffers.pop(self.buf_id, None)
        try:
            self.wl.send(self.buf_id, 0)  # wl_buffer.destroy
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
        rt = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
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

        self.width = 320
        self.height = 54
        self.visible = False
        self.state = "idle"
        self.text = ""
        self.hint = ""
        self.can_clear = False
        self._clear_btn_rect: tuple[int, int, int, int] | None = None
        self._last_input_rect: tuple[int, int, int, int] | None = None
        self._clear_hovered = False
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
            if sz < 8 or len(self._rx_buf) < sz:
                break
            events.append((oid, op, self._rx_buf[8:sz]))
            self._rx_buf = self._rx_buf[sz:]
        return events

    def _dispatch(self, oid: int, op: int, payload: bytes) -> None:
        if oid == WL_DISPLAY_ID and op == 0:
            err_obj, code, slen = struct.unpack_from("<III", payload, 0)
            msg = payload[12 : 12 + max(0, slen - 1)].decode(errors="ignore")
            raise RuntimeError(f"Wayland protocol error on obj={err_obj} code={code}: {msg}")
        if oid == WL_DISPLAY_ID and op == 1:
            deleted_id = struct.unpack_from("<I", payload, 0)[0]
            if deleted_id >= 2 and len(self._free_ids) < 256:
                self._free_ids.append(deleted_id)
            return
        if oid == self._registry_id and op == 0:
            name, slen = struct.unpack_from("<II", payload, 0)
            iface = payload[8 : 8 + max(0, slen - 1)].decode(errors="ignore")
            ver = struct.unpack_from("<I", payload, 8 + ((slen + 3) & ~3))[0]
            self.globals[iface] = (name, ver)
        elif oid == self.layer_surface_id and op == 0:
            serial, _w, _h = struct.unpack_from("<III", payload, 0)
            self.send(self.layer_surface_id, 6, struct.pack("<I", serial))  # ack_configure
            self.configured = True
        elif oid == self.layer_surface_id and op == 1:
            self.closed = True
        elif oid in self.buffers and op == 0:
            self.buffers[oid].busy = False
        elif oid == self.seat_id and op == 0 and len(payload) >= 4:
            caps = struct.unpack_from("<I", payload, 0)[0]
            if (caps & WL_SEAT_CAP_POINTER) and self.pointer_id == 0:
                self.pointer_id = self.alloc_id()
                self.send(self.seat_id, 0, struct.pack("<I", self.pointer_id))  # get_pointer
            if (caps & WL_SEAT_CAP_TOUCH) and self.touch_id == 0:
                self.touch_id = self.alloc_id()
                self.send(self.seat_id, 2, struct.pack("<I", self.touch_id))  # get_touch
        elif oid == self.pointer_id:
            if op == 0 and len(payload) >= 16:  # enter(serial, surface, sx, sy)
                _serial, surf, fx, fy = struct.unpack_from("<IIii", payload, 0)
                self._pointer_in_surface = surf == self.surface_id
                self._pointer_x = fx / 256.0
                self._pointer_y = fy / 256.0
                self._update_hover()
            elif op == 1:  # leave
                self._pointer_in_surface = False
                self._update_hover()
            elif op == 2 and len(payload) >= 12:  # motion(time, sx, sy)
                _t, fx, fy = struct.unpack_from("<Iii", payload, 0)
                self._pointer_x = fx / 256.0
                self._pointer_y = fy / 256.0
                self._update_hover()
            elif op == 3 and len(payload) >= 16:  # button(serial, time, button, state)
                _serial, _t, btn, st = struct.unpack_from("<IIII", payload, 0)
                if (
                    btn == BTN_LEFT
                    and st == 1
                    and self.can_clear
                    and self._pointer_in_surface
                    and self._point_in_clear_btn(self._pointer_x, self._pointer_y)
                ):
                    self._trigger_clear()
        elif oid == self.touch_id and op == 0 and len(payload) >= 24:  # down(serial, time, surf, id, x, y)
            _serial, _t, surf, _tid, fx, fy = struct.unpack_from("<IIIiii", payload, 0)
            if surf == self.surface_id and self.can_clear and self._point_in_clear_btn(fx / 256.0, fy / 256.0):
                self._trigger_clear()

    def _point_in_clear_btn(self, x: float, y: float) -> bool:
        rect = self._clear_btn_rect
        if rect is None:
            return False
        bx, by, bw, bh = rect
        return (bx - 4) <= x <= (bx + bw + 4) and (by - 4) <= y <= (by + bh + 4)

    def _update_hover(self) -> None:
        now_hovered = (
            self.can_clear
            and self._pointer_in_surface
            and self._point_in_clear_btn(self._pointer_x, self._pointer_y)
        )
        if now_hovered != self._clear_hovered:
            self._clear_hovered = now_hovered
            self._needs_redraw = True

    def _trigger_clear(self) -> None:
        try:
            sys.stdout.write(json.dumps({"action": "clear_last"}) + "\n")
            sys.stdout.flush()
        except OSError:
            pass
        self.can_clear = False
        self._clear_hovered = False
        self._needs_redraw = True

    def _set_input_region(self, rect: tuple[int, int, int, int] | None) -> None:
        if self.surface_id == 0:
            return
        region_id = self.alloc_id()
        self.send(self.compositor_id, 1, struct.pack("<I", region_id))  # create_region
        if rect is not None:
            rx, ry, rw, rh = rect
            self.send(region_id, 1, struct.pack("<iiii", rx, ry, rw, rh))  # wl_region.add
        self.send(self.surface_id, 5, struct.pack("<I", region_id))  # set_input_region
        self.send(region_id, 0)  # wl_region.destroy
        self._last_input_rect = rect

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

    def _map_surface(self) -> None:
        if self.surface_id != 0:
            return
        self.configured = False
        # Create surface with empty input region by default (click-through except Clear pill)
        self.surface_id = self.alloc_id()
        self.send(self.compositor_id, 0, struct.pack("<I", self.surface_id))
        self._set_input_region(None)

        # Create overlay layer surface anchored to bottom center
        self.layer_surface_id = self.alloc_id()
        payload = (
            struct.pack("<IIII", self.layer_surface_id, self.surface_id, 0, ZWLR_LAYER_OVERLAY)
            + _pack_wl_str("deckvox-hud")
        )
        self.send(self.layer_shell_id, 0, payload)
        self.send(self.layer_surface_id, 1, struct.pack("<I", ZWLR_ANCHOR_BOTTOM))  # set_anchor
        self.send(self.layer_surface_id, 2, struct.pack("<i", -1))  # set_exclusive_zone
        self.send(self.layer_surface_id, 3, struct.pack("<iiii", 0, 0, 34, 0))  # set_margin
        self.send(self.layer_surface_id, 4, struct.pack("<I", ZWLR_KB_NONE))  # set_keyboard_interactivity
        self.send(self.layer_surface_id, 0, struct.pack("<II", self.width, self.height))  # set_size
        self.send(self.surface_id, 6)  # commit (initial configure)
        self._roundtrip()

    def _unmap_surface(self) -> None:
        if self.layer_surface_id != 0:
            try:
                self.send(self.layer_surface_id, 7)  # zwlr_layer_surface_v1.destroy
            except Exception:
                pass
            self.layer_surface_id = 0
        if self.surface_id != 0:
            try:
                self.send(self.surface_id, 0)  # wl_surface.destroy
            except Exception:
                pass
            self.surface_id = 0
        self.configured = False
        self._clear_btn_rect = None
        self._last_input_rect = None
        self._clear_hovered = False
        self._pointer_in_surface = False
        self._clear_buffers()

    def _clear_buffers(self) -> None:
        for b in self._pool_bufs:
            b.destroy()
        self._pool_bufs.clear()

    def _acquire_buffer(self, w: int, h: int) -> _ShmBuffer:
        if self._pool_bufs and (self._pool_bufs[0].width != w or self._pool_bufs[0].height != h):
            self._clear_buffers()
        for b in self._pool_bufs:
            if not b.busy:
                return b
        if len(self._pool_bufs) < 2:
            b = _ShmBuffer(self, w, h)
            self._pool_bufs.append(b)
            return b
        # Fallback if compositor hasn't released yet
        return self._pool_bufs[0]

    def _redraw(self) -> None:
        if not self.visible:
            self._unmap_surface()
            return

        new_w, new_h = self.gfx.measure_pill(self.state, self.text, self.hint, can_clear=self.can_clear)
        if self.surface_id == 0:
            self.width, self.height = new_w, new_h
            self._map_surface()
        elif new_w != self.width or new_h != self.height:
            self.width, self.height = new_w, new_h
            self.send(self.layer_surface_id, 0, struct.pack("<II", self.width, self.height))
            self.send(self.surface_id, 6)
            self._roundtrip()

        if self.closed or not self.configured:
            return

        if self.state in PULSING_STATES:
            period = 0.48 if self.state == "speaking" else 1.10
            phase = ((time.monotonic() - self._pulse_t0) / period) * 2.0 * math.pi
            dot_alpha = 0.65 + 0.35 * math.cos(phase)
        else:
            dot_alpha = 1.0

        buf = self._acquire_buffer(self.width, self.height)
        self._clear_btn_rect = self.gfx.render(
            buf.mm,
            self.width,
            self.height,
            self.state,
            self.text,
            self.hint,
            dot_alpha,
            can_clear=self.can_clear,
            clear_hovered=self._clear_hovered,
        )
        if self._clear_btn_rect != self._last_input_rect:
            self._set_input_region(self._clear_btn_rect)
        buf.busy = True
        self.send(self.surface_id, 1, struct.pack("<Iii", buf.buf_id, 0, 0))  # attach
        self.send(self.surface_id, 2, struct.pack("<iiii", 0, 0, self.width, self.height))  # damage
        self.send(self.surface_id, 6)  # commit

    def apply_state(self, data: dict[str, object]) -> None:
        was_visible = self.visible
        self.visible = bool(data.get("visible", False))
        self.state = str(data.get("state") or "idle")
        self.text = str(data.get("text") or "")
        self.hint = str(data.get("hint") or "")
        self.can_clear = bool(data.get("can_clear", False))
        if not self.can_clear:
            self._clear_hovered = False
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
            pulsing = self.visible and self.state in PULSING_STATES
            # Zero polling when hidden or static; strictly throttled 20 fps pulse when visibly pulsing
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
                    break  # Parent closed stdin -> exit cleanly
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

            if self.visible and self.state in PULSING_STATES and time.monotonic() >= next_pulse:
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
    hud = WaylandHud()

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
