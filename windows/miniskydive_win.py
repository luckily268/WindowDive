"""Windive Native Windows 10/11 Floating Companion & Click-Through Ink Overlay.

Zero Electron / zero heavy Qt dependency — runs directly on standard Python (`tkinter` + Win32 `ctypes` + `websockets` + `sounddevice`):
  - Full-screen click-through topmost overlay (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST`)
    for on-screen ink (`pen`, `marker`, `label`, `caption`, `clear`) with automatic smooth expiry
  - Click-to-talk orb, input-reactive voice strip and Chinese conversation, history and settings panel
  - Full `/v1/session` protocol client: 24 kHz live microphone streaming, change-gated screen streaming,
    on-demand `media.frame.request` (`fresh_frame`), and Win32 `SendInput` command execution
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
from dataclasses import replace
import http.client
import io
import json
import math
import os
import queue
import re
import uuid
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import urlsplit
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.menu_aim import bind_wire_move
from skydive_agent.actions.local_windows import (WIRE_INPUT_VERBS, WIRE_POINTER_VERBS,
                                                execute_wire_input, wire_frame_guard)
from skydive_agent.actions.windows_executor import (
    WindowsExecutor,
    capture_windows_screen,
    enable_windows_dpi_awareness,
    get_windows_primary_bounds,
    map_windows_coords,
    is_windows_admin_or_high_integrity,
    relaunch_windows_as_admin,
)
from skydive_agent.api.skydive_session import resample_pcm16
from skydive_agent.api.receipts import PendingInputs
from skydive_agent.audio.playback import RealtimePlayback
from skydive_agent.audio.voiceprint import Profile, VoiceGate, _protect
from skydive_agent.types import ScreenFrame
from skydive_agent import __version__
from skydive_agent.config import VisionConfig
from skydive_agent.windows_updates import check_release, download_setup, verified

MEDIA_HEADER = struct.Struct(">BdI")
APP_ROOT = Path(__file__).resolve().parents[1]


def _confirm_startup():
    # Only the installer-launched process has a nonce; never accept a path.
    token = os.environ.pop("WINDIVE_READY_ID", "")
    if len(token) == 32 and all(c in "0123456789abcdef" for c in token):
        try:
            (APP_ROOT / "runs" / ("client-ready-" + token)).touch(exist_ok=False)
        except OSError:
            print("[Windive] Unable to acknowledge startup", flush=True)


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


def _maintenance_locked(signal: Path) -> bool:
    # A stale file after a crash is not an exit request.
    if sys.platform != "win32" or not signal.is_file():
        return False
    import _winapi
    try:
        handle = _winapi.CreateFile(str(signal), _winapi.GENERIC_READ, 7, 0, _winapi.OPEN_EXISTING, 0, 0)
    except OSError as exc:
        return exc.winerror == 32  # ERROR_SHARING_VIOLATION
    _winapi.CloseHandle(handle)
    return False


def _mic_rms(pcm: bytes) -> float:
    """Measure a block before resampling, without forwarding samples to Tk."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


def _clean_ascii_field(raw: str) -> str:
    s = _UNICODE_DASH_RE.sub("-", raw or "").replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def _detect_dpi_scale(root: Any) -> float:
    """Detect active Windows monitor DPI scale factor (e.g. 1.0, 1.25, 1.5, 1.75, 2.0)."""
    try:
        fpix = getattr(root, "winfo_fpixels", None)
        if callable(fpix):
            dpi = float(fpix("1i"))
            if dpi > 40.0:
                return max(1.0, min(3.0, dpi / 96.0))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            get_dpi = getattr(ctypes.windll.user32, "GetDpiForSystem", None)  # type: ignore[attr-defined]
            if callable(get_dpi):
                dpi = float(get_dpi())
                if dpi > 40.0:
                    return max(1.0, min(3.0, dpi / 96.0))
        except Exception:
            pass
    return 1.0


def _ensure_loopback_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _win_settings_path() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "MiniSkydive"
    else:
        base = Path.home() / ".config" / "miniskydive"
    return base / "settings.json"


def _load_saved_win_settings() -> dict[str, Any]:
    p = _win_settings_path()
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _save_win_settings(data: dict[str, Any]) -> bool:
    p = _win_settings_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = _load_saved_win_settings()
        existing.pop("classic_menu", None)
        existing.update({k: v for k, v in data.items() if v is not None})
        p.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except Exception as exc:
        print(f"[WIN-SETTINGS] Persist warning: {exc}", flush=True)
        return False


def _local_runtime(ws_url: str) -> bool:
    return urlsplit(ws_url).hostname in ("127.0.0.1", "::1", "localhost")


def _minicpm_config(data: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Separate ModelBest's runtime key from the settings written to disk."""
    token = data.pop("minicpm_api_key", "").strip()
    region = "global" if data.get("minicpm_region") == "global" else "cn"
    enabled = (data.get("minicpm_enabled") is True and data.get("dialect") == "deepseek"
               and data.get("asr_mode") == "local" and data.get("device_target") == "windows")
    background = enabled and data.get("minicpm_background") is True
    screen = enabled and data.get("minicpm_screen") is True
    data.update(minicpm_enabled=enabled, minicpm_region=region,
                minicpm_background=background, minicpm_screen=screen)
    if region != previous.get("minicpm_region", "cn"):
        # Never reuse a credential at a different endpoint.
        data["minicpm_key_dpapi"] = ""
    if enabled:
        if token:
            if not token.isascii() or not all(32 < ord(c) < 127 for c in token):
                raise ValueError("请检查 ModelBest 密钥格式")
            data["minicpm_key_dpapi"] = _protect(token.encode("ascii")).hex()
        else:
            ciphertext = data.get("minicpm_key_dpapi", previous.get("minicpm_key_dpapi"))
            if not ciphertext:
                raise ValueError("请填写对应地区的 ModelBest 密钥")
            token = _protect(bytes.fromhex(ciphertext), decrypt=True).decode("ascii")
    config = dict(enabled=enabled, region=region, background=background, screen=screen,
                  api_key=token if enabled else "")
    if 'minicpm_upload_mib' in data:
        limit = data['minicpm_upload_mib']
        if type(limit) is not int or not 1 <= limit <= 1024:
            raise ValueError('MiniCPM 上传限额无效')
        config['upload_mib'] = limit
    return config


def _vision_config(data, previous):
    key = data.pop("vision_api_key", "").strip()
    url = data.get("vision_url", "").strip().rstrip("/")
    if url != previous.get("vision_url", "").rstrip("/"):
        data["vision_key_dpapi"] = ""
    if data.get("vision_enabled") is not True or data.get("dialect") != "deepseek":
        data["vision_enabled"] = False
        return {"enabled": False}
    if key:
        data["vision_key_dpapi"] = _protect(key.encode("ascii")).hex()
    elif encrypted := data.get("vision_key_dpapi", previous.get("vision_key_dpapi")):
        key = _protect(bytes.fromhex(encrypted), decrypt=True).decode("ascii")
    config = dict(enabled=True, base_url=url, model=data.get("vision_model"), api_key=key)
    VisionConfig.parse(config)
    return config


def _minicpm_consent(config: dict[str, Any], vision=None) -> dict[str, Any]:
    """Each live request carries the local user's consent, never a global runtime key."""
    if not config["enabled"]:
        return {}
    return {**({"minicpm_vision": vision["base_url"]} if vision and vision["enabled"] else {}),
            "minicpm": True, "minicpm_region": config["region"],
            "minicpm_screen": config["screen"], "minicpm_background": config["background"]}


def _compute_masked_screen_diff(prev_gray: np.ndarray | None, gray: np.ndarray) -> float:
    """Compute screen-change ratio while masking out the bottom taskbar & floating bar zone."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 1.0
    h, w = gray.shape
    mask = np.ones((h, w), dtype=bool)
    # Mask bottom taskbar strip (bottom ~8%) and bottom-center Windive floating bar zone
    taskbar_y = max(1, int(h * 0.92))
    bar_y = max(1, int(h * 0.76))
    bar_x0 = int(w * 0.20)
    bar_x1 = int(w * 0.80)
    mask[taskbar_y:, :] = False
    mask[bar_y:, bar_x0:bar_x1] = False
    changed = (np.abs(gray - prev_gray) >= 14) & mask
    valid = int(np.sum(mask))
    return float(np.sum(changed)) / float(max(1, valid))

INK_PALETTE: dict[str, str] = {
    "coral": "#FF685C",
    "amber": "#FFB547",
    "gold": "#F5C451",
    "sky": "#38BDF8",
    "cyan": "#22D3EE",
    "mint": "#34D399",
    "emerald": "#10B981",
    "green": "#22C55E",
    "rose": "#F472B6",
    "pink": "#EC4899",
    "red": "#EF4444",
    "violet": "#A78BFA",
    "purple": "#9333EA",
    "blue": "#3B82F6",
    "orange": "#FB923C",
    "yellow": "#FACC15",
    "white": "#F8FAFC",
    "ink": "#162235",
    "black": "#111827",
    "gray": "#94A3B8",
    "grey": "#94A3B8",
    "brown": "#92400E",
}

TRANSPARENT_KEY = "#010203"


def _resolve_hex_color(name: str | None, default: str = "#FF685C") -> str:
    if not name:
        return default
    s = name.strip()
    if s.startswith("#") and len(s) == 7:
        return s
    return INK_PALETTE.get(s.lower(), default)


def _make_win32_click_through(hwnd: int) -> None:
    """Apply `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE` + colorkey + capture exclusion."""
    if sys.platform != "win32" or not hwnd:
        return
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x00080000
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    LWA_COLORKEY = 0x00000001
    WDA_EXCLUDEFROMCAPTURE = 0x00000011
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    user32.SetWindowLongW(
        hwnd,
        GWL_EXSTYLE,
        style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
    )
    # Reinforce BGR colorkey for TRANSPARENT_KEY="#010203" -> 0x00030201
    if hasattr(user32, "SetLayeredWindowAttributes"):
        try:
            user32.SetLayeredWindowAttributes(hwnd, 0x00030201, 255, LWA_COLORKEY)
        except Exception:
            pass
    # Exclude HUD ink & Virtual AI Cursor from screen capture on Win10 2004+ / Win11 so VLM never sees its own cursor badge
    if hasattr(user32, "SetWindowDisplayAffinity"):
        try:
            user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:
            pass


class _XRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_short),
        ("y", ctypes.c_short),
        ("width", ctypes.c_ushort),
        ("height", ctypes.c_ushort),
    ]


def _collect_x11_window_chain(x11: Any, dpy: int, win_id: int) -> list[int]:
    x11.XQueryTree.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XQueryTree.restype = ctypes.c_int
    x11.XFree.argtypes = [ctypes.c_void_p]
    chain = [int(win_id)]
    cur = int(win_id)
    for _ in range(6):
        root_w = ctypes.c_ulong(0)
        parent_w = ctypes.c_ulong(0)
        children_p = ctypes.POINTER(ctypes.c_ulong)()
        nchildren = ctypes.c_uint(0)
        if not x11.XQueryTree(dpy, cur, ctypes.byref(root_w), ctypes.byref(parent_w), ctypes.byref(children_p), ctypes.byref(nchildren)):
            break
        if children_p:
            x11.XFree(children_p)
        pw = int(parent_w.value)
        rw = int(root_w.value)
        if not pw or pw == rw or pw in chain:
            break
        chain.append(pw)
        cur = pw
    return chain


_X11_ERR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_NOOP_X11_ERR_HANDLER = _X11_ERR_HANDLER_TYPE(lambda _dpy, _ev: 0)


def _sync_x11_overlay_shape(win_id: int, bboxes: list[tuple[int, int, int, int]]) -> None:
    """On X11 desktop simulations (Xvfb / WSLg), cut out `TRANSPARENT_KEY` and make input click-through via XShape."""
    if sys.platform == "win32" or not win_id:
        return
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        xext = ctypes.cdll.LoadLibrary("libXext.so.6")
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        xext.XShapeCombineRectangles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_XRectangle),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        x11.XSetErrorHandler.argtypes = [ctypes.c_void_p]
        x11.XSetErrorHandler.restype = ctypes.c_void_p
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        prev_h = x11.XSetErrorHandler(ctypes.cast(_NOOP_X11_ERR_HANDLER, ctypes.c_void_p))
        try:
            targets = _collect_x11_window_chain(x11, dpy, int(win_id))
            rects: list[_XRectangle] = []
            for x0, y0, x1, y1 in bboxes:
                rx = max(0, int(x0) - 3)
                ry = max(0, int(y0) - 3)
                rw = max(1, int(x1 - x0) + 6)
                rh = max(1, int(y1 - y0) + 6)
                rects.append(_XRectangle(rx, ry, rw, rh))
            arr = (_XRectangle * len(rects))(*rects) if rects else None
            for target_xid in targets:
                # ShapeInput (2) = empty -> 100% click-through on X11 (matches Win32 WS_EX_TRANSPARENT)
                xext.XShapeCombineRectangles(dpy, target_xid, 2, 0, 0, None, 0, 0, 0)
                # ShapeBounding (0) = union of active canvas item bounding boxes
                if arr is not None:
                    xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, arr, len(rects), 0, 0)
                else:
                    xext.XShapeCombineRectangles(dpy, target_xid, 0, 0, 0, None, 0, 0, 0)
            x11.XSync(dpy, 0)
        finally:
            x11.XSetErrorHandler(prev_h)
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


class _FramePublisher:
    """Assign frame IDs at publication, not across asynchronous capture."""

    def __init__(self, ws: Any, t0: float) -> None:
        self._ws = ws
        self._t0 = t0
        self._seq = 0
        self._lock = asyncio.Lock()
        self.latest: ScreenFrame | None = None

    async def publish(self, frame: ScreenFrame, event_type: str, **data: Any) -> None:
        # Both the video loop and the on-demand response use this path.
        # Keep the JPEG and its reference paired while websocket.send yields.
        async with self._lock:
            self._seq += 1
            frame = replace(frame, seq=self._seq)
            await self._ws.send(
                MEDIA_HEADER.pack(1, time.monotonic() - self._t0, frame.seq) + frame.jpeg_bytes
            )
            self.latest = frame
            await self._ws.send(json.dumps({"type": event_type, "data": {**data, "seq": frame.seq}}))


class MiniSkydiveWindowsClient:
    def __init__(
        self,
        ws_url: str,
        *,
        max_edge: int = 1280,
        tk_module: Any = None,
        owns_backend: bool = False,
        backend_id: str = "",
        virtual_cursor: bool = True,
    ) -> None:
        enable_windows_dpi_awareness()
        if tk_module is None:
            import tkinter as tk_mod

            self.tk = tk_mod
        else:
            self.tk = tk_module
        self.ws_url = ws_url
        self._teaching_only = False
        self.max_edge = max_edge
        self.jpeg_quality = 58
        self.owns_backend = bool(owns_backend)
        self.backend_id = backend_id
        saved_init = _load_saved_win_settings()
        self.reasoning_mode = saved_init.get("reasoning_mode", "auto")
        self.voice_profile = Profile(_win_settings_path().parent, APP_ROOT / "models" / "voiceprint")
        self.wake_word = (saved_init.get("wake_word", True) and saved_init.get("asr_mode", "local") == "local"
                          and saved_init.get("dialect") not in ("openai_realtime", "gemini_live"))
        self.auto_update_check = saved_init.get("auto_update_check", True)
        self.virtual_cursor_enabled = bool(saved_init.get("virtual_cursor", virtual_cursor))
        self.session_id: str = ""
        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.out_queue: asyncio.Queue[tuple[str, Any]] | None = None
        self.net_loop: asyncio.AbstractEventLoop | None = None
        self._live_state_event: asyncio.Event | None = None
        self.stop_flag = threading.Event()

        self._mic_deadline: float | None = None
        self.live_on = False
        self.standby = False
        self._want_standby = False
        self.continuous_screen = False
        self.task_active = False
        self.submissions = PendingInputs()
        self.status_label = "Connecting"
        self.executor = WindowsExecutor(coord_space="pixel")

        _, _, self.screen_w, self.screen_h = get_windows_primary_bounds()
        self.root = self.tk.Tk()
        self.root.title("Windive")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#111622")
        self.dpi_scale = _detect_dpi_scale(self.root)

        self._drag_origin = (0, 0)
        self.panel = None
        if sys.platform == "win32" and hasattr(self.tk, "Text"):
            if __package__:
                from .companion import Companion
            else:
                from companion import Companion
            self.panel = Companion(
                self.root, send=self._send_text, web_panel=True,
                save_reasoning=self._save_reasoning,
                read_account=_load_saved_win_settings,
                save_menu=_save_win_settings,
                save_keyboard=lambda key: _save_win_settings({"keyboard": key}),
                save_appearance=lambda key: _save_win_settings({"appearance": key}),
                task_control=self._submit_event,
                stop=self._on_stop_clicked,
                close=self._quit_app, settings=self._save_panel_settings,
                microphone=self._toggle_mic, live=self.live_on, initial=saved_init,
                mute=self._mute_mic,
                voice_profile=self.voice_profile,
                mirror=lambda: webbrowser.open(self._http_base() + "/console"),
                check_updates=self._check_updates, version=__version__,
                download_update=self._download_update,
                install_update=self._install_update if self._can_update_in_place() else None,
                restart=None if is_windows_admin_or_high_integrity() else self._restart_admin,
            )
            self.entry = self.panel.entry
            self._want_standby = self._can_standby()
        else:
            self._build_floating_bar()
            self._layout_floating_bar()
            self._apply_live_state(False, status_hint="Paused")
        self._build_overlay_window()

        self._ink_items: list[tuple[list[int], float]] = []
        self._caption_expiry: float = 0.0
        self._caption_ids: list[int] = []
        self._cursor_item_ids: list[int] = []
        self._cursor_pos: tuple[float, float] = (self.screen_w * 0.5, self.screen_h * 0.5)
        self._cursor_target: tuple[float, float] = self._cursor_pos
        self._cursor_verb: str = "move"
        self._cursor_expiry: float = 0.0

    def _sp(self, px: int) -> int:
        return max(1, int(round(px * self.dpi_scale)))

    def _layout_floating_bar(self) -> None:
        self.root.update_idletasks()
        req_w = int(getattr(self.bar_frame, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(self.bar_frame, "winfo_reqheight", lambda: 0)() or 0)
        max_w = max(360, self.screen_w - self._sp(32))
        bar_w = min(max_w, max(self._sp(660), req_w + self._sp(180)))
        bar_h = max(self._sp(54), req_h + self._sp(8))
        bx = max(16, (self.screen_w - bar_w) // 2)
        by = max(32, self.screen_h - bar_h - self._sp(64))
        self.root.geometry(f"{bar_w}x{bar_h}+{bx}+{by}")

    def _build_floating_bar(self) -> None:
        tk = self.tk
        sp = self._sp
        bar = tk.Frame(self.root, bg="#111622", highlightthickness=1, highlightbackground="#2A3548")
        bar.pack(fill="both", expand=True)
        bar.bind("<ButtonPress-1>", self._on_drag_start)
        bar.bind("<B1-Motion>", self._on_drag_move)
        self.bar_frame = bar

        self.dot_lbl = tk.Label(bar, text="●", fg="#34D399", bg="#111622", font=("Segoe UI", 12, "bold"))
        self.dot_lbl.pack(side="left", padx=(sp(12), sp(4)))
        self.dot_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.dot_lbl.bind("<B1-Motion>", self._on_drag_move)

        self.state_lbl = tk.Label(bar, text="LISTENING", fg="#E2E8F0", bg="#111622", font=("Segoe UI", 9, "bold"), width=11, anchor="w")
        self.state_lbl.pack(side="left", padx=(0, sp(6)))
        self.state_lbl.bind("<ButtonPress-1>", self._on_drag_start)
        self.state_lbl.bind("<B1-Motion>", self._on_drag_move)

        # Pack right-side controls outside-in so left-to-right visual order is:
        #   [● LISTENING] [entry] [■ Stop] [🎙 Mic ON] [⚙] [✕]
        self.clear_btn = tk.Button(
            bar,
            text="✕",
            command=self._quit_app,
            bg="#1E293B",
            fg="#FDA4AF",
            activebackground="#334155",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=sp(8),
        )
        self.clear_btn.pack(side="right", padx=(sp(4), sp(12)), pady=sp(9))

        self.settings_btn = tk.Button(
            bar,
            text="⚙",
            command=self._open_settings_dialog,
            bg="#1E293B",
            fg="#E2E8F0",
            activebackground="#334155",
            relief="flat",
            font=("Segoe UI", 10),
            padx=sp(8),
        )
        self.settings_btn.pack(side="right", padx=(sp(4), sp(2)), pady=sp(9))

        self.mic_btn = tk.Button(
            bar,
            text="🎙 Mic ON",
            command=self._toggle_mic,
            bg="#1D4ED8",
            fg="#FFFFFF",
            activebackground="#2563EB",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=sp(9),
        )
        self.mic_btn.pack(side="right", padx=(sp(6), sp(2)), pady=sp(9))

        self.stop_btn = tk.Button(
            bar,
            text="■ Stop",
            command=self._on_stop_clicked,
            bg="#EF4444",
            fg="#FFFFFF",
            activebackground="#DC2626",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=sp(8),
        )

        self.entry = tk.Entry(
            bar,
            bg="#1B2335",
            fg="#F8FAFC",
            insertbackground="#38BDF8",
            relief="flat",
            font=("Segoe UI", 10),
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=sp(6), pady=sp(10), ipady=sp(4))
        self.entry.insert(0, "")
        self.entry.bind("<Return>", self._on_submit_text)
        self.entry.bind("<Escape>", lambda _e: self._on_stop_clicked())

    def _refresh_overlay_platform_mask(self) -> None:
        ov = getattr(self, "overlay_win", None)
        if ov is None:
            return
        if sys.platform == "win32":
            hwnd = ctypes.windll.user32.GetParent(ov.winfo_id()) or ov.winfo_id()  # type: ignore[attr-defined]
            _make_win32_click_through(hwnd)
        elif ov.winfo_id():
            find_all = getattr(self.canvas, "find_all", None)
            bboxes: list[tuple[int, int, int, int]] = []
            if callable(find_all):
                for cid in find_all():
                    bb = self.canvas.bbox(cid)
                    if bb and len(bb) == 4:
                        bboxes.append((int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])))
            _sync_x11_overlay_shape(int(ov.winfo_id()), bboxes)

    def _build_overlay_window(self) -> None:
        tk = self.tk
        ov = tk.Toplevel(self.root)
        ov.overrideredirect(True)
        ov.attributes("-topmost", True)
        ov.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        ov.configure(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            ov.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
        self.canvas = tk.Canvas(ov, width=self.screen_w, height=self.screen_h, bg=TRANSPARENT_KEY, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        ov.update_idletasks()
        self.overlay_win = ov
        self._refresh_overlay_platform_mask()
        if callable(getattr(self.root, "after", None)):
            self.root.after(80, self._refresh_overlay_platform_mask)

    def _on_drag_start(self, event: Any) -> None:
        self._drag_origin = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag_move(self, event: Any) -> None:
        nx = event.x_root - self._drag_origin[0]
        ny = event.y_root - self._drag_origin[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _post_net(self, kind: str, payload: Any) -> bool:
        loop, out_queue = self.net_loop, self.out_queue
        if loop is None or out_queue is None or loop.is_closed():
            return False
        try:
            if kind == 'json' and payload.get('type') in ('live.start', 'live.stop', 'live.standby'):
                payload = dict(payload, data=dict(payload.get('data') or {}, mic_request=self._mic_generation))
            # Bind to this connection's queue, never to a future connection.
            loop.call_soon_threadsafe(out_queue.put_nowait, (kind, payload))
        except RuntimeError:
            return False
        return True

    def _on_submit_text(self, _event: Any = None) -> None:
        txt = self.entry.get().strip()
        if not txt:
            return
        if self._send_text(txt):
            self.entry.delete(0, "end")
        else:
            self._show_caption("Not sent: backend disconnected. Retry after reconnecting.")

    def _submit_event(self, kind, data):
        packet = {"type": kind, "data": data}
        if not getattr(self, "submissions", None):
            return self._post_net("json", packet)
        return self.submissions.track(lambda msg: self._post_net("json", msg), packet)

    def _send_text(self, txt: str) -> bool | str:
        sent = self._submit_event("input.text.append", {"text": txt})
        if sent and txt.strip() and self._mic_enabled:
            self._reset_mic_deadline()
        return sent

    def _on_stop_clicked(self) -> None:
        if self._one_shot:
            self._finish_one_shot(cancel=True)
        self.clear_ink()
        self._post_net("json", {"type": "computer.input.nack", "data": {"scope": "user"}})
        if self.panel and self.panel.chat.active:
            self.panel.chat.phase = "正在停止"
            self.panel.draw()

    def _wake_live_event(self) -> None:
        ev = self._live_state_event
        loop = self.net_loop
        if ev is not None and loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(ev.set)
            except Exception:
                pass

    def _apply_status_badge(self, lbl: str, label: str | None = None) -> None:
        self.status_label = lbl
        if self.panel:
            self.panel.receive("status", "Offline" if lbl == "Reconnecting" else lbl)
            return
        self.state_lbl.configure(text=lbl.upper()[:12])
        low = lbl.lower()
        is_work = (label or "").lower() == "working" or low in ("working", "action", "thinking", "planning", "search", "tool", "opening")
        if is_work:
            dot_col = "#38BDF8"
        elif low in ("offline", "reconnecting"):
            dot_col = "#EF4444"
        elif low in ("paused", "idle"):
            dot_col = "#94A3B8"
        else:
            dot_col = "#34D399"
        self.dot_lbl.configure(fg=dot_col)
        if is_work and not self.task_active:
            self.task_active = True
            self.stop_btn.pack(side="right", before=self.entry, padx=(self._sp(4), self._sp(2)), pady=self._sp(9))
        elif not is_work and self.task_active:
            self.task_active = False
            self.stop_btn.pack_forget()

    _mic_generation = 0
    _standby_allowed = True
    _connection_generation = 0
    _reconnect_request: asyncio.Event | None = None
    _audio_epoch_supported = False
    _audio_epoch: bytes | None = None
    _one_shot = 0
    _one_seq = 0
    _submit_turn = 0
    _one_shot_supported = False
    _duplex_consent: dict[str, Any] | None = None

    def _can_standby(self) -> bool:
        # Standby audio must never be sent to a remote WebSocket server.
        return bool(self._standby_allowed and self.panel and self.wake_word and _local_runtime(self.ws_url))

    @property
    def _mic_enabled(self) -> bool:
        return self.live_on or self.standby or bool(self._one_shot)

    def _toggle_one_shot(self):
        if self._one_shot:
            return self._finish_one_shot()
        if (not self._one_shot_supported or not _local_runtime(self.ws_url) or self._duplex_consent
                or not self.out_queue or not self.panel or not self.panel.ready):
            self._show_caption('单次语音需要已连接的本机服务和本地语音识别。')
            return False
        if self._mic_enabled or self._want_standby:
            self._mute_mic()
        self._mic_generation += 1
        turn = self._mic_generation
        if not self._post_net('json', {'type':'input.audio.start', 'data':{'turn':turn, 'seq':1}}):
            return False
        self._submit_turn = self._one_seq = 0
        self._one_shot = turn
        self._reset_mic_deadline()
        self.panel.set_live(True)
        self._apply_status_badge('Listening')
        self._wake_live_event()
        return True

    def _finish_one_shot(self, *, cancel=False):
        turn = self._one_shot
        if not turn:
            return False
        self._submit_turn = 0 if cancel else turn
        self._one_shot = 0
        self._mic_generation += 1
        self._apply_live_state(False, status_hint='Paused')
        return self._post_net('json', {'type':'input.audio.cancel' if cancel else 'input.audio.end',
                                       'data':{'turn':turn, 'last':self._one_seq}})

    def _reset_mic_deadline(self) -> None:
        self._mic_deadline = time.monotonic() + 120.0

    def _check_mic_idle(self, now: float) -> None:
        if self._mic_enabled and self._mic_deadline is not None and now >= self._mic_deadline:
            # Stop both capture and wake-word standby, without sending a task cancellation.
            self._mute_mic(idle=True)

    def _apply_live_state(self, on: bool, *, standby: bool = False, status_hint: str | None = None) -> None:
        self.live_on = bool(on)
        self.standby = standby and not on
        if not self._mic_enabled:
            self._mic_deadline = None
        elif self._mic_deadline is None:
            self._reset_mic_deadline()
        if self.panel:
            self.panel.set_live(self.live_on, standby=self.standby)
            self._apply_status_badge(status_hint or self.status_label)
            self._wake_live_event()
            return
        self.mic_btn.configure(
            text="🎙 Mic ON" if self.live_on else "🔇 Mic OFF",
            bg="#1D4ED8" if self.live_on else "#334155",
        )
        if status_hint and not self.task_active:
            self._apply_status_badge(status_hint)
        self._wake_live_event()

    def _save_reasoning(self, key):
        if not _save_win_settings({"reasoning_mode": key}):
            return False
        self.reasoning_mode = key
        self._post_net("json", {"type": "task.mode", "data": {"reasoning_mode": key}})
        return True

    def _toggle_mic(self) -> None:
        if self._reconnect_request is not None:
            self._confirm_reconnect(self._reconnect_request)
            return
        if self._one_shot:
            self._finish_one_shot(cancel=True)
            return
        if self.live_on:
            self._mute_mic(standby=self._can_standby())
        else:
            self._mic_generation += 1
            if self._audio_epoch_supported:
                self._audio_epoch = None
            self._want_standby = False
            # The network thread may acknowledge or reject before _post_net returns.
            self._reset_mic_deadline()
            self._apply_live_state(True, status_hint="Listening")
            if not self._post_net("json", {"type": "live.start", "data": self._duplex_consent or {}}):
                self._apply_live_state(False, status_hint="Paused")

    def _mute_mic(self, *, standby: bool = False, idle: bool = False) -> None:
        self._submit_turn = 0
        if self._one_shot:
            self._finish_one_shot(cancel=True)
        self._mic_generation += 1
        if self._audio_epoch_supported:
            self._audio_epoch = None
        self._want_standby = standby and self._can_standby()
        self._apply_live_state(False, status_hint="Paused")
        data = {"reason": "idle_timeout"} if idle else (self._duplex_consent or {}) if self._want_standby else {}
        self._post_net("json", {"type": "live.standby" if self._want_standby else "live.stop", "data": data})

    def _receive_live_state(self, data: dict[str, Any]) -> None:
        if self._one_shot:
            return
        on = bool(data.get("on"))
        standby = bool(data.get("standby"))
        if data.get("awakened"):
            if not self.standby or not self._want_standby:
                return  # A manual mute takes precedence over a late wake.
        elif on and not self.live_on:
            return
        if standby and (not self._want_standby or not self._can_standby()):
            return
        if self._audio_epoch_supported:
            if data.get('mic_request') != self._mic_generation:
                return
            self._audio_epoch = None
            if on or standby:
                token = data.get('audio_epoch')
                if not isinstance(token, str) or not re.fullmatch('[0-9a-f]{32}', token):
                    on = standby = False
                else:
                    self._audio_epoch = bytes.fromhex(token)
        if data.get("awakened") or ((on or standby) and not self._mic_enabled):
            self._reset_mic_deadline()
        self.live_on, self.standby = on, standby
        self._want_standby = standby
        if self._live_state_event is not None:
            self._live_state_event.set()
        self.ui_queue.put(("live_state", {"on": on, "standby": standby,
                                         "status_hint": "Listening" if on else "Paused"}))

    def _request_owned_backend_shutdown(self) -> bool:
        self._shutdown_conflict = False
        if not self.owns_backend:
            return False
        if self.backend_id:
            if __package__:
                from .launch_windows import shutdown_owned
            else:
                from launch_windows import shutdown_owned
            endpoint = urlsplit(self.ws_url)
            if endpoint.hostname != "127.0.0.1" or not endpoint.port:
                return False
            status = shutdown_owned(endpoint.port, self.backend_id, self.session_id)
            self._shutdown_conflict = status == 409
            if status != 200:
                print(f"[WIN-QUIT] Backend shutdown declined (status={status})", flush=True)
            return status == 200
        http_base = self._http_base()
        body = json.dumps({"exclude_session": self.session_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{http_base}/v1/shutdown",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=1.2) as resp:
                return int(getattr(resp, "status", 200)) == 200
        except Exception as exc:
            self._shutdown_conflict = getattr(exc, "code", None) == 409
            print(f"[WIN-QUIT] Backend shutdown notice: {exc}", flush=True)
            return False

    def _quit_app(self) -> None:
        self.stop_flag.set()
        self._wake_live_event()
        self._request_owned_backend_shutdown()
        self.root.destroy()

    def _poll_maintenance(self) -> None:
        if self.stop_flag.is_set():
            return
        signal = APP_ROOT / "runs/.maintenance"
        if not self.panel.chat.active and not self.panel.saving and not self.panel.checking and _maintenance_locked(signal):
            self._quit_app()
            return
        self.root.after(750, self._poll_maintenance)

    def _http_base(self) -> str:
        base = self.ws_url.replace("wss://", "https://").replace("ws://", "http://")
        return base.split("/v1/")[0].rstrip("/")

    def _push_settings_to_backend(self, payload: dict[str, Any], device_target: str) -> tuple[bool, str]:
        http_base = self._http_base()
        try:
            req1 = urllib.request.Request(
                f"{http_base}/v1/config",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            req2 = urllib.request.Request(
                f"{http_base}/v1/device",
                data=json.dumps({"device_target": device_target}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
            return True, ""
        except Exception as exc:
            err_msg = f"Saved locally, but local runtime is offline ({http_base}): {exc}"
            print(f"[WIN-SETTINGS] {err_msg}", flush=True)
            if not self.panel:
                self.ui_queue.put(("status", "Offline"))
                self.ui_queue.put(("say", f"Saved locally — local runtime is offline ({http_base}). Please relaunch Windive."))
            return False, err_msg

    def _restart_admin(self) -> None:
        if relaunch_windows_as_admin():
            # The elevated process inherits --owns-backend and --backend-id.
            self.owns_backend = False
            self._quit_app()
        else:
            self.panel.tip = "未完成管理员授权"
            self.panel.draw()

    def _check_updates(self) -> None:
        def worker() -> None:
            for attempt in range(3):
                try:
                    tag = check_release()
                    status = f"发现新版 {tag}" if tag else "已是最新版本"
                    break
                except (OSError, ValueError, http.client.HTTPException):
                    tag, status = None, "检查失败，请稍后重试"
                    if attempt < 2:
                        time.sleep(1)
            self.ui_queue.put(("update_result", (status, tag)))

        threading.Thread(target=worker, daemon=True).start()

    def _can_update_in_place(self) -> bool:
        return (not is_windows_admin_or_high_integrity() and not (APP_ROOT / ".git").exists()
                and any((APP_ROOT / name).is_file() for name in ("Windive.exe", "MiniSkydive.exe")) and (APP_ROOT / "runtime/uv.exe").is_file()
                and urlsplit(self.ws_url).hostname == "127.0.0.1")

    def _download_update(self, tag: str) -> None:
        def worker():
            try:
                result = download_setup(tag, _win_settings_path().parent / "updates",
                                        lambda text: self.ui_queue.put(("update_progress", text)))
                status = f"{tag} 已校验"
            except ValueError:
                result, status = None, "校验失败，请重新下载"
            except (OSError, http.client.HTTPException):
                result, status = None, "下载失败，请检查网络和磁盘"
            self.ui_queue.put(("update_download", (status, result)))

        threading.Thread(target=worker, daemon=True).start()

    def _install_update(self, package: tuple[Path, str], retry: int = 0) -> None:
        if self.panel.chat.active or self.panel.saving:
            self.panel.receive("update_download", ("请先完成任务或保存设置", package))
            return
        if not self.owns_backend or not self.session_id or not self.panel.ready:
            self.panel.receive("update_download", ("未连接本机主服务，请从主实例更新", package))
            return
        if getattr(self, "_staging", False):
            return
        self._staging = True
        self.panel.receive("update_progress", "正在校验并预解压新版，当前仍可使用…")
        session = self.session_id
        port = urlsplit(self.ws_url).port

        def prepare():
            proc, error = self._prepare_installer(package, port)
            self.ui_queue.put(("update_staged", (package, retry, session, proc, error)))

        threading.Thread(target=prepare, daemon=True).start()

    def _prepare_installer(self, package, port):
        path, digest = package
        try:
            if not self._can_update_in_place() or not verified(path, digest):
                return None, "文件已变更，请重新下载"
            proc = subprocess.Popen(
                [str(path), "--stage-first", "--update-dir", str(APP_ROOT), "--port", str(port)],
                cwd=path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            # No install instruction until staging succeeds. EOF abandons staging.
            try:
                with proc.stdout as output:
                    if output.readline(16).strip() == b"ready":
                        return proc, ""
            except OSError:
                pass
            proc.stdin.close()
            return None, "新版预解压失败，当前版本仍在运行。请检查磁盘或安装锁后重试"
        except (OSError, ValueError):
            return None, "安装程序无法启动，请重试"

    def _finish_update(self, package, retry, session, proc, error):
        self._staging = False
        if not proc:
            self.panel.receive("update_download", (error, None if "文件已变更" in error else package))
            return
        if self.panel.downloaded != package or self.stop_flag.is_set():
            proc.stdin.close()
            return
        if self.panel.chat.active or self.panel.saving or session != self.session_id or not (
                self.owns_backend and self.panel.ready):
            proc.stdin.close()
            self.root.after(2000, self._resume_update)
            return
        self.panel.receive("update_progress", "正在切换版本，完成后将自动重启…")
        # The installer must receive an explicit go-ahead. Closing the pipe aborts it.
        try:
            with proc.stdin as pipe:
                if not self._request_owned_backend_shutdown():
                    # Closing stdin cancels this installer. Retry briefly if an
                    # old websocket is still deregistering, never force shutdown.
                    delays = (2500, 7500)
                    if getattr(self, "_shutdown_conflict", False) and retry < len(delays):
                        self.panel.receive("update_progress", "等待其他会话退出，稍后自动重试…")
                        def retry_install():
                            if not self.stop_flag.is_set() and self.panel.downloaded == package:
                                if self.panel.chat.active or self.panel.saving:
                                    self._resume_update()
                                else:
                                    self._install_update(package, retry + 1)
                        self.root.after(delays[retry], retry_install)
                        return
                    self.panel.receive("update_download", ("后台未退出，请检查其他客户端或 API 会话后重试", package))
                    return
                pipe.write(b"install\n")
        except OSError:
            self.panel.receive("update_download", ("安装启动失败，请重启后重试", package))
            return
        self.owns_backend = False
        self._quit_app()

    def _read_panel_settings(self) -> None:
        try:
            base = self._http_base()
            with _NO_PROXY_OPENER.open(base + "/v1/config", timeout=2) as r:
                cfg = json.loads(r.read())
            with _NO_PROXY_OPENER.open(base + "/v1/device", timeout=2) as r:
                device = json.loads(r.read())
            self.ui_queue.put(("config", {
                "url": cfg["llm"]["base_url"], "model": cfg["llm"]["model"],
                "dialect": cfg["llm"]["dialect"], "asr_mode": cfg["asr"]["mode"],
                "thinking_mode": cfg["llm"].get("thinking_mode", "auto"),
                "minicpm_upload_mib": cfg.get('minicpm', {}).get('upload_mib', 128),
                "capture_max_edge": self.max_edge, "capture_jpeg_quality": self.jpeg_quality,
                "device_target": "android" if device.get("configured_target") == "android" else "windows",
                "virtual_cursor": cfg["virtual_cursor"],
            }))
        except (OSError, ValueError, KeyError):
            pass  # Leave the locally saved values intact when the backend isn't ready.

    def _save_panel_settings(self, data: dict[str, Any]) -> None:
        connection = self._connection_generation
        online = self._reconnect_request is None
        mini = None
        vision = None
        previous = _load_saved_win_settings()
        if "vision_enabled" in data:
            if data["vision_enabled"] and not _local_runtime(self.ws_url):
                self.ui_queue.put(("saved", "独立视觉配置仅支持本机服务"))
                return
            try:
                vision = _vision_config(data, previous) if _local_runtime(self.ws_url) else None
            except (OSError, AttributeError, TypeError, ValueError):
                self.ui_queue.put(("saved", "请检查视觉服务地址、模型名称和对应密钥"))
                return
        data.pop("vision_api_key", None)
        consent = {}
        restart_standby = paused = False
        if "minicpm_enabled" in data:
            local = _local_runtime(self.ws_url)
            if data["minicpm_enabled"] and not local:
                self.ui_queue.put(("saved", "MiniCPM 仅支持本机服务"))
                return
            new_key = bool(data.get("minicpm_api_key", "").strip() or data.get("vision_key_dpapi")
                           or (vision and vision["enabled"] and previous.get("vision_model") != vision["model"]))
            try:
                mini = _minicpm_config(data, _load_saved_win_settings()) if local else None
            except (OSError, AttributeError, TypeError, ValueError):
                self.ui_queue.put(("saved", "保存失败，请重新填写对应地区的 ModelBest 密钥"))
                return
            data.pop("minicpm_api_key", None)
            consent = _minicpm_consent(mini, vision) if mini else {}
            limit_changed = (mini and mini['enabled'] and 'upload_mib' in mini
                             and mini['upload_mib'] != previous.get('minicpm_upload_mib', 128))
            if (self._duplex_consent or {}) != consent or new_key or limit_changed:
                self._duplex_consent = None
                restart_standby = self._want_standby and data.get("wake_word", False)
                paused = self.live_on
                if paused or self._want_standby:
                    self._mute_mic()
        generation = self._mic_generation
        if "wake_word" in data and not data["wake_word"] and self._want_standby:
            self._mute_mic()
        if "auto_update_check" in data:
            self.auto_update_check = data["auto_update_check"]
        self.virtual_cursor_enabled = data["virtual_cursor"]
        if not self.virtual_cursor_enabled:
            self._clear_virtual_cursor()
        for key in ("url", "model", "token", "asr_api_key"):
            data[key] = _clean_ascii_field(data[key])
        for key in ("token", "asr_api_key"):
            if not data[key]:
                del data[key]

        def save() -> None:
            persisted = _save_win_settings(data)
            payload = {k: v for k, v in data.items() if not k.startswith(("minicpm_", "vision_"))}
            if vision is not None:
                payload["vision"] = vision
            if mini is not None:
                payload["minicpm"] = mini
            if "capture_max_edge" in data and "capture_jpeg_quality" in data:
                payload["capture"] = {
                    "max_edge": payload.pop("capture_max_edge"),
                    "jpeg_quality": payload.pop("capture_jpeg_quality"),
                }
                self.max_edge = data["capture_max_edge"]
                self.jpeg_quality = data["capture_jpeg_quality"]
            ok = False
            if online and connection == self._connection_generation and self._reconnect_request is None:
                ok, _ = self._push_settings_to_backend(payload, data["device_target"])
            if mini is not None and ok:
                self.ui_queue.put(("minicpm_setting", (connection, consent, restart_standby, generation)))
            if "wake_word" in data and ok:
                self.ui_queue.put(("wake_setting", (connection, data["wake_word"])))
            if not persisted:
                msg = "已应用，但本机保存失败" if ok else "保存失败，请检查权限和连接"
            else:
                msg = ("已应用，请重新开麦" if paused else "已保存并应用") if ok else "已保存，本机服务未应用"
            self.ui_queue.put(("saved", msg))

        threading.Thread(target=save, daemon=True).start()

    def _open_settings_dialog(self) -> None:
        if self.panel:
            self.panel.layout("设置")
            return
        tk = self.tk
        http_base = self._http_base()
        cfg_data: dict[str, Any] = {}
        dev_data: dict[str, Any] = {}
        backend_reachable = False
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg_data = json.loads(r.read())
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/device", timeout=2.0) as r:
                dev_data = json.loads(r.read())
            backend_reachable = True
        except Exception:
            saved_fallback = _load_saved_win_settings()
            cfg_data = {
                "url": saved_fallback.get("url", ""),
                "model": saved_fallback.get("model", ""),
                "llm": {
                    "dialect": saved_fallback.get("dialect", "deepseek"),
                    "thinking_mode": saved_fallback.get("thinking_mode", "auto"),
                },
                "asr": {"mode": saved_fallback.get("asr_mode", "local")},
            }
            dev_data = {"configured_target": saved_fallback.get("device_target", "windows")}

        sp = self._sp
        win = tk.Toplevel(self.root)
        win.title("Windive Settings")
        win.configure(bg="#111622")
        win.attributes("-topmost", True)
        if callable(getattr(win, "resizable", None)):
            win.resizable(True, True)
        # Reserve space for Save & Apply even on shorter, scaled displays.
        btn_row = tk.Frame(win, bg="#111622")
        btn_row.pack(side="bottom", fill="x", padx=sp(18), pady=sp(14))

        def add_field(label_txt: str, initial: str, *, secret: bool = False) -> Any:
            tk.Label(win, text=label_txt, fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), sp(2)))
            ent = tk.Entry(win, bg="#1B2335", fg="#F8FAFC", insertbackground="#38BDF8", relief="flat", font=("Segoe UI", 10), show="•" if secret else "")
            ent.pack(fill="x", padx=sp(18), ipady=sp(4))
            if initial:
                ent.insert(0, initial)
            return ent

        llm_sec = cfg_data.get("llm") or {}
        asr_sec = cfg_data.get("asr") or {}
        dialect_var = tk.StringVar(value=str(llm_sec.get("dialect") or "deepseek"))
        tk.Label(win, text="Protocol / API Mode", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=sp(18), pady=(sp(10), sp(2)))
        dial_row = tk.Frame(win, bg="#111622")
        dial_row.pack(fill="x", padx=sp(18))
        thinking_row = tk.Frame(win, bg="#111622")
        thinking_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        mode = llm_sec.get("thinking_mode")
        thinking_var = tk.StringVar(value=mode if mode in ("on", "off") else "auto")
        tk.Label(thinking_row, text="思考模式", bg="#111622", fg="#94A3B8",
                 font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, sp(10)))
        thinking_buttons = []
        for value, label in (("auto", "自动（仅复核）"), ("on", "开启"), ("off", "关闭")):
            button = tk.Radiobutton(
                thinking_row, text=label, variable=thinking_var, value=value,
                bg="#111622", fg="#F8FAFC", selectcolor="#0284C7",
                activebackground="#1E293B", activeforeground="#F8FAFC", disabledforeground="#64748B",
            )
            button.pack(side="left", padx=sp(4))
            thinking_buttons.append(button)

        def refresh_thinking_controls() -> None:
            realtime = dialect_var.get() in ("openai_realtime", "gemini_live")
            for option in thinking_buttons:
                option.configure(state="disabled" if realtime else "normal")

        refresh_thinking_controls()

        _known_default_urls = {
            "",
            "http://127.0.0.1:8000/v1",
            "wss://api.openai.com/v1/realtime",
            "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        }
        _known_default_models = {"", "your-vision-model", "gpt-4o-realtime-preview", "gemini-2.0-flash-live-001"}

        url_e: Any = None
        mod_e: Any = None

        def _on_dialect_selected() -> None:
            refresh_thinking_controls()
            if url_e is None or mod_e is None:
                return
            sel = dialect_var.get()
            cur_u = url_e.get().strip()
            cur_m = mod_e.get().strip()
            if sel == "openai_realtime":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://api.openai.com/v1/realtime")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gpt-4o-realtime-preview")
            elif sel == "gemini_live":
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")
                if cur_m in _known_default_models:
                    mod_e.delete(0, "end")
                    mod_e.insert(0, "gemini-2.0-flash-live-001")
            else:
                if cur_u in _known_default_urls:
                    url_e.delete(0, "end")
                    url_e.insert(0, "http://127.0.0.1:8000/v1")

        tk.Radiobutton(dial_row, text="HTTP VLM", variable=dialect_var, value="deepseek", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(dial_row, text="OpenAI Realtime", variable=dialect_var, value="openai_realtime", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=sp(10))
        tk.Radiobutton(dial_row, text="Gemini Live", variable=dialect_var, value="gemini_live", command=_on_dialect_selected, bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")

        url_e = add_field("Vision LLM Base URL / Realtime WS URL", str(llm_sec.get("base_url") or cfg_data.get("url") or "http://127.0.0.1:8000/v1"))
        mod_e = add_field("Vision / Realtime Model ID", str(llm_sec.get("model") or cfg_data.get("model") or ""))
        key_e = add_field("Vision LLM API Key (leave blank to keep existing)", "", secret=True)
        asr_mode_var = tk.StringVar(value=str(asr_sec.get("mode") or "local"))
        tk.Label(win, text="Speech Recognition (ASR)", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=18, pady=(10, 2))
        asr_row = tk.Frame(win, bg="#111622")
        asr_row.pack(fill="x", padx=18)
        tk.Radiobutton(asr_row, text="Local", variable=asr_mode_var, value="local", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(asr_row, text="Remote ASR API", variable=asr_mode_var, value="http", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=12)
        asr_key_e = add_field("Remote ASR API Key (optional)", "", secret=True)

        tgt_var = tk.StringVar(value="android" if dev_data.get("configured_target") == "android" else "windows")
        tk.Label(win, text="Control Target", fg="#94A3B8", bg="#111622", font=("Segoe UI", 9, "bold"), anchor="w").pack(fill="x", padx=18, pady=(10, 2))
        tgt_row = tk.Frame(win, bg="#111622")
        tgt_row.pack(fill="x", padx=18)
        tk.Radiobutton(tgt_row, text="🪟 Windows Desktop", variable=tgt_var, value="windows", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(tgt_row, text="📱 Android Phone (ADB)", variable=tgt_var, value="android", bg="#111622", fg="#F8FAFC", selectcolor="#1E293B").pack(side="left", padx=12)

        vcur_var = tk.StringVar(value="1" if self.virtual_cursor_enabled else "0")
        vcur_row = tk.Frame(win, bg="#111622")
        vcur_row.pack(fill="x", padx=sp(18), pady=(sp(6), 0))
        tk.Radiobutton(vcur_row, text="↖ Virtual AI Cursor ON", variable=vcur_var, value="1", bg="#111622", fg="#38BDF8", selectcolor="#1E293B").pack(side="left")
        tk.Radiobutton(vcur_row, text="Virtual Cursor OFF", variable=vcur_var, value="0", bg="#111622", fg="#94A3B8", selectcolor="#1E293B").pack(side="left", padx=12)

        cap_sec = cfg_data.get("capture") if isinstance(cfg_data.get("capture"), dict) else {}
        cap_edge_e = add_field(
            "Capture max edge (640-3840)",
            str(cap_sec.get("max_edge") if cap_sec.get("max_edge") is not None else self.max_edge),
        )
        cap_quality_e = add_field(
            "Capture JPEG quality (30-95)",
            str(cap_sec.get("jpeg_quality") if cap_sec.get("jpeg_quality") is not None else self.jpeg_quality),
        )

        status_notice_lbl = tk.Label(
            win,
            text="" if backend_reachable else f"⚠ Local runtime is offline ({http_base}). Settings will be saved locally until backend starts.",
            fg="#FCA5A5",
            bg="#111622",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=sp(460),
        )
        status_notice_lbl.pack(fill="x", padx=sp(18), pady=(sp(8), 0))

        def save_all() -> None:
            clean_url = _clean_ascii_field(url_e.get())
            clean_model = _clean_ascii_field(mod_e.get())
            clean_key = _clean_ascii_field(key_e.get())
            clean_asr_key = _clean_ascii_field(asr_key_e.get())
            self.virtual_cursor_enabled = vcur_var.get() == "1"
            if not self.virtual_cursor_enabled:
                self._clear_virtual_cursor()
            cap_payload: dict[str, Any] = {}
            edge_txt = str(cap_edge_e.get()).strip()
            quality_txt = str(cap_quality_e.get()).strip()
            try:
                if edge_txt:
                    cap_payload["max_edge"] = int(edge_txt)
                if quality_txt:
                    cap_payload["jpeg_quality"] = int(quality_txt)
            except ValueError:
                status_notice_lbl.configure(text="⚠ Capture values must be integers: max edge 640-3840, JPEG quality 30-95.")
                return
            payload: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "thinking_mode": thinking_var.get(),
                "url": clean_url,
                "model": clean_model,
                "virtual_cursor": self.virtual_cursor_enabled,
                "asr": {"mode": asr_mode_var.get()},
            }
            if clean_key:
                payload["token"] = clean_key
            if clean_asr_key:
                payload["asr"]["api_key"] = clean_asr_key
            if cap_payload:
                payload["capture"] = cap_payload
            persist_rec: dict[str, Any] = {
                "dialect": dialect_var.get(),
                "thinking_mode": thinking_var.get(),
                "url": clean_url,
                "model": clean_model,
                "asr_mode": asr_mode_var.get(),
                "device_target": tgt_var.get(),
                "virtual_cursor": self.virtual_cursor_enabled,
            }
            if clean_key:
                persist_rec["token"] = clean_key
            if clean_asr_key:
                persist_rec["asr_api_key"] = clean_asr_key
            if "max_edge" in cap_payload:
                persist_rec["capture_max_edge"] = cap_payload["max_edge"]
            if "jpeg_quality" in cap_payload:
                persist_rec["capture_jpeg_quality"] = cap_payload["jpeg_quality"]
            _save_win_settings(persist_rec)
            ok, err_msg = self._push_settings_to_backend(payload, tgt_var.get())
            if ok:
                self._sync_runtime_config_from_backend()
                win.destroy()
            else:
                status_notice_lbl.configure(text=f"⚠ {err_msg}")

        def _restart_as_admin() -> None:
            if relaunch_windows_as_admin():
                # The elevated client inherits the ownership arguments in sys.argv.
                self.owns_backend = False
                win.destroy()
                self._quit_app()
            else:
                status_notice_lbl.configure(text="⚠ UAC elevation was cancelled or unavailable.")

        tk.Button(btn_row, text="Open Web Mirror", command=lambda: webbrowser.open(f"{http_base}/console"), bg="#1E293B", fg="#E2E8F0", relief="flat", padx=sp(10), pady=sp(5)).pack(side="left")
        if sys.platform == "win32" and not is_windows_admin_or_high_integrity():
            tk.Button(btn_row, text="🛡 Restart as Admin", command=_restart_as_admin, bg="#334155", fg="#FDE047", relief="flat", padx=sp(10), pady=sp(5)).pack(side="left", padx=(sp(8), 0))
        tk.Button(btn_row, text="Save & Apply", command=save_all, bg="#0284C7", fg="#FFFFFF", relief="flat", font=("Segoe UI", 9, "bold"), padx=sp(14), pady=sp(5)).pack(side="right")
        tk.Button(btn_row, text="Close", command=win.destroy, bg="#1E293B", fg="#CBD5E1", relief="flat", padx=sp(10), pady=sp(5)).pack(side="right", padx=(0, sp(8)))

        # Auto-fit dialog height/width after packing so High-DPI (125%–200%) never clips bottom buttons
        win.update_idletasks()
        req_w = int(getattr(win, "winfo_reqwidth", lambda: 0)() or 0)
        req_h = int(getattr(win, "winfo_reqheight", lambda: 0)() or 0)
        dlg_w = min(max(380, self.screen_w - sp(40)), max(sp(520), req_w + sp(24)))
        dlg_h = min(max(360, self.screen_h - sp(40)), max(sp(440), req_h + sp(20)))
        dx = max(20, (self.screen_w - dlg_w) // 2)
        dy = max(20, (self.screen_h - dlg_h) // 2)
        win.geometry(f"{dlg_w}x{dlg_h}+{dx}+{dy}")
        if callable(getattr(win, "minsize", None)):
            win.minsize(min(dlg_w, sp(480)), min(dlg_h, req_h + sp(12) if req_h else dlg_h))
        if callable(getattr(win, "lift", None)):
            win.lift()

    def clear_ink(self) -> None:
        self.canvas.delete("all")
        self._ink_items.clear()
        self._caption_ids.clear()
        self._caption_expiry = 0.0
        self._cursor_item_ids.clear()
        self._cursor_expiry = 0.0

    def _clear_virtual_cursor(self) -> None:
        if self._cursor_item_ids:
            old_set = set(self._cursor_item_ids)
            for cid in self._cursor_item_ids:
                self.canvas.delete(cid)
            self._ink_items = [(ids, exp) for ids, exp in self._ink_items if not old_set.intersection(ids)]
            self._cursor_item_ids.clear()
        self._cursor_expiry = 0.0

    def _move_virtual_cursor(self, px: int, py: int, verb: str = "move") -> None:
        if not self.virtual_cursor_enabled:
            return
        tx = float(max(0, min(self.screen_w - 1, int(px))))
        ty = float(max(0, min(self.screen_h - 1, int(py))))
        self._cursor_target = (tx, ty)
        self._cursor_verb = verb
        self._cursor_expiry = time.monotonic() + 3.2
        self._render_virtual_cursor_step()

    def _render_virtual_cursor_step(self) -> None:
        if not self.virtual_cursor_enabled or self._cursor_expiry <= 0.0:
            return
        cx, cy = self._cursor_pos
        tx, ty = self._cursor_target
        nx = cx + (tx - cx) * 0.45
        ny = cy + (ty - cy) * 0.45
        if abs(tx - nx) < 1.0 and abs(ty - ny) < 1.0:
            nx, ny = tx, ty
        self._cursor_pos = (nx, ny)
        ix, iy = int(round(nx)), int(round(ny))

        if self._cursor_item_ids:
            old_set = set(self._cursor_item_ids)
            for cid in self._cursor_item_ids:
                self.canvas.delete(cid)
            self._ink_items = [(ids, exp) for ids, exp in self._ink_items if not old_set.intersection(ids)]
            self._cursor_item_ids.clear()

        is_click = self._cursor_verb in ("click", "double_click", "right_click", "drag")
        col = "#22D3EE" if is_click else "#38BDF8"
        # Vector pointer chevron + shaft using `create_line` + `"AI"` callout badge
        l1 = self.canvas.create_line(ix, iy, ix + 5, iy + 16, fill=col, width=3)
        l2 = self.canvas.create_line(ix, iy, ix + 15, iy + 6, fill=col, width=3)
        l3 = self.canvas.create_line(ix, iy, ix + 13, iy + 13, fill=col, width=2)
        tid = self.canvas.create_text(ix + 16, iy + 14, text="AI", fill="#FFFFFF", font=("Segoe UI", 8, "bold"), anchor="nw")
        bbox = self.canvas.bbox(tid) or (ix + 16, iy + 14, ix + 34, iy + 28)
        rid = self.canvas.create_rectangle(
            bbox[0] - 5, bbox[1] - 2, bbox[2] + 5, bbox[3] + 2,
            fill="#0284C7" if not is_click else "#0EA5E9",
            outline=col,
            width=1,
        )
        self.canvas.tag_lower(rid, tid)
        ids = [l1, l2, l3, rid, tid]
        self._cursor_item_ids = ids
        self._ink_items.append((ids, self._cursor_expiry))

    def _show_caption(self, text: str, ttl_ms: int = 6500) -> None:
        if self.panel:
            self.panel.receive("say", text)
            return
        for cid in self._caption_ids:
            self.canvas.delete(cid)
        self._caption_ids.clear()
        if not text.strip():
            return
        cx = self.screen_w // 2
        cy = self.screen_h - 148
        tid = self.canvas.create_text(
            cx,
            cy,
            text=text.strip(),
            fill="#F8FAFC",
            font=("Segoe UI", 13, "bold"),
            width=min(760, self.screen_w - 120),
            justify="center",
        )
        bbox = self.canvas.bbox(tid) or (cx - 160, cy - 20, cx + 160, cy + 20)
        pad_x, pad_y = 20, 11
        rid = self.canvas.create_rectangle(
            bbox[0] - pad_x,
            bbox[1] - pad_y,
            bbox[2] + pad_x,
            bbox[3] + pad_y,
            fill="#0F172A",
            outline="#38BDF8",
            width=1,
        )
        self.canvas.tag_lower(rid, tid)
        self._caption_ids = [rid, tid]
        self._caption_expiry = time.monotonic() + max(2.0, min(20.0, ttl_ms / 1000.0))

    def _annotation(self, params, expiry):
        from skydive_agent.windows_skills import regions
        try:
            note = regions({"regions": [params]})[0]
        except (KeyError, ValueError, TypeError, OverflowError):
            return
        c, p = self.canvas, self._sp
        sw, sh = self.screen_w, self.screen_h
        nx, ny, nr, nb = note["box"]
        x, y = max(2, round(nx * sw) - p(3)), max(2, round(ny * sh) - p(3))
        r, b = min(sw - 2, round(nr * sw) + p(3)), min(sh - 2, round(nb * sh) + p(3))
        aqua, bg = "#5EEAD4", "#112337"
        ids = []
        for l, t, right, bottom in note.get("line_boxes", [note["box"]]):
            bounds = (max(2, round(l*sw) - p(2)), max(2, round(t*sh) - 1),
                      min(sw-2, round(right*sw) + p(2)), min(sh-2, round(bottom*sh) + 1))
            ids.extend([c.create_rectangle(*bounds, width=p(3), outline=bg),
                        c.create_rectangle(*bounds, width=p(1), outline=aqua)])
        gap = p(14)
        space = max(x, sw - r) - 2 * gap
        side = space >= p(195)
        width = min(p(338), space if side else sw - 2 * gap)
        pad = p(14)
        # Tk measures the actual fallback font, including mixed Chinese/Latin text.
        body = c.create_text(0, 0, text=note["text"], anchor="nw", width=width - 2 * pad,
                             font=("Microsoft YaHei UI", -p(15)), fill="#F1F5F9")
        max_height = sh - 2 * gap if side else max(y, sh - b) - 2 * gap
        max_height = max(p(88), min(sh // 2, max_height))
        def height():
            bounds = c.bbox(body)
            return bounds[3] - bounds[1] + 2 * pad
        if height() > max_height:
            lo, hi = 0, len(note["text"])
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                c.itemconfigure(body, text=note["text"][:mid] + "…")
                if height() > max_height:
                    hi = mid
                else:
                    lo = mid
            c.itemconfigure(body, text=note["text"][:lo] + "…")
        h = height()
        bounds = c.bbox(body)
        width = min(width, max(p(62), bounds[2] - bounds[0] + 2 * pad))
        # Prefer a nearby side, then try above/below and stack repeated labels.
        aligned = max(gap, min(x, sw - gap - width))
        top = max(gap, min(y, sh - gap - h))
        sides = [l for l in (r + gap, x - gap - width) if gap <= l <= sw - gap - width]

        if x > sw - r:
            sides.reverse()

        def positions():
            step = h + p(5)
            for l in sides:
                yield l, top
                for distance in range(step, sh, step):
                    for t in (top + distance, top - distance):
                        if gap <= t <= sh - gap - h:
                            yield l, t
            for distance in range(0, sh, step):
                for t in (b + gap + distance, y - gap - h - distance):
                    if gap <= t <= sh - gap - h:
                        yield aligned, t

        fallback = None
        for l, t in positions():
            if fallback is None:
                fallback = l, t
            if not any(i != body for i in c.find_overlapping(l, t, l + width, t + h)):
                left, top = l, t
                break
        else:
            left, top = fallback or (aligned, gap if y >= sh - b else sh - gap - h)
        ids.append(c.create_rectangle(left, top, left + width, top + h, fill=bg, outline="#37556B"))
        ids.append(c.create_rectangle(left, top, left + p(3), top + h, fill=aqua, outline=""))
        c.coords(body, left + pad, top + pad)
        c.tag_raise(body)
        self._ink_items.append(([*ids, body], expiry))

    def _apply_ink(self, data: dict[str, Any]) -> None:
        shape = str(data.get("shape", "")).lower()
        if shape == "clear":
            self.clear_ink()
            return
        params = data.get("params") or {}
        raw_ttl = int(data.get("ttl_ms") or 10_000)
        eff_ttl_s = min(20.0, max(2.0, (raw_ttl if raw_ttl > 0 else 10_000) / 1000.0))
        expiry = time.monotonic() + eff_ttl_s

        if shape == "annotation":
            self._annotation(params, expiry)
            return
        if shape == "caption":
            self._show_caption(str(params.get("text", "")), int(eff_ttl_s * 1000))
            return

        color = _resolve_hex_color(data.get("color"), "#FFB547" if shape == "marker" else "#FF685C")
        fw = float(params.get("frame_w") or self.screen_w)
        fh = float(params.get("frame_h") or self.screen_h)

        if shape == "label":
            txt = str(params.get("text", "")).strip()
            if not txt:
                return
            nx = params.get("nx")
            ny = params.get("ny")
            if nx is not None and ny is not None:
                lx, ly = int(float(nx) * self.screen_w), int(float(ny) * self.screen_h)
            else:
                lx = int(float(params.get("x", 0)) / max(1.0, fw) * self.screen_w)
                ly = int(float(params.get("y", 0)) / max(1.0, fh) * self.screen_h)
            tid = self.canvas.create_text(lx, ly, text=txt, fill="#FFFFFF", font=("Segoe UI", 12, "bold"), anchor="nw")
            bbox = self.canvas.bbox(tid) or (lx, ly, lx + 80, ly + 24)
            rid = self.canvas.create_rectangle(
                bbox[0] - 10, bbox[1] - 5, bbox[2] + 10, bbox[3] + 5, fill="#111827", outline=color, width=2
            )
            self.canvas.tag_lower(rid, tid)
            self._extend_and_record([rid, tid], expiry)
            return

        npts = params.get("norm_points") or []
        pts: list[int] = []
        if npts:
            for pair in npts:
                if len(pair) >= 2:
                    pts.extend((int(float(pair[0]) * self.screen_w), int(float(pair[1]) * self.screen_h)))
        else:
            for pair in params.get("points") or []:
                if len(pair) >= 2:
                    pts.extend((
                        int(float(pair[0]) / max(1.0, fw) * self.screen_w),
                        int(float(pair[1]) / max(1.0, fh) * self.screen_h),
                    ))
        if len(pts) >= 4:
            width = max(2, int(round(float(params.get("width") or (22 if shape == "marker" else 5)))))
            closed = len(pts) >= 8 and pts[:2] == pts[-2:]
            lid = self.canvas.create_line(*pts, fill=color, width=width, capstyle="round", joinstyle="round",
                                          smooth=not closed)
            self._extend_and_record([lid], expiry)

    def _extend_and_record(self, ids: list[int], expiry: float) -> None:
        self._ink_items = [(old_ids, max(old_exp, expiry)) for old_ids, old_exp in self._ink_items]
        self._ink_items.append((ids, expiry))

    def _show_ripple(self, px: int, py: int) -> None:
        r = 18
        oid = self.canvas.create_oval(px - r, py - r, px + r, py + r, outline="#22D3EE", width=2)
        self._ink_items.append(([oid], time.monotonic() + 0.45))

    def _ui_tick(self) -> None:
        now = time.monotonic()
        # Drain incoming events from network thread
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == 'voice.output':
                epoch, kind, payload = payload
                if not self.live_on or epoch != self._audio_epoch:
                    continue
            if kind == 'reconnect.request':
                self._confirm_reconnect(payload)
                continue
            if kind == "connected" and payload:
                _confirm_startup()
            if kind == "input.capabilities":
                self.submissions.enabled = bool(payload and self.panel)
                for result in self.submissions.reconcile(lambda msg: self._post_net("json", msg), reconnect=True):
                    self.panel.receive("input.receipt", result)
            elif kind == "input.receipt":
                if self.submissions.resolve(payload) and self.panel:
                    self.panel.receive(kind, payload)
            elif kind == "update_staged":
                self._finish_update(*payload)
                if self.stop_flag.is_set():
                    return
            elif kind == 'memory.result':
                self._memory_result(payload)
            elif kind == 'history.result':
                self._history_result(payload)
            elif kind == "tray":
                if payload == '撤回控制':
                    self._revoke_control()
                    continue
                if payload == '重新连接':
                    self._confirm_reconnect(self._reconnect_request)
                    continue
                if payload in ('回看摘要', '记录摘要'):
                    self._history_action = payload
                    if not _local_runtime(self.ws_url) or not self._submit_event('history.review', {}):
                        self._history_action = None
                        self._show_caption('请先连接本机服务。')
                    continue
                if payload == '清除记忆':
                    if not _local_runtime(self.ws_url) or not self._submit_event('memory.review', {}):
                        self._show_caption('请先连接本机服务。')
                    continue
                if payload == '单次语音':
                    self._toggle_one_shot()
                    continue
                if payload == "退出":
                    self._quit_app()
                    return
                if payload == "更新":
                    self.panel.show_updates()
                else:
                    self.panel.layout(payload)
                    if not self.panel.liquid:
                        self.root.deiconify()
                        self.root.lift()
            elif kind == 'shortcut_failed':
                self._show_caption('快捷键 Ctrl+Shift+F8 不可用，请从托盘打开对话。')
            elif kind == "mic_failed":
                self._mute_mic()
                self._show_caption("麦克风不可用，请检查设备和 Windows 麦克风权限。")
            elif kind == "voice_failed":
                self._mute_mic()
                self._show_caption("声纹验证不可用，已关麦。请在语音与控制中重新录入。")
            elif kind == "minicpm_setting":
                connection, consent, standby, generation = payload
                if connection != self._connection_generation or self._reconnect_request is not None:
                    continue
                self._duplex_consent = consent
                if standby and generation == self._mic_generation and not self.live_on:
                    self._mute_mic(standby=True)
            elif kind == "wake_setting":
                connection, wake_word = payload
                if connection != self._connection_generation or self._reconnect_request is not None:
                    continue
                changed = self.wake_word != wake_word
                self.wake_word = bool(wake_word)
                if changed:
                    self._standby_allowed = self.wake_word
                if changed and not self.live_on and not getattr(self.panel, "voice_setup", None):
                    self._mute_mic(standby=self.wake_word)
            elif self.panel and kind in ("connected", "say.preview", "task.shelf", "task.plan", "task.voice_update", "task.updated", "task.outcome", "task.review", "task.tool_output", "error", "action", "hearing",
                                         "pet_action", "pet_action_end", "pet.transcript", "orb.turn", "target.choices", "target.dictionary",
                                         "saved", "config", "level", "update_result", "update_progress", "update_download"):
                previous = self.panel.new_version
                self.panel.receive(kind, payload)
                if kind == "update_result" and self.panel.new_version and previous != self.panel.new_version:
                    self._show_caption(f"发现新版 {self.panel.new_version}，可从托盘检查更新", 7000)
                if kind == "update_download" and self.panel.downloaded and self.panel.install_update:
                    self.root.after(100, self._resume_update)
            elif kind == "status":
                label, detail = payload if isinstance(payload, tuple) else (str(payload), None)
                self._apply_status_badge(detail or label, label)
            elif kind == "live_state":
                if isinstance(payload, dict):
                    if self._one_shot or ("standby" in payload and (payload["on"], payload["standby"]) != (self.live_on, self.standby)):
                        continue  # A newer click or server state superseded this UI event.
                    self._apply_live_state(bool(payload.get("on")), standby=bool(payload.get("standby")),
                                           status_hint=payload.get("status_hint"))
                else:
                    self._apply_live_state(bool(payload), status_hint="Listening" if payload else "Paused")
            elif kind == "ink":
                self._apply_ink(payload)
            elif kind == "say":
                if self.panel and isinstance(payload, dict):
                    self.panel.receive(kind, payload)
                else:
                    self._show_caption(str(payload), 7000)
            elif kind == "ripple":
                self._show_ripple(int(payload[0]), int(payload[1]))
            elif kind == "cursor":
                self._move_virtual_cursor(int(payload[0]), int(payload[1]), str(payload[2]))

        if self.panel and getattr(self, "submissions", None) and self.submissions.pending:
            for result in self.submissions.reconcile(None):
                self.panel.receive("input.receipt", result)

        # Auto-expire on-screen drawings, virtual cursor & captions
        if self._ink_items:
            keep: list[tuple[list[int], float]] = []
            cursor_set = set(self._cursor_item_ids)
            for ids, exp in self._ink_items:
                if now >= exp:
                    for cid in ids:
                        self.canvas.delete(cid)
                    if cursor_set and cursor_set.intersection(ids):
                        self._cursor_item_ids.clear()
                        self._cursor_expiry = 0.0
                else:
                    keep.append((ids, exp))
            self._ink_items = keep

        if self._cursor_item_ids and now < self._cursor_expiry:
            cx, cy = self._cursor_pos
            tx, ty = self._cursor_target
            if abs(tx - cx) >= 1.0 or abs(ty - cy) >= 1.0:
                self._render_virtual_cursor_step()
        elif self._cursor_item_ids and now >= self._cursor_expiry:
            self._clear_virtual_cursor()

        self._check_mic_idle(time.monotonic())
        if self._caption_ids and now >= self._caption_expiry:
            for cid in self._caption_ids:
                self.canvas.delete(cid)
            self._caption_ids.clear()

        if sys.platform != "win32":
            self._refresh_overlay_platform_mask()

        if not self.stop_flag.is_set():
            self.root.after(40, self._ui_tick)

    def _voice_event(self, kind: str, data: dict[str, Any]) -> None:
        # Partial speech belongs only to the transient pet overlay, never to the task queue.
        if data.get("who", data.get("role", "user")) != "user":
            return
        # Count detected user speech and non-empty transcripts, never raw audio,
        # assistant responses, screenshots or task progress.
        if ((kind == "live.activity" and data.get("active"))
                or (kind == "live.transcript" and (data.get("text") or "").strip())):
            self._reset_mic_deadline()
        if kind == "live.activity":
            active = bool(data.get("active"))
        else:
            # Gemini may send transcription deltas without speech-start events.
            active = not data.get("final", False)
        if self.panel:
            self.ui_queue.put(("hearing", active))
            if kind == "live.transcript" and getattr(self.panel, "native", None):
                self.ui_queue.put(("pet.transcript", ((data.get("text") or "").strip(), not active)))
            elif (kind == "live.transcript" and not active and self._duplex_consent
                  and (data.get("text") or "").strip()):
                self.ui_queue.put(("orb.turn", None))
            if kind == "live.transcript" and not active and not (data.get("text") or "").strip():
                self.ui_queue.put(("error", "audio"))
        elif self.live_on:
            self.ui_queue.put(("status", "Hearing" if active else "Listening"))

    def _hydrate_saved_settings_to_backend(self) -> None:
        self._duplex_consent = None
        saved = _load_saved_win_settings()
        if not saved:
            return
        http_base = self._http_base()
        cfg_payload: dict[str, Any] = {}
        if _local_runtime(self.ws_url) and "vision_enabled" in saved:
            try:
                cfg_payload["vision"] = _vision_config(dict(saved), saved)
            except (OSError, AttributeError, TypeError, ValueError):
                self.ui_queue.put(("saved", "无法加载独立视觉密钥，请重新保存模型配置"))
                return
        if _local_runtime(self.ws_url) and "minicpm_enabled" in saved:
            try:
                cfg_payload["minicpm"] = _minicpm_config(dict(saved), saved)
            except (OSError, AttributeError, TypeError, ValueError):
                self.ui_queue.put(("say", "无法读取 ModelBest 密钥，请在模型配置中重新填写。"))
                cfg_payload["minicpm"] = _minicpm_config({}, {})
        if saved.get("dialect"):
            cfg_payload["dialect"] = str(saved["dialect"])
        if saved.get("thinking_mode") in ("auto", "on", "off"):
            cfg_payload["thinking_mode"] = saved["thinking_mode"]
        if saved.get("url"):
            cfg_payload["url"] = _clean_ascii_field(str(saved["url"]))
        if saved.get("model"):
            cfg_payload["model"] = _clean_ascii_field(str(saved["model"]))
        if saved.get("token"):
            cfg_payload["token"] = _clean_ascii_field(str(saved["token"]))
        if "virtual_cursor" in saved:
            cfg_payload["virtual_cursor"] = bool(saved["virtual_cursor"])
        asr_sec: dict[str, Any] = {}
        if saved.get("asr_mode"):
            asr_sec["mode"] = str(saved["asr_mode"])
        if saved.get("asr_api_key"):
            asr_sec["api_key"] = _clean_ascii_field(str(saved["asr_api_key"]))
        if asr_sec:
            cfg_payload["asr"] = asr_sec
        cap_sec: dict[str, Any] = {}
        if saved.get("capture_max_edge") is not None:
            cap_sec["max_edge"] = saved["capture_max_edge"]
        if saved.get("capture_jpeg_quality") is not None:
            cap_sec["jpeg_quality"] = saved["capture_jpeg_quality"]
        if cap_sec:
            cfg_payload["capture"] = cap_sec
        try:
            if cfg_payload:
                req1 = urllib.request.Request(
                    f"{http_base}/v1/config",
                    data=json.dumps(cfg_payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req1, timeout=3.0).read()
            if saved.get("device_target"):
                req2 = urllib.request.Request(
                    f"{http_base}/v1/device",
                    data=json.dumps({"device_target": str(saved["device_target"])}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                _NO_PROXY_OPENER.open(req2, timeout=3.0).read()
            if "minicpm" in cfg_payload:
                self._duplex_consent = _minicpm_consent(cfg_payload["minicpm"], cfg_payload.get("vision"))
        except Exception as exc:
            print(f"[WIN-SETTINGS] Startup hydrate warning: {exc}", flush=True)

    def _sync_runtime_config_from_backend(self) -> None:
        """Apply `/v1/config` runtime settings (`virtual_cursor`, `capture.max_edge` / `capture.jpeg_quality`)."""
        http_base = self._http_base()
        try:
            with _NO_PROXY_OPENER.open(f"{http_base}/v1/config", timeout=2.0) as r:
                cfg = json.loads(r.read())
        except Exception as exc:
            print(f"[WIN-CONFIG] config sync skipped: {exc}", flush=True)
            return
        if not isinstance(cfg, dict):
            return
        if isinstance(cfg.get("virtual_cursor"), bool):
            self.virtual_cursor_enabled = bool(cfg["virtual_cursor"])
        cap = cfg.get("capture")
        if not isinstance(cap, dict):
            return
        try:
            if cap.get("max_edge") is not None:
                self.max_edge = max(640, min(3840, int(cap["max_edge"])))
        except (TypeError, ValueError):
            pass
        try:
            if cap.get("jpeg_quality") is not None:
                self.jpeg_quality = max(30, min(95, int(cap["jpeg_quality"])))
        except (TypeError, ValueError):
            pass

    def _revoke_control(self):
        if self._teaching_only or not _local_runtime(self.ws_url):
            return
        # Close the local input gate before scheduling any network work.
        self._teaching_only = True
        self._standby_allowed = self.continuous_screen = False
        self._duplex_consent = None
        self._post_net('revoke', None)
        self._mute_mic()

    def _confirm_reconnect(self, request):
        from tkinter import messagebox
        if request is None or request is not self._reconnect_request or request.is_set() or self.stop_flag.is_set():
            return
        access = '按需读取屏幕进行教学（不允许控制）' if self._teaching_only else '读取屏幕和操作桌面'
        approved = messagebox.askyesno(
            '重新连接 Windive',
            f'连接已断开。是否重新加载模型配置，并允许新连接{access}？\n'
            '麦克风和唤醒待机将保持关闭，不会重发旧指令。',
            parent=self.root, default=messagebox.NO)
        if approved and request is self._reconnect_request and not self.stop_flag.is_set():
            self.net_loop.call_soon_threadsafe(request.set)

    async def _network_main(self) -> None:
        import websockets

        _ensure_loopback_no_proxy()
        self.net_loop = asyncio.get_running_loop()
        self._live_state_event = asyncio.Event()
        t0 = time.monotonic()
        reconnecting = False

        while not self.stop_flag.is_set():
            opened = False
            try:
                await asyncio.to_thread(self._hydrate_saved_settings_to_backend)
                await asyncio.to_thread(self._sync_runtime_config_from_backend)
                async with websockets.connect(self.ws_url, max_size=24 * 1024 * 1024) as ws:
                    opened = True
                    if self.stop_flag.is_set():
                        return
                    if reconnecting:
                        self.live_on = self.standby = self._want_standby = False
                        self._reconnect_request = None
                    input_turn = False
                    frame_guard = False
                    output_epochs = False
                    connection_session = None
                    command_epoch = uuid.uuid4().hex if _local_runtime(self.ws_url) else None
                    command_pattern = None
                    last_command = 0
                    teaching = self._teaching_only

                    def revoked():
                        return not teaching and self._teaching_only

                    self.ui_queue.put(("status", "Listening" if self.live_on else "Paused"))
                    await ws.send(json.dumps({
                        "type": "session.create",
                        "id": "win_init",
                        "ts": 0.0,
                        "data": {
                            "client": "Windive-Windows/0.1",
                            **({'command_epoch': command_epoch} if command_epoch else {}),
                            "reasoning_mode": self.reasoning_mode,
                            "review_mode": self.panel.review_mode if self.panel else "default",
                            "online_help": not reconnecting and bool(self.panel and getattr(self.panel, "online_help", False)),
                            "mode": "dry-run" if teaching else "drive",
                            "modes": ["drive", "dry-run"],
                            "drive_consent": not teaching,
                            "teaching_screen": teaching,
                            "auto_approve_tasks": False,
                            "live": bool(self.live_on),
                            "capabilities": ["fresh_frame", "virtual_cursor", "empty_transcript", "windows_skills_v1", "task_plan_v1", "task_shelf_v1", "pet_subtitles", "idle_review_v1", "desktop_consent_v1", "input_receipts_v1", "voice_targets_v1", "menu_aim_v1",
                                             *(['input_turn_v1', 'frame_guard_v1'] if _local_runtime(self.ws_url) else []),
                                             'live_audio_epoch_v1', 'live_output_epoch_v1',
                                             *(["minicpm_duplex_v1"] if _local_runtime(self.ws_url) else [])],
                            "displays": [{
                                "id": 1,
                                "width_pt": self.screen_w,
                                "height_pt": self.screen_h,
                                "scale": 1.0,
                                "origin": [0, 0],
                            }],
                        },
                    }))
                    initial_audio = dict(self._duplex_consent or {}, mic_request=self._mic_generation)
                    if self.live_on:
                        await ws.send(json.dumps({"type": "live.start", "id": "win_live", "ts": 0.0, "data": initial_audio}))
                    elif getattr(self, "_want_standby", False):
                        # Do not open the device until the backend confirms local-only standby.
                        await ws.send(json.dumps({"type": "live.standby", "data": initial_audio}))
                    else:
                        await ws.send(json.dumps({"type": "live.stop", "id": "win_live_stop", "ts": 0.0, "data": {}}))
                    # Keep pending input scoped to this socket.
                    out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
                    self.out_queue = out_queue
                    if revoked():
                        out_queue.put_nowait(('revoke', None))

                    frames = _FramePublisher(ws, t0)
                    playback = RealtimePlayback(
                        active=lambda: self.live_on and bool(self._duplex_consent) and not self.stop_flag.is_set()
                                       and getattr(self.panel, "minicpm_speaker", True),
                        on_error=lambda: self.ui_queue.put(("say", "无法播放实时语音，请检查系统输出设备。仍可查看文字回复。")),
                    )
                    if self.panel:
                        self.panel.clear_voice_output = playback.clear
                    speech_active = False
                    task_running = False
                    local_capture = False
                    mic_stream = mic_queue = wake_boundary = None

                    async def sender_loop() -> None:
                        while not self.stop_flag.is_set():
                            kind, payload = await out_queue.get()
                            if revoked():
                                playback.clear()
                                try:
                                    async with asyncio.timeout(1):
                                        await ws.send(json.dumps({'type': 'client.state', 'data': {'drive_consent': False}}))
                                finally:
                                    await ws.close(code=1000, reason='desktop control revoked')
                                return
                            if kind == 'one_shot':
                                turn, packet = payload
                                if turn in (self._one_shot, self._submit_turn):
                                    async with asyncio.timeout(10):
                                        await ws.send(packet)
                                continue
                            if kind == "json":
                                if payload.get('type') == 'input.audio.end' and payload['data']['turn'] != self._submit_turn:
                                    continue
                                if payload.get("type") in ("live.stop", "live.standby", "computer.input.nack"):
                                    playback.clear()
                                async with asyncio.timeout(10):
                                    await ws.send(json.dumps(payload))
                            elif kind == "bytes":
                                async with asyncio.timeout(10):
                                    await ws.send(payload)

                    async def screen_loop() -> None:
                        prev_gray: np.ndarray | None = None
                        last_emit = 0.0
                        while not self.stop_flag.is_set():
                            # Only an explicit --live launch enables idle screen watching.
                            if self._teaching_only or frames.latest is not None and not (
                                self.live_on and (self.continuous_screen or (not local_capture and (speech_active or task_running)))
                            ):
                                prev_gray = None
                                await asyncio.sleep(0.1)
                                continue
                            await asyncio.sleep(0.24)
                            if self._teaching_only:
                                continue
                            try:
                                frame = await asyncio.to_thread(
                                    capture_windows_screen,
                                    max_edge=self.max_edge,
                                    jpeg_quality=self.jpeg_quality,
                                    seq=0,
                                )
                            except Exception:
                                continue
                            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im:
                                gray = np.asarray(im.convert("L").resize((64, 36)), dtype=np.int16)
                            now = time.monotonic()
                            if not self.live_on or not (self.continuous_screen or task_running):
                                ratio = 0.0
                            else:
                                ratio = _compute_masked_screen_diff(prev_gray, gray)
                                if prev_gray is not None and ratio < 0.005 and (now - last_emit) < 2.0:
                                    continue
                            prev_gray = gray
                            last_emit = now
                            if self._teaching_only:
                                continue
                            await frames.publish(frame, "media.frame.meta", display=1, width=frame.width,
                                                 height=frame.height, change_ratio=round(ratio, 4))

                    async def mic_loop() -> None:
                        nonlocal mic_stream, mic_queue, wake_boundary
                        try:
                            import sounddevice as sd
                        except ImportError:
                            while not self.stop_flag.is_set():
                                if self._mic_enabled:
                                    self.ui_queue.put(("mic_failed", None))
                                await asyncio.sleep(.25)
                            return
                        loop = asyncio.get_running_loop()
                        aud_seq = 0
                        # Probe compatible Windows WASAPI / DirectSound sample rates cleanly (24kHz -> device default -> 48k -> 44.1k -> 16k)
                        candidate_rates: list[int] = [24000]
                        try:
                            dev_info = sd.query_devices(kind="input")
                            if isinstance(dev_info, dict) and dev_info.get("default_samplerate"):
                                dr = int(round(float(dev_info["default_samplerate"])))
                                if dr > 0 and dr not in candidate_rates:
                                    candidate_rates.append(dr)
                        except Exception:
                            pass
                        for r_fallback in (48000, 44100, 16000):
                            if r_fallback not in candidate_rates:
                                candidate_rates.append(r_fallback)

                        while not self.stop_flag.is_set():
                            # The orb may listen for wake words without opening the voice bar.
                            if not self._mic_enabled or (not self._one_shot and self._audio_epoch is None):
                                assert self._live_state_event is not None
                                self._live_state_event.clear()
                                if not self.stop_flag.is_set():
                                    try:
                                        await asyncio.wait_for(self._live_state_event.wait(), timeout=0.5)
                                    except TimeoutError:
                                        pass
                                continue

                            generation = self._mic_generation
                            one_shot = self._one_shot
                            epoch = self._audio_epoch
                            cutoff = None
                            one_seq = 0
                            audio_q = asyncio.Queue(maxsize=100)
                            gate = VoiceGate(self.voice_profile)

                            def enqueue(data, captured, adc, now, target=audio_q) -> None:
                                if captured == self._audio_epoch and not target.full():
                                    target.put_nowait((captured, adc, now, b'' if self.voice_profile.recording.exists() else data))

                            def cb(indata: Any, _frames: int, _time_info: Any, _status: Any, enqueue=enqueue) -> None:
                                captured = self._audio_epoch
                                if self._mic_enabled and not self.stop_flag.is_set():
                                    data = bytes(indata)
                                    try:
                                        loop.call_soon_threadsafe(enqueue, data, captured,
                                            getattr(_time_info, 'inputBufferAdcTime', None), getattr(_time_info, 'currentTime', None))
                                    except Exception:
                                        pass

                            last_exc: Exception | None = None
                            for rate_try in candidate_rates:
                                if not self._mic_enabled or self.stop_flag.is_set():
                                    break
                                try:
                                    blk = max(256, int(round(rate_try * 0.04)))
                                    with sd.RawInputStream(samplerate=rate_try, blocksize=blk, channels=1, dtype="int16", callback=cb) as stream:
                                        mic_stream, mic_queue = stream, audio_q
                                        while self._mic_enabled and not self.stop_flag.is_set() and generation == self._mic_generation:
                                            try:
                                                captured, adc, now, pcm = await asyncio.wait_for(audio_q.get(), timeout=0.12)
                                            except TimeoutError:
                                                if not one_shot and epoch != self._audio_epoch and not wake_boundary:
                                                    break
                                                continue
                                            if not self._mic_enabled or generation != self._mic_generation:
                                                break
                                            if not one_shot and epoch != self._audio_epoch:
                                                if (not wake_boundary or wake_boundary[0] is not stream
                                                        or wake_boundary[1] != self._audio_epoch):
                                                    break
                                                epoch, cutoff = self._audio_epoch, wake_boundary[2]
                                                wake_boundary = None
                                                gate = VoiceGate(self.voice_profile)
                                            if captured != epoch:
                                                continue
                                            if not pcm:
                                                gate = VoiceGate(self.voice_profile)
                                                continue
                                            if cutoff is not None:
                                                # ADC timestamps and stream.time share the PortAudio clock.
                                                if not all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0
                                                           for t in (adc, now)) or adc > now:
                                                    epoch = None  # Reopen immediately, without device-error backoff.
                                                    break
                                                if cutoff - adc >= len(pcm) / (2 * rate_try):
                                                    continue
                                                skip = max(0, math.ceil((cutoff - adc) * rate_try))
                                                if skip * 2 >= len(pcm):
                                                    continue
                                                pcm = pcm[skip * 2:]
                                            if (self.live_on or one_shot) and self.panel:
                                                self.ui_queue.put(("level", _mic_rms(pcm)))
                                            if rate_try != 24000:
                                                pcm = resample_pcm16(pcm, rate_try, 24000)
                                            pcm = playback.filter_mic(pcm)
                                            try:
                                                pcm = await gate.feed(pcm)
                                            except Exception as exc:
                                                print(f"[WIN-VOICE] Verification unavailable: {type(exc).__name__}", flush=True)
                                                self.ui_queue.put(("voice_failed", None))
                                                break
                                            if not pcm or not self._mic_enabled or generation != self._mic_generation or self.stop_flag.is_set():
                                                continue
                                            if one_shot:
                                                if self._one_shot != one_shot:
                                                    break
                                                one_seq += 1
                                                self._one_seq = one_seq
                                                packet = MEDIA_HEADER.pack(3, time.monotonic() - t0, one_seq) + one_shot.to_bytes(4, 'big') + pcm
                                                out_queue.put_nowait(('one_shot', (one_shot, packet)))
                                                continue
                                            if epoch is None or epoch != self._audio_epoch:
                                                continue
                                            aud_seq += 1
                                            pkt = MEDIA_HEADER.pack(4 if epoch else 2, time.monotonic() - t0, aud_seq) + epoch + pcm
                                            await ws.send(pkt)
                                    break
                                except asyncio.CancelledError:
                                    raise
                                except Exception as exc:
                                    last_exc = exc
                                finally:
                                    mic_stream = mic_queue = wake_boundary = None
                            if (self._mic_enabled and not self.stop_flag.is_set() and generation == self._mic_generation
                                    and epoch == self._audio_epoch):
                                if last_exc is not None:
                                    print(f"[WIN-AUDIO] Microphone stream unavailable: {last_exc}", flush=True)
                                    self.ui_queue.put(("mic_failed", None))
                                await asyncio.sleep(0.25)

                    tasks = [
                        asyncio.create_task(sender_loop()),
                        asyncio.create_task(screen_loop()),
                        asyncio.create_task(mic_loop()),
                    ]
                    # A dead sender otherwise leaves the receiver open and newly
                    # submitted tasks queued forever. Reconnect, never replay.
                    def sender_finished(task):
                        if not task.cancelled() and not self.stop_flag.is_set() and not revoked():
                            asyncio.create_task(ws.close(code=1011, reason="sender stopped"))
                    tasks[0].add_done_callback(sender_finished)
                    try:
                        async for raw in ws:
                            if revoked() or not isinstance(raw, str):
                                continue
                            msg = json.loads(raw)
                            etype = msg.get("type", "")
                            d = msg.get("data") or {}
                            # A delayed wake must not install another connection's microphone epoch.
                            if (etype in ('live.state', 'live.audio', 'live.audio.clear', 'live.activity',
                                          'live.transcript', 'say', 'say.preview', 'media.frame.request',
                                          'computer.commands')
                                    and (not connection_session or msg.get('session') != connection_session)):
                                continue
                            output_epoch = None
                            if output_epochs and (etype in ('live.audio', 'live.audio.clear') or
                                                  (etype in ('say', 'say.preview') and d.get('voice_reply'))):
                                output_epoch = self._audio_epoch
                                if not self.live_on or not output_epoch or d.get('audio_epoch') != output_epoch.hex():
                                    continue
                            if etype == "session.created":
                                session = msg.get('session') or d.get('session')
                                if not isinstance(session, str) or not session or connection_session is not None:
                                    continue
                                if d.get('command_epoch') is not None:
                                    if not command_epoch or d['command_epoch'] != command_epoch:
                                        continue
                                    command_pattern = re.compile(rf'c_{command_epoch}_([0-9]{{12}})')
                                connection_session = session
                                input_turn = d.get('input_turn') is True and _local_runtime(self.ws_url)
                                frame_guard = input_turn and d.get('frame_guard') is True
                                self._audio_epoch_supported = d.get('live_audio_epoch') is True
                                output_epochs = self._audio_epoch_supported and d.get('live_output_epoch') is True
                                self._audio_epoch = None if self._audio_epoch_supported else b''
                                self._one_shot_supported = d.get('one_shot_audio') is True
                                local_capture = d.get("local_capture") is True
                                self.session_id = connection_session
                                self.ui_queue.put(("input.capabilities", d.get("input_receipts") is True))
                                self.ui_queue.put(("connected", True))
                                if self.panel:
                                    threading.Thread(target=self._read_panel_settings, daemon=True).start()
                            elif etype in ("memory.result", "history.result", "task.plan", "task.shelf", "task.voice_update", "task.review", "task.tool_output", "input.receipt",
                                           "target.choices", "target.dictionary"):
                                self.ui_queue.put((etype, d))
                            elif etype in ("task.updated", "task.outcome"):
                                task_running = etype == "task.updated" and d.get("state") == "active" and not d.get("skill")
                                self.ui_queue.put((etype, d))
                            elif etype == "live.state":
                                previous_epoch = self._audio_epoch
                                self._receive_live_state(d)
                                if previous_epoch != self._audio_epoch:
                                    if output_epochs and previous_epoch and self.live_on:
                                        playback.clear()
                                    wake_boundary = None
                                    if mic_queue is not None:
                                        while not mic_queue.empty():
                                            mic_queue.get_nowait()
                                    if d.get('awakened') and self._audio_epoch and mic_stream is not None:
                                        try:
                                            at = mic_stream.time
                                            if math.isfinite(at) and at > 0:
                                                wake_boundary = (mic_stream, self._audio_epoch, at)
                                        except Exception:
                                            pass  # No common clock: reopen rather than guess the boundary.
                                if not self.live_on:
                                    playback.clear()
                                    speech_active = False
                            elif etype == "live.audio":
                                playback.submit(d)
                            elif etype == "live.audio.clear":
                                playback.clear()
                            elif etype == "computer.label.updated":
                                lbl = d.get("detail") or d.get("label") or ("Listening" if self.live_on else "Paused")
                                if not self.live_on and str(lbl).lower() in ("idle", "listening"):
                                    lbl = "Paused"
                                self.ui_queue.put(("status", (d.get("label") or lbl, lbl)))
                            elif etype in ("live.activity", "live.transcript"):
                                speech_active = bool(d.get("active")) if etype == "live.activity" else not d.get("final")
                                self._voice_event(etype, d)
                            elif etype == "ink.draw":
                                self.ui_queue.put(("ink", d))
                            elif etype in ("say", "say.preview"):
                                structured = self.panel and (d.get("task_id") or d.get("voice_reply"))
                                content = d if structured else d.get("text", "")
                                if output_epoch:
                                    self.ui_queue.put(('voice.output', (output_epoch, etype, content)))
                                else:
                                    self.ui_queue.put((etype, content))
                            elif etype == "cursor.move":
                                nx_val = d.get("nx")
                                ny_val = d.get("ny")
                                if isinstance(nx_val, (int, float)) and isinstance(ny_val, (int, float)):
                                    cx = int(float(nx_val) * self.screen_w)
                                    cy = int(float(ny_val) * self.screen_h)
                                    self.ui_queue.put(("cursor", (cx, cy, str(d.get("verb") or "move"))))
                            elif etype == "error":
                                err_msg = str(d.get("message") or "").strip()
                                if self.panel:
                                    code = d.get("code")
                                    if "HTTP 401" in err_msg:
                                        code = "model_auth"
                                    self.ui_queue.put(("error", code))
                                elif err_msg:
                                    self.ui_queue.put(("say", err_msg[:180]))
                            elif etype == "media.frame.request":
                                req_id = d.get("request_id", "")
                                try:
                                    fresh = await asyncio.to_thread(
                                        capture_windows_screen,
                                        max_edge=self.max_edge,
                                        jpeg_quality=self.jpeg_quality,
                                        seq=0,
                                    )
                                    if not revoked():
                                        await frames.publish(fresh, "media.frame.result", request_id=req_id, ok=True)
                                except Exception:
                                    await ws.send(json.dumps({
                                        "type": "media.frame.result",
                                        "data": {"request_id": req_id, "ok": False},
                                    }))
                            elif etype == "computer.commands":
                                results = []
                                for item in d.get("cmds") or []:
                                    cid = item.get("cmd_id", "")
                                    if command_pattern:
                                        match = command_pattern.fullmatch(cid) if isinstance(cid, str) else None
                                        if not match:
                                            continue
                                        serial = int(match[1])
                                        if serial <= last_command:
                                            results.append(dict(cmd_id=cid, ok=False, error='input_unverified'))
                                            continue
                                        # Reserve before any UI or input side effect, even if the ACK is lost.
                                        last_command = serial
                                    input_ack = None
                                    line = str(item.get("line", ""))
                                    # Wire lines from SkydiveAppSession are translated into frame pixels
                                    wire_norm = line.strip()
                                    if wire_norm.startswith("double "):
                                        wire_norm = "double_click " + wire_norm[7:]
                                    elif wire_norm.startswith("click ") and wire_norm.endswith(" right"):
                                        wire_norm = "right_click " + wire_norm[6:-6].strip()
                                    parsed = parse_action_line(wire_norm)
                                    ok, err = parsed is not None, None if parsed else 'invalid_command'
                                    if self._teaching_only:
                                        parsed, ok, err = None, False, 'desktop_control_denied'
                                    if parsed and input_turn and parsed.verb in WIRE_INPUT_VERBS and (
                                            item.get('mode') != 'drive' or not item.get('input_guard')):
                                        parsed, ok, err = None, False, 'dispatch_target_changed'
                                    pointer_guard = None
                                    if parsed and frame_guard and parsed.verb in WIRE_POINTER_VERBS:
                                        def pointer_guard(ref=frames.latest, stamp=item.get('frame_guard'), cid=cid):
                                            return (ref is not None and ref is frames.latest and bool(stamp)
                                                    and stamp == wire_frame_guard(cid, ref))
                                        if (not pointer_guard() or item.get('frame_seq') != frames.latest.seq
                                                or item.get('seq') != frames.latest.seq):
                                            parsed, ok, err = None, False, 'dispatch_target_changed'
                                    if 'menu_guard' in item:
                                        try:
                                            parsed = bind_wire_move(parsed, item['menu_guard'])
                                        except ValueError:
                                            parsed, ok, err = None, False, 'dispatch_target_changed'
                                    t_exec0 = time.perf_counter()
                                    if parsed is not None:
                                        self.ui_queue.put(("action", parsed.verb))
                                        tgt = item.get("target")
                                        f_ref = frames.latest
                                        if tgt and f_ref and f_ref.width > 0:
                                            rx, ry = map_windows_coords(
                                                tgt.get("x", 0), tgt.get("y", 0), frame=f_ref,
                                                primary_bounds=(0, 0, self.screen_w, self.screen_h),
                                            )
                                            self.ui_queue.put(("cursor", (rx, ry, parsed.verb)))
                                            if parsed.verb in ("click", "double_click", "right_click", "drag"):
                                                self.ui_queue.put(("ripple", (rx, ry)))
                                        if __package__:
                                            from .pet_motion import MOUSE, action_event
                                        else:
                                            from pet_motion import MOUSE, action_event
                                        pet_id = time.monotonic_ns()
                                        pet_event = action_event(
                                            parsed, pet_id,
                                            lambda x, y: map_windows_coords(
                                                x, y, frame=f_ref,
                                                primary_bounds=get_windows_primary_bounds(),
                                                coord_space="pixel"),
                                        )
                                        if pet_event:
                                            self.ui_queue.put(("pet_action", pet_event))
                                        pet_ok = False
                                        passthrough = getattr(getattr(self, "panel", None), "agent_mouse_passthrough", None)
                                        pointer_action = parsed.verb in MOUSE
                                        try:
                                            safe = True
                                            if passthrough and pointer_action:
                                                safe = await asyncio.to_thread(passthrough, True)
                                            if self._teaching_only:
                                                ok, err = False, 'desktop_control_denied'
                                            elif safe is False:
                                                ok, err = False, "Desktop companion did not confirm click-through"
                                            else:
                                                if 'input_guard' in item and _local_runtime(self.ws_url):
                                                    res, input_ack = await execute_wire_input(
                                                        self.executor, parsed, f_ref, cid, item['input_guard'],
                                                        pointer_guard=pointer_guard)
                                                else:
                                                    res = await self.executor.execute(parsed, f_ref)
                                                ok, err = res.ok, res.error
                                                pet_ok = ok
                                        finally:
                                            if passthrough and pointer_action:
                                                passthrough(False)
                                            if pet_event:
                                                self.ui_queue.put(("pet_action_end", {"id": pet_id, "ok": pet_ok}))
                                        if not ok and err and "Windows UIPI" in str(err):
                                            self.ui_queue.put(("say", "⚠ 目标窗口为管理员权限（Windows UIPI 拦截），请人工接管或在 ⚙ 设置中点击「Restart as Admin」。"))
                                    exec_ms = round((time.perf_counter() - t_exec0) * 1000.0, 1)
                                    results.append({"cmd_id": cid, "ok": ok, "error": err, "exec_ms": exec_ms, "at": time.time()})
                                    if input_ack:
                                        results[-1]['input_ack'] = input_ack
                                if results:
                                    await ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))
                    finally:
                        playback.clear(close=True)
                        if self.panel:
                            self.panel.clear_voice_output = None
                        self.out_queue = None
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                pass
            finally:
                self.out_queue = None
                self._one_shot_supported = False
                self._audio_epoch_supported = False
                self._audio_epoch = None
                self._submit_turn = 0
                if self._one_shot:
                    self._one_shot = 0
                    self._mic_generation += 1
                    self.ui_queue.put(('live_state', dict(on=False, standby=False)))
            if not self.stop_flag.is_set():
                self.live_on = False
                self.standby = False
                self._mic_deadline = None
                self.ui_queue.put(("status", "Reconnecting"))
                if opened:
                    # Do not rehydrate credentials, reconnect, or capture even a
                    # first frame until the UI grants this new connection access.
                    reconnecting = True
                    self._connection_generation += 1
                    self._mic_generation += 1
                    self._duplex_consent = None
                    self._want_standby = self.continuous_screen = False
                    self._standby_allowed = False
                    request = self._reconnect_request = asyncio.Event()
                    self.ui_queue.put(('reconnect.request', request))
                    while not request.is_set() and not self.stop_flag.is_set():
                        try:
                            await asyncio.wait_for(request.wait(), .25)
                        except TimeoutError:
                            pass
                    if self.stop_flag.is_set():
                        return
                await asyncio.sleep(1.5)

    def _poll_release(self):
        self.root.after(30 * 60 * 1000, self._poll_release)
        if self.auto_update_check and not self.panel.downloaded:
            self.panel.check_updates()

    def _resume_update(self):
        if self.stop_flag.is_set() or not self.panel.downloaded:
            return
        if self.panel.chat.active or self.panel.saving:
            self.panel.receive("update_progress", "等待任务或设置保存完成后更新")
            self.root.after(2000, self._resume_update)
            return
        if getattr(self, "owns_backend", False) and (not self.panel.ready or not self.session_id):
            if not getattr(self, "_update_wait_since", None):
                self._update_wait_since = time.monotonic()
            if time.monotonic() - self._update_wait_since > 45:
                self._update_wait_since = None
                self.panel.receive("update_download", ("未连接到本机后台，已保留安装包。重连后可重试", self.panel.downloaded))
                return
            self.panel.receive("update_progress", "等待本机服务重新连接后更新")
            self.root.after(2000, self._resume_update)
            return
        self._update_wait_since = None
        self.panel.receive("update_progress", "正在安装，完成后将自动重启…")
        self.panel.install_update(self.panel.downloaded)

    def _history_result(self, data):
        from tkinter import messagebox

        action, self._history_action = getattr(self, '_history_action', None), None
        if not _local_runtime(self.ws_url):
            return
        status = data.get('status')
        if status != 'review':
            self._show_caption({'cleared': '已清除当前归档的事件记录。', 'enabled': '已开启摘要记录。',
                'disabled': '已停止摘要记录。', 'busy': '请在任务和语音结束后重试。',
                'stale': '记录已变化或确认已过期，请重新核对。'}.get(status, '本机摘要暂不可用。'))
            return
        if not action or not data.get('token') or type(data.get('enabled')) is not bool:
            return
        payload = {'token': data['token']}
        if action == '记录摘要':
            event = 'history.record'
            payload['enabled'] = not data['enabled']
            prompt = ('停止' if data['enabled'] else '开启') + '当前归档的事件及计时记录？已有记录不变。'
        else:
            event = 'history.clear'
            labels = {'confirmed': '复核通过', 'executed': '已执行，待核实', 'paused': '暂停',
                      'interrupted': '中断', 'stopped': '停止', 'error': '出错'}
            rows = [r['time'] + '  ' + labels.get(r['state'], '未核实') for r in data['recent']]
            state = '记录中' if data['enabled'] else '已停记'
            if data.get('capacity') == 0 and data['enabled']:
                state = '摘要空间不足，无法新增记录'
            prompt = state + f" · {data['size']} 字节\n"
            prompt += '\n'.join(rows) or '暂无可回看的任务摘要。'
            if not data['size']:
                messagebox.showinfo('任务摘要', prompt, parent=self.root)
                return
            prompt += '\n\n清除当前归档的全部事件及计时记录（含早期记录）？不影响任务、记忆和技能。'
        if messagebox.askyesno('任务摘要', prompt, parent=self.root, default=messagebox.NO):
            if not self._submit_event(event, payload):
                self._show_caption('未收到结果，请重新核对。')

    def _memory_result(self, data):
        from tkinter import messagebox

        if not _local_runtime(self.ws_url):
            return
        status = data.get('status')
        if status == 'review' and type(data.get('count')) is int and data.get('token'):
            if messagebox.askyesno('清除本地记忆',
                    f"清除 {data['count']} 条任务、偏好及应用记忆，并重置当前推理上下文？\n"
                    '不会清除对话列表、待恢复任务、历史文件或本地技能。',
                    parent=self.root, default=messagebox.NO, icon=messagebox.WARNING):
                if not self._submit_event('memory.clear', {'token': data['token']}):
                    self._show_caption('未收到清除结果，请重新核对。')
            return
        self._show_caption({'cleared': '已清除本地记忆。', 'busy': '请在任务和语音结束后重试。',
                            'empty': '没有本地记忆。', 'stale': '记忆已变化或确认已过期，请重新核对。'
                            }.get(status, '本地记忆暂不可用，请检查本机授权。'))

    def _start_tray(self):
        try:
            import pystray
            from PIL import Image, ImageDraw
            image = Image.new("RGBA", (64, 64))
            draw = ImageDraw.Draw(image)
            draw.ellipse((2, 2, 61, 61), fill="#112337", outline="#5eead4", width=4)
            draw.line([(14,21),(22,43),(32,29),(42,43),(50,21)], fill="#5eead4", width=5)
            def item(label, action, default=False):
                return pystray.MenuItem(label, lambda: self.ui_queue.put(("tray", action)), default=default)
            menu = pystray.Menu(item("打开对话", "对话", True), item("任务进度", "任务"),
                                pystray.MenuItem('停止控制，切换到只读教学',
                                    lambda: self.ui_queue.put(('tray', '撤回控制')),
                                    visible=lambda _: _local_runtime(self.ws_url),
                                    enabled=lambda _: not self._teaching_only),
                                item('重新连接', '重新连接'),
                                item(lambda _: '结束并发送' if self._one_shot else '单次语音', '单次语音'),
                                item('回看与清除任务摘要…', '回看摘要'), item('摘要记录设置…', '记录摘要'),
                                item('清除本地记忆…', '清除记忆'), item("检查更新", "更新"),
                                pystray.Menu.SEPARATOR, item("退出", "退出"))
            self.tray = pystray.Icon("Windive", image, "Windive", menu)
            threading.Thread(target=self.tray.run, daemon=True).start()
        except Exception as exc:
            print("[tray]", exc)

    def _panel_shortcut(self, user):
        from ctypes import wintypes as wt
        # Thread-owned registration: no keyboard hook, no repeat, no microphone.
        if not user.RegisterHotKey(None, 1, 0x4006, 0x77):  # Ctrl+Shift+F8, MOD_NOREPEAT
            self.ui_queue.put(('shortcut_failed', None))
            return
        try:
            message = wt.MSG()
            while not self.stop_flag.wait(.025):
                if user.PeekMessageW(ctypes.byref(message), None, 0x312, 0x312, 1) and message.wParam == 1:
                    self.ui_queue.put(('tray', '对话'))
        finally:
            user.UnregisterHotKey(None, 1)

    async def _probe_update_session(self):
        # The updater has a 45 s watchdog. A waiting user is not a failed install.
        import websockets
        if not _local_runtime(self.ws_url):
            return False
        _ensure_loopback_no_proxy()
        async with asyncio.timeout(8):
            async with websockets.connect(self.ws_url, max_size=65536) as ws:
                await ws.send(json.dumps(dict(type='session.create', data=dict(
                    mode='dry-run', drive_consent=False, live=False))))
                reply = json.loads(await ws.recv())
                return reply.get('type') == 'session.created' and bool(reply.get('session'))

    def _startup_consent(self):
        from tkinter import messagebox
        if os.environ.get('WINDIVE_READY_ID'):
            if not asyncio.run(self._probe_update_session()):
                return False
            _confirm_startup()
        target = urlsplit(self.ws_url).hostname
        self._teaching_only = False
        if _local_runtime(self.ws_url):
            control = messagebox.askyesnocancel('Windive 桌面权限',
                f'连接 {target}，允许读取屏幕并操作桌面吗？\n'
                '是：允许看屏和操作。\n否：仅按需看屏教学，不操作。\n取消：退出。\n'
                '屏幕内容可能发送至配置的模型服务。',
                parent=self.root, default=messagebox.CANCEL)
            if control is None:
                return False
            self._teaching_only = not control
        elif not messagebox.askyesno('Windive 桌面权限',
                f'本次运行是否允许 Windive 连接 {target}，读取屏幕并操作桌面？\n'
                '屏幕内容可能发送至配置的模型服务。选择“否”将退出。',
                parent=self.root, default=messagebox.NO):
            return False
        self._standby_allowed = False
        if self._teaching_only:
            self._want_standby = self.continuous_screen = False
            self._apply_live_state(False, status_hint='Paused')
            return True
        if self.live_on:
            self._want_standby = False
            if not messagebox.askyesno('实时语音', '是否开启麦克风和持续看屏？音视频可能发送至配置的模型服务。',
                                       parent=self.root, default=messagebox.NO):
                self.continuous_screen = False
                self._apply_live_state(False, status_hint='Paused')
        elif self._want_standby:
            self._standby_allowed = self._want_standby = messagebox.askyesno(
                '语音唤醒', '是否允许麦克风在本机监听唤醒词？唤醒后语音可能发送至配置的模型服务。',
                parent=self.root, default=messagebox.NO)
        return True

    def run(self) -> None:
        try:
            approved = self._startup_consent()
        except (ImportError, OSError, RuntimeError, ValueError):
            approved = False
        if not approved:
            self._quit_app()
            return
        if self.panel:
            self.root.after(2000, self._poll_release)
            if any((APP_ROOT / name).is_file() for name in ("Windive.exe", "MiniSkydive.exe")) and not (APP_ROOT / ".git").exists():
                self.root.after(750, self._poll_maintenance)
            self._start_tray()
            if getattr(self, 'panel_hotkey', False) and sys.platform == 'win32':
                threading.Thread(target=self._panel_shortcut, args=(ctypes.windll.user32,), daemon=True).start()
        net_thread = threading.Thread(target=lambda: asyncio.run(self._network_main()), daemon=True)
        net_thread.start()
        self.root.after(40, self._ui_tick)
        try:
            self.root.mainloop()
        finally:
            self.stop_flag.set()
            if getattr(self, "tray", None):
                self.tray.stop()


class _HeadlessTkStub:
    """Minimal UI stub used when a minimal Python distribution lacks `_tkinter` (falls back to Edge/Browser `--app` UI)."""

    class _Widget:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._text = str(_kw.get("text", ""))
            self.config_kwargs: dict[str, Any] = dict(_kw)

        def pack(self, *_a: Any, **_kw: Any) -> None: pass
        def pack_forget(self) -> None: pass
        def bind(self, *_a: Any, **_kw: Any) -> None: pass
        def configure(self, **_kw: Any) -> None:
            self.config_kwargs.update(_kw)
            if "text" in _kw:
                self._text = str(_kw["text"])
        def title(self, *_a: Any) -> None: pass
        def overrideredirect(self, *_a: Any) -> None: pass
        def attributes(self, *_a: Any) -> None: pass
        def wm_attributes(self, *_a: Any) -> None: pass
        def geometry(self, *_a: Any) -> None: pass
        def update_idletasks(self) -> None: pass
        def winfo_id(self) -> int: return 0
        def winfo_x(self) -> int: return 0
        def winfo_y(self) -> int: return 0
        def insert(self, *_a: Any) -> None: pass
        def get(self) -> str: return self._text
        def delete(self, *_a: Any) -> None: self._text = ""
        def create_text(self, *_a: Any, **_kw: Any) -> int: return 1
        def create_rectangle(self, *_a: Any, **_kw: Any) -> int: return 2
        def create_line(self, *_a: Any, **_kw: Any) -> int: return 3
        def create_oval(self, *_a: Any, **_kw: Any) -> int: return 4
        def bbox(self, *_a: Any) -> tuple[int, int, int, int]: return (0, 0, 100, 24)
        def tag_lower(self, *_a: Any) -> None: pass

    class StringVar:
        def __init__(self, value: str = "") -> None: self._v = value
        def get(self) -> str: return self._v
        def set(self, v: str) -> None: self._v = v

    class Tk(_Widget):
        def __init__(self) -> None:
            super().__init__()
            self._stopped = False

        def after(self, ms: int, fn: Any) -> None:
            if not self._stopped:
                t = threading.Timer(ms / 1000.0, fn)
                t.daemon = True
                t.start()

        def mainloop(self) -> None:
            while not self._stopped:
                time.sleep(0.2)

        def destroy(self) -> None:
            self._stopped = True

    Toplevel = Frame = Label = Entry = Button = Radiobutton = Canvas = _Widget


def _load_tk_or_fallback(http_console_url: str) -> Any:
    try:
        import tkinter as tk

        return tk, False
    except Exception as exc:
        print(f"[WIN-UI] tkinter unavailable ({exc}); opening Web Console at {http_console_url}", flush=True)
        try:
            webbrowser.open(http_console_url)
        except Exception:
            pass
        return _HeadlessTkStub, True


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description="Windive Native Windows Companion")
    ap.add_argument("--url", default="ws://127.0.0.1:8790/v1/session")
    ap.add_argument("--max-edge", type=int, default=1280)
    ap.add_argument('--panel-hotkey', action='store_true', help='Enable Ctrl+Shift+F8 to open the panel without opening the mic')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--paused", action="store_true", help="Start with microphone and continuous screen capture paused")
    mode.add_argument("--live", action="store_true", help="Start listening with continuous screen updates")
    ap.add_argument("--owns-backend", action="store_true", help="Shut down launcher-spawned local backend on Quit if no other sessions are active")
    ap.add_argument("--backend-id", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    http_console = args.url.replace("wss://", "https://").replace("ws://", "http://").split("/v1/")[0] + "/console"
    tk_mod, _ = _load_tk_or_fallback(http_console)
    client = MiniSkydiveWindowsClient(
        args.url,
        max_edge=args.max_edge,
        tk_module=tk_mod,
        owns_backend=bool(args.owns_backend),
        backend_id=args.backend_id,
    )
    client.panel_hotkey = args.panel_hotkey
    if args.paused:
        client._want_standby = False
    if args.live:
        client.continuous_screen = True
        client._apply_live_state(True, status_hint="Listening")
    client.run()


if __name__ == "__main__":
    main()
