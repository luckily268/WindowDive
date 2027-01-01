"""Find an existing app by its process, without reading window titles or UIA trees."""
from __future__ import annotations

import asyncio
import ctypes
import ntpath
import os
from contextlib import contextmanager
from contextvars import ContextVar
from ctypes import wintypes as w
from dataclasses import dataclass

from .local_windows import check_dispatch


# Keys are launcher aliases after WINDOWS_APP_ALIASES. Launchers and actual
# window hosts can have different names, especially with packaged apps.
_HOSTS = {
    "calc": ("calculatorapp", "calculator", "calc"),
    "wechat": ("wechat", "weixin"),
    "ms-settings:": ("systemsettings",),
    "wt": ("windowsterminal",),
    "microsoft excel": ("excel",),
    "microsoft word": ("winword",),
    "word": ("winword",),
    "microsoft powerpoint": ("powerpnt",),
    "powerpoint": ("powerpnt",),
}
_APPS = {
    "notepad", "chrome", "msedge", "firefox", "code", "mspaint", "explorer",
    "taskmgr", "douyin", "qq", "feishu", "dingtalk", "cloudmusic",
    "excel", "winword", "powerpnt", "onenote", "outlook", "wps",
}
_speculative = ContextVar("windive_speculative_open", default=False)


@contextmanager
def suppress_task_view():
    """A partial utterance may prepare a launch, but should never enter Task View."""
    token = _speculative.set(True)
    try:
        yield
    finally:
        _speculative.reset(token)


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    host_pid: int
    image: str
    cloaked: bool


class _Desktop:
    """Private prototypes avoid changing the shared ctypes.windll ABI."""
    def __init__(self):
        self.user = u = ctypes.WinDLL("user32")
        self.dwm = ctypes.WinDLL("dwmapi")
        self.enumerator = ctypes.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        u.EnumWindows.argtypes = [self.enumerator, w.LPARAM]
        u.GetForegroundWindow.restype = w.HWND
        u.GetWindow.argtypes = [w.HWND, w.UINT]
        u.GetWindow.restype = w.HWND
        u.FindWindowExW.argtypes = [w.HWND, w.HWND, w.LPCWSTR, w.LPCWSTR]
        u.FindWindowExW.restype = w.HWND
        u.GetWindowThreadProcessId.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)]
        u.GetClassNameW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
        u.GetWindowLongW.argtypes = [w.HWND, ctypes.c_int]
        u.ShowWindowAsync.argtypes = [w.HWND, ctypes.c_int]
        for fn in (u.IsWindowVisible, u.IsIconic, u.SetForegroundWindow, u.IsWindowEnabled):
            fn.argtypes = [w.HWND]
        self.dwm.DwmGetWindowAttribute.argtypes = [w.HWND, w.DWORD, w.LPVOID, w.DWORD]

    def pid(self, hwnd):
        pid = w.DWORD()
        self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value

    def class_name(self, hwnd):
        name = ctypes.create_unicode_buffer(128)
        self.user.GetClassNameW(hwnd, name, len(name))
        return name.value

    def identify(self, hwnd, cache=None):
        import psutil

        u = self.user
        if not u.IsWindowVisible(hwnd) or u.GetWindow(hwnd, 4):  # GW_OWNER
            return None
        if u.GetWindowLongW(hwnd, -20) & (0x80 | 0x08000000):  # TOOLWINDOW, NOACTIVATE
            return None
        pid = host = self.pid(hwnd)
        if not pid or pid == os.getpid():
            return None
        kind = self.class_name(hwnd)
        if kind == "ApplicationFrameWindow":
            child = u.FindWindowExW(hwnd, None, "Windows.UI.Core.CoreWindow", None)
            if not child or not (host := self.pid(child)):
                return None
        try:
            if cache is None:
                cache = {}
            if host not in cache:
                cache[host] = ntpath.basename(psutil.Process(host).exe()).casefold().removesuffix(".exe")
            image = cache[host]
        except (psutil.Error, OSError):
            return None
        # Explorer also owns the shell, taskbar, wallpaper and system dialogs.
        if image == "explorer" and kind not in {"CabinetWClass", "ExploreWClass"}:
            return None
        if kind in {"#32770", "#32768", "Windows.UI.Core.CoreWindow"}:
            return None
        flags = w.DWORD()
        # DWMWA_CLOAKED. App-hidden surfaces are not switchable. A shell-cloaked
        # window may belong to another virtual desktop. Never force it visible.
        self.dwm.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(flags), ctypes.sizeof(flags))
        if flags.value & 1:
            return None
        return Window(hwnd, pid, host, image, bool(flags.value))

    def find(self, hosts):
        matches, cache = [], {}

        @self.enumerator
        def collect(hwnd, _):
            info = self.identify(hwnd, cache)
            if info and info.image in hosts:
                matches.append(info)
            return True

        self.user.EnumWindows(collect, 0)
        # EnumWindows supplies the z-order. Prefer this desktop, then foreground,
        # then the topmost matching window. Do not guess by document title.
        active = self.user.GetForegroundWindow()
        return min(matches, key=lambda w: (w.cloaked, w.hwnd != active), default=None)

    def can_show_task_view(self, foreground):
        if not foreground or self.user.GetForegroundWindow() != foreground:
            return False
        if self.class_name(foreground) in {"MultitaskingViewFrame", "XamlExplorerHostIslandWindow"}:
            return False
        # Do not mix injected shortcuts with a user's drag or held modifiers.
        return not any(self.user.GetAsyncKeyState(vk) & 0x8000
                       for vk in (1, 2, 4, 9, 16, 17, 18, 91, 92))


def _hosts(mapped):
    key = mapped.casefold().removesuffix(".exe")
    return _HOSTS.get(key, (key,) if key in _APPS else ())


async def preview(mapped):
    hosts = _hosts(mapped)
    if hosts and os.name == 'nt':
        def lookup():
            check_dispatch()
            return _Desktop().find(hosts)

        return await asyncio.to_thread(lookup)


async def reuse(mapped, show_task_view, hint=None):
    """Return False only for a normal launch. Stop on any uncertain switch."""
    hosts = _hosts(mapped)
    if not hosts or os.name != "nt":
        return False
    desktop = _Desktop()
    u = desktop.user
    original = u.GetForegroundWindow()
    # Only a still-foreground match can safely bypass a new z-order search.
    if (hint and hint.hwnd == original and hint.image in hosts and not hint.cloaked
            and desktop.identify(original) == hint):
        target = hint
    else:
        target = await asyncio.to_thread(desktop.find, hosts)
    check_dispatch()
    if not target:
        return False
    hwnd = target.hwnd
    # The user may have switched windows during discovery. Check both ends.
    if desktop.identify(hwnd) != target or u.GetForegroundWindow() not in {original, hwnd}:
        raise RuntimeError("window_activation_required")
    if not target.cloaked and u.IsWindowEnabled(hwnd):
        if u.IsIconic(hwnd):
            check_dispatch()
            u.ShowWindowAsync(hwnd, 9)  # SW_RESTORE
        if u.GetForegroundWindow() != hwnd:
            check_dispatch()
            u.SetForegroundWindow(hwnd)
        for _ in range(10):
            check_dispatch()
            if u.GetForegroundWindow() == hwnd and not u.IsIconic(hwnd):
                if desktop.identify(hwnd) == target and u.IsWindowEnabled(hwnd):
                    return True
                break
            await asyncio.sleep(.025)
    check_dispatch()
    if not _speculative.get():
        # Revalidate on the input thread, even if the thread pool was busy.
        await show_task_view(lambda: desktop.identify(hwnd) == target and desktop.can_show_task_view(original))
        raise RuntimeError("task_view_required")
    raise RuntimeError("window_activation_required")
