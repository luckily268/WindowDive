"""Read-only Windows popup discovery and agent-only mouse trajectory filtering."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass, field
import hashlib
import json
import sys

from ..types import ActionCommand


def contains(rect, point):
    x, y = point
    l, t, r, b = rect
    return l <= x < r and t <= y < b


@dataclass(frozen=True)
class Cascade:
    identity: tuple
    origin: tuple
    parent: tuple
    item: tuple
    child: tuple

    def protects(self, point):
        # The real cursor stays at the apex until a waypoint is released.
        if contains(self.child, point):
            return False
        if point == self.origin:
            return True
        x, y = self.origin
        left, top, right, bottom = self.child
        edge = left if x < left else right
        dx, dy = point[0] - x, point[1] - y
        span = edge - x
        if left <= x < right or not 0 < abs(dx) < abs(span) or dx * span <= 0:
            return False
        return (top - y) * abs(dx) <= dy * abs(span) <= (bottom - y) * abs(dx)

    def needs_dwell(self, point):
        # A gap between popups is safe to skip in a path, but has no sibling to hover.
        return contains(self.parent, point) and not contains(self.item, point) and self.protects(point)


@dataclass(frozen=True, kw_only=True)
class MenuMove(ActionCommand):
    # Local metadata only. Preserve the original action's wire arguments and raw text.
    cascade: Cascade = field(repr=False)
    activity: tuple = field(repr=False)
    bounds: tuple = field(repr=False)
    point: tuple = field(repr=False)


def fingerprint(cascade, activity, bounds, point):
    # Compare the same desktop across processes without transmitting window handles.
    if not cascade:
        return None
    state = (cascade.identity, cascade.origin, cascade.parent, cascade.item, cascade.child,
             activity, bounds, point)
    return hashlib.sha256(json.dumps(state, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class WireMove(ActionCommand):
    guard: str = field(repr=False)
    dwell: bool = False


def bind_wire_move(command, guard, *, dwell=False):
    if not command or command.verb != 'move' or not isinstance(guard, str) or len(guard) != 64:
        raise ValueError('dispatch_target_changed')
    return WireMove(command.verb, command.args, command.raw, command.emitted_at, guard=guard, dwell=dwell)


class _MenuBarInfo(ct.Structure):
    _fields_ = [('size', wt.DWORD), ('rect', wt.RECT), ('menu', wt.HMENU),
                ('submenu', wt.HWND), ('flags', wt.DWORD)]


def _bounds(rect):
    return rect.left, rect.top, rect.right, rect.bottom


def _classic(u, hwnd, origin):
    def popup(handle):
        info = _MenuBarInfo(ct.sizeof(_MenuBarInfo))
        if u.GetMenuBarInfo(handle, -4, 0, ct.byref(info)) and info.menu:
            return info.menu, _bounds(info.rect)
        return None, None

    menu, parent = popup(hwnd)
    if not menu or not contains(parent, origin):
        return None
    u.MenuItemFromPoint.argtypes = [wt.HWND, wt.HMENU, wt.POINT]
    index = u.MenuItemFromPoint(hwnd, menu, wt.POINT(*origin))
    u.GetSubMenu.restype = wt.HMENU
    child = u.GetSubMenu(wt.HMENU(menu), index) if index >= 0 else None
    rect = wt.RECT()
    if not child or not u.GetMenuItemRect(hwnd, wt.HMENU(menu), index, ct.byref(rect)):
        return None
    found = []

    @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def visit(handle, _):
        window = wt.HWND(handle)
        name = ct.create_unicode_buffer(32)
        if u.IsWindowVisible(window) and u.GetClassNameW(window, name, len(name)) and name.value == '#32768':
            other, bounds = popup(window)
            if other == child:
                found.append(Cascade((hwnd.value, menu, handle, child), origin, parent, _bounds(rect), bounds))
                return False
        return True

    u.EnumThreadWindows(u.GetWindowThreadProcessId(hwnd, None), visit, 0)
    return found[0] if found else None


def _modern(origin):
    # XAML flyouts need not have an HMENU. Only trust an expanded item's own
    # visible MenuControl, not an unrelated window next to the pointer.
    import uiautomation as auto
    with auto.UIAutomationInitializerInThread():
        item = auto.ControlFromPoint(*origin)
        for _ in range(5):
            if not item:
                return None
            if item.ControlTypeName == 'MenuItemControl':
                break
            item = item.GetParentControl()
        else:
            return None
        pattern = item.GetExpandCollapsePattern()
        if not pattern or pattern.ExpandCollapseState != auto.ExpandCollapseState.Expanded:
            return None
        parent = item.GetParentControl()
        pid = item.ProcessId
        if (not pid or not parent or parent.ControlTypeName != 'MenuControl' or parent.ProcessId != pid
                or item.IsOffscreen or parent.IsOffscreen):
            return None
        outer, row = _bounds(parent.BoundingRectangle), _bounds(item.BoundingRectangle)
        if not contains(outer, origin) or not contains(row, origin):
            return None
        parent_id, item_id = tuple(parent.GetRuntimeId() or ()), tuple(item.GetRuntimeId() or ())
        if not parent_id or not item_id or parent_id == item_id:
            return None

        # A detached popup may be explicitly controlled by the item instead of
        # being its UIA child. Never search unrelated desktop windows by proximity.
        candidates = item.GetChildren()
        controlled = item.Element.CurrentControllerFor
        if controlled:
            count = controlled.Length
            if count > 8:
                return None
            candidates.extend(auto.Control.CreateControlFromElement(controlled.GetElement(i)) for i in range(count))
        matches = set()
        for child in candidates:
            if (not child or child.ControlTypeName != 'MenuControl' or child.IsOffscreen
                    or child.ProcessId != pid):
                continue
            rid = tuple(child.GetRuntimeId() or ())
            rect = _bounds(child.BoundingRectangle)
            left, top, right, bottom = rect
            if (not rid or rid in (parent_id, item_id) or left >= right or top >= bottom
                    or left <= origin[0] < right or top >= row[3] or bottom <= row[1]):
                return None
            matches.add(Cascade((pid, parent_id, item_id, rid), origin, outer, row, rect))
        if len(matches) == 1:
            return matches.pop()
    return None


def discover(origin):
    if sys.platform != 'win32':
        return None
    previous = None
    try:
        u = ct.WinDLL('user32')
        if hasattr(u, 'SetThreadDpiAwarenessContext'):
            u.SetThreadDpiAwarenessContext.restype = wt.HANDLE
            previous = u.SetThreadDpiAwarenessContext(wt.HANDLE(-4))
        u.WindowFromPoint.argtypes = [wt.POINT]
        u.WindowFromPoint.restype = wt.HWND
        hwnd = wt.HWND(u.WindowFromPoint(wt.POINT(*origin)))
        name = ct.create_unicode_buffer(128)
        if not hwnd or not u.GetClassNameW(hwnd, name, len(name)):
            return None
        if name.value == '#32768':
            return _classic(u, hwnd, origin)
        if name.value in ('Xaml_WindowedPopupClass', 'Microsoft.UI.Content.PopupWindowSiteBridge',
                          'Windows.UI.Core.CoreWindow', 'Microsoft.UI.Content.DesktopChildSiteBridge'):
            return _modern(origin)
    except Exception:
        # Providers can disappear mid-read; never infer a popup from proximity.
        return None
    finally:
        if previous:
            u.SetThreadDpiAwarenessContext(wt.HANDLE(previous))
    return None
