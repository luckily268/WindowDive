"""Synthetic HWNDs only. No test should switch the real desktop or press Win+Tab."""
import asyncio
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skydive_agent.actions import app_windows as apps, windows_executor as win
from skydive_agent.actions.local_windows import bind_dispatch, match_windows_command
from skydive_agent.actions.parser import parse_action_line


@pytest.fixture
def desktop(monkeypatch):
    api = apps._Desktop.__new__(apps._Desktop)
    api.user = u = Mock()
    u.GetForegroundWindow.return_value = 100
    u.GetAsyncKeyState.return_value = 0
    u.IsWindowEnabled.return_value = True
    u.IsIconic.return_value = False
    u.SetForegroundWindow.side_effect = lambda h: setattr(u.GetForegroundWindow, "return_value", h)
    api.class_name = Mock(return_value="App")
    api.enumerator = lambda f: f
    api.windows = {}
    u.EnumWindows.side_effect = lambda cb, _: [cb(h, 0) for h in api.windows]
    api.identify = Mock(side_effect=lambda h, cache=None: api.windows.get(h))
    monkeypatch.setattr(apps, "_Desktop", lambda: api)
    monkeypatch.setattr(apps, "os", SimpleNamespace(name="nt", getpid=os.getpid))
    monkeypatch.setattr(win, "sys", SimpleNamespace(platform="win32"))
    api.launch = Mock()
    monkeypatch.setattr(win.os, "startfile", api.launch, raising=False)
    monkeypatch.setattr(win.shutil, "which", lambda name: name)
    api.executor = win.WindowsExecutor(app_open_wait_ms=0)
    api.keys = Mock()
    monkeypatch.setattr(api.executor, "_exec_win32_sync", api.keys)
    return api


def run(desktop, text="打开微信", *, model=False):
    cmd = parse_action_line(text) if model else match_windows_command(text)
    return asyncio.run(desktop.executor.execute(cmd, None))


@pytest.mark.parametrize("text,model,wait,expected", [
    ('open_app "Example"', True, 200, 10.4),
    ('open_url "https://example.invalid"', True, 200, 10.4),
    ('open_app "Example"', True, 0, None),
    ("打开记事本", False, 200, None),
])
def test_launch_settle_starts_after_dispatch(desktop, monkeypatch, text, model, wait, expected):
    now = 10.0

    async def launch(*args, **kwargs):
        nonlocal now
        now += .4  # Launcher work must not count as waiting for the screen.

    async def sleep(delay):
        nonlocal now
        now += delay

    monkeypatch.setattr(win, "time", SimpleNamespace(monotonic=lambda: now, perf_counter=lambda: now))
    monkeypatch.setattr(win, "asyncio", SimpleNamespace(sleep=sleep))
    desktop.executor._open_app = desktop.executor._open_url = launch
    desktop.executor.app_open_wait_ms = wait
    result = run(desktop, text, model=model)
    assert result.ok and result.settle_started == expected
    assert result.elapsed_ms == pytest.approx(600 if expected else 400)
    assert "settle_started" not in result.to_dict()


@pytest.mark.parametrize("line", ["drag 1 2 3 4", "stroke 1 2 30 40 60 70", "circle 200 120 18"])
def test_voice_interruption_releases_held_button(monkeypatch, line):
    monkeypatch.setattr(win, "check_windows_uipi_target", lambda *a: (True, ""))
    monkeypatch.setattr(win, "enable_windows_dpi_awareness", lambda: None)
    for name in ("get_windows_primary_bounds", "get_windows_virtual_bounds"):
        monkeypatch.setattr(win, name, lambda: (0, 0, 1000, 800))
    ex = win.WindowsExecutor()
    ex._move_abs = ex._check_landing = Mock()
    events = []
    ex._send_inputs = events.extend
    ex._mouse_input = lambda flags, *a: flags
    with bind_dispatch(lambda: len(events) < 2), pytest.raises(RuntimeError, match="partial_input"):
        ex._exec_win32_sync(parse_action_line(line), None)
    assert len(events) == 3
    assert events[0] == win.MOUSEEVENTF_LEFTDOWN and events[-1] == win.MOUSEEVENTF_LEFTUP


@pytest.mark.parametrize("line", ["click 10 20", "drag 10 20 90 40", "scroll 10 20 0 50"])
def test_foreground_switch_at_pointer_landing_blocks_input(monkeypatch, line):
    monkeypatch.setattr(win, "check_windows_uipi_target", lambda *a: (True, ""))
    monkeypatch.setattr(win, "enable_windows_dpi_awareness", lambda: None)
    for name in ("get_windows_primary_bounds", "get_windows_virtual_bounds"):
        monkeypatch.setattr(win, name, lambda: (0, 0, 1000, 800))
    ex = win.WindowsExecutor()
    ex._move_abs = Mock()
    ex._check_landing = Mock()
    ex._send_inputs = Mock()
    with bind_dispatch(lambda: True, pointer_guard=lambda: not ex._move_abs.called):
        with pytest.raises(RuntimeError, match="dispatch_target_changed"):
            ex._exec_win32_sync(parse_action_line(line), None)
    ex._send_inputs.assert_not_called()


@pytest.mark.parametrize('state', ['background', 'minimized', 'absent', 'foreground', 'url'])
def test_partial_voice_never_activates_or_launches(desktop, state, tmp_path):
    from test_windows_duplex_voice import make_runtime

    async def scenario():
        rt = make_runtime(tmp_path, desktop.executor)
        try:
            if state not in ('absent', 'url'):
                hwnd = 100 if state == 'foreground' else 5
                desktop.windows[hwnd] = apps.Window(hwnd, 1, 1, 'notepad', False)
            desktop.user.IsIconic.return_value = state == 'minimized'
            cmd = match_windows_command('打开抖音网页版' if state == 'url' else '打开记事本')
            assert cmd.verb == ('open_url' if state == 'url' else 'open_app')
            await rt.prepare_voice_command(cmd)
            desktop.user.ShowWindowAsync.assert_not_called()
            desktop.user.SetForegroundWindow.assert_not_called()
            desktop.launch.assert_not_called()
            desktop.keys.assert_not_called()
            assert not rt._voice_prepared
            if state != 'url':
                desktop.user.EnumWindows.assert_called_once()
            if state == 'foreground':
                desktop.user.GetForegroundWindow.return_value = 99
                await rt.submit_text('打开记事本', source='voice')
                desktop.user.SetForegroundWindow.assert_called_once_with(100)
        finally:
            await rt.aclose()

    asyncio.run(scenario())


def test_drive_revoked_during_window_lookup(desktop, tmp_path):
    from unittest.mock import AsyncMock
    from test_windows_duplex_voice import make_runtime, SkydiveAppSession

    async def scenario():
        base = make_runtime(tmp_path, desktop.executor)
        session = SkydiveAppSession(AsyncMock(), base)
        session._wire_executor._local_executor = Mock(return_value=desktop.executor)
        entered, release = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        desktop.windows[5] = apps.Window(5, 1, 1, 'notepad', False)
        lookup = desktop.find

        def delayed(hosts):
            loop.call_soon_threadsafe(entered.set)
            asyncio.run_coroutine_threadsafe(release.wait(), loop).result(3)
            return lookup(hosts)

        desktop.find = delayed
        try:
            await session.handle_json('{"type":"session.create","data":{"mode":"drive","drive_consent":true}}')
            await session.runtime.submit_text('打开记事本', source='voice', wait=False)
            worker = session.runtime._active_task
            await asyncio.wait_for(entered.wait(), 2)
            await session.handle_json('{"type":"client.state","data":{"drive_consent":false}}')
            assert worker.cancelled()
        finally:
            release.set()
            await session.runtime.aclose()
            await base.aclose()

    asyncio.run(scenario())
    desktop.user.SetForegroundWindow.assert_not_called()
    desktop.launch.assert_not_called()


def test_pause_resume_during_window_lookup_blocks_old_switch(desktop, tmp_path):
    from test_windows_duplex_voice import make_runtime

    async def scenario():
        rt = make_runtime(tmp_path, desktop.executor)
        desktop.windows[5] = apps.Window(5, 1, 1, 'notepad', False)
        lookup = desktop.find

        def interrupted(hosts):
            target = lookup(hosts)
            rt.set_voice_pause(True)
            rt.set_voice_pause(False)
            return target

        desktop.find = interrupted
        try:
            result = await rt.submit_text('打开记事本', source='voice')
            assert result['status'] == 'paused'
            desktop.user.SetForegroundWindow.assert_not_called()
            desktop.launch.assert_not_called()
        finally:
            await rt.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize('case', ['stable', 'before_move', 'replaced', 'missing', 'late_pause', 'distant', 'unavailable'])
def test_voice_control_revalidated_at_mouse_landing(monkeypatch, case):
    import time
    from dataclasses import replace
    from skydive_agent.context import desktop as context
    from skydive_agent.types import ScreenFrame

    monkeypatch.setattr(win, 'check_windows_uipi_target', lambda *a: (True, ''))
    monkeypatch.setattr(win, 'enable_windows_dpi_awareness', lambda: None)
    for name in ('get_windows_primary_bounds', 'get_windows_virtual_bounds'):
        monkeypatch.setattr(win, name, lambda: (0, 0, 1000, 800))
    ex = win.WindowsExecutor()
    ex._move_abs = Mock()
    ex._check_landing = Mock()
    ex._send_inputs = Mock()
    control = context.ControlIdentity(1, 42, (3, 7), (40, 45, 60, 70), 'ButtonControl')
    state = dict(window='Editor #1', size=[1000, 800], cursor=[50, 60], pid=42)
    desk = context.Desktop()
    frame = ScreenFrame(b'', 1000, 800)
    desk.observe(frame, state)
    token = context.speech_focus.set((time.time(), dict(state, control=control)))
    try:
        assert not desk.resolve('点这个', frame, 'pixel', voice=True)
    finally:
        context.speech_focus.reset(token)
    cmd = parse_action_line('click 900 700' if case == 'distant' else 'click 50 60')
    target = desk.pointed_action(cmd, frame)
    assert target.control == control and 'runtime_id' not in desk.context(frame)
    paused = False
    def probe(x, y):
        nonlocal paused
        if not ex._move_abs.called:
            return replace(control, runtime_id=(3, 8)) if case == 'before_move' else control
        ex._check_landing.assert_called_once_with(x, y)
        if case == 'late_pause':
            paused = True
        if case == 'unavailable':
            raise OSError
        if case == 'missing':
            return None
        return replace(control, runtime_id=(3, 8)) if case in ('replaced', 'distant') else control
    monkeypatch.setattr(context, 'control_at', probe)
    with bind_dispatch(lambda: not paused, control=target.control):
        if case == 'stable':
            ex._exec_win32_sync(cmd, frame)
            ex._send_inputs.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match='dispatch_target_changed'):
                ex._exec_win32_sync(cmd, frame)
            ex._send_inputs.assert_not_called()
            if case in ('distant', 'before_move'):
                ex._move_abs.assert_not_called()
            else:
                ex._move_abs.assert_called_once()


def test_already_active_wins_even_when_z_order_differs(desktop):
    for hwnd in (44, 100):
        desktop.windows[hwnd] = apps.Window(hwnd, 1, 1, "weixin", False)
    result = run(desktop)
    assert result.ok and result.effect_verified
    desktop.user.SetForegroundWindow.assert_not_called()
    desktop.launch.assert_not_called()
    desktop.keys.assert_not_called()


def test_restore_latest_local_window_without_new_process(desktop):
    for hwnd, hidden in [(3, True), (4, False), (5, False)]:
        desktop.windows[hwnd] = apps.Window(hwnd, 1, 1, "wechat", hidden)
    desktop.user.IsIconic.side_effect = [True, False]
    assert run(desktop, 'open_app "微信"', model=True).ok
    desktop.user.ShowWindowAsync.assert_called_once_with(4, 9)
    desktop.user.SetForegroundWindow.assert_called_once_with(4)
    desktop.launch.assert_not_called()
    desktop.keys.assert_not_called()


def test_no_partial_process_match(desktop):
    desktop.windows[3] = apps.Window(3, 5, 5, "wechatupdate", False)
    result = run(desktop)
    assert result.ok and not result.effect_verified
    desktop.user.SetForegroundWindow.assert_not_called()
    desktop.launch.assert_called_once_with("WeChat.exe")
    desktop.keys.assert_not_called()


@pytest.mark.parametrize("cloaked", [False, True])
def test_task_view_fallback_pauses_and_does_not_toggle_twice(desktop, cloaked):
    desktop.windows[5] = apps.Window(5, 6, 6, "weixin", cloaked)
    desktop.user.SetForegroundWindow.side_effect = None  # Windows refused the switch
    result = run(desktop)
    assert not result.ok and result.error == "task_view_required"
    if cloaked:
        desktop.user.SetForegroundWindow.assert_not_called()
    assert run(desktop).error == "window_activation_required"
    desktop.keys.assert_called_once()
    assert desktop.keys.call_args.args[0].args == {"keys": ["win", "tab"]}
    desktop.launch.assert_not_called()


def test_no_automatic_task_view_during_partial_voice_or_modifier(desktop):
    desktop.windows[5] = apps.Window(5, 6, 6, "weixin", True)
    with apps.suppress_task_view():
        assert run(desktop).error == "window_activation_required"
    desktop.user.GetAsyncKeyState.side_effect = lambda vk: -32768 if vk == 17 else 0
    assert run(desktop).error == "window_activation_required"
    desktop.keys.assert_not_called()
    desktop.launch.assert_not_called()


def test_failed_task_view_shortcut_does_not_report_success(desktop):
    desktop.windows[5] = apps.Window(5, 6, 6, "weixin", True)
    desktop.keys.side_effect = RuntimeError("unavailable")
    assert run(desktop).error == "window_activation_required"
    desktop.launch.assert_not_called()


def test_reused_handle_or_focus_change_stops_activation(desktop):
    desktop.identify.side_effect = [apps.Window(5, 6, 6, "weixin", False),
                                    apps.Window(5, 7, 7, "other", False)]
    desktop.windows[5] = None
    assert run(desktop).error == "window_activation_required"
    desktop.identify.side_effect = None
    desktop.identify.return_value = apps.Window(5, 6, 6, "weixin", False)
    desktop.user.GetForegroundWindow.side_effect = [100, 101, 101]
    assert run(desktop).error == "window_activation_required"
    desktop.user.SetForegroundWindow.assert_not_called()
    desktop.keys.assert_not_called()
    desktop.launch.assert_not_called()


def test_revoked_dispatch_after_search(desktop):
    with bind_dispatch(lambda: False):
        assert run(desktop).error == "dispatch_target_changed"
    desktop.user.SetForegroundWindow.assert_not_called()
    desktop.launch.assert_not_called()
    desktop.keys.assert_not_called()


def test_identity_skips_desktop_and_tool_windows_and_resolves_uwp(monkeypatch):
    api = apps._Desktop.__new__(apps._Desktop)
    api.user = u = Mock()
    api.dwm = Mock()
    u.IsWindowVisible.return_value = True
    u.GetWindow.return_value = 0
    u.GetWindowLongW.return_value = 0
    api.pid = lambda h: 12345678 if h == 5 else 87654321
    api.class_name = Mock(return_value="Progman")
    paths = {12345678: r"C:\Windows\explorer.exe", 87654321: r"C:\WindowsApps\CalculatorApp.exe"}
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        Process=lambda pid: SimpleNamespace(exe=lambda: paths[pid])))
    assert api.identify(5) is None
    api.class_name.return_value = "CabinetWClass"
    assert api.identify(5).image == "explorer"
    u.GetWindowLongW.return_value = 0x80
    assert api.identify(5) is None
    u.GetWindowLongW.return_value = 0
    api.class_name.return_value = "ApplicationFrameWindow"
    u.FindWindowExW.return_value = 6
    assert api.identify(5) == apps.Window(5, 12345678, 87654321, "calculatorapp", False)
    u.GetWindowTextW.assert_not_called()
