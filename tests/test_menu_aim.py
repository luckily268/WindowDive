import asyncio
import os
import sys
import time
from unittest.mock import Mock

import pytest

from skydive_agent.actions import menu_aim, windows_executor as win
from skydive_agent.actions.local_windows import bind_dispatch
from skydive_agent.actions.parser import parse_action_line as cmd


@pytest.mark.parametrize('side', [1, -1])
def test_cone_uses_near_corners_and_signed_screen_coordinates(side):
    child = (0, -50, 130, 150) if side == 1 else (-330, -50, -200, 150)
    menu = menu_aim.Cascade((1,), (-100, 50), (-200, -200, 0, 300), (-200, 40, 0, 60), child)
    x = -100 + side * 50
    assert menu.protects((x, 0)) and menu.protects((x, 100))
    assert not menu.protects((x, -1)) and not menu.protects((x, 101))
    assert not menu.protects((-100 - side, 50))
    assert not menu.protects((-100 + side * 115, 50))


@pytest.mark.parametrize('case', ['direct', 'linked', 'duplicate', 'ambiguous', 'hidden', 'foreign',
                                  'collapsed', 'invalid_rect', 'missing_id', 'stale_item', 'wrong_parent'])
def test_modern_popup_relationship(monkeypatch, case):
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    def node(role, rid, rect):
        return NS(ControlTypeName=role, ProcessId=5, IsOffscreen=False, GetRuntimeId=lambda: (rid,),
                  BoundingRectangle=NS(**dict(zip(('left', 'top', 'right', 'bottom'), rect))))

    parent = node('MenuControl', 1, (50, 50, 300, 380))
    item = node('MenuItemControl', 2, (50, 90, 300, 110))
    child = node('MenuControl', 3, (300, 90, 450, 310))
    item.GetParentControl = lambda: parent
    item.GetExpandCollapsePattern = lambda: NS(ExpandCollapseState=int(case != 'collapsed'))
    item.GetChildren = lambda: [] if case == 'linked' else [child]
    linked = [child] if case in ('linked', 'duplicate') else []
    if case == 'ambiguous':
        linked.append(node('MenuControl', 4, (300, 90, 470, 350)))
    if case == 'hidden':
        child.IsOffscreen = True
    if case == 'foreign':
        child.ProcessId = 6
    if case == 'wrong_parent':
        parent.ProcessId = 6
    if case == 'invalid_rect':
        child.BoundingRectangle.bottom = 90
    if case == 'missing_id':
        child.GetRuntimeId = lambda: ()
    if case == 'stale_item':
        item.BoundingRectangle.top = 105
    item.Element = NS(CurrentControllerFor=NS(Length=len(linked), GetElement=linked.__getitem__))
    auto = NS(UIAutomationInitializerInThread=nullcontext, ControlFromPoint=lambda x, y: item,
              ExpandCollapseState=NS(Expanded=1), Control=NS(CreateControlFromElement=lambda x: x))
    monkeypatch.setitem(sys.modules, 'uiautomation', auto)
    menu = menu_aim._modern((100, 100))
    if case in ('direct', 'linked', 'duplicate'):
        assert menu and menu.needs_dwell((200, 155)) and not menu.protects((355, 170))
    else:
        assert menu is None


@pytest.fixture
def mouse(monkeypatch):
    ex = win.WindowsExecutor()
    monkeypatch.setattr(win, 'sys', Mock(platform='win32'))
    monkeypatch.setattr(win, 'get_windows_primary_bounds', lambda: (0, 0, 800, 600))
    ex.input_activity = Mock(return_value=(1, 100, 100))
    ex._move_abs = Mock()
    ex._exec_win32_sync = Mock()
    menu = menu_aim.Cascade((1,), (100, 100), (50, 50, 300, 380), (50, 90, 300, 110), (300, 90, 450, 310))
    monkeypatch.setattr(menu_aim, 'discover', Mock(return_value=menu))
    return ex


@pytest.mark.parametrize('change', ['same', 'closed', 'takeover', 'resize', 'revoked', 'legacy', 'still', 'stop',
                                    'withdraw', 'exit', 'enter', 'repeat', 'key'])
def test_companion_stream_filters_and_revalidates_move(mouse, change):
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock
    from skydive_agent.api.skydive_session import _SkydiveWireExecutor
    from skydive_agent.types import ScreenFrame

    async def run():
        cfg = NS(agent=NS(coord_space='normalized', normalized_pointer_offset_x=10,
                          normalized_pointer_offset_y=0, virtual_cursor=False))
        frame = ScreenFrame(b'synthetic', 400, 300, 7)
        s = NS(ending=False, latest_app_frame=frame, latest_app_seq=7, display_id=0,
               collaboration='execute', mode='drive', client_capabilities={'menu_aim_v1'},
               runtime=NS(cfg=cfg, llm=None), base_runtime=NS(cfg=cfg), _realtime=None,
               _local_windows_capture=lambda: True, _skills_allowed=Mock(return_value=True),
               _resolved_target=lambda: 'windows', next_cmd_id=lambda: 'move1', emit=AsyncMock(),
               set_label=AsyncMock(), consume_asr_elapsed_ms=lambda: None)
        bridge = _SkydiveWireExecutor(s)
        bridge._local_executor = lambda: mouse
        path = list(map(cmd, ['move 180 210', 'move 420 260', 'click 420 260']))
        if change in ('exit', 'enter', 'repeat', 'key'):
            s.request_cmd = AsyncMock(return_value=dict(ok=True))
            start = time.perf_counter()
            job = asyncio.create_task(bridge.execute(path[0], frame))
            await asyncio.sleep(.15)
            s.request_cmd.assert_not_called()
            next_action = {'exit': cmd('move 180 600'), 'enter': path[1], 'repeat': path[0],
                           'key': cmd('press enter')}[change]
            result = await asyncio.wait_for(bridge.execute(next_action, frame), .24 if change == 'repeat' else .12)
            assert result.ok
            if change == 'repeat':
                assert time.perf_counter() - start >= .300
            assert not (await job).ok
            s.request_cmd.assert_awaited_once()
            return
        if change in ('still', 'stop', 'withdraw'):
            start = time.perf_counter()

            async def receive(cid, item, timeout):
                assert time.perf_counter() - start >= .300
                parsed = menu_aim.bind_wire_move(cmd(item['line']), item['menu_guard'])
                result = await mouse.execute(parsed, frame)
                assert result.ok and result.elapsed_ms < 200
                return dict(ok=True)

            s.request_cmd = AsyncMock(side_effect=receive)
            job = asyncio.create_task(bridge.execute(path[0], frame))
            await asyncio.sleep(.05)
            s.request_cmd.assert_not_called()
            if change == 'still':
                assert (await job).ok
                mouse._move_abs.assert_called_once_with(152, 126)
                return
            if change == 'stop':
                job.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await job
            else:
                s._skills_allowed.return_value = False
                assert not (await job).ok
            s.request_cmd.assert_not_called()
            mouse._move_abs.assert_not_called()
            return
        if change == 'legacy':
            s.client_capabilities.clear()
            assert await bridge.menu_path(path, frame) == path
            menu_aim.discover.assert_not_called()
            return
        move, click = await bridge.menu_path(path, frame)
        assert move.raw == path[1].raw and click is path[2]

        async def dispatch(cid, payload, timeout):
            item = json.loads(json.dumps(payload))
            assert item['line'] == 'move 172 78'
            parsed = menu_aim.bind_wire_move(cmd(item['line']), item['menu_guard'])
            if change == 'closed':
                menu_aim.discover.return_value = None
            if change == 'takeover':
                mouse.input_activity.return_value = (2, 100, 100)
            current = ScreenFrame(b'synthetic', 800, 600, 8) if change == 'resize' else frame
            result = await mouse.execute(parsed, current)
            return dict(ok=result.ok, error=result.error)

        s.request_cmd = AsyncMock(side_effect=dispatch)
        if change == 'revoked':
            s._skills_allowed.return_value = False
        result = await bridge.execute(move, frame)
        if change == 'same':
            assert result.ok
            mouse._move_abs.assert_called_once_with(344, 156)
        else:
            assert not result.ok
            mouse._move_abs.assert_not_called()
        if change == 'revoked':
            s.request_cmd.assert_not_called()

    asyncio.run(run())


def test_one_row_shell_submenu_does_not_protect_a_sibling():
    menu = menu_aim.Cascade((1,), (128, 247), (113, 113, 413, 334), (113, 234, 413, 260), (413, 234, 498, 260))
    assert not menu.protects((270, 264))


@pytest.mark.parametrize('change', ['closed', 'replaced', 'input', 'display', 'same'])
def test_filtered_path_rechecks_menu_before_dispatch(mouse, monkeypatch, change):
    from dataclasses import replace

    async def run():
        path = [cmd('move 150 130'), cmd('move 340 220')]
        target, = await mouse.menu_path(path, None)
        if change == 'closed':
            menu_aim.discover.return_value = None
        elif change == 'replaced':
            menu_aim.discover.return_value = replace(menu_aim.discover.return_value, identity=(2,))
        elif change == 'input':
            mouse.input_activity.return_value = (2, 100, 100)
        elif change == 'display':
            monkeypatch.setattr(win, 'get_windows_primary_bounds', lambda: (0, 0, 1024, 768))
        result = await mouse.execute(target, None)
        if change == 'same':
            assert result.ok
            mouse._move_abs.assert_called_once_with(340, 220)
        else:
            assert not result.ok and result.error == 'dispatch_target_changed'
            mouse._move_abs.assert_not_called()

    asyncio.run(run())


def test_moving_inside_cone_restarts_dwell(mouse):
    async def run():
        first = asyncio.create_task(mouse.execute(cmd('move 180 135'), None))
        await asyncio.sleep(.15)
        mouse._move_abs.assert_not_called()
        second = await mouse.execute(cmd('move 220 170'), None)
        assert not (await first).ok
        assert second.ok and second.elapsed_ms >= 300
        mouse._move_abs.assert_called_once_with(220, 170)

    asyncio.run(run())


def test_repeated_point_cannot_transfer_dwell_to_replacement_menu(mouse):
    from dataclasses import replace

    async def run():
        move = cmd('move 200 155')
        first = asyncio.create_task(mouse.execute(move, None))
        await asyncio.sleep(.12)
        assert menu_aim.discover.called
        menu_aim.discover.return_value = replace(menu_aim.discover.return_value, identity=(2,))
        second = await mouse.execute(move, None)
        assert not (await first).ok
        assert not second.ok and second.error == 'dispatch_target_changed'
        mouse._move_abs.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize('start', ['move 100 100', 'move 300 140'])
def test_path_handles_repeated_origin_and_popup_gap(mouse, start):
    from dataclasses import replace

    menu_aim.discover.return_value = replace(menu_aim.discover.return_value, child=(310, 90, 450, 310))
    assert not menu_aim.discover.return_value.needs_dwell((305, 150))
    assert not menu_aim.discover.return_value.needs_dwell((100, 100))
    moves = list(map(cmd, [start, 'move 305 150', 'move 340 220']))
    target, = asyncio.run(mouse.menu_path(moves, None))
    assert target.raw == moves[-1].raw


def test_buffered_waypoints_do_not_cross_or_promote_click(mouse):
    async def run():
        moves = list(map(cmd, ['move 150 130', 'move 225 180', 'move 340 220', 'click 340 220']))
        target, click = await mouse.menu_path(moves, None)
        assert target.raw == moves[2].raw and target.args == moves[2].args and click is moves[3]
        assert await mouse.menu_path(moves[1:2]+moves[3:], None) == moves[1:2]+moves[3:]
        menu_aim.discover.return_value = None
        assert await mouse.menu_path(moves, None) == moves
    asyncio.run(run())


@pytest.mark.parametrize('change', ['still', 'repeat', 'exit', 'enter', 'takeover', 'closed', 'revoke', 'key', 'cancel'])
def test_agent_hover_lifetime(mouse, change):
    async def run():
        allowed = True
        with bind_dispatch(lambda: allowed):
            job = asyncio.create_task(mouse.execute(cmd('move 200 155'), None))
            await asyncio.sleep(.04)
            mouse._move_abs.assert_not_called()
            if change == 'repeat':
                await asyncio.sleep(.15)
                repeated = await asyncio.wait_for(mouse.execute(cmd('move 200 155'), None), .24)
                assert repeated.ok and not (await job).ok
                mouse._move_abs.assert_called_once_with(200, 155)
                return
            if change in ('exit', 'enter'):
                point = (175, 300) if change == 'exit' else (355, 170)
                result = await asyncio.wait_for(mouse.execute(cmd('move %d %d' % point), None), .2)
                assert result.ok and not (await job).ok
                mouse._move_abs.assert_called_once_with(*point)
                return
            if change == 'still':
                result = await job
                assert result.ok and 300 <= result.elapsed_ms < 800
                mouse._move_abs.assert_called_once_with(200, 155)
                return
            if change == 'key':
                assert (await mouse.execute(cmd('press enter'), None)).ok
                mouse._exec_win32_sync.assert_called_once()
            elif change == 'takeover':
                mouse.input_activity.return_value = (2, 100, 100)
            elif change == 'closed':
                menu_aim.discover.return_value = None
            elif change == 'revoke':
                allowed = False
            elif change == 'cancel':
                job.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await job
                await asyncio.sleep(.31)
                mouse._move_abs.assert_not_called()
                return
            assert not (await job).ok
            mouse._move_abs.assert_not_called()
    asyncio.run(run())


def _real_hover(u, tid, parent, child, origin, rect, scenario, record):
    import ctypes as c
    from ctypes import wintypes as w

    u.WindowFromPoint.argtypes = [w.POINT]
    u.WindowFromPoint.restype = w.HWND
    ex = win.WindowsExecutor()
    original = ex.input_activity()
    assert original
    expected = original
    send = ex._move_abs
    sent = []
    tick = c.WinDLL('kernel32').GetTickCount
    if (tick() - original[0]) % (1 << 32) < 3000:
        pytest.skip('desktop in use')
    make_input = ex._mouse_input
    stamp = None

    def stamped(*args, **kwargs):
        nonlocal stamp
        event = make_input(*args, **kwargs)
        stamp = tick() & 0xffffffff
        event.u.mi.time = stamp
        return event

    ex._mouse_input = stamped

    def idle():
        current = ex.input_activity()
        if current != expected:
            record('pointer_changed', bool(current and current[1:] != expected[1:]))
            record('input_tick_changed', bool(current and current[0] != expected[0]))
            return False
        return not any(u.GetAsyncKeyState(k) & 0x8000 for k in (1, 2, 4, 5, 6))

    def guarded(x, y):
        nonlocal expected
        window = w.HWND(u.WindowFromPoint(w.POINT(x, y)))
        info = menu_aim._MenuBarInfo(c.sizeof(menu_aim._MenuBarInfo))
        assert window and u.GetWindowThreadProcessId(window, None) == tid
        assert u.GetMenuBarInfo(window, -4, 0, c.byref(info)) and info.menu in (parent.value, child.value)
        assert idle(), 'input takeover'
        send(x, y)
        sent.append((x, y))
        current = ex.input_activity()
        record('send_tick_changed', bool(current and current[0] != expected[0]))
        deadline = time.perf_counter() + .08
        while current == (expected[0], x, y) and time.perf_counter() < deadline:
            time.sleep(.002)
            current = ex.input_activity()
        record('stamp_matched', bool(current and current[0] == stamp))
        assert current and current[0] == stamp, 'unattributed input'
        assert current and current[1:] == (x, y)
        expected = current

    def highlighted(handle):
        return [i for i in range(u.GetMenuItemCount(handle)) if u.GetMenuState(handle, i, 1024) & 128]

    ex._move_abs = guarded
    try:
        guarded(*origin)
        deadline = time.perf_counter() + 2
        while not (menu := menu_aim.discover(origin)) and time.perf_counter() < deadline:
            assert idle()
            time.sleep(.01)
        assert menu and highlighted(parent) == [0], 'no native hover expansion'
        x = (origin[0] + menu.child[0]) // 2
        inside = (x, rect.bottom + 5)
        assert menu.needs_dwell(inside)
        dest = {'still': inside, 'exit': (origin[0], inside[1]),
                'enter': (menu.child[0]+15, (menu.child[1]+menu.child[3])//2)}[scenario]
        path = [cmd('move %d %d' % pt) for pt in (inside, dest)]

        async def run():
            target, = await ex.menu_path(path, None)
            job = asyncio.create_task(ex.execute(target, None))
            if scenario == 'still':
                await asyncio.sleep(.15)
                assert not job.done() and highlighted(parent) == [0] and idle()
            return await job

        start = time.perf_counter()
        result = asyncio.run(run())
        assert result.ok, result.error
        assert sent == [origin, dest]
        record('dispatch_ms', result.elapsed_ms)
        assert result.elapsed_ms >= 300 if scenario == 'still' else result.elapsed_ms < 200
        while time.perf_counter() - start < 2:
            assert idle()
            if scenario == 'enter':
                if highlighted(parent) == [0] and highlighted(child):
                    break
            elif highlighted(parent) == [1]:
                break
            time.sleep(.005)
        else:
            pytest.fail('native highlight did not follow pointer')
        record('highlight_ms', (time.perf_counter()-start)*1000)
        record('parent_rows', repr(highlighted(parent)))
        record('child_rows', repr(highlighted(child)))
    finally:
        if sent and idle():
            u.SetCursorPos(*original[1:])


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows popup menus')
@pytest.mark.parametrize('scenario', [None] + (['enter', 'exit', 'still']
                         if os.getenv('WINDOWDIVE_NATIVE_HOVER') == '1' else []))
def test_win32_popup_path(record_property, scenario):
    """Temporary TrackPopupMenu. Physical cursor movement requires explicit opt-in."""
    import ctypes as c
    from ctypes import wintypes as w
    from concurrent.futures import ThreadPoolExecutor

    if scenario:
        tick = c.WinDLL('kernel32').GetTickCount
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            activity = win.WindowsExecutor.input_activity()
            if activity and (tick() - activity[0]) % (1 << 32) >= 3200:
                break
            time.sleep(.2)
        else:
            pytest.skip('no idle desktop before popup')

    u = c.WinDLL('user32')
    u.SetThreadDpiAwarenessContext.restype = w.HANDLE
    old = u.SetThreadDpiAwarenessContext(c.c_void_p(-4))
    for name in ('CreatePopupMenu', 'CreateWindowExW'):
        getattr(u, name).restype = w.HANDLE
    owner = w.HWND(u.CreateWindowExW(0, 'STATIC', 'WindowDive menu test', 0x80000000, 0, 0, 1, 1,
                                      None, None, None, None))
    parent, child = w.HMENU(u.CreatePopupMenu()), w.HMENU(u.CreatePopupMenu())
    assert owner and parent and child
    tid = u.GetWindowThreadProcessId(owner, None)
    assert u.AppendMenuW(parent, 16, child, 'Branch')
    for i in range(7):
        assert u.AppendMenuW(parent, 0, 10+i, 'Sibling')
        assert u.AppendMenuW(child, 0, 30+i, 'Child item')

    def exercise():
        u.SetThreadDpiAwarenessContext(c.c_void_p(-4))
        windows = []

        @c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        def visit(h, _):
            name = c.create_unicode_buffer(48)
            h = w.HWND(h)
            if u.IsWindowVisible(h) and u.GetClassNameW(h, name, len(name)) and name.value == '#32768':
                windows.append(h)
            return True

        try:
            deadline = time.monotonic() + 2
            while not windows and time.monotonic() < deadline:
                time.sleep(.02)
                u.EnumThreadWindows(tid, visit, 0)
            root, = windows
            rect = w.RECT()
            assert u.GetMenuItemRect(root, parent, 0, c.byref(rect))
            origin = (rect.left+12, (rect.top+rect.bottom)//2)
            assert menu_aim.discover(origin) is None
            if scenario:
                _real_hover(u, tid, parent, child, origin, rect, scenario, record_property)
                return
            for key in (40, 39):  # Down, Right on this test popup only.
                assert u.PostMessageW(root, 256, key, 0)
                time.sleep(.06)
            menu = menu_aim.discover(origin)
            assert menu and menu.identity[1::2] == (parent.value, child.value)
            record_property('geometry', repr(menu))
            # Explorer owns its popups in a different process than the agent.
            import subprocess
            probe = subprocess.check_output([
                sys.executable, '-c', 'from skydive_agent.actions.menu_aim import discover; '
                f'print(discover({origin!r}))',
            ], timeout=8, text=True).strip()
            assert probe == repr(menu)
            record_property('cross_process', probe)
            x = (origin[0] + menu.child[0]) // 2
            y = rect.bottom + 5
            ex = win.WindowsExecutor()
            ex.input_activity = lambda: (1, *origin)
            ex._move_abs = Mock()
            inside = cmd(f'move {x} {y}')
            outside = cmd(f'move {origin[0]} {y}')
            target, = asyncio.run(ex.menu_path([inside, outside], None))
            assert target.raw == outside.raw
            for name, move in [('exit', target), ('still', inside)]:
                result = asyncio.run(ex.execute(move, None))
                assert result.ok, result.error
                record_property(name + '_ms', result.elapsed_ms)
                assert result.elapsed_ms < 200 if name == 'exit' else result.elapsed_ms >= 300
            assert ex._move_abs.call_count == 2
        finally:
            u.PostMessageW(owner, 31, 0, 0)
            for h in windows:
                u.PostMessageW(h, 31, 0, 0)

    try:
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(exercise)
            u.TrackPopupMenuEx(parent, 256, 110, 110, owner, None)
            job.result()
    finally:
        u.DestroyMenu(parent)
        u.DestroyWindow(owner)
        u.SetThreadDpiAwarenessContext(w.HANDLE(old))
