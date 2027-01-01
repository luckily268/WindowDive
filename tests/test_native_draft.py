"""Opt-in Windows test: two disposable native processes, no global input or clipboard."""
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from skydive_agent.actions.tab_target import foreground_target
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.tasks import TaskControl
from skydive_agent.desktop_skills import InputError, context_text, uia


def wait_for(check, proc, *, diagnosis=None):
    until = time.monotonic() + 6
    while time.monotonic() < until and proc.poll() is None:
        if check():
            return
        time.sleep(.05)
    if proc.poll() is not None:
        pytest.fail(f'Fixture exit {proc.returncode}: {proc.stderr.read(800).decode("utf8", "replace")}')
    detail = diagnosis() if diagnosis else 'fixture signal missing'
    pytest.fail(f'Fixture not ready or not in foreground; no fallback to personal windows: {detail}')


def focus_diagnosis(hwnd, pid):
    import ctypes
    from ctypes import wintypes
    user = ctypes.WinDLL('user32')
    user.GetForegroundWindow.restype = wintypes.HWND
    current = user.GetForegroundWindow()
    owner = wintypes.DWORD()
    if current:
        user.GetWindowThreadProcessId(wintypes.HWND(current), ctypes.byref(owner))
    handle = wintypes.HWND(hwnd)
    return dict(visible=bool(user.IsWindowVisible(handle)), minimized=bool(user.IsIconic(handle)),
                has_foreground=bool(current), same_window=current == hwnd, same_process=owner.value == pid)


@contextmanager
def form(folder, text, *, point_probe=False, passive=False):
    folder.mkdir()
    (folder / 'initial.txt').write_bytes(text.encode())
    title, field = 'WD-test-' + uuid4().hex, 'Field-' + uuid4().hex
    script = Path(__file__).parent / 'fixtures' / 'native_draft.ps1'
    proc = subprocess.Popen(['pwsh.exe', '-NoProfile', '-STA', '-NonInteractive', '-File',
                             str(script), title, field, str(folder), *(['-PointProbe'] if point_probe else []),
                             *(['-Passive'] if passive else [])], stderr=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                            env={k: v for k, v in os.environ.items() if k.upper() in {
                                'SYSTEMROOT', 'WINDIR', 'PATH', 'TEMP', 'TMP', 'USERPROFILE', 'PSMODULEPATH'}})
    try:
        ready = folder / 'ready'
        wait_for(lambda: ready.exists() and ready.stat().st_size, proc)
        hwnd = int(ready.read_text())
        yield hwnd, title, field, proc
    finally:
        (folder / 'finish').touch()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0


@contextmanager
def window(folder, text):
    with form(folder, text) as (hwnd, title, field, proc):
        def owned():
            target = foreground_target(browser_only=False)
            return target and target[:2] == (hwnd, proc.pid) and target[3] == title
        wait_for(owned, proc, diagnosis=lambda: focus_diagnosis(hwnd, proc.pid))
        target = foreground_target(browser_only=False)
        assert target and target[:2] == (hwnd, proc.pid) and target[3] == title
        yield target, field, proc


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_NATIVE_DRAFT') != '1',
                    reason='requires Windows UIA and a temporary form')
def test_native_control_by_handle(tmp_path, record_property):
    import uiautomation as auto
    from skydive_agent.actions.windows_executor import enable_windows_dpi_awareness
    from skydive_agent.context.desktop import control_identity

    enable_windows_dpi_awareness()
    folder = tmp_path / 'identity'
    with form(folder, 'sample') as (hwnd, _, _, proc):
        def read(path):
            node = auto.ControlFromHandle(int(path.read_text()))
            assert node.ProcessId == proc.pid and node.GetTopLevelControl().NativeWindowHandle == hwnd
            box = node.BoundingRectangle
            return control_identity(node, (box.left+box.right)//2, (box.top+box.bottom)//2)

        started = time.perf_counter()
        original = read(folder / 'field')
        assert original and read(folder / 'field') == original
        record_property('two_reads_ms', round(1000*(time.perf_counter()-started), 2))
        (folder / 'replace').touch()
        ready = folder / 'replaced'
        wait_for(lambda: ready.exists() and ready.stat().st_size, proc)
        new = read(ready)
        assert new and new.bounds == original.bounds and new.role == original.role
        assert new.runtime_id != original.runtime_id


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_NATIVE_DRAFT') != '1',
                    reason='requires an unobscured temporary Windows form')
def test_native_replaced_control(tmp_path, record_property):
    import ctypes
    from ctypes import wintypes as w
    from skydive_agent.actions.local_windows import bind_dispatch, check_dispatch
    from skydive_agent.actions.windows_executor import enable_windows_dpi_awareness
    from skydive_agent.context.desktop import control_at

    enable_windows_dpi_awareness()
    user = ctypes.WinDLL('user32')
    user.WindowFromPoint.argtypes = [w.POINT]
    user.WindowFromPoint.restype = w.HWND
    folder = tmp_path / 'replace'
    with form(folder, 'sample', point_probe=True) as (hwnd, _, _, proc):
        child = int((folder / 'field').read_text())
        rect = w.RECT()
        assert user.GetWindowRect(w.HWND(child), ctypes.byref(rect))
        xy = (rect.left + rect.right)//2, (rect.top + rect.bottom)//2

        def owned():
            return proc.poll() is None and user.WindowFromPoint(w.POINT(*xy)) == child

        def diagnose():
            hit = user.WindowFromPoint(w.POINT(*xy))
            owner = w.DWORD()
            if hit:
                user.GetWindowThreadProcessId(w.HWND(hit), ctypes.byref(owner))
            now = w.RECT()
            valid = user.GetWindowRect(w.HWND(child), ctypes.byref(now))
            cloaked = w.DWORD()
            result = ctypes.WinDLL('dwmapi').DwmGetWindowAttribute(
                w.HWND(hwnd), 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
            return dict(focus_diagnosis(hwnd, proc.pid), child_valid=bool(valid),
                        child_visible=bool(user.IsWindowVisible(w.HWND(child))),
                        child_owned=bool(user.IsChild(w.HWND(hwnd), w.HWND(child))),
                        same_rect=bytes(now) == bytes(rect), cloaked=bool(cloaked.value) if not result else None,
                        on_primary=0 <= xy[0] < user.GetSystemMetrics(0) and 0 <= xy[1] < user.GetSystemMetrics(1),
                        hit=bool(hit), hit_form=hit == hwnd, hit_process=owner.value == proc.pid)

        wait_for(owned, proc, diagnosis=diagnose)
        assert not focus_diagnosis(hwnd, proc.pid)['same_process']
        started = time.perf_counter()
        original = control_at(*xy)
        record_property('first_probe_ms', round(1000*(time.perf_counter()-started), 2))
        assert original and original.pid == proc.pid and original.window == hwnd
        with bind_dispatch(owned, control=original):
            check_dispatch(landing=xy)
            (folder / 'replace').touch()
            ready = folder / 'replaced'
            wait_for(lambda: ready.exists() and ready.stat().st_size, proc)
            child = int(ready.read_text())
            wait_for(owned, proc, diagnosis=diagnose)
            new = control_at(*xy)
            assert new and new.pid == original.pid and new.window == original.window
            assert new.bounds == original.bounds and new.role == original.role
            assert new.runtime_id != original.runtime_id
            assert owned()
            with pytest.raises(RuntimeError, match='dispatch_target_changed'):
                check_dispatch(landing=xy)
            assert owned()
            assert not focus_diagnosis(hwnd, proc.pid)['same_process']


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_NATIVE_DRAFT') != '1',
                    reason='requires Windows UIA and two passive test forms')
@pytest.mark.parametrize('seed', [17, 83, 131])
def test_session_draft_by_owned_handles(tmp_path, monkeypatch, seed, record_property):
    import uiautomation as auto
    from test_task_recovery import exercise_draft

    src, dst = tmp_path / 'native-source', tmp_path / 'native-draft'
    values = random.Random(seed).sample(range(1, 100), 12)
    table = '\r\n'.join(f'item-{i},{n}' for i, n in enumerate(values))

    def pattern(folder, fixture):
        hwnd, title, name, proc = fixture
        assert proc.poll() is None
        node = auto.ControlFromHandle(int((folder / 'field').read_text()))
        assert node.ProcessId == proc.pid and node.Name == name
        root = node.GetTopLevelControl()
        assert root.NativeWindowHandle == hwnd and root.ProcessId == proc.pid and root.Name == title
        return node.GetPattern(auto.PatternId.ValuePattern)

    with form(src, table, passive=True) as first, form(dst, '', passive=True) as second:
        assert first[3].pid != second[3].pid
        def read():
            return pattern(src, first).Value
        def write(text):
            receiver = pattern(dst, second)
            assert not receiver.Value and not receiver.IsReadOnly
            receiver.SetValue(text, waitTime=0)
            assert pattern(dst, second).Value == text
        rows, expected = exercise_draft(tmp_path, monkeypatch, seed, record_property, read=read, write=write)
    original = (src / 'result.txt').read_text(encoding='utf8').splitlines()
    assert original == [f'{key},{n}' for key, n in rows] and not (src / 'changes').exists()
    assert (dst / 'result.txt').read_text(encoding='utf8').split(';') == expected
    assert (dst / 'changes').read_text() == '1'


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_NATIVE_DRAFT') != '1'
                    or os.getenv('WINDOWDIVE_LOCAL_SPEECH') != '1',
                    reason='requires a disposable Windows form, Chinese SAPI and local SenseVoice')
def test_spoken_edit_in_owned_window(tmp_path, monkeypatch, record_property):
    import asyncio
    import psutil
    import uiautomation as auto
    from test_windows_duplex_voice import _mandarin_pcm, exercise_spoken_edit

    clips = [_mandarin_pcm(t) for t in ('输入红色', '改成蓝色，不要发送')]
    folder = tmp_path / 'voice-edit'
    with form(folder, '', passive=True) as (hwnd, title, field, proc):
        created = psutil.Process(proc.pid).create_time()

        # Bind the test to its own non-activating form, never the user's foreground.
        def owned(*, browser_only):
            assert not browser_only and proc.poll() is None
            root = auto.ControlFromHandle(hwnd)
            assert root.ProcessId == proc.pid and root.Name == title
            return hwnd, proc.pid, created, title

        def read():
            owned(browser_only=False)
            node = auto.ControlFromHandle(int((folder / 'field').read_text()))
            assert node.ProcessId == proc.pid and node.Name == field
            assert node.GetTopLevelControl().NativeWindowHandle == hwnd
            return node.GetPattern(auto.PatternId.ValuePattern).Value

        def write(text):
            assert not read()
            query = f'填写 {field}|{text}'
            grant = uia.controls(query)
            with monkeypatch.context() as approved:
                approved.setenv('MINISKYDIVE_UIA_TARGET', grant['target'])
                assert uia.controls(query)['effect_verified'] is True

        monkeypatch.delenv('MINISKYDIVE_UIA_TARGET', raising=False)
        monkeypatch.setattr(uia, 'foreground_target', owned)
        asyncio.run(exercise_spoken_edit(tmp_path, monkeypatch, record_property, clips=clips, write=write, read=read))

    assert (folder / 'result.txt').read_text(encoding='utf8') == '蓝色'
    assert (folder / 'changes').read_text() == '1'


@contextmanager
def isolated_office(program, executable, collection):
    import psutil
    from win32com.client import DispatchEx

    def instances():
        return {p.pid for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower() == executable}

    if instances():
        pytest.skip(f'{executable} already running; leave existing sessions alone')
    app = DispatchEx(program)
    pids = instances()
    if len(pids) != 1 or app.Visible or getattr(app, collection).Count:
        pytest.fail(f'Cannot establish an isolated {program} instance')
    proc = psutil.Process(pids.pop())
    try:
        app.AutomationSecurity = 3  # Disable macros in this instance.
        app.DisplayAlerts = 0
        yield app, proc
    finally:
        if not app.Visible and not getattr(app, collection).Count:
            app.Quit()


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_OFFICE_DRAFT') != '1',
                    reason='requires isolated local Excel and Word instances')
@pytest.mark.parametrize('seed', [17, 83, 131])
def test_office_revised_draft(tmp_path, monkeypatch, seed, record_property):
    from docx import Document
    from openpyxl import load_workbook
    from test_task_recovery import exercise_draft

    source, target = tmp_path / 'source.xlsx', tmp_path / 'draft.docx'
    values = random.Random(seed).sample(range(1, 100), 12)
    writes = []
    with isolated_office('Excel.Application', 'excel.exe', 'Workbooks') as (excel, src_proc), \
            isolated_office('Word.Application', 'winword.exe', 'Documents') as (word, dst_proc):
        assert src_proc.pid != dst_proc.pid
        book = excel.Workbooks.Add(-4167)  # One empty worksheet.
        try:
            sheet = book.Worksheets(1)
            sheet.Range('A1:B12').Value2 = tuple((f'item-{i}', n) for i, n in enumerate(values))
            book.SaveAs(str(source), FileFormat=51, AddToMru=False)
            doc = word.Documents.Add(Visible=False)
            try:
                def read():
                    return '\n'.join(f'{k},{int(n)}' for k, n in sheet.Range('A1:B12').Value2)

                def write(text):
                    assert not writes and doc.Content.Text == '\r'
                    doc.Content.Text = text
                    writes.append(text)
                    assert doc.Content.Text == text + '\r'
                    doc.SaveAs2(str(target), FileFormat=12, AddToRecentFiles=False)

                rows, expected = exercise_draft(tmp_path, monkeypatch, seed, record_property, read=read, write=write)
                assert book.Saved and doc.Saved
            finally:
                doc.Close(SaveChanges=0)
                del doc
        finally:
            book.Close(SaveChanges=False)
            del book

    # Office may stay alive while any of its COM proxies are referenced.
    del sheet, excel, word
    dst_proc.wait(timeout=10)
    src_proc.wait(timeout=10)
    # Independent readers inspect persisted files, not the automation results.
    saved = load_workbook(source, read_only=True, data_only=True)
    try:
        assert list(saved.active.values) == rows
    finally:
        saved.close()
    paragraphs = [p.text for p in Document(target).paragraphs]
    assert paragraphs == writes == [';'.join(expected)]
    record_property('persisted_rows', len(expected))
    record_property('writes', len(writes))


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_NATIVE_DRAFT') != '1',
                    reason='requires an interactive Windows desktop and two temporary test forms')
@pytest.mark.parametrize('seed,takeover', [(17, False), (83, False), (17, True)])
def test_native_draft(tmp_path, monkeypatch, seed, takeover, record_property, pytestconfig):
    assert Path(uia.__file__).resolve().is_relative_to(pytestconfig.rootpath.resolve() / 'src')
    monkeypatch.delenv('MINISKYDIVE_UIA_TARGET', raising=False)
    rng = random.Random(seed)
    rows = [f'item-{i},{n}' for i, n in enumerate(rng.sample(range(1, 100), 12))]
    source, dest = tmp_path / 'source', tmp_path / 'draft'
    plan = Plan('筛选不超过 80 的编号，写入草稿，不发送')
    plan.steps = ['读取表格', '写入草稿']
    started = time.perf_counter()
    with window(source, '\r\n'.join(rows)) as (target, _, _):
        selected = context_text.read(target, 'selection', False)
        assert selected.splitlines() == rows
    plan.completed = 1
    state = NS(runtime=NS(plan=plan, _voice_paused=False))
    assert '1/2' in TaskControl._progress_reply(state)
    plan.supplement('改为不超过 40，仍然不要发送')
    # Scripted decision only; the oracle below separately reads both application states.
    limit = int(plan.updates[-1].split()[1].split('，')[0])
    draft = ';'.join(k for k, n in csv.reader(selected.splitlines()) if int(n) <= limit)
    assert draft and any(40 < int(row.split(',')[1]) <= 80 for row in rows)
    with window(dest, '') as (target, field, proc):
        def restricted(*, browser_only):
            current = foreground_target(browser_only=browser_only)
            return current if current == target else None
        monkeypatch.setattr(uia, 'foreground_target', restricted)
        query = f'填写 {field}|{draft}'
        approval = uia.controls(query)
        monkeypatch.setenv('MINISKYDIVE_UIA_TARGET', approval['target'])
        if takeover:
            (dest / 'change').touch()
            wait_for(lambda: (dest / 'changed').exists(), proc)
            with pytest.raises(InputError, match=uia.CHANGED):
                uia.controls(query)
        else:
            receipt = uia.controls(query)
            if isinstance(receipt, dict):
                assert receipt.get('effect_verified') is True
            record_property('verified_receipt', isinstance(receipt, dict))
    record_property('elapsed_with_startup_ms', round(1000 * (time.perf_counter() - started)))
    original = (source / 'result.txt').read_text(encoding='utf8').splitlines()
    assert original == rows and not (source / 'changes').exists()
    expected = [line.partition(',')[0] for line in original if int(line.partition(',')[2]) <= 40]
    actual = (dest / 'result.txt').read_text(encoding='utf8')
    assert actual == ('manual edit' if takeover else ';'.join(expected))
    assert (dest / 'changes').read_text() == '1'
