"""Use synthetic pixels only; tests never touch the real desktop or clipboard."""
import asyncio
import base64
import io
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from skydive_agent import native_capture as cap
from skydive_agent.actions.local_windows import match_windows_command
from skydive_agent.desktop_skills import InputError


@pytest.mark.parametrize('text,mode,clipboard,delay', [
    ('请帮我截取当前屏幕并保存到桌面。', 'primary', False, 0),
    ('截图然后保存到桌面', 'primary', False, 0),
    ('把这个屏幕截屏。', 'primary', False, 0),
    ('请帮我把当前屏幕截个图吧。', 'primary', False, 0),
    ('这个屏幕截图并保存到桌面', 'primary', False, 0),
    ('3秒后把这个屏幕截屏并复制', 'primary', True, 3),
    ('全屏截屏', 'primary', False, 0),
    ('截图', 'primary', False, 0),
    ('截屏。', 'primary', False, 0),
    ('帮我截个图', 'primary', False, 0),
    ('截一下图', 'primary', False, 0),
    ('把这个页面截图。', 'primary', False, 0),
    ('截图全屏。', 'primary', False, 0),
    ('请帮我直接截取当前页面并保存到桌面', 'primary', False, 0),
    ('把当前窗口截屏', 'window', False, 0),
    ('框选截图并复制到剪贴板', 'region', True, 0),
    ('3秒后截取当前窗口', 'window', False, 3),
    ('截屏并复制', 'primary', True, 0),
    ('隐私截图', 'redact', False, 0),
    ('隐私截图并复制', 'redact', True, 0),
])
def test_explicit_requests(text, mode, clipboard, delay):
    assert match_windows_command(text) is None
    assert cap.match_capture(text) == cap.CaptureRequest(mode, clipboard, delay)


@pytest.mark.parametrize('text', ['打开截图工具', '不要截图', '帮我截图吗', '截图然后发给小明',
                                  '把这个页面', '把这个页面截。', '把这个页面截图吗？', '不要把这个页面截图',
                                  '当前网页整页截图', '截图识别文字', '截图全屏并发送', '截图全屏保存到D盘',
                                  '不要把这个屏幕截屏', '把这个屏幕截屏吗？', '把这个屏幕截屏然后发给小明',
                                  '把这个屏幕截屏并保存到D盘', '把这个屏幕截', '你好',
                                  '打开网页后截图', '截图\n保存', '截图保存到D盘', '截图后删除文件'])
def test_never_hijack_other_intents(text):
    assert cap.match_capture(text) is None


def test_frozen_selection_png(monkeypatch, tmp_path):
    original = Image.new('RGB', (40, 20), 'red')
    original.putpixel((10, 4), (1, 2, 3))
    grab = Mock(return_value=original)
    monkeypatch.setattr(cap.win, 'capture_windows_image', grab)
    monkeypatch.setattr(cap, 'desktop', lambda: tmp_path)
    def choose(image, **kwargs):
        assert image is original
        return (.25, .2, .75, .8)
    monkeypatch.setattr(cap, 'select_region', choose)
    result = asyncio.run(cap.execute(cap.match_capture('框选截图')))
    grab.assert_called_once()
    path, = tmp_path.glob('*.png')
    assert path.name in result
    with Image.open(path) as saved:
        assert saved.format == 'PNG' and saved.size == (20, 12)
        assert saved.tobytes() == original.crop((10, 4, 30, 16)).tobytes()
    with pytest.raises(FileExistsError):
        cap.save_png(original, path)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows Tk worker cleanup')
def test_hidden_selection_releases_tk_on_worker(monkeypatch):
    import threading
    import tkinter as tk
    import weakref

    roots = []

    class HiddenTk(tk.Tk):
        def __init__(self):
            super().__init__()
            self.withdraw()
            roots.append(weakref.ref(self))

        def focus_force(self):
            pass

    monkeypatch.setattr(tk, 'Tk', HiddenTk)
    image = Image.new('RGB', cap.win.get_windows_primary_bounds()[2:], 'blue')
    cancelled = threading.Event()
    cancelled.set()

    async def run():
        with pytest.raises(InputError, match='取消'):
            await asyncio.to_thread(cap.select_region, image, cancelled=cancelled)
        # A surviving Tcl interpreter could abort the process during main-thread GC.
        assert roots[0]() is None

    asyncio.run(run())


def test_clipboard_no_file_and_cancel(monkeypatch):
    image = Image.new('RGB', (16, 16))
    copy = Mock()
    monkeypatch.setattr(cap.win, 'capture_windows_image', lambda: image)
    monkeypatch.setattr(cap, 'desktop', Mock(side_effect=AssertionError))
    monkeypatch.setattr(cap, 'copy_image', copy)
    monkeypatch.setattr(cap, 'select_region', Mock(side_effect=InputError('取消')))
    with pytest.raises(InputError, match='取消'):
        asyncio.run(cap.execute(cap.match_capture('区域截图并复制')))
    copy.assert_not_called()
    asyncio.run(cap.execute(cap.match_capture('截图并复制')))
    copy.assert_called_once_with(image)


def test_changed_window_does_not_fall_back_to_full_desktop(monkeypatch):
    bounds = (-500, 5, 300, 150)
    monkeypatch.setattr(cap, '_window_bounds', Mock(side_effect=[(1, bounds), (2, bounds)]))
    grab = Mock(return_value=Image.new('RGB', bounds[2:]))
    monkeypatch.setattr(cap.win, 'capture_windows_image', grab)
    with pytest.raises(InputError, match='窗口已变化'):
        cap.capture('window')
    grab.assert_called_once_with(bounds)


@pytest.mark.parametrize('edge,quality,expected,sampling', [
    (640, 65, (640, 360), 2), (800, 95, (800, 450), 0),
    (4096, 120, (1280, 720), 0), (0, 5, (1280, 720), 2),
])
def test_frame_quality_preserves_native_pixels(edge, quality, expected, sampling):
    from PIL.JpegImagePlugin import get_sampling
    image = Image.new('RGB', (1280, 720), 'navy')
    frame = cap.win.encode_windows_frame(image, max_edge=edge, jpeg_quality=quality, seq=17)
    assert (frame.width, frame.height) == expected and frame.seq == 17
    with Image.open(io.BytesIO(frame.jpeg_bytes)) as encoded:
        assert encoded.size == expected and get_sampling(encoded) == sampling
    assert image.size == (1280, 720)


def test_identical_capture_timestamps_keep_both_images(monkeypatch, tmp_path):
    stamp = cap.datetime(2026, 12, 30, 9, 0, 0, 999999)
    monkeypatch.setattr(cap, "datetime", SimpleNamespace(now=lambda: stamp))
    monkeypatch.setattr(cap, "desktop", lambda: tmp_path)
    first = cap.deliver(Image.new("RGB", (20, 10), "red"))
    second = cap.deliver(Image.new("RGB", (20, 10), "blue"))
    paths = sorted(tmp_path.glob("*.png"))
    assert len(paths) == 2 and paths[0].name in first and paths[1].name in second
    for path, color in zip(paths, [(255, 0, 0), (0, 0, 255)]):
        with Image.open(path) as image:
            assert image.getpixel((0, 0)) == color


def test_local_session_needs_no_model_and_restricts_remote(monkeypatch, tmp_path):
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.api.skydive_session import SkydiveAppSession
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig, VADConfig
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    grab = Mock(return_value=Image.new('RGB', (100, 50)))
    monkeypatch.setattr(cap.win, 'capture_windows_image', grab)
    monkeypatch.setattr(cap, 'desktop', lambda: tmp_path)

    async def run():
        cfg = AppConfig(vad=VADConfig(backend='energy'))
        cfg.context.runs_dir = str(tmp_path)
        cfg.context.persistent_desktop_memory = False
        cfg.agent.device_target = 'windows'
        base = SkyDiveRuntime(cfg, asr=MockASR(), llm=object(), executor=DryRunExecutor())
        ws = AsyncMock()
        ws.client = SimpleNamespace(host='127.0.0.1')
        ws.headers = {}
        session = SkydiveAppSession(ws, base)
        try:
            await session.handle_json(json.dumps({'type': 'session.create', 'data': {
                'mode': 'drive', 'drive_consent': True, 'reasoning_mode': 'auto',
                'capabilities': ['windows_skills_v1', 'task_plan_v1', 'task_shelf_v1']}}))
            assert session._match_skill('截图并', partial=True) is True
            assert session._match_skill('3秒后隐私截图并', partial=True) is True
            assert session._match_skill('把这个屏幕', partial=True) is True
            assert session._match_skill('把这个屏幕截', partial=True) is True
            grab.assert_not_called()
            rt = session.runtime
            rt.executor.execute = AsyncMock(side_effect=AssertionError('unexpected GUI action'))
            rt._foreground_goal = AsyncMock(side_effect=AssertionError('unexpected model task'))
            rt.submit_partial_speech = AsyncMock()
            for text in ('截图然后保存到桌面', '把这个屏幕截屏。', '截图'):
                await session.handle_json(json.dumps({'type': 'input.text.append', 'data': {'text': text}}))
                assert (await rt._active_task)['status'] == 'completed'
            rt.vad = SimpleNamespace(in_speech=True)
            for partial in ('请帮我把这。', '把这个页面。', '把这个页面截。', '把这个页面截图。', '截图全。'):
                rt.asr = MockASR(partial)
                session._spawn_partial_asr_job(b'\x00\x00', session._utterance_gen)
                await session._partial_asr_task
            await asyncio.sleep(0)
            rt.submit_partial_speech.assert_not_called()
            assert grab.call_count == 3
            rt.vad.in_speech = False
            for text in ('把这个页面截图。', '全屏截图', '截图全屏。', '把这个屏幕截屏。', '截屏。'):
                rt.asr = MockASR(text)
                session._spawn_asr_job(b'\x00\x00')
                await asyncio.gather(*session._asr_tasks)
                assert (await rt._active_task)['status'] == 'completed'
            assert len(list(tmp_path.glob('*.png'))) == grab.call_count == 8
            await session._start_task('截图并识别文字', source='text')
            assert (await rt._active_task)['status'] == 'error'
            assert grab.call_count == 8
            grab.side_effect = RuntimeError('capture unavailable')
            await session._route_final_voice('截图')
            assert (await rt._active_task)['status'] == 'error'
            grab.side_effect = None
            # A second command during a task must not be turned into a model revision.
            rt._state = 'running'
            rt.set_soft_pause(True)
            rt.revise_voice_task = AsyncMock()
            await session._route_final_voice('截图全屏。')
            rt.revise_voice_task.assert_not_called()
            assert rt._resume_event.is_set() and rt._state == 'running'
            assert len(list(tmp_path.glob('*.png'))) == 9
            rt._state = 'idle'
            rt.executor.execute.assert_not_called()
            rt._foreground_goal.assert_not_called()
            session.drive_consent = False
            assert session._match_skill('截图并复制') is None
            session.drive_consent = True
            session.runtime.cfg.agent.dry_run = True
            assert session._match_skill('全屏截图') is None
            session.runtime.cfg.agent.dry_run = False
            ws.headers['origin'] = 'https://example.org'
            assert session._match_skill('截图并复制') is None
            ws.headers = {}
            ws.client.host = '192.0.2.4'
            assert session._match_skill('截图并复制') is None
        finally:
            await session.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


def test_text_only_translation(monkeypatch, tmp_path):
    from skydive_agent import windows_skills as skills
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    assert isinstance(skills.match_screen_task('截图翻译第二段'), str)
    reader = next(s for s in skills.discover()[0] if s.folder.name == 'reader')
    skills.toggle(reader)
    unrelated = next(s for s in skills.discover()[0] if s.folder.name == 'word-count')
    skills.toggle(unrelated)
    checked = []
    digest = skills._digest
    def measure(folder):
        checked.append(folder)
        return digest(folder)
    monkeypatch.setattr(skills, '_digest', measure)
    monkeypatch.setattr(cap.win, 'capture_windows_image', lambda: Image.new('RGB', (20, 10)))
    note = {'box': [0, 0, .7, .8], 'text': 'hello'}
    monkeypatch.setattr(skills, 'call_tool', AsyncMock(return_value={'structuredContent': {'regions': [note]}}))

    async def stream(messages):
        assert all(isinstance(m['content'], str) for m in messages)
        assert json.loads(messages[-1]['content']) == {'request': '第二段', 'paragraphs': [[0, 'hello']]}
        yield '{"index":0,"translation":"你好"}'
    request = skills.match_screen_task('截图翻译第二段')
    assert checked == [reader.folder]
    text, notes = asyncio.run(skills.run_skill(request, SimpleNamespace(stream_fast_action=stream)))
    assert text == '你好' and notes[0]['box'] == note['box']


def test_real_annotation_skill_exports_same_capture(tmp_path, monkeypatch):
    from skydive_agent import windows_skills as skills
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    item = next(s for s in skills.discover()[0] if s.folder.name == 'annotate')
    skills.toggle(item)
    assert '不采集屏幕' in skills.match_screen_task('截图标注 控件 保存|确认 并保存')
    request = skills.match_screen_task('截图标注 10,20,60,80 注意这里 并保存')
    assert request[0].save_annotated and request[1] == '10,20,60,80 注意这里'
    source = Image.new('RGB', (600, 200), (1, 20, 180))
    grab = Mock(return_value=source)
    monkeypatch.setattr(cap.win, 'capture_windows_image', grab)
    monkeypatch.setattr(cap, 'desktop', lambda: tmp_path)
    text, notes = asyncio.run(skills.run_skill(request, None))
    grab.assert_called_once()
    path, = tmp_path.glob('*.png')
    assert path.name in text and notes[0]['text'] == '注意这里'
    with Image.open(path) as saved:
        assert saved.height > source.height
        assert saved.getpixel((60, 40)) == (255, 172, 36)
        assert saved.getpixel((100, 100)) == source.getpixel((100, 100))
    skills.toggle(request[0])
    with pytest.raises(skills.SkillError, match='停用'):
        asyncio.run(skills.run_skill(request, None))
    grab.assert_called_once()


def test_mcp_png_is_native_but_action_coordinates_stay_bounded(tmp_path, monkeypatch):
    from skydive_agent.mcp_server import SkydiveMCPServer
    source = Image.new('RGB', (1200, 600), 'green')
    grab = Mock(return_value=source)
    monkeypatch.setattr(cap.win, 'capture_windows_image', grab)
    path = tmp_path / 'shots' / 'screen.png'
    server = SkydiveMCPServer(dry_run=True)
    response = asyncio.run(server.handle_tool_call('computer_screenshot', {
        'target': 'windows', 'max_edge': 600, 'save_path': str(path)}))
    assert not response['isError'] and response['content'][1]['mimeType'] == 'image/jpeg'
    assert (server._latest_frame.width, server._latest_frame.height) == (600, 300)
    with Image.open(path) as saved:
        assert saved.format == 'PNG' and saved.size == source.size
    grab.assert_called_once()


def test_planner_skill_requires_approval_and_rejects_arbitrary_destination(tmp_path, monkeypatch):
    from skydive_agent import windows_skills as skills
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    item = next(s for s in skills.discover()[0] if s.folder.name == 'screenshot')
    assert not item.enabled
    skills.toggle(item)
    with pytest.raises(skills.SkillError, match='授权'):
        asyncio.run(skills.run_skill(skills.match('/screenshot 窗口'), None))
    with pytest.raises(skills.SkillError, match='请指定'):
        asyncio.run(skills.run_skill(skills.match('/screenshot /tmp/arbitrary.png'), None, confirmed=True))


def test_changed_window_after_confirmation_never_captures(monkeypatch):
    grab = Mock()
    monkeypatch.setattr(cap.win, "capture_windows_image", grab)
    monkeypatch.setattr(cap, "_window_bounds", lambda: (82, (0, 0, 30, 20)))
    with pytest.raises(InputError, match="授权后"):
        cap.capture("window", expected_window="81")
    grab.assert_not_called()


def test_private_capture_only_delivers_masked_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(cap, 'desktop', lambda: tmp_path)
    monkeypatch.setattr(cap.win, 'capture_windows_image', lambda: Image.new('RGB', (100, 50), 'white'))
    monkeypatch.setattr(cap, 'select_region', lambda *args, **kwargs: (.1, .2, .4, .6))
    asyncio.run(cap.execute(cap.match_capture('隐私截图')))
    path, = tmp_path.iterdir()
    with Image.open(path) as image:
        assert image.size == (100, 50)
        assert image.crop((10, 10, 40, 30)).getbbox() is None
        assert image.getpixel((40, 30)) == (255, 255, 255)
    copy = Mock()
    monkeypatch.setattr(cap, 'copy_image', copy)
    asyncio.run(cap.execute(cap.match_capture('隐私截图并复制')))
    assert copy.call_args.args[0].crop((10, 10, 40, 30)).getbbox() is None
    monkeypatch.setattr(cap, 'select_region', Mock(side_effect=InputError('取消')))
    for text in ('隐私截图', '隐私截图并复制'):
        with pytest.raises(InputError, match='取消'):
            asyncio.run(cap.execute(cap.match_capture(text)))
    copy.assert_called_once()
    assert list(tmp_path.iterdir()) == [path]


@pytest.fixture
def masked_desktop(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setenv('MINISKYDIVE_ALLOW_MSS_SIM', '1')
    monkeypatch.setattr(cap.win, 'get_windows_primary_bounds', lambda: (0, 0, 100, 100))
    monkeypatch.setattr(cap, 'desktop', lambda: tmp_path)
    raw = SimpleNamespace(size=(100, 100), bgra=bytes([255, 255, 255, 0]) * 10000)
    screen = SimpleNamespace(monitors=[], grab=Mock(return_value=raw))
    monkeypatch.setitem(sys.modules, 'mss', SimpleNamespace(mss=lambda: nullcontext(screen)))
    path = tmp_path / 'MiniSkydive' / 'capture-masks.json'
    path.parent.mkdir()
    return path


def test_masked_speech_point_does_not_query_uia(masked_desktop, monkeypatch):
    import time
    from skydive_agent.agent.observation import voice_point_stamp
    masked_desktop.write_text('{"size":[100,100],"boxes":[[6,5,20,30]]}')
    state = dict(window='Test #5', pid=1, size=[100, 100], cursor=[10, 10])
    monkeypatch.setattr('skydive_agent.context.layers.desktop_snapshot', lambda: state)
    probe = Mock(return_value=None)
    monkeypatch.setattr('skydive_agent.context.desktop.control_at', probe)

    def capture(bounds):
        x, y, w, h = bounds
        tile = Image.new('RGB', (w, h), 'white')
        cap.win._mask_primary_regions(tile, x, y)
        return tile

    monkeypatch.setattr(cap.win, 'capture_windows_image', capture)
    assert voice_point_stamp((time.time(), state), lambda: True) is None
    probe.assert_not_called()
    state['cursor'] = [20, 10]
    assert voice_point_stamp((time.time(), state), lambda: True)
    probe.assert_called_once_with(20, 10)


def test_fixed_mask_clipped_to_window(masked_desktop):
    masked_desktop.write_text('{"size":[100,100],"boxes":[[0,0,20,30]]}')
    window = Image.new('RGB', (50, 40), 'red')
    cap.win._mask_primary_regions(window, -10, 10)
    assert window.crop((10, 0, 30, 20)).getbbox() is None
    assert window.getpixel((9, 10)) == (255, 0, 0)
    assert window.getpixel((30, 10)) == (255, 0, 0)


def test_masks_precede_resize_mcp_and_ocr(masked_desktop, tmp_path, monkeypatch):
    from skydive_agent import windows_skills as skills
    from skydive_agent.mcp_server import SkydiveMCPServer
    assert cap.capture().getpixel((10, 10)) == (255, 255, 255)
    masked_desktop.write_text('{"size":[100,100],"boxes":[[0,0,40,40],[60,60,100,100]]}')
    expected = Image.new('RGB', (100, 100), 'white')
    expected.paste('black', (0, 0, 40, 40))
    expected.paste('black', (60, 60, 100, 100))
    frame = cap.win.capture_windows_screen(max_edge=50, jpeg_quality=92)
    assert frame.jpeg_bytes == cap.win.encode_windows_frame(expected, max_edge=50, jpeg_quality=92).jpeg_bytes
    path = tmp_path / 'screen.png'
    server = SkydiveMCPServer(dry_run=True)
    result = asyncio.run(server.handle_tool_call('computer_screenshot', {
        'target': 'windows', 'save_path': str(path)}))
    with Image.open(path) as saved:
        assert saved.tobytes() == expected.tobytes()
    ocr = next(s for s in skills.discover()[0] if s.folder.name == 'ocr')
    skills.toggle(ocr)
    call = AsyncMock(return_value={'content': [{'type': 'text', 'text': 'ok'}]})
    monkeypatch.setattr(skills, 'call_tool', call)
    asyncio.run(skills.run_skill(skills.match_screen_task('截图OCR'), None))
    for encoded in (result['content'][1]['data'], call.call_args.args[1]['jpeg']):
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            assert image.getpixel((10, 10)) == (0, 0, 0)
            assert image.getpixel((90, 90)) == (0, 0, 0)
            assert min(image.getpixel((50, 50))) > 240


@pytest.mark.parametrize('bad', ['{', ' ' * 16385, '{"size":[100,90],"boxes":[[0,0,20,30]]}',
                                 '{"size":[100,100],"boxes":[[0,0,101,1]]}',
                                 '{"size":[100,100],"boxes":[[false,0,10,10]]}',
                                 '{"size":[100,100],"boxes":[[0,0.5,10,10]]}',
                                 '{"size":[100,100],"boxes":[]}'])
def test_bad_mask_blocks_delivery(masked_desktop, monkeypatch, bad):
    masked_desktop.write_text(bad)
    deliver = Mock()
    monkeypatch.setattr(cap, 'deliver', deliver)
    with pytest.raises(InputError, match='遮罩'):
        asyncio.run(cap.execute(cap.match_capture('全屏截图')))
    with pytest.raises(cap.win.CaptureMaskError):
        cap.win.capture_windows_screen()
    deliver.assert_not_called()
