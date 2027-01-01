"""Screen captures and input coordinates must refer to the same Windows monitor."""
import asyncio
import io
import json
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions import windows_executor as win
from skydive_agent.api import skydive_session as session
from skydive_agent.types import ScreenFrame


@pytest.mark.parametrize("case", ["stable", "moved", "revoked", "superseded", "missing", "resized"])
def test_realtime_rechecks_before_click(tmp_path, monkeypatch, case):
    from test_adaptive_execution import Replay
    from test_task_recovery import session as make_session
    from skydive_agent.actions.parser import parse_action_line
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        app = await make_session(tmp_path, Replay([]))
        app._active_task_id = "1"
        app._local_windows_capture = lambda: True
        rt = app.runtime
        rt.cfg.agent.dry_run = False
        rt.executor = app._wire_executor
        dispatch = AsyncMock(wraps=None)
        app._wire_executor.execute = dispatch
        view = dict(window="A", size=[800, 400], window_dpi=96)
        monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: view)
        frame = ScreenFrame(b"frame", 800, 400, 1, ts=time.time() - .1)
        rt.layers.see(frame, view)
        async def fresh(seq):
            if case == "revoked":
                app.drive_consent = False
            if case == "superseded":
                app._active_task_id = "2"
            if case == "moved":
                view["window_dpi"] = 144
            return ScreenFrame(b"frame", 900 if case == "resized" else 800, 400, seq)
        app._capture_fresh_frame = fresh
        try:
            result = await app._execute_rt_action(parse_action_line("click 5 6"), None if case == "missing" else frame)
            if case == "stable":
                dispatch.assert_awaited_once()
            else:
                assert not result.ok
                dispatch.assert_not_awaited()
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_preview_rejects_transition_during_capture(monkeypatch):
    app = object.__new__(session.SkydiveAppSession)
    app.runtime = SimpleNamespace(_frame_seq=3, cfg=SimpleNamespace(agent=SimpleNamespace(
        watch_max_edge=1280, jpeg_quality=65)))
    app._capture_local_target = lambda **kwargs: ScreenFrame(b'mixed', 8, 6, 4)
    views = iter([dict(window='A', window_dpi=96), dict(window='A', window_dpi=144)])
    monkeypatch.setattr('skydive_agent.context.layers.desktop_snapshot', lambda: next(views))
    assert asyncio.run(app._preview_desktop()) is None


@pytest.mark.parametrize('space', ['normalized', 'pixel'])
@pytest.mark.parametrize('case', ['stable', 'changed', 'masked_error', 'focus_lost'])
def test_pointed_click_uses_bounded_native_detail(monkeypatch, space, case):
    from PIL import Image, ImageDraw
    from skydive_agent.actions import windows_executor as win
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.agent.observation import pointed_target_changed

    original = Image.new('RGB', (1920, 1080), 'white')
    frame = win.encode_windows_frame(original, max_edge=960, jpeg_quality=60)
    current = original.copy()
    if case == 'changed':
        ImageDraw.Draw(current).rectangle((1910, 1070, 1919, 1079), fill='black')
    regions = []
    def capture(bounds):
        regions.append(bounds)
        if case == 'masked_error':
            raise win.CaptureMaskError('invalid mask')
        x, y, w, h = bounds
        return current.crop((x, y, x+w, y+h))
    monkeypatch.setattr(win, 'capture_windows_image', capture)
    monkeypatch.setattr(win, 'get_windows_primary_bounds', lambda: (0, 0, 1920, 1080))
    cmd = parse_action_line('click 959 539' if space == 'pixel' else 'click 1000 1000')
    assert pointed_target_changed(frame, cmd, space, lambda: not regions or case != 'focus_lost') == (case != 'stable')
    assert len(regions) == 1
    x, y, w, h = regions[0]
    assert x+w == 1920 and y+h == 1080 and 0 < max(w, h) <= 256


def test_window_sample_belongs_to_capture_even_on_same_clock_tick():
    from skydive_agent.context.desktop import Desktop
    desktop = Desktop()
    ts = time.time()
    a = ScreenFrame(b"first", 50, 20, 1, ts=ts)
    b = ScreenFrame(b"second", 50, 20, 2, ts=ts)
    desktop.observe(a, {"window": "A"})
    assert desktop.sample(b) is None
    desktop.observe(b, {"window": "B"})
    assert desktop.sample(a)["window"] == "A" and desktop.sample(b)["window"] == "B"


@pytest.mark.parametrize("second", [100, 101])
def test_equal_tick_after_action_retries_only_observation(tmp_path, monkeypatch, second):
    from test_adaptive_execution import Replay
    from test_task_recovery import session as make_session
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        app = await make_session(tmp_path, Replay([]))
        rt = app.runtime
        rt._fresh_frame_provider = AsyncMock(side_effect=[
            ScreenFrame(b"ambiguous", 50, 20, ts=100),
            ScreenFrame(b"next", 50, 20, ts=second)])
        try:
            frame, fresh = await rt._capture_post_action_frame("test", fresh_after=100)
            assert fresh == (second > 100)
            assert not fresh or frame.jpeg_bytes == b"next"
            assert rt._fresh_frame_provider.await_count == 2 and not rt.executor.executed
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_capture_uses_primary_bounds_when_secondary_is_first(monkeypatch):
    primary = (0, 0, 8, 6)
    calls = []

    class FakeMSS:
        monitors = [
            {"left": -8, "top": 0, "width": 16, "height": 6},
            {"left": -8, "top": 0, "width": 8, "height": 6},
            {"left": 0, "top": 0, "width": 8, "height": 6},
        ]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def grab(self, monitor):
            calls.append(monitor)
            return SimpleNamespace(size=(8, 6), bgra=bytes([0, 0, 255, 0]) * 48)

    monkeypatch.setenv("MINISKYDIVE_ALLOW_MSS_SIM", "1")
    monkeypatch.setattr(win, "enable_windows_dpi_awareness", lambda: None)
    monkeypatch.setattr(win, "get_windows_primary_bounds", lambda: primary)
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(mss=FakeMSS))
    frame = win.capture_windows_screen(max_edge=0)
    assert calls == [{"left": 0, "top": 0, "width": 8, "height": 6}]
    assert win.map_windows_coords(7, 5, frame=frame, primary_bounds=primary) == (7, 5)


def test_loopback_windows_pulls_current_frame_instead_of_old_app_frame(monkeypatch):
    app = object.__new__(session.SkydiveAppSession)
    agent = SimpleNamespace(watch_max_edge=1280, jpeg_quality=65, dry_run=False)
    app.runtime = SimpleNamespace(cfg=SimpleNamespace(agent=agent))
    app.ws = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    app.latest_app_frame = ScreenFrame(
        jpeg_bytes=b"old", width=8, height=6, seq=1, ts=time.time()-31,
    )
    monkeypatch.setattr(session.sys, "platform", "win32")
    monkeypatch.setattr(app, "_resolved_target", lambda: "windows")
    calls = []

    def capture(**kwargs):
        calls.append(kwargs)
        return ScreenFrame(jpeg_bytes=b"new", width=8, height=6, seq=kwargs["seq"])

    app._capture_local_target = capture
    app.emit = AsyncMock()
    assert app._provide_latest_frame(2).jpeg_bytes == b"new"
    frame = asyncio.run(app._capture_fresh_frame(3))
    assert frame.jpeg_bytes == b"new" and frame.ts > app.latest_app_frame.ts
    assert [c["seq"] for c in calls] == [2, 3]


@pytest.mark.parametrize("stable", [False, True])
def test_window_switch_during_capture_retries_only_the_image(monkeypatch, stable):
    app = object.__new__(session.SkydiveAppSession)
    agent = SimpleNamespace(watch_max_edge=1280, jpeg_quality=65)
    observed = []
    app.runtime = SimpleNamespace(cfg=SimpleNamespace(agent=agent),
                                  layers=SimpleNamespace(see=lambda frame, meta: observed.append((frame, meta))))
    app._resolved_target = lambda: "windows"
    app._local_windows_capture = lambda: True
    frames = iter([ScreenFrame(b"mixed", 8, 6), ScreenFrame(b"second", 8, 6)])
    app._capture_local_target = lambda **kwargs: next(frames)
    windows = iter("ABBB" if stable else "ABBC")
    monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: {"window": next(windows)})
    if stable:
        frame = app._provide_latest_frame(1)
        assert frame.jpeg_bytes == b"second" and observed == [(frame, {"window": "B"})]
    else:
        with pytest.raises(RuntimeError, match="desktop_changed"):
            app._provide_latest_frame(1)
        assert not observed


@pytest.mark.parametrize("space", ["normalized", "pixel"])
@pytest.mark.parametrize("size", [(1920, 1080), (2560, 1440), (3840, 2160), (3440, 1440)])
def test_desktop_reference_round_trips_at_screenshot_scale(space, size):
    from skydive_agent.context.desktop import Point

    width, height = size
    frame = ScreenFrame(b"", 1280, round(1280 * height / width))
    for xy in [(0, 0), (width - 1, height - 1), (width // 2, height // 2), (79, 117)]:
        reference = Point(time.time(), "Editor #1", size, xy, "cursor")
        position = reference.project(frame, space)
        recovered = win.map_windows_coords(*position, frame=frame, primary_bounds=(0, 0, *size), coord_space=space)
        for asked, got, extent, limit in zip(xy, recovered, size, frame.coordinate_limits(space)):
            assert abs(asked - got) <= round((extent - 1) / (2 * limit))
            if asked in (0, extent - 1):
                assert got == asked


def test_monitor_topologies():
    main = dict(left=0, top=0, width=2560, height=1440)
    other = dict(left=2560, top=-240, width=1920, height=1080)
    for displays in [[main], [other, main], [dict(main, is_primary=True), other],
                     [other, dict(main, is_primary=True), dict(other, left=-1920)]]:
        assert win.primary_capture_region([{}, *displays], (0, 0, 2560, 1440)) == main


@pytest.mark.parametrize("case", ["resized", "identical", "moved", "capture_failed", "focus", "cursor", "dpi",
                                  "monitor", "window_rect", "window_dpi", "pid", "pointed_change",
                                  "slow_moved", "slow_stable", "slow_expired", "slow_interrupted", "fast_stable"])
def test_pending_click_uses_the_frame_seen_by_the_model(tmp_path, monkeypatch, case):
    from test_adaptive_execution import Replay
    from test_task_recovery import session as make_session

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    size = (384, 216)
    new_size = (768, 432) if case == "resized" else size
    new_point = (200, 180) if case == "resized" else (250, 90)

    def image(dimensions, point):
        im = Image.new("RGB", dimensions, "white")
        if point:
            x, y = point
            ImageDraw.Draw(im).rectangle((x - 16, y - 12, x + 16, y + 12), fill="black")
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return ScreenFrame(buf.getvalue(), *dimensions, mime_type="image/png")

    async def run():
        model = Replay([])
        app = await make_session(tmp_path, model)
        app.emit = AsyncMock()
        rt = app.runtime
        rt.cfg.agent.post_action_settle_ms = 0
        # Exercise the local Windows branch, but only the in-memory recorder
        # can receive input. No Windows API or actual screenshot is needed.
        dispatch = AsyncMock(wraps=rt.executor.execute)
        rt.executor = SimpleNamespace(execute=dispatch, can_short_edit=lambda: True)
        original = None
        preview_started = asyncio.Event()
        previews = []
        pulls = []

        async def preview():
            preview_started.set()
            current = image(size, new_point if case == "slow_moved" else (100, 90))
            previews.append(current)
            return current, {"window": "app"}, rt._frame_seq

        if case.startswith(("slow_", "fast_")):
            rt.executor.can_native_desktop = lambda: True
            rt.executor.preview_desktop = preview
            monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: {"window": "app"})

        async def capture(seq):
            pulls.append(seq)
            if original is None:
                return image(size, (100, 90))
            if case == "capture_failed":
                return None
            return image(new_size, None if dispatch.await_count else new_point)

        async def actions(messages):
            nonlocal original
            model.prompts.append(str(messages[-1]))
            if original is None:
                original = rt._latest_frame
                assert original.data_url() in model.prompts[-1]
                if case.startswith(("slow_", "fast_")):
                    if case.startswith("slow_"):
                        await asyncio.sleep(1.02)
                    yield "click 100 90\n"
                    if case.startswith("slow_"):
                        await asyncio.wait_for(preview_started.wait(), .5)
                        if case == "slow_expired":
                            await asyncio.sleep(.4)
                    if case == "slow_interrupted":
                        rt.set_soft_pause(True)
                        rt.set_soft_pause(False)
                    assert not dispatch.await_count
                    return
                # The live feed advances while the model is still generating.
                await asyncio.sleep(.01)
                if case == 'pointed_change':
                    sample = dict(window='app', cursor=[100, 90], size=size)
                    rt.layers.see(original, sample)
                    rt.cfg.agent.coord_space = 'pixel'
                    assert not rt.layers.desktop.resolve('点击这里', original, 'pixel', voice=True)
                    rt.executor.can_native_desktop = lambda: True
                    monkeypatch.setattr('skydive_agent.context.layers.desktop_snapshot', lambda: sample)
                    monkeypatch.setattr(win, 'get_windows_primary_bounds', lambda: (0, 0, *size))
                    monkeypatch.setattr(win, 'capture_windows_image', lambda bounds: Image.new('RGB', bounds[2:], 'white'))
                elif case in ("focus", "cursor", "dpi", "monitor", "window_rect", "window_dpi", "pid"):
                    sample = dict(window="App #1", size=[1920, 1080], cursor=[1, 2])
                    sample.update(monitor=1, window_dpi=96, window_rect=(0, 0, 800, 600), pid=123)
                    rt.layers.see(original, sample)
                    live = dict(sample, cursor=[10, 20])
                    if case == "focus":
                        live["window"] = "App #2"
                    if case == "dpi":
                        live["size"] = [2560, 1440]
                    if case in ("monitor", "window_rect", "window_dpi", "pid"):
                        live[case] = dict(monitor=2, window_dpi=144, window_rect=(150, 0, 950, 600), pid=456)[case]
                    monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: live)
                else:
                    # The transient live view differs from the settled recapture.
                    point = (100, 90) if case == "identical" else (160, 160)
                    rt._store_captured_frame(image(new_size, point), "live")
                yield "click 100 90\n"
            elif not dispatch.await_count and len(model.prompts) == 2:
                if case == "slow_moved":
                    assert len(pulls) == 1 and previews[0].data_url() in model.prompts[-1]
                elif case == "slow_expired":
                    assert len(pulls) == 2
                assert image(new_size, new_point).data_url() in model.prompts[-1]
                yield f"click {new_point[0]} {new_point[1]}\n"
            else:
                yield 'done "ok"\n'

        model.stream_fast_action = actions
        rt._fresh_frame_provider = capture
        try:
            await app._start_task("点击左侧最后一个标签", source="text")
            result = await asyncio.wait_for(rt._active_task, 6)
            clicks = [(c.args[0].raw, c.args[1]) for c in dispatch.await_args_list if c.args[0].verb == "click"]
            stable = case in ("identical", "cursor", "slow_stable", "fast_stable")
            assert len(previews) == int(case.startswith("slow_"))
            if case == "slow_interrupted":
                assert not clicks and result["status"] == "paused"
                assert len(model.prompts) == 1
                return
            assert ("target_recheck" in result["timing"]["routes"]) != stable
            if case == "capture_failed":
                assert not clicks and result["status"] == "paused"
            elif stable:
                assert [raw for raw, _ in clicks] == ["click 100 90"]
                assert clicks[0][1].seq == original.seq
            else:
                assert [raw for raw, _ in clicks] == [f"click {new_point[0]} {new_point[1]}"]
                assert (clicks[0][1].width, clicks[0][1].height) == new_size
                assert clicks[0][1].jpeg_bytes == image(new_size, new_point).jpeg_bytes
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("first,reason,retry", [
    ("click 350 5\npress enter\n", "length", True),
    ("drag 20 40 350 5\n", "length", True),
    ("mouse_down 350 5\n", "length", True),
    ("scroll 350 5 0 12\n", "length", True),
    ('type "partial"\n', "length", True),
    ("press enter\n", "length", True),
    ("hotkey ctrl+v\n", "length", True),
    ("hotkey ctrl+s\n", "length", True),
    ("press delete\n", "length", True),
    ("hotkey ctrl+x\n", "length", True),
    ("hotkey alt+f4\n", "length", True),
    ("press space\n", "length", True),
    ("press backspace\n", "content_filter", False),
    ('type "partial"\npress enter\n', "content_filter", False),
    ('type "partial"\nclick 350 5 68\n', "stop", True),
    ("click 350 5", "length", True),
    ("click 350 5\n68\npress enter\n", "stop", True),
    ("click 350 5 68\npress enter\n", "stop", True),
    ("click 350 5\n", "content_filter", False),
    ("press tab\nclick 350 5\n", "length", True),
    ('say "checking"\nclick 350 5\n', "length", False),
])
def test_windows_runtime_waits_for_input_stream_end(tmp_path, monkeypatch, first, reason, retry):
    from skydive_agent.config import LLMConfig
    from skydive_agent.llm.client import UnifiedDualModeLLM
    from test_adaptive_execution import Replay
    from test_task_recovery import session as make_session

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    calls = []

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            n = len(calls)
            action = first if n == 1 else "click 350 568\n" if n == 2 else 'done "ok"\n'
            for event in (dict(delta=dict(content=action)), dict(finish_reason=reason if n == 1 else "stop")):
                yield ("data: " + json.dumps(dict(choices=[event])) + "\n\n").encode()
                await asyncio.sleep(.01)  # The executor could consume a newline before the final SSE.
            yield b"data: [DONE]\n\n"

    def handler(request):
        calls.append(json.loads(request.content)["messages"][-1])
        return httpx.Response(200, stream=Stream())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            model = Replay([])
            model.stream_fast_action = UnifiedDualModeLLM(
                LLMConfig(base_url="https://api.deepseek.com"), http_client=http).stream_fast_action
            app = await make_session(tmp_path, model)
            app.emit = AsyncMock()
            rt = app.runtime
            rt.cfg.agent.post_action_settle_ms = 0
            try:
                await app._start_task("点击左侧最后一个标签", source="text")
                result = await asyncio.wait_for(rt._active_task, 6)
                inputs = [c.raw for c in rt.executor.executed if c.verb not in ("done", "say", "noop")]
                if retry:
                    assert inputs == ["click 350 568"]
                    assert "one plain command" in calls[1]["content"]
                    assert ("output_limit" if reason == "length" else "invalid_pointer") in result["timing"]["routes"]
                else:
                    assert len(calls) == 1
                    assert not inputs
                    assert any(c.verb == "say" for c in rt.executor.executed) == first.startswith("say")
            finally:
                await rt.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("case", ["slow_plan", "slow_capture_failed", "fast_plan"])
def test_action_model_starts_with_current_screen_after_planning(tmp_path, monkeypatch, case):
    from test_adaptive_execution import Replay
    from test_task_recovery import session as make_session

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    now = time.time

    async def run():
        model = Replay(["click 3 4", 'done "ok"'])
        app = await make_session(tmp_path, model)
        app.emit = AsyncMock()
        rt = app.runtime
        rt.cfg.agent.post_action_settle_ms = 0
        frames = []

        async def capture(seq):
            if frames and case == "slow_capture_failed":
                return None
            frame = ScreenFrame(str(seq).encode(), 320, 180, seq, ts=time.time())
            frames.append(frame)
            return frame

        async def plan(*_):
            if case != "fast_plan":
                monkeypatch.setattr(time, "time", lambda: now() + 7)
            return dict(visible=False, artifact=None, acceptance=["读取报价", "比较价格"]), ["读取报价", "比较价格"]

        rt._fresh_frame_provider = capture
        model.initial_task = plan
        try:
            await app._start_task("对比两家报价", source="text")
            result = await asyncio.wait_for(rt._active_task, 6)
            if case == "slow_capture_failed":
                assert result["status"] == "paused" and not model.prompts and not rt.executor.executed
            else:
                assert result["status"] == "completed"
                assert frames[int(case == "slow_plan")].data_url() in model.prompts[0]
                assert "target_recheck" not in result["timing"]["routes"]
        finally:
            await rt.aclose()

    asyncio.run(run())


def test_click_after_review_reuses_the_reviewed_image(tmp_path, monkeypatch):
    from skydive_agent.llm.client import LLMCallResult
    from test_adaptive_execution import Replay
    from test_task_recovery import session as make_session

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        monkeypatch.setattr("skydive_agent.agent.policy.TaskPolicy.direct_limit", lambda self: 1)
        model = Replay(["click 3 4", "click 7 8", 'done "ok"'])
        model.reflect_low_thinking = AsyncMock(side_effect=[
            LLMCallResult('{"task_completed":false,"should_continue":true,"next_action_plan":"Select the next tab"}'),
            LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}'),
        ])
        app = await make_session(tmp_path, model)
        app.emit = AsyncMock()
        rt = app.runtime
        rt.cfg.agent.reflect_mode = "always"
        rt.cfg.agent.post_action_settle_ms = 0
        dispatch = AsyncMock(wraps=rt.executor.execute)
        rt.executor.execute = dispatch
        try:
            await app._start_task("点击左侧最后一个标签", source="text")
            result = await asyncio.wait_for(rt._active_task, 6)
            clicks = [(c.args[0].raw, c.args[1].seq) for c in dispatch.await_args_list if c.args[0].verb == "click"]
            assert "Select the next tab" in model.prompts[1]
            assert clicks == [("click 3 4", 1), ("click 7 8", 2)]
            assert "target_recheck" not in result["timing"]["routes"]
        finally:
            await rt.aclose()

    asyncio.run(run())
