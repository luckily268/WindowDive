import asyncio
import io
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.desktop import Desktop, speech_focus
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


DATA = dict(window="Editor #1", size=[1920, 1080], cursor=[960, 540])


def test_voice_sampling_budget_and_wake_isolation(tmp_path, monkeypatch):
    from test_windows_duplex_voice import make_runtime
    from skydive_agent.actions import windows_executor as win

    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        session._local_windows_capture = lambda: True
        session.drive_consent = True
        session._skills_allowed = lambda: session.drive_consent
        state = dict(DATA)
        calls = []

        def capture(bounds):
            calls.append(bounds)
            return Image.new('RGB', bounds[2:], 'white')

        monkeypatch.setattr('skydive_agent.context.layers.desktop_snapshot', lambda: dict(state))
        monkeypatch.setattr(win, 'get_windows_primary_bounds', lambda: (0, 0, *DATA['size']))
        monkeypatch.setattr(win, 'capture_windows_image', capture)
        try:
            session.wake_standby = True
            session._begin_speech_point()
            assert session._speech_stamp is None and session._speech_focus is None
            session.wake_standby = False
            session._begin_speech_point()
            assert await session._speech_stamp
            for _ in range(8):
                assert session._sample_speech_point()[1] is session._speech_stamp
            assert len(calls) == 1
            for i in range(8):
                state['cursor'] = [100 + i, 200]
                _, stamp = session._sample_speech_point()
                assert bool(await stamp) == (i < 2)
            assert len(calls) == 3
            session._discard_pending_speech()
            assert session._speech_stamp is None and session._speech_focus is None
            session.drive_consent = False
            session._begin_speech_point()
            assert session._speech_stamp is None and len(calls) == 3
        finally:
            await session.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


@pytest.mark.parametrize('change', ['muted', 'cancel', 'stop', 'live', 'revoked', 'mismatch', 'gap', 'tail', 'expired', 'during_label', 'valid'])
def test_windows_one_shot_audio_lifetime(tmp_path, change):
    from skydive_agent.api.skydive_session import MEDIA_HEADER
    from test_windows_duplex_voice import make_runtime

    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        session.emit = AsyncMock()
        session._local_windows_capture = lambda: False
        session._begin_speech_point = lambda: None
        jobs = []
        session._spawn_asr_job = jobs.append
        event = session._handle_event
        try:
            await event('session.create', dict(mode='drive', live=False, capabilities=['windows_skills_v1']))
            if change != 'muted':
                await event('input.audio.start', {'turn': 1, 'seq': 8})
            packet = MEDIA_HEADER.pack(3, .1, 8) + (1).to_bytes(4, 'big') + bytes(4800)
            await session.handle_binary(MEDIA_HEADER.pack(2, .1, 8) + bytes(4800))
            assert not session._ptt_audio
            await session.handle_binary(packet)
            if change in ('cancel', 'stop', 'live', 'revoked'):
                await event({'cancel':'input.audio.cancel', 'stop':'live.stop', 'live':'live.start',
                             'revoked':'client.state'}[change], {'turn':1, 'drive_consent':False})
            if change == 'gap':
                await session.handle_binary(MEDIA_HEADER.pack(3, .2, 10) + (1).to_bytes(4, 'big') + bytes(4800))
            if change == 'expired':
                session._ptt_deadline = time.monotonic() - 1
            if change == 'during_label':
                session.set_label = AsyncMock(side_effect=lambda *a, **kw: session._reset_voice_input())
            await event('input.audio.end', {'turn': 2 if change == 'mismatch' else 1, 'last':9 if change == 'tail' else 8})
            assert len(jobs) == int(change == 'valid')
            if change == 'mismatch':
                await event('input.audio.cancel', {'turn':1})
            assert not session._ptt_audio
            if change == 'valid':
                await event('input.audio.start', {'turn':1, 'seq':8})
                await session.handle_binary(packet)
                await event('input.audio.end', {'turn':1, 'last':8})
                assert len(jobs) == 1 and not session._ptt_audio
        finally:
            await session.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


@pytest.mark.parametrize('mode', ['ptt', 'partial'])
@pytest.mark.parametrize('change', ['move', 'scroll', 'mask_error', 'revoked', 'replacement', 'lost_control', 'disabled'])
def test_voice_point_rechecks_original_pixels(tmp_path, monkeypatch, mode, change):
    import sys
    from contextlib import nullcontext
    from skydive_agent.api.skydive_session import MEDIA_HEADER
    from skydive_agent.actions import windows_executor as win
    from test_windows_duplex_voice import make_runtime

    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        rt = session.runtime
        rt.asr = MockASR('点这个')
        session.live_on = mode == 'partial'
        session.emit = AsyncMock()
        session._preview_desktop = AsyncMock(return_value=None)
        session._local_windows_capture = lambda: True
        session.drive_consent = True
        session._skills_allowed = lambda: session.drive_consent
        session._speech_focus = time.time(), dict(DATA, cursor=[1, 1])
        state = dict(DATA, pid=42)
        probes = []
        def lookup(x, y):
            probes.append((x, y))
            if len(probes) > 1 and change == 'lost_control':
                return None
            rid = 2 if len(probes) > 1 and change == 'replacement' else 1
            return SimpleNamespace(ProcessId=42, IsPassword=False, IsOffscreen=False,
                                   IsEnabled=not (len(probes) > 1 and change == 'disabled'),
                                   GetTopLevelControl=lambda: SimpleNamespace(NativeWindowHandle=1),
                                   BoundingRectangle=SimpleNamespace(left=930, top=515, right=990, bottom=565),
                                   GetRuntimeId=lambda: [42, rid], ControlTypeName='ButtonControl')
        monkeypatch.setitem(sys.modules, 'uiautomation', SimpleNamespace(
            UIAutomationInitializerInThread=nullcontext, ControlFromPoint=lookup))
        monkeypatch.setattr('skydive_agent.context.layers.desktop_snapshot', lambda: dict(state))
        monkeypatch.setattr(win, 'get_windows_primary_bounds', lambda: (0, 0, *DATA['size']))
        calls, routed = [], []
        captured = asyncio.Event()
        loop = asyncio.get_running_loop()

        def capture(bounds):
            calls.append(bounds)
            loop.call_soon_threadsafe(captured.set)
            if change == 'mask_error':
                raise win.CaptureMaskError('invalid')
            return Image.new('RGB', bounds[2:], 'black' if change == 'scroll' and len(calls) > 1 else 'white')

        monkeypatch.setattr(win, 'capture_windows_image', capture)

        async def route(text, **kwargs):
            desk = Desktop()
            frame = ScreenFrame(b'', 320, 180)
            desk.observe(frame, state)
            issue = desk.resolve(text, frame, 'pixel', voice=True)
            routed.append((issue, desk.target.xy if desk.target else None))

        session._route_final_voice = route
        try:
            if mode == 'ptt':
                await session.handle_binary(MEDIA_HEADER.pack(2, .1, 1) + bytes(4800))
            else:
                rt.vad = SimpleNamespace(in_speech=True)
                session._spawn_partial_asr_job(bytes(3200), session._utterance_gen)
                await session._partial_asr_task
                rt.vad.in_speech = False
            await asyncio.wait_for(captured.wait(), 1)
            state['cursor'] = [600, 100]
            if change == 'revoked':
                session.drive_consent = False
            if mode == 'ptt':
                await session.handle_json('{"type":"input.audio.end","data":{}}')
            else:
                session._spawn_asr_job(bytes(3200))
            await asyncio.gather(*session._asr_tasks)
            if change == 'move':
                assert routed == [('', (960, 540))]
                assert probes == [(960, 540), (960, 540)]
            else:
                assert not routed
                assert any(c.args[0] == 'say' and '重新指' in c.kwargs['text'] for c in session.emit.await_args_list)
            assert len(calls) == (1 if change in ('revoked', 'mask_error') else 2)
            assert all(bounds == calls[0] for bounds in calls)
            x, y, w, h = calls[0]
            assert max(w, h) <= 128 and x + w // 2 == 960 and y + h // 2 == 540
        finally:
            await rt.aclose()
            await base.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("change", [dict(monitor=2), dict(window_dpi=144),
                                    dict(window_rect=(100, 0, 900, 600)), dict(pid=42)])
def test_voice_pointer_cannot_cross_window_geometry(change):
    desk = Desktop()
    focus = dict(DATA, monitor=1, window_dpi=96, window_rect=(0, 0, 800, 600), pid=41)
    frame = ScreenFrame(b"", 320, 180)
    desk.observe(frame, {**focus, **change})
    token = speech_focus.set((time.time(), focus))
    try:
        assert desk.resolve("点击这个", frame, "pixel", voice=True)
        assert desk.target is None
    finally:
        speech_focus.reset(token)


def test_scroll_invalidates_old_target():
    desk = Desktop()
    for seq, color in enumerate(("white", "black")):
        buf = io.BytesIO()
        Image.new("RGB", (320, 180), color).save(buf, "JPEG")
        frame = ScreenFrame(buf.getvalue(), 320, 180, seq)
        desk.observe(frame, DATA)
        if not seq:
            assert not desk.resolve("这里", frame, "pixel")
        else:
            assert "变化" in desk.resolve("刚刚那个", frame, "pixel")
            assert not desk.target


def test_transcript_focus_survives_delayed_final(tmp_path, monkeypatch):
    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.agent.device_target = "windows"
        cfg.context.runs_dir = str(tmp_path)
        cfg.context.persistent_desktop_memory = False
        base = SkyDiveRuntime(cfg, executor=DryRunExecutor(), asr=MockASR("教我这个怎么用"), llm=object())
        session = SkydiveAppSession(AsyncMock(), base)
        rt = session.runtime
        try:
            await session.handle_json('{"type":"session.create","data":{"mode":"drive","drive_consent":true}}')
            rt.vad = SimpleNamespace(in_speech=True)
            session._speech_focus = (time.time(), dict(DATA, cursor=[5, 5]))
            monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: DATA)
            session._spawn_partial_asr_job(b"\x00\x00", session._utterance_gen)
            await session._partial_asr_task
            assert rt._active_task is None
            observed = []

            async def route(*args, **kwargs):
                observed.append(speech_focus.get())

            session._route_final_voice = route
            rt.vad.in_speech = False
            session._spawn_asr_job(b"\x00\x00")
            session._speech_focus = None
            await asyncio.gather(*session._asr_tasks)
            assert observed[0][1] == DATA
            assert speech_focus.get() is None
        finally:
            await rt.aclose()
            await base.aclose()

    asyncio.run(run())


def test_voice_focus_and_expiry(monkeypatch):
    desk = Desktop()
    frame = ScreenFrame(b"private-image", 960, 540, 1)
    desk.observe(frame, dict(DATA, cursor=[10, 20], title="private-title"))
    token = speech_focus.set((time.time(), DATA))
    try:
        assert not desk.resolve("点这个", frame, "normalized", voice=True)
    finally:
        speech_focus.reset(token)
    assert "[500, 500]" in desk.context(frame)
    assert "private" not in repr(vars(desk))
    assert not desk.resolve("点那个", frame, "pixel")
    assert "[480, 270]" in desk.context(frame)
    assert not desk.resolve("你来操作吧", frame, "pixel")
    assert desk.target.xy == (960, 540)
    assert not desk.resolve("你来操作", frame, "pixel", amendment=True)
    assert desk.target is None
    desk.observe(frame, dict(DATA, window="Editor #2"))
    assert desk.resolve("点刚刚那个", frame, "pixel")
    assert "reference" not in desk.context(frame)
    desk.observe(frame, dict(DATA, cursor=[-1, 0]))
    assert desk.resolve("点这里", frame, "pixel")
    monkeypatch.setattr(time, "time", lambda: frame.ts + 31)
    assert not desk.context(frame)
    fresh = ScreenFrame(b"", 960, 540, 2)
    desk.observe(fresh, DATA)
    assert desk.resolve("刚才那个", fresh, "pixel")


class Model:
    last_usage = {}
    last_ttft_ms = 0

    def __init__(self, actions):
        self.actions = actions
        self.requests = []

    async def detect_max_model_len(self):
        return 32768

    async def stream_fast_action(self, messages):
        self.requests.append(str(messages))
        yield self.actions

    async def reflect_low_thinking(self, messages):
        return LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}')


@pytest.mark.parametrize("goal, commands, expected", [
    ("这个怎么用", 'label 20 30 "这里"\nsay "看这里"\ndone "好"\n', "completed"),
    ("点刚刚那个", 'click 20 30\n', "paused"),
    ("点这个", 'click 20 30\ndone "好"\n', "completed"),
])
def test_runtime(tmp_path, monkeypatch, goal, commands, expected):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        cfg.agent.device_target = "windows"
        cfg.agent.dry_run = True
        model = Model(commands)
        executor = DryRunExecutor()
        executor.execute = AsyncMock(wraps=executor.execute)
        rt = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=executor)
        try:
            policy = TaskPolicy("auto", goal, False)
            await rt.begin_policy(policy, goal)
            rt.plan = Plan(goal) if policy.plan else None
            frame = ScreenFrame(b"fake", 960, 540, 1)
            rt._latest_frame = frame
            rt.layers.see(frame, DATA)
            result = await asyncio.wait_for(rt.submit_text(goal, wait=True), 8)
            assert result["status"] == expected
            if goal == "这个怎么用":
                assert "reference" in model.requests[0]
                assert "标注" in rt.layers.desktop.last_target.source
            elif goal == "点刚刚那个":
                assert not model.requests
            else:
                assert "reference" in model.requests[0]
                assert executor.execute.await_count
        finally:
            await rt.aclose()

    asyncio.run(run())
