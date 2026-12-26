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
