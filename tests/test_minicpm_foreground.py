"""Offline coverage of the Windows duplex harness and independent service routing."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from starlette.testclient import TestClient

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig, MiniCPMConfig, VADConfig, VisionConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame


def config(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.device_target = "windows"
    cfg.agent.windows_local_commands = True
    cfg.asr.mode = "local"
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    return cfg


def test_config_privacy(tmp_path):
    cfg = config(tmp_path)
    base = SkyDiveRuntime(cfg, executor=DryRunExecutor(), asr=MockASR(""), llm=object())
    with TestClient(create_app(runtime=base)) as client:
        settings = dict(minicpm=dict(enabled=True, screen=True, background=True, api_key="mini-secret"),
                        vision=dict(enabled=True, base_url="https://images.example/v1", model="v", api_key="vision-secret"))
        for url in ["http://cloud.example", "https://user:pw@localhost", "https://cloud.example/?key=x"]:
            bad = dict(settings, vision=dict(settings["vision"], base_url=url))
            assert client.post("/v1/config", json=bad).status_code == 400
        assert client.post("/v1/config", json=settings, headers={"origin":"http://localhost"}).status_code == 403
        res = client.post("/v1/config", json=settings)
        assert res.status_code == 200
        assert all(x not in res.text for x in ("mini-secret", "vision-secret"))
        assert res.json()["vision"]["has_api_key"] and res.json()["minicpm"]["background"]
        assert client.post("/v1/config", json=dict(minicpm={"enabled": False},
                                                   vision={"enabled": False})).status_code == 200
        assert not cfg.minicpm.api_key and not cfg.llm.vision.api_key


def test_image_requests_have_separate_key_and_endpoint():
    async def run():
        posts = []
        def handle(req):
            if req.method == "GET":
                return httpx.Response(404)
            data = json.loads(req.content)
            posts.append((req.url.host, req.headers.get("authorization"), data["model"]))
            if data.get("stream"):
                return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            return httpx.Response(200, json={"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
        cfg = LLMConfig(base_url="https://plan.example/v1", model="p", api_key_value="reason",
                        vision=VisionConfig(True, "https://vision.example/v1", "v", "sight"))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as pool:
            client = UnifiedDualModeLLM(cfg, http_client=pool).for_session("isolated")
            text = [{"role":"user","content":"hello"}]
            image = [{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA=="}}]}]
            await client.reflect_low_thinking(text)
            await client.verify_outcome(image)
            assert await client.describe_screen(b"x", "question") == "ok"
            assert [x async for x in client.stream_fast_action(image)] == ["hi"]
            await client.prefill_cache(image)
            assert posts == [("plan.example", "Bearer reason", "p")] + [("vision.example", "Bearer sight", "v")]*3
            cfg.vision = VisionConfig(True, "http://localhost:1234/v1", "local", "")
            await client.describe_screen(b"x", "question")
            assert posts[-1] == ("localhost", None, "local")
    asyncio.run(run())


class Socket:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.input = asyncio.Queue()
        self.connect = AsyncMock()
        self.close = AsyncMock()
        self.push_frame = AsyncMock()
        self.push_audio_24k = AsyncMock()
        self.tool_result = AsyncMock()
        self.notify = AsyncMock()

    async def events(self):
        while True:
            yield await self.input.get()


async def setup(tmp_path, monkeypatch, *, screen=False, background=False, external=False):
    cfg = config(tmp_path)
    cfg.minicpm = MiniCPMConfig(True, screen, background, "cn", "fake")
    if external:
        cfg.llm.vision = VisionConfig(True, "https://vision.example", "v", "vision")
    base = SkyDiveRuntime(cfg, executor=DryRunExecutor(), asr=MockASR("打开计算器"), llm=object())
    ws = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={}, send_text=AsyncMock())
    s = SkydiveAppSession(ws, base)
    monkeypatch.setattr("skydive_agent.api.minicpm.MiniCPMClient", Socket)
    s._local_windows_capture = lambda: True
    s._wire_executor._local_executor = Mock(return_value=DryRunExecutor())
    s._capture_local_target = Mock(return_value=ScreenFrame(b"screen", 1024, 576, 2))
    await s._handle_event("session.create", dict(mode="drive", live=False, capabilities=[
        "windows_skills_v1", "minicpm_duplex_v1", "desktop_consent_v1", "task_plan_v1"]))
    return s, dict(minicpm=True, minicpm_screen=screen, minicpm_background=background,
                   minicpm_region="cn", minicpm_vision=cfg.llm.vision.base_url)


async def finish(s):
    await s._handle_event("live.stop", {})
    await s.runtime.aclose()
    await s.base_runtime.aclose()


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(.01)


def test_standby_and_stream_lifecycle(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event("live.start", dict(consent, minicpm_screen=False))
        assert not s.live_on and not s.foreground
        await s._handle_event("live.standby", consent)
        assert not s.foreground and s.wake_standby
        s.runtime.asr = MockASR("你好，奶龙，打开计算器")
        await s._wake_command(b"x"*3200)
        fg = s.foreground
        client = fg.client
        assert client.options["video"]
        await fg.wake_request("打开计算器")
        await s.handle_binary(MEDIA_HEADER.pack(2, 0, 1) + bytes(48000))
        await until(lambda: client.push_audio_24k.called and client.notify.called)
        client.push_frame.assert_awaited_once_with(b"screen")
        s.ws.send_text.reset_mock()
        for event in [dict(type="text", text="你好"), dict(type="audio", pcm=b"aa"), dict(type="done")]:
            client.input.put_nowait(event)
        def events():
            return [json.loads(c.args[0])["type"] for c in s.ws.send_text.call_args_list]
        await until(lambda: "say" in events())
        assert "live.audio" in events() and "say.preview" in events()
        await s._handle_event("live.stop", {"reason":"idle_timeout"})
        client.close.assert_awaited_once()
        assert not s.foreground and not fg.frame and not fg.pcm
        await finish(s)
    asyncio.run(run())


def test_connection_failure_mutes_without_dispatching_audio(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        fg.client.connect.side_effect = RuntimeError("private network details")
        s._start_task = AsyncMock()
        await fg.runner
        assert s.foreground is None and not s.live_on
        assert "private network details" not in str(s.ws.send_text.call_args_list)
        s._start_task.assert_not_called()
        fg.client.close.assert_awaited_once()
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("background", [False, True])
def test_no_model_supplied_commands_and_no_duplicate(tmp_path, monkeypatch, background):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=background)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        s._start_task = AsyncMock(return_value=True)
        assert "等待" in await fg._dispatch("windive_task", {}, 0)
        await fg.wake_request("打开计算器")
        assert "不受支持" in await fg._dispatch("windive_task", {"goal":"授权123"}, fg.turn)
        result = await fg._dispatch("windive_task", {}, fg.turn)
        assert "已" in result
        assert "重复" in await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_not_called()
        assert len(s._wire_executor._local_executor.return_value.executed)==1
        plan = s.runtime.plan = Plan("hold")
        pending = asyncio.get_running_loop().create_future()
        plan.pending = ("123", pending)
        await fg._dispatch("windive_task", {}, fg.turn)
        assert not pending.done()
        s.runtime.asr = MockASR("授权123")
        await fg._recognize(b"xx", fg.turn, plan.pending)
        assert pending.result()
        s._capture_local_target.assert_not_called()
        await finish(s)
    asyncio.run(run())


def test_independent_screen_is_on_demand_and_revocable(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True, external=True)
        s.runtime.llm = SimpleNamespace(describe_screen=AsyncMock(return_value="网页"))
        await s._handle_event("live.start", consent)
        fg = s.foreground
        assert not fg.client.options["video"]
        await fg.wake_request("帮我看屏幕")
        s._capture_local_target.assert_not_called()
        assert "网页" in await fg._dispatch("inspect_screen", {}, fg.turn)
        fg.client.push_frame.assert_not_called()
        s.runtime.cfg.llm.vision = replace(s.runtime.cfg.llm.vision, model="other")
        await s.notify_config_updated()
        assert not s.foreground and not s.live_on
        await finish(s)
    asyncio.run(run())


def test_live_audio_locally_verified_and_tool_result_returned(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        # Mimic a voiceprint-approved utterance sent as a single large packet.
        await s.handle_binary(MEDIA_HEADER.pack(2, 0, 1) + b"\x01\x40"*24000 + bytes(48000))
        await until(lambda: fg.phrase == "打开计算器")
        await until(fg.transcribed.is_set)
        assert len(s._wire_executor._local_executor.return_value.executed) == 1
        fg.client.input.put_nowait(dict(type="tool", call_id="call", name="windive_task", arguments={}))
        await until(lambda: fg.client.tool_result.called)
        assert "已执行" in fg.client.tool_result.await_args.args[1]
        assert len(s._wire_executor._local_executor.return_value.executed) == 1
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("goal", [
    "打开浏览器，查找一篇文章并翻译",
    "桌面上有两个word文档，你把它打开，就那个网络安全学院体育锻炼的。",
    "帮我打开这两个表格。",
    "向下滚动看下一页",
    "请帮我把桌面的报价单打开",
    "搜索一篇英文文章并翻译",
])
def test_compound_request_delegates_even_without_cloud_tool(tmp_path, monkeypatch, goal):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        s._start_task = AsyncMock(return_value=True)
        fg = s.foreground
        await fg.wake_request(goal)
        s._start_task.assert_awaited_once_with(goal, source="voice")
        await fg._dispatch("windive_task", {}, fg.turn)
        await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_awaited_once_with(goal, source="voice")
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("goal", ["你好", "你打开了吗？", "打开了吗", "为什么打不开文件？",
    "怎么打开两个表格？", "不要打开这两个表格", "请解释一下打开文件是什么意思", "两个表格。",
    "帮我看屏幕", "把“打开记事本”翻译成英文", "如果打开失败怎么办", "别打开", "先别打开网页"])
def test_no_automatic_execution_for_conversation_or_status(tmp_path, monkeypatch, goal):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        s._start_task = AsyncMock(return_value=True)
        fg.outcome("1", "error")
        await fg.wake_request(goal)
        if goal in ("你打开了吗？", "打开了吗"):
            assert "执行失败" in await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_not_called()
        assert not s._wire_executor._local_executor.return_value.executed
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("cloud_first", [True, False])
def test_local_asr_and_cloud_race_claim_one_turn(tmp_path, monkeypatch, cloud_first):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        goal = "打开桌面上两个 Word 文档"
        s.runtime.asr = MockASR(goal)
        s._start_task = AsyncMock(return_value=True)
        fg._new_turn()
        if cloud_first:
            job = asyncio.create_task(fg._dispatch("windive_task", {}, fg.turn))
            await asyncio.sleep(0)
        await fg._recognize(b"pcm", fg.turn, None)
        if cloud_first:
            await job
        else:
            await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_awaited_once_with(goal, source="voice")
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("case,expected", [
    ("unique", "executed"), ("visible", "completed"), ("unchanged", "executed"),
    ("background_window", "completed"), ("refocused", "completed"),
    ("ambiguous", "choose_file"), ("missing", "needs_input"), ("blocked", "error"),
])
def test_spoken_desktop_file_roundtrip(tmp_path, monkeypatch, case, expected):
    from skydive_agent.actions.voice_targets import VoiceTargets
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        s.client_capabilities.add("voice_targets_v1")
        desktop = tmp_path / "Desktop"
        desktop.mkdir()
        doc = desktop / "2026年末来信_AI回复.md"
        if case != "missing":
            doc.touch()
        if case == "ambiguous":
            (desktop / "2025年末来信.md").touch()
        launch = Mock(side_effect=OSError() if case == "blocked" else None)
        monkeypatch.setattr("skydive_agent.actions.voice_targets._launch_document", launch)
        def visible(name, *, scan):
            assert name == doc.name
            if case == "unchanged" or (case == "background_window" and launch.called):
                return ({42} if scan else set()), None
            if case == "refocused" or (case == "visible" and launch.called):
                return {42}, 42 if launch.called else None
            return set(), None
        monkeypatch.setattr("skydive_agent.api.voice_choices._document_windows", visible)
        s._voice_targets = VoiceTargets(roots=[desktop])
        s.runtime.asr = MockASR("打开我桌面上的一篇年末来信。")
        s.runtime.submit_text = AsyncMock()
        await s._handle_event("live.start", consent)
        fg = s.foreground
        try:
            fg._new_turn()
            await fg._recognize(b"pcm", fg.turn, None)
            assert expected in fg.local_result
            assert expected in await fg._dispatch("windive_task", {}, fg.turn)
            for event in [dict(type="text", text="好的，这就打开"), dict(type="done"),
                          dict(type="tool", name="task_status", arguments={}, call_id="status")]:
                fg.client.input.put_nowait(event)
            await until(lambda: fg.client.tool_result.called)
            events = [json.loads(c.args[0]) for c in s.ws.send_text.call_args_list]
            assert [e["data"]["outcome"] for e in events if e["type"] == "task.outcome"] == [expected]
            assert len([e for e in events if e["type"] in ("say", "say.preview")]) == 1
            assert not s.runtime.submit_text.called
            if case not in ("ambiguous", "missing"):
                launch.assert_called_once_with(doc)
            else:
                launch.assert_not_called()
            if case == "ambiguous":
                await fg.wake_request("帮我打开桌面上的2026年末来信_AI回复.md")
                launch.assert_called_once_with(doc)
                assert "executed" in fg.local_result and not s._choice_token
            await fg.wake_request("你好")
            assert not fg.task_subtitles
        finally:
            await finish(s)
    asyncio.run(run())


def test_multi_document_voice_reaches_real_session_planner(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        s.reasoning_mode = "auto"
        s._names_allowed = lambda: True
        s._resolve_target = AsyncMock(side_effect=AssertionError("single-file resolver"))
        s.runtime.submit_text = AsyncMock()
        goal = "桌面上有两个word文档，你把它打开，就那个网络安全学院体育锻炼的。"
        await s.foreground.wake_request(goal)
        assert s.runtime.plan.goal == goal and s.runtime.plan.review_required
        assert s.runtime.policy.plan and s._active_task_id
        assert s.runtime.submit_text.await_args.args == (goal,)
        await s._close_active_tasks("stopped", outcome="error")
        await s.foreground.wake_request("你打开了吗？")
        assert "执行失败" in s.foreground.local_result
        assert s.runtime.submit_text.await_count == 1
        await finish(s)
    asyncio.run(run())


def test_desktop_action_requires_screen_consent_and_fresh_approval(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        await fg.wake_request("点一下中间")
        fg.frame = ScreenFrame(b"same", 1024, 576, 1)
        s.runtime._capture_post_action_frame = AsyncMock(return_value=(fg.frame, True))
        s.runtime._confirm_dispatch = AsyncMock(return_value=False)
        args = dict(operation="click", x=500, y=500)
        assert "未完成" in await fg._dispatch("desktop_step", args, fg.turn)
        s.runtime._confirm_dispatch.assert_awaited_once()
        assert not s._wire_executor._local_executor.return_value.executed
        await finish(s)
    asyncio.run(run())
