"""WD-001, WD-004 and WD-005. Simulated model streams and actions only."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest

from skydive_agent.actions.local_windows import bind_dispatch, check_dispatch, match_windows_command
from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.agent import runtime
from skydive_agent.agent.observation import commit_risk, draft_blocked
from skydive_agent.agent.planner import Plan, complex_request
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import ModelOutputInterrupted, UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame


def stream(text, reason=None):
    data = {"choices": [{"delta": {"content": text}, "finish_reason": reason}]}
    return "data: " + json.dumps(data) + "\n\n"


def test_stream_boundary_every_character():
    async def check():
        def handler(req):
            return httpx.Response(200, text=response)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = UnifiedDualModeLLM(LLMConfig(), http_client=http)
            llm._dedup_checked = True
            received = []

            async def turn():
                parser = LineActionParser()
                async for chunk in llm.stream_fast_action([{"role": "user", "content": "test"}]):
                    received.extend(c.raw for c in parser.feed(chunk))
                received.extend(c.raw for c in parser.flush())

            for action in ('click 200 120', 'type "text"'):
                for end in range(1, len(action)+1):
                    for tail in ("", "data: broken\n\n", stream("", "length") + "data: [DONE]\n\n"):
                        response = stream("click 20 30\n" + action[:end]) + tail
                        received.clear()
                        with pytest.raises(ModelOutputInterrupted):
                            await turn()
                        assert received == ["click 20 30"]
                for response in (stream(action, "stop"), stream(action) + "data: [DONE]\n\n"):
                    received.clear()
                    await turn()
                    assert received == [action]

    asyncio.run(check())


@pytest.mark.parametrize("request_text", ["你好呀", "你是谁", "谢谢", "早上好", "1+1 等于几", "解释一下支付方式",
                                          "翻译成中文：Hello world", "把 Hello 翻译成中文",
                                          "帮我把这句话翻译成英文：明天见", "请润色：“明天见”"])
def test_text_only(request_text):
    policy = TaskPolicy("auto", request_text, complex_request(request_text))
    assert policy.text_only and not policy.plan


@pytest.mark.parametrize("goal", ["翻译当前网页", "翻译选中的文字", "请总结这篇文章", "把文件翻译成中文",
                                  "打开浏览器并搜索", "翻译：Hello，然后发送给小李", "把这段话翻译一下"])
def test_contextual_or_compound_not_mistaken_for_plain_text(goal):
    assert not TaskPolicy("auto", goal, complex_request(goal)).text_only


def test_local_app_and_explicit_web():
    assert match_windows_command("打开抖音").verb == "open_app"
    assert match_windows_command("打开抖音网页版").verb == "open_url"
    assert not match_windows_command("打开抖音搜索视频")


def test_lookup_and_submission_are_separate():
    click, enter = parse_action_line("click 3 4"), parse_action_line("press enter")
    for cmd in (click, enter):
        assert not commit_risk(cmd, "搜索支付方式", False)
        assert commit_risk(cmd, "搜索支付方式然后确认支付", True)
        assert commit_risk(cmd, "删除文件", False)
        assert draft_blocked(cmd, True)
    assert commit_risk(parse_action_line("hotkey ctrl+s"), "搜索支付方式", True)


def test_authorization_guard_checks_content_target_and_pause(monkeypatch):
    async def run():
        monkeypatch.setattr(runtime, "edit_focus", lambda: (20, 30))
        before = ScreenFrame(b"mock", 100, 100, ts=1)
        after = ScreenFrame(b"mock", 100, 100, ts=2)
        rt = NS(plan=Plan("发送消息给小李"), _latest_frame=after, _pause_generation=0, _resume_event=asyncio.Event(),
                _cancel_event=asyncio.Event(), _capture_post_action_frame=AsyncMock(return_value=(after, True)))
        rt._resume_event.set()
        rt.plan.confirm, rt.plan.show = AsyncMock(return_value=True), AsyncMock()
        checks = []
        command = parse_action_line("click 200 120")
        assert await runtime.SkyDiveRuntime._confirm_dispatch(
            rt, command, "发送消息给小李", "发送消息", before, checks=checks)
        with bind_dispatch(checks[0]):
            await asyncio.to_thread(check_dispatch)
            command.args["x"] = 300
            with pytest.raises(RuntimeError, match="dispatch_target_changed"):
                await asyncio.to_thread(check_dispatch)
            command.args["x"] = 200
            rt._latest_frame = ScreenFrame(b'mock', 100, 100, seq=1, ts=3)
            check_dispatch()
            rt._latest_frame = ScreenFrame(b'different recipient', 100, 100, seq=2, ts=4)
            with pytest.raises(RuntimeError, match='dispatch_target_changed'):
                await asyncio.to_thread(check_dispatch)
            rt._latest_frame = after
            rt._pause_generation += 1
            with pytest.raises(RuntimeError):
                check_dispatch()
        check_dispatch()

    asyncio.run(run())
