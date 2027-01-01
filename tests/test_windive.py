"""Offline regressions for the Windows request, permission and upgrade paths."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.actions.local_windows import match_windows_command
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.observation import commit_risk
from skydive_agent.agent.planner import Plan
from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM


@pytest.mark.parametrize("partial", [True, False])
def test_keepalive_cannot_hold_task_open(partial):
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if partial:
                yield b'data: {"choices":[{"delta":{"content":"say "}}]}\n\n'
            while True:
                yield b': ping\n\n'
                await asyncio.sleep(.005)

    async def run():
        handler = Mock(return_value=httpx.Response(200, stream=Stream()))
        cfg = LLMConfig(base_url="https://api.deepseek.com", dialect="deepseek", timeout_s=.1)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = UnifiedDualModeLLM(cfg, http_client=http)
            chunks = []
            with pytest.raises(TimeoutError):
                async for delta in llm.stream_fast_action([{"role": "user", "content": "test"}]):
                    chunks.append(delta)
            assert chunks == (["say "] if partial else [])
            assert handler.call_count == 1
            assert handler.return_value.is_closed

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("tool,query,automatic", [
    ("browser_view", "价格", True), ("playwright", "快照", True),
    ("playwright", "查找 价格", True), ("playwright", "点击 1:e2", False),
    ("playwright", "打开 https://example.com", False), ("hands", "滚动", False),
    ("workbook_check", "样本.xlsx|2", True), ("workbook_check", "本.xlsx", False),
    ("workbook_check", "../样本.xlsx", False), ("clipboard", "去重", False)
])
def test_read_scope_is_host_decided(tmp_path, monkeypatch, tool, query, automatic):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == tool))
    item = skills.discover(enabled_only=True)[0][0]
    plan = Plan("核验 样本.xlsx")
    runtime = SimpleNamespace(policy=SimpleNamespace(automatic=True))
    plan.confirm = AsyncMock(return_value=False)
    assert bool(asyncio.run(plan.authorize(runtime, item, query))) == automatic
    assert plan.confirm.await_count == int(not automatic)
    if automatic:
        skills.toggle(item)
        with pytest.raises(skills.SkillError):
            asyncio.run(plan.authorize(runtime, item, query))


def test_excluded_workbook_cannot_be_auto_approved(tmp_path, monkeypatch):
    from test_read_batch import setup_plan
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "workbook_check"))
    item = skills.discover(enabled_only=True)[0][0]
    plan, runtime = setup_plan(["A.xlsx", "C.xlsx"], "核验 A.xlsx，禁止读取 B.xlsx、C.xlsx")
    assert plan.automatic_read(runtime, item, "A.xlsx")
    assert not plan.automatic_read(runtime, item, "B.xlsx")
    assert not plan.automatic_read(runtime, item, "C.xlsx")
    run = AsyncMock()
    monkeypatch.setattr(skills, "run_skill", run)
    asyncio.run(plan.advance(runtime, allow_first_action=True))
    assert plan.denied
    run.assert_not_called()


def test_desktop_confirmation_boundary():
    request = "给小李发送消息"
    assert not commit_risk(parse_action_line("click 2 3"), request, False)
    assert commit_risk(parse_action_line("click 2 3"), request, True)
    assert commit_risk(parse_action_line("press enter"), request, False)
    assert not commit_risk(parse_action_line("press enter"), "搜索新闻", True)
    assert commit_risk(parse_action_line("hotkey ctrl+s"), "修改文档", True)
    assert commit_risk(parse_action_line("click 2 3"), "确认支付", False)
    assert not commit_risk(parse_action_line("click 2 3"), "在搜索框输入“支付方式”", False)
    assert commit_risk(parse_action_line("click 2 3"), "点击“支付”按钮", False)
    assert commit_risk(parse_action_line("press enter"), "把草稿发出去", True)
    assert commit_risk(parse_action_line("click 2 3"), "把草稿发出去", False)
    assert commit_risk(parse_action_line("click 2 3"), "搜索工具，然后选择“付款”", False)
    assert commit_risk(parse_action_line("click 2 3"), "把内容发到群里", True)


@pytest.mark.parametrize("allowed,changed,expected", [(False, False, False), (True, True, False), (True, False, True)])
def test_risky_action_bound_to_foreground(monkeypatch, allowed, changed, expected):
    from skydive_agent.agent import runtime
    from skydive_agent.types import ScreenFrame
    focus = Mock(side_effect=[(10, 20), (10, 21 if changed else 20)])
    monkeypatch.setattr(runtime, "edit_focus", focus)
    frame = ScreenFrame(b"unchanged", 80, 60, 1, ts=1.0)
    fresh = ScreenFrame(b"unchanged", 80, 60, 2, ts=2.0)
    rt = SimpleNamespace(plan=Plan("发送消息"), _latest_frame=fresh, _resume_event=asyncio.Event(), _cancel_event=asyncio.Event(),
                         _capture_post_action_frame=AsyncMock(return_value=(fresh, True)),
                         cfg=SimpleNamespace(agent=SimpleNamespace(coord_space="pixel")))
    rt._resume_event.set()
    rt.plan.confirm = AsyncMock(return_value=allowed)
    rt.plan.show = AsyncMock()
    result = asyncio.run(runtime.SkyDiveRuntime._confirm_dispatch(
        rt, parse_action_line("press enter"), "发送消息", "可能发送消息", frame))
    assert result == expected


def test_startup_acknowledgement_is_scoped(monkeypatch, tmp_path):
    from windows import miniskydive_win as app
    monkeypatch.setattr(app, "APP_ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    monkeypatch.setenv("WINDIVE_READY_ID", "../foreign")
    app._confirm_startup()
    assert not list((tmp_path / "runs").iterdir())
    monkeypatch.setenv("WINDIVE_READY_ID", "a" * 32)
    app._confirm_startup()
    assert (tmp_path / "runs" / ("client-ready-" + "a" * 32)).exists()


def test_exact_local_commands():
    assert match_windows_command("请向下翻一页").args["keys"] == ["pagedown"]
    assert match_windows_command("打开抖音网页版").args["text"] == "https://www.douyin.com"
    assert not match_windows_command("不要向下翻一页")
    assert not match_windows_command("向下翻一页，然后发消息")


@pytest.mark.parametrize("status,code", [
    (401, "model_auth"), (429, "rate_limit"), (503, "model_unavailable"),
    ("timeout", "timeout"), ("invalid", "planning"),
])
def test_planning_failure_never_starts_unplanned_desktop_work(tmp_path, monkeypatch, status, code):
    from test_adaptive_execution import Replay
    from test_task_recovery import session
    from skydive_agent.llm.client import FastActionHTTPError, LLMCallResult

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        model = Replay(['click 1 2', 'done "ok"'])
        model.initial_task = None
        if status == "invalid":
            model.reflect_low_thinking = AsyncMock(return_value=LLMCallResult("invalid"))
        else:
            error = TimeoutError() if status == "timeout" else FastActionHTTPError(status)
            model.reflect_low_thinking = AsyncMock(side_effect=error)
        app = await session(tmp_path, model)
        app.emit = AsyncMock()
        rt = app.runtime
        try:
            await app._start_task("对比两家报价并汇总差价", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert not rt.executor.executed and not model.prompts
            assert model.reflect_low_thinking.await_count == (2 if status == "invalid" else 1)
            if status == "invalid":
                assert result["status"] == "paused"
            else:
                assert result["status"] == "error" and result["error"]
                assert any(c.args == ("error",) and c.kwargs["code"] == code for c in app.emit.await_args_list)
            assert app._active_task_id is None
        finally:
            await rt.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("status,code", [(200, ""), (401,"model_auth"), (402,"model_balance"),
                                          (404,"model_config"), (503,"model_unavailable")])
def test_chat_request_and_terminal_error(tmp_path, monkeypatch, status, code):
    from test_task_recovery import Fake, session
    from skydive_agent.llm.client import FastActionHTTPError
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Model(Fake):
        async def stream_fast_action(self, messages):
            self.prompts.append(messages)
            if status != 200:
                raise FastActionHTTPError(status)
            yield 'say "你好"\ndone\n'

    async def run():
        model = Model()
        s = await session(tmp_path, model)
        s.emit = AsyncMock()
        rt = s.runtime
        rt._fresh_frame_provider = AsyncMock()
        try:
            await s._start_task("你好", source="text")
            result = await asyncio.wait_for(rt._active_task, 3)
            assert result["status"] == ("error" if code else "completed")
            rt._fresh_frame_provider.assert_not_called()
            assert len(model.prompts) == 1
            system, user = model.prompts[0]
            assert len(system["content"]) < 300
            assert user == {"role": "user", "content": "你好"}
            if code:
                assert any(c.args == ("error",) and c.kwargs["code"] == code for c in s.emit.await_args_list)
                assert s._active_task_id is None
        finally:
            await rt.aclose()

    asyncio.run(run())


def test_update_does_not_close_client_on_staging_error_or_new_work():
    from windows.miniskydive_win import MiniSkydiveWindowsClient
    client = object.__new__(MiniSkydiveWindowsClient)
    client.panel = Mock(downloaded=("app", "digest"))
    client.stop_flag = SimpleNamespace(is_set=lambda: False)
    client.root = Mock()
    client._request_owned_backend_shutdown = Mock()
    client._finish_update(client.panel.downloaded, 0, "s", None, "解压失败")
    client._request_owned_backend_shutdown.assert_not_called()
    child = Mock()
    client.panel.chat.active = True
    client._finish_update(client.panel.downloaded, 0, "s", child, "")
    child.stdin.close.assert_called_once()
    client._request_owned_backend_shutdown.assert_not_called()
    client.root.after.assert_called_once()
