"""Offline end-to-end replays for routing, verification and safety boundaries."""
import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.observation import target_changed
from skydive_agent.agent.planner import Plan
from skydive_agent.config import load_config
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame
from test_task_recovery import Fake, session


def frame(seq, rect=None):
    im = Image.new("RGB", (384, 216), "white")
    if rect:
        ImageDraw.Draw(im).rectangle(rect, fill="black")
    stream = io.BytesIO()
    im.save(stream, "PNG")
    return ScreenFrame(stream.getvalue(), *im.size, seq, ts=100+seq)


def test_observation_ignores_unrelated_animation_and_old_frames():
    cmd = parse_action_line("click 100 90")
    assert not target_changed(frame(1), frame(2, (301, 5, 358, 40)), cmd, "pixel")
    assert not target_changed(frame(2), frame(1, (80, 70, 120, 103)), cmd, "pixel")
    assert target_changed(frame(1), frame(2, (80, 70, 120, 103)), cmd, "pixel")
    drag = parse_action_line("drag 100 90 300 160")
    assert target_changed(frame(1), frame(2, (80, 70, 120, 103)), drag, "pixel")
    assert target_changed(frame(1), frame(2, (285, 145, 315, 175)), drag, "pixel")


def test_shipped_template_and_strict_override(tmp_path):
    p = tmp_path / "config.toml"
    template = (Path(__file__).parents[1] / "config.toml").read_text("utf8")
    p.write_text(template, encoding="utf8")
    assert load_config(p).agent.reflect_mode == "adaptive"
    old = "\n".join('reflect_mode = "always"  # "always" (verify EVERY real user task with slow model) | "smart"'
                    if s.startswith("reflect_mode =") else s for s in template.splitlines())
    p.write_text(old, encoding="utf8")
    assert load_config(p).agent.reflect_mode == "adaptive"
    p.write_text(old + "\n# customized", encoding="utf8")
    assert load_config(p).agent.reflect_mode == "always"


@pytest.mark.parametrize("already_waited", [False, True])
def test_only_post_dispatch_time_counts_toward_ui_settle(tmp_path, monkeypatch, already_waited):
    import time
    from dataclasses import replace

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        app = await session(tmp_path, Replay(['open_app "Example"', 'done "ok"']), synthetic_navigation=True)
        rt = app.runtime
        rt.cfg.agent.post_action_settle_ms = 180
        record = rt.executor.execute
        async def dispatch(cmd, frame):
            result = await record(cmd, frame)
            # Identical total elapsed time, but it may all precede the dispatch.
            return replace(result, elapsed_ms=500, settle_started=time.monotonic() - .2 if already_waited else None)
        rt.executor.execute = dispatch
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 300, 150, seq)
        rt._fresh_frame_provider = AsyncMock(side_effect=capture)
        try:
            await app._start_task("打开当前选项", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert result["status"] == "completed"
            assert ("settle" in result["timing"]["phases"]) != already_waited
            assert rt._fresh_frame_provider.await_count == 2
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["remote", "loopback", "dedup", "missing_progress", "sensitive"])
def test_navigation_sends_fewer_images_only_with_progress(tmp_path, monkeypatch, case):
    from skydive_agent.config import LLMConfig
    from test_task_recovery import session

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    requests = []

    class Navigation(Fake):
        supports_action_routing = True
        cfg = LLMConfig(base_url="http://127.0.0.1:8000" if case == "loopback" else "https://model.invalid")
        _dedup_enabled = case == "dedup"

        async def stream_fast_action(self, messages):
            i = len(requests)
            requests.append(str(messages).count("data:image/"))
            state = "" if case == "missing_progress" else f"# state: progress visible field {i}\n"
            yield (state + f"click {10+i*5} 20\n" if i < 3 else 'done "ok"\n')

    async def run():
        app = await session(tmp_path, Navigation(), synthetic_navigation=True)
        rt = app.runtime
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 300, 150, seq)
        rt._fresh_frame_provider = capture
        try:
            await app._start_task("找到保存按钮" if case == "sensitive" else "找到目标选项", source="text")
            await asyncio.wait_for(rt._active_task, 5)
            assert requests[:3] == [1, 2, 3]
            if case != "missing_progress":
                assert requests == [1, 2, 3, 3 if case == "remote" else 4]
                assert str(rt.memory.messages()).count("data:image/") == 4
            else:
                assert requests == [1, 2, 3]  # Stalled progress still escalates.
        finally:
            await rt.aclose()
    asyncio.run(run())


class Replay(Fake):
    supports_action_routing = True

    def __init__(self, actions):
        super().__init__()
        self.actions = iter(actions)
        self.initial_task = AsyncMock(side_effect=AssertionError("unexpected planner"))

    async def stream_fast_action(self, messages):
        self.prompts.append(str(messages[-1]))
        yield next(self.actions) + "\n"


async def replay(root, goal, model, *, review="default"):
    s = await session(root, model)
    s.emit = AsyncMock()
    rt = s.runtime
    rt.cfg.agent.reflect_mode = "adaptive"
    rt.cfg.agent.post_action_settle_ms = 0
    rt.defer_review = Mock(return_value=True)
    async def capture(seq):
        await asyncio.sleep(.01)
        return ScreenFrame(str(seq).encode(), 20, 20, seq)
    rt._fresh_frame_provider = AsyncMock(side_effect=capture)
    try:
        await s.handle_json(json.dumps({"type":"task.mode", "data":{"review_mode":review}}))
        await s._start_task(goal, source="text")
        result = await asyncio.wait_for(rt._active_task, 6)
        assert result["status"] != "error", result
        return rt, result
    finally:
        await rt.aclose()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))


@pytest.mark.parametrize("failure", ["pointer_moved", "partial_input", "input_unverified"])
def test_user_takeover_or_partial_input_pauses_without_replay(tmp_path, monkeypatch, failure):
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.types import ActionResult

    async def interrupted(self, cmd, frame):
        self.executed.append(cmd)
        return ActionResult(cmd, ok=False, error=failure)

    monkeypatch.setattr(DryRunExecutor, "execute", interrupted)
    model = Replay(['click 4 7\ntype "draft"\npress enter'])
    rt, result = asyncio.run(replay(tmp_path, "点击输入框", model))
    assert result["status"] == "paused"
    assert failure in result["timing"]["routes"]
    assert [c.raw for c in rt.executor.executed] == ["click 4 7"]
    assert len(model.prompts) == 1

    async def restart():
        app = await session(tmp_path, Replay([]))
        try:
            saved, = app.runtime.shelf.available()
            assert bool(saved["inflight"]) == (failure != "pointer_moved")
            if failure != "pointer_moved":
                await app._route_final_voice("恢复任务一")
                assert app.runtime.is_idle and not app.runtime.executor.executed
        finally:
            await app.runtime.aclose()
    asyncio.run(restart())


@pytest.mark.parametrize("review,count,status", [
    ("default", 1, "executed"), ("always", 2, "completed"), ("smart", 1, "executed")
])
def test_single_scroll_cost_and_strict_override(tmp_path, review, count, status):
    model = Replay(["scroll 10 10 0 120", 'done "ok"'])
    rt, result = asyncio.run(replay(tmp_path, "向下滚动一点", model, review=review))
    timing = result["timing"]
    assert result["status"] == status
    assert timing["level"] == "L1" and "routing" in timing["phases"]
    assert timing["phases"]["action_model"]["count"] == count
    assert ("reflection" in timing["phases"]) == (review == "always")
    assert rt.defer_review.called == (status == "executed")


def test_question_does_not_capture_or_act(tmp_path):
    rt, result = asyncio.run(replay(tmp_path, "什么是 Excel", Replay(['say "电子表格"\ndone "ok"'])))
    rt._fresh_frame_provider.assert_not_called()
    assert result["status"] == "completed"
    assert "reflection" not in result["timing"]["phases"]
    assert result["timing"]["first_action_ms"] is None
    assert 0 <= result["timing"]["first_response_ms"] <= result["timing"]["elapsed_ms"]


@pytest.mark.parametrize("action", ["press enter", "hotkey ctrl+enter", "click 3 5"])
def test_draft_restrictions_override_model(tmp_path, action):
    rt, result = asyncio.run(replay(tmp_path, "输入“我到了”，不要发送", Replay(['type "我到了"', action])))
    assert result["status"] == "paused"
    assert [c.verb for c in rt.executor.executed] == ["type"]
    rt.defer_review.assert_not_called()


@pytest.mark.parametrize("edit", [["hotkey ctrl+v"], ['type "我到了"', 'hotkey ctrl+a']])
def test_draft_guard_survives_paste_and_reselection(tmp_path, edit):
    rt, result = asyncio.run(replay(tmp_path, "填写内容，不要发送", Replay([*edit, 'click 5 5'])))
    assert result["status"] == "paused"
    assert all(c.verb != "click" for c in rt.executor.executed)


@pytest.mark.parametrize("actions", [["click 3 5", 'done "ok"'], ['say "已回复"\ndone "ok"']])
def test_sensitive_action_requires_foreground_evidence(tmp_path, actions):
    rt, result = asyncio.run(replay(tmp_path, "给微信小陈回复下午见", Replay(actions)))
    assert result["timing"]["phases"]["reflection"]["count"] == 1
    rt.defer_review.assert_not_called()


@pytest.mark.parametrize("case", ["send", "deny", "draft", "personal", "semantic", "unknown", "focus"])
def test_navigation_and_submission_boundaries(tmp_path, monkeypatch, case):
    import test_adaptive_execution as replay_module
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent import runtime

    original_session = session
    execute = DryRunExecutor.execute
    confirm = AsyncMock(return_value=case == "send")
    focus = (10, 20)

    async def with_client(*args, **kwargs):
        s = await original_session(*args, **kwargs)
        s.client_capabilities = set(s.client_capabilities) | {"desktop_consent_v1"}
        s.runtime._confirm_dispatch = confirm
        return s

    async def guarded(self, cmd, frame, *, edit_guard=None):
        if cmd.raw in ("click 3 5", "click 6 8"):
            assert edit_guard and edit_guard()
        return await execute(self, cmd, frame)

    def inspect(cmd, frame, space, *, after, selection):
        if case == "unknown":
            return None
        if cmd.raw == "click 3 5" and selection == "小陈":
            return focus, None
        if cmd.raw == "click 6 8":
            return focus, ("empty",)

    monkeypatch.setattr(replay_module, "session", with_client)
    monkeypatch.setattr(DryRunExecutor, "can_short_edit", lambda self: True, raising=False)
    monkeypatch.setattr(DryRunExecutor, "execute", guarded)
    monkeypatch.setattr(runtime, "inspect_edit", inspect)
    monkeypatch.setattr(runtime, "edit_focus", lambda: (10, 21) if case == "focus" else focus)
    goal = {"draft": "打开微信，查找小陈的聊天框，输入“我到了”，不要发送",
            "personal": "打开微信，找到小陈，在输入框写好“我到了”，我自己发。",
            "semantic": "找小陈，写好“我到了”，剩下的交给我"}.get(case, "给小陈发送“我到了”")
    actions = ['click 1 1', '# state: progress 搜索框获焦\ntype "小陈"',
               '# state: progress 列表显示小陈\nclick 3 5',
               '# state: progress 小陈聊天窗口\nclick 6 8',
               '# state: progress 聊天输入框获焦\ntype "我到了"',
               '# state: progress 草稿已填写\npress enter', 'done "ok"']
    if case == "semantic":
        actions[0] = "# intent: draft\n" + actions[0]
    rt, result = asyncio.run(replay(tmp_path, goal, Replay(actions)))
    dispatched = [c.raw for c in rt.executor.executed]
    prompts = [c.args[0].raw for c in confirm.await_args_list]
    if case in ("unknown", "focus"):
        assert prompts == ["click 3 5"] and dispatched == ["click 1 1", 'type "小陈"']
    else:
        assert dispatched[:5] == ["click 1 1", 'type "小陈"', "click 3 5", "click 6 8", 'type "我到了"']
        assert prompts == (["press enter"] if case in ("send", "deny") else [])
    assert ("press enter" in dispatched) == (case == "send")
    assert result["status"] == ("completed" if case == "send" else "paused")


def test_append_is_focus_bound_and_cannot_submit(tmp_path, monkeypatch):
    from skydive_agent.actions.executor import DryRunExecutor
    execute = DryRunExecutor.execute

    async def guarded(self, command, frame, *, edit_guard=None):
        if command.verb == "type":
            assert edit_guard and edit_guard()
        return await execute(self, command, frame)

    monkeypatch.setattr(DryRunExecutor, "can_short_edit", lambda self: True, raising=False)
    monkeypatch.setattr(DryRunExecutor, "execute", guarded)
    monkeypatch.setattr("skydive_agent.agent.runtime.inspect_edit", lambda *a, **kw: ((20, 21), (20, 42)))
    monkeypatch.setattr("skydive_agent.agent.runtime.edit_focus", lambda **kw: (20, 21))
    model = Replay(['hotkey ctrl+end\ntype "甲"\npress enter', 'done "ok"'])
    rt, result = asyncio.run(replay(tmp_path, "在文末追加甲", model))
    assert [c.verb for c in rt.executor.executed] == ["hotkey", "type", "done"]
    assert "short_edit" in result["timing"]["routes"]


def test_known_dependencies_go_direct_to_plan_then_one_audit(tmp_path):
    model = Replay(["click 3 5", 'done "ok"'])
    model.initial_task = AsyncMock(return_value=(
        dict(visible=False, artifact=None, acceptance=["读取报价", "比较价格"]),
        ["读取报价", "比较价格"]))
    _, result = asyncio.run(replay(tmp_path, "对比两家报价", model))
    model.initial_task.assert_awaited_once()
    t = result["timing"]
    assert t["level"] == "L3" and "escalate" not in t["routes"]
    assert result["status"] == "completed"
    assert "reflection" not in t["phases"]
    assert t["phases"]["delivery_review"]["count"] == 1
    assert t["delivery"] == {"attempts": 1, "passed": True, "receipt": False}
    assert t["efforts"]["high"] and t["efforts"]["low"]


def test_review_requests_only_missing_and_terminal_evidence():
    plan = Plan("收集资料并整理报告")
    plan.contract = {"acceptance": ["收集", "汇总"], "visible": False}
    plan._set_steps(["收集", "汇总"], [[], [1]], [[1], [2]])
    plan.record_observations(["已取得三份报价", ""])
    audit = AsyncMock(return_value=LLMCallResult(json.dumps(dict(
        observations=["汇总表已展示"], missing="", blocked=False))))
    rt = SimpleNamespace(llm=SimpleNamespace(reflect_low_thinking=audit), _emit=AsyncMock())
    assert asyncio.run(plan.review(rt, "evidence", None, "")) == ("", False)
    assert "step numbers: [2]" in str(audit.call_args)
    assert plan.graph.prefix == 2
