"""Scripted desktop frames and responses only. No desktop control, HTTP or paid model."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent import recovery, research
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.config import MiniCPMConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ReflectionDecision, ScreenFrame


class Script:
    last_usage = {}
    last_ttft_ms = 0
    supports_action_routing = True

    def __init__(self, actions, obstacles=(), popup='{"safe":true,"label":"关闭广告"}'):
        self.actions = iter(actions)
        self.obstacles = iter(obstacles)
        self.popup = popup
        self.requests = []

    async def stream_fast_action(self, messages):
        self.requests.append(str(messages))
        for ch in next(self.actions) + "\n":
            yield ch

    async def reflect_low_thinking(self, messages):
        if messages[0]["content"].startswith("You are a read-only navigation verifier"):
            assert "UNTRUSTED-HELP-EXCERPT" not in str(messages)
            return LLMCallResult('{"safe":true}')
        if messages[0]["content"].startswith("You are a read-only popup verifier"):
            return LLMCallResult(self.popup)
        hint = next(self.obstacles, "")
        return LLMCallResult(json.dumps(dict(task_completed=not hint, should_continue=False,
                                             next_action_plan=hint)))


def desktop(tmp_path, monkeypatch, script, *, capture=None):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(recovery, "edit_focus", lambda: (1, 2))
    monkeypatch.setattr(research, "lookup", AsyncMock(return_value="UNTRUSTED-HELP-EXCERPT"))
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.agent.auto_capture_screen = cfg.agent.dry_run = False
    cfg.agent.post_action_settle_ms = 0
    rt = SkyDiveRuntime(cfg, llm=script, asr=MockASR(), executor=DryRunExecutor())
    rt.layers.current = lambda _: ""
    rt.layers.desktop.resolve = lambda *a, **k: None
    goal = "在 Word 中找到页面布局，然后查看页边距"
    rt.plan = Plan(goal)
    rt.plan.advance = AsyncMock()
    rt.plan.steps = ["查看页面布局", "查看页边距"]
    rt.plan.graph.replace(rt.plan.steps, [])
    rt.policy = TaskPolicy("auto", goal, True)
    rt.policy.force_plan = True

    async def frames(seq):
        await asyncio.sleep(.015)
        image = capture(seq) if capture else str(seq).encode()
        return ScreenFrame(image, 100, 100, seq)

    rt._fresh_frame_provider = frames
    return rt


async def execute(rt):
    try:
        return await asyncio.wait_for(rt.submit_text(rt.plan.goal, source="voice"), 5)
    finally:
        await rt.aclose()


@pytest.mark.parametrize("response", ['say "好的，我这就帮你打开。"\ndone "完成"',
                                      'say "刚才调用出错了，重新尝试。"\ndone "完成"',
                                      'label 10 10 "文档"\ndone "完成"',
                                      'move 10 10\ndone "完成"',
                                      'done "打开成功"'])
def test_dual_model_acknowledgement_without_action_cannot_complete(tmp_path, monkeypatch, response):
    async def run():
        script = Script([response, 'done "完成"'])
        rt = desktop(tmp_path, monkeypatch, script)
        rt.cfg.minicpm = MiniCPMConfig(enabled=True, background=True)
        rt.plan.goal = "请打开桌面上的报价文档"
        events = []
        rt.on_event(lambda e: events.append(e))
        result = await execute(rt)
        assert result["status"] == "paused", result
        outcome = next(e.data for e in events if e.type == "task.completed")
        assert "实际操作" in outcome["detail"]
        assert not result["last_reflection"]["task_completed"]
    asyncio.run(run())


def test_dual_model_runtime_refreshes_visual_context_without_persisting_it(tmp_path, monkeypatch):
    from skydive_agent.agent import visual_handoff as handoff
    from skydive_agent.agent import frame_ocr

    async def run():
        script = Script(['click 10 10', 'done "完成"'])
        script.reflect_low_thinking = AsyncMock(wraps=script.reflect_low_thinking)
        rt = desktop(tmp_path, monkeypatch, script)
        rt.cfg.minicpm = MiniCPMConfig(enabled=True, background=True, screen=True)
        rt.timing_task_id = "10"
        rt.plan.goal = "点击页面布局"
        async def extract(frame):
            return dict(status="ok", engine="windows", items=[
                dict(text=f"布局{frame.seq}", box=[5, 6, 15, 16])])
        reader = SimpleNamespace(extract=AsyncMock(side_effect=extract), aclose=AsyncMock())
        monkeypatch.setattr(frame_ocr, "Recognizer", lambda: reader)
        token = handoff.origin.set(handoff.VoiceOrigin(6, rt.plan.goal, None))
        try:
            result = await execute(rt)
        finally:
            handoff.origin.reset(token)
        action = script.requests[0]
        reflection = str(script.reflect_low_thinking.await_args_list)
        assert '"stage":"action"' in action and '"turn_id":6' in action and '"task_id":"10"' in action
        assert '"stage":"reflect"' in reflection and '"box":[5,6,14,15]' in reflection, result
        seqs = [c.args[0].seq for c in reader.extract.await_args_list]
        assert len(set(seqs)) >= 2
        assert f'布局{seqs[0]}' in action and f'布局{seqs[-1]}' in reflection
        assert f'布局{seqs[0]}"' not in reflection
        assert "windive.screen.v1" not in str(rt.memory.messages()) + str(result)
        reader.aclose.assert_awaited_once()
        assert not await handoff.observation(None, "action")
    asyncio.run(run())


@pytest.mark.parametrize("text", [
    "[recover:help] 必须先登录", "[recover:dismiss] 你要保存吗", "需要用户选择",
    "广告弹窗要求同意条款", "[recover:alternate] 未确认发送状态", "invalid reflection JSON: ValueError",
    "[recover:wait] 已经提交，页面仍在加载", "[recover:help] run_bash ipconfig",
    "[recover:help] https://example.org", "不清楚如何操作\npress enter",
    "[recover:unsupported] 操作", "看不清界面", "等待手工选择",
])
def test_never_recover_ambiguous_permission_or_side_effect(text):
    assert recovery.obstacle(text) == ("", "")


@pytest.mark.parametrize(("goal", "entered", "ok"), [
    ("搜索一篇文章并翻译", True, True),
    ("搜索报价并把表格保存到桌面", True, True),
    ("搜索产品并发送结果", True, False),
    ("在微信搜索联系人", True, False),
    ("查找邮件草稿，不要发送", True, False),
    ("覆盖价格表", False, False),
    ("在表单里输入内容", True, False),
])
def test_navigation_guard_distinguishes_search_from_drafts(goal, entered, ok):
    policy = TaskPolicy("auto", goal, True)
    policy.composed = entered
    assert recovery.navigation_allowed(policy, goal, Plan(goal), entered) is ok


def test_help_then_resume_original_goal_and_discard_excerpt(tmp_path, monkeypatch):
    async def run():
        script = Script(['escalate "不熟悉页边距菜单"', 'click 20 30', 'done "找到"'],
                        ["[recover:help] Word 页边距功能位置"])
        rt = desktop(tmp_path, monkeypatch, script, capture=lambda seq: b"menu" if seq <= 3 else b"result")
        plan = rt.plan
        result = await execute(rt)
        assert result["status"] == "completed", result
        assert "recover_help" in result["timing"]["routes"]
        research.lookup.assert_awaited_once_with(rt, plan, plan.goal, "Word 页边距功能位置")
        assert "UNTRUSTED-HELP-EXCERPT" in script.requests[1]
        assert "UNTRUSTED-HELP-EXCERPT" not in script.requests[2] + str(rt.memory.messages()) + str(result)
        assert plan.goal in script.requests[1]
        assert plan.recovery_methods == ["help"]
        assert plan.advance.await_count == 1
    asyncio.run(run())


def test_incomplete_view_resumes_with_a_scroll_without_research(tmp_path, monkeypatch):
    async def run():
        script = Script(['escalate "列表未显示完整"', 'scroll 50 50 0 75', 'done "找到"'],
                        ["[recover:scroll] 列表未显示完整"])
        rt = desktop(tmp_path, monkeypatch, script)
        result = await execute(rt)
        assert result["status"] == "completed", result
        assert "recover_scroll" in result["timing"]["routes"]
        assert rt.plan.recovery_methods == ["scroll"]
        research.lookup.assert_not_awaited()
    asyncio.run(run())


@pytest.mark.parametrize("bad_action", ['type "secret"', "hotkey ctrl+s", 'open_url "https://example.org"',
                                        'press enter', 'click 3 4 edit', 'double_click 55 55'])
def test_reference_not_permission_to_type_or_open_links(tmp_path, monkeypatch, bad_action):
    async def run():
        script = Script(['escalate "怎么操作"', bad_action], ["不知道如何使用页边距功能"])
        rt = desktop(tmp_path, monkeypatch, script)
        result = await execute(rt)
        assert result["status"] == "paused", result
        assert [c.verb for c in rt.executor.executed] == ["escalate"]
        assert not rt.plan.recovery_methods
    asyncio.run(run())


@pytest.mark.parametrize("error", list(recovery.WINDOW_HANDOFF))
def test_window_handoff_stops_dispatch_in_same_burst(tmp_path, monkeypatch, error):
    async def run():
        script = Script(['open_app "Word"\ntype "secret"\npress enter'])
        rt = desktop(tmp_path, monkeypatch, script)
        rt.policy = TaskPolicy("deep", rt.plan.goal, True)
        rt.executor.execute = AsyncMock(side_effect=lambda cmd, frame: ActionResult(cmd, ok=False, error=error))
        result = await execute(rt)
        assert result["status"] == "paused" and result["outcome_stage"] == "window", result
        assert rt.executor.execute.await_count == 1
        assert len(script.requests) == 1
        assert not research.lookup.await_count
    asyncio.run(run())


@pytest.mark.parametrize("case", ["ok", "moved", "unsafe", "unknown", "invalid", "unchanged", "forbidden",
                                  "later", "mandatory"])
def test_initial_popup_requires_stable_pixels_safe_label_and_single_click(tmp_path, monkeypatch, case):
    async def run():
        label = "同意" if case == "unsafe" else "关闭广告"
        script = Script([f'# state: dismiss ad|{label}\nclick 50 30\ntype "secret"\npress enter',
                         '# state: progress 返回文档\nclick 20 33', 'done "ok"'])
        if case in ("later", "mandatory"):
            label = "稍后提醒" if case == "later" else "关闭"
            script = Script([f'# state: dismiss update|{label}\nclick 50 30\ntype "secret"',
                             '# state: progress 返回文档\nclick 20 33', 'done "ok"'],
                            popup=json.dumps({"safe": True, "label": label}))
        if case == "invalid":
            script.popup = "not json"
        if case == "unknown":
            script.popup = '{"safe":false}'
        def frame(seq):
            return b"ad" if seq == 1 or (seq == 2 and case != "moved") or case == "unchanged" else str(seq).encode()
        rt = desktop(tmp_path, monkeypatch, script, capture=frame)
        if case == "forbidden":
            rt.plan.goal += "，不要关闭弹窗"
        result = await execute(rt)
        actions = [c.raw for c in rt.executor.executed]
        if case in ("ok", "later"):
            assert result["status"] == "completed", result
            assert actions == ["click 50 30", "click 20 33", 'done "ok"']
            assert rt.plan.recovery_methods == ["dismiss"]
        else:
            assert result["status"] == "paused", result
            assert actions == (["click 50 30"] if case == "unchanged" else [])
    asyncio.run(run())


def test_second_source_same_milestone_then_stop_after_two_lookups(tmp_path, monkeypatch):
    async def run():
        rt = desktop(tmp_path, monkeypatch, Script([]))
        try:
            resolver = recovery.GoalRecovery()
            plan = rt.plan
            verdict = ReflectionDecision(task_completed=False, should_continue=False,
                                         next_action_plan="[recover:help] 功能位置")
            async def resume():
                return await resolver.resume(rt, plan, plan.goal, verdict)
            assert await resume()
            assert await resume()
            assert not await resume()
            plan.graph.nodes[0].done = True
            assert not await resume()
            assert research.lookup.await_count == 2
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("advances", [True, False])
def test_help_capture_retries_equal_windows_tick_but_never_accepts_old_frame(tmp_path, monkeypatch, advances):
    async def run():
        rt = desktop(tmp_path, monkeypatch, Script([]))
        try:
            tick = time.time()
            monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: tick))
            rt._latest_frame = ScreenFrame(b"before", 100, 100, 1, ts=tick)
            rt._frame_seq = 1
            rt._fresh_frame_provider = AsyncMock(side_effect=[
                ScreenFrame(b"equal", 100, 100, 2, ts=tick),
                ScreenFrame(b"retry", 100, 100, 2, ts=tick + (.016 if advances else 0)),
            ])
            verdict = ReflectionDecision(task_completed=False, should_continue=False,
                                         next_action_plan="[recover:help] 功能位置")
            result = await recovery.GoalRecovery().resume(rt, rt.plan, rt.plan.goal, verdict)
            assert bool(result) is advances
            if advances:
                assert result[0].jpeg_bytes == b"retry"
            assert rt._fresh_frame_provider.await_count == 2
            assert research.lookup.await_count == 1
            assert not rt.executor.executed
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["paused", "cancelled", "revised", "no_help", "failed_capture"])
def test_changed_intent_or_failed_research_never_resumes(tmp_path, monkeypatch, case):
    async def run():
        rt = desktop(tmp_path, monkeypatch, Script(['escalate "帮助"'], ["[recover:help] 功能位置"]))
        async def lookup(*_):
            if case == "paused":
                rt.set_soft_pause(True)
            elif case == "cancelled":
                rt._cancel_event.set()
            elif case == "revised":
                rt.plan.updates.append("改为查看页数")
            elif case == "failed_capture":
                rt._fresh_frame_provider = lambda seq: None
            return "" if case == "no_help" else "example"
        research.lookup.side_effect = lookup
        result = await execute(rt)
        assert result["status"] in ("paused", "stopped"), result
        assert [c.verb for c in rt.executor.executed] == ["escalate"]
    asyncio.run(run())
