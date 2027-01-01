"""Scripted desktop frames and responses only. No desktop control, HTTP or paid model."""
import asyncio
import io
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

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


@pytest.mark.parametrize('change', ['none', 'disable', 'edit', 'delete', 'reply', 'target'])
def test_local_help_rechecked_after_capture(tmp_path, monkeypatch, change):
    from skydive_agent import agent_skills, windows_skills

    async def run():
        lookup = research.lookup
        script = Script(['escalate "help"', 'click 20 30', 'done "ok"'],
                        ['[recover:help] Word feature location'])
        rt = desktop(tmp_path, monkeypatch, script, capture=lambda seq: b'menu' if seq <= 3 else b'result')
        monkeypatch.setattr(research, 'lookup', lookup)
        monkeypatch.setattr(research, '_search', AsyncMock(side_effect=AssertionError('no network')))
        path = windows_skills.home() / 'skills' / 'layout' / 'SKILL.md'
        path.parent.mkdir(parents=True)
        path.write_text('---\nname: layout\ndescription: test\nmetadata:\n  windows-apps: "Word"\n---\nLOCAL-MARGIN', 'utf8')
        item, = agent_skills.discover()[0]
        windows_skills.toggle(item)
        item, = agent_skills.discover(enabled_only=True)[0]
        def disable():
            windows_skills.toggle(item)
            assert item.key not in windows_skills.approvals()

        stream = script.stream_fast_action
        async def reply(messages):
            if change == 'reply' and 'LOCAL-MARGIN' in str(messages):
                disable()
            async for delta in stream(messages):
                yield delta
        script.stream_fast_action = reply
        original = rt._capture_post_action_frame
        seen = []

        async def capture(label, **kwargs):
            if label == 'recovery_target' and change == 'target':
                disable()
            if label == 'recovery':
                seen.append(label)
                if change == 'disable':
                    disable()
                elif change == 'edit':
                    path.write_text(path.read_text('utf8') + ' changed', 'utf8')
                elif change == 'delete':
                    path.unlink()
            return await original(label, **kwargs)

        rt._capture_post_action_frame = capture
        result = await execute(rt)
        assert seen == ['recovery'], result.get('error')
        assert 'LOCAL-MARGIN' not in str(rt.memory.messages()) + str(result)
        if change == 'none':
            assert 'LOCAL-MARGIN' in script.requests[1]
            assert result['status'] == 'completed'
        elif change in ('reply', 'target'):
            assert item.key not in windows_skills.approvals()
            assert 'LOCAL-MARGIN' in script.requests[1]
            assert len(script.requests) == 2 and result['status'] == 'paused'
            assert not any(cmd.verb == 'click' for cmd in rt.executor.executed)
        else:
            assert not any('LOCAL-MARGIN' in request for request in script.requests[1:])
            assert len(script.requests) == 1 and result['status'] == 'paused'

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


@pytest.mark.parametrize('case', ['immediate', 'late', 'stalled', 'revoked', 'changed_during_refresh'])
def test_scroll_recovery_receiver(tmp_path, monkeypatch, case, record_property):
    async def run():
        page = 0
        reads = 0
        scrolls = 0
        images = []
        for shade in (240, 80):
            buffer = io.BytesIO()
            Image.new('L', (100, 100), shade).save(buffer, 'PNG')
            images.append(buffer.getvalue())

        def capture(seq):
            nonlocal reads, page
            if scrolls:
                reads += 1
                if case == 'immediate' or (case == 'late' and reads >= 2):
                    page = scrolls
                if case == 'changed_during_refresh' and reads == 2:
                    rt.plan.updates.append('改为查看上一页')
                    return images[1]
            return images[min(page, 1)]

        script = Script(['escalate "列表未显示完整"', 'scroll 50 50 0 75', 'done "找到"'],
                        ['[recover:scroll] 列表未显示完整'])
        rt = desktop(tmp_path, monkeypatch, script, capture=capture)
        dispatch = rt.executor.execute
        async def receive(cmd, frame):
            nonlocal scrolls
            if cmd.verb == 'scroll':
                scrolls += 1
            return await dispatch(cmd, frame)
        rt.executor.execute = receive
        def revoke(event):
            if case == 'revoked' and event.type == 'action.emit' and event.data['verb'] == 'scroll':
                rt.plan.uncertain_effect = True
        rt.on_event(revoke)
        started = time.perf_counter()
        result = await execute(rt)
        elapsed = round(1000 * (time.perf_counter() - started), 1)
        for key, value in dict(page=page, reads=reads, scrolls=scrolls, elapsed_ms=elapsed,
                               status=result['status'], model_calls=len(script.requests)).items():
            record_property(key, value)
        assert scrolls == (0 if case == 'revoked' else 1)
        if case == 'changed_during_refresh':
            assert reads == 2 and len(script.requests) == 2
        assert page == int(case in ('immediate', 'late'))
        assert result['status'] == ('completed' if page == 1 else 'paused')
    asyncio.run(run())


@pytest.mark.parametrize('case', ['unknown', 'recheck', 'inflight', 'replacement'])
def test_late_effect_during_recovery_lookup(tmp_path, monkeypatch, case):
    async def run():
        rt = desktop(tmp_path, monkeypatch, Script([]))
        resolver = recovery.GoalRecovery()
        shelf = rt.shelf
        async def lookup(*_):
            if case == 'unknown':
                rt.plan.uncertain_effect = True
            elif case == 'recheck':
                rt.plan.pending_recheck = True
            elif case == 'inflight':
                rt.shelf = SimpleNamespace(current={'inflight': 'pending'})
            else:
                rt.plan = Plan('replacement')
            return 'stale help'
        research.lookup.side_effect = lookup
        rt._capture_post_action_frame = AsyncMock(return_value=(ScreenFrame(b'a', 100, 100, 2), True))
        try:
            verdict = ReflectionDecision(task_completed=False, should_continue=False,
                                         next_action_plan='[recover:help] feature location')
            assert not await resolver.resume(rt, rt.plan, rt.plan.goal, verdict)
            rt._capture_post_action_frame.assert_not_awaited()
            assert not resolver.pending and resolver.take_reference() == ('', ())
        finally:
            rt.shelf = shelf
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize('case', ['amended', 'verify', 'capture', 'dispatch', 'stale_seq', 'timeout',
                                  'replaced', 'redirected', 'resized', 'same_pixels'])
def test_popup_recovery_retains_authority_until_dispatch(tmp_path, monkeypatch, case):
    async def run():
        script = Script(['# state: dismiss ad|关闭广告\nclick 50 30', 'done "ok"'])
        rt = desktop(tmp_path, monkeypatch, script, capture=lambda seq: b'ad' if seq <= 2 else b'result')
        if case == 'amended':
            rt.plan.updates.append('不要关闭弹窗')
        async def verify(*_):
            if case == 'verify':
                rt.plan.uncertain_effect = True
            if case == 'timeout':
                await asyncio.sleep(.1)
            return True
        if case == 'timeout':
            monkeypatch.setattr(recovery, 'RECOVERY_SECONDS', .03, raising=False)
        rt.reflector.verify_recovery_target = AsyncMock(side_effect=verify)
        capture = rt._capture_post_action_frame
        async def observe(reason, **kwargs):
            frame, ok = await capture(reason, **kwargs)
            if reason == 'recovery_target':
                if case == 'capture':
                    rt.plan.pending_recheck = True
                if case == 'stale_seq':
                    frame = ScreenFrame(b'ad', 100, 100, 1, ts=frame.ts)
            return frame, ok
        rt._capture_post_action_frame = observe
        def on_event(event):
            if case == 'dispatch' and event.type == 'action.emit':
                rt.plan.updates.append('不要关闭弹窗')
            if event.type == 'action.emit' and event.data.get('verb') == 'click':
                if case == 'redirected':
                    event.data['args']['x'] = 75
                if case in ('replaced', 'resized', 'same_pixels'):
                    rt._store_captured_frame(ScreenFrame(b'pay' if case == 'replaced' else b'ad',
                                                         120 if case == 'resized' else 100, 100), 'refresh')
        rt.on_event(on_event)
        result = await execute(rt)
        if case == 'same_pixels':
            assert [c.args for c in rt.executor.executed if c.verb == 'click'] == [{'x': 50, 'y': 30}]
            return
        assert not rt.executor.executed
        assert result['status'] == 'paused', result
        if case == 'amended':
            rt.reflector.verify_recovery_target.assert_not_awaited()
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
