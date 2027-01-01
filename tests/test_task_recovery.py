import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.planner import Plan, complex_request
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.tasks import TaskShelf, WEEK
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame


@pytest.mark.parametrize("goal,mode,plan", [
    ("查三家酒店，按价格排序，做成表格", "deep", True),
    ("打开浏览器查天气，把结果发给我", "deep", True),
    ("打开记事本", "speed", False),
    ("什么是 Excel？", "speed", False),
    ("解释一下什么是数据分析", "speed", False),
    ("读取上次的报告", "standard", False),
])
def test_route(goal, mode, plan):
    p = TaskPolicy("auto", goal, complex_request(goal))
    assert p.key == mode and p.plan == plan


def test_expiry_and_privacy(tmp_path):
    path = tmp_path/"jobs.sqlite3"
    s = TaskShelf(path)
    job = s.make("测试", "deep")
    p = Plan("测试")
    p.facts = ["结果A", "密码 123456"]
    p.checks = {"A.xlsx": {"文件摘要": "abcdef98765432ab", "问题": ["98765432"]},
                "B.xlsx": {"文件摘要": "密码 98765432"}}
    p.pending = ("777", object())
    s.snapshot(p, None)
    s.before("保存文件")
    s.close()
    s = TaskShelf(path)
    row, = s.available()
    assert row["id"] == job["id"] and row["inflight"] == "保存文件"
    assert row["checks"]["A.xlsx"] == {"文件摘要": "abcdef98765432ab", "问题": ["[敏感内容已省略]"]}
    assert row["checks"]["B.xlsx"]["文件摘要"] == "[敏感内容已省略]"
    assert "123456" not in str(row) and "pending" not in row and "结果A" in str(row)
    s.db.execute("UPDATE jobs SET stamp=?", (time.time()-WEEK-1,))
    assert not s.available()
    s.close()


def test_clear_saved_snapshot_ignores_live_and_later_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr("skydive_agent.agent.tasks.time.time", lambda: 12345678.)
    path = tmp_path / "shared.db"
    shelf = TaskShelf(path)
    other = TaskShelf(path)
    try:
        for i in range(4):
            shelf.make(f"任务 {i}", "auto")
            shelf.finish(False, "暂存")
        versions = {}
        job, revised, *unchanged = shelf.available(versions=versions)
        other.claim(revised)
        other.before("保存修改")
        other.finish(False, "已更新")
        other.claim(job)
        shelf.make("新任务", "auto")
        shelf.finish(False, "暂存")
        current = shelf.make("执行中", "auto")
        waiting = shelf.make("排队中", "auto", queued=True)
        assert shelf.clear_saved(versions) == len(unchanged)
        assert shelf.clear_saved(versions) == 0
        assert {j["goal"] for j in shelf.available()} == {revised["goal"], "新任务"}
        assert shelf.current is current and list(shelf.queue) == [waiting]
        assert other.current is job
    finally:
        other.close()
        shelf.close()
    reopened = TaskShelf(path)
    try:
        assert {j["goal"] for j in reopened.available()} == {
            job["goal"], revised["goal"], "新任务", "执行中", "排队中"}
    finally:
        reopened.close()


def test_expanding_budget(monkeypatch):
    async def run():
        from skydive_agent import windows_skills as skills
        item = next(s for s in skills.discover()[0] if s.manifest.id == "ocr")
        from dataclasses import replace
        monkeypatch.setattr(skills, "discover", lambda **_: ([replace(item, enabled=True)], []))
        calls = []
        async def tool(match, llm, confirmed):
            calls.append(match[1])
            return "data " + match[1], []
        monkeypatch.setattr(skills, "run_skill", tool)

        async def reflect(messages):
            return LLMCallResult(json.dumps(dict(steps=["读取","验证"],completed=0,
                                                tool=int(len(calls)<65),query=str(len(calls)))))
        rt = NS(llm=NS(reflect_low_thinking=reflect), _resume_event=asyncio.Event(),
                policy=TaskPolicy("autonomous","读取",True), _emit=AsyncMock())
        rt._resume_event.set()
        p = Plan("读取")
        await p.advance(rt)
        assert p.calls == 65 and not p.denied and rt.policy.tool_limit > 60
        calls.clear()
        monkeypatch.setattr(skills, "run_skill", AsyncMock(return_value=("same", [])))
        p = Plan("读取")
        rt.llm.reflect_low_thinking = AsyncMock(side_effect=[
            LLMCallResult(json.dumps(dict(steps=["读"], completed=0, tool=1, query=str(n)))) for n in range(9)])
        await p.advance(rt)
        assert p.denied and p.calls == 4
    asyncio.run(run())


class Fake:
    last_usage = {}
    last_ttft_ms = 0

    def __init__(self):
        self.waiting = asyncio.Event()
        self.allow = asyncio.Event()
        self.prompts = []

    async def reflect_low_thinking(self, messages):
        if messages[0]["content"].startswith("Audit the desktop"):
            return LLMCallResult(json.dumps(dict(observations=["三家均在预算内", "表格已按价格排序"],
                                                 missing="", blocked=False)))
        if messages[0]["content"].startswith("Plan a desktop"):
            self.prompts.append(str(messages))
            return LLMCallResult('{"steps":["查酒店","排序"],"completed":0,"facts":["已有A酒店"]}')
        return LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}')

    async def stream_fast_action(self, messages):
        self.waiting.set()
        await self.allow.wait()
        yield 'say "ok"\ndone "ok"\n'


async def session(tmp_path, model, *, idle_review=False, synthetic_navigation=False):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.device_target = "windows"
    cfg.agent.auto_capture_screen = False
    if synthetic_navigation:
        # Scripted views change on capture. There is no live GUI animation or
        # cross-session state to wait for in these navigation tests.
        cfg.agent.post_action_settle_ms = 0
        cfg.context.persistent_desktop_memory = False
    base = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=DryRunExecutor())
    ws = AsyncMock()
    ws.client, ws.headers = NS(host="127.0.0.1"), {}
    s = SkydiveAppSession(ws, base)
    s.runtime.executor = DryRunExecutor()
    s.runtime._frame_provider = None
    s.runtime._fresh_frame_provider = lambda seq: ScreenFrame(b"synthetic", 1280, 720, seq)
    capabilities = ["windows_skills_v1", "task_plan_v1", "task_shelf_v1"]
    if idle_review:
        capabilities.append("idle_review_v1")
    await s.handle_json(json.dumps({"type":"session.create", "data":{
        "mode":"drive","capabilities":capabilities}}))
    return s


@pytest.mark.parametrize("goal,expected_scans", [
    ("点击保存按钮", 0),
    ("打开微信，点击小陈的聊天框，发送消息说下午见", 0),
    ("在网页上点击搜索按钮，然后查看结果", 0),
    ("使用 Windows 控件点击保存按钮", 1),
])
def test_mouse_routing_with_controls_enabled(tmp_path, monkeypatch, goal, expected_scans):
    from skydive_agent import windows_skills as skills
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    for item in skills.discover()[0]:
        if item.manifest.id in ("uia", "browser_view"):
            skills.toggle(item)
    read = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(skills, "run_skill", read)

    class Mouse(Fake):
        clicked = False

        async def stream_fast_action(self, messages):
            if self.clicked:
                yield 'done "test"\n'
                return
            if expected_scans:
                assert "改用视觉定位" in str(messages[-1])
                assert "image_url" in str(messages[-1])
            self.clicked = True
            yield 'click 5 6\n'

    async def run():
        model = Mouse()
        s = await session(tmp_path, model)
        assert s._match_skill("查看控件")
        try:
            await s._start_task(goal, source="text")
            result = await asyncio.wait_for(s.runtime._active_task, 5)
            assert result["status"] == "completed", result.get("error")
            assert result["steps"][0]["actions"][0]["verb"] == "click"
            assert read.await_count == expected_scans
            if goal == "点击保存按钮":
                assert not model.prompts
            events = [json.loads(call.args[0]) for call in s.ws.send_text.await_args_list]
            assert not any(event["data"].get("permission") for event in events if event["type"] == "task.plan")
        finally:
            await s.runtime.aclose()
    asyncio.run(run())


def test_reconnect_requires_permission(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA",str(tmp_path))
    async def run():
        model = Fake()
        s = await session(tmp_path,model)
        await s._start_task("查三家酒店，按价格排序，做成表格",source="text")
        await asyncio.wait_for(model.waiting.wait(),4)
        rt = s.runtime
        rt.plan.supplement("预算500")
        rt.shelf.snapshot(rt.plan, rt.policy)
        rt.shelf.before("保存")
        await rt.aclose()
        model = Fake()
        s = await session(tmp_path,model)
        assert len(s.saved_tasks) == 1 and not model.prompts and s.runtime.is_idle
        await s._route_final_voice("恢复任务一")
        assert s.runtime.is_idle
        model.allow.set()
        await s._route_final_voice("已核对，恢复任务一")
        result = await asyncio.wait_for(s.runtime._active_task,5)
        assert result["status"] == "completed"
        assert "预算500" in model.prompts[0] and "已有A酒店" in model.prompts[0]
        assert not s.runtime.shelf.available()
        await s.runtime.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("commands,allowed", [
    (["click 1 2", "click 3 4", 'type "草稿"'], True),
    (["hotkey ctrl+a", 'type "替换"'], True),
    (["scroll 1 2 0 10"], True),
    (["press enter", 'type "草稿"'], False),
    (["hotkey ctrl+s", "scroll 1 2 0 10"], False),
    (['type "草稿"', "click 3 4"], False),
    (["click 1 2 right", "drag 1 2 3 4"], False),
])
def test_idle_review_checks_entire_burst(commands, allowed):
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.agent.policy import can_review_at_idle

    results = [NS(command=parse_action_line(line)) for line in [*commands, 'done "待核实"']]
    assert can_review_at_idle(results) is allowed


@pytest.mark.parametrize("case,command", [
    ("default", 'type "draft"'), ("always", 'type "draft"'), ("legacy", 'type "draft"'),
    ("unchanged", 'type "draft"'), ("submit", "press enter"), ("button", "click 5 6"),
    ("shortcut", "hotkey ctrl+enter"), ("unspecified", 'type "draft"'),
])
def test_idle_review_boundary(tmp_path, monkeypatch, case, command):
    from pathlib import Path
    from skydive_agent.config import load_config

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        model = Fake()
        model.verify_outcome = AsyncMock(return_value=LLMCallResult('{"confirmed":false,"observation":""}'))
        marker = 'done "ok"\n' if case == "unspecified" else 'done "待核实"\n'

        async def action(messages):
            model.prompts.append(str(messages[-1]))
            if len(model.prompts) == 1:
                yield command + "\n"
            yield marker

        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(b"same" if case == "unchanged" else str(seq).encode(), 20, 20, seq)

        model.stream_fast_action = action
        s = await session(tmp_path, model, idle_review=case != "legacy")
        s.REVIEW_DELAY = .02
        s.emit = AsyncMock()
        rt = s.runtime
        rt._fresh_frame_provider = capture
        default = load_config(Path(__file__).resolve().parents[1] / "config.toml").agent.reflect_mode
        assert default == "adaptive"
        assert AppConfig().agent.reflect_mode == "smart"
        rt.cfg.agent.reflect_mode = "always" if case == "always" else default
        try:
            await s._start_task("操作当前窗口", source="text")
            tid = s._active_task_id
            result = await asyncio.wait_for(rt._active_task, 4)
            assert result["timing"]["review"] == ("always" if case == "always" else "smart")
            assert ("Provisional end marker enabled" in model.prompts[0]) == (case not in ("legacy", "always"))
            if case == "default":
                assert result["status"] == "executed" and len(model.prompts) == 1
                assert "reflection" not in result["timing"]["phases"]
                await asyncio.wait_for(s._review_worker, 2)
                assert s._tasks[tid]["outcome"] == "unverified"
                model.verify_outcome.assert_awaited_once()
            else:
                assert result["timing"]["phases"]["reflection"]["count"] == 1
                assert not s._reviews and s._review_worker is None
                model.verify_outcome.assert_not_awaited()
            assert [c.raw for c in rt.executor.executed if c.verb != "done"] == [command]
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("case,command", [
    ("changed_focus", 'type "old draft"'),
    ("late_switch", "press enter"),
    ("late_switch", "click 20 25"),
    ("late_switch", "scroll 20 25 0 40"),
    ("late_switch", "drag 20 25 65 70"),
])
def test_keyboard_focus_boundary(tmp_path, monkeypatch, case, command):
    from types import SimpleNamespace
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    live = {"window": "App #1", "size": [1920, 1080]}
    monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: live)

    async def run():
        model = Fake()
        s = await session(tmp_path, model, synthetic_navigation=True)
        s.emit = AsyncMock()
        rt = s.runtime
        dispatch = AsyncMock(wraps=rt.executor.execute)
        rt.executor = SimpleNamespace(execute=dispatch)

        async def capture(seq):
            frame = ScreenFrame(str(seq).encode(), 100, 100, seq)
            rt.layers.see(frame, live.copy())
            return frame

        async def actions(messages):
            model.prompts.append(str(messages[-1]))
            if len(model.prompts) > 1:
                yield 'done "ok"\n'
                return
            if case == "changed_focus":
                live["window"] = "Other #2"
            yield command + "\n"

        async def switch(event):
            # Change windows only after the initial target check, before input dispatch.
            if case == "late_switch" and event.type == "action.emit" and event.data["raw"] == command:
                live["window"] = "Other #2"

        rt.on_event(switch)
        rt._fresh_frame_provider = capture
        model.stream_fast_action = actions
        try:
            await s._start_task("在当前输入框里编辑文字", source="voice")
            result = await asyncio.wait_for(rt._active_task, 5)
            routes = result["timing"]["routes"]
            assert live["window"] == "Other #2"
            assert [c.args[0].raw for c in dispatch.await_args_list if c.args[0].verb != "done"] == []
            if case == "changed_focus":
                assert "target_recheck" in routes
            else:
                assert result["status"] == "paused"
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("source", ["text", "voice"])
def test_idle_review_yields_to_next_turn(tmp_path, monkeypatch, source):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Quick(Fake):
        turn = 0

        async def stream_fast_action(self, messages):
            self.turn += 1
            yield 'drag 5 6 8 9\n' if self.turn % 2 else 'done "待核实"\n'

    async def run():
        model = Quick()
        started, cancelled = asyncio.Event(), asyncio.Event()
        async def review(messages):
            if not started.is_set():
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return LLMCallResult('{"confirmed":true,"observation":"窗口居中"}')
        model.verify_outcome = AsyncMock(side_effect=review)
        s = await session(tmp_path, model, idle_review=True)
        s.REVIEW_DELAY = .03
        s.emit = AsyncMock()
        rt = s.runtime
        async def capture(seq):
            await asyncio.sleep(.02)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        rt.revise_voice_task = AsyncMock(wraps=rt.revise_voice_task)
        rt.reflector.evaluate = AsyncMock(wraps=rt.reflector.evaluate)
        rt.executor.execute = AsyncMock(wraps=rt.executor.execute)
        try:
            await s._start_task("把浏览器移动到桌面中央", source="voice")
            first = s._active_task_id
            assert (await rt._active_task)["status"] == "executed"
            assert rt.is_idle and not s._active_task_id
            model.verify_outcome.assert_not_awaited()
            await asyncio.wait_for(started.wait(), 2)
            if source == "voice":
                await s._route_final_voice("把微信窗口移到右边", between_tasks=True)
            else:
                await s.handle_json(json.dumps({"type":"input.text.append", "data":{"text":"把微信窗口移到右边"}}))
            second = s._active_task_id
            assert second and second != first
            assert (await rt._active_task)["status"] == "executed"
            await asyncio.wait_for(cancelled.wait(), 1)
            await asyncio.wait_for(s._review_worker, 3)
            rt.revise_voice_task.assert_not_awaited()
            rt.reflector.evaluate.assert_not_awaited()
            assert rt.executor.execute.await_count == 4
            assert [c.kwargs["task_id"] for c in s.emit.await_args_list
                    if c.args[0] == "task.review"] == [first, second]
            assert "微信" not in str(model.verify_outcome.await_args_list[1])
            assert not s._reviews and not rt.shelf.available()
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_voice_progress_and_new_request_keep_the_active_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        model = Fake()
        model.interpret_interruption = AsyncMock(side_effect=["progress", "new", "pause", "progress", "cancel"])
        s = await session(tmp_path, model)
        s.emit = AsyncMock()
        rt = s.runtime
        try:
            goal = "查三家酒店，按价格排序，做成表格"
            await s._start_task(goal, source="voice")
            await asyncio.wait_for(model.waiting.wait(), 4)
            worker, tid, plan = rt._active_task, s._active_task_id, rt.plan
            plan.steps, plan.completed = ["找酒店", "排序"], 1
            plan.results.append({"result": "untrusted content"})
            await s._route_final_voice("到哪一步了呀")
            assert rt._resume_event.is_set()
            assert any("1/2" in c.kwargs.get("text", "") and "排序" in c.kwargs["text"]
                       for c in s.emit.await_args_list if c.args[0] == "say")
            assert model.interpret_interruption.await_args.args[0] == [goal, "到哪一步了呀"]
            assert not rt.shelf.queue
            await s._route_final_voice("帮我查一下明天的天气")
            assert [q["goal"] for q in rt.shelf.queue] == ["帮我查一下明天的天气"]
            assert rt._resume_event.is_set()
            await s._route_final_voice("我先看一下，暂时别动")
            await s._route_final_voice("还剩几步")
            assert rt._voice_paused and not rt._resume_event.is_set()
            assert worker is rt._active_task and not worker.done() and tid == s._active_task_id
            assert plan is rt.plan and not plan.updates
            assert not any(c.args[0] == "task.voice_update" for c in s.emit.await_args_list)
            await s._route_final_voice("这个任务整个都不要了")
            assert rt.is_idle and worker.cancelled()
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_voice_interruption_reuses_contract_and_keeps_draft_restriction(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        model = Fake()
        model.interpret_task = AsyncMock(side_effect=AssertionError("unexpected second interpretation"))
        model.interpret_interruption = AsyncMock(return_value=dict(
            single_gui=True, visible=False, submission="draft", artifact=None, acceptance=["输入乙，不发送"]))
        s = await session(tmp_path, model)
        rt = s.runtime
        try:
            await s._start_task("输入甲", source="voice")
            await asyncio.wait_for(model.waiting.wait(), 4)
            model.waiting.clear()
            tid = s._active_task_id
            await s._route_final_voice("改成乙，先别发")
            await asyncio.wait_for(model.waiting.wait(), 4)
            assert tid == s._active_task_id and rt.plan.updates == ["改成乙，先别发"]
            assert rt.plan.active_goal == "输入乙，不发送" and rt.policy.forbid_submit
            model.interpret_task.assert_not_awaited()
            model.interpret_interruption.assert_awaited_once()
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_voice_progress_cannot_release_next_utterance_or_delay_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        started, release, second = asyncio.Event(), asyncio.Event(), asyncio.Event()
        model = Fake()

        async def route(turns, verifier):
            if turns[-1] == "进度如何":
                started.set()
                await release.wait()
                return "progress"
            second.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return "new"  # Simulate an uncooperative provider's late reply.

        model.interpret_interruption = route
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.asr.transcribe = AsyncMock(side_effect=[
            NS(text=t, elapsed_ms=10) for t in ("进度如何", "我改个地方", "停止")])
        try:
            await s._start_task("输入甲", source="voice")
            await asyncio.wait_for(model.waiting.wait(), 4)
            s._spawn_asr_job(b"1")
            await asyncio.wait_for(started.wait(), 2)
            s._utterance_gen += 1
            s._spawn_asr_job(b"2")
            release.set()
            await asyncio.wait_for(second.wait(), 2)
            assert not rt._resume_event.is_set()
            s._utterance_gen += 1
            s._spawn_asr_job(b"3")
            await asyncio.wait_for(asyncio.gather(*s._asr_tasks, return_exceptions=True), 2)
            assert rt.is_idle and not rt.shelf.queue and not rt.shelf.available()
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("stale", [True, False])
def test_voice_route_timeout_or_late_cancel_cannot_dispatch(tmp_path, monkeypatch, stale):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        model = Fake()
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(turns, verifier):
            started.set()
            await release.wait()
            if not stale:
                raise TimeoutError
            return "cancel"

        model.interpret_interruption = delayed
        s = await session(tmp_path, model)
        rt = s.runtime
        try:
            await s._start_task("输入甲", source="voice")
            await asyncio.wait_for(model.waiting.wait(), 4)
            pending = asyncio.create_task(s._route_final_voice("这一步先等等"))
            await asyncio.wait_for(started.wait(), 2)
            assert not rt._resume_event.is_set()
            if stale:
                await s._route_final_voice("停止")
                await s._start_task("输入乙", source="voice")
            worker = rt._active_task
            release.set()
            await pending
            assert worker is rt._active_task and not worker.done() and not rt.shelf.queue
            assert rt._resume_event.is_set() == stale
            assert rt._voice_paused != stale
        finally:
            release.set()
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("planned", [True, False])
def test_voice_corrections_while_acting_keep_one_goal(tmp_path, monkeypatch, planned):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Change(Fake):
        async def interpret_task(self, turns, verifier):
            return dict(single_gui=True, visible=False, artifact=None,
                        acceptance=["在编辑器输入" + turns[-1][-1]])

        async def stream_fast_action(self, messages):
            self.prompts.append(str(messages))
            if len(self.prompts) < 3:
                self.waiting.set()
                await self.allow.wait()
                yield 'press enter\n'
            elif len(self.prompts) == 3:
                yield 'type "丙"\n'
            else:
                yield 'done "ok"\n'

    async def run():
        model = Change()
        s = await session(tmp_path, model)
        rt = s.runtime
        s.emit = AsyncMock()
        rt.executor.execute = AsyncMock(wraps=rt.executor.execute)
        try:
            await s._start_task("打开编辑器然后输入甲" if planned else "输入甲", source="voice")
            tid = s._active_task_id
            await asyncio.wait_for(model.waiting.wait(), 4)
            assert bool(rt.plan) == planned
            for change in ("改成乙", "不对，改成丙"):
                model.waiting.clear()
                await s._route_final_voice(change)
                assert s._active_task_id == tid and not rt.shelf.queue
                if change.endswith("乙"):
                    await asyncio.wait_for(model.waiting.wait(), 4)
            plan = rt.plan
            await rt._active_task
            assert plan.steps == ["在编辑器输入丙"] and plan.compact
            assert "在编辑器输入丙" in model.prompts[2]
            assert "输入甲" not in model.prompts[2] and "改成乙" not in model.prompts[2]
            assert [c.args[0].verb for c in rt.executor.execute.await_args_list] == ["type", "done"]
        finally:
            await rt.aclose()
    asyncio.run(asyncio.wait_for(run(), 12))


@pytest.mark.parametrize("cancel", [False, True])
def test_incomplete_correction_blocks_until_clarified_or_cancelled(tmp_path, monkeypatch, cancel):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        model = Fake()
        target = dict(visible=False, artifact=None, single_gui=True, acceptance=["输入原文"])
        last = dict(target, revision="cancel" if cancel else "proceed", acceptance=["输入新内容"])
        model.interpret_task = AsyncMock(side_effect=[
            target, dict(target, revision="clarify", acceptance=["要改成什么？"]), last])
        s = await session(tmp_path, model)
        s.emit = AsyncMock()
        rt = s.runtime
        question = asyncio.Event()
        rt.on_event(lambda e: question.set() if e.type == "assistant.reply" else None)
        rt.executor.execute = AsyncMock(wraps=rt.executor.execute)
        try:
            await s._start_task("打开编辑器然后输入原文", source="voice")
            tid = s._active_task_id
            await asyncio.wait_for(model.waiting.wait(), 4)
            await s._route_final_voice("不对，应该这样")
            await asyncio.wait_for(question.wait(), 4)
            assert s._active_task_id == tid
            rt.executor.execute.assert_not_awaited()
            await s._route_final_voice("不用输入了" if cancel else "换成新内容")
            model.allow.set()
            result = await asyncio.wait_for(rt._active_task, 4)
            assert not rt.shelf.available()
            if cancel:
                rt.executor.execute.assert_not_awaited()
                assert result["status"] == "stopped"
            else:
                assert result["goal"] == "输入新内容" and result["status"] == "completed"
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("recover", [False, True])
def test_unparsed_action_only_retries_format_once(tmp_path, monkeypatch, recover):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Malformed(Fake):
        async def stream_fast_action(self, messages):
            self.prompts.append(str(messages))
            yield 'done "ok"\n' if recover and len(self.prompts) == 2 else '<unrecognized/>'

    async def run():
        model = Malformed()
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.executor.execute = AsyncMock(wraps=rt.executor.execute)
        try:
            await s._start_task("窗口放到正中央", source="voice")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert result["status"] == ("completed" if recover else "paused")
            assert len(model.prompts) == 2 and "No valid action" in model.prompts[-1]
            assert rt.executor.execute.await_count == int(recover)
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("same_turn", [True, False])
def test_speech_pauses_last_done_without_merging_next_request(tmp_path, monkeypatch, same_turn):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    async def run():
        model = Fake()
        model.verify_outcome = AsyncMock()
        s = await session(tmp_path, model, idle_review=True)
        rt = s.runtime
        replies = iter(['drag 5 6 8 9\n', 'done "待核实"\n', 'say "回答"\ndone "结束"\n'])
        # Inject speech at the actual boundary between dispatch and done.
        # The model must finish its stream before a pointer command can land.
        execute = rt.executor.execute
        async def pause_after_drag(cmd, frame):
            result = await execute(cmd, frame)
            if same_turn and cmd.verb == "drag":
                rt.set_soft_pause(True)
            return result
        rt.executor.execute = pause_after_drag
        async def action(messages):
            reply = next(replies)
            if same_turn and reply.startswith("drag"):
                yield reply
                reply = next(replies)
            elif reply.startswith("done"):
                rt.set_soft_pause(True)
            yield reply
        async def capture(seq):
            await asyncio.sleep(.02)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        model.stream_fast_action = action
        rt._fresh_frame_provider = capture
        rt.revise_voice_task = AsyncMock(wraps=rt.revise_voice_task)
        try:
            await s._start_task("移动窗口到中央", source="voice")
            first = rt._active_task
            for _ in range(200):
                if rt.finishing:
                    break
                await asyncio.sleep(.01)
            assert rt.finishing and not rt._resume_event.is_set()
            await s._route_final_voice("现在几点了")
            # A queued request could consume this result. Verify before releasing the queue.
            assert (await asyncio.wait_for(first, 2))["status"] == "completed"
            for _ in range(200):
                if rt._active_task is not first and rt.is_idle:
                    break
                await asyncio.sleep(.01)
            assert [t["title"] for t in s._tasks.values()] == ["移动窗口到中央", "现在几点了"]
            rt.revise_voice_task.assert_not_awaited()
            s._interrupt_review(discard=True)
            assert not s._reviews
            model.verify_outcome.assert_not_awaited()
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_voice_at_final_review_queues_instead_of_revising(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    async def run():
        model = Fake()
        model.allow.set()
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.revise_voice_task = AsyncMock(wraps=rt.revise_voice_task)
        entered, release = asyncio.Event(), asyncio.Event()
        evaluate = rt.reflector.evaluate
        async def hold(**kwargs):
            entered.set()
            await release.wait()
            return await evaluate(**kwargs)
        rt.reflector.evaluate = hold
        try:
            await s._start_task("对比两家酒店", source="voice")
            first = rt._active_task
            await asyncio.wait_for(entered.wait(), 3)
            assert rt.finishing
            await s._route_final_voice("帮我看一下天气")
            rt.revise_voice_task.assert_not_awaited()
            assert rt.shelf.queue[0]["goal"] == "帮我看一下天气" and rt._active_task is first
            release.set()
            await asyncio.wait_for(first, 3)
            for _ in range(100):
                if rt._active_task is not first and rt.is_idle:
                    break
                await asyncio.sleep(.02)
            assert [t["title"] for t in s._tasks.values()] == ["对比两家酒店", "帮我看一下天气"]
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_clear_saved_protocol_atomic_and_replay_safe(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        s = await session(tmp_path, Fake())
        shelf = s.runtime.shelf
        async def clear(token):
            await s.handle_json(json.dumps({"type": "task.clear_saved", "data": {"token": token}}))
            return json.loads(s.ws.send_text.call_args.args[0])["data"]
        try:
            for goal in ("一", "二"):
                shelf.make(goal, "auto")
                shelf.finish(False, "暂存")
            await s.publish_tasks()
            token = s.clear_token
            assert token and len((await clear(None))["saved"]) == 2
            s.ws.headers = {"origin": "https://example.invalid"}
            await clear(token)
            assert len(shelf.available()) == 2
            s.ws.headers = {}
            shelf.db.execute("""CREATE TRIGGER blocked BEFORE DELETE ON jobs
                               WHEN (SELECT count(*) FROM jobs) = 1
                               BEGIN SELECT RAISE(ABORT, 'busy'); END""")
            failed = await clear(token)
            assert "失败" in failed["note"] and failed["clear_ack"] == token
            assert len(failed["saved"]) == len(shelf.available()) == 2
            shelf.db.execute("DROP TRIGGER blocked")
            waiting = shelf.make("排队", "auto", queued=True)
            result = await clear(token)
            assert "清除 2 项" in result["note"] and not result["clear_token"]
            assert result["queue"][0]["id"] == waiting["id"]
            assert not result["saved"] and not shelf.available()
            shelf.make("新要求", "auto")
            shelf.finish(False, "暂存")
            await s.publish_tasks()
            assert s.clear_token != token and (await clear(token))["saved"][0]["goal"] == "新要求"
            async def while_resuming(*args, **kwargs):
                # Simulate a second window clearing the same snapshot while
                # the first one awaits its initial screen capture.
                assert shelf.clear_saved(s.saved_versions) == 0
            s._start_task = while_resuming
            await s.resume_job(s.saved_tasks[0]["id"])
            assert len(shelf.available()) == 1
            assert not (await clear(s.clear_token))["saved"]
        finally:
            await s.runtime.aclose()
            await s.base_runtime.aclose()
    asyncio.run(run())


def test_serial_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA",str(tmp_path))
    async def run():
        model = Fake()
        s = await session(tmp_path,model)
        await s._start_task("对比两家酒店",source="text")
        await asyncio.wait_for(model.waiting.wait(),4)
        first = s.runtime._active_task
        await s._route_final_voice("排队，对比两家餐厅")
        assert len(s.runtime.shelf.queue) == 1 and s.runtime._active_task is first
        model.allow.set()
        await asyncio.wait_for(first,4)
        for _ in range(100):
            if s.runtime._active_task is not first and s.runtime.is_idle:
                break
            await asyncio.sleep(.02)
        assert len(model.prompts) == 2 and "餐厅" in model.prompts[1]
        assert not s.runtime.shelf.queue and not s.runtime.shelf.available()
        await s.runtime.aclose()
    asyncio.run(run())



def test_pause_cancel_and_restart_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    async def run():
        m = Fake()
        s = await session(tmp_path, m)
        await s._start_task("对比两家餐厅", source="text")
        await asyncio.wait_for(m.waiting.wait(), 4)
        await s._route_final_voice("加入队列，打开记事本")
        await s.handle_json(json.dumps({"type":"task.checkpoint","data":{"task_id":s._active_task_id}}))
        assert s.runtime.is_idle and len(s.saved_tasks) == 2
        assert not s.runtime.shelf.queue
        await s.runtime.aclose()
        m = Fake()
        s = await session(tmp_path, m)
        assert not m.prompts and s.runtime.is_idle
        job = next(j for j in s.saved_tasks if "餐厅" in j["goal"])
        await s.handle_json(json.dumps({"type":"task.resume","data":{"id":job["id"]}}))
        await asyncio.wait_for(m.waiting.wait(), 4)
        await s.handle_json('{"type":"computer.input.nack","data":{"scope":"user"}}')
        assert [j["goal"] for j in s.saved_tasks] == ["打开记事本"]
        await s.handle_json(json.dumps({"type":"task.discard","data":{"id":s.saved_tasks[0]["id"]}}))
        assert s.saved_tasks == []
        await s.runtime.aclose()
    asyncio.run(run())


def test_priority_rechecks_focus(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    class TwoSteps(Fake):
        calls = 0
        async def stream_fast_action(self, messages):
            self.calls += 1
            if self.calls == 1:
                self.waiting.set()
                await self.allow.wait()
                yield "click 1 1\n"
            else:
                assert "changed focus" in str(messages[-1])
                yield 'done "finished"\n'
    async def run():
        m = TwoSteps()
        s = await session(tmp_path, m)
        rt = s.runtime
        executed = []
        async def execute(cmd, frame):
            executed.append(cmd.verb)
            return await DryRunExecutor().execute(cmd, frame)
        rt.executor.execute = execute
        await s._start_task("整理报告", source="text")
        await asyncio.wait_for(m.waiting.wait(), 4)
        await s._route_final_voice("插队，打开记事本")
        m.allow.set()
        result = await asyncio.wait_for(rt._active_task, 5)
        assert result["status"] == "completed", result.get("error")
        assert executed == ["click", "open_app", "done"]
        assert not rt.shelf.queue
        await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("moving", [False, True])
def test_single_outcome_continues_while_making_progress(tmp_path, monkeypatch, moving):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Navigate(Fake):
        turns = 0

        async def initial_task(self, inputs, verifier):
            return dict(single_gui=True, visible=False, acceptance=inputs, artifact=None), inputs

        async def stream_fast_action(self, messages):
            self.turns += 1
            yield f"click {self.turns} 8\n" if self.turns <= 7 else 'done "ok"\n'

    async def run():
        model = Navigate()
        s = await session(tmp_path, model)
        s.emit = AsyncMock()
        rt = s.runtime
        rt.defer_review = lambda *args: True
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq if moving else 1).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开聊天窗口，然后找到小陈的聊天记录", source="voice")
            result = await asyncio.wait_for(rt._active_task, 6)
            timing = result["timing"]
            assert 0 < timing["first_action_ms"] <= timing["elapsed_ms"]
            assert timing["routes"][:3] == ["preflight", "interpret", "direct"]
            phases = timing["phases"]
            if moving:
                assert result["status"] == "completed"
                assert phases["action"]["count"] == 7 and phases["action_model"]["count"] == 8
                assert phases["reflection"]["count"] == 1 and "planner_model" not in phases
            else:
                assert phases["reflection"]["count"] == 1 and model.turns == 2
            events = [json.loads(line) for line in rt.history.events_path.read_text(encoding="utf8").splitlines()]
            trace, = [e for e in events if e["kind"] == "task_timing"]
            assert trace["task_id"] and trace["phases"] == phases and "小陈" not in str(trace)
            outcome, = [c.kwargs for c in s.emit.await_args_list if c.args[0] == "task.outcome"]
            assert outcome["task_id"] == trace["task_id"] and outcome["timing"]["phases"] == phases
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_model_can_request_milestones_before_first_action(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Dependent(Fake):
        async def initial_task(self, inputs, verifier):
            assert inputs == ["选个合适的"]
            return dict(visible=False, acceptance=inputs, artifact=None), ["比较", "发出结果"]

        async def stream_fast_action(self, messages):
            if not self.prompts:
                assert 'escalate "reason"' in str(messages)
                self.prompts.append("routed")
                yield 'escalate "存在多个依赖，需要比较"\npress enter\n'
            else:
                yield 'done "ok"\n'

    async def run():
        model = Dependent()
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.executor.execute = AsyncMock(wraps=rt.executor.execute)
        try:
            await s._start_task("选个合适的", source="voice")
            result = await asyncio.wait_for(rt._active_task, 5)
            trace = result["timing"]
            assert trace["routes"] == ["direct", "escalate", "interpret", "milestones"]
            assert trace["first_action_ms"] is None and trace["phases"]["reflection"]["count"] == 1
            assert [c.args[0].verb for c in rt.executor.execute.await_args_list] == ["escalate", "done"]
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("scenario,expected", [
    ("stable", ["hotkey", "type", "done"]),
    ("switched", ["hotkey", "done"]),
    ("speech", ["hotkey", "done"]),
    ("unknown", ["hotkey", "done"]),
    ("newline", ["hotkey", "done"]),
    ("click", ["click", "done"]),
    ("field", ["click", "type", "done"]),
    ("address", ["hotkey", "type", "done"]),
    ("different_control", ["click", "done"]),
    ("late_switch", ["click", "done"]),
    ("probe_error", ["click", "done"]),
    ("unavailable", ["click", "done"]),
    ("too_long", ["click", "done"]),
    ("tab", ["click", "done"]),
    ("slow", ["click", "done"]),
    ("expired", ["click", "done"]),
    ("stale_frame", ["click", "done"]),
    ("revoked", ["click", "done"]),
    ("visible", ["click", "done"]),
    ("remote", ["click", "done"]),
])
def test_first_action_and_short_edit_boundaries(tmp_path, monkeypatch, scenario, expected):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    focus = None if scenario == "unknown" else (10, 20)
    monkeypatch.setattr("skydive_agent.agent.runtime.edit_focus", lambda **_: focus)
    def probe(command, frame, space, *, after):
        if scenario == "probe_error":
            raise OSError("provider disconnected")
        if scenario == "slow" and after:
            time.sleep(.6)
        if not focus or scenario == "unavailable":
            return None
        return focus, (focus, 2 if after and scenario == "different_control" else 1)

    monkeypatch.setattr("skydive_agent.agent.runtime.inspect_edit", probe)

    class Edit(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected planner"))
        async def stream_fast_action(self, messages):
            self.prompts.append(str(messages))
            if len(self.prompts) == 1:
                if scenario in ("stable", "switched", "speech", "unknown", "newline"):
                    yield "hotkey ctrl+a\n"
                elif scenario == "address":
                    yield "hotkey ctrl+l\n"
                else:
                    yield "click 2 5\n" if scenario == "click" else "click 2 5 edit\n"
                value = {"newline": "a\nb", "tab": "a\tb", "too_long": "😀"*17}.get(scenario, "new")
                yield 'type "' + value.replace("\n", "\\n") + '"\n'
                yield 'press enter\nclick 1 2\n'
            else:
                yield 'done "ok"\n'

    async def run():
        model = Edit()
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.executor.can_short_edit = lambda: scenario != "remote" and not (scenario == "revoked" and rt.executor.executed)
        execute = rt.executor.execute

        async def guarded(cmd, frame, *, edit_guard=None):
            if cmd.verb == "type":
                assert edit_guard and edit_guard()
            return await execute(cmd, frame)

        rt.executor.execute = guarded
        async def after(event):
            nonlocal focus
            if scenario == "late_switch" and event.type == "action.emit" and event.data["verb"] == "type":
                focus = (11, 22)
            if scenario in ("expired", "stale_frame") and event.type == "action.result" and event.data["verb"] == "click":
                from unittest.mock import Mock
                clock = Mock(wraps=time)
                if scenario == "expired":
                    clock.monotonic.side_effect = lambda: time.monotonic() + 2
                else:
                    clock.time.side_effect = lambda: time.time() + 10
                monkeypatch.setattr("skydive_agent.agent.runtime.time", clock)
            if event.type == "action.result" and event.data["verb"] == "hotkey":
                if scenario == "switched":
                    focus = (10, 21)
                if scenario == "speech":
                    rt.set_soft_pause(True)
                    rt.set_soft_pause(False)
        rt.on_event(after)
        try:
            await s._start_task("输入新文本，全程可见" if scenario == "visible" else "打开编辑器然后替换文本", source="voice")
            result = await asyncio.wait_for(rt._active_task, 5)
            model.initial_task.assert_not_awaited()
            routes = result["timing"]["routes"]
            assert "direct" in routes and "planner_model" not in result["timing"]["phases"]
            assert ("short_edit" in routes) == ("type" in expected)
            assert ("Short edit enabled" in model.prompts[0]) == (scenario not in ("visible", "remote"))
            assert [cmd.verb for cmd in rt.executor.executed] == expected
            assert all(" edit" not in cmd.raw for cmd in rt.executor.executed)
            assert "press enter" not in model.prompts[-1]
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_cancelled_edit_cannot_revive_when_next_task_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr("skydive_agent.agent.runtime.edit_focus", lambda: (10, 20))
    monkeypatch.setattr("skydive_agent.agent.runtime.inspect_edit", lambda *a, **kw: ((10, 20), (10, 42)))

    async def run():
        model = Fake()
        async def action(messages):
            yield 'click 1 1 edit\ntype "old"\npress enter\n'
        model.stream_fast_action = action
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.executor.can_short_edit = lambda: True
        execute = rt.executor.execute
        queued = asyncio.Event()
        guards = []

        async def dispatch(cmd, frame, *, edit_guard=None):
            if edit_guard:
                assert edit_guard()
                guards.append(edit_guard)
                queued.set()
                await asyncio.Event().wait()
            return await execute(cmd, frame)

        rt.executor.execute = dispatch
        try:
            await s._start_task("在输入框填写内容", source="voice")
            await asyncio.wait_for(queued.wait(), 3)
            await rt.stop_current(reason="voice_revision")
            assert not rt._cancel_event.is_set() and not guards[0]()
            assert [cmd.verb for cmd in rt.executor.executed] == ["click"]
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("decision", ["clarify", "plan", "finish"])
def test_fused_decisions(tmp_path, monkeypatch, decision):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    class Route(Fake):
        supports_action_routing = True
        async def initial_task(self, turns, verifier):
            return dict(visible=False, artifact=None, acceptance=turns), ["比较", "整理"]
        async def stream_fast_action(self, messages):
            if self.prompts:
                yield 'done "ok"\n'
                return
            self.prompts.append(str(messages))
            yield {"clarify": 'ask "请指定目标"\npress enter\n', "plan": 'escalate "compare"\n',
                   "finish": 'drag 1 2 3 4\ndone "待核实"\npress enter\n'}[decision]

    async def run():
        s = await session(tmp_path, Route())
        s.emit = AsyncMock()
        rt = s.runtime
        rt.defer_review = lambda *args: True
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开窗口然后进行操作", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            trace = result["timing"]
            assert "press" not in [cmd.verb for cmd in rt.executor.executed]
            if decision == "clarify":
                assert trace["routes"][-1] == "clarify" and result["status"] == "paused"
                s.emit.assert_any_await("say", text="请指定目标")
            elif decision == "plan":
                assert trace["routes"][-3:] == ["escalate", "interpret", "milestones"]
                assert rt.policy.key == "deep" and rt.policy.steps == 2
            else:
                assert result["status"] == "executed" and trace["phases"]["action_model"]["count"] == 1
                assert "interpret" not in trace["phases"]
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("state", ["fresh", "old", "switch", "disabled"])
def test_voice_capture_overlaps_asr_and_never_reuses_stale_frame(tmp_path, monkeypatch, state):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    async def run():
        model = Fake()
        model.allow.set()
        s = await session(tmp_path, model)
        rt = s.runtime
        s.live_on = True
        rt.cfg.agent.windows_duplex_voice = True
        rt.cfg.agent.early_action_on_partial = state != "disabled"
        s._local_windows_capture = lambda: True
        window = "one"
        monkeypatch.setattr("skydive_agent.context.layers.desktop_snapshot", lambda: {"window": window})
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        def speculative(**kwargs):
            loop.call_soon_threadsafe(started.set)
            return ScreenFrame(b"preview", 4, 4, 1, ts=time.time() - (2 if state == "old" else 0))
        s._capture_local_target = speculative
        async def transcribe(*args):
            nonlocal window
            if state != "disabled":
                await asyncio.wait_for(started.wait(), 2)
                await asyncio.sleep(.03)
            if state == "switch":
                window = "two"
            assert rt._latest_frame is None
            return NS(text="请把窗口放到中间", elapsed_ms=40)
        rt.asr = NS(transcribe=transcribe)
        rt._fresh_frame_provider = AsyncMock(side_effect=lambda seq: ScreenFrame(b"foreground", 4, 4, seq))
        try:
            s._spawn_asr_job(b"synthetic")
            await asyncio.gather(*s._asr_tasks)
            result = await asyncio.wait_for(rt._active_task, 5)
            assert result["status"] == "completed"
            assert started.is_set() == (state != "disabled")
            assert ("capture_reuse" in result["timing"]["phases"]) == (state == "fresh")
            timing = result["timing"]
            assert timing["voice_to_response_ms"] >= timing["first_response_ms"]
            assert timing["phases"]["asr"]["ms"] == 40
            assert rt._fresh_frame_provider.await_count == int(state != "fresh")
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("action,terminal", [
    ("wait 1", "review"), ("press enter", "review"),
    ("click 2 3", "ask"), ("click 3 4", "escalate"),
])
def test_direct_boundaries_despite_motion(tmp_path, monkeypatch, action, terminal):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Moving(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected initial plan"))

        async def stream_fast_action(self, messages):
            self.prompts.append(str(messages[-1]))
            if len(self.prompts) == 1:
                yield action + "\n"
            elif len(self.prompts) == 2:
                yield (action if terminal == "review" else f'{terminal} "请确认目标"') + "\nclick 9 9\n"
            else:
                yield 'done "unexpected"\n'

    async def run():
        model = Moving()
        s = await session(tmp_path, model)
        rt = s.runtime
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开窗口然后提交已确认的内容", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert len(model.prompts) == 2
            sent = [cmd.raw for cmd in rt.executor.executed]
            assert "click 9 9" not in sent and sent.count("press enter") <= 1
            if terminal == "ask":
                assert result["status"] == "paused" and "reflection" not in result["timing"]["phases"]
            else:
                assert result["timing"]["phases"]["reflection"]["count"] == 1
                if action == "press enter":
                    assert sent[-1].startswith("escalate")
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("commands,expected", [
    (["click 5 6", "click 5 6 left"], ["click", "escalate"]),
    (['type "甲"', "wait 1", 'type "甲"'], ["type", "escalate"]),
    (["press enter", "hotkey enter"], ["press", "escalate"]),
    (["hotkey ctrl+v", "hotkey ctrl+v"], ["hotkey", "escalate"]),
    (["scroll 1 2 0 35", "scroll 1 2 0 35"], ["scroll", "scroll", "done"]),
    (['type "甲"', "click 2 3", 'type "甲"'], ["type", "click", "type", "done"]),
    (["double_click 5 6"], ["double_click", "done"]),
])
def test_guard_before_dispatch(tmp_path, monkeypatch, commands, expected):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Repeating(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected planning"))

        async def stream_fast_action(self, messages):
            i = len(self.prompts)
            # Routing and progress checks apply only to the active observation.
            history = str(messages[:-1])
            assert "Before acting, choose by outcome" not in history
            assert "Compare the expected effect with the latest screen" not in history
            self.prompts.append(str(messages[-1]))
            if i < len(commands):
                yield f"# state: progress field {i} visible\n" + commands[i] + "\n"
            else:
                yield 'done "ok"\n'

    async def run():
        s = await session(tmp_path, Repeating())
        rt = s.runtime
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开窗口然后按要求操作", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert [cmd.verb for cmd in rt.executor.executed] == expected
            assert ("repeat_guard" in result["timing"]["routes"]) == ("escalate" in expected)
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("states,expected", [
    (["", ""], ["click", "click", "escalate"]),
    (["waiting 目标还在加载", ""], ["click", "escalate"]),
    (["progress 显示目标列表", "progress 显示目标列表"], ["click", "click", "escalate"]),
    (["progress 已进入目录", "progress 已选中文件"], ["click", "click", "click", "done"]),
])
def test_moving_desktop_requires_new_progress(tmp_path, monkeypatch, states, expected):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Motion(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected initial plan"))
        async def stream_fast_action(self, messages):
            turn = len(self.prompts)
            self.prompts.append(str(messages[-1]))
            if turn == 3:
                yield 'done "待核实"\n'
                return
            if turn and states[turn - 1]:
                yield "# sta"
                yield "te: " + states[turn - 1] + "\n"
            yield f"click {turn + 1} 5\n"

    async def run():
        s = await session(tmp_path, Motion())
        rt = s.runtime
        rt.defer_review = lambda *args: True
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开目录然后选中文件", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert [c.verb for c in rt.executor.executed] == expected
            trace = result["timing"]
            assert ("progress_guard" in trace["routes"]) == ("escalate" in expected)
            assert trace["phases"]["reflection"]["count"] == 1  # A final click needs verification too.
            assert "目标" not in str(trace)
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("scenario", ["back", "escape", "esc_noop", "loading", "before_back", "stale",
                                      "same_target", "wrong_page", "submit", "stuck", "no_effect",
                                      "returned_list", "third_page", "changed_size"])
def test_recover_wrong_navigation(tmp_path, monkeypatch, scenario):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Navigate(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected plan"))

        async def stream_fast_action(self, messages):
            turn = len(self.prompts)
            self.prompts.append(str(messages[-1]))
            if scenario == "before_back" and turn >= 2:
                if turn == 2:
                    yield "wait 50\n"
                    return
                turn -= 1
            if turn == 0:
                yield 'click 2 3\n'
            elif turn == 1:
                yield '# state: progress results list visible\nclick 5 6\n'
            elif turn == 2:
                action = {"escape": "press esc", "esc_noop": "press esc", "submit": "press enter"}.get(scenario, "click 1 1")
                yield '# state: detour unexpected external page\n' + action + '\ndone "ok"\n'
            elif turn == 3 and scenario in ("loading", "stale"):
                yield "wait 50\n"
            elif turn == 3 and scenario == "esc_noop":
                yield '# state: detour same page with back button\nclick 1 1\n'
            elif turn == 3 or (turn == 4 and scenario in ("esc_noop", "loading", "stale")):
                assert "results list visible" in self.prompts[-1] and "click 5 6" in self.prompts[-1]
                if scenario == "wrong_page":
                    yield '# state: progress page changed\ntype "private"\n'
                else:
                    yield '# state: restored results list and requested item visible\n'
                    yield "click 5 6\n" if scenario == "same_target" else "click 5 9\n"
            elif scenario == "no_effect":
                yield '# state: progress editor visible\ntype "private"\n'
            else:
                yield 'done "ok"\n'

    async def run():
        s = await session(tmp_path, Navigate(), synthetic_navigation=True)
        rt = s.runtime
        rt.defer_review = lambda *args: True
        async def capture(seq):
            await asyncio.sleep(.01)
            if scenario == "stale" and seq == 5:
                return None
            if scenario in ("third_page", "returned_list", "changed_size"):
                import io
                from PIL import Image, ImageDraw
                size = (512, 288) if scenario == "changed_size" and seq >= 4 else (384, 216)
                shade = {1: 240, 2: 180, 3: 45, 4: 100 if scenario == "third_page" else 180}.get(seq, 10)
                im = Image.new("L", size, shade)
                if seq == 4:  # A small unrelated unread counter is allowed.
                    ImageDraw.Draw(im).rectangle((344, 8, 370, 20), fill=0)
                buf = io.BytesIO()
                im.save(buf, "PNG")
                return ScreenFrame(buf.getvalue(), *size, seq)
            image = 3 if scenario in ("stuck", "esc_noop", "loading", "stale") and seq == 4 else seq
            if scenario == "no_effect" and seq == 5:
                image = 4
            return ScreenFrame(str(image).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开列表，然后进入指定项目", source="text")
            result = await asyncio.wait_for(rt._active_task, 6)
            trace = result["timing"]
            actions = [c.raw for c in rt.executor.executed]
            assert actions[:2] == ["click 2 3", "click 5 6"]
            assert actions.count("click 5 6") == 1
            assert trace["recovery_attempts"] == 1
            if not trace["recovery_ms"]:
                assert result["status"] == "paused", (actions, result)
            if scenario in ("back", "escape", "esc_noop", "loading", "before_back", "returned_list"):
                assert len(trace["recovery_ms"]) == 1 and 0 < trace["recovery_ms"][0] <= trace["elapsed_ms"]
                back = {"escape": ["press esc"], "esc_noop": ["press esc", "click 1 1"]}.get(scenario, ["click 1 1"])
                assert actions[2:] == [*back, "click 5 9", 'done "ok"']
                assert "backtrack" in trace["routes"] and "restored" in trace["routes"]
                assert trace["phases"]["reflection"]["count"] == 1 and "planner_model" not in trace["phases"]
            elif scenario == "no_effect":
                assert actions[2:4] == ["click 1 1", "click 5 9"]
                assert not any(a.startswith("type ") for a in actions)
                assert not trace["recovery_ms"] and "restored" not in trace["routes"]
            elif scenario == "stale":
                assert not trace["recovery_ms"]
                assert actions[2:] == ["click 1 1"]
                assert "restored" not in trace["routes"] and "reflection" in trace["phases"]
            else:
                assert actions[-1].startswith("escalate") and "reflection" in trace["phases"]
                assert not trace["recovery_ms"]
                assert actions[2:-1] == ([] if scenario == "submit" else ["click 1 1"])
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("tools,archive_delay", [
    ((), 0), (("browser_view", "workbook_check"), 0),
    (("browser_view", "workbook_check"), 1.1), (("browser_view", "workbook_check"), 2.1),
])
def test_app_guides_do_not_force_planning_or_survive_revocation(tmp_path, monkeypatch, tools, archive_delay):
    from skydive_agent import agent_skills, windows_skills
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    for item in windows_skills.discover()[0]:
        if item.folder.name in tools:
            windows_skills.toggle(item)
    for name, app in (("chat", "聊天应用|ExampleChat"), ("other", "其他应用")):
        folder = windows_skills.home() / "skills" / name
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f'---\nname: {name}\ndescription: test\nmetadata:\n  windows-apps: "{app}"\n---\nHINT-{name}', "utf8")
        windows_skills.toggle(next(g for g in agent_skills.discover()[0] if g.folder == folder))

    class Guided(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected initial plan"))

        async def stream_fast_action(self, messages):
            self.prompts.append(str(messages))
            if len(self.prompts) == 1:
                windows_skills.toggle(agent_skills.app_guides("examplechat")[0])
                yield "click 3 5\n"
            else:
                yield 'done "ok"\n'

    async def run():
        model = Guided()
        s = await session(tmp_path, model, synthetic_navigation=True)
        rt = s.runtime
        def unexpected_scan(**kwargs):
            raise AssertionError("direct execution should not scan MCP packages")
        monkeypatch.setattr(windows_skills, "discover", unexpected_scan)
        rt.defer_review = lambda *args: True
        captures = []
        if archive_delay:
            # Model a delayed write after the on-demand capture passed the provider check.
            from dataclasses import replace
            store = rt._store_captured_frame
            def store_frame(frame, label):
                captures.append(label)
                if label == "initial":
                    frame = replace(frame, ts=frame.ts - archive_delay)
                return store(frame, label)
            monkeypatch.setattr(rt, "_store_captured_frame", store_frame)
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开聊天应用然后选中第一个会话", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert result["status"] == "completed", result.get("error")
            if archive_delay:
                assert captures[:2] == ["initial", "before_routing"]
            assert "HINT-chat" in model.prompts[0] and "HINT-other" not in model.prompts[0]
            assert "HINT-" not in model.prompts[1]
            assert not {"interpret", "planner_model"} & result["timing"]["phases"].keys()
            assert result["timing"]["phases"]["reflection"]["count"] == 1
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_explicit_tool_precedes_fast_action(tmp_path, monkeypatch):
    from skydive_agent import windows_skills
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    tools = windows_skills.discover()[0]
    windows_skills.toggle(next(tool for tool in tools if tool.folder.name == "playwright"))

    class Explicit(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("explicit tool bypassed"))

        async def interpret_task(self, inputs, verifier):
            return dict(visible=False, single_gui=True, acceptance=inputs, artifact=None)

        async def stream_fast_action(self, messages):
            assert self.prompts and "playwright" in self.prompts[0]
            yield 'done "ok"\n'

    async def run():
        s = await session(tmp_path, Explicit())
        rt = s.runtime
        try:
            await s._start_task("/browser 打开测试页面", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert result["status"] == "completed", result.get("error")
            assert "planner_model" in result["timing"]["phases"]
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("case,steps", [
    ("progress", 15), ("always", 12), ("missing", 12), ("limit", 12), ("cycle", 4), ("bounded", 24),
])
def test_burst_extension_requires_distinct_progress(tmp_path, monkeypatch, case, steps):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Traverse(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected planning"))

        async def stream_fast_action(self, messages):
            n = len(self.prompts) + 1
            self.prompts.append(n)
            if n == 15 and case != "bounded":
                yield 'done "ok"\n'
                return
            if n > 1 and not (case == "missing" and n == 3):
                page = n - 2 if case == "cycle" and n == 4 else n
                yield f"# state: progress page {page} visible\n"
            yield f"click {n} 5\n"

    async def run():
        model = Traverse()
        s = await session(tmp_path, model)
        rt = s.runtime
        rt.cfg.agent.post_action_settle_ms = 0
        rt.cfg.agent.reflect_mode = "always" if case == "always" else "smart"
        if case == "limit":
            from dataclasses import replace
            from skydive_agent.agent.policy import MODES
            monkeypatch.setitem(MODES, "standard", replace(MODES["standard"], limit=12))

        async def capture(seq):
            await asyncio.sleep(.004)
            return ScreenFrame(str(seq).encode(), 40, 30, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("找到指定的目录", source="text")
            result = await asyncio.wait_for(rt._active_task, 8)
            trace = result["timing"]
            assert len(model.prompts) == steps and trace["phases"]["reflection"]["count"] == 1
            assert ("progress_extension" in trace["routes"]) == (case in ("progress", "bounded"))
            if case == "cycle":
                assert "progress_guard" in trace["routes"] and rt.executor.executed[-1].verb == "escalate"
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["open", "unchanged", "always", "recover", "repeat", "unsafe", "lost", "invalid", "submit"])
def test_first_navigation_uses_foreground_evidence(tmp_path, monkeypatch, case):
    from unittest.mock import Mock
    from skydive_agent.llm.client import UnifiedDualModeLLM
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Navigate(UnifiedDualModeLLM):
        turns = 0

        def for_session(self, session_id):
            return self

        async def stream_fast_action(self, messages):
            self.turns += 1
            if self.turns == 1:
                yield ('press enter' if case == 'submit' else 'click 1 2') + '\n'
            elif case in ("recover", "repeat", "unsafe"):
                assert "correct destination" in str(messages[-1])
                yield {"repeat": "click 1 2\n", "unsafe": "press enter\n"}.get(case, "click 3 4\n")
            yield 'done "待核实"\n'

        async def reflect_low_thinking(self, messages, **kwargs):
            efforts.append(self.task_effort)
            if len(efforts) == 1:
                if case in ("recover", "repeat", "unsafe", "lost"):
                    return LLMCallResult('{"task_completed":false,"should_continue":true,"next_action_plan":"select correct destination"}')
                if case == "invalid":
                    return LLMCallResult('not json')
            return LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}')

    efforts = []
    async def run():
        model = Navigate(AppConfig().llm)
        s = await session(tmp_path, model, idle_review=True)
        rt = s.runtime
        rt.cfg.agent.reflect_mode = "always" if case == "always" else "smart"
        async def capture(seq):
            await asyncio.sleep(.01)
            if case == "lost" and seq > 2:
                return None
            return ScreenFrame(b"same" if case == "unchanged" else str(seq).encode(), 30, 30, seq)
        rt._fresh_frame_provider = AsyncMock(side_effect=capture)
        if case == "recover":
            # The regular provider can also pull the desktop. A correction
            # should only use the explicitly fresh post-review observation.
            rt._frame_provider = Mock(return_value=None)
        try:
            await s._start_task("打开列表然后进入目标页", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            trace = result["timing"]
            quick = case not in ("always", "unchanged", "submit")
            assert ("quick_check" in trace["routes"]) == quick
            assert ("local_correction" in trace["routes"]) == (case in ("recover", "repeat", "unsafe"))
            assert efforts[0] == ("off" if quick else "low")
            if case == "always":
                assert model.turns == 2 and "repeat_guard" not in trace["routes"]
            assert len(efforts) == (2 if case in ("recover", "repeat", "invalid", "unsafe") else 1)
            if case in ("invalid", "repeat", "unsafe"):
                assert efforts[-1] == "high"
            if case == "recover":
                assert efforts[-1] == "low"
                rt._frame_provider.assert_not_called()
                assert rt._fresh_frame_provider.await_count == 4  # initial, first click, review, second click
            assert result["status"] == ("paused" if case in ("lost", "repeat", "unsafe") else "completed")
            assert "planner_model" not in trace["phases"] and not s._reviews
            assert [c.raw for c in rt.executor.executed if c.verb in ("click", "press")] == (
                ["click 1 2", "click 3 4"] if case == "recover" else ["press enter" if case == "submit" else "click 1 2"])
        finally:
            await rt.aclose()
            await model.aclose()
    asyncio.run(run())


def test_automatic_upgrade(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    class Escalation(Fake):
        async def stream_fast_action(self, messages):
            if not self.prompts:
                yield 'escalate "need plan"\n'
            else:
                yield 'done "ok"\n'
        async def reflect_low_thinking(self, messages):
            if messages[0]["content"].startswith("Plan a desktop") or self.prompts:
                return await super().reflect_low_thinking(messages)
            return LLMCallResult('{"task_completed":false,"should_continue":true,"next_action_plan":"verify"}')
    async def run():
        s = await session(tmp_path, Escalation())
        await s._start_task("点击蓝色图标", source="text")
        rt = s.runtime
        assert rt.policy.key == "speed"
        result = await asyncio.wait_for(rt._active_task, 5)
        assert result["status"] == "completed" and rt.policy.key == "standard"
        assert rt.policy.steps == 2 and rt.memory.effective_max_tokens == 65536
        await rt.aclose()
    asyncio.run(run())
