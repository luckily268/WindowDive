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
    p.pending = ("777", object())
    s.snapshot(p, None)
    s.before("保存文件")
    s.close()
    s = TaskShelf(path)
    row, = s.available()
    assert row["id"] == job["id"] and row["inflight"] == "保存文件"
    assert "123456" not in str(row) and "pending" not in row and "结果A" in str(row)
    s.db.execute("UPDATE jobs SET stamp=?", (time.time()-WEEK-1,))
    assert not s.available()
    s.close()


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


async def session(tmp_path, model):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.device_target = "windows"
    cfg.agent.auto_capture_screen = False
    base = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=DryRunExecutor())
    ws = AsyncMock()
    ws.client, ws.headers = NS(host="127.0.0.1"), {}
    s = SkydiveAppSession(ws, base)
    s.runtime.executor = DryRunExecutor()
    s.runtime._frame_provider = None
    s.runtime._fresh_frame_provider = lambda seq: ScreenFrame(b"synthetic", 2, 2, seq)
    await s.handle_json(json.dumps({"type":"session.create", "data":{
        "mode":"drive","capabilities":["windows_skills_v1","task_plan_v1","task_shelf_v1"]}}))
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


def test_idle_review_yields_to_next_voice_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Quick(Fake):
        turn = 0

        async def stream_fast_action(self, messages):
            self.turn += 1
            yield 'click 5 6\n' if self.turn % 2 else 'done "操作结束"\n'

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
        s = await session(tmp_path, model)
        s.client_capabilities.add("idle_review_v1")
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
            await s._route_final_voice("切到微信小陈的聊天窗口", between_tasks=True)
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


def test_speech_pauses_last_done_without_merging_next_request(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    async def run():
        model = Fake()
        s = await session(tmp_path, model)
        rt = s.runtime
        s.client_capabilities.add("idle_review_v1")
        model.verify_outcome = AsyncMock()
        replies = iter(['click 5 6\n', 'done "结束"\n', 'say "回答"\ndone "结束"\n'])
        async def action(messages):
            reply = next(replies)
            if reply.startswith("done"):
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
                assert result["status"] == "executed"
                assert phases["action"]["count"] == 7 and phases["action_model"]["count"] == 8
                assert "reflection" not in phases and "planner_model" not in phases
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
])
def test_first_action_and_short_edit_boundaries(tmp_path, monkeypatch, scenario, expected):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    focus = None if scenario == "unknown" else (10, 20)
    monkeypatch.setattr("skydive_agent.agent.runtime.edit_focus", lambda **_: focus)

    class Edit(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected planner"))
        async def stream_fast_action(self, messages):
            self.prompts.append(str(messages))
            if len(self.prompts) == 1:
                yield "click 2 5\n" if scenario == "click" else "hotkey ctrl+a\n"
                yield 'type "a\\nb"\n' if scenario == "newline" else 'type "new"\n'
                yield 'press enter\nclick 1 2\n'
            else:
                yield 'done "ok"\n'

    async def run():
        model = Edit()
        s = await session(tmp_path, model)
        rt = s.runtime
        async def after(event):
            nonlocal focus
            if event.type == "action.result" and event.data["verb"] == "hotkey":
                if scenario == "switched":
                    focus = (10, 21)
                if scenario == "speech":
                    rt.set_soft_pause(True)
                    rt.set_soft_pause(False)
        rt.on_event(after)
        try:
            await s._start_task("打开编辑器然后替换文本", source="voice")
            result = await asyncio.wait_for(rt._active_task, 5)
            model.initial_task.assert_not_awaited()
            routes = result["timing"]["routes"]
            assert "direct" in routes and "planner_model" not in result["timing"]["phases"]
            assert ("short_edit" in routes) == (scenario == "stable")
            assert [cmd.verb for cmd in rt.executor.executed] == expected
            assert "press enter" not in model.prompts[-1]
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
            assert ("reflection" in trace["phases"]) == ("escalate" in expected)
            assert "目标" not in str(trace)
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("scenario", ["back", "escape", "esc_noop", "same_target", "wrong_page", "submit", "stuck"])
def test_recover_wrong_navigation(tmp_path, monkeypatch, scenario):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    class Navigate(Fake):
        supports_action_routing = True
        initial_task = AsyncMock(side_effect=AssertionError("unexpected plan"))

        async def stream_fast_action(self, messages):
            turn = len(self.prompts)
            self.prompts.append(str(messages[-1]))
            if turn == 0:
                yield 'click 2 3\n'
            elif turn == 1:
                yield '# state: progress results list visible\nclick 5 6\n'
            elif turn == 2:
                action = {"escape": "press esc", "esc_noop": "press esc", "submit": "press enter"}.get(scenario, "click 1 1")
                yield '# state: detour unexpected external page\n' + action + '\ndone "ok"\n'
            elif turn == 3 and scenario == "esc_noop":
                yield '# state: detour same page with back button\nclick 1 1\n'
            elif turn == 3 or (turn == 4 and scenario == "esc_noop"):
                assert "results list visible" in self.prompts[-1] and "click 5 6" in self.prompts[-1]
                if scenario == "wrong_page":
                    yield '# state: progress page changed\ntype "private"\n'
                else:
                    yield '# state: restored results list and requested item visible\n'
                    yield "click 5 6\n" if scenario == "same_target" else "click 5 9\n"
            else:
                yield 'done "ok"\n'

    async def run():
        s = await session(tmp_path, Navigate())
        rt = s.runtime
        rt.defer_review = lambda *args: True
        async def capture(seq):
            await asyncio.sleep(.01)
            image = 3 if scenario in ("stuck", "esc_noop") and seq == 4 else seq
            return ScreenFrame(str(image).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开列表，然后进入指定项目", source="text")
            result = await asyncio.wait_for(rt._active_task, 6)
            trace = result["timing"]
            actions = [c.raw for c in rt.executor.executed]
            assert actions[:2] == ["click 2 3", "click 5 6"]
            assert actions.count("click 5 6") == 1
            if scenario in ("back", "escape", "esc_noop"):
                back = {"escape": ["press esc"], "esc_noop": ["press esc", "click 1 1"]}.get(scenario, ["click 1 1"])
                assert actions[2:] == [*back, "click 5 9", 'done "ok"']
                assert "backtrack" in trace["routes"] and "restored" in trace["routes"]
                assert "reflection" not in trace["phases"] and "planner_model" not in trace["phases"]
            else:
                assert actions[-1].startswith("escalate") and "reflection" in trace["phases"]
                assert actions[2:-1] == ([] if scenario == "submit" else ["click 1 1"])
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("tools", [(), ("browser_view", "workbook_check")])
def test_app_guides_do_not_force_planning_or_survive_revocation(tmp_path, monkeypatch, tools):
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
        s = await session(tmp_path, model)
        rt = s.runtime
        def unexpected_scan(**kwargs):
            raise AssertionError("direct execution should not scan MCP packages")
        monkeypatch.setattr(windows_skills, "discover", unexpected_scan)
        rt.defer_review = lambda *args: True
        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(str(seq).encode(), 20, 20, seq)
        rt._fresh_frame_provider = capture
        try:
            await s._start_task("打开聊天应用然后选中第一个会话", source="text")
            result = await asyncio.wait_for(rt._active_task, 5)
            assert result["status"] == "executed", result.get("error")
            assert "HINT-chat" in model.prompts[0] and "HINT-other" not in model.prompts[0]
            assert "HINT-" not in model.prompts[1]
            assert not {"interpret", "planner_model", "reflection"} & result["timing"]["phases"].keys()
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
