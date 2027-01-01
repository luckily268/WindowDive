"""Offline multi-step desktop tasks with deliberately overconfident model replies."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.planner import Plan, complex_request, execution_summary
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def reply(**fields):
    return LLMCallResult(json.dumps(fields, ensure_ascii=False))


class Model:
    last_usage = {}
    last_ttft_ms = 0

    def __init__(self, actions, reviews=()):
        self.actions = iter(actions)
        self.reviews = iter(reviews)
        self.prompts = []
        self.audit = []
        self.fast = []

    async def stream_fast_action(self, messages):
        self.fast.append(str(messages[-1]))
        yield next(self.actions) + "\n"

    async def reflect_low_thinking(self, messages):
        system = messages[0]["content"]
        if system.startswith("Plan a desktop"):
            self.prompts.append(str(messages[-1]))
            return reply(steps=["收集报价", "排序", "保存"], completed=0,
                         **({"facts": ["A 报价 120 元"]} if len(self.prompts) == 1 else {}))
        if system.startswith("Audit the desktop"):
            self.audit.append(str(messages[-1]))
            return next(self.reviews)
        return reply(task_completed=True, should_continue=False, next_action_plan='say "已全部交付"')

    async def aclose(self):
        pass


async def run_task(tmp_path, model, executor=None):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.agent.device_target = "windows"
    cfg.agent.dry_run = True
    cfg.agent.auto_capture_screen = False
    rt = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=executor or DryRunExecutor())
    rt.plan = Plan("整理报价，排序后保存")
    rt._frame_provider = None
    try:
        return await asyncio.wait_for(rt.submit_text(rt.plan.goal), 6)
    finally:
        await rt.aclose()


@pytest.fixture(autouse=True)
def no_local_tools(monkeypatch):
    monkeypatch.setattr(skills, "discover", lambda **_: ([], []))


def test_repair_only_missing_deliverable(tmp_path):
    model = Model(['click 10 12', 'click 18 25', 'done "ok"', 'done "checked"'], [
        reply(observations=["报价 A", "已排序", ""], missing="缺少保存结果", blocked=False),
        reply(observations=["报价 A", "已排序", "已看到目标文件"], missing="", blocked=False),
    ])
    result = asyncio.run(run_task(tmp_path, model))
    assert result["status"] == "completed", result
    assert len(model.prompts) == len(model.audit) == 2
    assert all(cmd in model.prompts[1] for cmd in ["click 10 12", "click 18 25", 'done'])
    actions, suggestion = model.prompts[1].split("Suggested next step (not evidence):")
    assert "缺少保存结果" in suggestion
    assert "缺少保存结果" not in actions.split("Latest execution evidence:")[1]
    assert "A 报价 120 元" in model.audit[1]
    assert "缺少保存结果" in model.fast[-1]


@pytest.mark.parametrize("review,reason", [
    (reply(observations=["报价", "排序", ""], missing="写入结果不确定", blocked=True), "写入结果不确定"),
    (reply(observations=["完成"], missing="", blocked=False), "格式异常"),
    (LLMCallResult("invalid"), "格式异常"),
])
def test_no_replay_on_uncertain_effect_or_incomplete_audit(tmp_path, review, reason):
    model = Model(['done "ok"'], [review])
    result = asyncio.run(run_task(tmp_path, model))
    assert result["status"] == "paused", result
    assert reason in result["last_reflection"]["next_action_plan"]
    from pathlib import Path
    events = Path(result["history_file"]).with_name("events.jsonl")
    records = [json.loads(line) for line in events.read_text(encoding="utf8").splitlines()]
    verdict = next(r for r in records if r["kind"] == "task_outcome")
    assert verdict["stage"] == "milestone_review" and verdict["status"] == "paused"
    assert "报价" not in str(verdict) and "goal" not in verdict
    assert len(model.fast) == 1


def test_bounded_repairs(tmp_path):
    gap = reply(observations=["报价", "", ""], missing="顺序错误", blocked=False)
    model = Model(['done "ok"'] * 3, [gap] * 3)
    result = asyncio.run(run_task(tmp_path, model))
    assert result["status"] == "paused", result
    assert "顺序错误" in result["last_reflection"]["next_action_plan"]


def test_same_burst_stops_across_reflections(tmp_path):
    class Stuck(Model):
        async def reflect_low_thinking(self, messages):
            if messages[0]["content"].startswith("Plan a desktop"):
                return await super().reflect_low_thinking(messages)
            return reply(task_completed=False, should_continue=True, next_action_plan="重查")

    model = Stuck(['click 3 4\nescalate "stuck"'] * 4)
    result = asyncio.run(run_task(tmp_path, model))
    assert result["status"] == "paused", result
    assert "连续四轮" in result["last_reflection"]["next_action_plan"]


def test_screen_and_fact_changes_reset_stall():
    plan = Plan("整理")
    actions = [ActionResult(ActionCommand("click", {}, "click 1 2"))]
    assert [plan.check_attempt(actions, ScreenFrame(frame, 2, 2, i))
            for i, frame in enumerate([b"a", b"a", b"b"])] == [0, 1, 0]
    plan.facts.append("新报价")
    assert not plan.check_attempt(actions, ScreenFrame(b"b", 2, 2, 4))


def test_long_burst_keeps_error_and_both_ends():
    summary = execution_summary([ActionResult(ActionCommand("click", {}, f"click {i} 3"),
                                             ok=i != 20, error="target missing") for i in range(50)])
    assert all(t in summary for t in ["click 0 3", "target missing", "click 49 3"])
    assert len(json.loads(summary)["actions"]) <= 24


def test_long_plan_keeps_candidates_and_repair_limits_on_resume(tmp_path):
    from skydive_agent.agent.tasks import TaskShelf

    async def run():
        responses = [LLMCallResult("not JSON")]
        responses.extend(reply(steps=["收集", "交付"], completed=1, facts=[f"条目{i}"]) for i in range(18))
        model = NS(reflect_low_thinking=AsyncMock(side_effect=responses))
        runtime = NS(llm=model, _emit=AsyncMock())
        plan = Plan("整理资料并交付")
        for _ in range(18):
            await plan.advance(runtime, "本轮进展")
        assert model.reflect_low_thinking.await_count == 19 and not plan.planner_fallbacks
        assert plan.facts == ["条目17"] and plan.prior_facts == [f"条目{i}" for i in range(5, 17)]
        plan.review_progress = 1
        plan.review_retries = plan.repairs = 2
        plan.review_feedback = {"missing": "尚未保存"}
        plan.repair_gaps = ["缺图", "缺行"]
        plan.pending_recheck = "文件.xlsx"
        shelf = TaskShelf(tmp_path / "jobs.db")
        try:
            shelf.make(plan.goal, "auto")
            shelf.snapshot(plan, None)
            shelf.finish(False, "暂停")
            restored = Plan(plan.goal)
            restored.restore(shelf.available()[0])
            assert restored.review_feedback == plan.review_feedback
            assert restored.repair_gaps == plan.repair_gaps and restored.pending_recheck == plan.pending_recheck
            assert restored.repairs == restored.review_retries == 2
            assert restored.review_progress == 1
            context = json.loads(restored.context())
            assert context["facts_to_recheck"] == plan.facts + plan.prior_facts
            assert not context["verified_facts"]
            restored.supplement("改成只要摘要")
            assert not restored.pending_recheck and not restored.prior_facts and not restored.review_feedback
        finally:
            shelf.close()
    asyncio.run(run())


def test_revision_survives_rollover_and_two_restarts(tmp_path):
    from skydive_agent.agent.tasks import TaskShelf
    from skydive_agent.config import ContextConfig
    from skydive_agent.context.memory import SharedKVCacheMemory32K

    path = tmp_path / 'jobs.db'
    plan = Plan('整理清单，只生成草稿')
    plan.steps = ['核对来源', '整理草稿']
    facts = [f'来源第{i}行' for i in range(40)]
    plan.facts = facts.copy()
    updates = ['只取甲组', '改成乙组', '禁止外发，保留原顺序']
    memory = SharedKVCacheMemory32K('system', ContextConfig(max_tokens=4096, reserve_output_tokens=512))
    for change in updates:
        plan.supplement(change)
        for i in range(20):
            memory.append_user('evidence ' * 120, task_context=plan.context())
            memory.append_assistant(f'step {i}')
            memory.rollover_for_prefill()
    assert memory.stats()['eviction_events'] > 1
    assert any(plan.context() in row['content'] for row in memory.messages())
    runtime = NS(llm=NS(reflect_low_thinking=AsyncMock(return_value=reply(
        steps=plan.steps, completed=1))), _emit=AsyncMock())
    for _ in range(2):
        shelf = TaskShelf(path)
        if shelf.available():
            shelf.claim(shelf.available()[0])
        else:
            shelf.make(plan.goal, 'auto')
        shelf.snapshot(plan, None)
        shelf.close()
        shelf = TaskShelf(path)
        job, = shelf.available()
        shelf.close()
        plan = Plan(job['goal'])
        plan.restore(job)
        asyncio.run(plan.advance(runtime, '重新观察窗口'))
        state = json.loads(plan.context())
        assert state['amendments'] == updates and state['goal'] == job['goal']
        assert not state['completed']
        assert not state['verified_facts'] and state['facts_to_recheck'] == facts
        assert not plan.verified_for_learning()


def test_bad_repair_plan_never_falls_through_to_execution():
    async def run():
        plan = Plan("整理资料")
        plan.review_feedback = {"missing": "缺少证据"}
        llm = NS(reflect_low_thinking=AsyncMock(return_value=LLMCallResult("invalid")))
        await plan.advance(NS(llm=llm, _emit=AsyncMock()))
        assert plan.denied and llm.reflect_low_thinking.await_count == 2
    asyncio.run(run())


def test_amendment_invalidates_unconfirmed_facts():
    async def run():
        plan = Plan("整理报价")
        plan.facts = ["A 报价 120 元"]
        plan.supplement("只保留 100 元以下")
        llm = NS(reflect_low_thinking=AsyncMock(return_value=reply(steps=["核对报价"], completed=0)))
        await plan.advance(NS(llm=llm, _emit=AsyncMock()))
        assert "A 报价" in str(llm.reflect_low_thinking.await_args)
        assert not plan.facts
    asyncio.run(run())


def test_failed_focus_does_not_type_into_wrong_window(tmp_path):
    class FailFocus(DryRunExecutor):
        def __init__(self):
            self.calls = []

        async def execute(self, command, frame):
            self.calls.append(command.verb)
            return ActionResult(command, ok=False, error="window changed")

    executor = FailFocus()
    model = Model(['click 7 3\ntype "must not land"\ndone "ok"'],
                  [reply(observations=["", "", ""], missing="窗口不可用", blocked=True)])
    result = asyncio.run(run_task(tmp_path, model, executor))
    assert result["status"] == "paused", result
    assert executor.calls == ["click"]
    assert "window changed" in model.audit[0] and "must not land" not in model.audit[0]


def test_route_implicit_multi_step_requests():
    assert complex_request("把这些合同按日期归档")
    assert complex_request("找出重复项并标记")
    assert not complex_request("什么是去重")
    assert not complex_request("打开浏览器")


def test_unchanged_control_still_requires_new_approval(monkeypatch):
    item = NS(folder=skills.bundled() / "uia", manifest=NS(tool="windows_controls"))
    monkeypatch.setattr(skills, "_check_approval", AsyncMock())
    exchange = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(skills, "_exchange", exchange)

    async def run():
        approval = skills.ControlApproval("unchanged")
        args = {"query": "点击 Save"}
        with pytest.raises(TimeoutError):
            await skills.call_tool(item, args, confirmed=approval)
        with pytest.raises(skills.SkillError, match="授权已使用"):
            await skills.call_tool(item, args, confirmed=approval)
        exchange.assert_awaited_once()

    asyncio.run(run())


def test_audit_can_inspect_middle_of_long_comparison():
    answer = "商品A" * 80 + "商家B报价3999" + "商品C" * 80
    action = ActionCommand("say", {"text": answer}, f'say "{answer}"')
    assert json.loads(execution_summary([ActionResult(action)]))["last_reply"] == answer
