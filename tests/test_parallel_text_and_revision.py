import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.agent.read_batch import run_checks, supports_count


@pytest.fixture
def counter(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(s for s in skills.discover()[0] if s.folder.name == "word-count"))
    return skills.discover(enabled_only=True)[0][0]


def setup_runtime():
    goal = "比较字数 “你好”、“world”、“third”"
    plan = Plan(goal)
    runtime = NS(policy=TaskPolicy("auto", goal, True), llm=NS(), _resume_event=asyncio.Event(), _emit=AsyncMock())
    runtime._resume_event.set()
    return plan, runtime


def test_equal_results_for_different_inputs_are_not_a_loop(counter):
    plan, runtime = setup_runtime()
    queries = ["甲乙", "丙丁", "戊己", "庚辛", "壬癸"]
    plan.goal = "分别统计字数 " + "、".join(queries)
    runtime.llm.reflect_low_thinking = AsyncMock(side_effect=[
        NS(content=json.dumps(dict(steps=["统计", "汇总"], completed=0, tool=int(bool(q)), query=q)))
        for q in [*queries, ""]])
    asyncio.run(plan.advance(runtime))
    assert not plan.denied, plan.status
    assert [r["query"] for r in plan.results] == queries
    assert len({r["result"] for r in plan.results}) == 1
    assert not plan.stagnant
    assert runtime.policy.tool_progress == 1


def test_exact_duplicate_tool_request_still_stops(counter):
    plan, runtime = setup_runtime()
    runtime.llm.reflect_low_thinking = AsyncMock(return_value=NS(
        content=json.dumps(dict(steps=["统计"], completed=0, tool=1, query="你好"))))
    asyncio.run(plan.advance(runtime))
    assert plan.denied and plan.calls == 1 and "完全相同" in plan.status


def test_argument_churn_does_not_bypass_stall_guard(counter, monkeypatch):
    plan, runtime = setup_runtime()
    monkeypatch.setattr(skills, "run_skill", AsyncMock(return_value=("unchanged", [])))
    runtime.llm.reflect_low_thinking = AsyncMock(side_effect=[
        NS(content=json.dumps(dict(steps=["统计"], completed=0, tool=1, query=f"generated-{i}")))
        for i in range(5)])
    asyncio.run(plan.advance(runtime))
    assert plan.denied and plan.calls == 4 and plan.stagnant == 3
    assert runtime.policy.tool_progress == 1


def test_parallel_exact_excerpts_and_incremental_count(counter, monkeypatch):
    plan, runtime = setup_runtime()
    queries = ["你好", "world", "third"]
    changed = ["你好", "world", "last"]
    actions = [dict(tool=1, read_queries=queries), {}, dict(tool=1, read_queries=changed), {}]
    runtime.llm.reflect_low_thinking = AsyncMock(side_effect=[
        NS(content=json.dumps(dict(steps=["统计", "汇总"], completed=0, **act))) for act in actions])
    sent = []
    active = peak = 0
    release = asyncio.Event()
    original = skills.run_skill

    async def read(request, llm, *, confirmed):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        sent.append(request[1])
        if active == 2:
            release.set()
        await asyncio.wait_for(release.wait(), 5)
        result = await original(request, llm, confirmed=confirmed)
        active -= 1
        return result

    monkeypatch.setattr(skills, "run_skill", read)

    async def run():
        await plan.advance(runtime)
        assert not plan.denied and peak == 2
        assert [r["query"] for r in plan.results] == queries
        assert "汉字 2 个" in plan.results[0]["result"]
        plan.supplement("改为比较字数 “你好”、“world”、“last”")
        await plan.advance(runtime)

    asyncio.run(run())
    assert not plan.denied and [r["query"] for r in plan.results[-3:]] == changed
    assert sent == queries + ["last"] and plan.calls == runtime.policy.tool_progress == 4
    assert "复用 2 项" in str(runtime._emit.await_args_list)
    assert not plan.checks


@pytest.mark.parametrize("case", ["other", "revoked", "generated", "visible", "duplicate", "budget"])
def test_text_batch_is_narrow_and_revocable(counter, tmp_path, monkeypatch, case):
    plan, runtime = setup_runtime()
    queries = ["你好", "world"]
    if case == "other":
        counter = replace(counter, folder=tmp_path / "word-count")
        assert not supports_count(counter)
    elif case == "revoked":
        skills.toggle(counter)
    elif case == "generated":
        queries[-1] = "synthesized"
    elif case == "visible":
        plan.goal += " 全程可见"
    elif case == "duplicate":
        queries[-1] = queries[0]
    elif case == "budget":
        runtime.policy.tool_limit = 1
    monkeypatch.setattr(skills, "run_skill", AsyncMock())
    with pytest.raises(skills.SkillError):
        asyncio.run(run_checks(plan, runtime, counter, queries))
    skills.run_skill.assert_not_awaited()
    assert plan.calls == 0


def test_revision_reports_retained_and_invalidated_branches_without_raw_evidence():
    plan, runtime = setup_runtime()
    plan.contract = dict(acceptance=["报价", "评分", "汇总"], visible=False, artifact=None)
    plan.contract_verifier = False
    plan._set_steps(["收集报价", "收集评分", "生成结论"], [[], [], [1, 2]], [[1], [2], [3]])
    plan.record_observations(["旧价格", "已核验的评分原文", "旧结论"])
    plan.supplement("改成含税价格")
    runtime.llm.interpret_task = AsyncMock(return_value=dict(acceptance=["含税报价", "评分", "汇总"],
                                                           visible=False, artifact=None))
    assert asyncio.run(plan.resolve_contract(runtime, None))
    data = runtime._emit.await_args.kwargs
    assert data["milestones"]["retained"] == [2]
    assert data["milestones"]["recheck"] == [1, 3]
    assert "保留 1 项" in data["status"] and "已核验的评分原文" not in str(data)
