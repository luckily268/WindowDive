"""Offline DAG scheduling, local amendment and checkpoint compatibility."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from skydive_agent.agent.milestones import Milestones
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.tasks import TaskShelf
from skydive_agent.llm.client import UnifiedDualModeLLM


STEPS = ["获取房价", "获取评分", "筛选", "排序", "导出表格"]
REQUIREMENTS = ["酒店报价", "评分", "不超过500", "按评分降序", "表格"]
DEPS = [[], [], [1], [2, 3], [4]]
INPUTS = [[1], [2], [3], [4], [5]]


def contract(items=REQUIREMENTS):
    return dict(acceptance=items, visible=False, artifact=None)


def response(**body):
    return SimpleNamespace(content=json.dumps(body))


def test_replan_is_incremental_and_uses_ready_nodes(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    changed = [*REQUIREMENTS]
    changed[2] = "不超过400"
    layout = dict(steps=STEPS, dependencies=DEPS, inputs=INPUTS)

    class Model:
        initial_task = UnifiedDualModeLLM.initial_task
        interpret_task = UnifiedDualModeLLM.interpret_task
        reflect_low_thinking = AsyncMock(side_effect=[
            response(**contract(), **layout), response(**contract(changed)),
            # An overconfident proposal must not restore dependent results.
            response(**layout, completed=4),
        ])

    plan = Plan("查酒店报价和评分，500 以内按评分排序导出表格")
    rt = SimpleNamespace(llm=Model(), _emit=AsyncMock())

    async def run():
        await plan.advance(rt)
        assert plan.graph.state()["ready"] == [1, 2]
        plan.record_observations(["", "评分结果", "不能直接算通过", "", ""])
        assert plan.graph.state()["done"] == [2]
        assert plan.graph.state()["ready"] == [1]
        plan.record_observations(["价格结果", "评分结果", "预算满足", "已排序", ""])
        assert plan.graph.state()["ready"] == [5]
        plan.supplement("改成400以内")
        await plan.advance(rt)
        assert plan.graph.state()["ready"] == [3]
        assert plan.completed == 2
        assert plan.reviewed_observations() == ["价格结果", "评分结果", "", "", ""]
        assert json.loads(plan.context())["milestones"]["revision"] == 1
        assert "评分结果" not in str(rt._emit.await_args.kwargs)
        assert rt.llm.reflect_low_thinking.await_count == 3

    asyncio.run(run())


def test_reordered_independent_inputs_preserve_identity():
    graph = Milestones()
    graph.replace(STEPS, REQUIREMENTS, DEPS, INPUTS, completed=2)
    graph.record(["价格结果", "评分结果", "", "", ""])
    graph.replace([STEPS[1], STEPS[0], *STEPS[2:]], REQUIREMENTS,
                  [[], [], [2], [1, 3], [4]], [[2], [1], *INPUTS[2:]])
    assert graph.state()["ids"] == [2, 1, 3, 4, 5]
    assert graph.state()["ready"] == [3]
    graph.revise(contract(), contract(["新报价", *REQUIREMENTS[1:]]))
    assert graph.prefix == 1
    assert graph.state()["done"] == [2]
    assert graph.state()["ready"] == [1]


def test_progress_claim_alone_cannot_survive_a_revision():
    graph = Milestones()
    graph.replace(STEPS, REQUIREMENTS, DEPS, INPUTS, completed=4)
    graph.revise(contract(), contract([*REQUIREMENTS[:-1], "纯文本"]))
    assert graph.state()["done"] == []
    assert graph.state()["ready"] == [1, 2]


@pytest.mark.parametrize("layout", [(DEPS, INPUTS), (None, None)])
def test_progress_can_retract_unverified_steps(layout):
    plan = Plan("查酒店并导出报价")
    plan.contract = contract()
    plan._set_steps(STEPS, DEPS, INPUTS, completed=4)
    plan._set_steps(STEPS, *layout, completed=1)
    assert plan.completed == 1
    assert plan.graph.state()["done"] == [1]
    assert plan.graph.state()["ready"] == [2, 3]
    plan._set_steps(STEPS, *layout, completed=0)
    assert plan.completed == 0
    assert plan.graph.state()["ready"] == [1, 2]


def test_retracted_progress_preserves_only_validated_independent_work():
    graph = Milestones()
    graph.replace(STEPS, REQUIREMENTS, DEPS, INPUTS)
    graph.record(["", "评分结果", "", "", ""])
    graph.replace(STEPS, REQUIREMENTS, completed=4)
    graph.replace(STEPS, REQUIREMENTS, DEPS, INPUTS, completed=0)
    assert graph.state()["done"] == [2]
    assert graph.state()["ready"] == [1]
    assert graph.reviewed() == ["", "评分结果", "", "", ""]


def test_receipt_recheck_propagates_to_dependent_observations():
    graph = Milestones()
    steps = ["导出数据", "计算总数", "生成报告"]
    graph.replace(steps, steps, [[], [1], [2]], [[1], [2], [3]])
    graph.record(["旧文件", "三条", "旧报告"])
    assert not any(graph.reviewed())


@pytest.mark.parametrize("edges", [None, [[1], [], [1], [2, 3], [4]], [[2], [1], [], [], []], [[]]])
def test_no_valid_graph_defaults_to_serial_recheck(edges):
    graph = Milestones()
    graph.replace(STEPS, REQUIREMENTS, edges, INPUTS)
    assert graph.state()["ready"] == [1]
    graph.record(["报价", "评分", "已筛选", "已排序", "交付"])
    graph.revise(contract(), contract(["新报价", *REQUIREMENTS[1:]]))
    assert graph.prefix == 0
    assert not any(graph.reviewed())


def test_resume_graph_is_topology_not_completion(tmp_path):
    plan = Plan("创建报价表")
    plan.contract = contract()
    plan._set_steps(STEPS, DEPS, INPUTS)
    plan.record_observations(["报价", "评分", "已筛选", "已排序", "交付"])
    assert plan.reviewed_observations()[-1] == ""
    plan.completed = 4
    shelf = TaskShelf(tmp_path / "tasks.db")
    try:
        shelf.make(plan.goal, "auto")
        shelf.snapshot(plan, None)
        shelf.finish(False, "暂停")
        saved = shelf.available()[0]
        restored = Plan(plan.goal)
        restored.restore(saved)
        assert restored.graph.state()["ready"] == [1, 2]
        assert not restored.completed and not json.loads(restored.context())['completed']
        assert '4' in str(restored.recovery)
        assert not any(restored.reviewed_observations())
        saved.pop("graph")
        old = Plan(plan.goal)
        old.restore(saved)
        assert old.steps == STEPS and not any(old.reviewed_observations())
    finally:
        shelf.close()


def test_late_replan_cannot_overwrite_new_request(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    plan = Plan("获取报价")
    async def reply(_messages):
        plan.supplement("不要报价了")
        return response(steps=["旧计划"], completed=0)
    rt = SimpleNamespace(llm=SimpleNamespace(reflect_low_thinking=reply), _emit=AsyncMock())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(plan.advance(rt))
    assert not plan.steps


@pytest.mark.parametrize("unchanged", [True, False])
def test_workbook_receipt_requires_identical_artifact_and_hash(unchanged):
    plan = Plan("生成报价表，并另写摘要")
    plan.contract = dict(contract(), artifact={"rows": 3})
    plan.contract_verifier = True
    plan.checks = {"报价.xlsx": {"通过": True}}
    plan.supplement("摘要写两段")
    updated = dict(contract(REQUIREMENTS + ["摘要两段"]), artifact={"rows": 3})
    rt = SimpleNamespace(llm=SimpleNamespace(interpret_task=AsyncMock(return_value=updated)), _emit=AsyncMock())
    verifier = SimpleNamespace(matches=lambda c, q: True, unchanged=lambda q, report: unchanged,
                               validate_constraints=lambda value, _: value)
    assert asyncio.run(plan.resolve_contract(rt, verifier))
    assert bool(plan.checks["报价.xlsx"].get("stale")) != unchanged


@pytest.mark.parametrize("retain", [True, False])
def test_explicit_workbook_rename_retires_only_dropped_target(retain):
    plan = Plan("创建 A.xlsx")
    plan.contract = dict(contract(), artifact={"filename": "A.xlsx"})
    plan.contract_verifier = True
    plan.checks = {"A.xlsx|3": {"通过": True}, "其他.xlsx": {"通过": True}}
    plan.supplement("改成 B.xlsx")
    updated = dict(contract(["保留 A.xlsx", "新建 B.xlsx"] if retain else ["新建 B.xlsx"]),
                   artifact={"filename": "B.xlsx"})
    rt = SimpleNamespace(llm=SimpleNamespace(interpret_task=AsyncMock(return_value=updated)), _emit=AsyncMock())
    verifier = SimpleNamespace(validate_constraints=lambda value, _: value)
    assert asyncio.run(plan.resolve_contract(rt, verifier))
    assert ("A.xlsx|3" in plan.checks) == retain
    assert plan.checks["其他.xlsx"]["stale"]
