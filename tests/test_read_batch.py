"""Planning replay with a disposable MCP profile and no model or desktop access."""
import asyncio
from dataclasses import replace
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import uuid

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.agent.read_batch import multiple_workbooks, supports_batch


@pytest.fixture
def checker(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    item = next(i for i in skills.discover()[0] if i.folder.name == "workbook_check")
    skills.toggle(item)
    return skills.discover(enabled_only=True)[0][0]


def setup_plan(queries, goal="对比 A.xlsx、B.xlsx、C.xlsx、D.xlsx", **other):
    plan = Plan(goal)
    plan.confirm = AsyncMock(return_value=True)
    policy = TaskPolicy("auto", goal, True)
    replies = [dict(steps=["核验文件", "汇总"], completed=0, tool=1, read_queries=queries, **other),
               dict(steps=["核验文件", "汇总"], completed=1)]
    llm = NS(initial_task=AsyncMock(side_effect=AssertionError("no fast path")),
             reflect_low_thinking=AsyncMock(side_effect=[NS(content=json.dumps(r)) for r in replies]))
    runtime = NS(policy=policy, llm=llm, _emit=AsyncMock(), _resume_event=asyncio.Event())
    runtime._resume_event.set()
    return plan, runtime


@pytest.mark.parametrize("mode", ["standard", "deep", "auto", "autonomous"])
def test_explicit_read_of_normal_workbook_needs_no_per_file_grant(checker, mode):
    plan = Plan("核验月报.xlsx、机密月报.xlsx")
    rt = NS(policy=TaskPolicy(mode, plan.goal, True))
    assert plan.automatic_read(rt, checker, "月报.xlsx")
    assert not plan.automatic_read(rt, checker, "机密月报.xlsx")
    assert not plan.automatic_read(rt, checker, "其他.xlsx")
    assert not plan.automatic_read(rt, replace(checker, enabled=False), "月报.xlsx")
    assert not Plan("核验月报.xlsx，请保密").automatic_read(rt, checker, "月报.xlsx")
    plan.supplement("这是机密文件，核验月报.xlsx")
    assert not plan.automatic_read(rt, checker, "月报.xlsx")


def test_bounded_ordered_checks(checker, monkeypatch):
    async def run():
        queries = ["A.xlsx", "B.xlsx|2", "C.xlsx", "D.xlsx"]
        plan, runtime = setup_plan(queries)
        active = peak = 0
        release_first = asyncio.Event()
        finished = []

        async def read(request, llm, *, confirmed):
            nonlocal active, peak
            assert confirmed and plan.confirm.await_count == 0
            item, query = request
            assert item == checker
            active += 1
            peak = max(peak, active)
            if query == queries[0]:
                await asyncio.wait_for(release_first.wait(), 3)
            elif query == queries[-1]:
                release_first.set()
            finished.append(query)
            active -= 1
            return json.dumps({"通过": True, "逐行证据": ["private"], "行": query}), []

        monkeypatch.setattr(skills, "run_skill", read)
        await plan.advance(runtime, allow_first_action=True)
        assert not plan.denied, plan.status
        assert finished[-1] == queries[0] and peak == 2
        assert plan.calls == runtime.policy.tool_progress == 4
        assert list(plan.checks) == queries
        assert [r["query"] for r in plan.results] == queries
        assert all(plan.checks[q]["行"] == q for q in queries)
        assert "private" not in plan.context()
        assert "read_queries" in runtime.llm.reflect_low_thinking.await_args.args[0][0]["content"]

    asyncio.run(run())


@pytest.mark.parametrize("case", ["duplicate", "over_limit", "path", "unknown", "mixed", "visible",
                                  "rejected", "revoked", "budget", "already_checked", "suffix", "capture_after"])
def test_batch_rejected_before_dispatch(checker, monkeypatch, case):
    async def run():
        queries = dict(duplicate=["A.xlsx", "a.xlsx|2"], over_limit=["A.xlsx"] * 5,
                       path=["A.xlsx", "../B.xlsx"], unknown=["A.xlsx", "Other.xlsx"])
        plan, runtime = setup_plan(queries.get(case, ["A.xlsx", "B.xlsx"]),
                                   capture_after="截图" if case == "capture_after" else "",
                                   query="edit" if case == "mixed" else "")
        if case == "visible":
            plan.goal += "，全程可见"
        if case == "suffix":
            plan.goal = "核验 财务A.xlsx 和 财务B.xlsx"
        if case in ("rejected", "revoked"):
            plan.automatic_read = lambda *_: False  # Exercise explicit per-operation grants.
        if case == "rejected":
            plan.confirm = AsyncMock(side_effect=[True, False])
        if case == "revoked":
            async def revoke(*args):
                skills.toggle(checker)
                return True
            plan.confirm = AsyncMock(side_effect=revoke)
        if case == "budget":
            runtime.policy.tool_limit = 1
        if case == "already_checked":
            plan.checks["a.xlsx"] = {"通过": True}
        monkeypatch.setattr(skills, "run_skill", AsyncMock())
        await plan.advance(runtime)
        assert plan.denied and plan.calls == 0
        skills.run_skill.assert_not_awaited()
        if case not in ("rejected", "revoked"):
            plan.confirm.assert_not_awaited()

    asyncio.run(run())


def test_only_host_verifier_can_batch(checker, tmp_path):
    from skydive_agent.agent.read_batch import _validate
    _validate(Plan("对比财务A.xlsx和财务B.xlsx"), checker, ["财务A.xlsx", "财务B.xlsx"])
    assert multiple_workbooks("核验工作簿 A.xlsx、B.XLSX")
    assert multiple_workbooks("Compare A.xlsx and B.xlsx.")
    assert not multiple_workbooks("A.xlsx 和 B.xlsx.exe")
    assert supports_batch(checker)
    assert not supports_batch(replace(checker, folder=tmp_path / "workbook_check"))
    assert not supports_batch(replace(checker, manifest=checker.manifest.model_copy(update={"command": "other.py"})))
    assert not supports_batch(replace(checker, enabled=False))


def test_cancel_reaps_all_and_drops_unfinished(checker, monkeypatch):
    async def run():
        first_pair = asyncio.Event()
        plan, runtime = setup_plan(["A.xlsx", "B.xlsx", "C.xlsx"])
        active = set()

        async def read(request, *args, **kwargs):
            active.add(request[1])
            if len(active) == 2:
                first_pair.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(request[1])

        monkeypatch.setattr(skills, "run_skill", read)
        task = asyncio.create_task(plan.advance(runtime))
        await asyncio.wait_for(first_pair.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert plan.calls == 2 and not active
        assert not plan.results and not plan.checks

    asyncio.run(run())


def test_revised_request_discards_late_results(checker, monkeypatch):
    async def run():
        plan, runtime = setup_plan(["A.xlsx", "B.xlsx"])
        async def read(request, *args, **kwargs):
            if request[1] == "B.xlsx":
                plan.supplement("改成只核验 C.xlsx")
            return json.dumps({"通过": True}), []
        monkeypatch.setattr(skills, "run_skill", read)
        with pytest.raises(asyncio.CancelledError):
            await plan.advance(runtime)
        assert not plan.results and not plan.checks

    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="real bundled Windows workbook MCP")
def test_real_parallel_workbook_check(checker):
    from openpyxl import Workbook

    folder = skills.home() / "workbooks"
    folder.mkdir()
    names = [uuid.uuid4().hex + ".xlsx" for _ in range(2)]
    for count, name in enumerate(names, start=1):
        book = Workbook()
        book.active.append(["名称", "价格"])
        for n in range(count):
            book.active.append([str(n), n + 1])
        book.save(folder / name)
        book.close()
    plan, runtime = setup_plan(names, "对比 " + "、".join(names))
    asyncio.run(plan.advance(runtime))
    assert not plan.denied, plan.status
    assert [r["数据行"] for r in plan.checks.values()] == [1, 2]
    assert not plan.final_check()
