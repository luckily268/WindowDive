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
    _validate(Plan('Compare "Q1 results.xlsx" and "Q2 results.xlsx".'), checker,
              ["Q1 results.xlsx", "Q2 results.xlsx"])
    with pytest.raises(skills.SkillError):
        _validate(Plan("核验 A.xlsx；不要读取B.xlsx、C.xlsx"), checker, ["A.xlsx", "C.xlsx"])
    assert multiple_workbooks("核验工作簿 A.xlsx、B.XLSX")
    assert multiple_workbooks("Compare A.xlsx and B.xlsx.")
    assert not multiple_workbooks("A.xlsx 和 B.xlsx.exe")
    assert supports_batch(checker)
    assert not supports_batch(replace(checker, folder=tmp_path / "workbook_check"))
    assert not supports_batch(replace(checker, manifest=checker.manifest.model_copy(update={"command": "other.py"})))
    assert not supports_batch(replace(checker, enabled=False))


@pytest.mark.parametrize("case", ["recovers", "timeout", "manual", "budget", "invalid", "unavailable"])
def test_batch_only_retries_missing_automatic_reads(checker, monkeypatch, case):
    async def run():
        queries = ["A.xlsx", "B.xlsx|2", "C.xlsx"]
        plan, runtime = setup_plan(queries)
        if case == "manual":
            plan.automatic_read = lambda *_: False
        if case == "budget":
            runtime.policy.tool_limit = len(queries)
        calls = []

        async def read(request, llm, *, confirmed):
            assert confirmed
            query = request[1]
            calls.append(query)
            if query == queries[1]:
                if case == "invalid":
                    return "truncated", []
                if case == "unavailable":
                    raise skills.SkillError("unavailable")
                if case != "recovers" or calls.count(query) == 1:
                    raise TimeoutError
            return json.dumps({"通过": query != queries[2]}), []

        monkeypatch.setattr(skills, "run_skill", read)
        await plan.advance(runtime)
        retry = case in ("recovers", "timeout")
        expected = queries if case == "recovers" else [queries[0], queries[2]]
        assert sorted(calls[:3]) == queries
        assert calls[3:] == ([queries[1]] if retry else [])
        assert plan.calls == len(calls)
        assert plan.confirm.await_count == (3 if case == "manual" else 0)
        assert plan.denied == (case != "recovers")
        assert list(plan.checks) == expected
        assert plan.checks[queries[2]]["通过"] is False
        assert [r["query"] for r in plan.results] == expected
        assert runtime.policy.tool_progress == len(expected)
        if plan.denied:
            assert queries[1] in plan.status

    asyncio.run(run())


@pytest.mark.parametrize("case", ["intact", "changed", "disabled", "revised", "missing_again"])
def test_resume_partial_read_batch_rechecks_only_outstanding_files(checker, tmp_path, monkeypatch, case):
    from skydive_agent.agent.tasks import TaskShelf
    from skydive_agent.desktop_skills import workbook_check
    from openpyxl import Workbook

    queries = ["A.xlsx", "B.xlsx"]
    folder = skills.home() / "workbooks"
    folder.mkdir()
    monkeypatch.setattr(workbook_check, "roots", lambda: [folder])

    def save(name, rows):
        book = Workbook()
        book.active.append(["名称"])
        for i in range(rows):
            book.active.append([f"item {i}"])
        book.save(folder / name)
        book.close()

    save("A.xlsx", 1)
    save("B.xlsx", 1)
    calls = []

    async def read(request, llm, *, confirmed):
        assert confirmed
        name = request[1]
        calls.append(name)
        if name == "B.xlsx" and (calls.count(name) == 1 or case == "missing_again"):
            raise skills.SkillError("unavailable")
        return json.dumps(workbook_check.workbook_check(name)), []

    async def run():
        monkeypatch.setattr(skills, "run_skill", read)
        plan, runtime = setup_plan(queries, "核验 A.xlsx、B.xlsx")
        shelf = runtime.shelf = TaskShelf(tmp_path / "resume.db")
        try:
            shelf.make(plan.goal, "auto")
            await plan.advance(runtime)
            assert plan.denied and list(plan.checks) == ["A.xlsx"]
            shelf.finish(False, "interrupted")
            job, = shelf.available()
            restored = Plan(plan.goal)
            restored.restore(job)
            shelf.claim(job)
            restored.confirm = AsyncMock(return_value=False)
            if case == "changed":
                save("A.xlsx", 2)
            elif case == "disabled":
                skills.toggle(checker)
            elif case == "revised":
                restored.supplement("取消核验 B.xlsx，只说明当前进度")
            await restored.advance(runtime)
            expected = {"intact": ["B.xlsx"], "missing_again": ["B.xlsx"],
                        "changed": queries}.get(case, [])
            assert calls == queries + expected
            assert restored.calls == len(calls)
            assert runtime.llm.reflect_low_thinking.await_count <= 2
            if case in ("intact", "changed"):
                assert not restored.denied and not restored.final_check()
                assert restored.checks["A.xlsx"]["数据行"] == (2 if case == "changed" else 1)
            elif case != "revised":
                assert restored.denied and restored.failed_check()
            restored.confirm.assert_not_awaited()
        finally:
            shelf.close()

    asyncio.run(run())


@pytest.mark.parametrize("case", ["revoked", "cancelled", "revised"])
def test_batch_aborts_before_retry(checker, monkeypatch, case):
    async def run():
        plan, runtime = setup_plan(["A.xlsx", "B.xlsx"])
        runtime._cancel_event = asyncio.Event()

        async def read(request, llm, *, confirmed):
            if request[1] == "A.xlsx":
                return json.dumps({"通过": True}), []
            if case == "revoked":
                skills.toggle(checker)
            elif case == "cancelled":
                runtime._cancel_event.set()
            else:
                plan.supplement("改成只核验 C.xlsx")
            raise TimeoutError

        monkeypatch.setattr(skills, "run_skill", read)
        if case == "revoked":
            await plan.advance(runtime)
            assert plan.denied
        else:
            with pytest.raises(asyncio.CancelledError):
                await plan.advance(runtime)
        assert plan.calls == 2
        assert not plan.results and not plan.checks

    asyncio.run(run())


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
@pytest.mark.parametrize("recover", [False, True])
def test_real_parallel_workbook_check(checker, tmp_path, recover):
    from openpyxl import Workbook
    from skydive_agent.agent.tasks import TaskShelf

    folder = skills.home() / "workbooks"
    folder.mkdir()
    # Keep random filenames clear of the sensitive-number filter on resume.
    names = [uuid.uuid4().hex.translate(str.maketrans("0123456789", "ghijklmnop")) + ".xlsx" for _ in range(2)]
    for count, name in enumerate(names, start=1):
        book = Workbook()
        book.active.append(["名称", "价格"])
        for n in range(count):
            book.active.append([str(n), n + 1])
        book.save(folder / name)
        book.close()
    plan, runtime = setup_plan(names, "对比 " + "、".join(names))
    if recover:
        damaged = folder / names[1]
        original = damaged.read_bytes()
        damaged.write_bytes(b"incomplete")
        runtime.shelf = TaskShelf(tmp_path / "job.db")
        try:
            runtime.shelf.make(plan.goal, "auto")
            asyncio.run(plan.advance(runtime))
            assert plan.denied and plan.calls == 2 and list(plan.checks) == names[:1]
            runtime.shelf.finish(False, "interrupted")
        finally:
            runtime.shelf.close()
        damaged.write_bytes(original)
        runtime.shelf = TaskShelf(tmp_path / "job.db")
        try:
            job, = runtime.shelf.available()
            runtime.shelf.claim(job)
            plan = Plan(job["goal"])
            plan.restore(job)
            asyncio.run(plan.advance(runtime))
            assert plan.calls == 3 and not plan.pending_batch
        finally:
            runtime.shelf.close()
    else:
        asyncio.run(plan.advance(runtime))
    assert not plan.denied, plan.status
    assert [r["数据行"] for r in plan.checks.values()] == [1, 2]
    assert not plan.final_check()
