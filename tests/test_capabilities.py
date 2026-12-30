"""Offline end-to-end MCP checks with synthetic data only."""
import asyncio
import json
import sys
from io import BytesIO
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from skydive_agent import windows_skills as skills
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.tasks import TaskShelf
from skydive_agent.desktop_skills import InputError, workbook_check
from skydive_agent.desktop_skills.browser_view import visible_controls


def control(role, name="", children=(), private=False, hidden=False):
    return NS(ControlTypeName=role+"Control", Name=name, IsPassword=private, IsOffscreen=hidden,
              GetChildren=lambda:children, BoundingRectangle=NS(left=-500, top=30, right=-320, bottom=90))


def test_visible_only_no_secrets():
    doc = control("Document", children=[
        control("Edit", "secret", [control("Text", "nested secret")]),
        control("Text", "hidden", hidden=True), control("Button", "secret", private=True),
        control("Hyperlink","笔记本电脑"), control("Text","价格 4899")])
    root = control("Window", children=[control("Text","other tab"), doc])
    rows = visible_controls(root, "")
    assert len(rows) == 2 and "-500" in rows[0] and "价格" in rows[1]
    assert visible_controls(root, "电脑") == rows[:1]


def workbook(broken=False, third_column="推荐理由"):
    xl = pytest.importorskip("openpyxl")
    from openpyxl.drawing.image import Image as Drawing
    book = xl.Workbook()
    sheet = book.active
    sheet.append(["型号","价格",third_column,"截图"])
    for i in range(5):
        sheet.append([f"电脑{i}", 5100 if broken and i == 0 else 4800+i, "轻便", None])
        if broken and i == 3:
            continue
        image = BytesIO()
        Image.new("RGB", (64,40), (10 if broken else 20*i, 80, 90)).save(image,"PNG")
        sheet.add_image(Drawing(image), f"D{i+2}")
    data = BytesIO()
    book.save(data)
    return data.getvalue()


def test_no_implicit_recommendation_column():
    report = workbook_check.audit(workbook(third_column="备注"), 5, 5000, True)
    assert report["通过"] and not report["理由完整"]
    checks = {"目录.xlsx|5|5000|配图": report}
    goal = "生成Excel，五条记录，单价不超过5000，配图"
    assert not workbook_check.verify(workbook_check.requirements(goal), checks, [])
    assert "理由" in workbook_check.verify(workbook_check.requirements(goal + "，包含理由"), checks, [])


def test_bad_sheet():
    report = workbook_check.audit(workbook(True), 5, 5000, True)
    errors = "".join(report["问题"])
    assert not report["通过"]
    assert all(s in errors for s in ("第2行价格","第5行缺少","图片重复"))


@pytest.mark.parametrize("bad",["../file.xlsx","C:\\test.xlsx","a.xlsx:secret.xlsx","NUL.xlsx","f.csv"])
def test_file_boundary(bad):
    with pytest.raises(InputError):
        workbook_check.locate(bad)


def test_mcp_and_checkpoint(tmp_path, monkeypatch):
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows MCP process")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = skills.home()/"workbooks"/"synthetic.xlsx"
    path.parent.mkdir(parents=True)
    path.write_bytes(workbook(True))
    item = next(s for s in skills.discover()[0] if s.manifest.id=="workbook_check")
    skills.toggle(item)
    item, query = skills.match("/checkxlsx synthetic.xlsx|5|5000|配图")
    assert skills.capability(item) == "verify"
    assert skills.capability(NS(folder=tmp_path/"workbook_check", manifest=item.manifest))=="act"
    with pytest.raises(skills.SkillError, match="授权"):
        asyncio.run(skills.run_skill((item,query), None))
    def run():
        return asyncio.run(skills.run_skill((item,query),None,confirmed=True))[0]
    plan = Plan("生成电脑.xlsx")
    plan.bind_verifier(skills.verification_skill(skills.discover()[0]))
    assert plan.verifier is workbook_check
    plan.record_check(query,run())
    assert plan.failed_check()
    plan.results = [{"result":str(i)} for i in range(12)]
    shelf = TaskShelf(tmp_path/"tasks.db")
    try:
        shelf.make(plan.goal, "deep")
        shelf.snapshot(plan,None)
        shelf.finish(False,"test")
        back = Plan(plan.goal)
        back.restore(shelf.available()[0])
        back.bind_verifier(skills.verification_skill(skills.discover()[0]))
        assert back.failed_check()==plan.failed_check()
        assert len(back.results)==6
        path.write_bytes(workbook())
        back.record_check(query,run())
        assert not back.failed_check() and back.checks[query]["配图行"]==5
        back.supplement("预算改为 4900")
        assert back.failed_check()
        back.record_check(query.replace("5000", "4900"), json.dumps(workbook_check.audit(path.read_bytes(), 5, 4900, True)))
        assert not back.failed_check()
    finally:
        shelf.close()


def test_visible_work_limits_tools_to_reviewed_readers(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA",str(tmp_path))
    for item in skills.discover()[0]:
        if item.manifest.id in {"browser_view","workbook_check","clipboard"}:
            skills.toggle(item)
    llm = NS(reflect_low_thinking=AsyncMock(return_value=NS(content='{"steps":["核对"],"completed":0}')))
    runtime = NS(llm=llm, _emit=AsyncMock())
    asyncio.run(Plan("读取网页控件，每一步都要展示").advance(runtime))
    data = llm.reflect_low_thinking.await_args.args[0][-1]["content"]
    catalog = json.loads(data.split("\nMCP: ")[-1])
    assert {t["role"] for t in catalog} == {"observe","verify"}


def test_artifact_change_invalidates_success(tmp_path, monkeypatch):
    from openpyxl import Workbook
    monkeypatch.setattr(workbook_check, "roots", lambda: [tmp_path])
    path = tmp_path / "result.xlsx"
    book = Workbook()
    book.active.append(["名称", "价格"])
    book.active.append(["测试", 4500])
    book.save(path)
    plan = Plan("创建 Excel，价格不超过5000元")
    plan.bind_verifier(workbook_check)
    query = "result.xlsx|1|5000"
    plan.record_check(query, json.dumps(workbook_check.workbook_check(query)))
    assert not plan.final_check()
    book.active["B2"] = 5500
    book.save(path)
    book.close()
    assert plan.final_check() and plan.checks[query]["stale"]
    plan.record_check(query, json.dumps(workbook_check.workbook_check(query)))
    assert plan.final_check()


@pytest.mark.parametrize("scenario", ["denied", "budget", "disabled", "failed", "unknown", "ambiguous", "valid"])
def test_completion_does_not_replay_tools(tmp_path, monkeypatch, scenario):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "workbook_check"))
    checker = next(i for i in skills.discover()[0] if i.enabled)
    goal = "生成工作簿" if scenario == "unknown" else "生成工作簿“交付.xlsx”"
    if scenario == "ambiguous":
        goal += "和“备份.xlsx”"
    plan = Plan(goal)
    plan.bind_verifier(workbook_check)
    plan.check_tool = checker
    plan.confirm = AsyncMock(return_value=False)
    policy = NS(allow_tool=lambda calls: scenario != "budget")
    rt = NS(cfg=NS(agent=NS(dry_run=False)), policy=policy, _resume_event=asyncio.Event())
    rt._resume_event.set()
    if scenario == "disabled":
        skills.toggle(checker)
    if scenario in ("failed", "valid"):
        plan.checks["交付.xlsx"] = {"通过": scenario == "valid"}
        monkeypatch.setattr(workbook_check, "unchanged", lambda *args: True)
    invoke = AsyncMock()
    monkeypatch.setattr(skills, "run_skill", invoke)
    issue = asyncio.run(plan.verify_completion(rt))
    assert bool(issue) == (scenario != "valid")
    assert plan.confirm.await_count == int(scenario == "denied")
    assert plan.calls == 0
    invoke.assert_not_awaited()


@pytest.mark.parametrize("changed", [True, False])
def test_resume_checks_before_planning(tmp_path, monkeypatch, changed):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(i for i in skills.discover()[0] if i.manifest.id == "workbook_check"))
    plan = Plan("生成工作簿“补齐.xlsx”，2行数据")
    query = "补齐.xlsx|2"
    plan.restore(dict(pending_recheck=query, checks={query: {"通过": False, "数据行": 1}},
                      review_feedback={"missing": "缺一行"}))
    plan.confirm = AsyncMock(return_value=True)
    monkeypatch.setattr(workbook_check, "unchanged", lambda q, r: r["通过"] or not changed)
    monkeypatch.setattr(skills, "run_skill", AsyncMock(return_value=('{"通过":true,"数据行":2}', [])))
    async def propose(messages):
        assert not plan.pending_recheck and plan.checks[query]["通过"]
        return NS(content='{"steps":["核对结果"],"completed":0}')
    model = NS(reflect_low_thinking=AsyncMock(side_effect=propose))
    rt = NS(cfg=NS(agent=NS(dry_run=False)), policy=None, _resume_event=asyncio.Event(),
            shelf=None, llm=model, _emit=AsyncMock())
    rt._resume_event.set()
    asyncio.run(plan.advance(rt))
    assert plan.denied == (not changed)
    assert not plan.planner_fallbacks
    assert model.reflect_low_thinking.await_count == plan.confirm.await_count == int(changed)


@pytest.mark.parametrize("goal,query,allowed", [
    ("生成工作簿“交付.xlsx”，2行数据，单价不超过200元", "交付.xlsx|2|200", True),
    ("生成工作簿“交付.xlsx”，2行数据，单价不超过200元", "交付.xlsx|1|100", False),
    ("生成工作簿“交付.xlsx”，禁止读取", "交付.xlsx", False),
    ("生成工作簿“交付.xlsx”和“其他.xlsx”", "交付.xlsx", False),
    ("生成工作簿“交付.xlsx”", "其他.xlsx", False),
    ("不要生成工作簿“交付.xlsx”", "交付.xlsx", False),
    ("生成工作簿“交付.xlsx”，再打开另一个文件", "交付.xlsx", False),
])
def test_only_an_explicit_output_can_be_verified_automatically(goal, query, allowed):
    criteria = workbook_check.requirements(goal)
    assert workbook_check.explicit_output(criteria, goal, query) == allowed


def test_completion_reuses_target_with_latest_constraints():
    plan = Plan("生成工作簿，预算500元，3行数据，含配图")
    plan.bind_verifier(workbook_check)
    plan.checks["报价.xlsx|3|500|配图"] = {"通过": True}
    plan.supplement("预算改为400元，不要配图")
    query = workbook_check.pending_query(plan.criteria, plan.checks, plan.goal, plan.updates)
    assert query == "报价.xlsx|3|400"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows stdio verifier")
@pytest.mark.parametrize("rows, expected", [(2, "completed"), (1, "paused")])
def test_completion_uses_missing_check_once(tmp_path, monkeypatch, rows, expected):
    from openpyxl import Workbook
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.policy import TaskPolicy
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig, VADConfig
    from skydive_agent.llm.client import LLMCallResult

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    file = skills.home() / "workbooks" / "交付验收样本.xlsx"
    file.parent.mkdir(parents=True)
    book = Workbook()
    book.active.append(["名称", "价格"])
    for i in range(rows):
        book.active.append([f"样本{i}", 100])
    book.save(file)
    book.close()
    original = file.read_bytes()
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "workbook_check"))

    class Model:
        last_usage = {}
        last_ttft_ms = 0
        reflect_low_thinking = AsyncMock(side_effect=[
            LLMCallResult('{"steps":["交付"],"completed":0,"tool":0}'),
            LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}'),
            LLMCallResult('{"observations":["已核对两行数据和单价"],"missing":"","blocked":false}')])

        async def stream_fast_action(self, messages):
            yield 'done "finished"\n'

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = cfg.agent.dry_run = False
        cfg.agent.device_target = "windows"
        rt = SkyDiveRuntime(cfg, llm=Model(), asr=MockASR(), executor=DryRunExecutor())
        goal = f"生成工作簿“{file.name}”，2行数据，单价不超过200元"
        try:
            await rt.begin_policy(TaskPolicy("standard", goal, True), goal)
            plan = rt.plan = Plan(goal)
            plan.confirm = AsyncMock(return_value=True)
            result = await rt.submit_text(goal, wait=True)
            assert result["status"] == expected, result["last_reflection"]
            # The built-in verifier only reads this named, non-sensitive workbook.
            # Standard mode must still verify exactly once without interrupting the user.
            assert plan.calls == 1
            plan.confirm.assert_not_awaited()
            assert plan.checks[file.name + "|2|200"]["数据行"] == rows
            assert file.read_bytes() == original
            # A failed file check must stop before the upstream milestone review.
            assert Model.reflect_low_thinking.await_count == (3 if rows == 2 else 2)
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows stdio verifier")
@pytest.mark.parametrize("effect, expected", [
    ("append", "completed"), ("unchanged", "paused"), ("deny_recheck", "paused"),
])
def test_repair_missing_rows(tmp_path, monkeypatch, effect, expected):
    from openpyxl import Workbook, load_workbook
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.policy import TaskPolicy
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig, VADConfig
    from skydive_agent.llm.client import LLMCallResult

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    file = skills.home() / "workbooks" / "补齐.xlsx"
    file.parent.mkdir(parents=True)
    book = Workbook()
    book.active.append(["名称", "价格"])
    book.active.append(["原始", 100])
    book.save(file)
    book.close()
    skills.toggle(next(i for i in skills.discover()[0] if i.manifest.id == "workbook_check"))

    class Model:
        last_usage = {}
        last_ttft_ms = 0
        turns = 0

        async def reflect_low_thinking(self, messages):
            system = messages[0]["content"]
            if system.startswith("Plan a desktop"):
                return LLMCallResult('{"steps":["交付"],"completed":0}')
            if system.startswith("Audit the desktop"):
                return LLMCallResult('{"observations":["两行已确认"],"missing":"","blocked":false}')
            return LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}')

        async def stream_fast_action(self, messages):
            self.turns += 1
            if self.turns == 2:
                assert "还需补充1行" in str(messages[-1])
                if effect != "unchanged":
                    book = load_workbook(file)
                    book.active.append(["补充", 150])
                    book.save(file)
                    book.close()
            yield 'done "完成"\n'

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = cfg.agent.dry_run = False
        cfg.agent.device_target = "windows"
        model = Model()
        rt = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=DryRunExecutor())
        goal = "生成工作簿“补齐.xlsx”，2行数据，单价不超过200元"
        try:
            await rt.begin_policy(TaskPolicy("auto", goal, True), goal)
            plan = rt.plan = Plan(goal)
            if effect == "deny_recheck":
                # Simulate the user withdrawing the grant after the initial read.
                plan.automatic_read = lambda *_: not plan.checks
            plan.confirm = AsyncMock(return_value=False)
            result = await rt.submit_text(goal, wait=True)
            assert result["status"] == expected, result.get("error") or result.get("last_reflection")
            assert model.turns == 2 and plan.repairs == 1
            assert plan.confirm.await_count == int(effect == "deny_recheck")
            assert plan.calls == (2 if effect == "append" else 1)
            assert plan.checks["补齐.xlsx|2|200"]["通过"] == (effect == "append")
            book = load_workbook(file)
            assert book.active["A2"].value == "原始"
            book.close()
        finally:
            await rt.aclose()
    asyncio.run(run())


def test_failed_check_blocks_model_success(tmp_path):
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig, VADConfig
    from skydive_agent.llm.client import LLMCallResult
    from skydive_agent.agent.runtime import SkyDiveRuntime

    class Model:
        last_usage = {}
        last_ttft_ms = 0

        async def stream_fast_action(self, messages):
            yield 'done "all good"\n'

        async def reflect_low_thinking(self, messages):
            return LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}')

        async def aclose(self):
            pass

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        cfg.agent.dry_run = True
        cfg.agent.device_target = "windows"
        runtime = SkyDiveRuntime(cfg, llm=Model(), asr=MockASR(), executor=DryRunExecutor())
        plan = runtime.plan = Plan("交付表格")
        plan.advance = AsyncMock()
        plan.record_check("电脑.xlsx|5", '{"通过":false,"问题":["只有四行"]}')
        try:
            result = await runtime.submit_text(plan.goal)
            assert result["status"] == "paused"
            assert "只有四行" in result["last_reflection"]["next_action_plan"]
            assert result["outcome_stage"] == "file_check"
        finally:
            await runtime.aclose()
    asyncio.run(run())
