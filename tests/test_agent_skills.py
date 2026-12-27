"""Offline planning experiments with a temporary installed-skill directory."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from skydive_agent import agent_skills as guides, windows_skills as tools
from skydive_agent.agent.planner import Plan


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))


def install(name, body, *, enable=True):
    folder = tools.home() / "skills" / name
    folder.mkdir(parents=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\nname: {name}\ndescription: Guide for {name}\n---\n{body}", encoding="utf8")
    if enable:
        item = next(g for g in guides.discover()[0] if g.manifest.name == name)
        tools.toggle(item)
    return path


def runtime(*proposals):
    replies = [NS(content=json.dumps(dict(steps=["check"], completed=0, **p))) for p in proposals]
    return NS(_emit=AsyncMock(), llm=NS(reflect_low_thinking=AsyncMock(side_effect=replies)))


def test_learned_guides_compose_without_loading_unrelated_content():
    names = []
    for goal, ops in [("搜索并比较价格", ["browse", "compare"]),
                      ("整理为 Excel", ["create", "write"]),
                      ("提取会议行动项", ["read", "extract"])]:
        plan = Plan(goal + " 内部客户甲")
        plan.steps = ["搜索内部客户甲", "验证价格"]
        plan.operations = ops
        plan.results = [{"query": "secret file", "result": "secret output"}]
        folder = guides.learn(plan, "completed")
        names.append(folder.name)
        raw = (folder / "SKILL.md").read_text("utf8")
        assert "内部客户甲" not in raw and "secret" not in raw
        assert "搜索 → 验证、价格" in raw
        assert guides.learn(plan, "completed") is None
    examples, errors = guides.discover()
    assert not errors and len(examples) == len(names)
    for item in examples:
        assert not item.enabled
        tools.toggle(item)
    bodies = {g.manifest.name: guides.load(g) for g in guides.discover(enabled_only=True)[0]}
    for selected in (names[:2], names[2:]):
        rt = runtime(*[{"guide": name} for name in selected], {})
        plan = Plan("比较候选产品并整理为 Excel" if len(selected) == 2 else "提取会议行动项")
        asyncio.run(plan.advance(rt))
        assert list(plan.guides) == list(selected) and not plan.denied
        assert rt.llm.reflect_low_thinking.await_count == len(selected) + 1
        for index, call in enumerate(rt.llm.reflect_low_thinking.await_args_list):
            content = call.args[0][-1]["content"]
            for name in names:
                escaped = json.dumps(bodies[name], ensure_ascii=False)
                assert (escaped in content) == (name in selected[:index])


def test_no_learning_from_failure_or_opt_out():
    plan = Plan("搜索并比较价格")
    plan.operations = ["browse", "compare"]
    for status in ("paused", "error", "stopped", "max_steps"):
        assert guides.learn(plan, status) is None
    plan.checks["x"] = {"通过": False}
    assert guides.learn(plan, "completed") is None
    plan.checks.clear()
    plan.updates.append("别记住这次任务")
    assert guides.learn(plan, "completed") is None
    assert not guides.discover()[0]


def test_existing_standard_file():
    from pathlib import Path
    folder = Path(__file__).resolve().parents[1] / "plugin/skydive-computer-use/skills/skydive-computer-use"
    path = install(folder.name, "", enable=False)
    path.write_bytes((folder / "SKILL.md").read_bytes())
    found, errors = guides.discover()
    assert not errors and not found[0].enabled
    tools.toggle(found[0])
    assert "Skydive Computer Use" in guides.load(guides.discover()[0][0])


def test_progressive_disclosure_and_revocation():
    target = install("outline", "UNIQUE_OUTLINE")
    install("edit", "HIDDEN_BODY")
    install("private", "PRIVATE_BODY", enable=False)
    (target.parent / "scripts").mkdir()
    (target.parent / "scripts" / "demo.py").write_text("raise AssertionError")
    assert not any(t.folder == target.parent for t in tools.discover()[0])
    rt = runtime({"guide":"outline"}, {}, {})
    plan = Plan("整理会议纪要")
    asyncio.run(plan.advance(rt))
    first, second = [call.args[0][-1]["content"] for call in rt.llm.reflect_low_thinking.await_args_list]
    assert "Guide for outline" in first and "UNIQUE_OUTLINE" not in first
    assert "UNIQUE_OUTLINE" in second and "HIDDEN_BODY" not in second and "private" not in second
    assert not plan.calls and not plan.denied
    assert "UNIQUE_OUTLINE" not in plan.context()
    assert rt._emit.await_args.kwargs["guides"] == ["outline"]
    assert "UNIQUE_OUTLINE" not in str(rt._emit.await_args_list)
    item = plan.guides["outline"]
    target.write_text(target.read_text("utf8")+" changed", encoding="utf8")
    with pytest.raises(tools.SkillError):
        guides.load(item)
    asyncio.run(plan.advance(rt))
    assert not plan.guides and "UNIQUE_OUTLINE" not in rt.llm.reflect_low_thinking.await_args.args[0][-1]["content"]


@pytest.mark.parametrize("selection", [{"guide":"missing"}, {"guide":"outline","tool":1}])
def test_invalid_selection_never_invokes_a_tool(selection):
    install("outline", "notes")
    plan = Plan("整理会议纪要")
    plan.authorize = AsyncMock()
    asyncio.run(plan.advance(runtime(selection)))
    assert plan.denied and not plan.calls
    plan.authorize.assert_not_awaited()


def test_repeated_selection_stops():
    install("outline","notes")
    plan = Plan("整理会议纪要")
    rt = runtime({"guide":"outline"}, {"guide":"outline"})
    asyncio.run(plan.advance(rt))
    assert plan.denied and rt.llm.reflect_low_thinking.await_count == 2


def test_task_limit_and_amendment():
    for name in ("one", "two", "three"):
        install(name, "Instructions for " + name)
    plan = Plan("整理")
    rt = runtime({"guide":"one"}, {"guide":"two"}, {"guide":"three"})
    asyncio.run(plan.advance(rt))
    assert set(plan.guides) == {"one", "two"} and plan.denied
    assert "Instructions for three" not in rt.llm.reflect_low_thinking.await_args.args[0][-1]["content"]
    plan.supplement("改为校对")
    assert not plan.guides


def test_markdown_cannot_enable_an_executable():
    path = install("outline", "notes")
    (path.parent / "skill.json").write_text(json.dumps(dict(
        version=1, id="outline", name="outline", prefixes=["outline"], command="entry.py",
        tool="outline", arguments={}, output="text")), encoding="utf8")
    (path.parent / "entry.py").write_text("raise AssertionError")
    assert not guides.discover()[0]
    assert not next(s for s in tools.discover()[0] if s.folder == path.parent).enabled
    assert tools.match("outline") is None


def test_invalid_metadata_and_large_body_are_isolated():
    bad = install("wrong", "", enable=False)
    bad.write_text("---\nname: wrong\n---\ntest", encoding="utf8")
    install("huge","x"*(guides.MAX_BODY+1),enable=False)
    install("valid","ok")
    found, errors = guides.discover()
    assert len(found) == 1 and len(errors) == 2


@pytest.mark.parametrize("bad", [{"n":True},{"n":0},{"n":1,"extra":2},{}])
def test_managed_schema_validation(bad):
    schema = {"type":"object","properties":{"n":{"type":"integer","minimum":1}},
              "required":["n"],"additionalProperties":False}
    tools.validate_arguments(schema, {"n":1})
    with pytest.raises(tools.SkillError):
        tools.validate_arguments(schema,bad)


def test_duplicate_tool_names_and_distinct_service_ids(tmp_path):
    entry = {"name": "lookup", "inputSchema": {"type": "object"}}
    with pytest.raises(tools.SkillError):
        tools.tool_catalog([entry, entry])
    spec = NS(id="managed-mcp")
    first, second = [tools.Skill(tmp_path / name, spec, "hash", True) for name in ("one", "two")]
    assert first.panel_id != second.panel_id


def test_external_schema_reference_is_not_fetched():
    with pytest.raises(tools.SkillError):
        tools.validate_arguments({"$ref":"https://invalid.example/schema"}, {})
