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
        rt = runtime({})
        rt.llm.reflect_low_thinking = AsyncMock(return_value=NS(content=json.dumps(
            dict(observations=['已找到明细', '已核对金额'], missing='', blocked=False))))
        assert asyncio.run(plan.review(rt, '结果明细', None, '')) == ('', False)
        folder = guides.learn(plan, "completed")
        names.append(folder.name)
        raw = (folder / "SKILL.md").read_text("utf8")
        assert "内部客户甲" not in raw and "secret" not in raw
        assert "搜索 → 验证、价格" in raw
        assert guides.learn(plan, "completed") is None
        plan.updates.append('重新核对')
        assert not plan.verified_for_learning()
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


def learned():
    plan = Plan('搜索并比较价格')
    plan.operations = ['PrivateTenant.lookup', 'PrivateTenant.compare']
    plan.steps = ['搜索价格', '比较价格']
    rt = runtime({})
    rt.llm.reflect_low_thinking = AsyncMock(return_value=NS(content=json.dumps(
        dict(observations=['已找到明细', '已核对金额'], missing='', blocked=False))))
    assert asyncio.run(plan.review(rt, '结果明细', None, '')) == ('', False)
    folder = guides.learn(plan, 'completed')
    return plan, folder / 'SKILL.md'


def test_local_review_revoke_delete_and_relearn():
    plan, path = learned()
    assert 'PrivateTenant' not in path.read_text('utf8')
    item, = guides.discover()[0]
    assert not item.enabled and '比较' in guides.preview(item)
    tools.toggle(item)
    approved, = guides.discover(enabled_only=True)[0]
    assert guides.load(approved) == guides.preview(approved)
    guides.delete_learned(approved)
    assert not path.exists() and not guides.discover()[0]
    assert approved.key not in tools.approvals()
    assert guides.learn(plan, 'completed') == path.parent
    assert not guides.discover(enabled_only=True)[0]
    with pytest.raises(tools.SkillError):
        guides.load(approved)


@pytest.mark.parametrize('case', ['edited', 'extra', 'manual'])
def test_delete_protects_unrelated_or_edited_guides(case):
    path = install('learned-0123456789abcdef', 'original') if case == 'manual' else learned()[1]
    item, = guides.discover()[0]
    if case == 'edited':
        path.write_text(path.read_text('utf8')+'changed', encoding='utf8')
    if case == 'extra':
        (path.parent / 'note.txt').write_text('user note', encoding='utf8')
    with pytest.raises(tools.SkillError):
        guides.delete_learned(item)
    assert path.exists()


def test_revoke_during_model_reply_blocks_format_retry_and_old_plan():
    install('outline', 'UNIQUE_OUTLINE')
    item, = guides.discover()[0]
    plan = Plan('整理会议纪要')
    plan.guides['outline'] = item
    rt = runtime({})
    calls = []

    async def reply(messages):
        calls.append(str(messages))
        if len(calls) == 1:
            tools.toggle(item)
            return NS(content='invalid')
        return NS(content=json.dumps(dict(steps=['check'], completed=0)))

    rt.llm.reflect_low_thinking = reply
    asyncio.run(plan.advance(rt))
    assert 'UNIQUE_OUTLINE' in calls[0]
    assert len(calls) == 1 and not plan.guides and plan.denied


def test_local_review_requires_matching_digest_and_confirmation(monkeypatch):
    from unittest.mock import Mock
    from windows.companion import Companion
    from windows.liquid_panel import LiquidPanel, skill_id
    _, path = learned()
    item, = guides.discover()[0]
    panel = object.__new__(LiquidPanel)
    view = panel.view = object.__new__(Companion)
    view.root, view.preview, view.skills, view.reload_skills = None, False, [item], Mock()
    confirm = Mock(side_effect=[False, True, False, True, True])
    monkeypatch.setattr('tkinter.messagebox.askyesno', confirm)
    panel.live_action('reviewDraft', dict(id=skill_id(item), digest='outdated'))
    confirm.assert_not_called()
    for exists in (True, True, False):
        panel.live_action('reviewDraft', dict(id=skill_id(item), digest=item.digest))
        assert path.exists() is exists
    view.reload_skills.assert_called_once()


def test_completion_label_is_not_learning_evidence():
    plan = Plan('搜索并比较价格')
    plan.operations = ['browse', 'compare']
    plan.steps = ['搜索价格', '比较价格']
    assert guides.learn(plan, 'completed') is None
    assert not guides.discover()[0]


def test_windows_history_retains_verdict_not_private_payloads(tmp_path):
    from test_task_recovery import session, Fake
    from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

    async def run():
        s = await session(tmp_path, Fake())
        try:
            h = s.runtime.history
            sample = 'PrivateTenant-example'
            h.log_user_input('不要记录 ' + sample, source='voice')
            raw = f'type "{sample}"'
            result = ActionResult(ActionCommand('type', {'text':sample}, raw), ok=True, effect_verified=True)
            h.log_actions(1, raw, [result], outcome='executed')
            h.log_bash(sample, exit_code=0, elapsed_ms=2, stdout=sample, stderr=sample)
            frame = h.save_frame(ScreenFrame(b'private-frame-example', 10, 10, 1))
            assert frame.jpeg_bytes == b'private-frame-example' and not frame.saved_path
            s.runtime.layers.save('不要记录 ' + sample)
            s.runtime.shelf.make('不要记录 ' + sample, 'auto')
            s.runtime.shelf.before('提交 ' + sample, sample, external=True)
            s.runtime.shelf.finish(False, 'paused')
            from skydive_agent.agent.tasks import TaskShelf
            reopened = TaskShelf(h.session_dir / 'tasks.sqlite3')
            try:
                job, = reopened.available()
                assert job['external_pending'] and job['inflight'] and sample not in str(job)
                s._start_task = AsyncMock()
                await s.resume_job(job['id'], checked=True)
                s._start_task.assert_not_awaited()
            finally:
                reopened.close()
            disk = b''.join(p.read_bytes() for p in h.session_dir.rglob('*') if p.is_file())
            assert sample.encode() not in disk and b'private-frame-example' not in disk
            events = [json.loads(line) for line in h.events_path.read_text('utf8').splitlines()]
            step, = [e for e in events if e['kind'] == 'fast_action']
            assert step['outcome'] == 'executed' and step['results'][0]['effect_verified']
            assert not h.build_startup_digest()
        finally:
            await s.runtime.aclose()
            await s.base_runtime.aclose()

    asyncio.run(run())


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
