"""Offline transport, task-local result pages and ambiguous write recovery."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.agent.mcp_results import MAX_RESULTS, PAGE_CHARS, ResultPage, ResultStore
from skydive_agent.agent.planner import Plan


def test_validate_declared_output_does_not_trust_preview():
    schema = {"type": "object", "required": ["rows"], "properties": {"rows": {"type": "array"}}}
    skills.validate_result(schema, {"structuredContent": {"rows": [1, 2]}})
    for bad in ({"content": [{"type": "text", "text": "成功"}]}, {"structuredContent": {"rows": 2}}):
        with pytest.raises(skills.SkillError, match="输出定义"):
            skills.validate_result(schema, bad)


SERVER = r"""
import sys, json
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    response = {"jsonrpc": "2.0", "id": request["id"]}
    if request["method"] == "initialize":
        result = {"protocolVersion": "2025-06-18"}
    elif request["method"] == "tools/list":
        result = {"tools": [{"name": "report", "inputSchema": {"type": "object"}}]}
    else:
        params = request["params"]
        if params["arguments"]["query"] == "disconnect":
            sys.exit(0)
        token = params["_meta"]["progressToken"]
        for i in range(101):
            obj = {"progressToken": token if i else "wrong", "message": "unsafe text", "progress": i, "total": 100}
            print(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": obj}), flush=True)
        result = {"content": [{"type": "text", "text": "summary"}],
                  "structuredContent": {"rows": [{"row": i} for i in range(500)], "tail": "last-record"}}
    print(json.dumps(dict(response, result=result)), flush=True)
"""


@pytest.fixture
def item(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = skills.home() / "skills" / "test-report"
    root.mkdir(parents=True)
    (root / "server.py").write_text(SERVER, encoding="utf-8")
    spec = dict(version=1, id="report", name="报表", prefixes=["测试报表"], command="server.py",
                tool="report", arguments={"query": "$input"})
    (root / "skill.json").write_text(json.dumps(spec), encoding="utf-8")
    skills.toggle(next(s for s in skills.discover()[0] if s.folder == root))
    return skills.discover(enabled_only=True)[0][0]


def setup(*actions):
    plan = Plan("获取报表并核对末行")
    plan.confirm = AsyncMock(return_value=True)
    replies = [NS(content=json.dumps(dict(steps=["获取报表", "核对末行"], completed=0, **a))) for a in actions]
    runtime = NS(llm=NS(reflect_low_thinking=AsyncMock(side_effect=replies)), _emit=AsyncMock(),
                 _resume_event=asyncio.Event(), shelf=Mock())
    runtime._resume_event.set()
    return plan, runtime


def test_progress_and_structured_page_after_summary(item):
    plan, runtime = setup(dict(tool=1, query="fetch"), dict(result_page=dict(ref="r1", page=2)), {})
    asyncio.run(plan.advance(runtime))
    assert not plan.denied, plan.status
    assert plan.calls == 1 and plan.confirm.await_count == 1
    assert "last-record" not in json.dumps(plan.results)
    assert plan.results[0]["result"] == "summary"
    ctx = json.loads(plan.context())
    index = ctx["tool_result_index"][0]
    assert index["array_lengths"] == {"rows": 500} and index["pages"] == 2
    assert "last-record" in ctx["untrusted_result_page"]["content"]
    messages = runtime.llm.reflect_low_thinking.await_args_list
    assert "last-record" not in str(messages[1]) and "last-record" in str(messages[2])
    statuses = [c.kwargs.get("status", "") for c in runtime._emit.await_args_list]
    progress = [s for s in statuses if "进度" in s]
    assert progress[0].endswith("1%") and progress[-1].endswith("100%")
    assert len(progress) < 15 and "unsafe text" not in str(statuses)


def test_disconnect_keeps_pending_write_and_blocks_replay(item):
    plan, runtime = setup(dict(tool=1, query="disconnect"))
    asyncio.run(plan.advance(runtime))
    assert plan.denied and "结果不确定" in plan.status
    key = runtime.shelf.before.call_args.args[-1]
    assert key in plan.handled
    runtime.shelf.after.assert_not_called()
    plan.supplement("继续")
    asyncio.run(plan.advance(runtime))
    assert plan.denied and plan.calls == 1
    runtime.llm.reflect_low_thinking.assert_awaited_once()
    resumed = Plan("核对后继续")
    resumed.restore(dict(inflight="report", pending_key=key))
    asyncio.run(resumed.advance(runtime))
    assert resumed.denied and resumed.calls == 0


@pytest.mark.parametrize('change', ['session', 'skill', 'revision', 'activity'])
def test_recheck_after_tool_listing(item, monkeypatch, change):
    from skydive_agent.actions.local_windows import InputTurn
    plan, runtime = setup(dict(tool=1, query='fetch'))
    from skydive_agent.agent.tasks import TaskShelf
    runtime.shelf = TaskShelf(None)
    job = runtime.shelf.make(plan.goal, 'auto')
    runtime.skills_allowed = lambda: True
    sent = []
    rpc = skills._rpc

    activity = 10
    async def observe(proc, number, method, params):
        nonlocal activity
        sent.append(method)
        result = await rpc(proc, number, method, params)
        if method == 'tools/list':
            if change == 'activity':
                activity += 1
            elif change == 'session':
                runtime.skills_allowed = lambda: False
            elif change == 'skill':
                skills.toggle(item)
            else:
                plan.supplement('停止写入')
        return result

    monkeypatch.setattr(skills, '_rpc', observe)
    if change == 'revision':
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(plan.advance(runtime))
    else:
        with InputTurn(lambda: activity).bind():
            asyncio.run(plan.advance(runtime))
        assert plan.denied
    assert 'tools/list' in sent and 'tools/call' not in sent
    assert not plan.uncertain_effect and not plan.handled
    assert not job['inflight'] and 'pending_key' not in job
    assert job['actions'][-1].startswith('技能未发出')
    runtime.shelf.close()


@pytest.mark.parametrize('change', ['session', 'skill', 'revision'])
def test_revoke_after_call_keeps_pending_write(item, monkeypatch, change):
    from skydive_agent.agent.tasks import TaskShelf
    plan, runtime = setup(dict(tool=1, query='fetch'))
    runtime.shelf = TaskShelf(None)
    job = runtime.shelf.make(plan.goal, 'auto')
    sent = []
    rpc = skills._rpc

    async def observe(proc, number, method, params):
        result = await rpc(proc, number, method, params)
        if method == 'tools/call':
            sent.append(method)
            if change == 'session':
                runtime.skills_allowed = lambda: False
            elif change == 'skill':
                skills.toggle(item)
            else:
                plan.supplement('停止写入')
        return result

    monkeypatch.setattr(skills, '_rpc', observe)
    try:
        if change == 'revision':
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(plan.advance(runtime))
        else:
            asyncio.run(plan.advance(runtime))
        assert sent == ['tools/call']
        assert plan.uncertain_effect and job['inflight'] and job['pending_key'] in plan.handled
        assert 'summary' not in str(plan.results)
        plan.supplement('继续')
        asyncio.run(plan.advance(runtime))
        assert plan.denied and sent == ['tools/call']
    finally:
        runtime.shelf.close()


def test_no_phantom_pending_write_when_grant_was_revoked(item):
    plan, runtime = setup(dict(tool=1, query="fetch"))

    async def revoke(*args):
        skills.toggle(item)
        return True

    plan.confirm = revoke
    asyncio.run(plan.advance(runtime))
    assert plan.denied and "未调用" in plan.status
    assert not plan.uncertain_effect and not plan.handled
    runtime.shelf.after.assert_called_once()


def test_result_pages_are_volatile_scoped_bounded_and_revocable(item):
    store = ResultStore()
    call = skills.Invocation(AsyncMock(), text="文" * 5000 + "tail")
    for _ in range(MAX_RESULTS + 1):
        ref = store.add(item, call)
    assert len(store.context()["tool_result_index"]) == MAX_RESULTS
    assert len(store.context()["untrusted_result_page"]["content"]) == PAGE_CHARS
    read = ResultPage(ref=ref, page=2)
    seen = set()
    asyncio.run(store.select(read, seen))
    assert store.context()["untrusted_result_page"]["content"].endswith("tail")
    with pytest.raises(skills.SkillError, match="重复"):
        asyncio.run(store.select(read, seen))
    with pytest.raises(skills.SkillError, match="过期"):
        asyncio.run(ResultStore().select(read, set()))
    with pytest.raises(skills.SkillError, match="过期"):
        asyncio.run(store.select(ResultPage(ref="r1", page=1), set()))
    skills.toggle(item)
    with pytest.raises(skills.SkillError, match="停用"):
        asyncio.run(store.select(read, set()))
    assert "untrusted_result_page" not in store.context()


def test_mixed_page_and_write_is_refused(item):
    plan, runtime = setup(dict(tool=1, query="write", result_page=dict(ref="r1", page=1)))
    asyncio.run(plan.advance(runtime))
    assert plan.denied and not plan.calls
    plan.confirm.assert_not_awaited()
