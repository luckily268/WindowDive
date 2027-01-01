"""G/H: observe a disposable receiver, independently of model and action receipts."""
import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from skydive_agent.agent import runtime
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ScreenFrame
from test_wd_receipts import base_runtime, connect, events, send


@pytest.mark.parametrize('case', ['refused', 'unrelated_change', 'confirmed'])
def test_draft_receiver(tmp_path, monkeypatch, case, record_property):
    from skydive_agent.types import ActionResult

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    draft = tmp_path / 'receiver.txt'

    async def run():
        base = base_runtime(tmp_path)
        session = await connect(base)
        session.client_capabilities.add('desktop_consent_v1')
        rt = session.runtime
        rt.cfg.agent.post_action_settle_ms = 0
        dispatched = []

        async def dispatch(cmd, frame):
            if cmd.verb == 'type':
                dispatched.append(cmd.args['text'])
                if case == 'confirmed':
                    draft.write_text(cmd.args['text'], encoding='utf8')
            return ActionResult(command=cmd, ok=True)

        async def capture(seq):
            changed = dispatched and case != 'refused'
            return ScreenFrame(b'after' if changed else b'before', 20, 20, seq)

        async def stream(messages):
            if not dispatched:
                yield 'type "sample"\n'
            yield 'done "ok"\n'

        async def verify(messages):
            ok = draft.exists() and draft.read_text(encoding='utf8') == 'sample'
            return LLMCallResult(json.dumps(dict(confirmed=ok, observation='sample' if ok else '')))

        rt.executor.execute = dispatch
        rt._fresh_frame_provider = capture
        rt.llm.stream_fast_action = stream
        rt.llm.verify_outcome = AsyncMock(side_effect=verify)
        rt.llm.reflect_low_thinking = AsyncMock(return_value=LLMCallResult(json.dumps(
            dict(task_completed=True, should_continue=False, next_action_plan=''))))
        try:
            await send(session, 'input.text.append', text='在当前编辑框输入 sample，只写草稿，不发送')
            result = await asyncio.wait_for(rt._active_task, 5)
            statuses = [e['outcome'] for e in events(session, 'task.outcome')]
            record_property('status', result['status'])
            record_property('outcomes', statuses)
            record_property('attempts', len(dispatched))
            assert dispatched == ['sample']
            assert draft.exists() == (case == 'confirmed')
            assert result['status'] == ('completed' if case == 'confirmed' else 'paused')
            assert statuses == [result['status']]
        finally:
            await rt.aclose()
            await base.aclose()

    asyncio.run(run())


@pytest.mark.parametrize('case', ['refused', 'lost_receipt', 'confirmed'])
def test_save_receiver(tmp_path, monkeypatch, case, record_property, pytestconfig):
    assert Path(runtime.__file__).resolve().is_relative_to(pytestconfig.rootpath.resolve() / 'src')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    receiver = tmp_path / 'receiver.jsonl'

    async def run():
        base = base_runtime(tmp_path)
        session = await connect(base)
        session.client_capabilities.add('desktop_consent_v1')
        rt = session.runtime
        rt.cfg.agent.post_action_settle_ms = 0
        execute = rt.executor.execute
        proposals = iter(['hotkey ctrl+s', 'hotkey ctrl+s', 'done "ok"'])

        async def dispatch(cmd, frame):
            if cmd.verb == 'hotkey' and case != 'refused':
                with receiver.open('a', encoding='utf8') as stream:
                    print(json.dumps(cmd.args['keys']), file=stream)
            return await execute(cmd, frame)

        async def capture(seq):
            await asyncio.sleep(.01)
            return ScreenFrame(b'saved' if case == 'confirmed' and receiver.exists() else b'original', 20, 20, seq)

        async def stream(messages):
            yield next(proposals, 'done "ok"') + '\n'

        async def approve(*args, checks):
            checks.append(lambda: True)
            return True

        rt.executor.execute = dispatch
        rt._fresh_frame_provider = capture
        rt._confirm_dispatch = approve
        rt.llm.stream_fast_action = stream
        ok = case == 'confirmed'
        reply = dict(confirmed=ok, task_completed=ok, observation='saved' if ok else '')
        rt.llm.verify_outcome = AsyncMock(return_value=LLMCallResult(json.dumps(reply)))
        # An optimistic generic reviewer is not an independent save receipt.
        rt.llm.reflect_low_thinking = AsyncMock(return_value=LLMCallResult(json.dumps(
            dict(task_completed=True, should_continue=False, next_action_plan=''))))
        try:
            await send(session, 'input.text.append', text='按下 Ctrl + S')
            result = await asyncio.wait_for(rt._active_task, 5)
            writes = [json.loads(line) for line in receiver.read_text().splitlines()] if receiver.exists() else []
            attempts = sum(cmd.verb == 'hotkey' for cmd in rt.executor.executed)
            statuses = [e['outcome'] for e in events(session, 'task.outcome')]
            for key, value in dict(attempts=attempts, writes=len(writes), status=result['status'],
                                   outcomes=statuses).items():
                record_property(key, value)
            assert attempts == 1
            assert writes == ([] if case == 'refused' else [['ctrl', 's']])
            assert result['status'] == ('completed' if ok else 'paused')
            assert statuses == [result['status']]
        finally:
            await rt.aclose()
            await base.aclose()

    asyncio.run(run())


@pytest.mark.parametrize('received', [True, False])
@pytest.mark.parametrize('origin', ['legacy_gui', 'legacy_tool', 'gui', 'tool'])
def test_checked_resume_is_not_resubmission(tmp_path, monkeypatch, received, origin, record_property):
    from skydive_agent.agent.tasks import TaskShelf
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    db = tmp_path / 'checkpoint.sqlite3'
    receiver = tmp_path / 'receiver.log'
    receiver.write_bytes(b'1' if received else b'')
    old = TaskShelf(db)
    job = old.make('按下 Ctrl + S', 'auto')
    tool = origin.endswith('tool')
    description, key = ('技能 · fixture', 'a' * 64) if tool else ('step · hotkey', '')
    if origin.startswith('legacy'):
        old.before(description, key)
        job.pop('external_pending', None)
    else:
        old.before(description, key, external=True)
    old.finish(False, '连接中断')
    old.db.close()

    async def run():
        base = base_runtime(tmp_path)
        session = await connect(base)
        rt = session.runtime
        rt.shelf.db.close()
        rt.shelf = TaskShelf(db)
        rt.cfg.agent.post_action_settle_ms = 0
        execute = rt.executor.execute
        proposals = iter(['hotkey ctrl+s', 'done "ok"'])

        async def dispatch(cmd, frame):
            if cmd.verb == 'hotkey':
                with receiver.open('ab') as stream:
                    stream.write(b'1')
            return await execute(cmd, frame)

        async def stream(messages):
            yield next(proposals, 'done "ok"') + '\n'

        async def reflect(messages):
            if messages[0]['content'].startswith('Plan a desktop'):
                return LLMCallResult(json.dumps(dict(steps=['检查保存状态'], completed=0)))
            return LLMCallResult(json.dumps(dict(task_completed=True, should_continue=False, next_action_plan='')))

        rt.executor.execute = dispatch
        rt.llm.stream_fast_action = stream
        rt.llm.reflect_low_thinking = reflect
        try:
            await session.resume_job(job['id'])
            assert rt.is_idle and rt.shelf.available()[0]['inflight']
            await session.resume_job(job['id'], checked=True)
            if rt._active_task:
                await asyncio.wait_for(rt._active_task, 5)
            writes = len(receiver.read_bytes())
            record_property('writes', writes)
            record_property('outcomes', [e['outcome'] for e in events(session, 'task.outcome')])
            assert writes == int(received)
            assert not any(e['outcome'] == 'completed' for e in events(session, 'task.outcome'))
            assert rt.shelf.available()[0]['inflight']
            assert '不会重发' in events(session, 'task.shelf')[-1]['note']
        finally:
            await rt.aclose()
            await base.aclose()

    asyncio.run(run())
