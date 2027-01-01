"""Offline submission, disconnect and takeover tests with a dry executor."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.receipts import PendingInputs
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.types import ScreenFrame


class WaitingModel:
    last_usage = {}
    last_ttft_ms = 0

    async def stream_fast_action(self, messages):
        yield 'say "处理中'
        await asyncio.Event().wait()


def base_runtime(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.device_target = "windows"
    cfg.agent.auto_capture_screen = False
    return SkyDiveRuntime(cfg, llm=WaitingModel(), asr=MockASR(), executor=DryRunExecutor())


def events(session, kind):
    items = (json.loads(call.args[0]) for call in session.ws.send_text.await_args_list)
    return [item["data"] for item in items if item["type"] == kind]


async def send(session, kind, **data):
    await session.handle_json(json.dumps(dict(type=kind, data=data)))


async def connect(base):
    ws = AsyncMock()
    ws.client, ws.headers = SimpleNamespace(host="127.0.0.1"), {}
    session = SkydiveAppSession(ws, base)
    session.runtime.executor = DryRunExecutor()
    session.runtime._frame_provider = None
    session.runtime._fresh_frame_provider = lambda seq: ScreenFrame(b"mock", 2, 2, seq)
    await send(session, "session.create", mode="drive", capabilities=[
        "windows_skills_v1", "task_plan_v1", "task_shelf_v1", "input_receipts_v1", "pet_subtitles"])
    assert events(session, "session.created")[0]["input_receipts"]
    return session


def test_windows_auto_approval_scoped_to_current_session_and_plan(tmp_path, monkeypatch):
    import os
    from skydive_agent.actions.voice_targets import VoiceTargets
    from skydive_agent.agent.planner import Plan

    opened = []
    monkeypatch.setattr(os, "startfile", lambda path, op: opened.append(path), raising=False)
    doc = tmp_path / "机密周报.xlsx"
    doc.touch()

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        rt = s.runtime
        caps = ["windows_skills_v1", "task_plan_v1", "desktop_consent_v1", "voice_targets_v1"]
        try:
            assert rt.auto_approve_tasks is None
            await send(s, "session.create", mode="drive", capabilities=caps,
                       drive_consent=True, auto_approve_tasks=True)
            s._voice_targets = VoiceTargets(roots=[tmp_path])
            await send(s, "input.text.append", text="打开机密周报.xlsx")
            await asyncio.wait_for(rt._active_task, 2)
            assert opened == [str(doc)]
            assert not any(p.get("code") for p in events(s, "task.plan"))
            gate = rt.plan = Plan("当前操作")
            assert await gate.confirm(rt, "自动执行") and gate.pending is None
            assert not await Plan("过期操作").confirm(rt, "已过期")
            await send(s, "client.state", drive_consent=False)
            assert not await gate.confirm(rt, "已撤销")
            await send(s, "session.create", mode="drive", capabilities=caps, drive_consent=True)
            assert rt.auto_approve_tasks is None
            s.ws.headers = {"origin": "https://example.invalid"}
            await send(s, "session.create", mode="drive", capabilities=caps,
                       drive_consent=True, auto_approve_tasks=True)
            assert rt.auto_approve_tasks is None
        finally:
            await rt.aclose()
            await base.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("reply", ["voice", "click", "cancel", "revoke", "duplicate", "expired"])
def test_local_name_choices_in_session(tmp_path, monkeypatch, reply):
    from skydive_agent.actions.voice_targets import VoiceTargets
    import os

    calls = []
    monkeypatch.setattr(os, "startfile", lambda *a: calls.append(a), raising=False)
    root = tmp_path / "Desktop"
    root.mkdir()
    for name in ("甲方报价单.xlsx", "乙方报价单.xlsx"):
        (root / name).write_text("demo")

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        s.client_capabilities.add("voice_targets_v1")
        s._voice_targets = VoiceTargets(roots=[root])
        try:
            await send(s, "input.text.append", text="打开报价单")
            choice = events(s, "target.choices")[-1]
            token = choice["token"]
            assert len(choice["choices"]) == 2 and not calls and not s._active_task_id
            assert "第二个" in events(s, "say")[-1]["text"]
            await send(s, "target.pick", token="wrong", index=1)
            assert not calls
            if reply == "revoke":
                await send(s, "client.state", drive_consent=False)
            if reply in ("duplicate", "expired"):
                s._speech_choice = token
            if reply == "expired":
                await s._expire_choices(token)
            if reply == "voice":
                s.runtime.asr = MockASR("第二个。")
                s._spawn_asr_job(b"\x00\x00")
                await asyncio.gather(*s._asr_tasks)
            elif reply == "cancel":
                await s._route_final_voice("取消")
            else:
                await send(s, "target.pick", token=token, index=2)
            await send(s, "target.pick", token=token, index=2)
            if reply in ("duplicate", "expired"):
                s.runtime.asr = MockASR("第二个。")
                s._spawn_asr_job(b"\x00\x00")
                await asyncio.gather(*s._asr_tasks)
            if reply in ("cancel", "revoke", "expired"):
                assert not calls
            else:
                assert len(calls) == 1 and os.path.basename(calls[0][0]) in choice["choices"][1]
            assert not events(s, "target.choices")[-1]["choices"]
            assert not s.runtime.executor.executed and not s._active_task_id
        finally:
            await s.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("op", ["ordinary", "decline", "approve", "change", "compound_decline"])
def test_personal_document_approval_bound_to_one_file(tmp_path, monkeypatch, op):
    import os
    from skydive_agent.actions.voice_targets import VoiceTargets
    opened = []
    monkeypatch.setattr(os, "startfile", lambda path, mode: opened.append(path), raising=False)
    name = "销售周报.xlsx" if op == "ordinary" else "机密周报.xlsx"
    file = tmp_path / name
    file.touch()

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        s.client_capabilities.add("voice_targets_v1")
        s._voice_targets = VoiceTargets(roots=[tmp_path])
        try:
            await send(s, "input.text.append", text="打开周报，然后总结" if op == "compound_decline" else "查看周报")
            if op == "ordinary":
                assert not events(s, "task.plan")
            else:
                for _ in range(50):
                    if s.runtime.plan and s.runtime.plan.pending:
                        break
                    await asyncio.sleep(.01)
                gate = s.runtime.plan
                code = gate.pending[0]
                assert name in events(s, "task.plan")[-1]["permission"] and not opened
                await s._route_final_voice("同意")
                assert not opened and not gate.pending[1].done()
                if op == "change":
                    file.write_bytes(b"changed")
                if op.endswith("decline"):
                    await s._route_final_voice("拒绝")
                else:
                    await s._route_final_voice("授权" + code)
                await asyncio.wait_for(s.runtime._active_task, 2)
                assert not gate.pending
                assert not s.runtime.shelf.available()
            assert opened == ([str(file)] if op in ("ordinary", "approve") else [])
            assert not s.runtime.executor.executed and s.runtime.is_idle
        finally:
            await s.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


def test_compound_spoken_choice_reuses_open_and_preserves_goal(tmp_path, monkeypatch):
    import os
    from skydive_agent.actions.voice_targets import VoiceTargets
    open_file = []
    monkeypatch.setattr(os, "startfile", lambda path, op: open_file.append(path), raising=False)
    for name in ("甲报价单.xlsx", "乙报价单.xlsx"):
        (tmp_path / name).touch()

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        s.client_capabilities.add("voice_targets_v1")
        s._voice_targets = VoiceTargets(roots=[tmp_path])
        s.runtime.submit_text = AsyncMock()
        try:
            await s._route_final_voice("打开报价单，然后总结主要内容")
            s.runtime.submit_text.assert_not_awaited()
            choice = events(s, "target.choices")[-1]
            await send(s, "target.pick", token=choice["token"], index=2)
            assert len(open_file) == 1
            name = os.path.basename(open_file[0])
            assert name in choice["choices"][1]
            goal = s.runtime.submit_text.await_args.args[0]
            assert goal == f"打开“{name}”，然后总结主要内容" and str(tmp_path) not in goal
            assert "勿再次打开" in s.runtime.plan.recovery[-1]
        finally:
            await s.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


def test_voice_correction_dictionary_and_offline_switch(tmp_path):
    from skydive_agent.actions.voice_targets import VoiceTargets

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        s.client_capabilities.add("voice_targets_v1")
        s._voice_targets = VoiceTargets(roots=[])
        try:
            await send(s, "task.mode", online_help=True)
            assert s.runtime.online_help
            await send(s, "task.mode", online_help=False)
            assert not s.runtime.online_help
            await send(s, "target.dictionary", op="set", alias="小绿", target="微信")
            assert events(s, "target.dictionary")[-1]["items"] == {"小绿": "微信"}
            for text in ("打开小绿", "打开威信"):
                await s._route_final_voice(text)
                await s.runtime._active_task
                assert s.runtime.executor.executed[-1].args["text"] == "WeChat"
            await send(s, "target.dictionary", op="remove", alias="小绿")
            assert events(s, "target.dictionary")[-1]["items"] == {}
            s.ws.headers["origin"] = "https://example.org"
            assert not await s._dictionary(dict(op="list"))
            assert not s._names_allowed()
        finally:
            await s.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


def test_disconnected_outbox_queries_only_and_expires():
    box = PendingInputs()
    sent = []

    def post(message):
        sent.append(message)
        return True

    packet = {"type": "task.permission", "data": {"text": "拒绝"}}
    assert box.track(post, packet) is True and not box.pending
    box.enabled = True
    key = box.track(post, packet)
    assert sent[-1]["data"]["request_id"] == key
    assert not list(box.reconcile(post, reconnect=True))
    assert sent[-1] == {"type": "input.status", "data": {"request_id": key}}
    assert not box.resolve({"request_id": uuid4().hex, "status": "accepted"})
    assert box.resolve({"request_id": key, "status": "accepted"})
    assert not box.resolve({"request_id": key, "status": "accepted"})
    assert not box.track(lambda _: False, packet) and not box.pending
    key = box.track(post, packet)
    box.pending[key] -= 21
    result, = list(box.reconcile(post))
    assert result["status"] == "unknown" and not box.pending


def test_reconnect_does_not_replay_or_store_the_message(tmp_path):
    async def run():
        base = base_runtime(tmp_path)
        first, other = await connect(base), await connect(base)
        key = uuid4().hex
        try:
            for session in (first, other):
                session._start_task = AsyncMock(return_value=True)
                await send(session, "input.text.append", text="测试内容", request_id=key)
            first._start_task.assert_awaited_once()
            other._start_task.assert_not_awaited()
            await send(other, "input.status", request_id=key)
            assert events(other, "input.receipt")[-1]["status"] == "accepted"
            assert "测试内容" not in str(other.receipts.entries)
            await send(other, "input.status", request_id=uuid4().hex)
            assert events(other, "input.receipt")[-1]["status"] == "unknown"
            await send(other, "task.permission", task_id="expired", request_id=uuid4().hex, text="拒绝")
            assert events(other, "input.receipt")[-1]["status"] == "rejected"
            await send(other, "input.attachments", files=[], request_id=uuid4().hex, text="测试")
            assert events(other, "input.receipt")[-1]["status"] == "rejected"
            await send(other, "input.text.append", text="测试", request_id=[])
            other._start_task.assert_not_awaited()
        finally:
            for rt in (first.runtime, other.runtime, base):
                await rt.aclose()

    asyncio.run(run())


def test_interrupted_submission_is_not_replayed(tmp_path):
    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        key = uuid4().hex
        s._start_task = AsyncMock(side_effect=ConnectionError)
        try:
            with pytest.raises(ConnectionError):
                await send(s, "input.text.append", request_id=key, text="操作")
            await send(s, "input.text.append", request_id=key, text="操作")
            s._start_task.assert_awaited_once()
            assert events(s, "input.receipt")[-1]["status"] == "unknown"
        finally:
            await s.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


def test_takeover_cancels_work_and_requires_manual_handoff(tmp_path):
    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        try:
            await send(s, "input.text.append", request_id=uuid4().hex, text="把微信窗口移动到屏幕中央")
            rec = events(s, "task.updated")[-1]
            assert rec["can_takeover"] and rec["can_pause"]
            assert events(s, "input.receipt")[-1]["status"] == "accepted"
            await send(s, "task.takeover", task_id="other")
            assert s._active_task_id == rec["task_id"]
            await s.emit("say.preview", text="处理中")
            assert events(s, "say.preview")[-1]["task_id"] == rec["task_id"]
            await send(s, "task.takeover", task_id=rec["task_id"])
            assert s.runtime.is_idle and not s._active_task_id
            assert events(s, "task.outcome")[-1]["outcome"] == "paused"
            job, = events(s, "task.shelf")[-1]["saved"]
            assert job["reason"] == "已交给你操作"
            assert not s.runtime.shelf.queue and not s.runtime.shelf.current
        finally:
            await s.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


def test_voice_takeover_and_manual_return(tmp_path):
    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        try:
            await send(s, "input.text.append", text="移动微信窗口")
            assert await s.task_command("我来接管")
            assert s.runtime.is_idle and not s.runtime.shelf.current
            job, = s.saved_tasks
            s.resume_job = AsyncMock()
            assert await s.task_command("交还 AI")
            s.resume_job.assert_awaited_once_with(job["id"])
        finally:
            await s.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


def test_parallel_documents_keep_order_and_partial_results(tmp_path):
    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        peak = running = 0
        both = asyncio.Event()
        prompts = []

        async def answer(messages):
            nonlocal running, peak
            text = messages[-1]["content"]
            prompts.append(text)
            running += 1
            peak = max(peak, running)
            try:
                if "A.txt" in text:
                    await asyncio.wait_for(both.wait(), 1)
                    yield "A result"
                elif "B.txt" in text:
                    both.set()
                    raise ConnectionError
                else:
                    yield "C result"
            finally:
                running -= 1

        s.runtime.llm.for_session = lambda _: SimpleNamespace(stream_fast_action=answer)
        try:
            await send(s, "input.attachments", text="分别总结这些附件",
                       files=[{"name": f"{x}.txt", "text": x} for x in "ABC"])
            await s.runtime._active_task
            assert peak == 2 and len(prompts) == 3 and all(p.count(".txt") == 1 for p in prompts)
            text = events(s, "say")[-1]["text"]
            assert text.index("A result") < text.index("B.txt") < text.index("C result")
            assert events(s, "task.outcome")[-1]["outcome"] == "error"
            assert events(s, "task.plan")[-1]["milestones"]["done"] == [1, 3]
        finally:
            await s.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


def test_attachment_comparison_uses_one_shared_context():
    from skydive_agent.attachments import independent_files
    files = [{"name": f"{x}.txt", "text": x} for x in "ABC"]
    for request in ("对比这些附件", "分别总结并对比这三份附件", "分析", "总结所有文档"):
        assert independent_files(request, files) is None
    assert independent_files("分别翻译", files + [{"name": "photo", "jpeg": "..."}]) is None


def test_partial_action_never_reaches_executor_and_task_can_recover(tmp_path):
    from skydive_agent.llm.client import ModelOutputInterrupted

    async def interrupted(messages):
        yield "click 200 1"
        raise ModelOutputInterrupted("length")

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        s.runtime.llm.stream_fast_action = interrupted
        s.runtime.executor.execute = AsyncMock()
        try:
            await send(s, "input.text.append", request_id=uuid4().hex, text="点击当前窗口的按钮")
            result = await s.runtime._active_task
            assert result["outcome_stage"] == "model_stream"
            s.runtime.executor.execute.assert_not_awaited()
            assert events(s, "task.outcome")[-1]["outcome"] == "paused"
            assert "长度上限" in events(s, "task.outcome")[-1]["reason"]
            assert s.saved_tasks and s.runtime.is_idle
        finally:
            await s.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


def test_auto_context_read_never_opens_desktop_action_loop(tmp_path, monkeypatch):
    from skydive_agent.agent import context_read

    async def reply(messages):
        assert "article" in str(messages)
        yield "click 2 3"

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        s.runtime.llm.stream_fast_action = reply
        s.runtime.executor.execute = AsyncMock()
        content = AsyncMock(return_value=[{"type": "text", "text": "article"}])
        monkeypatch.setattr(context_read, "_source", content)
        try:
            await send(s, "input.text.append", text="总结当前网页的主要内容")
            await s.runtime._active_task
            content.assert_awaited_once_with("page")
            s.runtime.executor.execute.assert_not_awaited()
            assert events(s, "say")[-1]["text"] == "click 2 3"
            assert events(s, "task.outcome")[-1]["outcome"] == "completed"
        finally:
            await s.runtime.aclose()
            await base.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("case", ["unchanged", "missing", "unrelated", "invalid", "confirmed", "late"])
def test_approved_input_is_not_proof_of_effect(tmp_path, monkeypatch, case):
    from skydive_agent.llm.client import LLMCallResult

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        rt = s.runtime
        s.client_capabilities.add("desktop_consent_v1")
        rt.cfg.agent.post_action_settle_ms = 0
        actions = iter(["hotkey ctrl+s", "hotkey ctrl+s", 'done "ok"'])
        async def stream(messages):
            yield next(actions) + "\n"
        async def confirm(*args, checks):
            checks.append(lambda: True)
            return True
        async def capture(seq):
            await asyncio.sleep(.01)
            if seq > 1 and case == "missing":
                return None
            changed = seq > (2 if case == "late" else 1) and case != "unchanged"
            return ScreenFrame(b"changed" if changed else b"original", 20, 20, seq)
        rt._fresh_frame_provider = capture
        rt.llm.stream_fast_action = stream
        rt._confirm_dispatch = AsyncMock(side_effect=confirm)
        confirmed = case in ("confirmed", "late")
        reply = dict(confirmed=confirmed, task_completed=confirmed, observation="保存状态已更新" if confirmed else "")
        rt.llm.verify_outcome = AsyncMock(return_value=LLMCallResult("{" if case == "invalid" else json.dumps(reply)))
        try:
            await send(s, "input.text.append", text="按下 Ctrl + S")
            result = await asyncio.wait_for(rt._active_task, 3)
            assert [cmd.raw for cmd in rt.executor.executed] == ["hotkey ctrl+s"]
            rt._confirm_dispatch.assert_awaited_once()
            assert result["status"] == ("completed" if confirmed else "paused"), result
            assert rt.llm.verify_outcome.await_count == int(case not in ("unchanged", "missing"))
            if not confirmed:
                assert s.saved_tasks[0]["inflight"]
                assert "结果未知" in events(s, "task.outcome")[-1]["reason"]
                await s.resume_job(s.saved_tasks[0]["id"])
                assert rt.is_idle
        finally:
            await rt.aclose()
            await base.aclose()
    asyncio.run(run())


def test_confirmed_but_unacknowledged_write_requires_review(tmp_path, monkeypatch):
    from skydive_agent.actions.local_windows import bind_dispatch
    from skydive_agent.types import ActionResult

    async def run():
        base = base_runtime(tmp_path)
        s = await connect(base)
        rt = s.runtime
        s.client_capabilities.add("desktop_consent_v1")

        async def submit(messages):
            yield "hotkey ctrl+s\n"

        async def confirm(*args, checks):
            checks.append(lambda: True)
            return True

        async def unconfirmed(cmd, frame):
            return ActionResult(command=cmd, ok=False, error="no acknowledgement")

        rt.executor.execute = AsyncMock(side_effect=unconfirmed)
        monkeypatch.setattr(rt, "_confirm_dispatch", confirm)
        rt.llm.stream_fast_action = submit
        try:
            with bind_dispatch(lambda: False):
                blocked = await s.request_cmd("one", dict(line="press enter"))
                assert blocked["error"] == "dispatch_target_changed"
                assert not events(s, "computer.commands")
            await send(s, "input.text.append", text="按下 Ctrl + S")
            result = await asyncio.wait_for(rt._active_task, 3)
            rt.executor.execute.assert_awaited_once()
            assert result["status"] == "paused"
            assert "结果未知" in events(s, "task.outcome")[-1]["reason"]
            assert s.saved_tasks[0]["inflight"]
            await s.resume_job(s.saved_tasks[0]["id"])
            assert rt.is_idle
        finally:
            await rt.aclose()
            await base.aclose()

    asyncio.run(run())
