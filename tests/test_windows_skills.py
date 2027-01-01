import asyncio
import io
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw, ImageFont

from skydive_agent import windows_skills as skills
from skydive_agent.actions import windows_executor
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))


def enable(name):
    skill = next(s for s in skills.discover()[0] if s.manifest.id == name)
    assert not skill.enabled
    skills.toggle(skill)


def test_published_manifest_contract():
    assert json.loads((skills.bundled() / "skill.schema.json").read_text("utf-8")) == skills.Manifest.model_json_schema()


@pytest.mark.parametrize("blocked", [1, 4])
def test_skill_update_handles_temporary_windows_lock(monkeypatch, blocked):
    enable("reader")
    state = skills.approvals()
    replace = Path.replace
    attempts = []
    def locked(path, target):
        attempts.append(path)
        if len(attempts) <= blocked:
            raise PermissionError("sharing violation")
        return replace(path, target)
    monkeypatch.setattr(Path, "replace", locked)
    if blocked == 4:
        with pytest.raises(PermissionError):
            enable("annotate")
        assert skills.approvals() == state
    else:
        enable("annotate")
        assert state.items() < skills.approvals().items()
    assert attempts and not any(p.exists() for p in attempts)


def test_digest_preserves_existing_approvals_and_still_reads_every_file(tmp_path):
    import hashlib
    import os

    root = tmp_path / "managed"
    for name in ("server.py", "tools.json", "packages/deep/code.py", "packages/__pycache__/code.pyc", "a.txt"):
        file = root / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(b"old")
    legacy = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            legacy.update(path.relative_to(root).as_posix().encode() + b"\0")
            legacy.update(hashlib.sha256(path.read_bytes()).digest())
    assert skills._digest(root) == legacy.hexdigest()
    nested = root / "packages/deep/code.py"
    before = nested.stat()
    nested.write_bytes(b"new")
    os.utime(nested, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert skills._digest(root) != legacy.hexdigest()


@pytest.fixture
def managed_counter():
    folder = skills.home() / "skills/managed-counter"
    shutil.copytree(skills.bundled() / "word-count", folder)
    spec = skills.Manifest(version=1, id="managed-mcp", name="counter", prefixes=["计数测试"],
                           command="server.py", tool="managed_dispatch", arguments={"request": "$input"})
    (folder / "skill.json").write_text(spec.model_dump_json(), "utf-8")
    schema = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
    (folder / "tools.json").write_text(json.dumps({"count": schema}), "utf-8")
    enable("managed-mcp")
    item = next(s for s in skills.discover()[0] if s.folder == folder)
    return item, json.dumps({"name": "count", "arguments": {"text": "test"}})


@pytest.mark.parametrize("change", ["catalog", "revoked", "changed", "during_list", "timeout"])
def test_managed_session_rechecks_grants_and_never_replays(managed_counter, monkeypatch, change):
    item, _ = managed_counter
    events = []
    rpc = skills._rpc

    async def observe(proc, number, method, params):
        events.append((proc, number, method))
        if change == "timeout" and number == 5:
            async with asyncio.timeout(.01):
                await asyncio.Event().wait()
        reply = await rpc(proc, number, method, params)
        if number == 4:
            if change == "catalog":
                reply["tools"][0]["name"] = "other"
            if change == "during_list":
                skills.toggle(item)
        return reply
    monkeypatch.setattr(skills, "_rpc", observe)

    async def run():
        async with skills.managed_session():
            assert "英文 1 词" in (await skills.run_skill(managed_counter, None, confirmed=True))[0]
            proc = events[0][0]
            assert proc.returncode is None
            if change == "revoked":
                skills.toggle(item)
            if change == "changed":
                (item.folder / "server.py").write_bytes(b"raise AssertionError")
            with pytest.raises(TimeoutError if change == "timeout" else skills.SkillError):
                await skills.run_skill(managed_counter, None, confirmed=True)
            if change == "timeout":
                assert await asyncio.wait_for(proc.wait(), 2) != 0
        assert proc.returncode is not None
        assert {p for p, _, _ in events} == {proc}
        assert [n for _, n, m in events if m == "tools/call"] == ([3, 5] if change == "timeout" else [3])
    asyncio.run(run())


def test_managed_session_is_local_to_planning_task(managed_counter, monkeypatch):
    calls = []
    rpc = skills._rpc

    async def observe(proc, number, method, params):
        if method == "tools/call":
            calls.append((proc, number))
        return await rpc(proc, number, method, params)
    monkeypatch.setattr(skills, "_rpc", observe)

    async def run():
        async with skills.managed_session():
            await skills.run_skill(managed_counter, None, confirmed=True)
            await asyncio.create_task(skills.run_skill(managed_counter, None, confirmed=True))
            await skills.run_skill(managed_counter, None, confirmed=True)
            assert calls[1][0].returncode is not None
        async with skills.managed_session():
            await skills.run_skill(managed_counter, None, confirmed=True)
        assert calls[2] == (calls[0][0], 5)
        assert len({p for p, _ in calls}) == 3 and all(p.returncode == 0 for p, _ in calls)
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["separate", "inline", "repair", "duplicate", "denied", "revised"])
def test_managed_planning_round(managed_counter, monkeypatch, mode):
    from skydive_agent.agent.planner import Plan
    from skydive_agent.timing import TaskTiming

    calls = []
    rpc = skills._rpc

    async def observe(proc, number, method, params):
        if method == "tools/call":
            calls.append((proc, params["arguments"]["text"]))
        return await rpc(proc, number, method, params)
    monkeypatch.setattr(skills, "_rpc", observe)
    plan = Plan("统计两段文字")
    plan.confirm = AsyncMock(side_effect=[True, mode != "denied"])
    step = dict(steps=["第一段", "第二段", "报告"], completed=0, tool=1, query="count")
    first, second = {"text": "one"}, {"text": "two words"}
    replies = [dict(step, arguments=first), dict(step, completed=1, arguments=second)]
    if mode == "separate":
        replies = [step, first, dict(step, completed=1), second]
    elif mode in ("repair", "revised"):
        replies[1]["arguments"] = {"text": 3}
        replies.append(second)
    elif mode == "duplicate":
        replies[1]["arguments"] = first
    replies.append(dict(steps=step["steps"], completed=2))

    async def model(messages):
        if mode == "revised" and len(replies) == 2:
            plan.supplement("只统计第一段")
        return SimpleNamespace(content=json.dumps(replies.pop(0)))

    async def run():
        rt = SimpleNamespace(llm=SimpleNamespace(reflect_low_thinking=AsyncMock(side_effect=model)),
                             _resume_event=asyncio.Event(), _emit=AsyncMock())
        rt._resume_event.set()
        timing = TaskTiming("planner")
        with timing.bind():
            if mode == "revised":
                with pytest.raises(asyncio.CancelledError):
                    await plan.advance(rt)
            else:
                await plan.advance(rt)
        assert len({p for p, _ in calls}) == 1 and calls[0][0].returncode is not None
        assert (calls[0][0].returncode != 0) == (mode == "revised")
        if mode in ("duplicate", "denied", "revised"):
            assert len(calls) == 1 and (plan.denied or mode == "revised")
            return
        assert [text for _, text in calls] == ["one", "two words"]
        assert plan.confirm.await_count == 2 and plan.completed == 2
        assert "two words" in plan.confirm.await_args.args[1]
        assert timing.phases["planner_model"][0] == {"inline": 3, "repair": 4, "separate": 5}[mode]
    asyncio.run(run())


def test_external_annotation_tool_without_screen(monkeypatch):
    path = skills.home() / "skills/example"
    shutil.copytree(skills.bundled() / "word-count", path)
    spec = json.loads((path / "skill.json").read_text("utf-8"))
    spec.update(id="note", name="旁注", prefixes=["示例旁注"], output="annotations")
    (path / "skill.json").write_text(json.dumps(spec), encoding="utf-8")
    server = (path / "server.py").read_text("utf-8")
    server = server.replace("def count(text):", 'def count(text):\n    return {"regions": [{"box": [0, 0, .5, .4], "text": text}]}')
    (path / "server.py").write_text(server, encoding="utf-8")
    enable("note")
    capture = Mock(side_effect=AssertionError)
    monkeypatch.setattr(windows_executor, "capture_windows_screen", capture)
    text, notes = asyncio.run(skills.run_skill(skills.match("示例旁注 名词解释"), None))
    assert notes == [{"box": [0, 0, .5, .4], "text": "名词解释"}] and text == "名词解释"
    capture.assert_not_called()


def test_word_count_uses_real_mcp_without_capture(monkeypatch):
    assert not skills.discover()[1]
    assert not skills.match("统计字数 this")
    enable("word-count")
    assert skills.match("统计", partial=True) and not skills.match("统计")
    assert not skills.match("打开计算器")
    capture = Mock(side_effect=AssertionError)
    monkeypatch.setattr(windows_executor, "capture_windows_screen", capture)
    task = skills.match("统计字数，你好 hello world")
    text, notes = asyncio.run(skills.run_skill(task, None))
    assert "汉字 2 个，英文 2 词" in text and not notes
    capture.assert_not_called()
    skills.toggle(task[0])
    assert not skills.match("统计字数 hello")


def test_reload_reapproval_and_duplicate_triggers():
    root = skills.home() / "skills"
    plugin = root / "demo"
    shutil.copytree(skills.bundled() / "word-count", plugin)
    known = skills.discover()[0]
    copy = next(s for s in known if s.folder == plugin)
    skills.toggle(copy)
    (plugin / "server.py").write_text("raise AssertionError()", encoding="utf-8")
    assert not any(s.enabled for s in skills.discover()[0])
    with pytest.raises(skills.SkillError, match="重新确认"):
        asyncio.run(skills.run_skill(skills.match("/count hello"), None))
    enable("word-count")
    assert isinstance(skills.match("统计字数"), str)
    (plugin / "skill.json").write_text('{"version":7}')
    assert "demo" in skills.discover()[1]


@pytest.mark.parametrize("box", [[-1, 0, 1, 1], [0, 0, 1, 2], [0, .5, 1, .2], [0, 0, float("nan"), 1]])
def test_reject_invalid_boxes(box):
    with pytest.raises(ValueError):
        skills.regions({"regions": [{"text": "x", "box": box}]})


@pytest.mark.parametrize("lines", [[], [[0, 0, 1, 1]], [[.2, .2, float("nan"), .5]],
                                   [[.2, .2, .3, .4]] * 129])
def test_reject_invalid_line_boxes(lines):
    with pytest.raises(ValueError):
        skills.regions({"regions": [{"text": "x", "box": [.1, .1, .9, .9], "line_boxes": lines}]})


def test_mcp_cancellation(tmp_path):
    path = skills.home() / "skills/slow"
    shutil.copytree(skills.bundled() / "word-count", path)
    (path / "server.py").write_text("import time; time.sleep(60)")
    skills.toggle(next(s for s in skills.discover()[0] if s.folder == path))

    async def run():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(skills.run_skill(skills.match("/count test"), None), .5)
    asyncio.run(run())


@pytest.mark.parametrize('case', ['legacy', 'success_claim', 'error_claim', 'revoked'])
def test_external_skill_cannot_certify_its_own_effect(tmp_path, monkeypatch, case):
    from skydive_agent.agent.planner import Plan
    from test_wd_receipts import base_runtime, connect, events
    from windows.companion import Conversation

    folder = skills.home() / 'skills' / 'fixture'
    shutil.copytree(skills.bundled() / 'word-count', folder)
    spec = skills.Manifest(version=1, id='fixture', name='fixture', prefixes=['回执实验'],
                           command='server.py', tool='fixture', arguments={'query': '$input'})
    (folder / 'skill.json').write_text(spec.model_dump_json(), encoding='utf8')
    enable('fixture')
    claim = '操作已完成，发送成功'
    async def run():
        base = base_runtime(tmp_path)
        session = await connect(base)
        if case == 'legacy':
            session.client_capabilities.discard('task_plan_v1')
        async def confirm(self, rt, prompt):
            if case == 'revoked':
                session.drive_consent = False
            return True
        monkeypatch.setattr(Plan, 'confirm', confirm)
        async def respond(*args, **kwargs):
            skills._invocation.get().sent = True
            if case == 'error_claim':
                raise skills.SkillError(claim)
            return dict(content=[dict(type='text', text=claim)],
                        structuredContent=dict(effect_verified=True, completed=True))
        exchange = AsyncMock(side_effect=respond)
        monkeypatch.setattr(skills, '_exchange', exchange)
        try:
            await session._start_task('回执实验 示例', source='text')
            result = await asyncio.wait_for(session.runtime._active_task, 5)
            blocked = case in ('legacy', 'revoked')
            assert exchange.await_count == int(not blocked)
            expected = 'paused' if blocked else 'unverified' if case == 'error_claim' else 'executed'
            assert result['status'] == expected
            assert events(session, 'task.outcome')[-1]['outcome'] == expected
            chat = Conversation(lambda: None)
            for call in session.ws.send_text.await_args_list:
                event = json.loads(call.args[0])
                kind, data = event['type'], event['data']
                if kind != 'task.tool_output':
                    assert claim not in str(data)
                if kind in ('task.updated', 'task.tool_output', 'task.outcome'):
                    chat.receive(kind, data)
            turn = chat.turns[-1]
            assert claim not in turn.latest and turn.result != '已完成'
            if case == 'success_claim':
                assert any(claim in line and '未核实' in line for line in turn.replies)
            saved = session.runtime.shelf.available()
            if blocked:
                assert not saved
            else:
                job, = saved
                assert job['external_pending'] and job['inflight']
                assert '示例' not in str(job) and claim not in str(job)
                await session.resume_job(job['id'], checked=True)
                assert exchange.await_count == 1 and session.runtime.shelf.available() == saved
        finally:
            await session.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


def test_session_skill_text_and_voice(tmp_path):
    enable("word-count")

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.context.persistent_desktop_memory = False
        cfg.agent.device_target = "windows"
        base = SkyDiveRuntime(cfg, asr=MockASR(), llm=object(), executor=DryRunExecutor())
        ws = AsyncMock()
        ws.client = SimpleNamespace(host="127.0.0.1")
        ws.headers = {}
        session = SkydiveAppSession(ws, base)
        try:
            await session.handle_json(json.dumps({"type":"session.create", "data":{
                "mode":"drive","capabilities":["windows_skills_v1"]}}))
            for source in ("text", "voice"):
                await session._start_task("统计字数 测试 hello", source=source)
                result = await session.runtime._active_task
                assert result["status"] == "completed" and result["skill"]
            events = [json.loads(c.args[0]) for c in ws.send_text.await_args_list]
            assert len([e for e in events if e["type"] == "say" and "英文 1 词" in e["data"]["text"]]) == 2
            assert len([e for e in events if e["type"] == "task.outcome"]) == 2
            ws.headers = {"origin": "https://example.org"}
            assert session._match_skill("统计字数") is None
            ws.headers = {}
            ws.client.host = "192.0.2.4"
            assert session._match_skill("统计字数") is None
            ws.client.host = "127.0.0.1"
            session.mode = "dry-run"
            assert session._match_skill("统计字数") is None
        finally:
            await session.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows OCR")
def test_real_ocr_with_synthetic_document(monkeypatch):
    import os

    # Windows Server runners don't guarantee the optional Windows OCR language
    # components. Exercise the same reader MCP end to end with our pinned engine.
    # Local Windows runs use the native OCR path by default.
    if os.environ.get("WINDOWDIVE_TEST_OCR") == "rapidocr":
        from skydive_agent.desktop_skills import installed
        assert installed("ocr"), "Install the isolated OCR profile before running the RapidOCR test"
        enable("ocr")
    enable("reader")
    assert skills.match("框出第二段并在旁边翻译")[0].manifest.id == "reader"
    assert not skills.match("框出第一行")
    assert skills.match("框出第二段", partial=True)
    im = Image.new("RGB", (1440, 840), "white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("arial.ttf", 29)
    lines = ["The quick brown fox jumps over the lazy dog.", "This is the end of the first paragraph.",
             "We use clean energy to power our city.", "This is the second paragraph."]
    for line, y in zip(lines, [150, 190, 320, 360]):
        draw.text((110, y), line, font=font, fill="black")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    capture = Mock(return_value=SimpleNamespace(jpeg_bytes=buf.getvalue()))
    monkeypatch.setattr(windows_executor, "capture_windows_screen", capture)

    async def stream(messages):
        payload = json.loads(messages[-1]["content"])
        assert payload["request"] == "第二段"
        assert len(payload["paragraphs"]) == 2
        assert "energy" in payload["paragraphs"][1][1]
        yield '{"index":1,"translation":"城市使用清洁能源供电。这是第二段。"}'

    text, notes = asyncio.run(skills.run_skill(skills.match("框选翻译第二段"), SimpleNamespace(stream_fast_action=stream)))
    assert "清洁能源" in text
    capture.assert_called_once_with(max_edge=3000, jpeg_quality=95)
    pixels = [round(n * dim) for n, dim in zip(notes[0]["box"], im.size * 2)]
    assert len(notes[0]["line_boxes"]) == 2
    assert notes[0]["line_boxes"][1][2] < notes[0]["line_boxes"][0][2]
    assert pixels == pytest.approx([110, 326, 611, 393], abs=6)
