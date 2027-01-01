import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent import skill_install, windows_skills as skills
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig, LLMConfig
from skydive_agent.context.layers import Layers
from skydive_agent.llm.client import LLMCallResult, UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame
from windows.pet_bubbles import Stack


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))


def test_modes():
    for key, budget, burst, cap, effort, plan, recall in [
        ("speed", 16, 16, 10, "off", False, False),
        ("standard", 64, 12, 50, "low", False, False),
        ("deep", 128, 6, 150, "high", True, True),
        ("autonomous", 256, 8, 0, "high", True, True),
    ]:
        p = TaskPolicy(key, "问好", False)
        assert (p.mode.tokens, p.burst, p.mode.limit, p.effort, p.plan, p.recall) == (
            budget * 1024, burst, cap, effort, plan, recall)
        client = UnifiedDualModeLLM(LLMConfig(dialect="deepseek", base_url="https://api.deepseek.com"), http_client=Mock())
        child = client.for_session(key)
        child.task_effort = p.effort
        payload = child.build_low_reflect_payload([])
        assert payload.get("reasoning_effort", "off") == effort
        assert not getattr(client, "task_effort", None)
    for _ in range(40):
        p.observe(False, False, False)
    assert (p.burst, p.effort) == (24, "low")
    for _ in range(6):
        p.observe(True, False, False)
    assert (p.burst, p.effort) == (2, "high")
    assert TaskPolicy("standard", "继续", False).recall
    assert TaskPolicy("standard", "多步", True).plan
    assert not TaskPolicy("speed", "查看历史记录", True).archive
    assert TaskPolicy("auto", "继续上次的操作", False).recall
    assert TaskPolicy("auto", "回放历史记录", True).archive


@pytest.mark.parametrize("goal,expected,preflight", [
    ("比价", "deep", True),
    ("在输入框里填写原文「导出数据然后逐个发送给对比清单中的每个人」，只填写草稿", "standard", False),
])
def test_auto_route_preserves_dependencies_and_quoted_payload(tmp_path, goal, expected, preflight):
    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        cfg.agent.device_target = "windows"
        model = NS(initial_task=AsyncMock())
        base = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=DryRunExecutor())
        ws = AsyncMock()
        ws.client, ws.headers = NS(host="127.0.0.1"), {}
        session = SkydiveAppSession(ws, base)
        rt = session.runtime
        rt.submit_text = AsyncMock()
        try:
            await session.handle_json(json.dumps({"type":"session.create", "data":{
                "mode":"drive", "reasoning_mode":"auto", "capabilities":["windows_skills_v1","task_plan_v1"]}}))
            for supported in (True, False):
                rt.llm.supports_action_routing = supported
                await session._start_task(goal, source="text")
                assert rt.policy.automatic and rt.policy.key == expected
                assert (rt.plan is not None) == preflight
                if supported:
                    assert not rt.policy.recall
            rt.llm.initial_task.assert_not_awaited()
        finally:
            await rt.aclose()
            await base.aclose()
    asyncio.run(run())


def test_layers(tmp_path):
    path = tmp_path / "memory.db"
    m = Layers(path)
    frame = ScreenFrame(b"private-image", 2, 2, 1, ts=time.time()-8)
    m.see(frame, {"window": "old"})
    assert not m.current(frame)
    fresh = ScreenFrame(b"private-image", 2, 2, 2)
    m.see(fresh, {"window": "editor", "cursor": [30, 44]})
    assert "editor" in m.current(fresh) and not m.current(frame)
    m.save("我喜欢蓝色图表")
    m.begin()
    m.save("整理会议记录")
    m.save("记住密码 abc")
    m.apps.add("Notepad")
    m.save("打开记事本")
    m.save("打开记事本")
    other = Layers(path)
    assert "preference" in other.lookup("绘制图表")
    assert "会议" not in other.lookup("图表")
    assert "Notepad" in other.lookup("常用软件")
    assert not other.lookup("烹饪食谱")
    assert b"abc" not in path.read_bytes() and b"private-image" not in path.read_bytes()


def test_memory_opt_out_blocks_read_write_and_legacy_rows(tmp_path):
    from contextlib import closing
    m = Layers(tmp_path / 'memory.db')
    m.save('我喜欢蓝色图表')
    assert not m.lookup('继续图表，不要保存')
    assert not m.lookup("continue, don't remember this")
    m.answer = '别保存 HiddenAnswer'
    m.apps.add('别保存 HiddenApp')
    m.save('整理图表')
    m.save("don't save HiddenGoal")
    assert b'Hidden' not in m.path.read_bytes()
    with closing(m.connect()) as db, db:
        db.execute('INSERT INTO memory VALUES (?,?,?,?,?)', ('episode', '旧图表', '禁止记录 HiddenLegacy', 1, time.time()))
    assert 'Hidden' not in Layers(m.path).lookup('继续图表')


def test_memory_retention_and_snapshot_clear(tmp_path, monkeypatch):
    from contextlib import closing
    m = Layers(tmp_path / 'memory.db')
    monkeypatch.setattr(Layers, 'limits', {'episode': 2, 'preference': 1, 'app': 1})
    m.save('我喜欢蓝色图表')
    m.save('整理资料 OldMarker')
    m.save('整理资料 NewMarker')
    m.save('整理资料 LastMarker')
    with closing(m.connect()) as db:
        assert db.execute('SELECT count(*) FROM memory').fetchone()[0] == 3
    assert b'OldMarker' not in m.path.read_bytes()
    assert 'preference' in m.lookup('图表')
    count, version = m.snapshot()
    assert count == 3
    Layers(m.path).save('整理资料 LastMarker')
    assert not m.clear_if_current(version)
    assert 'LastMarker' in m.lookup('整理资料')
    assert m.clear_if_current(m.snapshot()[1])
    assert not Layers(m.path).lookup('继续整理资料')
    assert b'LastMarker' not in m.path.read_bytes()


def test_memory_clear_in_another_process_invalidates_old_writer(tmp_path):
    import subprocess
    import sys
    path = tmp_path / 'memory.db'
    reader = Layers(path)
    reader.save('整理图表 OldMarker')
    reader.matches = reader.lookup('图表')
    assert 'OldMarker' in reader.matches and reader.recall_current()
    subprocess.run([sys.executable, '-c', '''
import sys
from pathlib import Path
from skydive_agent.context.layers import Layers
owner = Layers(Path(sys.argv[1]))
assert owner.clear_if_current(owner.snapshot()[1])
owner.save('FreshMarker')
''', str(path)], check=True, timeout=20)
    assert not reader.recall_current() and not reader.matches
    reader.save('LateMarker', ['OldMarker'])
    assert b'OldMarker' not in path.read_bytes() and b'LateMarker' not in path.read_bytes()
    reader.begin()
    assert 'FreshMarker' in reader.lookup('FreshMarker') and reader.recall_current()
    reader.save('NewMarker')
    assert 'NewMarker' in Layers(path).lookup('NewMarker')


def test_progress_stays_visible():
    s = Stack()
    s.update("task.updated", {"task_id":"a", "state":"active"}, 0)
    for step in [1, 2]:
        s.update("task.plan", dict(task_id="a", steps=["读取", "保存"], completed=0,
                                   status=f"执行第 {step} 步"), step)
        s.update("say.preview", "partial", step)
    s.expire(120)
    assert "第 2 步" in s.items[0].progress and len(s.items) == 1
    s.update("task.outcome", dict(task_id="a", outcome="paused", reason="缺少路径"), 121)
    assert "缺少路径" in s.items[0].progress and s.items[0].finished == 121
    s.expire(152)
    assert not s.items


def test_runtime_limit_and_switch(tmp_path):
    class Fake:
        last_usage = {}
        last_ttft_ms = 0
        calls = 0

        async def detect_max_model_len(self):
            return 32768

        async def stream_fast_action(self, messages):
            self.calls += 1
            yield f"click {self.calls} 10\n"

        async def reflect_low_thinking(self, messages):
            return LLMCallResult('{"task_completed":false,"should_continue":true,"next_action_plan":"continue"}')

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        cfg.agent.device_target = "windows"
        base = SkyDiveRuntime(cfg, llm=Fake(), asr=MockASR(), executor=DryRunExecutor())
        ws = AsyncMock()
        ws.client, ws.headers = NS(host="127.0.0.1"), {}
        session = SkydiveAppSession(ws, base)
        rt = session.runtime
        rt.executor = DryRunExecutor()
        rt._frame_provider = None
        rt._fresh_frame_provider = lambda seq: ScreenFrame(b"fake", 1280, 720, seq)
        try:
            await session.handle_json(json.dumps({"type":"session.create", "data":{
                "mode":"drive", "reasoning_mode":"speed", "capabilities":["windows_skills_v1","task_plan_v1"]}}))
            await session._start_task("整理报表然后保存", source="text")
            await session.handle_json('{"type":"task.mode","data":{"reasoning_mode":"deep"}}')
            assert rt.plan is None and rt.policy.key == "speed"
            result = await asyncio.wait_for(rt._active_task, 8)
            assert result["status"] == "max_steps" and result["total_steps"] == 10
            assert rt.memory.effective_max_tokens == 16384
            assert any("10 步上限" in json.loads(c.args[0])["data"].get("reason", "")
                       for c in ws.send_text.await_args_list)
            await rt.begin_policy(TaskPolicy("deep", "test", False), "test")
            assert rt.memory.effective_max_tokens == 32768 and "报表" not in str(rt.memory.messages())
        finally:
            await rt.aclose()
            await base.aclose()
    asyncio.run(run())


def test_install_and_dispatch(monkeypatch):
    async def run():
        pkg = skill_install.requested("帮我下载一些Excel的MCP技能")
        rt = NS(plan=Plan("安装"), _emit=AsyncMock())
        rt.plan.confirm = AsyncMock(return_value=False)
        download = AsyncMock()
        monkeypatch.setattr(skill_install, "download", download)
        with pytest.raises(skills.SkillError):
            await skill_install.install(rt, pkg)
        download.assert_not_awaited()
        rt.plan.confirm.return_value = True
        def fake_wheel(pkg, stage):
            packages = stage / "packages"
            metadata = packages / "excel_mcp_server-2.5.8.dist-info"
            metadata.mkdir(parents=True)
            (metadata / "METADATA").write_text("Name: excel-mcp-server\nVersion: 2.5.8\n")
            (metadata / "entry_points.txt").write_text("[console_scripts]\nexcel-mcp-server = counter:main\n")
            server = (skills.bundled()/"word-count"/"server.py").read_text("utf8")
            (packages / "counter.py").write_text(server.replace('if __name__ == "__main__":', "def main():"), "utf8")
        download.side_effect = fake_wheel
        assert "1 个工具" in await skill_install.install(rt, pkg)
        item = next(i for i in skills.discover()[0] if i.folder == pkg.folder)
        assert item.enabled and "count" in skills.managed_tools(item)
        assert await skills.check_service(item) == ["count"]
        query = json.dumps(dict(name="count", arguments={"text":"hello"}))
        with pytest.raises(skills.SkillError):
            await skills.run_skill((item, query), None)
        result, _ = await skills.run_skill((item, query), None, confirmed=True)
        assert "英文 1 词" in result
        with pytest.raises(skills.SkillError, match="type"):
            await skills.run_skill((item, json.dumps({"name":"count", "arguments":{"text":42}})),
                                   None, confirmed=True)
        plan = Plan("测试 Excel MCP")
        plan.confirm = AsyncMock(return_value=True)
        rt._resume_event = asyncio.Event()
        rt._resume_event.set()
        rt.llm = NS(reflect_low_thinking=AsyncMock(side_effect=[
            LLMCallResult('{"steps":["统计","报告"],"completed":0,"tool":1,"query":"count"}'),
            LLMCallResult('{"text":42}'),
            LLMCallResult('{"text":"hello world"}'),
            LLMCallResult('{"steps":["统计","报告"],"completed":1}')]))
        await plan.advance(rt)
        assert plan.completed == 1 and "英文 2 词" in plan.results[0]["result"]
        plan.confirm.assert_awaited_once()
        assert plan.calls == 1 and rt.llm.reflect_low_thinking.await_count == 4
        blocked = Plan("统计")
        blocked.confirm = AsyncMock(return_value=True)
        rt.llm.reflect_low_thinking = AsyncMock(side_effect=[
            LLMCallResult('{"steps":["统计"],"completed":0,"tool":1,"query":"count"}'),
            LLMCallResult('{"text":42}'), LLMCallResult('{"text":false}')])
        await blocked.advance(rt)
        assert blocked.denied and blocked.calls == 0
        blocked.confirm.assert_not_awaited()
        assert rt.llm.reflect_low_thinking.await_count == 3
        original = skills.managed_tools
        monkeypatch.setattr(skills, "managed_tools", lambda i: {**original(i), "extra": {}})
        with pytest.raises(skills.SkillError, match="已变化"):
            await skills.check_service(item)
        with pytest.raises(skills.SkillError, match="已变化"):
            await skills.run_skill((item, query), None, confirmed=True)
        with pytest.raises(skills.SkillError):
            await skill_install.install(rt, pkg)
    asyncio.run(run())



@pytest.mark.parametrize("persistent,dry,expected", [(True, False, 1), (False, False, 0), (True, True, 0)])
def test_completed_plan_learns_locally(tmp_path, persistent, dry, expected):
    from skydive_agent import agent_skills

    class Model:
        last_usage = {}
        last_ttft_ms = 0

        async def stream_fast_action(self, messages):
            yield 'done "checked"\n'

        async def reflect_low_thinking(self, messages):
            if messages[0]['content'].startswith('Audit the desktop'):
                return LLMCallResult('{"observations":["两份报价","已核对差价"],"missing":"","blocked":false}')
            return LLMCallResult('{"task_completed":true,"should_continue":false,"next_action_plan":""}')

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.context.persistent_desktop_memory = persistent
        cfg.agent.auto_capture_screen = False
        cfg.agent.dry_run = dry
        cfg.agent.device_target = "windows"
        rt = SkyDiveRuntime(cfg, llm=Model(), asr=MockASR(), executor=DryRunExecutor())
        goal = "搜索并比较价格"
        try:
            await rt.begin_policy(TaskPolicy("standard", goal, True), goal)
            plan = rt.plan = Plan(goal)
            plan.advance = AsyncMock()
            plan.steps = ["搜索", "比较"]
            plan.operations = ["find_items", "compare_items"]
            plan.review_required = True
            result = await rt.submit_text(goal, wait=True)
            assert result["status"] == "completed"
            found, errors = agent_skills.discover()
            assert not errors and len(found) == expected
            assert not agent_skills.discover(enabled_only=True)[0]
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("invalid", [
    "broken",
    '{"task_completed":true,"should_continue":true,"next_action_plan":"click 1 2"}',
    '{"task_completed":false,"should_continue":true,"next_action_plan":" "}',
    '{"task_completed":"true","should_continue":false,"next_action_plan":""}',
])
def test_invalid_reflection_rechecks_without_replaying(tmp_path, invalid):
    class Broken:
        last_usage = {}
        last_ttft_ms = 0
        calls = 0
        checks = 0

        async def stream_fast_action(self, messages):
            self.calls += 1
            yield 'click 10 20\ndone "check"\n'

        async def reflect_low_thinking(self, messages):
            self.checks += 1
            if self.checks == 1:
                return LLMCallResult(invalid)
            return LLMCallResult('{"task_completed":false,"should_continue":false,"next_action_plan":"请指定文件"}')

    async def run():
        cfg = AppConfig(vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.auto_capture_screen = False
        cfg.agent.dry_run = True
        model = Broken()
        rt = SkyDiveRuntime(cfg, llm=model, asr=MockASR(), executor=DryRunExecutor())
        events = []
        async def record(event):
            events.append(event)
        rt.on_event(record)
        try:
            await rt.begin_policy(TaskPolicy("standard", "test", False), "test")
            result = await rt.submit_text("test", wait=True)
            assert result["status"] == "paused"
            assert model.calls == 1 and model.checks == 2
            assert any(e.type == "task.completed" and e.data["detail"] == "请指定文件" for e in events)
        finally:
            await rt.aclose()
    asyncio.run(run())
