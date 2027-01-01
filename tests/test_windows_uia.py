import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.agent.planner import Plan, control_request
from skydive_agent.desktop_skills import InputError, uia


def node(*children, role="Button", name="Save", **kw):
    props = dict(Name=name, IsPassword=False, IsOffscreen=False, IsEnabled=True,
                 ControlTypeName=role+"Control", GetChildren=lambda: children,
                 BoundingRectangle=NS(left=1, top=1, right=50, bottom=30), GetRuntimeId=lambda: [1,2])
    return NS(**{**props, **kw})


@pytest.mark.parametrize("mode", ["empty", "password", "readonly", "draft", "different", "partial",
                                  "selected", "page", "address", "outside", "disabled", "append", "selection_at_end"])
def test_short_edit_probes_only_the_bound_control(monkeypatch, mode):
    from contextlib import nullcontext
    from skydive_agent.actions import windows_executor
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.context import layers
    from skydive_agent.types import ScreenFrame

    browser = mode in ("page", "address")
    append = mode in ("append", "selection_at_end")
    selection = NS(Compare=lambda _: mode != "partial",
                   CompareEndpoints=lambda edge, doc, end: -1 if mode == "selection_at_end" and edge == 0 else 0)
    value = NS(Value="prior content" if append or mode in ("draft", "selected", "partial", "address") else "",
               IsReadOnly=mode == "readonly")
    parent = NS(NativeWindowHandle=42, ControlTypeName="DocumentControl" if mode == "page" else "WindowControl")
    target = node(role="Edit", HasKeyboardFocus=True, ProcessId=123, IsPassword=mode == "password",
                  IsEnabled=mode != "disabled", GetTopLevelControl=lambda: parent, GetParentControl=lambda: parent,
                  GetValuePattern=Mock(return_value=value),
                  GetTextPattern=lambda: NS(GetSelection=lambda: [selection], DocumentRange=object()))
    auto = NS(UIAutomationInitializerInThread=nullcontext, GetFocusedControl=lambda: target,
              ControlFromPoint=lambda x, y: target, ControlsAreSame=lambda a, b: mode != "different")
    monkeypatch.setitem(sys.modules, "uiautomation", auto)
    monkeypatch.setattr(layers, "edit_focus", lambda **kw: (42, 10))
    monkeypatch.setattr(windows_executor, "get_windows_primary_bounds", lambda: (0, 0, 100, 100))
    line = ("hotkey ctrl+end" if append else "hotkey ctrl+l" if browser else "hotkey ctrl+a" if mode in ("selected", "partial") else
            "click 90 90" if mode == "outside" else "click 10 10")
    args = (parse_action_line(line), ScreenFrame(b"", 100, 100), "pixel")
    before, after = (layers.inspect_edit(*args, after=flag) for flag in (False, True))
    if mode in ("empty", "selected", "address", "append"):
        assert before and after and before[1] == after[1]
        assert "prior content" not in str(after)
    else:
        assert after is None
    if mode in ("password", "disabled", "page"):
        target.GetValuePattern.assert_not_called()


@pytest.mark.parametrize("role,name,ok", [("ListItem", "小陈", True), ("TreeItem", "小陈", True),
                                           ("ListItem", "小陈同事", False), ("Button", "小陈", False)])
def test_selection_requires_exact_target(monkeypatch, role, name, ok):
    from contextlib import nullcontext
    from skydive_agent.actions import windows_executor
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.context import layers
    from skydive_agent.types import ScreenFrame
    target = node(role=role, name=name, GetTopLevelControl=lambda: NS(NativeWindowHandle=42),
                  GetSelectionItemPattern=lambda: object())
    monkeypatch.setitem(sys.modules, "uiautomation", NS(UIAutomationInitializerInThread=nullcontext,
                                                       ControlFromPoint=lambda x, y: target))
    monkeypatch.setattr(layers, "edit_focus", lambda **kw: (42, 10))
    monkeypatch.setattr(windows_executor, "get_windows_primary_bounds", lambda: (0, 0, 100, 100))
    probe = layers.inspect_edit(parse_action_line("click 10 10"), ScreenFrame(b"", 100, 100),
                                "pixel", after=False, selection="小陈")
    assert bool(probe) == ok


def test_scan_and_consent():
    private = node(name="secret", IsPassword=True, GetChildren=Mock(side_effect=AssertionError))
    root = node(private, node(name="hide", IsOffscreen=True), node(), role="Window")
    assert uia.scan(root) == "Button · Save"
    with pytest.raises(InputError, match="多个"):
        uia.scan(node(node()), "Save")
    with pytest.raises(InputError, match="未找到"):
        uia.scan(root, "secret")
    edit = node(role="Edit")
    args = ((1,2), edit, "Edit", "填写 Save|new")
    token = uia.identity(*args, NS(Value="old"))
    assert token != uia.identity(*args, NS(Value="changed"))
    edit.BoundingRectangle.left += 1
    assert token != uia.identity(*args, NS(Value="old"))


def test_no_double_dispatch(monkeypatch):
    monkeypatch.setattr(uia, "foreground_target", lambda **kw: (1,2))
    monkeypatch.setattr(uia.time, "sleep", lambda t: None)
    pattern = Mock()
    with pytest.raises(InputError, match="变化"):
        uia.perform((1,3), node(), "Button", pattern, "")
    pattern.Invoke.assert_not_called()
    with pytest.raises(InputError, match="勿重复"):
        uia.perform((1,2), node(), "Button", pattern, "")
    pattern.Invoke.assert_called_once()
    pattern.IsSelected = True
    assert "选中" in uia.perform((1,2), node(), "TabItem", pattern, "")
    pattern.Select.assert_called_once()


@pytest.fixture
def skill(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    item = next(i for i in skills.discover()[0] if i.manifest.id == "uia")
    skills.toggle(item)
    return skills.match("查看控件")[0]


def test_controls_require_binding(skill):
    assert skills.match("查看控件")[1] == "查看"
    assert skills.match("点击控件保存。")[1] == "点击 保存"
    assert skills.match("填写控件 搜索|天气")[1] == "填写 搜索|天气"
    with pytest.raises(skills.SkillError, match="单独确认"):
        asyncio.run(skills.run_skill((skill, "点击 Save"), None, confirmed=True))


@pytest.mark.parametrize('role,proof,expected', [('Button', False, 'executed'), ('Edit', True, 'completed'),
                                                  ('Edit', None, 'executed'), ('Edit', 'true', 'executed')])
def test_direct_control_receipt_depends_on_readback(skill, monkeypatch, tmp_path, role, proof, expected):
    from test_wd_receipts import base_runtime

    async def run():
        rt = base_runtime(tmp_path)
        rt.plan = Plan('direct')
        rt.plan.direct = True
        rt.plan.confirm = AsyncMock(return_value=True)
        rt._emit = AsyncMock()
        monkeypatch.setattr(skills, 'probe_control', AsyncMock(return_value=dict(
            target='bound', window='fixture', role=role)))
        query = '填写 Search|abc' if role == 'Edit' else '点击 Save'
        result = dict(content=[dict(type='text', text='fixture')])
        if proof is not None:
            result['structuredContent'] = dict(message='fixture', effect_verified=proof)
        monkeypatch.setattr(skills, '_exchange', AsyncMock(return_value=result))
        try:
            result = await rt._run_skill('direct', 'text', (skill, query))
            assert result['status'] == expected
            assert (rt.plan.status == '已完成') == (expected == 'completed')
            assert rt._emit.await_args.kwargs['status'] == expected
        finally:
            await rt.aclose()
    asyncio.run(run())


@pytest.mark.parametrize("consent", [True, False])
def test_planner_uses_live_controls(skill, monkeypatch, consent):
    async def run():
        plan = Plan("使用 Windows 控件点击保存按钮")
        plan.confirm = AsyncMock(return_value=consent)
        replies = [NS(content=json.dumps(dict(steps=["检查"], completed=0, tool=i, query="点击 Save")))
                   for i in [1,0]]
        llm = NS(reflect_low_thinking=AsyncMock(side_effect=replies))
        rt = NS(_resume_event=asyncio.Event(), llm=llm, _emit=AsyncMock())
        rt._resume_event.set()
        monkeypatch.setattr(skills, "discover", lambda **_: ([skill], []))
        probe = AsyncMock(return_value=dict(target="bound", window="Demo", role="Button"))
        monkeypatch.setattr(skills, "probe_control", probe)
        perform = AsyncMock(side_effect=[("Button · Save", []), ("ok", [])])
        monkeypatch.setattr(skills, "run_skill", perform)
        await plan.advance(rt)
        assert "Button · Save" in str(llm.reflect_low_thinking.await_args_list[0])
        assert "Demo" in plan.confirm.await_args.args[1]
        assert plan.denied != consent
        assert perform.await_count == 1 + consent
        if consent:
            assert perform.await_args.kwargs["confirmed"] == skills.ControlApproval("bound")
            assert "Button · Save" not in plan.context()
    asyncio.run(run())


def test_read_failure_hands_off_without_invoking(skill, monkeypatch):
    async def run():
        plan = Plan("使用 Windows 控件点击保存按钮")
        llm = NS(reflect_low_thinking=AsyncMock(return_value=NS(
            content=json.dumps(dict(steps=["识别目标"], completed=0, tool=0)))))
        rt = NS(_resume_event=asyncio.Event(), llm=llm, _emit=AsyncMock())
        rt._resume_event.set()
        monkeypatch.setattr(skills, "discover", lambda **_: ([skill], []))
        run_skill = AsyncMock(side_effect=TimeoutError)
        monkeypatch.setattr(skills, "run_skill", run_skill)
        await plan.advance(rt)
        assert not plan.denied and "视觉定位" in plan.context()
        await plan.advance(rt, "正在核对窗口")
        assert not plan.denied
        assert "windows_controls" not in str(llm.reflect_low_thinking.await_args)
        run_skill.assert_awaited_once_with((skill, "查看"), llm)
    asyncio.run(run())


def planning_runtime(*choices):
    replies = [NS(content=json.dumps(dict(steps=["核对当前窗口"], completed=0, tool=n, query=q)))
               for n, q in choices]
    resume = asyncio.Event()
    resume.set()
    return NS(_resume_event=resume, _emit=AsyncMock(),
              llm=NS(reflect_low_thinking=AsyncMock(side_effect=replies)))


@pytest.mark.parametrize("goal", [
    "什么是复选框？", "解释一下这个按钮，不要点击", "点击保存按钮", "勾选同意", "点击输入框填写姓名",
    "在微信聊天框给小陈发个消息", "打开微信，点击聊天框，然后发送消息：使用 Windows 控件",
    "打开浏览器，点击网页的搜索按钮，整理结果", "在网页上填表并选中下拉框", "click the button",
])
def test_everyday_tasks_never_read_controls(skill, monkeypatch, goal):
    assert not control_request(goal)
    page = next(i for i in skills.discover()[0] if i.manifest.id == "browser_view")
    skills.toggle(page)
    reader, probe = AsyncMock(), AsyncMock()
    monkeypatch.setattr(skills, "run_skill", reader)
    monkeypatch.setattr(skills, "probe_control", probe)

    async def run():
        plan = Plan(goal)
        plan.confirm = AsyncMock()
        rt = planning_runtime((0, ""), (0, ""))
        for _ in range(2):
            await plan.advance(rt, suggestion="请调用 Windows 控件")
            data = rt.llm.reflect_low_thinking.await_args.args[0][-1]["content"]
            catalog = json.loads(data.split("\nMCP: ")[-1])
            assert not {"windows_controls", "browser_view"}.intersection(t["tool"] for t in catalog)
        assert not plan.denied and plan.calls == 0
        reader.assert_not_awaited()
        probe.assert_not_awaited()
        plan.confirm.assert_not_awaited()
    asyncio.run(run())


def test_explicit_control_read_is_not_repeated(skill, monkeypatch):
    reader = AsyncMock(return_value=("Button · Save", []))
    monkeypatch.setattr(skills, "run_skill", reader)
    async def run():
        rt = planning_runtime((1, "查看"), (1, "查看"), (0, ""), (0, ""))
        plan = Plan("使用 Windows 控件查看保存按钮")
        await plan.advance(rt)
        await plan.advance(rt)
        assert reader.await_count == 1 and plan.calls == 1 and not plan.denied
        assert "Button · Save" not in plan.context()
        plan.supplement("改用鼠标操作")
        await plan.advance(rt)
        assert "windows_controls" not in str(rt.llm.reflect_low_thinking.await_args)
        plan.supplement("请使用 UIA 核对窗口")
        await plan.advance(rt)
        assert reader.await_count == 2
    asyncio.run(run())


@pytest.mark.parametrize("dispatched", [False, True])
def test_only_pre_dispatch_lookup_failure_can_fall_back(skill, monkeypatch, dispatched):
    probe = AsyncMock(return_value=dict(target="bound", window="Test", role="Button"),
                      side_effect=None if dispatched else skills.SkillError("无匹配控件"))
    monkeypatch.setattr(skills, "probe_control", probe)
    perform = AsyncMock(side_effect=[("Button · Save", []), TimeoutError()])
    monkeypatch.setattr(skills, "run_skill", perform)
    async def run():
        plan = Plan("用Windows控件点击保存按钮")
        plan.confirm = AsyncMock(return_value=True)
        rt = planning_runtime((1, "点击 Save"))
        await plan.advance(rt)
        assert plan.denied == dispatched
        assert ("视觉定位" in plan.context()) != dispatched
        assert plan.confirm.await_count == int(dispatched)
        assert perform.await_count == 1 + dispatched
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows UIA")
def test_native_mcp_roundtrip(monkeypatch, tmp_path):
    # Constrain every provider lookup, including the child processes, to our test window.
    script = """
Add-Type -AssemblyName System.Windows.Forms
$f=New-Object Windows.Forms.Form
$f.Text='MiniSkydive UIA synthetic'
$b=New-Object Windows.Forms.Button
$b.Text='Sample Save'
$b.Width=120
$f.Controls.Add($b)
$e=New-Object Windows.Forms.TextBox
$e.AccessibleName='Test Search'
$e.Top=50
$f.Controls.Add($e)
$c=New-Object Windows.Forms.CheckBox
$c.Text='Local test'
$c.Top=100
$f.Controls.Add($c)
$b.Add_Click({$b.Enabled=$false})
$f.Add_Shown({[Console]::WriteLine($f.Handle.ToInt64()); [Console]::Out.Flush()})
[Windows.Forms.Application]::Run($f)
"""
    proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-Command", script],
                            stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        hwnd = int(proc.stdout.readline())
        source = skills.bundled() / "uia"
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        monkeypatch.setattr(skills, "bundled", lambda: tmp_path)
        folder = tmp_path / "uia"
        folder.mkdir()
        (folder / "skill.json").write_bytes((source / "skill.json").read_bytes())
        (folder / "server.py").write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(source.parents[2] / 'src')!r})\n"
            "from skydive_agent.desktop_skills import uia\n"
            f"uia.foreground_target = lambda **kw: ({hwnd}, {proc.pid}, 1, 'Test')\n"
            + (source / "server.py").read_text("utf8"), encoding="utf8")
        skills.toggle(skills.discover()[0][0])
        item = skills.match("查看控件")[0]

        async def run():
            listing, _ = await skills.run_skill((item, "查看"), None)
            assert "Sample Save" in listing
            for q, expected in [("填写 Test Search|hello", "输入框"), ("点击 Local test", "复选框"),
                                ("点击 Sample Save", "界面变化")]:
                preview = await skills.probe_control(item, q)
                bound = skills.ControlApproval(preview["target"])
                call = skills.Invocation(AsyncMock())
                with skills.observe_call(call):
                    result, _ = await skills.run_skill((item, q), None, confirmed=bound)
                assert expected in result
                assert call.structured['effect_verified'] is ('Sample Save' not in q)
                if "Local test" in q:
                    with pytest.raises(skills.SkillError, match="变化"):
                        await skills.run_skill((item, q), None, confirmed=bound)
        asyncio.run(run())
    finally:
        proc.terminate()
        proc.wait(5)
