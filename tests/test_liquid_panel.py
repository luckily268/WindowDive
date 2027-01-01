"""Offline Liquid UI checks. No credentials, installed skills or network requests."""
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from windows import liquid_panel
from windows.companion import Companion, Preview, preview_root


def test_confirmation_bound_to_displayed_request():
    view = SimpleNamespace(chat=SimpleNamespace(active=True), task_control=Mock(),
                           plan={"task_id":"one","code":"765"}, reply_permission=Mock())
    panel = object.__new__(liquid_panel.LiquidPanel)
    panel.view, panel.permission, panel.generation = view, ("one","765"), 3
    event = dict(action="permission", value=True, task="one", generation=3)
    panel.dispatch(dict(event, generation=2))
    panel.dispatch(dict(event, task="other"))
    panel.dispatch(dict(event, value="yes"))
    view.plan["code"] = "892"
    panel.dispatch(event)
    view.reply_permission.assert_not_called()
    view.plan["code"] = "765"
    panel.dispatch(event)
    view.reply_permission.assert_called_once_with(True)


def test_reopen_discards_late_attachment():
    import queue

    panel = object.__new__(liquid_panel.LiquidPanel)
    panel.view = SimpleNamespace(liquid=panel, root=Mock())
    panel.inbox, panel.outbox = queue.SimpleQueue(), queue.SimpleQueue()
    panel.process, panel.send = Mock(), Mock()
    panel.process.poll.return_value = None
    panel.generation = panel.attachment_epoch = 0
    panel.files = [{"name": "previous.txt"}]
    panel.reading_files = True
    panel.closed = panel.dirty = False
    panel.park()
    assert not panel.files and not panel.reading_files
    panel.ready = panel.loaded = True
    panel.inbox.put(("attachments", [{"name": "late.txt"}], "", 0))
    panel.tick()
    assert not panel.files
    panel.send.assert_not_called()


@pytest.fixture(scope="module")
def tk_host():
    # Reuse one Tcl interpreter across panel tests, with a separate window for each.
    root = preview_root()
    root.withdraw()
    yield root
    root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows GUI")
def test_private_state_and_fallback(monkeypatch, tmp_path, tk_host):
    import tkinter as tk
    monkeypatch.setattr(liquid_panel,"HOST",tmp_path / "missing.exe")
    root = tk.Toplevel(tk_host)
    try:
        view = Preview(root, web_panel=True).view
        view.vars["token"].set("private-test-value")
        view.vars["asr_api_key"].set("private-test-value")
        view.plan["code"] = "private-test-value"
        assert "private-test-value" not in json.dumps(liquid_panel.snapshot(view))
        view.open_panel()
        root.update()
        assert not view.liquid and view.tab=="对话" and root.winfo_ismapped()
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows GUI")
def test_desktop_controls_use_real_callbacks(tk_host):
    import tkinter as tk
    root = tk.Toplevel(tk_host)
    calls, saved = [], []
    try:
        v = Companion(root, send=lambda text: calls.append(text) or True, stop=lambda: None,
                      close=root.destroy, settings=saved.append, task_control=lambda a,d: calls.append((a,d)) or True)
        v.receive("connected", True)
        v.open_panel()
        bridge = object.__new__(liquid_panel.LiquidPanel)
        bridge.view, bridge.send = v, Mock()
        bridge.files, bridge.reading_files = [], False
        bridge.dispatch(dict(action="submit", value="一条测试消息"))
        assert calls == ["一条测试消息"]
        v.receive("task.plan", dict(task_id="t", goal="test", code="123", permission="需要确认"))
        assert "1 2 3" in liquid_panel.snapshot(v)["plan"]["voice"]
        bridge.dispatch(dict(action="amend", task="t", value="授权期间不应提交"))
        assert bridge.send.call_args.kwargs["amended"] is False
        v.receive("task.plan", dict(task_id="t", goal="test", steps=["检查"]))
        bridge.dispatch(dict(action="amend", task="other", value="不应提交"))
        bridge.dispatch(dict(action="amend", task="t", value="补充"))
        assert calls[1:] == [("task.amend", {"task_id":"t","text":"补充"})]
        bridge.dispatch(dict(action="save", value={"url":"https://example.invalid"}))
        assert not saved
        bridge.dispatch(dict(action="save", value={"model":"test-model", "token":"test-only"}))
        assert saved[0]["model"]=="test-model" and saved[0]["token"]=="test-only"
        assert not v.vars["token"].get()
        v.save_menu = Mock(return_value=True)
        bridge.dispatch(dict(action="review", value="smart"))
        v.save_menu.assert_called_once_with({"review_mode": "smart"})
        assert calls[-1] == ("task.mode", {"review_mode": "smart"})
        assert liquid_panel.snapshot(v)["review"] == "smart"
        bridge.dispatch(dict(action="review", value="invalid"))
        assert v.review_mode == "smart"
        active = v.chat.active
        v.receive("say", dict(voice_reply=True, prompt="打开表格", text="刚才调用出错了，我重新尝试。"))
        assert v.chat.active is active and not v.chat.turns[-2].result
        v.clear_voice_output = Mock()
        bridge.dispatch(dict(action="miniSpeaker", value=False))
        v.save_menu.assert_called_with({"minicpm_speaker": False})
        assert liquid_panel.snapshot(v)["miniSpeaker"] is False
        v.clear_voice_output.assert_called_once()
        bridge.dispatch(dict(action="miniSpeaker", value=True))
        assert liquid_panel.snapshot(v)["miniSpeaker"] is True
        v.clear_voice_output.assert_called_once()
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows GUI")
def test_orb_turn_boundary_preserves_live_progress(tk_host):
    import tkinter as tk
    root = tk.Toplevel(tk_host)
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy)
        v.chat.sound = False
        v.receive("connected", True)
        v.receive("say.preview", dict(voice_reply=True, text="还没说完"))
        v.receive("orb.turn", None)
        assert not v.bubbles.items
        task = dict(task_id="a", state="active", title="找文档")
        v.receive("task.updated", task)
        v.receive("say", dict(task_id="a", text="正在查找"))
        v.receive("orb.turn", None)
        v.receive("task.updated", task)
        assert v.bubbles.items[-1].text == "正在查找"
        v.receive("say", dict(task_id="a", text="找到两份"))
        v.receive("task.outcome", dict(task_id="a", outcome="completed"))
        assert [item.text for item in v.bubbles.items] == ["正在查找", "找到两份"]
        v.receive("task.updated", dict(task_id="b", state="active", title="打开第一份"))
        assert all(item.key == "b" for item in v.bubbles.items)
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows GUI")
def test_task_lifecycle_and_drafts(tk_host):
    import tkinter as tk
    root = tk.Toplevel(tk_host)
    try:
        control = Mock(return_value=False)
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, task_control=control)
        v.chat.sound = False
        v.receive("connected", True)
        v.receive("task.updated", dict(task_id="new", state="active", title="整理"))
        plan = dict(task_id="new", goal="整理", steps=["检查", "汇总"], completed=0)
        v.receive("task.plan", dict(plan, amendable=False))
        assert not liquid_panel.snapshot(v)["plan"]["amendable"]
        v.receive("task.plan", plan)
        assert liquid_panel.snapshot(v)["plan"]["amendable"]
        v.receive("task.plan", dict(plan, task_id="old", code="123"))
        assert v.plan == plan
        v.layout("对话")
        v.entry_text.set("下一项")
        v.submit()
        assert v.entry.get() == "下一项" and "保留" in v.chat.notice
        v.queued_tasks = [{"id": str(i), "goal": f"待执行任务 {i}"} for i in range(32)]
        v.submit()
        assert v.entry.get() == "下一项" and "已满" in v.chat.notice
        control.assert_called_once()
        v.receive("task.outcome", dict(task_id="new", outcome="completed"))
        assert v.plan["completed"] == 2 and v.plan["status"] == "已完成"
        v.receive("task.updated", dict(task_id="other", state="active", title="打开"))
        v.receive("task.plan", dict(plan, task_id="other", code="123", permission="确认"))
        v.receive("status", "Offline")
        assert "code" not in v.plan and "permission" not in v.plan
        v.receive("task.plan", dict(plan, task_id="other", code="456"))
        assert not liquid_panel.snapshot(v)["plan"]["pending"]
        assert "断开" in v.plan["status"]
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows GUI")
def test_clear_saved_rejects_stale_ui_and_waits_for_receipt(tk_host):
    import tkinter as tk
    root = tk.Toplevel(tk_host)
    control = Mock(return_value=False)
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, task_control=control)
        panel = object.__new__(liquid_panel.LiquidPanel)
        panel.view = v
        v.receive("connected", True)
        v.receive("task.updated", dict(task_id="live", title="工作中", state="active"))
        saved = [dict(id="older", goal="待恢复", reason="暂存", inflight="")]
        queue = [dict(id="next", goal="排队")]
        v.receive("task.shelf", dict(saved=saved, queue=queue, clear_token="v1"))
        v.confirm_resume = "older"
        assert liquid_panel.snapshot(v)["clearToken"] == "v1"
        panel.dispatch(dict(action="clearSaved", value="stale"))
        panel.dispatch(dict(action='discard', value='older', revision='stale'))
        control.assert_not_called()
        request = dict(action="clearSaved", value="v1")
        panel.dispatch(request)
        assert "未发送" in v.shelf_note and not v.clear_timer and v.saved_tasks == saved
        control.reset_mock()
        control.return_value = True
        panel.dispatch(request)
        panel.dispatch(request)
        control.assert_called_once_with("task.clear_saved", {"token": "v1"})
        assert liquid_panel.snapshot(v)["clearing"] and v.saved_tasks == saved
        v.receive("task.shelf", dict(saved=[], queue=queue, clear_token="", clear_ack="v1", note="已清除"))
        assert not v.saved_tasks and not v.confirm_resume and v.clear_timer is None
        assert v.queued_tasks == queue and v.chat.active.task == "live"
    finally:
        root.destroy()


def scripted_panel(tmp_path, monkeypatch, gestures):
    # Add scripted UI gestures only to a temporary, isolated copy of the host.
    base = liquid_panel.HOST.parents[3]
    folder = tmp_path / "windows/liquid"
    (folder / "out").mkdir(parents=True)
    (tmp_path / "preview").mkdir()
    attachment = tmp_path / "预算.txt"
    attachment.write_text("测试预算", "utf8")
    monkeypatch.setattr("tkinter.filedialog.askopenfilenames", lambda **kw: (str(attachment),))
    for f in liquid_panel.HOST.parent.iterdir():
        if f.suffix in (".dll", ".exe"):
            shutil.copy(f,folder / "out")
    shutil.copy(base / "preview/liquid.html", tmp_path / "preview")
    shutil.copy(base / "windows/liquid/desktop.css",folder)
    (folder / "desktop.js").write_text((base / "windows/liquid/desktop.js").read_text("utf8")+gestures,"utf8")
    monkeypatch.setattr(liquid_panel, "HOST", folder / "out/LiquidPanel.exe")
    monkeypatch.setenv("LOCALAPPDATA",str(tmp_path))


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_right_click_raises_menu_over_topmost_window(tmp_path, monkeypatch, tk_host):
    import ctypes
    from ctypes import wintypes
    import tkinter as tk

    scripted_panel(tmp_path, monkeypatch, "")
    root, cover = tk.Toplevel(tk_host), tk.Toplevel(tk_host)
    user = ctypes.WinDLL("user32")
    user.GetAncestor.restype = user.WindowFromPoint.restype = wintypes.HWND
    user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user.WindowFromPoint.argtypes = [wintypes.POINT]
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, *([ctypes.c_int] * 4), wintypes.UINT]

    def wait_for(condition, timeout=4):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            root.update()
            if condition():
                return True
            time.sleep(.01)
        return False

    def front_window():
        return user.GetAncestor(user.WindowFromPoint(point), 2)  # GA_ROOT

    def menu_on_top():
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(front_window(), ctypes.byref(pid))
        return host.ready and pid.value == host.process.pid

    try:
        view = Preview(root, web_panel=True).view
        root.update()
        x, y = root.winfo_screenwidth() // 2, root.winfo_screenheight() // 2
        view.anchor = (x + 100, y + 100)
        point = wintypes.POINT(x, y)
        cover.overrideredirect(True)
        cover.update()
        blocker = user.GetAncestor(cover.winfo_id(), 2)
        assert user.SetWindowPos(blocker, -1, x-120, y-85, 240, 170, 0x40)
        assert wait_for(lambda: front_window() == blocker), (
            blocker, front_window(), cover.winfo_geometry(), cover.winfo_ismapped(), x, y)
        view.canvas.event_generate("<Button-3>", x=20, y=20)
        host = view.liquid
        def panel_metrics():
            rects = []
            @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def inspect(hwnd, param):
                pid = wintypes.DWORD()
                user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == host.process.pid and user.IsWindowVisible(hwnd):
                    bounds = wintypes.RECT()
                    user.GetWindowRect(hwnd, ctypes.byref(bounds))
                    rects.append((bounds.left, bounds.top, bounds.right, bounds.bottom, user.GetWindowLongW(hwnd, -20)))
                return True
            user.EnumWindows(inspect, 0)
            return rects
        assert host and wait_for(menu_on_top, 15), (
            panel_metrics() if host else None, view.anchor, (x, y), front_window(), blocker, host and host.ready,
            host and host.process.poll(), view.tab, view.liquid is host)
        # A second right click raises the same panel without switching tabs.
        view.layout("设置")
        assert user.SetWindowPos(blocker, -1, x-120, y-85, 240, 170, 0x40)
        assert wait_for(lambda: front_window() == blocker)
        view.open_panel()
        assert wait_for(menu_on_top) and view.tab == "设置"
        view.layout()
        assert wait_for(lambda: front_window() == blocker)
        view.open_panel()
        assert view.liquid is host and wait_for(menu_on_top)
        host.close()
        assert host.process.wait(5) == 0
    finally:
        cover.destroy()
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_roundtrip(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    gestures = r"""
    ;(()=>{
      let phase=0
      chrome.webview.addEventListener('message',({data})=>{
        if(phase===-1 && data.files?.length===1){
          if(!$('.attachments button').textContent.includes('预算.txt'))throw Error('attachment')
          $('.attachments button').click()
          phase=-2
          return
        }
        if(phase===-2 && data.files?.length===0){
          phase=1
          $('#ideas button').click()
          $('#send').click()
          return
        }
        if(!data.state)return
        if(phase===0){
          phase++
          const tab=i=>all('nav button')[i].click()
          tab(2)
          for(let i=0;i<9;i++){
            all('.pref')[i].click()
            if(!$('#back')||!$('#detail').children[1])throw Error('page '+i)
            if(i===1)all('#detail .segments button').find(b=>b.textContent==='严格').click()
            $('#back').click()
          }
          all('.pref')[0].click()
          const select=name=>all('#detail .segments button').find(b=>b.textContent===name).click()
          select('MiniCPM-o')
          $('#mini-upload').value='37'
          select('独立 API')
          if(!$('#vision-url').offsetWidth || $('#detail').textContent.includes('经典菜单'))throw Error('model roles')
          $('#vision-url').value='https://vision.example/v1'
          $('#vision-model').value='demo-vision'
          $('#task-model').value='demo-custom'
          $('#detail .primary').click()
          tab(0)
          $('#mode').click()
          all('dialog .row')[3].click()
          phase=-1
          $('#attach').click()
        }else if(phase===1 && data.state.turns[0]?.result){
          phase++
          $('#msg').value='draft'
          $('#fold').click()
        }else if(phase===2 && data.route){
          phase++
          if($('#msg').value==='draft' && !$('#detail input'))setTimeout(()=>$('#fold').click(),400)
        }
      })
    })()
    """
    scripted_panel(tmp_path, monkeypatch, gestures)
    root = tk.Toplevel(tk_host)
    try:
        demo = Preview(root,web_panel=True)
        v = demo.view
        v.chat.sound = False
        root.update()
        deadline = time.monotonic() + 12
        while not (v.cached_panel and v.cached_panel.loaded) and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        cached = v.cached_panel
        assert cached and not v.liquid and not v.tab
        v.canvas.event_generate("<Button-3>", x=v.p(28), y=v.p(28))
        host = v.liquid
        assert host is cached
        deadline=time.monotonic()+18
        while v.liquid and time.monotonic()<deadline:
            root.update()
            time.sleep(.01)
        assert host.loaded and not host.closed and v.cached_panel is host
        assert not v.tab and v.web_draft=="draft"
        assert v.reasoning_mode=="deep" and v.vars["model"].get()=="demo-custom"
        assert v.vars["vision_model"].get()=="demo-vision" and v.vars["minicpm_enabled"].get()=="1"
        assert v.vars['minicpm_upload_mib'].get() == '37'
        assert v.review_mode=="always"
        assert v.chat.turns[-1].prompt=="框选翻译第一段"
        assert v.chat.turns[-1].result=="已完成"
        start = time.monotonic()
        v.open_panel()
        while not host.ready and time.monotonic()-start < 4:
            root.update()
            time.sleep(.005)
        assert host.ready and v.liquid is host
        print("Warm reopen (ms)", round((time.monotonic()-start)*1000))
        deadline = time.monotonic() + 3
        while v.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.005)
        assert v.cached_panel is host and v.web_draft == "draft"
        host.close()
        assert host.process.wait(5)==0
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_timing_in_history_only(tmp_path, monkeypatch, tk_host):
    import tkinter as tk

    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let requested=false
      chrome.webview.addEventListener('message',({data})=>{
        if(!requested && data.state?.turns?.length && !data.state.turns[0].timing){
          requested=true
          chrome.webview.postMessage({action:'history'})
        }
        if(data.history){
          $('dialog .row').click()
          const text=$('dialog').textContent
          if(['本轮前台耗时','1.23 秒','420 ms','执行模型 · 2 次','直接执行 → 空闲核验',
              '首次回复或操作反馈','451 ms','语音分句结束到首次反馈','612 ms',
              '偏航后恢复操作','1 / 2 次','恢复用时','352 ms']
            .every(label=>text.includes(label)))$('#fold').click()
        }
      })
    })()
    """)
    root = tk.Toplevel(tk_host)
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True)
        v.chat.sound = False
        v.chat.begin("测试窗口", "1")
        timing = dict(elapsed_ms=1230, first_action_ms=420, routes=["direct", "idle_review"],
                      first_response_ms=451, voice_to_response_ms=612, recovery_attempts=2, recovery_ms=[352],
                      phases={"action_model": {"ms": 840, "count": 2}})
        v.chat.receive("task.outcome", dict(task_id="1", outcome="executed", timing=timing))
        v.layout("对话")
        host = v.liquid
        deadline = time.monotonic() + 15
        while v.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert host and host.loaded and v.cached_panel is host
        host.close()
        assert host.process.wait(5) == 0
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_delivery_receipt(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    from skydive_agent.desktop_skills import workbook_check

    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      chrome.webview.addEventListener('message',({data})=>{
        if(!data.state)return
        const text=$('#tasks').textContent
        if(text.includes('文件核验通过 · 1 份工作簿 · 3 行数据 · 2 行含图 · 桌面')
            && !JSON.stringify(data.state).includes('internal-fixture'))$('#fold').click()
      })
    })()
    """)
    root = tk.Toplevel(tk_host)
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True)
        checks = {"internal-fixture.xlsx": {"通过": True, "数据行": 3, "配图行": 2, "位置": "桌面"}}
        v.plan = dict(goal="生成工作簿", status="已完成", receipt=workbook_check.receipt(checks))
        v.layout("任务")
        host = v.liquid
        assert host
        deadline = time.monotonic() + 15
        while v.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert host.loaded and not host.closed and v.cached_panel is host
        host.close()
        assert host.process.wait(5) == 0
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_guide(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    from skydive_agent import agent_skills, windows_skills

    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let phase=0
      chrome.webview.addEventListener('message',({data})=>{
        if(!data.state)return
        if(phase===0){
          phase++
          all('.pref')[4].click()
          return
        }
        const b=$('[data-skill="guide:skill-template"]')
        if(!b)return
        const content=$('#detail').textContent
        if(phase===1 && content.includes('规划技能') && content.includes('MCP 工具') && b.textContent.includes('启用')){
          phase++
          b.click()
        }else if(phase===2 && b.textContent.includes('停用')){
          const test=all('#detail button').find(n=>n.textContent==='测试连接')
          if(!test)return
          phase++
          test.click()
        }else if(phase===3 && content.includes('连接正常')){
          phase++
          all('#detail button').find(n=>n.textContent==='清单').click()
          if(!pop.textContent.includes('count'))return
          pop.close()
          all('#detail button').find(n=>n.textContent.includes('添加 MCP 服务')).click()
          const fill=all('dialog button').find(n=>n.textContent.includes('Excel MCP'))
          fill.click()
          if($('#msg').value!=='安装 Excel MCP')return
          $('#msg').value=''
          $('#fold').click()
        }
      })
    })()
    """)
    shutil.copytree(windows_skills.bundled() / "skill-template", windows_skills.home() / "skills/skill-template")
    counter = next(s for s in windows_skills.discover()[0] if s.folder.name == "word-count")
    windows_skills.toggle(counter)
    approval = Mock(return_value=True)
    monkeypatch.setattr("tkinter.messagebox.askyesno", approval)
    root = tk.Toplevel(tk_host)
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True)
        v.layout("设置")
        host = v.liquid
        assert host
        deadline = time.monotonic() + 18
        while v.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert host.loaded and not host.closed and v.cached_panel is host
        approval.assert_not_called()
        enabled, errors = agent_skills.discover(enabled_only=True)
        assert not errors and [g.manifest.name for g in enabled] == ["skill-template"]
        assert v.mcp_status[counter.panel_id][2] == ["count"]
        snapshot = json.dumps(liquid_panel.snapshot(v), ensure_ascii=False)
        for line in agent_skills.load(enabled[0]).splitlines():
            if line.strip():
                assert json.dumps(line, ensure_ascii=False)[1:-1] not in snapshot
        v.send.assert_not_called()
        host.close()
        assert host.process.wait(5) == 0
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_voiceprint(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    from windows.voiceprint_setup import VoiceSetup
    from skydive_agent.audio.voiceprint import Profile
    import numpy as np

    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let phase=0
      chrome.webview.addEventListener('message',({data})=>{
        if(!data.state)return
        const info=data.state.enrollment
        if(phase===0){
          phase++
          all('.pref')[2].click()
          $('#voiceprint').click()
        }else if(phase<=3 && info && !info.busy && info.record.includes('第 '+phase+' 句')){
          phase++
          $('dialog .primary').click()
        }else if(phase===4 && info?.ready && data.state.voiceprintBound){
          phase++
          $('dialog .primary').click()
        }else if(phase===5 && info?.message==='声纹匹配成功。'){
          phase++
          $('dialog .warn').click()
        }else if(phase===6 && info?.confirm && data.state.voiceprintBound){
          phase++
          $('dialog .warn').click()
        }else if(phase===7 && info && !data.state.voiceprintBound){
          phase++
          pop.close()
        }else if(phase===8 && !info && $('#voiceprint').textContent.includes('绑定')){
          phase++
          $('#fold').click()
        }
      })
    })()
    """)
    calls = []

    def sample(self, test):
        calls.append(test)
        self.events.put(("done", "声纹匹配成功。") if test else ("sample", np.ones(512)))

    monkeypatch.setattr(VoiceSetup, "_worker", sample)
    root = tk.Toplevel(tk_host)
    profile = Profile(tmp_path)
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, mute=Mock(),
                      voice_profile=profile, web_panel=True)
        v.layout("设置")
        host = v.liquid
        assert host
        deadline = time.monotonic() + 18
        while v.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert host.loaded and not host.closed and v.cached_panel is host
        assert not v.tab and not v.voice_setup
        assert calls == [False, False, False, True]
        assert not profile.path.exists()
        v.mute.assert_called_once()
        v.send.assert_not_called()
        host.close()
        assert host.process.wait(5) == 0
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_clear_saved_only(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let sent=false
      chrome.webview.addEventListener('message',({data})=>{
        if(!data.state)return
        const button=$('#tasks .saved-heading button')
        if(!sent&&button){
          sent=true
          button.click()
          button.click()
        }else if(sent&&!button&&$('#tasks').textContent.includes('排队任务')&&!data.state.saved.length){
          $('#fold').click()
        }
      })
    })()
    """)
    root = tk.Toplevel(tk_host)
    calls = []
    queue = [dict(id="queue", goal="排队任务")]
    def control(kind, data):
        calls.append((kind, data))
        v.receive("task.shelf", dict(saved=[], queue=queue, clear_ack="revision"))
        return True
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True, task_control=control)
        v.receive("connected", True)
        v.receive("task.shelf", dict(saved=[dict(id="saved", goal="暂存任务", inflight="")],
                                     queue=queue, clear_token="revision"))
        v.layout("任务")
        deadline = time.monotonic() + 12
        while v.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert calls == [("task.clear_saved", {"token": "revision"})]
        assert v.cached_panel and not v.saved_tasks and v.queued_tasks == queue
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_queue_and_amend(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let phase=0
      chrome.webview.addEventListener('message',({data})=>{
        const box=$('#msg')
        if(!phase && data.state){
          phase=1
          if(box.tagName!=='TEXTAREA'||$('#amend-current').hidden)throw Error('composer')
          if(!$('#notice').textContent.includes('1/2'))throw Error('badge')
          box.value='只看国内\n按价格排序'
          box.dispatchEvent(new Event('input'))
          for(const flags of [{isComposing:true},{shiftKey:true}]){
            box.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',...flags}))
            if($('#send').disabled)throw Error('unexpected send')
          }
          $('#amend-current').click()
          $('#amend-current').click()
          box.value='下一项'
        }else if(phase===1 && data.amended){
          phase=2
          if(box.value!=='下一项')throw Error('lost edits')
          box.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter'}))
          $('#send').click()
        }else if(phase===2 && data.submitted){
          phase=3
          if(!box.value)$('#fold').click()
        }
      })
    })()
    """)
    root = tk.Toplevel(tk_host)
    calls = []
    try:
        v = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True,
                      task_control=lambda kind, data: calls.append((kind, data)) or True)
        v.receive("connected", True)
        v.receive("task.updated", dict(task_id="t", title="整理", state="active"))
        v.receive("task.plan", dict(task_id="t", goal="整理", steps=["读取", "比较"], completed=1))
        v.open_panel()
        deadline = time.monotonic()+12
        while v.liquid and time.monotonic()<deadline:
            root.update()
            time.sleep(.01)
        assert calls == [("task.amend", {"task_id":"t", "text":"只看国内\n按价格排序"}),
                         ("input.text.append", {"text":"下一项"})]
        assert v.cached_panel and not v.web_draft
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_local_file_and_alias_controls(tmp_path, monkeypatch, tk_host):
    import tkinter as tk
    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let phase=0
      chrome.webview.addEventListener('message',({data})=>{
        if(phase===0&&data.state){
          phase=1
          all('.target-choice')[1].click()
          all('nav button')[2].click()
          all('.pref')[1].click()
          all('#detail input[type="checkbox"]').at(-1).click()
          $('#back').click()
          all('.pref')[2].click()
          all('#detail button').find(b=>b.textContent.includes('个人词典')).click()
        }else if(phase===1&&data.dictionary){
          phase=2
          $('dialog .primary').click()
          all('dialog input')[0].value='小绿'
          all('dialog input')[1].value='微信'
          $('dialog .primary').click()
        }else if(phase===2&&data.dictionary&&$('.alias-item')?.textContent.includes('小绿')){
          phase=3
          pop.close()
          $('#fold').click()
        }
      })
    })()
    """)
    root = tk.Toplevel(tk_host)
    calls = []

    def control(kind, data):
        calls.append((kind, data))
        if kind == "target.dictionary":
            items = {} if data["op"] == "list" else {data["alias"]: data["target"]}
            view.receive(kind, dict(items=items, persistent=True))
        return True

    try:
        view = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True,
                         task_control=control, save_menu=lambda _: True)
        view.receive("connected", True)
        view.receive("target.choices", dict(token="unique", choices=["报价单1.xlsx", "报价单2.xlsx"]))
        view.open_panel()
        deadline = time.monotonic() + 12
        while view.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert calls == [("target.pick", dict(token="unique", index=2)),
                         ("task.mode", dict(online_help=False)), ("target.dictionary", dict(op="list")),
                         ("target.dictionary", dict(op="set", alias="小绿", target="微信"))]
        assert not view.liquid
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32" or not liquid_panel.HOST.exists(), reason="Build LiquidPanel first")
def test_webview2_live_card_and_handoff(tmp_path, monkeypatch, tk_host):
    """Click the actual WebView controls against simulated service events."""
    import tkinter as tk
    scripted_panel(tmp_path, monkeypatch, r"""
    ;(()=>{
      let phase=0
      const action=text=>Array.from(document.querySelectorAll('#activity button')).find(b=>b.textContent===text)
      chrome.webview.addEventListener('message',({data})=>{
        if(!data.state)return
        if(!phase){
          if($('#activity progress').value!==2||!$('#notice').textContent.includes('2/4'))throw Error('graph')
          if($('#log .stream').textContent!=='临时回复')throw Error('stream')
          phase=1
          action('暂停').click()
        }else if(phase===1&&data.state.plan.paused){
          phase=2
          action('继续').click()
        }else if(phase===2&&!data.state.plan.paused){
          phase=3
          action('我来操作').click()
        }else if(phase===3&&!data.state.busy&&action('交还 AI')){
          phase=4
          action('交还 AI').click()
          $('#fold').click()
        }
      })
    })()
    """)
    root = tk.Toplevel(tk_host)
    calls = []

    def control(kind, data):
        calls.append((kind, data))
        if kind == "task.pause":
            view.receive("status", "Task paused" if data["paused"] else "Working")
        if kind == "task.takeover":
            view.receive("task.shelf", dict(queue=[], saved=[
                dict(id="saved", goal="复核", reason="已交给你操作", inflight="")]))
            view.receive("task.outcome", dict(task_id="test", outcome="paused", reason="已交给你操作"))
        return True

    try:
        view = Companion(root, send=Mock(), stop=Mock(), close=root.destroy, web_panel=True, task_control=control)
        view.receive("connected", True)
        view.receive("task.updated", dict(task_id="test", title="复核", state="active",
                                          can_pause=True, can_takeover=True))
        view.receive("task.plan", dict(task_id="test", goal="复核", steps=["A", "B", "C", "汇总"], completed=0,
                                       milestones=dict(ids=[1, 2, 3, 4], done=[2, 3], ready=[1])))
        view.receive("say.preview", dict(task_id="test", text="临时回复"))
        view.open_panel()
        deadline = time.monotonic() + 12
        while view.liquid and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert calls == [("task.pause", dict(task_id="test", paused=True)),
                         ("task.pause", dict(task_id="test", paused=False)),
                         ("task.takeover", dict(task_id="test")),
                         ("task.resume", dict(id="saved", checked=False))]
    finally:
        root.destroy()
