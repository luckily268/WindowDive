"""Exercise the conversation model without Tk, and the real preview on Windows."""

import io
import queue
import sys
import wave

import pytest

from windows.companion import Conversation, FAILURE, Preview, chime_wav, preview_root


def test_panel_save_keeps_blank_secrets_and_updates_runtime(tmp_path, monkeypatch):
    from windows import miniskydive_win as win

    monkeypatch.setattr(win, "_win_settings_path", lambda: tmp_path / "settings.json")
    win._save_win_settings({"token": "existing", "asr_api_key": "existing-audio"})
    client = object.__new__(win.MiniSkydiveWindowsClient)
    client.ui_queue = queue.Queue()
    applied = []

    def apply(payload, device):
        applied.append((payload, device))
        return True, ""

    client._push_settings_to_backend = apply
    client._save_panel_settings(
        {
            "url": "https://example.com/v1",
            "model": "test-model",
            "token": "",
            "asr_api_key": "",
            "asr_mode": "local",
            "virtual_cursor": True,
            "device_target": "windows",
            "completion_sound": False,
            "thinking_mode": "off",
            "capture_max_edge": 1920,
            "capture_jpeg_quality": 85,
        }
    )
    assert client.ui_queue.get(timeout=3) == ("saved", "已保存并应用")
    saved = win._load_saved_win_settings()
    assert saved["token"] == "existing" and saved["asr_api_key"] == "existing-audio"
    assert not saved["completion_sound"]
    data, target = applied[0]
    assert target == "windows" and data["model"] == "test-model"
    assert "token" not in data and "asr_api_key" not in data
    assert data["thinking_mode"] == saved["thinking_mode"] == "off"
    assert data["capture"] == {"max_edge": 1920, "jpeg_quality": 85}
    assert client.max_edge == saved["capture_max_edge"] == 1920
    assert client.jpeg_quality == saved["capture_jpeg_quality"] == 85


def test_typed_request_and_server_echo_make_one_turn():
    tones = []
    chat = Conversation(lambda: tones.append(True))
    chat.begin("整理今天的待办")
    chat.receive("task.updated", {"task_id": "1", "title": "整理今天的待办", "state": "active"})
    chat.receive("action", "type")
    chat.receive("say", "已完成第一项")
    chat.receive("say", "已经整理好了。")
    for _ in range(2):
        chat.receive("task.outcome", {"task_id": "1", "outcome": "completed"})
    assert len(chat.turns) == 1
    assert chat.turns[0].actions == ["输入文字"]
    assert chat.summary()[:2] == ("已完成", "已经整理好了。")
    assert tones == [True]


@pytest.mark.parametrize(("code", "hint"), [("model_auth", "HTTP 401"), ("local", "本地指令")])
def test_panel_keeps_actionable_error_on_task_outcome(code, hint):
    chat = Conversation(lambda: None)
    chat.begin("执行任务", "12")
    chat.receive("error", code)
    chat.receive("task.outcome", {"task_id": "12", "outcome": "error"})
    assert hint in chat.summary()[1]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop companion")
def test_panel_submit_after_disconnect_and_restore_settings(tk_host):
    import tkinter as tk
    from windows.companion import Companion

    root = tk.Toplevel(tk_host)
    sent, settings = [], []
    try:
        def send(text):
            sent.append(text)
            return len(sent) > 1

        updates = []
        muted = []
        view = Companion(root, send=send, stop=lambda: None, close=root.destroy, settings=settings.append,
                         mute=lambda: muted.append(True),
                         check_updates=lambda: updates.append("check"), download_update=updates.append,
                         install_update=updates.append,
                         version="0.3.0")
        view.receive("connected", True)
        view.open_panel()
        view.set_live(False, standby=True)
        assert view.standby and not view.live
        from types import SimpleNamespace
        view.hit(SimpleNamespace(x=view.p(265), y=view.p(27)))()
        assert muted == [True]
        view.set_live(False)
        assert not view.standby
        view.show_updates()
        view.check_updates()
        assert updates == ["check"] and view.page == "通用"
        view.receive("update_result", ("发现新版 v0.4.0", "v0.4.0"))
        assert view.new_version == "v0.4.0" and not view.checking
        update_button = SimpleNamespace(x=view.p(291), y=view.p(244))
        view.hit(update_button)()
        view.start_update()
        assert updates == ["check", "v0.4.0"]
        view.receive("update_progress", "下载中 50%")
        assert view.checking
        view.receive("update_download", ("已校验", ("test.exe", "digest")))
        assert len(updates) == 2
        view.hit(update_button)()
        assert updates[-1] == ("test.exe", "digest")
        view.choose("auto_update_check", "0")
        view.choose("page", "语音与控制")
        assert view.vars["wake_word"].get() == "1" and view.wake_supported()
        view.choose("wake_word", "0")
        view.layout("对话")
        view.receive("config", {"thinking_mode": "on", "capture_max_edge": 1920})
        view.layout("设置")
        assert view.vars["thinking_mode"].get() == "on"
        view.choose("thinking_mode", "off")
        view.save()
        assert settings[0]["thinking_mode"] == "off" and settings[0]["capture_max_edge"] == 1920
        assert not settings[0]["auto_update_check"] and not settings[0]["wake_word"]
        view.receive("saved", "已保存并应用")
        view.layout("对话")
        view.entry.insert("end", "打开记事本")
        view.submit()
        assert not view.chat.active and view.entry.get() == "打开记事本"
        view.receive("connected", True)
        view.submit()
        assert view.entry.get() == "" and len(view.chat.turns) == 1
        view.chat.sound = False
        view.receive("task.updated", {"task_id": "1", "title": sent[-1], "state": "active"})
        view.receive("say", "本地执行 · 记事本")
        view.receive("task.outcome", {"task_id": "1", "outcome": "completed"})
        assert len(view.chat.turns) == 1 and view.chat.summary()[1] == "本地执行 · 记事本"
    finally:
        root.destroy()


def test_voice_events_only_queue_activity_flags():
    from windows.miniskydive_win import MiniSkydiveWindowsClient

    client = object.__new__(MiniSkydiveWindowsClient)
    client.ui_queue = queue.Queue()
    client.panel = object()
    client._voice_event("live.activity", {"who": "user", "active": True})
    for text in ("帮我", "帮我看看"):
        client._voice_event("live.transcript", {"text": text, "final": False})
    client._voice_event("live.activity", {"who": "user", "active": False})
    client._voice_event("live.transcript", {"text": "帮我看看日程", "final": True})
    assert list(client.ui_queue.queue) == [("hearing", flag) for flag in (True, True, True, False, False)]
    client._voice_event("live.transcript", {"text": "", "final": True})
    assert client.ui_queue.queue[-1] == ("error", "audio")


def test_pet_overlay_uses_active_monitor_and_keeps_newest_words():
    from windows.pet_hud import caption, font, place
    area = (-1920, 0, 0, 1040)
    for l in (-1920, -960, -256):
        for t in (0, 410, 772):
            rect = (l, t, l+256, t+268)
            (vx, vy), (tx, ty) = place(rect, area, (244,50), (218,39), 6)
            assert -1920 <= vx <= -244 and -1920 <= tx <= -218
            assert 0 <= vy <= 990 and 0 <= ty <= 1001
            assert ty+39 <= vy or vy+50 <= ty
            if l == -256:
                assert vx+244 < l+128
    rect = (-1000, 410, -744, 678)
    (vx, vy), _ = place(rect, area, (244, 50), (218, 39), 6)
    (other, height), _ = place(rect, area, (244, 50), (218, 39), 6, target=(vx+100, vy+20))
    assert other+244 < -872 < vx and height == vy
    rows = caption("这是较长的语音补充" * 12 + "最后一句",font(13),182)
    assert len(rows)==2 and rows[-1].endswith("最后一句")


def test_pcm_meter_distinguishes_quiet_and_loud_and_decays():
    from windows.miniskydive_win import _mic_rms
    from windows.voice_wave import Envelope

    meter = Envelope()
    for block in range(20):
        meter.update(_mic_rms(b"\x00\x00" * 960), block * 0.04)
    assert meter.sample(0.5) == 0
    # PCM16 full-scale negative samples must not overflow when squared.
    assert _mic_rms(b"\x00\x80" * 960) == 32768
    meter.update(_mic_rms(b"\x00\x20\x00\xe0" * 480), 1)
    loud = meter.sample(0.5)
    assert 0.6 < loud < 1 and meter.sample(0) == 0
    for block in range(20):
        meter.update(0, 1.1 + block * 0.04)
    assert meter.sample(0.5) < 0.01


@pytest.fixture(scope="module")
def tk_host():
    # One Tcl interpreter per process, independent toplevels per preview.
    import gc

    root = preview_root()
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop preview")
def test_voice_setup_in_settings(tk_host, tmp_path):
    import tkinter as tk
    from unittest.mock import Mock
    import numpy as np
    from skydive_agent.audio.voiceprint import Profile
    from windows.companion import Companion

    root = tk.Toplevel(tk_host)
    profile = Profile(tmp_path)
    mute = Mock()
    try:
        view = Companion(root, send=Mock(), stop=Mock(), close=root.destroy,
                         mute=mute, voice_profile=profile)
        view.layout("设置")
        view.choose("page", "语音与控制")
        view.open_voice_setup()
        mute.assert_called_once()
        setup = view.voice_setup
        for i in range(3):
            setup.events.put(("sample", np.ones(512)))
            setup.poll()
            assert profile.path.exists() == (i == 2)
        assert setup.bound
        setup.delete()
        assert profile.path.exists()
        setup.delete()
        assert not profile.path.exists()
        view.layout("对话")
        assert setup.cancel.is_set() and view.voice_setup is None
        view.send.assert_not_called()
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop preview")
def test_skill_page_and_annotation(tk_host, monkeypatch, tmp_path):
    import tkinter as tk
    from windows.companion import Companion
    from windows.miniskydive_win import MiniSkydiveWindowsClient

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = tk.Toplevel(tk_host)
    try:
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy)
        view.layout("设置")
        view.choose("page", "技能")
        assert {s.manifest.id for s in view.skills} == {
            "reader", "word-count", "ocr", "hands", "annotate", "clipboard", "multiclick",
            "browser_view", "workbook_check", "playwright", "uia", "screenshot"
        } and not view.skill_errors
        def get(name):
            return next(s for s in view.skills if s.manifest.id == name)

        monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *a, **kw: pytest.fail("unexpected permission prompt"))
        view.toggle_skill(get("word-count"))
        assert get("word-count").enabled
        view.toggle_skill(get("word-count"))
        assert not get("word-count").enabled
        import time
        downloads = []
        monkeypatch.setattr("skydive_agent.desktop_skills.installed", lambda _: False)
        monkeypatch.setattr("skydive_agent.desktop_skills.install", downloads.append)
        def download(name):
            view.toggle_skill(get(name))
            end = time.monotonic() + 2
            while view.skill_installing and time.monotonic() < end:
                root.update()
                time.sleep(.01)
            assert view.skill_installing is None

        download("annotate")
        assert downloads == ["ocr"] and get("annotate").enabled
        def offline(_):
            raise OSError
        monkeypatch.setattr("skydive_agent.desktop_skills.install", offline)
        download("hands")
        assert "失败" in view.tip and not get("hands").enabled
        client = object.__new__(MiniSkydiveWindowsClient)
        client.screen_w, client.screen_h = 1440, 840
        client.dpi_scale = 1.5
        client.canvas = c = tk.Canvas(root)
        client._ink_items = []
        for box in ([.05,.1,.55,.3], [.6,.8,.99,.97], [.1,.1,.95,.25]):
            client._apply_ink({"shape":"annotation", "params":{"box":box, "text":"测试旁注和换行。" * 50}})
            ids, _ = client._ink_items[-1]
            x,y,r,b = c.coords(ids[0])
            l,t,right,bottom = c.coords(ids[2])
            assert 0 <= l < right <= 1440 and 0 <= t < bottom <= 840
            assert r < l or x > right or y > bottom or b < t
            assert c.bbox(ids[-1])[3] <= bottom
        c.delete("all")
        client._annotation({"box": [.1, .1, .6, .2], "text": "译文",
                            "line_boxes": [[.1, .1, .6, .14], [.1, .16, .3, .2]]}, 10)
        ids, _ = client._ink_items[-1]
        assert c.coords(ids[2])[2] < c.coords(ids[0])[2] < c.coords(ids[4])[0]
        assert [i for i in ids if c.type(i) == "text"] == [ids[-1]]
        c.delete("all")
        cards = []
        for y in (.20, .24, .28):
            client._annotation({"box": [.10, y, .18, y+.03], "text": "能源"}, 10)
            ids, _ = client._ink_items[-1]
            l, t, r, b = c.coords(ids[2])
            assert r-l < 200 and all(b < prev_t or prev_b < t for prev_t, prev_b in cards)
            cards.append((t, b))
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop preview")
def test_orb_opens_wave_and_wave_closes_mic(tk_host):
    import tkinter as tk

    root = tk.Toplevel(tk_host)
    try:
        view = Preview(root).view
        wave = view.wave

        def settle():
            root.after(950, root.quit)
            root.mainloop()
            assert not wave.moving

        root.update()
        view.position(40, 70)
        original = view.anchor
        for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
            view.canvas.event_generate(event, x=view.p(29), y=view.p(29))
        assert view.live and not view.tab and wave.moving
        settle()
        assert wave.active and wave.timer and wave.win.winfo_ismapped()
        assert wave.canvas.winfo_width() == wave.width
        assert root.winfo_ismapped()
        assert abs(wave.cy - view.p(29) - 70) < view.p(96)
        view.position(view.p(320), view.p(300))
        root.update()
        assert wave.cx == view.p(320) + view.p(29)
        assert wave.cy + wave.mid < view.p(300)
        view.position(40, 70)
        root.update()
        wave.preview = False
        # Start the loud/quiet comparison without samples from the timed preview animation.
        from windows.voice_wave import Envelope
        wave.envelope = Envelope()
        wave.render(1)
        before = wave.frame.getchannel("A").point(lambda a: 255 if a > 160 else 0).getbbox()
        for _ in range(20):
            view.receive("level", 6500)
        wave.render(1)
        after = wave.frame.getchannel("A").point(lambda a: 255 if a > 160 else 0).getbbox()
        assert (after[3] - after[1]) > (before[3] - before[1])
        view.receive("hearing", True)
        assert not view.chat.notice and not view.chat.turns
        wave.canvas.event_generate("<Button-3>", x=wave.width // 2, y=wave.mid)
        root.update()
        assert view.tab == "对话" and view.live and root.winfo_ismapped()
        view.receive("hearing", False)
        view.receive("task.updated", {"state": "active", "task_id": "7", "title": "帮我看看日程"})
        assert view.body.get("1.0", "end").count("帮我看看日程") == 1
        view.chat.sound = False
        view.receive("task.outcome", {"outcome": "completed", "task_id": "7"})
        wave.canvas.event_generate("<Button-1>", x=wave.width // 2, y=wave.mid)
        assert not view.live and not view.tab
        settle()
        assert wave.timer is None and not wave.win.winfo_ismapped()
        assert root.winfo_ismapped() and view.anchor == original and view.w == view.h == 58
        view.open_mic()
        root.after(175, root.quit)
        root.mainloop()
        width = wave.frame.width
        view.receive("status", "Offline")
        assert wave.frame.width <= width
        settle()
        assert not view.live and root.winfo_ismapped()
    finally:
        root.destroy()


def test_cancel_and_expired_outcome_do_not_complete_new_turn():
    tones = []
    chat = Conversation(lambda: tones.append(True))
    chat.begin("第一次", "1")
    chat.receive("task.outcome", {"task_id": "1", "outcome": "cancelled"})
    assert chat.turns[0].result == "已停止" and not tones
    chat.begin("第二次", "2")
    chat.receive("task.outcome", {"task_id": "1", "outcome": "completed"})
    assert chat.active and chat.active.prompt == "第二次"
    chat.receive("error", "runtime")
    chat.receive("task.outcome", {"task_id": "2", "outcome": "error"})
    assert chat.summary()[1] == FAILURE and tones == [True]
    chat.receive("error", "audio")
    assert chat.notice == FAILURE


@pytest.mark.parametrize("confirmed", [True, False])
def test_idle_review_only_updates_original_turn(confirmed):
    chat = Conversation(lambda: pytest.fail("background review should stay silent"))
    chat.begin("移动窗口", "1")
    original = chat.active
    chat.receive("task.outcome", dict(task_id="1", outcome="executed"))
    assert not chat.active and "未核实" in original.latest
    chat.begin("下一条", "2")
    chat.receive("task.review", dict(task_id="1", confirmed=confirmed))
    assert chat.active.task == "2" and chat.active.prompt == "下一条"
    assert original.result == ("已完成" if confirmed else "已执行 · 未核实")
    if not confirmed:
        assert "没有重试" in original.latest


def test_limited_history_and_muted_alerts():
    chat = Conversation(lambda: pytest.fail("muted"))
    chat.sound = False
    for i in range(60):
        chat.begin(str(i))
        chat.finish("completed")
    assert len(chat.turns) == 50 and chat.turns[0].prompt == "10"
    with wave.open(io.BytesIO(chime_wav())) as sound:
        assert sound.getnframes() / sound.getframerate() == 0.5


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop preview")
def test_preview_ball_stop_resubmit_and_settings(monkeypatch, tk_host):
    import socket
    import tkinter as tk

    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("network"))
    root = tk.Toplevel(tk_host)
    try:
        demo = Preview(root)
        view = demo.view
        view.chat.sound = False
        root.update()

        def tap(x, y):
            for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
                view.canvas.event_generate(event, x=view.p(x), y=view.p(y))
                root.update()

        assert view.w == view.h == 58
        view.canvas.event_generate("<Button-3>", x=view.p(29), y=view.p(29))
        root.update()
        assert view.tab == "对话"
        view.entry.insert("end", "第一次")
        tap(315, 518)
        assert view.chat.active.prompt == "第一次"
        tap(315, 518)
        assert not demo.pending and view.chat.active is None
        view.entry.insert("end", "第二次")
        tap(315, 518)
        assert view.chat.active.prompt == "第二次"
        tap(336, 27)
        assert view.w > view.h and not view.entry.winfo_ismapped()
        tap(180, 28)
        assert not demo.pending
        view.hide_reply()
        assert view.w == view.h == 58
        view.canvas.event_generate("<Button-3>", x=view.p(29), y=view.p(29))
        root.update()
        tap(290, 78)
        tap(185, 136)
        assert view.tab == "设置" and view.fields["model"].winfo_ismapped()
        assert view.fields["token"].cget("show")
        assert view.vars["thinking_mode"].get() == "auto"
        tap(220, 193)
        assert view.vars["thinking_mode"].get() == "on"
        tap(310, 193)
        assert view.vars["thinking_mode"].get() == "off"
        tap(170, 156)
        tap(220, 193)
        assert view.vars["thinking_mode"].get() == "off"
        tap(65, 156)
        tap(46, 118)
        tap(200, 290)
        assert view.page == "画面" and view.fields["capture_max_edge"].winfo_ismapped()
        view.vars["capture_jpeg_quality"].set("110")
        tap(285, 393)
        assert "30–95" in view.tip
        view.vars["capture_jpeg_quality"].set("85")
        tap(46, 118)
        tap(200, 245)
        tap(254, 190)
        assert view.fields["asr_api_key"].winfo_ismapped()
        tap(285, 393)
        assert "预览" in view.tip
        tap(65, 78)
        tap(307, 432)
        assert "第二次" in view.body.get("1.0", "end")
        assert "第一次" in view.body.get("1.0", "end")
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows layered windows')
@pytest.mark.parametrize('case', ['existing', 'created_during_action', 'worker', 'failed', 'wave', 'task', 'subtitle'])
def test_native_pet_overlays_follow_and_avoid_target(tk_host, case, record_property):
    import ctypes as ct
    from ctypes import wintypes as wt
    import tkinter as tk
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock

    def bounds(panel):
        rect = wt.RECT()
        assert ct.windll.user32.GetWindowRect(panel.surface.hwnd, ct.byref(rect))
        return rect.left, rect.top, rect.right, rect.bottom

    root = tk.Toplevel(tk_host)
    try:
        view = Preview(root).view
        native = view.native = SimpleNamespace(ready=True, closed=False, rect=(120, 230, 360, 470),
            close=lambda: None, passthrough=Mock(return_value=True), poll=lambda: [], pose=Mock())
        view.chat.sound = False
        view.receive('task.updated', {'title':'Preview', 'state':'active', 'task_id':'1'})
        if case == 'created_during_action':
            assert view.agent_mouse_passthrough(True)
        view.set_live(True)
        view.receive('pet.transcript', ('补充说明', False))
        view.bubbles.update('say', '核对目标', time.monotonic() - 1)
        view.hud.progress = 1
        view.hud.last -= .05
        def tick():
            view._native_tick()
            root.after_cancel(view.pet_timer)
            root.update_idletasks()
        tick()
        panels = {'wave':view.hud.voice, 'task':view.hud.task, 'subtitle':view.bubbles}
        if case == 'failed':
            view.hud.voice.passthrough = Mock(return_value=False)
            assert view.agent_mouse_passthrough(True) is False
            return
        if case in ('existing', 'created_during_action', 'worker'):
            def transparent():
                return bool(ct.windll.user32.GetWindowLongW(view.hud.voice.surface.hwnd, -20) & 0x20)
            def switch(enabled):
                if case != 'worker':
                    return view.agent_mouse_passthrough(enabled)
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=1) as pool:
                    start = time.perf_counter()
                    pending = pool.submit(view.agent_mouse_passthrough, enabled)
                    while not pending.done():
                        root.update()
                    record_property(f'worker_{enabled}_ms', round(1000*(time.perf_counter()-start), 2))
                    return pending.result()
            if case != 'created_during_action':
                assert not transparent()
                assert switch(True)
            assert transparent()
            assert switch(False)
            assert not transparent()
            return
        panel = panels[case]
        before = bounds(panel)
        native.rect = (200, 260, 440, 500)
        tick()
        moved = bounds(panel)
        assert moved != before
        x, y = (moved[0]+moved[2])//2, (moved[1]+moved[3])//2
        view.pet.start(dict(id=8, verb='click', point=(x, y)))
        started = time.perf_counter()
        tick()
        record_property('target_tick_ms', round((time.perf_counter()-started)*1000, 2))
        for name, overlay in panels.items():
            l,t,r,b = bounds(overlay)
            record_property(name, [l,t,r,b])
            assert not (l <= x < r and t <= y < b), (name, x, y)
            if name == 'wave' and r-l <= 272:
                assert not l <= 320 < r
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop preview")
def test_pet_notice_pause_resume_and_stop(tk_host):
    import tkinter as tk
    from types import SimpleNamespace

    root = tk.Toplevel(tk_host)
    try:
        demo = Preview(root)
        view = demo.view
        view.native = SimpleNamespace(ready=True, rect=(5, 5, 305, 305), close=lambda: None)
        view.chat.sound = False
        view.receive("task.updated", {"title": "Preview", "state": "active", "task_id": "1"})
        demo.animate("type", 1)
        view.receive("status", "Paused")  # microphone off
        assert view.pet.queue and not view.pet.blocked
        view.receive("status", "Task paused")
        assert not view.pet.queue and view.task_paused
        view.receive("status", "Listening")
        view.receive("status", "Working")
        assert not view.pet.blocked
        demo.animate("drag", 2, (.2, .2), (.8, .8))
        root.update()
        import time
        view.set_live(True)
        view.receive("pet.transcript", ("补充说明", False))
        # Exercise the first live frame within the same Windows clock tick.
        view.hud.tick(view.native.rect, view.hud.last)
        root.update()
        assert not view.wave.summary.winfo_ismapped() and not view.wave.win.winfo_ismapped()
        assert view.hud.voice.visible and view.hud.task.visible
        assert view.hud.text == "补充说明"
        import ctypes
        task = view.hud.task
        style = ctypes.windll.user32.GetWindowLongW(task.surface.hwnd, -20)
        assert style & 0x20  # WS_EX_TRANSPARENT
        now = time.monotonic()
        before = view.hud.task_state(now)
        task.win.event_generate("<Enter>")
        view.hud.tick(view.native.rect, now)
        assert view.hud.task_state(now) == before
        assert not task.win.bind("<ButtonRelease-1>")
        assert not task.win.bind("<Button-3>")
        assert view.chat.active
        view.stop()
        root.update()
        assert not view.chat.active and view.pet.blocked and not view.pet.queue
        view.hide_reply()
        root.update()
        assert not view.wave.summary.winfo_ismapped()
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows layered windows")
def test_task_panel_permission_and_subtitle_surface(tk_host, monkeypatch):
    import tkinter as tk
    import ctypes
    from windows.companion import Companion
    from windows.pet_bubbles import Bubbles
    from windows.native_pet import NativePet

    root = tk.Toplevel(tk_host)
    monkeypatch.setattr(NativePet, "launch", lambda: None)
    received = []
    try:
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy,
                         task_control=lambda k, d: received.append((k, d)) or True)
        view.receive("task.updated", {"state": "active", "task_id": "t", "title": "对比"})
        data = dict(task_id="t", goal="对比", status="执行中", steps=["收集", "核价"], completed=1)
        view.receive("task.plan", data)
        view.layout("任务")
        view.entry.insert(0, "预算 6000")
        view.submit()
        assert received[-1] == ("task.amend", {"task_id":"t", "text":"预算 6000"})
        view.layout("对话")
        view.receive("task.plan", dict(data, code="214", permission="上一次请求"))
        root.update()
        previous = view.permission_bubble
        assert previous.win.winfo_ismapped() and view.tab == "对话"
        view.receive("task.plan", dict(data, code="321", permission="本次授权"))
        previous.answer(True)
        assert received[-1][0] == "task.amend"
        view.permission_bubble.answer(True)
        assert view.permission_bubble is None
        assert received[-1] == ("task.permission", {"task_id":"t", "text":"授权321"})
        bubbles = Bubbles(root, 1)
        bubbles.update("say", "轻量测试 123", 0)
        bubbles.tick((440, 500, 620, 720), 1)
        root.update()
        assert ctypes.windll.user32.IsWindowVisible(bubbles.surface.hwnd)
        bubbles.tick((400, 390, 580, 600), 2)
        bubbles.tick((400, 390, 580, 600), 31)
        assert not ctypes.windll.user32.IsWindowVisible(bubbles.surface.hwnd)
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")
def test_appearance_selection_persists_and_falls_back(tk_host, monkeypatch):
    import tkinter as tk
    from unittest.mock import Mock
    from windows.companion import Companion, NativePet, PET_MODELS
    root = tk.Toplevel(tk_host)
    save = Mock(return_value=True)
    launch = Mock()
    monkeypatch.setattr(NativePet, "launch", launch)
    try:
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy, save_appearance=save)
        assert view.appearance == "orb" and not view.native
        launch.assert_not_called()
        view.layout("设置")
        view.choose("page", "外观")
        view.switch_appearance("black")
        launch.assert_called_once_with("black")
        save.assert_called_with("black")
        view.switch_appearance("orb")
        launch.return_value.close.assert_called_once()
        assert view.pet_timer is None and not view.native
        save.assert_called_with("orb")
        launch.return_value = None
        monkeypatch.setitem(PET_MODELS, "extra", ("测试外观", None))
        view.switch_appearance("extra")
        launch.assert_called_with("extra")
        assert view.appearance == "orb"
        view.switch_appearance("not-registered.exe")
        assert launch.call_count == 2
    finally:
        root.destroy()
    root = tk.Toplevel(tk_host)
    try:
        launch.return_value = Mock(ready=False, rect=None)
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy,
                         initial={"appearance": "black"})
        launch.assert_called_with("black")
        assert view.appearance == "black"
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows desktop')
def test_real_pet_move_with_voice_and_task(tk_host, record_property):
    import ctypes as ct
    from ctypes import wintypes as wt
    import time
    import tkinter as tk
    from windows.companion import Companion
    from windows.native_pet import RENDERER
    from windows.pet_bubbles import monitor_area

    if not RENDERER.exists():
        pytest.skip('requires compiled renderer')
    user = ct.WinDLL('user32')
    user.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.UINT]
    root = tk.Toplevel(tk_host)

    def wait_for(condition, timeout=3):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            root.update()
            if condition():
                return
            time.sleep(.01)
        pytest.fail('Native window geometry did not settle')

    def rect(hwnd):
        r = wt.RECT()
        assert user.GetWindowRect(hwnd, ct.byref(r))
        return r.left, r.top, r.right, r.bottom

    try:
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy)
        view.chat.sound = False
        view.switch_appearance('dafeiyu')
        child = view.native
        assert child
        wait_for(lambda: child.ready, 15)
        handles = []

        @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def find(hwnd, _):
            owner = wt.DWORD()
            handle = wt.HWND(hwnd)
            user.GetWindowThreadProcessId(handle, ct.byref(owner))
            if owner.value == child.process.pid and user.IsWindowVisible(handle) and rect(handle) == child.rect:
                handles.append(handle)
            return True

        user.EnumWindows(find, 0)
        handle, = handles
        left, top, right, bottom = monitor_area(child.rect)
        width, height = child.rect[2]-child.rect[0], child.rect[3]-child.rect[1]
        x, y = (left+right-width)//2, (top+bottom-height)//2
        view.receive('task.updated', {'state':'active', 'task_id':'9', 'title':'测试'})
        view.set_live(True)
        view.receive('pet.transcript', ('输入草稿', False))
        view.receive('say.preview', '核对目标')
        wait_for(lambda: view.hud.progress == 1 and view.hud.task and view.bubbles.surface)
        panels = [view.hud.voice, view.hud.task, view.bubbles]
        def positions():
            return [rect(p.surface.hwnd) for p in panels if user.IsWindowVisible(p.surface.hwnd)]

        for step in range(2):
            owner = wt.DWORD()
            user.GetWindowThreadProcessId(handle, ct.byref(owner))
            assert child.process.poll() is None and owner.value == child.process.pid
            started = time.perf_counter()
            # Do not activate, resize or change z-order. Only move our child window.
            assert user.SetWindowPos(handle, None, x, y, 0, 0, 0x15)
            wait_for(lambda: child.rect == rect(handle) and child.rect[:2] == (x, y))
            if not step:
                before = positions()
                assert len(before) == 3
                record_property('before', before)
                x, y = x+64, y+32
            else:
                expected = [(l+64, t+32, r+64, b+32) for l,t,r,b in before]
                wait_for(lambda: positions() == expected)
                record_property('after', positions())
                record_property('follow_ms', round((time.perf_counter()-started)*1000, 2))
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")
def test_real_pet_switch_and_reply(tk_host):
    import tkinter as tk
    import time
    from windows.companion import Companion
    from windows.native_pet import RENDERER
    if not RENDERER.exists():
        pytest.skip("requires compiled renderer")
    root = tk.Toplevel(tk_host)
    try:
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy)
        view.chat.sound = False
        view.layout("设置")
        view.choose("page", "外观")
        view.switch_appearance("black")
        child = view.native
        end = time.monotonic() + 15
        while not child.ready and not child.closed and time.monotonic() < end:
            root.update()
            time.sleep(.025)
        assert child.ready
        view.layout()
        view.receive("task.updated", {"state":"active", "task_id":"9", "title":"测试"})
        view.receive("say.preview", "即时")
        root.after(150, root.quit)
        root.mainloop()
        assert view.bubbles.surface and view.bubbles.items[0].text == "即时"
        view.receive("say", "即时回复")
        view.receive("task.outcome", {"task_id":"9","outcome":"completed"})
        assert view.bubbles.items[0].finished and view.chat.turns[-1].replies == ["即时回复"]
        view.open_panel()
        view.switch_appearance("orb")
        assert child.closed and not view.native and not view.bubbles.items
        child.process.wait(timeout=5)
    finally:
        root.destroy()



def test_task_shelf_controls(tk_host):
    from types import SimpleNamespace
    import tkinter as tk
    from windows.companion import Companion

    root = tk.Toplevel(tk_host)
    sent = []
    try:
        view = Companion(root, send=lambda _: True, stop=lambda: None, close=root.destroy,
                         settings=lambda _: None, task_control=lambda k, d: sent.append((k,d)) or True)
        view.receive("connected", True)
        view.layout("设置")
        view.choose("page", "推理")
        assert view.reasoning_mode == "auto"
        saved = []
        view.save_reasoning = lambda key: saved.append(key) or True
        for i, mode in enumerate(("auto", "speed", "standard", "deep", "autonomous")):
            for x in (36, 170, 349):
                view.hit(SimpleNamespace(x=view.p(x), y=view.p(194 + 47*i)))()
                assert saved == [mode] and view.reasoning_mode == mode
                saved.clear()
            assert view.hit(SimpleNamespace(x=view.p(170), y=view.p(217 + 47*i))) is None
        view.receive("task.shelf", dict(queue=[], saved=[dict(
            id="test", goal="整理报表", completed=1, total=3, reason="网络中断", inflight="保存文件")]))
        view.layout("任务")
        assert "整理报表" in view.body.get("1.0", "end")
        view.manage_task("test")
        assert not sent and "已核对" in view.body.get("1.0", "end")
        view.manage_task("test")
        assert sent.pop() == ("task.resume", {"id":"test","checked":True})
        for token in ('before', 'after'):
            view.receive('task.shelf', dict(queue=[], saved=view.saved_tasks, clear_token=token))
            view.manage_task('test')
            assert not sent and view.confirm_resume == 'test'
        view.manage_task('test')
        assert sent.pop() == ('task.resume', dict(id='test', checked=True, revision='after'))
        view.receive("task.updated", dict(task_id="1", state="active", title="整理报表"))
        view.layout("对话")
        view.entry.insert("end", "另一个任务")
        view.submit()
        assert sent.pop() == ("input.text.append", {"text":"另一个任务"})
    finally:
        root.destroy()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows menu")
def test_liquid_menu_navigation_and_controls(tk_host, monkeypatch):
    import tkinter as tk
    from types import SimpleNamespace
    from windows.companion import Companion
    from skydive_agent import windows_skills
    monkeypatch.setattr(windows_skills, "discover", lambda: ([], []))
    root = tk.Toplevel(tk_host)
    prefs, sent = [], []
    try:
        view = Companion(root, send=sent.append, stop=lambda: None, close=root.destroy,
                         save_menu=lambda d: prefs.append(d) or True, save_reasoning=lambda k: True,
                         version="0.3.7")

        def click(x, y):
            fn = view.hit(SimpleNamespace(x=view.p(x), y=view.p(y)))
            assert fn, (view.page, x, y)
            fn()
            root.update()

        view.receive("connected", True)
        root.update()
        view.canvas.event_generate("<Button-3>", x=view.p(29), y=view.p(29))
        root.update()
        assert view.tab == "对话" and view.h == 564
        click(182, 78)
        assert view.tab == "任务"
        click(290, 78)
        assert view.page == "首页"
        click(65, 78)
        assert view.tab == "对话"
        click(336, 29)
        assert view.tab == ""
        view.canvas.event_generate("<Button-3>", x=view.p(29), y=view.p(29))
        root.update()
        assert view.tab == "对话" and view.placeholder.winfo_ismapped()
        click(50, 377)
        assert not view.placeholder.winfo_ismapped()
        assert view.entry.get() == "框选翻译第一段" and not sent
        click(240, 26)
        assert view.page == "模型" and view.fields["model"].winfo_ismapped()
        view.vars["model"].set("local-model")
        view.vars["token"].set("preview-only")
        click(46, 118)
        for y, name in zip((136, 190, 245, 290, 335, 380, 435, 480, 525), view.PAGE_TITLES):
            assert view.page == "首页"
            click(200, y)
            assert view.page == name
            click(46, 118)
        assert view.vars["model"].get() == "local-model"
        click(200, 435)
        click(298, 118)
        click(43, 209)
        click(290, 264)
        assert not view.hit(SimpleNamespace(x=view.p(125), y=view.p(329)))
        assert view.page == "面板"
        assert prefs == [{"menu_opacity": 88}, {"menu_motion": False}]
        view.layout("对话")
        assert not view.vars["token"].get() and view.orb_timer is None
        click(76, 518)
        assert view.page == "推理"
        click(214, 334)
        assert view.reasoning_mode == "deep" and view.tab == "对话"
        assert view.entry.get() == "框选翻译第一段" and not sent
        view.layout()
        assert root.attributes("-alpha") == 1
    finally:
        root.destroy()
