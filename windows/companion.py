"""Windows floating conversation view. Running this module starts a network-free preview."""

from __future__ import annotations

import io
import math
import queue
import sys
import threading
import time
import wave
from array import array
from dataclasses import dataclass, field
from typing import Callable

if __package__:
    from .light_art import orb_image, panel_image, liquid_orb
    from .account_usage import fetch_usage
    from .native_pet import NativePet, PET_MODELS, KEYBOARDS
    from .pet_motion import PetMotion
    from .pet_bubbles import task_progress, elapsed_label, review_pending
    from .voice_wave import VoiceWave
else:
    from light_art import orb_image, panel_image, liquid_orb
    from account_usage import fetch_usage
    from native_pet import NativePet, PET_MODELS, KEYBOARDS
    from pet_motion import PetMotion
    from pet_bubbles import task_progress, elapsed_label, review_pending
    from voice_wave import VoiceWave

BG, CARD, EDGE = "#0D2635", "#193947", "#39606B"
WHITE, MUTED, AQUA, LILAC, RED = "#F3FEFF", "#B7D1D8", "#8EFFE3", "#A6B4FF", "#FF999D"
KEY = "#010203"
FAILURE = "不好意思，我没听清。"
TASK_ERRORS = {
    "startup": "无法初始化任务，请检查截图权限和模型连接。",
    "rate_limit": "模型服务限流或额度不足，请稍后再试。",
    "context_length": "输入超出模型上下文，请缩小任务范围。",
    "timeout": "等待模型回复超时，任务已停止。请核对已执行的操作后再试。",
    "offline": "与本机服务的连接已断开，请重新连接。",
    "model_balance": "模型账户余额不足（HTTP 402），请检查余额或切换模型。",
    "model_forbidden": "模型服务拒绝访问（HTTP 403），请检查模型权限。",
    "model_config": "模型服务拒绝请求，请检查接口地址、模型 ID 和请求参数。",
    "model_stream": "模型输出中断，未执行残缺指令，继续前请核对已完成操作。",
    "model_unavailable": "模型服务暂时不可用，请稍后重试或切换模型。",
    "network": "模型连接失败。请在「设置 → 模型」核对接口地址和模型 ID。使用本地模型时，请先启动模型服务。",
    "tab_target": "未能确认目标标签已关闭，已停止。请检查浏览器，确保目标标签处于选中状态。",
    "model_auth": "模型认证失败（HTTP 401），请在设置中检查接口地址和 API 密钥。",
    "local": "本地指令执行失败，请检查应用是否已安装或操作权限。",
}
ACTIONS = {
    "click": "点击",
    "double_click": "双击",
    "right_click": "右键点击",
    "scroll": "滚动页面",
    "drag": "拖动",
    "type": "输入文字",
    "press": "按键",
    "hotkey": "使用快捷键",
    "move": "移动鼠标",
    "open_app": "打开应用",
    "open_url": "打开网页",
    "wait": "等待页面",
    "paste": "粘贴文字",
    "mouse_down": "按下鼠标",
    "mouse_up": "松开鼠标",
    "key": "按键",
    "select": "选择内容",
    "stroke": "绘制标记",
    "done": "核对结果",
}
PHASES = {
    "task paused": "任务已暂停",
    "working": "执行中",
    "action": "执行中",
    "thinking": "思考中",
    "planning": "规划步骤",
    "search": "查找记录",
    "tool": "使用工具",
    "hearing": "正在听",
    "connecting": "连接中",
    "offline": "未连接",
    "listening": "麦克风已开",
    "paused": "麦克风已关",
    "idle": "就绪",
}


def chime_wav() -> bytes:
    """Short two-note completion sound, with soft attack and decay."""
    rate = 22050
    samples = array("h")
    for i in range(rate // 2):
        t = i / rate
        value = 0.0
        for start, freq in ((0, 659.26), (0.105, 987.77)):
            dt = t - start
            if dt > 0:
                value += min(1, dt * 95) * math.exp(-12 * dt) * math.sin(2 * math.pi * freq * dt)
        samples.append(round(5200 * value))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def play_chime() -> None:
    def worker():
        try:
            import winsound

            winsound.PlaySound(chime_wav(), winsound.SND_MEMORY)
        except (ImportError, RuntimeError, OSError):
            pass

    threading.Thread(target=worker, daemon=True).start()


@dataclass
class Turn:
    prompt: str
    task: str = ""
    stamp: str = field(default_factory=lambda: time.strftime("%H:%M"))
    actions: list[str] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)
    result: str = ""
    detail: str = ""
    timing: dict = field(default_factory=dict)
    started: float = field(default_factory=time.monotonic)
    preview: str = ""
    can_pause: bool = False
    can_takeover: bool = False
    pending_review: bool = False
    tool_output: str = ''

    @property
    def latest(self):
        if self.preview:
            return self.preview
        if self.result == "已执行 · 未核实":
            return self.detail or "已执行，结果尚未核实。"
        if self.result == "已停止":
            return self.detail or "已停止，可以再次提交。"
        if self.result == "未完成":
            return self.detail if self.detail in TASK_ERRORS.values() or self.detail.startswith("已达到 ") else FAILURE
        if self.replies:
            return self.replies[-1]
        return "操作已完成。" if self.result == "已完成" else self.result or self.prompt


class Conversation:
    """One foreground task. Keep only this session's last 50 turns in memory."""

    def __init__(self, chime=play_chime):
        self.turns: list[Turn] = []
        self.active: Turn | None = None
        self.chime = chime
        self.sound = True
        self.phase = "连接中"
        self.notice = ""

    def begin(self, prompt, task=""):
        if self.active:
            if task and not self.active.task and self.active.prompt == prompt:
                self.active.task = task
                return
            if task and self.active.task == task:
                return
            self.finish("cancelled")
        self.notice = ""
        self.phase = "思考中"
        self.active = Turn(prompt, task)
        self.turns.append(self.active)
        del self.turns[:-50]

    def finish(self, outcome, task="", detail=""):
        turn = self.active
        if not turn or (task and turn.task and turn.task != task):
            return
        if turn.preview and outcome in ("error", "paused") and turn.preview not in turn.replies:
            turn.replies.append("（回复中断）" + turn.preview)
        turn.preview = ""
        self.active = None
        if outcome in ("cancelled", "superseded", "paused", "stopped"):
            turn.result = "已停止"
            if outcome == "paused" and detail != outcome:
                turn.detail = detail
        elif outcome == "completed":
            turn.result = "已完成"
        elif outcome in ("choose_file", "needs_input"):
            turn.result = "选择文件" if outcome == "choose_file" else "需要补充"
        elif outcome == "executed":
            turn.result = "已执行 · 未核实"
        else:
            turn.result = "未完成"
            turn.detail = detail or "请重新提交，或检查模型配置与网络连接。"
        if self.sound and turn.result != "已停止" and outcome not in ("executed", "choose_file", "needs_input"):
            self.chime()

    def receive(self, kind, value):
        if kind == "task.updated" and value.get("state") == "active":
            self.begin(value.get("title") or "屏幕任务", str(value["task_id"]))
            self.active.can_pause = value.get("can_pause") is True
            self.active.can_takeover = value.get("can_takeover") is True
        elif kind == "task.review":
            turn = next((t for t in reversed(self.turns) if t.task == str(value["task_id"])), None)
            if turn and turn is not self.active and turn.pending_review and turn.result == "已执行 · 未核实":
                turn.pending_review = False
                if value.get("confirmed") is True:
                    turn.result = "已完成"
                else:
                    turn.detail = "未能从操作画面确认结果，请核对。没有重试操作。"
        elif kind == 'task.tool_output' and self.active and self.active.task == str(value['task_id']):
            self.active.tool_output = value['text'][:4000]
        elif kind == "task.voice_update" and self.active and self.active.task == str(value["task_id"]):
            self.active.prompt += "\n" + value["text"]
        elif kind == "task.outcome":
            if self.active and self.active.task == str(value["task_id"]):
                self.active.pending_review = review_pending(value)
                if self.active.tool_output and value.get('outcome') == 'executed':
                    self.active.replies.append('外部工具原文（未核实）\n' + self.active.tool_output)
                self.active.tool_output = ''
                if isinstance(value.get("timing"), dict):
                    self.active.timing = value["timing"]
            self.finish(value.get("outcome"), str(value["task_id"]), value.get("reason", ""))
        elif kind == "status":
            self.phase = PHASES.get(value.lower(), value)
            if value == "Offline":
                self.finish("error", detail="与本机服务的连接已断开，请重新连接。")
        elif kind == "action" and self.active:
            label = ACTIONS.get(value, "执行操作" if value.isascii() else value)
            if self.active.actions[-1:] != [label]:
                self.active.actions.append(label)
            self.phase = label
        elif kind == "say.preview":
            if self.active:
                self.active.preview = value.strip()
                if self.active.preview:
                    self.phase = "正在回复"
        elif kind == "say" and value.strip():
            if self.active:
                self.active.preview = ""
                if self.phase == "正在回复":
                    self.phase = "执行中"
            if self.active and value.startswith("Opening "):
                self.receive("action", "open_url" if "://" in value else "open_app")
                return
            if self.active:
                if self.active.replies[-1:] != [value]:
                    self.active.replies.append(value.strip())
            else:
                self.notice = value.strip()
        elif kind == "error":
            detail = TASK_ERRORS.get(value, "")
            if self.active and value != "audio":
                self.finish("error", detail=detail)
            else:
                self.notice = detail or FAILURE

    def summary(self):
        if self.active:
            return self.phase, self.active.latest, AQUA
        if self.notice:
            return self.phase, self.notice, MUTED
        if self.turns:
            t = self.turns[-1]
            return t.result, t.latest, {"已完成": AQUA, "未完成": RED}.get(t.result, MUTED)
        return self.phase, "Windive", AQUA


class Companion:
    """One anchored window, with a compact and an expanded layout."""

    def __init__(
        self,
        root,
        *,
        send: Callable,
        stop: Callable,
        close: Callable,
        settings=None,
        microphone=None,
        mute=None,
        voice_profile=None,
        live=False,
        preview=False,
        web_panel=False,
        initial=None,
        restart=None,
        mirror=None,
        version="",
        save_appearance=None,
        save_keyboard=None,
        save_menu=None,
        read_account=None,
        save_reasoning=None,
        task_control=None,
        check_updates=None,
        download_update=None,
        install_update=None,
    ):
        import tkinter as tk
        import tkinter.font as tkfont

        self.root, self.send, self._stop, self.close = root, send, stop, close
        self.settings, self.microphone, self.live = settings, microphone, live
        self.mute = mute
        self.voice_profile = voice_profile
        self.voice_setup = None
        self.standby = False
        self.restart, self.mirror = restart, mirror
        self.plan, self.task_control = {}, task_control
        self.permission_bubble = None
        self.saved_tasks, self.queued_tasks = [], []
        self.confirm_resume = None
        self.clear_token = ""
        self.clear_timer = None
        self.shelf_note = ""
        self.version, self.update_callback = version, check_updates
        self.download_update, self.install_update = download_update, install_update
        self.downloaded = None
        self.checking = False
        self.update_status, self.new_version = "", None
        self.page = "首页"
        self.save_menu = save_menu
        self.motion = (initial or {}).get("menu_motion", True)
        self.opacity = (initial or {}).get("menu_opacity", 96)
        if self.opacity not in (88, 96, 100):
            self.opacity = 96
        self.glass_tint = (initial or {}).get("glass_tint", 0)
        self.glass_opacity = (initial or {}).get("glass_opacity", 72)
        self.web_draft = ""
        self.pending_input = None
        self.pending_permission = None
        self.receipt_note = ""
        self.panel_photo = None
        self.nav_timer = None
        self.nav_x = None
        self.chat_start = None
        self.preview_skills = {}
        self.usage_visible = False
        self.clear_pending = False
        self.mode_shortcut = False
        self.skills, self.skill_errors, self.skill_page = [], [], 0
        self.skill_installing = None
        self.mcp_checking = ""
        self.mcp_status = {}
        self.tip, self.saving = "", False
        self.show_reply = False
        self.hide_timer = None
        self.orb_timer = None
        self.native = None
        self.appearance = "orb"
        keyboard = (initial or {}).get("keyboard")
        self.keyboard = keyboard if isinstance(keyboard, str) and keyboard in KEYBOARDS else "65"
        self.save_keyboard = save_keyboard
        self.read_account = read_account
        self.usage_queue = queue.SimpleQueue()
        self.usage_pending = False
        self.usage_next = 0
        self.usage = None
        self.save_appearance = save_appearance
        self.save_reasoning = save_reasoning
        self.reasoning_mode = (initial or {}).get("reasoning_mode", "auto")
        self.review_mode = (initial or {}).get("review_mode", "default")
        self.online_help = (initial or {}).get("online_help", True) is True
        self.minicpm_speaker = (initial or {}).get("minicpm_speaker", True) is True
        self.clear_voice_output = None
        self.target_choices = {}
        if self.review_mode not in ("smart", "always"):
            self.review_mode = "default"
        self.pet = PetMotion()
        self.task_paused = False
        self.pet_timer = None
        self.hearing = False
        self.side = "left"
        self.preview = preview
        self.web_panel = web_panel and sys.platform == "win32"
        self.liquid = self.cached_panel = None
        self.ready = preview
        self.chat = Conversation()
        self.chat.sound = (initial or {}).get("completion_sound", True)
        if preview:
            self.chat.phase = "离线预览"
        self.tab, self.selected = "", None
        self.scale = min(3.0, max(1.0, root.winfo_fpixels("1i") / 96))
        self.sw, self.sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.scale = min(self.scale, self.sw / 388, self.sh / 644)
        self.anchor = self.sw - self.p(22), self.sh - self.p(66)
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=KEY)
        if sys.platform == "win32":
            root.wm_attributes("-transparentcolor", KEY)
        self.fonts = {}
        for size in (11, 12, 13, 14, 15, 16, 18):
            for bold in (False, True):
                self.fonts[size, bold] = tkfont.Font(
                    root=root,
                    family="Microsoft YaHei UI",
                    size=-self.p(size),
                    weight="bold" if bold else "normal",
                )
        self.symbol_font = tkfont.Font(root=root, family="Segoe MDL2 Assets", size=-self.p(16))
        self.canvas = tk.Canvas(root, bg=KEY, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.body = tk.Text(
            root,
            bg=BG,
            fg=WHITE,
            selectbackground="#41549B",
            font=self.fonts[14, False],
            bd=0,
            highlightthickness=0,
            wrap="char",
            cursor="arrow",
            state="disabled",
            spacing2=self.p(3),
        )
        for tag, color, size in (
            ("user", LILAC, 12),
            ("ai", AQUA, 12),
            ("time", MUTED, 11),
            ("detail", MUTED, 12),
            ("failed", RED, 12),
            ("heading", WHITE, 15),
        ):
            self.body.tag_configure(
                tag, foreground=color, font=self.fonts[size, tag in ("user", "ai", "heading")]
            )
        self.body.tag_configure("space", spacing3=self.p(11))
        self.body.tag_configure("gap", spacing3=self.p(4))
        self.body.tag_configure("usertext", foreground="#D8DFF4")
        self.entry = tk.Entry(
            root, bg=CARD, fg=WHITE, insertbackground=AQUA, relief="flat", font=self.fonts[14, False], bd=0
        )
        self.entry.bind("<Return>", self.submit)
        self.entry_text = tk.StringVar(root)
        self.entry.configure(textvariable=self.entry_text)
        self.placeholder = tk.Label(root, text="输入你的要求…", fg=MUTED, bg=CARD,
                                    font=self.fonts[14, False], bd=0)
        self.placeholder.bind("<Button-1>", lambda _: self.entry.focus_set())
        self.entry_text.trace_add("write", self.sync_placeholder)
        self.vars = {
            k: tk.StringVar(root, value=v)
            for k, v in {
                "dialect": "deepseek",
                "thinking_mode": "auto",
                "wake_word": "1",
                "auto_update_check": "1",
                "capture_max_edge": "1280",
                "capture_jpeg_quality": "58",
                "url": "https://api.deepseek.com",
                "model": "deepseek-flash",
                "token": "",
                "minicpm_enabled": "0",
                "minicpm_background": "0",
                "minicpm_screen": "0",
                "minicpm_region": "cn",
                "minicpm_upload_mib": "128",
                "minicpm_api_key": "",
                "vision_enabled": "0",
                "vision_url": "",
                "vision_model": "",
                "vision_api_key": "",
                "asr_mode": "local",
                "asr_api_key": "",
                "device_target": "windows",
                "virtual_cursor": "1",
            }.items()
        }
        self.fields = {}
        for name in ("url", "model", "token", "asr_api_key", "minicpm_api_key", "minicpm_upload_mib",
                     "vision_url", "vision_model", "vision_api_key", "capture_max_edge", "capture_jpeg_quality"):
            self.fields[name] = tk.Entry(
                root,
                bg=CARD,
                fg=WHITE,
                insertbackground=AQUA,
                textvariable=self.vars[name],
                font=self.fonts[13, False],
                relief="flat",
                bd=0,
                show="•" if name in ("token", "asr_api_key", "minicpm_api_key", "vision_api_key") else "",
            )
        self.set_config(initial or {})
        root.bind("<Escape>", self.escape)
        root.protocol("WM_DELETE_WINDOW", close)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<Leave>", lambda _event: self.canvas.delete("hover"))
        self.canvas.bind("<Enter>", self.recall)
        self.canvas.bind("<Button-3>", lambda _event: self.open_panel())
        self.wave = VoiceWave(
            root, self.scale, self.close_wave, self.open_panel, self.stop, self.restore_orb, preview=preview
        )
        self.drag_from = None
        self.layout()
        if __package__:
            from .pet_bubbles import Bubbles
            from .pet_hud import PetHUD
        else:
            from pet_bubbles import Bubbles
            from pet_hud import PetHUD
        self.bubbles = Bubbles(root, self.scale)
        self.hud = PetHUD(self)
        self.subtitle_timer = root.after(100, self._orb_subtitles)
        root.bind("<Destroy>", self._close_native, add="+")
        preferred = (initial or {}).get("appearance")
        if isinstance(preferred, str) and preferred in PET_MODELS:
            self.switch_appearance(preferred, remember=False)

        if self.web_panel:
            self.preload_timer = root.after(800, self._preload_panel)

    def _preload_panel(self):
        if self.web_panel and not self.liquid and not self.cached_panel:
            try:
                if __package__:
                    from .liquid_panel import LiquidPanel
                else:
                    from liquid_panel import LiquidPanel
                self.cached_panel = LiquidPanel(self)
            except (ImportError, OSError) as exc:
                print("[Liquid] Native fallback:", type(exc).__name__)
                self.web_panel = False

    def switch_appearance(self, key, remember=True, reload=False):
        if self.saving or (key == self.appearance and not reload) or (key != "orb" and key not in PET_MODELS):
            return
        if self.pet_timer is not None:
            self.root.after_cancel(self.pet_timer)
            self.pet_timer = None
        if self.native:
            self.native.close()
            self.native = None
        self.bubbles.hide()
        self.bubbles.retiring = None
        self.hud.hide()
        self.bubbles.items.clear()
        self.bubbles.finish(time.monotonic())
        self.appearance = "orb"
        self.tip = ""
        if key != "orb" and self.preview:
            self.tip = "界面预览不启动桌宠进程"
        elif key != "orb":
            self.native = NativePet.launch(key) if self.keyboard == "65" else NativePet.launch(key, self.keyboard)
            if self.native:
                self.appearance = key
                self.tip = "正在加载桌宠…"
                self.pet_timer = self.root.after(25, self._native_tick)
            else:
                self.tip = "缺少桌宠组件，已使用悬浮球"
        if remember and self.save_appearance and not self.save_appearance(self.appearance):
            self.tip = "已切换，本次选择未能保存"
        if not self.tab and not self.native:
            self.restore_orb()
        if self.live and not self.native:
            self._show_orb_wave()
        self.draw()

    def choose_keyboard(self, key):
        if self.saving or key not in KEYBOARDS or key == self.keyboard:
            return
        self.keyboard = key
        if self.appearance != "orb":
            self.switch_appearance(self.appearance, remember=False, reload=True)
        if self.save_keyboard and not self.save_keyboard(key):
            self.tip = "本次键盘选择未能保存"
        self.draw()

    def draw_appearance(self):
        models = [("orb", "悬浮球"), *((k, v[0]) for k, v in PET_MODELS.items())]
        self.text(19, 163, "桌面角色", WHITE, 14, True)
        self.text(349, 163, "选择后立即生效", MUTED, 12, False, "e")
        self.text(19, 287, "键盘配列", WHITE, 14, True)
        for items, top, active, select in (
            (models, 182, self.appearance, self.switch_appearance),
            (KEYBOARDS.items(), 306, self.keyboard, self.choose_keyboard),
        ):
            for i, (key, label) in enumerate(items):
                chosen = key == active
                self.button(18 + i % 4 * 84, top + i // 4 * 43, 79, 37, label,
                            lambda k=key, fn=select: fn(k), BG if chosen else WHITE,
                            AQUA if chosen else CARD)
        self.text(19, 386, self.tip or "键盘配列应用于所有桌宠角色", MUTED, 12,
                  limit=330)

    def refresh_usage(self):
        if not self.read_account or self.usage_pending or time.monotonic() < self.usage_next:
            return
        self.usage_pending = True

        def worker():
            try:
                result = fetch_usage(self.read_account())
            except Exception:
                result = None
            self.usage_queue.put(result)

        def poll():
            try:
                self.usage = self.usage_queue.get_nowait()
            except queue.Empty:
                self.root.after(100, poll)
                return
            self.usage_pending = False
            self.usage_next = time.monotonic() + 30
            if self.liquid:
                self.liquid.dirty = True
            elif self.tab == "对话" and self.usage_visible:
                self.draw_usage()
            self.root.after(30050, self.refresh_if_open)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, poll)

    def refresh_if_open(self):
        if self.tab == "对话" and self.usage_visible:
            self.refresh_usage()

    def draw_usage(self):
        self.canvas.delete("usage")
        before = set(self.canvas.find_all())
        values = self.usage or ("—",) * 3
        for i, label in enumerate(("账户余额", "本机今日请求", "本机今日 Token")):
            x = 18 + 112 * i
            self.box(x, 103, 107, 54, CARD, 10)
            self.text(x+10, 119, label, MUTED, 11)
            self.text(x+10, 140, values[i], AQUA if not i else WHITE, 14, True, limit=89)
        for item in set(self.canvas.find_all()) - before:
            self.canvas.addtag_withtag("usage", item)

    def _close_native(self, event):
        if event.widget is not self.root:
            return
        for timer in (getattr(self, "preload_timer", None), self.subtitle_timer,
                      self.orb_timer, self.nav_timer, self.pet_timer):
            if timer:
                self.root.after_cancel(timer)
        for host in (self.voice_setup, self.liquid, self.cached_panel, self.native):
            if host:
                host.close()

    def _orb_subtitles(self):
        if not self.native and not self.preview and (self.bubbles.items or self.bubbles.last or self.bubbles.retiring):
            window = self.wave.win if self.live else self.root
            if window.winfo_ismapped():
                x, y = window.winfo_rootx(), window.winfo_rooty()
                w, h = window.winfo_width(), window.winfo_height()
                if not self.live and not self.tab:
                    if self.side == "right":
                        x += w - self.p(58)
                    w = self.p(58)
                if self.live:
                    ox, oy = self.orb_anchor if self.tab else self.orb_location()
                    top, bottom = min(y, oy-self.p(58)), max(y+h, oy)
                    if self.wave.summary.winfo_ismapped():
                        sy = self.wave.summary.winfo_rooty()
                        top, bottom = min(top, sy), max(bottom, sy+self.p(32))
                    y, h = top, bottom-top
                self.bubbles.tick((x, y, x+w, y+h), time.monotonic(), orb=True)
            else:
                self.bubbles.hide()
        delay = 20 if self.bubbles.animating(time.monotonic()) else 90
        self.subtitle_timer = self.root.after(delay if not self.native else 200, self._orb_subtitles)

    def _native_tick(self):
        self.pet_timer = None
        native = self.native
        if not native:
            return
        for event in native.poll():
            kind = event.get("kind")
            if kind in ("ready", "position"):
                if kind == "ready":
                    self._hide_orb_wave()
                if kind == "ready" and self.tip == "正在加载桌宠…":
                    self.tip = ""
                self.draw()
            elif kind == "click":
                if self.live:
                    self.close_wave()
                else:
                    self.open_mic()
            elif kind == "menu":
                self.open_panel()
            elif kind == "exit":
                native.close()
        if native.closed:
            self.bubbles.hide()
            self.hud.hide()
            self.native = None
            if self.live:
                self._show_orb_wave()
            self.appearance = "orb"
            self.tip = "桌宠启动失败或退出，已恢复悬浮球"
            if self.save_appearance:
                self.save_appearance("orb")
            self.draw()
            if not self.tab:
                self.restore_orb()
            return
        if native.rect:
            left, top, right, bottom = native.rect
            center = ((left + right) / 2, (top + bottom) / 2)
        else:
            center = self.anchor
        pose = self.pet.pose(center, (self.sw, self.sh))
        state = self.pet.state
        if self.task_paused:
            state = "paused"
        elif state == "idle" and self.live and not self.chat.active:
            state = "listening"
        if native.ready:
            try:
                now = time.monotonic()
                bounds = self.hud.tick(native.rect, now)
                self.bubbles.tick(bounds, now, target=self.pet.target)
            except OSError as exc:
                self.bubbles.hide()
                self.bubbles.items.clear()
                print("[subtitles]", exc)
        native.pose(state, self.pet.target, pose)
        self.pet_timer = self.root.after(25, self._native_tick)

    def stop(self):
        self.task_paused = False
        self.pet.interrupt()
        self._stop()

    def agent_mouse_passthrough(self, enabled):
        native = self.native
        hud_ready = self.hud.passthrough(enabled)
        if native:
            return native.passthrough(enabled) and hud_ready
        return hud_ready

    def p(self, n):
        return round(n * self.scale)

    def open_panel(self):
        if not self.tab:
            self.layout("对话")
        elif self.liquid:
            self.liquid.bring_to_front()
        if self.liquid:
            return
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.root.lift()

    def check_updates(self):
        if self.checking or not self.update_callback or self.preview:
            return
        self.checking = True
        self.update_status = "正在检查…"
        self.update_callback()
        self.draw()

    def show_updates(self):
        self.open_setting("通用")
        if not self.liquid:
            self.root.deiconify()
            self.root.lift()
        if not self.downloaded:
            self.check_updates()

    def start_update(self):
        if self.checking or not self.new_version or self.preview:
            return
        if self.downloaded:
            if self.install_update:
                self.install_update(self.downloaded)
            else:
                import os
                os.startfile(self.downloaded[0].parent)
            return
        self.checking = True
        self.update_status = "正在连接…"
        self.draw()
        self.download_update(self.new_version)

    def open_mic(self):
        if self.live:
            return
        if not self.ready:
            self.receive("say", "本机服务尚未连接，请稍后重试。")
        elif self.preview:
            self.set_live(True)
        else:
            self.microphone()

    def close_wave(self):
        if not self.live:
            return
        if self.tab:
            self.layout()
        if self.preview:
            self.set_live(False)
        else:
            self.microphone()

    def set_live(self, enabled, *, standby=False):
        changed = self.standby != standby
        self.standby = standby
        if self.live == enabled:
            if changed:
                self.draw()
            return
        self.live = enabled
        self.hearing = False
        self.show_reply = False
        if self.hide_timer is not None:
            self.root.after_cancel(self.hide_timer)
            self.hide_timer = None
        if self.native:
            self._hide_orb_wave()
        else:
            if not self.tab:
                self.resize()
                self.root.deiconify()
            self._show_orb_wave()
        self.draw()

    def _hide_orb_wave(self):
        wave = self.wave
        if wave.timer is not None:
            wave.win.after_cancel(wave.timer)
            wave.timer = None
        wave.active = wave.moving = False
        wave.win.withdraw()
        wave.summary.withdraw()

    def _show_orb_wave(self):
        x, y = self.orb_anchor if self.tab else self.orb_location()
        self.wave.show(self.live, (x - self.p(29), y - self.p(29)))

    def restore_orb(self):
        if not self.tab:
            self.layout()
            if not (self.native and self.native.ready):
                self.root.deiconify()
                self.root.lift()

    def open_setting(self, page):
        self.layout("设置", page=page)

    def quick_reasoning(self):
        self.open_setting("推理")
        self.mode_shortcut = True
        self.tip = ""
        self.draw()

    def layout(self, tab="", *, page=None):
        self.mode_shortcut = False
        if tab == "设置":
            self.page = page or "首页"
            self.clear_pending = False
        if self.voice_setup:
            self.voice_setup.close()
        if self.tab == "设置" and tab != self.tab:
            self.vars["token"].set("")
            self.vars["asr_api_key"].set("")
            self.vars["minicpm_api_key"].set("")
            self.vars["vision_api_key"].set("")
        if tab and not self.tab:
            self.orb_anchor = self.orb_location()
            if self.native and self.native.ready and self.native.rect:
                left, _, right, bottom = self.native.rect
                panel_width = self.p(368)
                self.anchor = (left - self.p(8) if left >= panel_width else
                               min(self.sw, right + panel_width + self.p(8)), bottom)
        if not tab and self.tab:
            self.anchor = self.orb_anchor
        if tab:
            self.show_reply = False
        self.tab = tab
        self.selected = None
        if tab and self.web_panel:
            if self.liquid is None:
                self._preload_panel()
                self.liquid, self.cached_panel = self.cached_panel, None
                if self.liquid:
                    self.liquid.open(self.anchor)
            if self.liquid:
                self.liquid.route = [tab, self.page if tab == "设置" else ""]
                self.root.withdraw()
                self.draw()
                return
        if self.liquid:
            self.liquid.park()
            self.cached_panel, self.liquid = self.liquid, None
            if tab or not (self.native and self.native.ready):
                self.root.deiconify()
        if sys.platform == "win32":
            self.root.attributes("-alpha", self.opacity/100 if tab else 1.0)
        self.resize()
        if tab == "设置" and self.page == "技能":
            self.reload_skills()
        else:
            self.draw()
        if tab in ("对话", "任务"):
            self.entry.focus_set()

    def orb_location(self):
        if self.native and self.native.ready and self.native.rect:
            return self.native.rect[2], self.native.rect[3]
        x, y = self.anchor
        if self.side == "right" and not self.tab:
            x -= self.p(self.w - 58)
        return x, y

    def resize(self):
        if self.tab:
            self.w, self.h = 368, 564
        else:
            if hasattr(self, "w") and self.w != 368:
                self.anchor = self.orb_location()
            self.side = "left" if self.anchor[0] >= self.p(282) else "right"
            self.w = 282 if self.chat.active and not self.live else 58
            self.h = 58
            if self.side == "right":
                self.anchor = self.anchor[0] + self.p(self.w - 58), self.anchor[1]
        x, y = self.anchor
        self.position(x - self.p(self.w), y - self.p(self.h))

    def position(self, x, y):
        w, h = self.p(self.w), self.p(self.h)
        x, y = max(0, min(self.sw - w, x)), max(0, min(self.sh - h, y))
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.anchor = x + w, y + h
        if not self.tab and not self.native and self.live and self.wave.active:
            self.wave.follow((x + self.p(29), y + self.p(29)))

    def hit(self, e):
        for x, y, w, h, callback in reversed(self.targets):
            if self.p(x) <= e.x < self.p(x + w) and self.p(y) <= e.y < self.p(y + h):
                return callback
        return None

    def hover(self, e):
        callback = self.hit(e)
        self.canvas.configure(cursor="hand2" if callback else ("fleur" if e.y < self.p(52) else "arrow"))
        self.canvas.delete("hover")
        if self.tab and callback:
            for x, y, w, h, fn in reversed(self.targets):
                if callback is fn:
                    self.box(x, y, w, h, "", min(h/2, 16), "#79C4BF", tags="hover")
                    break

    def recall(self, _event):
        if not self.tab and not self.hearing and self.w == 58 and (self.chat.turns or self.chat.notice):
            self.show_reply = True
            if self.hide_timer:
                self.root.after_cancel(self.hide_timer)
            self.hide_timer = self.root.after(6500, self.hide_reply)
            self.resize()
            self.draw()

    def press(self, e):
        self.drag_from = e.x_root, e.y_root, self.root.winfo_x(), self.root.winfo_y()
        self.dragged = False
        self.can_drag = not self.tab or (e.y < self.p(50) and not self.hit(e))

    def drag(self, e):
        if not self.drag_from or not self.can_drag:
            return
        x, y, left, top = self.drag_from
        dx, dy = e.x_root - x, e.y_root - y
        if abs(dx) + abs(dy) > self.p(4):
            self.dragged = True
            self.position(left + dx, top + dy)
            if self.tab:
                self.orb_anchor = self.anchor

    def release(self, e):
        if self.drag_from and not self.dragged:
            callback = self.hit(e)
            if callback:
                callback()
        self.drag_from = None

    def escape(self, _event=None):
        if self.voice_setup:
            self.voice_setup.back()
        elif self.chat.active:
            self.stop()
        elif self.tab == "设置" and self.page != "首页":
            self.settings_back()
        else:
            self.layout()

    def settings_back(self):
        if self.page in ("双工", "视觉"):
            self.choose("page", "模型")
        elif self.mode_shortcut:
            self.layout("对话")
        else:
            self.choose("page", "外观" if self.page == "面板" else "首页")

    def can_amend(self):
        active = self.chat.active
        task = self.plan.get("task_id")
        return bool(active and task and (not active.task or active.task == str(task))
                    and self.task_control and not self.preview and not self.plan.get("code")
                    and self.plan.get("amendable", True))

    def task_controls(self):
        turn = self.chat.active
        allowed = bool(turn and turn.task and self.task_control and not self.preview and not self.plan.get("code"))
        return dict(canPause=allowed and turn.can_pause, canTakeover=allowed and turn.can_takeover,
                    paused=self.task_paused)

    def control_task(self, action, task, paused=None):
        """Only act on the task which was visible when the user pressed the button."""
        turn = self.chat.active
        if not turn or not turn.task or str(task) != turn.task:
            return False
        caps = self.task_controls()
        if action == "pause" and caps["canPause"] and paused is (not self.task_paused):
            return self.task_control("task.pause", {"task_id": task, "paused": paused})
        if action == "takeover" and caps["canTakeover"]:
            return self.task_control("task.takeover", {"task_id": task})
        return False

    def task_phase(self):
        if self.chat.active:
            if self.plan.get("code"):
                return "等待授权回执" if self.pending_permission else "等待授权"
            if self.task_paused:
                return "任务已暂停"
            return self.chat.phase
        return self.plan.get("status") or self.chat.phase

    def wait_for_input(self, result, text, kind="submitted", *, source="entry", files=False):
        # Older servers use bool and have no receipt protocol.
        if not isinstance(result, str) or not result:
            return False
        self.pending_input = dict(request_id=result, text=text, kind=kind, source=source, files=files)
        self.receipt_note = "等待本机服务确认…"
        if source == "message":
            self.web_draft = text
        self.draw()
        return True

    def input_receipt(self, value):
        ident = value.get("request_id")
        accepted = value.get("status") == "accepted"
        unknown = value.get("status") == "unknown"
        note = value.get("message") or ("未确认是否受理，请核对任务后再试。" if unknown else "未受理，请检查连接。")
        item = self.pending_input
        if item and item["request_id"] == ident:
            self.pending_input = None
            self.receipt_note = "" if accepted else note + " 输入已保留。"
            if accepted:
                if item["source"] != "extra" and self.entry.get().strip() == item["text"].strip():
                    self.entry.delete(0, "end")
                if item["source"] == "message" and self.web_draft == item["text"]:
                    self.web_draft = ""
            # The panel may have been folded while the service was disconnected.
            panel = self.liquid or self.cached_panel
            if panel and item["source"] != "entry":
                payload = {item["kind"]: accepted}
                if accepted and item["files"]:
                    panel.files = []
                    payload["files"] = []
                if accepted and item["kind"] == "amended":
                    payload["message"] = "已收到补充要求"
                panel.send(**payload)
        elif self.pending_permission and self.pending_permission[0] == ident:
            _, task, code = self.pending_permission
            self.pending_permission = None
            if (task, code) != (self.plan.get("task_id"), self.plan.get("code")):
                return
            if accepted:
                self.plan.pop("code", None)
                self.plan.pop("permission", None)
                self._close_permission()
            else:
                self.chat.notice = note
        else:
            return
        self.draw()

    def submit(self, _event=None, *, source="entry"):
        if self.pending_input:
            return
        text = self.entry.get().strip()
        if self.tab == "任务" and self.chat.active and text:
            if self.can_amend():
                result = self.task_control("task.amend", {"text": text, "task_id": self.plan["task_id"]})
                if result and not self.wait_for_input(result, text, "amended", source=source):
                    self.entry.delete(0, "end")
            return
        if text and self.chat.active and self.task_control and not self.preview:
            if len(self.queued_tasks) >= 32 and text.strip(" 。！") not in ("暂停并保存", "保存进度", "保存并暂停"):
                self.chat.notice = "队列已满，请先完成或移除任务。文字已保留。"
            elif result := self.task_control("input.text.append", {"text": text}):
                if self.wait_for_input(result, self.entry.get(), source=source):
                    return
                self.entry.delete(0, "end")
                self.chat.notice = ""
            else:
                self.chat.notice = "发送失败，文字已保留，请检查连接。"
            self.draw()
            return
        if not text or self.chat.active:
            return
        if not self.ready:
            self.chat.notice = "本机服务未连接，请稍后重试。"
        elif not self.preview and (result := self.send(text)) is False:
            # The socket may close between the last UI update and Enter.
            self.ready = False
            self.chat.notice = "连接已断开，文字已保留，请重连后发送。"
        else:
            if not self.preview and self.wait_for_input(result, self.entry.get(), source=source):
                return
            if not self.preview and self.task_control and text.startswith(("继续","恢复","已核对","插队","排队","加入队列")):
                self.entry.delete(0, "end")
                return
            self.plan = {}
            self.chat.begin(text)
            self.pet.begin()
            self.entry.delete(0, "end")
            if self.preview:
                self.send(text)
        self.draw()

    def _end_clear_saved(self):
        if self.clear_timer is not None:
            self.root.after_cancel(self.clear_timer)
            self.clear_timer = None

    def clear_saved_tasks(self, token):
        if self.clear_timer is not None:
            return
        if not token or token != self.clear_token or not self.saved_tasks:
            self.shelf_note = "待恢复任务已变化，请核对最新列表。"
        elif not self.ready or not self.task_control:
            self.shelf_note = "请先连接本机服务。"
        else:
            def expired():
                self.clear_timer = None
                self.shelf_note = "未收到清除结果，请核对任务列表。"
                self.draw()
            # Retain every row until the backend commits and publishes the updated shelf.
            self.clear_timer = self.root.after(10000, expired)
            self.shelf_note = ""
            if not self.task_control("task.clear_saved", {"token": token}):
                self._end_clear_saved()
                self.shelf_note = "连接不可用，未发送清除请求。"
        self.draw()

    def manage_task(self, ident, discard=False):
        if not self.task_control:
            return
        revision = {'revision': self.clear_token} if self.clear_token else {}
        if discard:
            self.task_control("task.discard", {"id": ident, **revision})
            return
        if self.chat.active:
            return
        item = next((t for t in self.saved_tasks if t["id"] == ident), None)
        if not item:
            return
        if item["inflight"] and self.confirm_resume != ident:
            self.confirm_resume = ident
            self.draw()
            return
        self.task_control("task.resume", {"id": ident, "checked": self.confirm_resume == ident, **revision})
        self.confirm_resume = None

    def _close_permission(self):
        self.pending_permission = None
        if getattr(self, "permission_bubble", None):
            self.permission_bubble.close()
            self.permission_bubble = None

    def reply_permission(self, allow):
        if self.task_control and self.plan.get("code") and not self.pending_permission:
            answer = "授权" + self.plan["code"] if allow else "拒绝"
            result = self.task_control("task.permission", {"text": answer, "task_id": self.plan["task_id"]})
            if isinstance(result, str) and result:
                self.pending_permission = (result, self.plan["task_id"], self.plan["code"])
            elif result:
                self.plan.pop("code", None)
                self._close_permission()
            else:
                self.chat.notice = "授权未送达，请检查连接。"
            self.draw()

    def _sync_subtitle(self):
        turn = self.chat.active
        if turn and turn.task and not self.native and not self.preview:
            self.bubbles.update("task.plan", dict(self.plan, task_id=turn.task, status=self.task_phase()),
                                time.monotonic())

    def receive(self, kind, value):
        if kind == "orb.turn":
            if (not self.native and not self.chat.active and
                    (not self.bubbles.current or self.bubbles.current.startswith("notice-"))):
                self.bubbles.next_command(time.monotonic())
            return
        if (kind == "task.updated" and value.get("state") == "active" and not self.native
                and str(value["task_id"]) != self.bubbles.current):
            self.bubbles.next_command(time.monotonic())
        if kind in ("say", "say.preview") and isinstance(value, dict) and value.get("voice_reply"):
            # A concurrent voice answer never becomes a planning step or
            # replaces a running task's partial response.
            text = str(value.get("text", "")).strip()
            if not text:
                return
            if not self.chat.active:
                self.bubbles.update(kind, text, time.monotonic(), separate=not self.native)
            if kind == "say":
                reply = Turn(value.get("prompt") or "实时语音", replies=[text])
                self.chat.turns.insert(-1 if self.chat.active else len(self.chat.turns), reply)
                del self.chat.turns[:-50]
                self.chat.notice = ""
            else:
                self.chat.notice = text
            self.draw()
            return
        if kind in ("say", "say.preview") and isinstance(value, dict):
            task = value.get("task_id")
            if task is not None and (not self.chat.active or self.chat.active.task != str(task)):
                return
            value = value.get("text") or ""
        if kind == "say.preview" and not self.chat.active:
            return
        if kind == "pet.transcript":
            if self.native and self.live:
                self.hud.transcript(*value)
            return
        if self.liquid and kind != "level":
            self.liquid.dirty = True
        if kind == "target.dictionary":
            if self.liquid:
                self.liquid.send(dictionary=value)
            return
        if kind == "target.choices":
            self.target_choices = value if value.get("choices") else {}
            if self.target_choices:
                def expire():
                    if self.target_choices is value:
                        self.receive("target.choices", {})
                self.root.after(60000, expire)
            return
        if (kind == "connected" and not value) or (kind == "status" and value == "Offline"):
            self.target_choices = {}
        if kind == "input.receipt":
            self.input_receipt(value)
            return
        if kind == "task.shelf":
            previous = self.saved_tasks
            self.saved_tasks, self.queued_tasks = value["saved"], value["queue"]
            token = value.get("clear_token", "")
            if token != self.clear_token or value.get("clear_ack") == self.clear_token:
                self._end_clear_saved()
                self.confirm_resume = None
            self.clear_token = token
            if not any(job["id"] == self.confirm_resume for job in self.saved_tasks):
                self.confirm_resume = None
            self.shelf_note = value.get("note", "")
            if not self.chat.active:
                notice = self.shelf_note
                if self.saved_tasks and not notice and not previous:
                    notice = f"有 {len(self.saved_tasks)} 个未完成任务 · 打开任务面板或说「恢复任务一」"
                if notice:
                    self.chat.notice = notice
                    self.bubbles.update("say", notice, time.monotonic())
            self.draw()
            return
        if kind == "task.plan":
            active = self.chat.active
            if not active or (active.task and active.task != str(value.get("task_id"))):
                return  # Late events must not replace a newer task or reopen an old approval.
        if (kind == "connected" or (kind == "error" and value != "audio")
                or (kind == "status" and value == "Offline")
                or (kind == "task.outcome" and value.get("task_id") == self.plan.get("task_id"))
                or (kind == "task.updated" and value.get("state") == "active"
                    and value.get("task_id") != self.plan.get("task_id"))):
            self._close_permission()
        if self.native and kind == "task.outcome" and self.bubbles.current == str(value["task_id"]):
            self.hud.finish("pending" if review_pending(value) else value.get("outcome", "error"), value["task_id"])
        if self.native and kind == "task.review":
            self.hud.review(value)
        if self.native and kind == "error" and value != "audio" and self.chat.active:
            self.hud.finish("error")
        if not self.preview and not (kind == "error" and value == "audio") and not (self.native and kind == "task.plan"):
            event = "offline" if kind == "status" and value == "Offline" else kind
            self.bubbles.update(event, TASK_ERRORS.get(value, "") if kind == "error" else value,
                                time.monotonic(), separate=not self.native)
        if self.plan and ((kind == "error" and value != "audio" and self.chat.active)
                          or (kind == "status" and value == "Offline" and self.chat.active)):
            self.plan.pop("code", None)
            self.plan.pop("permission", None)
            self.plan["status"] = ("连接已断开，请重连后检查任务" if kind == "status" else
                                   TASK_ERRORS.get(value, "执行异常，任务已停止"))
        if kind == "say.preview":
            self.chat.receive(kind, value)
            self._sync_subtitle()
            if not self.liquid and self.tab == "对话":
                self.draw()
            return
        if kind == "task.plan":
            same_prompt = bool(value.get("code") and value.get("task_id") == self.plan.get("task_id")
                               and value.get("code") == self.plan.get("code"))
            self.plan = dict(value)
            if value.get("status"):
                self.chat.phase = value["status"]
            if not same_prompt:
                self._close_permission()
            if value.get("code") and self.task_control and not same_prompt:
                if __package__:
                    from .permission_bubble import PermissionBubble
                else:
                    from permission_bubble import PermissionBubble
                self.permission_bubble = PermissionBubble(self)
            self._sync_subtitle()
            self.draw()
            return
        if kind == "task.updated" and value.get("state") == "active" and value.get("task_id") != self.plan.get("task_id"):
            self.plan = {}
        if (kind == "task.review" and self.plan.get("status") == "已执行 · 待核实"
                and value.get("task_id") == self.plan.get("task_id")):
            if value.get("confirmed") is True:
                self.plan.pop("milestones", None)
                self.plan.update(status="已完成", completed=len(self.plan.get("steps") or []))
            else:
                self.plan["status"] = "已执行 · 未能核实"
        if kind == "task.outcome" and self.plan and value.get("task_id") == self.plan.get("task_id"):
            self.plan.pop("code", None)
            self.plan.pop("permission", None)
            outcome, reason = value.get("outcome"), value.get("reason")
            if outcome == "completed":
                self.plan.pop("milestones", None)
                self.plan.update(status="已完成", completed=len(self.plan.get("steps") or []))
            elif outcome == "executed":
                self.plan["status"] = "已执行 · 待核实" if review_pending(value) else "已执行 · 未核实"
            elif outcome in ("paused", "max_steps", "error"):
                fallback = {"paused": "已暂停", "max_steps": "已达到步数上限", "error": "执行失败"}
                if reason and reason != outcome:
                    self.plan["status"] = reason
                elif self.chat.active or outcome != "error":
                    self.plan["status"] = fallback[outcome]
            else:
                self.plan["status"] = "已停止"
        if kind == "pet_action":
            self.pet.start(value)
            return
        if kind == "pet_action_end":
            self.pet.end(value["id"], value.get("ok", True))
            return
        if kind == "update_progress":
            self.update_status = value
            if self.tab == "设置" and self.page == "通用":
                self.draw()
            return
        if kind == "update_download":
            self.checking = False
            self.update_status, self.downloaded = value
            self.draw()
            return
        if kind == "update_result":
            self.checking = False
            self.update_status, tag = value
            if tag or self.update_status == "已是最新版本":
                if tag != self.new_version:
                    self.downloaded = None
                self.new_version = tag
            self.draw()
            return
        if kind == "level":
            if self.live:
                self.wave.envelope.update(value, time.monotonic())
            return
        if kind == "hearing":
            self.set_hearing(bool(value))
            return
        if self.hearing and (
            kind == "error"
            or (kind == "task.updated" and value.get("state") == "active")
            or (kind == "status" and value in ("Offline", "Paused"))
        ):
            self.set_hearing(False)
        if kind == "config":
            if self.tab != "设置":
                self.set_config(value)
            return
        if kind == "saved":
            self.saving = False
            self.tip = value
            for key in ("token", "asr_api_key", "minicpm_api_key", "vision_api_key"):
                self.vars[key].set("")
        if kind == "connected":
            self.plan = {}
            self.saved_tasks, self.queued_tasks = [], []
            self._end_clear_saved()
            self.clear_token = self.shelf_note = ""
            self.confirm_resume = None
            self.ready = True
            self.chat.notice = ""
        elif kind == "status" and value == "Offline":
            self._end_clear_saved()
            self.clear_token = ""
            self.ready = False
            self.standby = False
            self.set_live(False)
        previous = self.chat.active
        was_busy = bool(previous)
        if kind == "status" and was_busy and value in ("Paused", "Listening", "Idle"):
            return  # Microphone state is independent of a running text task.
        self.chat.receive(kind, value)
        if self.chat.active is not previous:
            self.task_paused = False
        if kind == "task.updated" and self.chat.active and self.chat.active is not previous:
            self.pet.begin()
        elif kind == "task.outcome" and was_busy and not self.chat.active:
            outcome = value.get("outcome")
            self.pet.phase("done" if outcome == "completed" else
                           "idle" if outcome in ("executed", "needs_input", "choose_file") else
                           "stopped" if outcome in ("cancelled", "superseded", "paused", "stopped") else "error")
        elif kind == "status":
            if value in ("Offline", "Task paused"):
                self.task_paused = value == "Task paused"
                self.pet.interrupt()
            elif value == "Working" and self.chat.active and self.task_paused:
                self.task_paused = False
                self.pet.begin()
            elif self.chat.active and not self.pet.blocked and value.lower() in ("thinking", "planning", "search"):
                self.pet.phase("thinking")
        elif kind == "error" and was_busy and not self.chat.active:
            self.pet.phase("error")
        if self.task_paused and self.chat.active:
            self.chat.phase = PHASES["task paused"]
        if kind in ("task.updated", "action", "status", "say"):
            self._sync_subtitle()
        if self.tab == "设置" and kind not in ("saved", "connected") and was_busy == bool(self.chat.active):
            return
        if not self.tab and (was_busy != bool(self.chat.active) or kind in ("say", "error")):
            self.show_reply = True
            if self.hide_timer:
                self.root.after_cancel(self.hide_timer)
            self.hide_timer = self.root.after(6500, self.hide_reply)
            if not self.live:
                self.resize()
        self.draw()

    def set_hearing(self, active):
        active = active and self.live and self.ready
        if self.hearing != active:
            self.hearing = active
            if self.tab == "对话":
                self.draw()

    def hide_reply(self):
        self.hide_timer = None
        self.show_reply = False
        if not self.tab and not self.chat.active:
            self.resize()
            self.draw()

    def box(self, x, y, w, h, color, r=10, border="", tags=()):
        a, b = x + w, y + h
        r = min(r, h/2, w/2)
        pts = [v for cx, cy, start in ((a-r, y+r, -90), (a-r, b-r, 0),
                                       (x+r, b-r, 90), (x+r, y+r, 180))
               for degree in range(start, start+91, 10)
               for v in (cx+r*math.cos(math.radians(degree)), cy+r*math.sin(math.radians(degree)))]
        self.canvas.create_polygon(
            *map(self.p, pts),
            smooth=False, tags=tags,
            splinesteps=18,
            fill=color,
            outline=border,
            width=max(1, self.p(1)),
        )

    def text(self, x, y, msg, color=WHITE, size=13, bold=False, anchor="w", limit=None):
        font = self.fonts[size, bold]
        if limit:
            msg = " ".join(msg.split())[:300]
            if font.measure(msg) > self.p(limit):
                lo, hi = 0, len(msg)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if font.measure(msg[:mid] + "…") <= self.p(limit):
                        lo = mid
                    else:
                        hi = mid - 1
                msg = msg[:lo] + "…"
        self.canvas.create_text(self.p(x), self.p(y), text=msg, fill=color, anchor=anchor, font=font)

    def logo(self, x, y):
        for points, color in [
            ((0, 11, 31, 0, 13, 16), "#B6C5FF"),
            ((13, 16, 31, 0, 19, 28), AQUA),
            ((9, 16, 11, 23, 14, 19), "#7289ED"),
        ]:
            self.canvas.create_polygon(
                *[self.p(n + (x if i % 2 == 0 else y)) for i, n in enumerate(points)], fill=color
            )

    def orb(self, x):
        from PIL import ImageTk

        p = self.p
        item = self.canvas.create_image(p(x + 29), p(29))

        def flow():
            if self.tab or (self.native and self.native.ready):
                return
            frame = orb_image(min(116, p(58)), time.monotonic())
            if frame.width != p(58):
                frame = frame.resize((p(58), p(58)))
            self.orb_photo = ImageTk.PhotoImage(frame, master=self.root)
            self.canvas.itemconfigure(item, image=self.orb_photo)
            self.orb_timer = self.root.after(48, flow)

        flow()
        if not self.ready or self.preview or self.standby:
            self.canvas.create_oval(
                p(x + 43),
                p(42),
                p(x + 54),
                p(53),
                fill=LILAC if self.preview else AQUA if self.standby else RED,
                outline=BG,
                width=p(1),
            )

    def button(self, x, y, w, h, title, fn, color=WHITE, bg=CARD):
        self.box(x, y, w, h, bg, h/2,
                 EDGE if bg == CARD else "")
        self.text(x + w / 2, y + h / 2, title, color, 13, True, "center")
        self.targets.append((x, y, w, h, fn))

    def sync_placeholder(self, *_):
        if self.tab == "对话" and not self.entry_text.get():
            self.placeholder.place(x=self.p(34), y=self.p(479), anchor="w")
            self.placeholder.lift()
        else:
            self.placeholder.place_forget()

    def draw(self):
        c, p = self.canvas, self.p
        if self.orb_timer is not None:
            self.root.after_cancel(self.orb_timer)
            self.orb_timer = None
        stage, latest, color = self.chat.summary()
        busy = bool(self.chat.active)
        if not self.native and self.live:
            notice = stage if not self.tab and busy else ""
            self.wave.message(notice, busy)
        if self.liquid:
            self.liquid.dirty = True
            return
        if not self.tab and self.native and self.native.ready:
            self.root.withdraw()
            return
        if self.nav_timer is not None:
            self.root.after_cancel(self.nav_timer)
            self.nav_timer = None
        if not self.tab:
            self.nav_x = None
        c.delete("all")
        self.sync_placeholder()
        self.targets = []
        for control in self.fields.values():
            control.place_forget()
        if not self.tab:
            self.entry.place_forget()
            self.body.place_forget()
            orb_x = self.w - 58 if self.side == "left" else 0
            self.orb(orb_x)
            self.targets.append((orb_x, 0, 58, 58, self.close_wave if self.live else self.open_mic))
            if self.w > 58:
                x = 1 if self.side == "left" else 65
                self.box(x, 2, 215, 54, BG, 16, EDGE)
                edge = x + 214 if self.side == "left" else x + 1
                tip = edge + (7 if self.side == "left" else -7)
                c.create_polygon(p(edge), p(23), p(tip), p(30), p(edge), p(37), fill=BG)
                self.text(x + 14, 17, stage, color, 11, True, limit=145)
                self.text(x + 14, 37, latest, WHITE, 14, True, limit=140 if busy else 188)
                if busy:
                    self.button(x + 161, 12, 45, 34, "停止", self.stop, RED, "#402836")
            return
        from PIL import ImageTk
        if self.panel_photo is None or self.panel_photo.height() != p(self.h):
            self.panel_photo = ImageTk.PhotoImage(panel_image(p(self.w), p(self.h)), master=self.root)
        c.create_image(0, 0, anchor="nw", image=self.panel_photo)
        self.liquid_header(busy)
        if self.tab == "对话":
            self.liquid_chat(busy, stage)
            return
        self.draw_content(busy, stage, color)

    def draw_content(self, busy, stage, color):
        p = self.p
        if self.tab == "任务":
            self.body.place(x=p(20), y=p(108), width=p(328), height=p(self.h-198))
            self.fill_body()
            self.entry.place_forget()
            if self.can_amend() and self.plan.get("steps"):
                self.button(285, self.h-90, 65, 27, "暂存", lambda: self.task_control(
                    "task.checkpoint", {"task_id": self.plan["task_id"]}), AQUA)
            if busy and self.plan.get("code"):
                self.text(19, self.h-73, "语音说「授权 " + " ".join(self.plan["code"]) + "」或「拒绝」", AQUA, 13)
                self.button(18, self.h-52, 155, 34, "拒绝", lambda: self.reply_permission(False), RED)
                self.button(184, self.h-52, 166, 34, "仅允许本次", lambda: self.reply_permission(True), BG, AQUA)
            elif self.can_amend() and self.plan.get("steps"):
                self.text(19, self.h-76, "补充要求后将重新核对已有结果", MUTED, 12)
                self.box(15, self.h-56, 338, 42, CARD, 13, EDGE)
                self.entry.place(x=p(25), y=p(self.h-49), width=p(218), height=p(28))
                self.button(250, self.h-51, 96, 32, "补充要求", self.submit, BG, AQUA)
            else:
                self.button(18, self.h-52, 332, 34, "返回对话", lambda: self.layout("对话"), AQUA)
            return
        if self.tab == "设置":
            self.body.place_forget()
            self.entry.place_forget()
            self.draw_settings()
            return
        self.body.place(x=p(20), y=p(108), width=p(328), height=p(self.h-170))
        self.fill_body()
        if self.tab == "历史":
            self.entry.place_forget()
            if self.selected:
                self.button(18, self.h-49, 84, 32, "返回列表", self.back, MUTED)
                self.button(234, self.h-49, 116, 32, "填入对话框", self.reuse, BG, AQUA)
            else:
                self.text(20, self.h-32, "仅保留本次打开后的最近 50 轮", MUTED, 12)
            return

    def symbol(self, x, y, glyph, color=AQUA):
        self.canvas.create_text(self.p(x), self.p(y), text=glyph, font=self.symbol_font, fill=color)

    def liquid_header(self, busy):
        p, c = self.p, self.canvas
        stroke = dict(fill=AQUA, width=max(1, p(1.6)))
        c.create_arc(p(20), p(18), p(44), p(41), start=0, extent=180,
                     style="arc", outline=AQUA, width=stroke["width"])
        for x in (20, 28, 36, 44):
            c.create_line(p(x), p(29), p(32), p(42), **stroke)
        c.create_line(p(20), p(29), p(44), p(29), **stroke)
        c.create_line(p(28), p(29), p(32), p(10), p(36), p(29), smooth=True, **stroke)
        self.text(55, 30, "Windive", WHITE, 16, True)
        if self.ready and self.mute and (self.standby or self.live):
            self.button(171, 14, 112, 31, "待机 · 关麦" if self.standby else "语音 · 关麦", self.mute, RED)
        else:
            name = {"deepseek": "视觉 HTTP", "openai_realtime": "OpenAI",
                    "gemini_live": "Gemini"}.get(self.vars["dialect"].get(), "模型")
            if self.vars["url"].get().startswith("https://api.deepseek.com"):
                name = "DeepSeek"
            if self.vars["minicpm_enabled"].get() == "1":
                name = "双模型" if self.vars["minicpm_background"].get() == "1" else "MiniCPM-o"
            self.button(174, 14, 107, 31, name + "  ⌄", lambda: self.open_setting("模型"), AQUA)
        if busy:
            self.button(284, 14, 37, 31, "停止", self.stop, RED)
        else:
            self.text(301, 29, "＋", WHITE, 18, False, "center")
            self.targets.append((284, 12, 35, 34, self.new_view))
        self.text(336, 29, "—", MUTED, 16, False, "center")
        self.targets.append((320, 12, 34, 34, self.layout))
        self.box(16, 57, 336, 42, "#0B2838", 21, EDGE)
        target = {"任务": 132, "设置": 244}.get(self.tab, 20)
        start = self.nav_x if self.motion and self.nav_x is not None else target
        self.box(start, 61, 104, 34, "#28525C", 17, "#649E9E", tags="slider")
        self.nav_x = start
        if start != target:
            begin = time.monotonic()

            def slide():
                t = min(1, (time.monotonic()-begin)/.22)
                left = target + (start-target)*(1-t)**3
                c.move("slider", p(left)-p(self.nav_x), 0)
                self.nav_x = left
                self.nav_timer = self.root.after(16, slide) if t < 1 else None

            slide()
        for i, (name, symbol) in enumerate((("对话", "\ue8bd"), ("任务", "\ue9d5"), ("设置", "\ue713"))):
            x = 16 + 112*i
            active = self.tab == name or (self.tab == "历史" and i == 0)
            self.symbol(x+37, 78, symbol, AQUA if active else MUTED)
            self.text(x+68, 78, name, AQUA if active else MUTED, 14, active, "center")
            if (i == 1 and (busy or self.saved_tasks or self.queued_tasks)) or (i == 2 and self.new_version):
                c.create_oval(p(x+90), p(69), p(x+96), p(75), fill=AQUA, outline="")
            self.targets.append((x, 57, 112, 42, lambda n=name: self.layout(n)))

    def new_view(self):
        # Keep the transcript accessible in History even when its 50-turn buffer rotates.
        self.chat_start = self.chat.turns[-1] if self.chat.turns else None
        self.entry.delete(0, "end")
        self.chat.notice = ""
        self.web_draft = ""
        self.usage_visible = False
        self.layout("对话")

    def visible_turns(self):
        rows = self.chat.turns
        if self.chat_start is not None:
            for i, turn in enumerate(rows):
                if turn is self.chat_start:
                    return rows[i+1:]
            self.chat_start = None
        return rows

    def toggle_usage(self):
        self.usage_visible = not self.usage_visible
        self.draw()

    def liquid_chat(self, busy, stage):
        p = self.p
        if self.usage_visible:
            self.draw_usage()
            self.refresh_usage()
        top = 168 if self.usage_visible else 112
        if not (self.visible_turns() or self.chat.notice or busy):
            self.body.place_forget()
            self.draw_welcome()
        else:
            self.box(16, top, 336, 411-top, BG, 18, EDGE)
            self.body.place(x=p(28), y=p(top+10), width=p(312), height=p(390-top))
            self.fill_body()
        label = "离线预览" if self.preview else ("未连接" if not self.ready else "已连接")
        self.text(23, 431, stage if busy else label, AQUA if self.ready else RED, 12, limit=137)
        self.button(175, 417, 90, 28, "收起用量" if self.usage_visible else "账户用量", self.toggle_usage, MUTED)
        self.button(271, 417, 76, 28, "历史", lambda: self.layout("历史"), MUTED)
        self.box(16, 455, 336, 94, CARD, 23, "#51808A")
        self.entry.place(x=p(31), y=p(466), width=p(302), height=p(26))
        self.button(28, 502, 119, 33, "✧  "+self.mode_name()+"模式  ⌄", self.quick_reasoning, AQUA, BG)
        if self.live:
            self.button(234, 502, 57, 33, "收起", self.close_wave, MUTED, BG)
        elif self.microphone or self.preview:
            self.symbol(267, 519, "\ue720", WHITE)
            self.targets.append((247, 501, 40, 35, self.start_voice))
        if busy and not self.task_control:
            self.button(294, 501, 46, 35, "停止", self.stop, RED, BG)
        else:
            self.button(302 if not busy else 294, 501, 35 if not busy else 46, 35,
                        "排队" if busy else "↑", self.submit, BG, AQUA)

    def start_voice(self):
        if self.live:
            self.close_wave()
            return
        if self.ready:
            self.layout()
        self.open_mic()

    def draw_welcome(self):
        from PIL import ImageTk
        p = self.p
        item = self.canvas.create_image(p(184), p(223))

        def pulse():
            self.orb_timer = None
            frame = liquid_orb(int(time.monotonic()*16) % 96 if self.motion else 0)
            self.welcome_photo = ImageTk.PhotoImage(frame.resize((p(320), p(136))), master=self.root)
            self.canvas.itemconfigure(item, image=self.welcome_photo)
            if self.motion:
                self.orb_timer = self.root.after(63, pulse)

        pulse()
        if self.microphone or self.preview:
            self.targets.append((133, 172, 102, 102, self.start_voice))
        self.text(184, 306, "今天想做点什么？", WHITE, 18, True, "center")
        self.text(184, 335, "告诉我你的想法，或直接交给我操作", MUTED, 13, False, "center")
        for i, (label, prompt) in enumerate((("翻译屏幕", "框选翻译第一段"),
                                             ("整理文件", "整理下载文件夹，先列出计划"),
                                             ("总结网页", "总结当前网页的主要内容"))):
            self.button(25 + i*108, 362, 102, 34, label, lambda s=prompt: self.fill_prompt(s), WHITE)

    def fill_prompt(self, text):
        if self.entry.get():
            self.entry.insert("end", " ")
        self.entry.insert("end", text)
        self.entry.focus_set()

    def set_config(self, data):
        if data.get("url") == "http://127.0.0.1:8000/v1" and data.get("model") == "your-vision-model":
            data = dict(data, url="https://api.deepseek.com", model="deepseek-flash")
        for key in ("url", "model", "dialect", "asr_mode", "device_target", "virtual_cursor",
                    "vision_enabled", "vision_url", "vision_model", "minicpm_enabled", "minicpm_region", "minicpm_screen", "minicpm_background",
                    "thinking_mode", "capture_max_edge", "capture_jpeg_quality", "wake_word", "auto_update_check", "minicpm_upload_mib"):
            if key in data:
                value = data[key]
                self.vars[key].set(str(int(value)) if isinstance(value, bool) else value)

    def choose(self, key, value):
        self.tip = ""
        if key == "page":
            self.page = value
            self.clear_pending = False
            if value == "技能":
                self.reload_skills()
                return
        elif key == "sound":
            self.chat.sound = value == "1"
        else:
            if key == "minicpm_region" and self.vars[key].get() != value:
                self.vars["minicpm_api_key"].set("")
            if key == "dialect" and self.vars[key].get() != value:
                self.vars["minicpm_enabled"].set("0")
                defaults = {
                    "deepseek": ("https://api.deepseek.com", "deepseek-flash"),
                    "openai_realtime": ("wss://api.openai.com/v1/realtime", "gpt-4o-realtime-preview"),
                    "gemini_live": (
                        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
                        "gemini-2.0-flash-live-001",
                    ),
                }
                for i, name in enumerate(("url", "model")):
                    if self.vars[name].get() in ("", *(pair[i] for pair in defaults.values())):
                        self.vars[name].set(defaults[value][i])
            self.vars[key].set(value)
        self.draw()

    def options(self, y, key, choices, x=18, width=332):
        current = (
            self.page
            if key == "page"
            else str(int(self.chat.sound))
            if key == "sound"
            else self.vars[key].get()
        )
        segment = (width + 4) / len(choices)
        for i, (value, title) in enumerate(choices):
            active = current == value
            self.button(
                x + i * segment,
                y,
                segment - 4,
                30,
                title,
                lambda v=value: self.choose(key, v),
                AQUA if active else MUTED,
                "#203F49" if active else CARD,
            )

    def save(self):
        if self.saving:
            return
        data = {k: v.get().strip() for k, v in self.vars.items()}
        for key in ("vision_enabled", "minicpm_enabled", "minicpm_background", "minicpm_screen"):
            data[key] = data[key] == "1"
        if data["minicpm_enabled"]:
            if data["asr_mode"] != "local" or data["device_target"] != "windows" or data["dialect"] != "deepseek":
                self.tip = "MiniCPM 需本地识别、Windows 和视觉 HTTP"
                self.draw()
                return
        else:
            data.update(minicpm_background=False, minicpm_screen=False, minicpm_api_key="")
            for key in ("minicpm_background", "minicpm_screen"):
                self.vars[key].set("0")
        data["virtual_cursor"] = data["virtual_cursor"] == "1"
        data["wake_word"] = data["wake_word"] == "1" and self.wake_supported()
        data["auto_update_check"] = data["auto_update_check"] == "1"
        data["completion_sound"] = self.chat.sound
        for key, low, high, label in (
            ("minicpm_upload_mib", 1, 1024, "上传限额"),
            ("capture_max_edge", 640, 3840, "截图长边"),
            ("capture_jpeg_quality", 30, 95, "JPEG 质量"),
        ):
            try:
                value = int(data[key])
                if not low <= value <= high:
                    raise ValueError
                data[key] = value
            except ValueError:
                self.page = "双工" if key == "minicpm_upload_mib" else "画面"
                self.tip = f"{label}请填 {low}–{high} 的整数"
                self.draw()
                return
        if data["asr_mode"] == "local":
            data["asr_api_key"] = ""
        if not data["url"] or not data["model"]:
            self.page = "模型"
            self.tip = "请填写接口地址和模型名称"
        elif self.preview:
            self.receive("saved", "仅本次预览生效")
        else:
            self.saving = True
            self.tip = "正在保存…"
            self.settings(data)
        self.draw()

    def wake_supported(self):
        return (self.vars["asr_mode"].get() == "local"
                and self.vars["dialect"].get() not in ("openai_realtime", "gemini_live"))

    def reload_skills(self):
        if self.preview:
            self.draw()
            return
        from skydive_agent.windows_skills import discover
        from skydive_agent import agent_skills
        self.skills, self.skill_errors = discover()
        guides, invalid = agent_skills.discover()
        self.skills.extend(guides)
        self.mcp_status = {s.panel_id: self.mcp_status[s.panel_id] for s in self.skills
                           if s.enabled and hasattr(s, "panel_id") and s.panel_id in self.mcp_status
                           and self.mcp_status[s.panel_id][0] == s.digest}
        self.skill_errors.extend(invalid)
        self.skill_page = min(self.skill_page, max(0, (len(self.skills) - 1) // 3))
        self.draw()

    def open_skills(self, examples=False):
        import os
        from skydive_agent.windows_skills import bundled, home
        try:
            folder = bundled() if examples else home() / "skills"
            if not examples:
                folder.mkdir(exist_ok=True, parents=True)
            os.startfile(folder)
        except OSError:
            self.tip = "无法打开技能目录"
            self.draw()

    def review_draft(self, skill):
        from tkinter import messagebox
        from skydive_agent import agent_skills
        from skydive_agent.windows_skills import SkillError
        if self.preview or skill not in self.skills or not getattr(skill, 'learned', False):
            return
        try:
            body = agent_skills.preview(skill)
            if not messagebox.askyesno('本地学习 · ' + ('已启用' if skill.enabled else '未启用'),
                                       body + '\n\n要删除这份草稿吗？', default='no', parent=self.root):
                return
            if not messagebox.askyesno('确认删除', skill.manifest.description + '\n删除后将同时撤销启用。',
                                       default='no', parent=self.root):
                return
            agent_skills.delete_learned(skill)
            self.tip = '已删除本地学习草稿'
        except SkillError as exc:
            self.tip = str(exc)
        self.reload_skills()

    def toggle_skill(self, skill):
        from skydive_agent.agent_skills import Guide
        from skydive_agent.windows_skills import bundled
        from skydive_agent.desktop_skills import installed
        if not skill.enabled and not isinstance(skill, Guide):
            if self.skill_installing:
                self.tip = "请等待当前组件下载完成"
                self.draw()
                return
            key = skill.folder.name if skill.folder.parent == bundled() else None
            feature = {"ocr": "ocr", "annotate": "ocr", "hands": "hands"}.get(key)
            if feature and not installed(feature):
                self.install_skill(skill, feature)
                return
        self.apply_skill_toggle(skill)

    def check_mcp(self, skill):
        import asyncio
        from queue import SimpleQueue
        from skydive_agent.windows_skills import check_service, SkillError
        if self.mcp_checking or not skill.enabled or self.preview:
            return
        key = skill.panel_id
        self.mcp_checking = key
        done = SimpleQueue()
        self.draw()

        def worker():
            try:
                names = asyncio.run(check_service(skill))
                done.put((f"连接正常 · {len(names)} 个工具", names))
            except SkillError as exc:
                done.put((str(exc), []))
            except TimeoutError:
                done.put(("连接超时，请检查服务启动状态", []))
            except Exception:
                done.put(("连接失败，请检查入口、依赖和协议", []))

        def poll():
            if done.empty():
                self.root.after(150, poll)
                return
            self.mcp_checking = ""
            if skill in self.skills:
                self.mcp_status[key] = (skill.digest, *done.get())
            self.draw()

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(150, poll)

    def install_skill(self, skill, feature):
        from queue import SimpleQueue
        from skydive_agent.desktop_skills import install
        from skydive_agent.windows_skills import discover
        done = SimpleQueue()
        self.skill_installing = skill.manifest.name
        self.draw()

        def worker():
            try:
                install(feature)
            except Exception:
                done.put(False)
            else:
                done.put(True)

        def poll():
            if done.empty():
                self.root.after(150, poll)
                return
            self.skill_installing = None
            if not done.get():
                self.tip = "组件安装失败，请检查网络和磁盘空间后重试"
            elif skill in discover()[0]:
                self.apply_skill_toggle(skill)
                return
            else:
                self.tip = "技能已变化，请重新确认"
            self.reload_skills()

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(150, poll)

    def apply_skill_toggle(self, skill):
        from skydive_agent.windows_skills import toggle
        try:
            toggle(skill)
            self.tip = "已停用" if skill.enabled else "已启用，可在对话中使用"
        except OSError:
            self.tip = "未能保存技能状态"
        self.reload_skills()

    def draw_skills(self):
        if self.preview:
            self.text(18, 168, "仅模拟开关，不安装或运行技能", MUTED, 12)
            for i, name in enumerate(("高精度 OCR", "屏幕区域标注", "英文段落框选翻译", "摄像头手势", "多虚拟鼠标", "剪贴板助手")):
                def toggle(n=name):
                    self.preview_skills[n] = not self.preview_skills.get(n)
                    self.draw()
                self.button(18, 192+49*i, 332, 40, name + ("   已启用" if self.preview_skills.get(name) else "   已关闭"), toggle)
            return
        from skydive_agent.windows_skills import bundled
        def move(delta):
            self.skill_page += delta
            self.draw()

        first = 3 * self.skill_page
        self.text(19, 158, "技能与工具", WHITE, 14, True)
        self.button(112, 144, 64, 28, "示例", lambda: self.open_skills(True), LILAC)
        self.button(183, 144, 102, 28, "技能目录", self.open_skills, LILAC)
        self.button(292, 144, 58, 28, "刷新", self.reload_skills, AQUA)
        for index, item in enumerate(self.skills[first:first + 3]):
            y = 182 + 57 * index
            spec = item.manifest
            self.box(18, y, 332, 51, CARD, 10)
            learned = getattr(item, 'learned', False)
            self.text(29, y + 15, spec.name, WHITE, 13, True, limit=155 if learned else 226)
            if learned:
                self.button(191, y + 11, 64, 29, '审阅', lambda s=item: self.review_draft(s), AQUA)
            mode = "规划参考" if spec.id.startswith("guide:") else "截图 + 模型" if spec.output == "translate" and spec.screen else (
                "含截图" if spec.screen else "文本")
            if item.folder.parent == bundled():
                mode = {"hands": "摄像头", "clipboard": "剪贴板", "multiclick": "窗口点击", "uia": "原生控件"}.get(item.folder.name, mode)
            self.text(29, y + 35, f"{spec.prefixes[0]}  ·  {mode}", MUTED, 12, limit=155 if learned else 223)
            self.button(264, y + 11, 77, 29, "停用" if item.enabled else "启用",
                        lambda s=item: self.toggle_skill(s), BG, LILAC if item.enabled else AQUA)
        if self.skill_errors:
            self.text(19, 367, "清单无效 · " + self.skill_errors[0], RED, 12, limit=214)
        else:
            self.text(19, 367, f"共 {len(self.skills)} 项 · 点启用前核对来源", MUTED, 12)
        if first:
            self.button(240, 353, 51, 28, "上页", lambda: move(-1))
        if first + 3 < len(self.skills):
            self.button(299, 353, 51, 28, "下页", lambda: move(1))
        status = f"正在安装 · {self.skill_installing}，请保持客户端开启" if self.skill_installing else self.tip
        self.text(19, 399, status or "按触发词调用，开关即时生效", MUTED, 12, limit=324)

    def choose_reasoning(self, key):
        if self.save_reasoning and self.save_reasoning(key):
            self.reasoning_mode = key
            self.tip = ""
            if self.mode_shortcut:
                self.layout("对话")
                return
        else:
            self.tip = "保存失败"
        self.draw()

    def choose_review(self, value):
        if value not in ("default", "smart", "always"):
            return
        if self.preview or (self.save_menu and self.save_menu({"review_mode": value})):
            self.review_mode = value
            if self.task_control and not self.preview:
                self.task_control("task.mode", {"review_mode": value})
            self.tip = "下个任务生效"
        else:
            self.tip = "保存失败"
        self.draw()

    def draw_reasoning(self):
        self.text(19, 155, self.tip or "自动模式核验", MUTED, 12)
        for i, (key, label) in enumerate((("default", "默认"), ("smart", "按需"), ("always", "严格"))):
            self.button(158+65*i, 141, 62, 27, label, lambda k=key: self.choose_review(k),
                        AQUA if key == self.review_mode else MUTED)
        for i, (key, name, detail) in enumerate((
            ("auto", "自动", "按任务选择极速、标准或深度 · 默认"),
            ("speed", "极速", "16K · 最多 10 步 · 关闭推理和检索"),
            ("standard", "标准", "64K · 最多 50 步 · 低强度，按需规划"),
            ("deep", "深度", "128K · 最多 150 步 · 高强度，始终规划"),
            ("autonomous", "自主", "256K+ · 不限步数 · 动态调整，注意费用"),
        )):
            y = 172 + 47*i
            active = key == self.reasoning_mode
            self.box(18, y, 332, 44, "#20515B" if active else CARD, 13, AQUA if active else EDGE)
            self.box(25, y+7, 61, 32, BG, 10)
            self.text(55.5, y+23, name, AQUA if active else LILAC, 13, True, "center")
            self.targets.append((18, y, 332, 44, lambda k=key: self.choose_reasoning(k)))
            self.text(94, y+23, detail, WHITE if active else MUTED, 12, limit=248)

    PAGE_TITLES = {
        "模型": "模型配置", "推理": "推理模式", "语音与控制": "语音与控制",
        "画面": "屏幕与画面", "技能": "技能与工具", "记忆": "记忆管理",
        "外观": "外观与桌宠", "通用": "通用设置", "关于": "关于 Windive",
    }

    def mode_name(self):
        return {"speed": "极速", "standard": "标准", "deep": "深度",
                "autonomous": "自主"}.get(self.reasoning_mode, "自动")

    def draw_settings_home(self):
        values = {
            "模型": self.vars["model"].get() or "未配置",
            "推理": self.mode_name(),
            "语音与控制": "本地识别" if self.vars["asr_mode"].get() == "local" else "远程识别",
            "画面": self.vars["capture_max_edge"].get() + " px",
            "技能": "管理技能",
            "记忆": f"{len(self.chat.turns)} 轮对话",
            "外观": PET_MODELS.get(self.appearance, ("悬浮球",))[0],
            "通用": "有新版本" if self.new_version else "声音与更新",
            "关于": "v" + self.version if self.version else "本地开发版",
        }
        icons = ("\ue950", "\ue945", "\ue720", "\ue7f4", "\ue74c", "\ue81c", "\ue790", "\ue713", "\ue946")
        y = 112
        for i, (key, title) in enumerate(self.PAGE_TITLES.items()):
            h = 54 if not i else 42
            if i in (2, 6):
                y += 10
            self.box(16, y, 336, h, "#21525C" if not i else CARD, 12, "#568D93" if not i else "")
            self.symbol(40, y+h/2, icons[i])
            self.text(63, y+h/2, title, WHITE, 13, True)
            self.text(315, y+h/2, values[key], AQUA if i < 2 else MUTED, 12, False, "e", limit=150)
            self.text(334, y+h/2, "›", AQUA, 16, False, "center")
            self.targets.append((16, y, 336, h, lambda k=key: self.choose("page", k)))
            y += h+3

    def draw_memory(self):
        self.text(20, 162, "本次打开后的对话", WHITE, 14, True)
        self.button(18, 182, 332, 36, f"查看历史记录（{len(self.chat.turns)} 轮）",
                    lambda: self.layout("历史"), AQUA)
        if self.chat.active:
            self.text(20, 244, "请等待当前任务结束后再清空列表。", MUTED, 12)
        elif self.chat.turns:
            self.button(18, 226, 332, 36, "再次点击确认清空" if self.clear_pending else "清空本次对话列表",
                        self.clear_conversations, RED)
        self.text(20, 281, "清空列表不会删除后台记忆和任务记录。", MUTED, 12)
        self.text(20, 315, "任务恢复", WHITE, 14, True)
        self.text(20, 339, "未完成任务最多保留 7 天，确认后才继续执行。", MUTED, 12)
        self.button(18, 365, 332, 36, f"管理待恢复任务（{len(self.saved_tasks)} 项）",
                    lambda: self.layout("任务"), AQUA)

    def clear_conversations(self):
        if self.chat.active:
            return
        if self.clear_pending:
            self.chat_start = None
            self.chat.turns.clear()
            self.chat.notice = ""
            self.selected = None
        self.clear_pending = not self.clear_pending
        self.draw()

    @staticmethod
    def open_repository():
        import webbrowser
        from skydive_agent.windows_updates import REPO
        webbrowser.open(f"https://github.com/{REPO}")

    def menu_option(self, key, value):
        if self.save_menu and not self.save_menu({key: value}):
            self.tip = "保存失败，请检查配置文件"
            self.draw()
            return
        self.tip = ""
        if key == "menu_motion":
            self.motion = value
        elif key == "menu_opacity":
            self.opacity = value
            self.root.attributes("-alpha", value/100)
        self.draw()

    def draw_material(self):
        self.text(19, 171, "面板透明度", WHITE, 14, True)
        for i, (value, name) in enumerate(((88, "通透"), (96, "柔和"), (100, "不透明"))):
            self.button(18+i*112, 191, 108, 34, name,
                        lambda n=value: self.menu_option("menu_opacity", n),
                        BG if self.opacity == value else WHITE, AQUA if self.opacity == value else CARD)
        self.text(19, 265, "对话首页光球动画", WHITE, 14)
        self.button(246, 248, 104, 34, "已开启" if self.motion else "已关闭",
                    lambda: self.menu_option("menu_motion", not self.motion), AQUA)
        self.text(19, 381, self.tip or "可在「外观」切换回新版菜单。", MUTED, 12)

    def open_voice_setup(self):
        if __package__:
            from .voiceprint_setup import VoiceSetup
        else:
            from voiceprint_setup import VoiceSetup
        self.voice_setup = VoiceSetup(self, self.voice_profile)
        self.mute()
        self.draw()

    def draw_settings(self):
        if self.voice_setup:
            self.voice_setup.draw()
            return
        if self.page == "面板":
            self.button(18, 105, 72, 30, "‹  返回", lambda: self.choose("page", "外观"), AQUA)
            self.text(184, 120, "菜单外观", WHITE, 15, True, "center")
            self.draw_material()
            return
        if self.page == "首页":
            self.draw_settings_home()
            return
        self.button(18, 105, 72, 30, "‹  返回", self.settings_back, AQUA)
        self.text(184, 120, {"双工": "语音 · MiniCPM-o 5.5", "视觉": "视觉服务"}.get(self.page, self.PAGE_TITLES.get(self.page)), WHITE, 15, True, "center")
        if self.page == "记忆":
            self.draw_memory()
            return
        if self.page == "关于":
            self.text(184, 193, "Windive", WHITE, 18, True, "center")
            self.text(184, 223, "v" + self.version if self.version else "本地开发版", AQUA, 14, False, "center")
            if self.preview:
                self.text(184, 278, "离线预览不访问网络", MUTED, 13, False, "center")
                return
            self.button(18, 262, 332, 37, "检查更新", self.show_updates, AQUA)
            self.button(18, 311, 332, 37, "打开 GitHub 项目主页", self.open_repository, WHITE)
            return
        if self.page == "推理":
            self.draw_reasoning()
            return
        if self.page == "外观":
            self.draw_appearance()
            self.button(257, 105, 93, 30, "菜单外观", lambda: self.choose("page", "面板"), AQUA)
            return
        if self.page == "技能":
            self.draw_skills()
            return

        def field(y, label, key, width=332):
            self.text(20, y, label, MUTED, 12)
            height = 29 if self.page == "模型" else 33
            self.box(18, y + 12, width, height, CARD, 9, EDGE)
            self.fields[key].place(x=self.p(27), y=self.p(y + 15), width=self.p(width - 19), height=self.p(height - 6))

        if self.page == "模型":
            self.options(
                141,
                "dialect",
                [
                    ("deepseek", "视觉 HTTP"),
                    ("openai_realtime", "OpenAI 实时"),
                    ("gemini_live", "Gemini 实时"),
                ],
            )
            self.text(20, 193, "思考模式", WHITE, 13)
            if self.vars["dialect"].get() in ("openai_realtime", "gemini_live"):
                self.text(105, 193, "实时协议不支持此设置", MUTED, 12)
            else:
                self.options(178, "thinking_mode", [("auto", "自动"), ("on", "开启"), ("off", "关闭")], 101, 249)
            field(221, "接口地址（HTTP 或 WebSocket）", "url")
            mini = self.vars["dialect"].get() == "deepseek"
            field(276, "模型名称 / ID", "model", 196 if mini else 332)
            if mini:
                label = "MiniCPM-o 5.5 ›" if self.vars["minicpm_enabled"].get() != "1" else "MiniCPM · 已开 ›"
                self.button(220, 288, 130, 29, label, lambda: self.choose("page", "双工"), AQUA)
            field(
                331, "预览请勿填写真实密钥" if self.preview else "API 密钥（留空沿用，本机明文保存）", "token"
            )
            if mini:
                self.button(18, 425, 332, 35, "视觉服务 · " + ("独立" if self.vars["vision_enabled"].get()=="1" else "共用"),
                            lambda: self.choose("page", "视觉"), AQUA)
        elif self.page == "视觉":
            self.options(150, "vision_enabled", [("0", "共用"), ("1", "独立 API")])
            field(200, "视觉接口地址（OpenAI 兼容）", "vision_url")
            field(255, "视觉模型 ID", "vision_model")
            field(310, "视觉密钥（Windows 加密保存）", "vision_api_key")
            self.text(18, 446, "独立时图片请求发给视觉服务，语音按需看屏。", MUTED, 12)
        elif self.page == "双工":
            self.text(20, 155, "全双工语音", WHITE, 13)
            self.options(140, "minicpm_enabled", [("0", "关闭"), ("1", "开启")], 145, 205)
            self.text(20, 190, "ModelBest 服务区", WHITE, 13)
            self.options(175, "minicpm_region", [("cn", "国内"), ("global", "国际")], 145, 205)
            field(219, "预览请勿填写真实密钥" if self.preview else "ModelBest 密钥（留空沿用，Windows 加密）", "minicpm_api_key")
            self.text(20, 284, "语音任务", WHITE, 13)
            self.options(269, "minicpm_background", [("0", "独立"), ("1", "双模型")], 145, 205)
            self.text(20, 319, "共享屏幕", WHITE, 13)
            self.options(304, "minicpm_screen", [("0", "关闭"), ("1", "开启")], 145, 205)
            self.text(20, 348, "连接上传限额（1–1024 MiB）", WHITE, 12)
            self.box(242, 337, 108, 23, CARD, 6, EDGE)
            self.fields['minicpm_upload_mib'].place(x=self.p(249), y=self.p(339), width=self.p(94), height=self.p(19))
            self.text(20, 368, "语音与已授权画面可能上传计费，重开麦不重置。", MUTED, 12)
        elif self.page == "画面":
            field(166, "截图长边（640–3840 像素）", "capture_max_edge")
            field(237, "JPEG 质量（30–95）", "capture_jpeg_quality")
            self.text(20, 318, "降低分辨率或画质可减少传输量。", MUTED, 13)
        elif self.page == "语音与控制":
            self.text(20, 160, "语音识别", MUTED, 12)
            if self.voice_profile:
                bound = self.voice_profile.path.exists()
                self.button(173, 141, 177, 31, "只听我的声音 · 已启用" if bound else "只听我的声音 · 绑定",
                            self.open_voice_setup, AQUA if bound else LILAC)
            self.options(175, "asr_mode", [("local", "本地识别"), ("http", "远程接口")])
            if self.vars["asr_mode"].get() == "http":
                field(
                    226, "远程识别密钥（可选）" if not self.preview else "预览请勿填写真实密钥", "asr_api_key"
                )
            elif self.wake_supported():
                self.text(20, 232, "唤醒词「你好，奶龙」", WHITE, 13)
                self.options(217, "wake_word", [("1", "开启"), ("0", "关闭")], 181, 169)
                self.text(20, 262, "开启后悬浮球会用麦克风本地待机，唤醒后可连续说。", MUTED, 12)
            else:
                self.text(20, 236, "实时语音协议不支持本地唤醒词。", MUTED, 13)
            self.text(20, 299, "控制目标", WHITE, 13)
            self.options(284, "device_target", [("windows", "Windows"), ("android", "安卓 ADB")], 126, 224)
            self.text(20, 345, "虚拟光标", WHITE, 13)
            self.options(330, "virtual_cursor", [("1", "开启"), ("0", "关闭")], 126, 224)
        else:
            self.text(20, 169, "完成提示音", WHITE, 13)
            self.options(154, "sound", [("1", "开启"), ("0", "关闭")], 126, 224)
            if self.preview:
                self.text(20, 220, "离线预览不会操作电脑或保存密钥。", MUTED, 13)
                self.text(20, 247, "发送「失败」可查看失败提示。", MUTED, 13)
            else:
                self.text(20, 206, "定时检查更新", WHITE, 13)
                self.options(191, "auto_update_check", [("1", "开启"), ("0", "关闭")], 150, 200)
                status = self.update_status if self.new_version else f"v{self.version}  {self.update_status}"
                self.text(20, 244, status, MUTED, 12, limit=208)
                if self.new_version:
                    title = "安装并重启" if self.install_update else "打开下载目录"
                    if self.checking:
                        self.text(291, 244, self.new_version, AQUA, 13, True, "center")
                    else:
                        self.button(232, 229, 118, 30, title if self.downloaded else ("下载并重启" if self.install_update else "下载更新"),
                                    self.start_update, BG, AQUA)
                else:
                    self.button(232, 229, 118, 30, "检查更新", self.check_updates, AQUA)
                self.button(18, 273, 158, 34, "打开网页控制台", self.mirror, LILAC)
                if self.restart:
                    self.button(186, 273, 164, 34, "以管理员身份重启", self.restart, LILAC)
            self.button(18, 319, 332, 38, "退出预览" if self.preview else "退出 Windive", self.close, RED)
        self.text(
            19,
            394,
            self.tip or ("离线预览，不写入配置" if self.preview else "修改后请保存"),
            MUTED,
            12,
            limit=200,
        )
        self.button(227, 377, 123, 34, "保存并应用", self.save, BG, AQUA)

    def back(self):
        self.selected = None
        self.draw()

    def show_turn(self, turn):
        self.selected = turn
        self.draw()

    def reuse(self):
        prompt = self.selected.prompt
        self.layout("对话")
        self.entry.delete(0, "end")
        self.entry.insert(0, prompt)

    def fill_body(self):
        b = self.body
        b.configure(state="normal")
        b.delete("1.0", "end")

        def line(msg, *tags):
            b.insert("end", msg + "\n", tags)

        if self.tab == "任务":
            data = self.plan
            steps = data.get("steps", [])
            count = data.get("completed", 0)
            if self.shelf_note:
                line(self.shelf_note, "ai", "space")
            if self.chat.active and data:
                line(data.get("status", "正在执行") + (f"   {count} / {len(steps)}" if steps else ""), "ai", "gap")
                if count < len(steps):
                    line("▶ " + steps[count], "ai", "space")
            if not data.get("code"):
                for title, rows in (("排队中", self.queued_tasks), ("待恢复 · 保留 7 天", self.saved_tasks)):
                    if not rows:
                        continue
                    line(title, "heading", "space")
                    if rows is self.saved_tasks and self.clear_token:
                        if self.clear_timer is not None:
                            line("正在清除…", "detail")
                        else:
                            line(f"一键清除待恢复任务（{len(rows)}）", "ai", "clear_saved")
                            b.tag_bind("clear_saved", "<Button-1>",
                                       lambda e, token=self.clear_token: self.clear_saved_tasks(token))
                    for i, row in enumerate(rows, 1):
                        key = row["id"]
                        line(f"{i}. {row['goal'][:100]}", "usertext", "space")
                        if row.get("update"):
                            line("补充 · " + row["update"][:80], "detail")
                        if rows is self.saved_tasks:
                            line(f"{row['completed']}/{row['total']}  {row['reason']}", "detail")
                            if row["inflight"]:
                                line("请先核对上次操作 · " + row["inflight"], "detail")
                            if not self.chat.active:
                                label = "已核对，确认恢复" if self.confirm_resume == key else "继续执行"
                                b.insert("end", label + "     ", ("ai", "resume"+key))
                                b.tag_bind("resume"+key, "<Button-1>", lambda e,k=key: self.manage_task(k))
                        line("移除", "detail", "remove"+key)
                        b.tag_bind("remove"+key, "<Button-1>", lambda e,k=key: self.manage_task(k, True))
            if not self.chat.active and data:
                line(data.get("status", "") + (f"   {count} / {len(steps)}" if steps else ""), "ai", "gap")
            if data.get("code"):
                line(data["permission"], "heading", "space")
                line("仅授权本次调用，60 秒未确认将停止。", "detail", "gap")
            if data:
                line(data["goal"], "heading", "space")
                for change in data.get("updates", []):
                    line("补充 · " + change, "usertext", "space")
                for i, step in enumerate(steps):
                    mark = "✓" if i < count else ("▶" if i == count else "○")
                    line(f"{mark}  {step}", "ai" if i == count else "detail", "space")
            else:
                line("请在对话中描述多个步骤，或用“规划”开头。", "detail")
            b.yview_moveto(0)
        elif self.tab == "历史" and not self.selected:
            if not self.chat.turns:
                line("暂无历史记录", "heading", "space")
                line("提交第一条指令后，可以在这里回看。", "detail")
            for i, t in enumerate(reversed(self.chat.turns)):
                tag = f"turn{i}"
                line(f"{t.stamp}    {t.result or '执行中'}", "time", tag)
                line(" ".join(t.prompt.split())[:60] + "   ›", "heading", tag, "space")
                b.tag_bind(tag, "<Button-1>", lambda e, turn=t: self.show_turn(turn))
                b.tag_bind(tag, "<Enter>", lambda e: b.configure(cursor="hand2"))
                b.tag_bind(tag, "<Leave>", lambda e: b.configure(cursor="arrow"))
            b.yview_moveto(0)
        else:
            if not self.chat.turns and not self.chat.notice:
                line("今天想做什么？", "heading", "space")
                line("输入中文指令，按 Enter 发送。", "detail", "gap")
                if self.preview:
                    line("试试「整理今天的待办」", "ai", "space")
                    line("仅演示交互，不会操作你的电脑。", "detail")
            for t in [self.selected] if self.selected else self.visible_turns()[-8:]:
                line(f"你   {t.stamp}", "user", "gap")
                line(t.prompt, "usertext", "space")
                if t.actions:
                    line(" → ".join(t.actions[-4:]), "detail", "gap")
                line(
                    "Windive   " + (t.result or self.chat.phase),
                    "failed" if t.result == "未完成" else "ai",
                    "gap",
                )
                for reply in t.replies:
                    line(reply, "space")
                if t.result and (not t.replies or t.result != "已完成"):
                    line(t.latest, "space")
                if t.detail:
                    line(t.detail, "detail", "space")
            if self.chat.notice and not self.selected:
                line(self.chat.notice, "ai", "space")
            b.yview_moveto(0 if self.selected else 1)
        b.configure(state="disabled")


class Preview:
    """Scripted UI events only. No backend, credentials, screen or input devices."""

    def __init__(self, root, *, web_panel=False):
        self.root = root
        self.pending = []
        self.view = Companion(root, send=self.submit, stop=self.stop, close=root.destroy, preview=True,
                              web_panel=web_panel, save_reasoning=lambda _: True)

    def submit(self, text):
        failed = text in ("失败", "没听清", "错误")
        self.view.receive("action", "分析指令")
        if self.view.native:
            self.pending = [
                self.root.after(350, lambda: self.animate("move", 1, (.25, .30))),
                self.root.after(750, lambda: self.animate("double_click", 2, (.25, .30))),
                self.root.after(1200, lambda: self.animate("type", 3)),
                self.root.after(2350, lambda: self.animate("drag", 4, (.25, .30), (.65, .65))),
                self.root.after(3100, lambda: self.complete(failed)),
            ]
            return
        self.pending = [
            self.root.after(1150, lambda: self.view.receive("action", "整理内容")),
            self.root.after(2550, lambda: self.complete(failed)),
        ]

    def animate(self, verb, ident, point=None, end=None):
        if not self.view.chat.active:
            return
        event = {"id": ident, "verb": verb, "count": 12}
        if point:
            event["point"] = (self.view.sw * point[0], self.view.sh * point[1])
        if end:
            event["end"] = (self.view.sw * end[0], self.view.sh * end[1])
        self.view.receive("action", verb)
        self.view.receive("pet_action", event)
        self.view.receive("pet_action_end", {"id": ident, "ok": True})

    def complete(self, failed):
        self.pending.clear()
        if not failed:
            text = self.view.chat.active.prompt
            if "待办" in text:
                reply = "建议先处理今天到期的事项。"
            else:
                reply = "收到，已完成演示。"
            self.view.receive("say", reply)
        self.view.receive("task.outcome", {"task_id": "", "outcome": "error" if failed else "completed"})

    def stop(self):
        for handle in self.pending:
            self.root.after_cancel(handle)
        self.pending.clear()
        self.view.receive("task.outcome", {"task_id": "", "outcome": "cancelled"})


def preview_root():
    import tkinter as tk

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    root.title("Windive Preview")
    return root


if __name__ == "__main__":
    window = preview_root()
    demo = Preview(window, web_panel=True)
    if "--panel" in sys.argv:
        demo.view.open_panel()
    window.mainloop()
