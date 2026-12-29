"""A clickable permission surface independent of the click-through pet and menu."""
import ctypes
import sys
import time
import tkinter as tk


class PermissionBubble:
    def __init__(self, view):
        self.view = view
        self.ticket = (view.plan["task_id"], view.plan["code"])
        self.until = time.monotonic() + 60
        self.timer = None
        self.win = w = tk.Toplevel(view.root)
        w.withdraw()
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        w.title("Windive · 单次授权")
        w.configure(bg="#ff7d83")
        p = view.p
        body = tk.Frame(w, bg="#451f2a", padx=p(14), pady=p(12))
        body.pack(fill="both", expand=True, padx=1, pady=1)
        font = ("Microsoft YaHei UI", -p(13))
        strong = (*font, "bold")
        self.title = tk.Label(body, bg=body["bg"], fg="#ffabb0", anchor="w", font=strong)
        self.title.pack(fill="x")
        pane = tk.Frame(body, bg=body["bg"])
        pane.pack(fill="both", expand=True, pady=p(6))
        detail = tk.Text(pane, bg=body["bg"], fg="#fff6f6", wrap="char", relief="flat",
                         highlightthickness=0, width=1, height=4, font=font, takefocus=False)
        detail.insert("1.0", view.plan.get("permission") or "请核对当前操作")
        detail.configure(state="disabled")
        bar = tk.Scrollbar(pane, command=detail.yview, width=p(10))
        detail.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        detail.pack(side="left", fill="both", expand=True)
        self.hint = tk.Label(body, bg=body["bg"], fg="#ffc8ce", anchor="w", font=font)
        self.hint.pack(fill="x")
        row = tk.Frame(body, bg=body["bg"])
        row.pack(fill="x", pady=(p(10), 0))
        for value, text, bg in ((False, "拒绝", "#783946"), (True, "仅允许本次", "#c32641")):
            tk.Button(row, text=text, fg="white", activeforeground="white", bg=bg,
                      activebackground="#a3273c", relief="flat", font=strong, takefocus=False,
                      command=lambda result=value: self.answer(result)).pack(
                          side="left", expand=True, fill="both", padx=p(3), ipady=p(3))
        w.bind("<Escape>", lambda _: self.answer(False))
        w.update_idletasks()
        if sys.platform == "win32":
            # The desktop target must keep keyboard focus during consent.
            user = ctypes.windll.user32
            hwnd = user.GetParent(w.winfo_id())
            user.SetWindowLongW(hwnd, -20, user.GetWindowLongW(hwnd, -20) | 0x08000080)
        self.tick()
        w.deiconify()
        w.lift()
        if sys.platform == "win32":
            # Keep the code out of screen observations sent to the action model.
            user.SetWindowDisplayAffinity(hwnd, 0x11)
            # Windows 11 rounds tool windows. Older desktops retain the border.
            try:
                rounded = ctypes.c_int(2)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    hwnd, 33, ctypes.byref(rounded), ctypes.sizeof(rounded))
            except OSError:
                pass

    def current(self):
        plan = self.view.plan
        return (plan.get("task_id"), plan.get("code")) == self.ticket

    def answer(self, allow):
        if self.current() and time.monotonic() < self.until:
            self.view.reply_permission(allow)

    def tick(self):
        remaining = self.until - time.monotonic()
        if remaining <= 0 or not self.current():
            self.close()
            return
        self.title.config(text=f"需要你确认    ·    仅限本次    {int(remaining)+1} 秒")
        view, p = self.view, self.view.p
        self.hint.config(text="说「授权 " + " ".join(self.ticket[1]) + "」或「拒绝」" if view.live else "点击选择，或开启语音后说出授权码")
        x, y = view.anchor
        rect = view.native.rect if view.native else None
        if not rect:
            host = view.wave.win if view.live else view.root
            if host.winfo_ismapped():
                x, y = host.winfo_rootx() + host.winfo_width(), host.winfo_rooty() + host.winfo_height()
            rect = (x-p(54), y-p(54), x, y)
        area = (0, 0, view.sw, view.sh)
        if sys.platform == "win32":
            if __package__:
                from .pet_bubbles import monitor_area
            else:
                from pet_bubbles import monitor_area
            try:
                area = monitor_area(tuple(rect))
            except OSError:
                pass
        left, top, right, bottom = area
        width, height = min(p(365), right-left), min(p(236), bottom-top)
        x = max(left, min((rect[0]+rect[2]-width)//2, right-width))
        y = rect[1]-height-p(10)
        if y < top:
            y = min(rect[3]+p(10), bottom-height)
        self.win.geometry(f"{width}x{height}+{int(x)}+{int(y)}")
        self.timer = self.win.after(250, self.tick)

    def close(self):
        if self.timer:
            self.win.after_cancel(self.timer)
            self.timer = None
        if self.win.winfo_exists():
            self.win.destroy()
