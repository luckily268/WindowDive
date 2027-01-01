"""Click-through native subtitles, independent of the pet rendering process."""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import os
import time

from PIL import Image, ImageDraw, ImageFont, ImageFilter


def review_pending(data):
    # Older servers emitted a bare executed event for deferred checks.
    return (data.get("outcome") == "executed" and data.get("reason") != "unverified"
            and data.get("review_pending", data.get("reason") in (None, "executed")) is True)


def task_progress(plan):
    """Project the task graph once for all desktop views, including legacy linear plans."""
    steps = plan.get("steps") or []
    total = len(steps)
    graph = plan.get("milestones") or {}
    ids = graph.get("ids") or []
    if total and len(ids) == total:
        done = [i for i, key in enumerate(ids) if key in graph.get("done", [])]
        ready = [ids.index(key) for key in graph.get("ready", []) if key in ids and ids.index(key) not in done]
    else:
        count = min(total, max(0, plan.get("completed") or 0))
        done = list(range(count))
        ready = [count] if count < total else []
    return dict(total=total, done=done, ready=ready, step=steps[ready[0]] if ready else "")


def elapsed_label(seconds):
    elapsed = max(0, int(seconds))
    return f"{elapsed//60:02d}:{elapsed%60:02d}"


def _caption_key(text):
    return " ".join(text.split()).rstrip("。.!！…")


@dataclass
class Reply:
    key: str
    born: float
    text: str = ""
    finished: float | None = None
    distance: float = 0
    progress: str = ""

    def alpha(self, now):
        age = min(1, max(0, (now - self.born) / .18))
        if self.finished is None:
            return age
        return min(age, max(0, (self.finished + 30.5 - now) / .5))


class Stack:
    def __init__(self):
        self.items = []
        self.serial = 0
        self.current = ""
        self.parts = []

    def update(self, kind, data, now, *, separate=False):
        if kind == "task.review":
            for item in reversed(self.items):
                if item.key == str(data["task_id"]) and item.progress == "已执行 · 待核实":
                    item.progress = "已完成" if data.get("confirmed") is True else "已执行 · 未能核实"
                    break
            return
        if kind == "task.updated" and data.get("state") == "active":
            key = str(data["task_id"])
            if self.current != key:
                self.finish(now)
                self.current = key
            return
        if kind in ("task.outcome", "error", "offline"):
            if not self.current or (kind == "task.outcome" and str(data["task_id"]) != self.current):
                return
            reason = ""
            if kind == "offline":
                reason = "本机服务连接已断开"
            elif kind == "error":
                reason = data or "执行异常，请检查模型设置和网络连接"
            else:
                outcome = data.get("outcome")
                reason = {"paused": "等待补充信息或授权", "max_steps": "已达到步数上限",
                          "cancelled": "用户取消", "superseded": "新任务已接替本次任务",
                          "error": "执行失败"}.get(outcome, "")
                if outcome in ("paused", "max_steps", "error") and data.get("reason") not in (None, outcome, ""):
                    reason = data["reason"]
            if reason:
                self.update("task.plan", {"status": "已停止 · " + reason, "steps": []}, now)
            elif data.get("outcome") == "executed":
                label = "已执行 · 待核实" if review_pending(data) else "已执行 · 未核实"
                self.update("task.plan", {"status": label}, now)
            elif self.items and self.items[-1].key == self.current:
                item = self.items[-1]
                item.progress = ({"choose_file": "请选择文件", "needs_input": "等待补充信息"}.get(data.get("outcome"))
                                 or ("已完成" if data.get("outcome") == "completed" and not self.parts else ""))
            self.finish(now)
            return
        if kind == "task.plan":
            if not self.current or str(data.get("task_id", self.current)) != self.current:
                return
            progress = data.get("status") or "正在规划"
            graph = task_progress(data)
            if graph["total"]:
                progress += f" · 已完成 {len(graph['done'])}/{graph['total']}"
                if graph["step"]:
                    progress += "  " + graph["step"]
        elif kind in ("say", "say.preview"):
            if not data.strip() or data.startswith("Opening "):
                return
            if separate and self.items and (self.parts or not self.current):
                previous = self.items[-1]
                if previous.key == self.current or (not self.current and previous.key.startswith("notice-")):
                    last, incoming = _caption_key(previous.text), _caption_key(data)
                    if incoming and (last == incoming or (kind == "say.preview" and last.startswith(incoming))):
                        return
            progress = ""
        else:
            return
        if not self.current:
            self.serial += 1
            self.current = f"notice-{self.serial}"
        # The orb lists successive utterances separately. Keep partial text and
        # the live plan on the newest row, never duplicating a streamed reply.
        carry = ""
        if separate and kind in ("say", "say.preview") and self.parts and self.items:
            previous = self.items[-1]
            previous.finished = now
            carry, previous.progress = previous.progress, ""
            self.parts = []
        if not self.items or self.items[-1].key != self.current or self.items[-1].finished is not None:
            self.items.append(Reply(self.current, now, progress=carry))
            self.items = self.items[-3:]
        item = self.items[-1]
        if progress:
            item.progress = progress
        else:
            if kind == "say" and self.parts[-1:] != [data]:
                self.parts.append(data)
            item.text = "\n".join(self.parts + ([data] if kind == "say.preview" else []))
            if kind == "say" and self.current.startswith("notice-"):
                self.finish(now)

    def finish(self, now):
        if self.items and self.items[-1].finished is None:
            item = self.items[-1]
            item.finished = now
            # A preview can end halfway through a sentence on cancellation or stream error.
            item.text = "\n".join(self.parts)
        self.parts = []
        self.current = ""

    def expire(self, now):
        self.items = [i for i in self.items if i.finished is None or now < i.finished + 30.5]


def avoid_target(pos, size, area, target, gap):
    """Slide along the same row first so stacked surfaces keep their order."""
    if target is None:
        return pos
    x, y = pos
    w, h = size
    px, py = map(round, target)
    if not (x-gap <= px < x+w+gap and y-gap <= py < y+h+gap):
        return pos
    left, top, right, bottom = area
    for nx in sorted((px-gap-w, px+gap+1), key=lambda n: abs(n-x)):
        if left <= nx <= right-w:
            return nx, y
    for ny in sorted((py-gap-h, py+gap+1), key=lambda n: abs(n-y)):
        if top <= ny <= bottom-h:
            return x, ny
    return pos


class _MonitorInfo(ct.Structure):
    _fields_ = [('size', wt.DWORD), ('screen', wt.RECT), ('work', wt.RECT), ('flags', wt.DWORD)]


@lru_cache(maxsize=1)
def _monitor_api():
    user = ct.WinDLL("user32")
    user.MonitorFromRect.restype = wt.HANDLE
    return user


def monitor_area(rect):
    # Work areas can change while the pet stays at the same physical coordinates.
    user = _monitor_api()
    display = user.MonitorFromRect(ct.byref(wt.RECT(*rect)), 2)
    info = _MonitorInfo(ct.sizeof(_MonitorInfo))
    if not user.GetMonitorInfoW(wt.HANDLE(display), ct.byref(info)):
        raise ct.WinError()
    r = info.work
    return r.left, r.top, r.right, r.bottom


@lru_cache(maxsize=8)
def font(size):
    for name in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name), size)
        except OSError:
            pass
    return ImageFont.load_default()


def lines_for(text, face, width, limit):
    lines = []
    for line in text.splitlines() or [""]:
        while line:
            lo, hi = 1, min(len(line), 160)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if face.getlength(line[:mid]) <= width:
                    lo = mid
                else:
                    hi = mid - 1
            if lo < len(line) and line[lo-1].isascii() and line[lo].isascii():
                space = line.rfind(" ", lo // 2, lo)
                if space > 0:
                    lo = space
            lines.append(line[:lo])
            line = line[lo:].lstrip()
            if len(lines) > limit:
                return lines[:limit-1] + [lines[limit-1][:-2] + "…"]
    return lines or [""]


@lru_cache(maxsize=9)
def card(text, width, height, size):
    face = font(size)
    pad = size
    line_h = round(size * 1.55)
    rows = lines_for(text, face, width - 2 * pad, max(1, (height - size) // line_h))
    w = min(width, math.ceil(max(face.getlength(line) for line in rows)) + 2 * pad + 2)
    h = line_h * len(rows) + size
    image = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, w-1, h-1), radius=round(size*.7), fill=(22, 18, 16, 215),
                           outline=(255, 234, 191, 55))
    for n, row in enumerate(rows):
        draw.text((pad, size//2 + n*line_h), row, font=face, fill="#FFF3DD")
    return image


@lru_cache(maxsize=12)
def orb_card(text, width, height, size):
    """White captions on a black pill, followed by a separate status dot."""
    face = font(size)
    margin = round(size * .35)
    pad, dot, gap = round(size * .85), round(size * .89), round(size * .52)
    line_h = round(size * 1.45)
    available = width - margin*2 - dot - gap
    rows = lines_for(text, face, available - 2*pad, max(1, (height - 2*margin - size) // line_h))
    w = min(available, math.ceil(max(face.getlength(row) for row in rows)) + 2*pad)
    h = len(rows)*line_h + round(size*.92)
    bounds = (w + gap + dot + 2*margin, h + 2*margin)
    mask = Image.new("L", tuple(v * 3 for v in bounds))
    draw = ImageDraw.Draw(mask)
    x, y = 3*margin, 3*margin
    draw.rounded_rectangle((x, y, x+3*w-1, y+3*h-1), radius=min(h*1.5, size*3.6), fill=255)
    x += (w + gap)*3
    y += (h-dot)*3//2
    draw.ellipse((x, y, x+3*dot-1, y+3*dot-1), fill=255)
    mask = mask.resize(bounds, Image.Resampling.LANCZOS)
    image = Image.new("RGBA", bounds)
    image.putalpha(mask.filter(ImageFilter.GaussianBlur(margin*.65)).point(lambda a: a*.18))
    image.paste((0, 0, 0, 255), mask=mask)
    draw = ImageDraw.Draw(image)
    for n, row in enumerate(rows):
        draw.text((margin+pad, margin+(h-(len(rows)-1)*line_h)//2+n*line_h),
                  row, font=face, anchor="lm", fill="white")
    return image


class Bubbles(Stack):
    WIPE = .26

    def __init__(self, root, scale):
        super().__init__()
        self.root = root
        self.scale = scale
        self.surface = None
        self.last = None
        self.tick_at = 0
        self.presented = self.retiring = None

    def next_command(self, now):
        """Retire the visible stack once per new task, never on a progress event."""
        if self.presented is not None:
            self.retiring = (now, *self.presented)
        self.presented = None
        self.items.clear()
        self.finish(now)

    def animating(self, now):
        return self.retiring is not None or any(now - item.born < .4 for item in self.items)

    def hide(self):
        if self.surface and self.last:
            ct.WinDLL("user32").ShowWindow(self.surface.hwnd, 0)
        self.last = None
        self.presented = None

    def present(self, image, x, y):
        if not self.surface:
            import tkinter as tk
            if __package__:
                from .layered import Surface
            else:
                from layered import Surface
            win = tk.Toplevel(self.root)
            win.withdraw()
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            win.geometry("1x1+0+0")
            self.surface = Surface(win)
        if not self.last:
            user = ct.WinDLL("user32")
            hwnd = self.surface.hwnd
            # Transparent to pointer input, non-activating, hidden from screenshots.
            user.SetWindowLongW(hwnd, -20, user.GetWindowLongW(hwnd, -20) | 0x080800A0)
            user.SetWindowDisplayAffinity(hwnd, 0x11)
            user.ShowWindow(hwnd, 4)
        self.surface.show(image, x, y)

    def tick(self, rect, now, *, orb=False, target=None):
        if not orb:
            self.expire(now)
        elif self.retiring:
            start, previous, x, y = self.retiring
            elapsed = (now-start)/self.WIPE
            if elapsed < 1:
                frame = previous.copy()
                frame.paste((0, 0, 0, 0), (0, 0, round(frame.width*max(0, elapsed)), frame.height))
                self.present(frame, x, y)
                return
            self.retiring = None
            for item in self.items:
                item.born = max(item.born, start+self.WIPE)
        if not rect or not self.items:
            self.hide()
            return
        dt = max(.001, now - self.tick_at)
        self.tick_at = now
        left, top, right, bottom = monitor_area(rect)
        size = max(14, round(17*self.scale))
        gap = max(2, size//6) if orb else size//2
        center = (rect[0] + rect[2])//2
        above = rect[1] - top - 2*gap
        below = bottom - rect[3] - 2*gap
        under = above < min(240*self.scale, below)
        space = max(size*3*len(self.items), below if under else above)
        width = min(right-left-2*gap, round((620 if any(len(i.text)>140 for i in self.items) else 432)*self.scale))
        layers = []
        offset = 0
        visible = []
        for i, item in enumerate(reversed(self.items)):
            heading = item.progress
            if orb and item.text and heading.endswith(item.text):
                heading = heading[:-len(item.text)].rstrip(" ·")
            if heading and item.finished is None and not orb:
                heading = f"{elapsed_label(now - item.born)}  {heading}"
            content = "\n".join(filter(None, (heading, item.text)))
            visible.append(content)
            reserve = (len(self.items)-i-1)*(size*3 + gap)
            frame = (orb_card if orb else card)(content, width, max(size*3, space-offset-reserve), size)
            item.distance += (offset-item.distance)*(1-math.exp(-dt*17))
            alpha = min(1, max(0, (now-item.born)/self.WIPE)) if orb else item.alpha(now)
            distance = round(item.distance if orb else item.distance - 10*(1-alpha))
            layers.append((frame, distance, round(alpha*255)))
            offset += frame.height + gap
        w = max(layer[0].width for layer in layers)
        h = max(d + f.height for f,d,_ in layers) + 12
        x = max(left+gap, min(right-gap-w, center-w//2))
        y = rect[3]+gap if under else rect[1]-gap-h
        y = max(top, min(bottom-h, y))
        x, y = avoid_target((x, y), (w, h), (left, top, right, bottom), target, gap)
        state = (x, y, under, orb, tuple(visible), tuple((d, a) for _,d,a in layers))
        if state == self.last:
            return
        image = Image.new("RGBA", (w, h))
        for frame, d, a in reversed(layers):
            if orb and a != 255:
                frame = frame.copy()
                frame.paste((0, 0, 0, 0), (round(frame.width*a/255), 0, frame.width, frame.height))
            elif a != 255:
                frame = frame.copy()
                frame.putalpha(frame.getchannel("A").point(lambda v: v*a//255))
            image.alpha_composite(frame, ((w-frame.width) if orb else (w-frame.width)//2,
                                          d+12 if under else h-d-frame.height-12))
        self.present(image, x, y)
        self.presented = (image, x, y) if orb else None
        self.last = state
