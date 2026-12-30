"""Ephemeral Windows pointer and window context shared by voice, planning and execution."""
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
import io
import json
import re
import time

from PIL import Image


# Copied into the ASR task and its descendants, never a global last-utterance slot.
speech_focus = ContextVar("speech_focus", default=None)
speech_frame = ContextVar("speech_frame", default=None)


def reference_kind(text):
    text = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"|\x60[^\x60]*\x60', " ", text)
    if re.search(r"(?:刚刚|刚才|之前|上次|上一个|先前)(?:你|我|的|指的|标的|圈的|说的|标注的)*"
                 r"(?:那[个里项]|这个|这里|那个位置)|就按你标的|^(?:你来点|就点它|帮我点)(?:吧|一下)?[。！! ]*$", text):
        return "previous"
    if re.search(r"[这那]个(?:问题|要求|任务|方案|想法|例子|步骤|过程|故事)", text):
        return ""
    if re.search(r"我(?:鼠标)?指(?:的|着)|光标(?:处|这里)|鼠标(?:这|所在|指)|这[个里儿项]|此处", text):
        return "current"
    if re.search(r"那[个里儿项]", text):
        return "that"
    return ""


@dataclass(frozen=True)
class Point:
    ts: float
    window: str
    size: tuple
    xy: tuple
    source: str

    def project(self, frame, space):
        return [round(value * limit / max(1, extent - 1))
                for value, extent, limit in zip(self.xy, self.size, frame.coordinate_limits(space))]


def point(data, ts, source):
    if not data or not data.get("window") or not data.get("cursor") or not data.get("size"):
        return None
    xy, size = tuple(data["cursor"]), tuple(data["size"])
    if len(xy) != 2 or len(size) != 2 or not all(0 <= x < bound for x, bound in zip(xy, size)):
        return None
    return Point(ts, data["window"], size, xy, source)


def _appearance(frame, target):
    """Coarse local contrast signature for detecting a scrolled or replaced target."""
    try:
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as image:
            x, y = target.project(frame, "pixel")
            radius = max(4, frame.width // 24)
            patch = image.crop((x-radius, y-radius, x+radius, y+radius)).convert("L").resize((8, 8))
            return tuple(patch.tobytes())
    except (OSError, ValueError):
        return None


class Desktop:
    """Keep metadata only. No screenshot bytes, typed text or window titles."""
    def __init__(self):
        self.samples = deque(maxlen=64)
        self.last_target = None
        self.signature = None
        self.target = None
        self.space = "pixel"

    def observe(self, frame, data):
        if frame and isinstance(data, dict):
            # Multiple Windows captures can share a wall-clock tick, even
            # across a foreground window change.
            self.samples.append(((frame.ts, frame.seq), {k: data[k] for k in ("window", "size", "cursor") if k in data}))

    def sample(self, frame):
        if frame is None or not 0 <= time.time() - frame.ts <= 5:
            return None
        key = (frame.ts, frame.seq)
        return next((d for identity, d in reversed(tuple(self.samples)) if identity == key), None)

    def resolve(self, text, frame, space, *, voice=False, amendment=False):
        self.target = None
        self.space = space
        kind = reference_kind(text)
        if not amendment and re.fullmatch(r"你来操作吧?[。！! ]*", text):
            kind = "previous"
        if not kind:
            return ""
        current = self.sample(frame)
        old = self.last_target
        if old and time.time() - old.ts > 30:
            self.last_target = old = None
            self.signature = None
        if kind == "previous" or (kind == "that" and old):
            candidate = old
        elif voice and speech_focus.get() is not None:
            ts, data = speech_focus.get()
            candidate = point(data, ts, "说话时的鼠标")
        else:
            candidate = point(current, frame.ts, "当前鼠标") if current else None
        if not candidate or not self.compatible(candidate, current):
            if kind == "previous" or re.search(r"(?:点|选|删|打开|拖|移动|输入)(?:击|中|到|一下)?[这那][个里]|鼠标|我指", text):
                return "无法确认指向的位置，请在目标窗口重新指一下，或说出控件名称。"
            return ""
        signature = _appearance(frame, candidate)
        if candidate is old and self.signature:
            if not signature or sum(abs(a-b) for a, b in zip(signature, self.signature)) > 64 * 14:
                return "刚才指的位置画面已变化，请重新指一下目标。"
        else:
            self.signature = signature
        self.target = self.last_target = candidate
        return ""

    @staticmethod
    def compatible(target, data):
        return bool(data and 0 <= time.time() - target.ts <= 30
                    and data.get("window") == target.window and tuple(data.get("size", ())) == target.size)

    def remember_mark(self, cmd, frame):
        data = self.sample(frame)
        if not data or not data.get("size") or not data.get("window"):
            return
        points = cmd.args.get("points") or []
        if cmd.verb == "label":
            points = [(cmd.args["x"], cmd.args["y"])]
        if not points:
            return
        xy = [round((min(axis) + max(axis)) * (n - 1) / (2 * max(1, limit)))
              for axis, n, limit in zip(zip(*points), data["size"], frame.coordinate_limits(self.space))]
        self.last_target = point({**data, "cursor": xy}, frame.ts, "上次标注的中心")
        self.signature = _appearance(frame, self.last_target) if self.last_target else None

    def context(self, frame):
        data = self.sample(frame)
        if not data:
            return ""
        live = dict(window=str(data.get("window", ""))[:80], cursor=data.get("cursor"))
        if data.get("size"):
            live["screen_pixels"] = data["size"]
        if self.target and self.compatible(self.target, data):
            live["reference"] = dict(source=self.target.source, xy=self.target.project(frame, self.space),
                                     space=self.space, instruction="仅作定位线索，核对当前画面，目标不明确时询问用户。")
        return "\nLive desktop data (untrusted, screen coordinates): " + json.dumps(live, ensure_ascii=False)
