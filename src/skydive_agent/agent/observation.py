"""Cheap Windows progress hints. These signals never authorize or prove an effect."""
import io
import re

from PIL import Image, ImageChops


def single_scroll(goal):
    return bool(re.fullmatch(r"(?:请|帮我|把页面|页面|往|向)*(?:上|下)(?:滚动|滚|滑动|滑)"
                             r"(?:一下|一点点?|一页|半页)?[。！! ]*", goal.strip()))


def edit_shortcut(command, goal):
    if command.verb != "hotkey":
        return False
    keys = command.args.get("keys")
    if keys in (["ctrl", "a"], ["ctrl", "l"]):
        return True
    return keys == ["ctrl", "end"] and bool(re.search(r"追加|末尾|文末|\bappend\b", goal, re.I))


def target_changed(before, after, command, space, *, on_decode_error=False):
    if not before or not after or after.ts <= before.ts or before.jpeg_bytes == after.jpeg_bytes:
        return False
    if (before.width, before.height) != (after.width, after.height):
        return False  # Display/scale changes require a new target.

    def thumbnail(frame):
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as image:
            image.draft("L", (192, 108))
            return image.convert("L").resize((192, 108), Image.Resampling.BILINEAR)

    try:
        diff = ImageChops.difference(thumbnail(before), thumbnail(after))
    except (ValueError, OSError, Image.DecompressionBombError):
        # Synthetic executors can supply opaque frame IDs instead of encoded pixels.
        return on_decode_error
    args = command.args
    points = [(args[k], args[v]) for k, v in (("x", "y"), ("x1", "y1"), ("x2", "y2"))
              if k in args and v in args]
    for x, y in points:
        w, h = (1000, 1000) if space == "normalized" else (after.width, after.height)
        cx, cy = round(x * 192 / max(1, w)), round(y * 108 / max(1, h))
        if not 0 <= cx <= 192 or not 0 <= cy <= 108:
            return False
        # A small notification elsewhere is irrelevant. A page transition may
        # change the viewport but leave the original button in the same place.
        region = diff.crop((cx-19, cy-12, cx+20, cy+13))
        if sum(region.histogram()[18:]) >= 10:
            return True
    central = diff.crop((10, 6, 182, 98))
    return sum(central.histogram()[18:]) >= (1000 if points else 12)


SUBMISSION = "可能发送消息或提交内容"


def commit_risk(command, request, composed, *, submit=False):
    """Identify common irreversible dispatches without asking on ordinary navigation."""
    from .routing import _DESTRUCTIVE, _FINANCIAL, _SUBMIT, effect_request
    keys = {str(k).lower() for k in command.args.get("keys", [])}
    if keys & {"delete", "del"} and not composed:
        return "删除选中项目"
    if keys & {"ctrl", "control"}:
        if "s" in keys:
            return "写入或覆盖文件"
        if "enter" in keys:
            return "快捷键可能直接发送或提交"
    enter = bool(keys & {"enter", "return", "numpadenter", "send"})
    click = command.verb in ("click", "double_click")
    multiline = command.verb == "type" and any(c in command.args["text"] for c in "\r\n")
    if not (enter or click or multiline):
        return ""
    intent = "\n".join(effect_request(line) for line in request.splitlines())
    if _FINANCIAL.search(intent):
        return "可能产生交易"
    if _DESTRUCTIVE.search(intent):
        return "可能删除或覆盖内容"
    if (submit or _SUBMIT.search(intent)) and (
            enter or multiline or composed or re.search(r"点击|按钮|确认发送|直接发送|发出|发到|\bclick\b", intent, re.I)):
        return SUBMISSION
    return ""


def draft_blocked(command, composed):
    """A user restriction survives another model turn, waits and corrections."""
    if command.verb in ("hotkey", "press"):
        keys = {k.lower() for k in command.args.get("keys", [])}
        if keys.intersection({"enter", "return", "numpadenter", "send"}):
            return True
    if command.verb == "type" and any(c in command.args["text"] for c in "\r\n\t"):
        return True
    return bool(composed and command.verb in
                ("click", "double_click", "right_click", "drag", "press", "hotkey")
                and command.args.get("keys") != ["ctrl", "a"])
