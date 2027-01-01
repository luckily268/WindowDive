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


def voice_point_stamp(focus, allowed):
    """Transient equality check only. Never retain or upload the native crop."""
    from hashlib import blake2s
    from ..actions import windows_executor as win
    from ..context.desktop import control_at, same_view, point
    from ..context.layers import desktop_snapshot

    try:
        ts, data = focus
        target = point(data, ts, 'voice')
        if not target or not allowed() or not same_view(data, desktop_snapshot()):
            return None
        ox, oy, w, h = win.get_windows_primary_bounds()
        if target.size != (w, h):
            return None
        x, y = target.xy
        left, top = max(0, x-48), max(0, y-48)
        width, height = min(w, x+49)-left, min(h, y+49)-top
        if not allowed():
            return None
        with win.capture_windows_image((ox+left, oy+top, width, height)) as tile:
            if tile.size != (width, height) or not allowed() or not same_view(data, desktop_snapshot()):
                return None
            if any(l <= ox+x < r and t <= oy+y < b for l, t, r, b in tile.info.get('desktop_masks', ())):
                return None
            digest = blake2s(tile.tobytes(), digest_size=16).digest()
        control = control_at(ox+x, oy+y) if data.get('pid') and allowed() else None
        if control and (control.pid != data['pid'] or not target.window.endswith(f'#{control.window}')):
            return None
        if allowed() and same_view(data, desktop_snapshot()):
            return digest, control
        return None
    except Exception:
        return None  # Includes invalid masks. Never fall back to an unmasked capture.


def pointed_target_changed(frame, cmd, space, guard):
    """Compare a masked native crop to the model frame, without retaining it."""
    from ..actions import windows_executor as win
    try:
        x, y = cmd.args['x'], cmd.args['y']
        xmax, ymax = frame.coordinate_limits(space)
        if not (0 <= x <= xmax and 0 <= y <= ymax and guard()):
            return True
        bounds = win.get_windows_primary_bounds()
        ox, oy, w, h = bounds
        px, py = win.map_windows_coords(x, y, frame=frame, primary_bounds=bounds, coord_space=space)
        # Match the full-frame resampling grid even for fractional display scales.
        def axis(p, native, encoded):
            center = min(encoded - 1, int((p + .5) * encoded / native))
            radius = min(24, int(120 * encoded / native))
            start, end = max(0, center-radius), min(encoded, center+radius+1)
            a, b = start*native/encoded, end*native/encoded
            offset = max(0, int(a)-4)
            return start, end, offset, min(native, int(b)+5)-offset, a-offset, b-offset

        l, r, left, width, a, b = axis(px-ox, w, frame.width)
        t, d, top, height, c, e = axis(py-oy, h, frame.height)
        if max(width, height) > 256 or min(r-l, d-t) < 3:
            return True
        live = win.capture_windows_image((ox+left, oy+top, width, height))
        if live.size != (width, height) or not guard() or bounds != win.get_windows_primary_bounds():
            return True
        with Image.open(io.BytesIO(frame.jpeg_bytes)) as image:
            if image.size != (frame.width, frame.height):
                return True
            before = image.crop((l, t, r, d)).convert('RGB')
        after = live.resize(before.size, Image.Resampling.BILINEAR, box=(a, c, b, e))
        diff = ImageChops.difference(before, after).convert('L')
        return sum(diff.histogram()[64:]) >= 4 or not guard()
    except Exception:
        # Including capture mask errors: never retry via an unmasked path.
        return True


def still_verified_frame(verified, latest):
    """A later capture cannot silently replace the evidence during dispatch."""
    if not verified or not latest:
        return False
    return latest is verified or (
        latest.seq > verified.seq and latest.ts >= verified.ts
        and (latest.width, latest.height) == (verified.width, verified.height)
        and latest.jpeg_bytes == verified.jpeg_bytes)


def same_approval_frame(before, after):
    """Approval requires stability, not just absence of a large progress signal.

    A changed amount, recipient or message can disappear entirely in the
    downsampled progress heuristic. Compare the original frame and fail closed
    on undecodable changes. Tolerate a single blinking insertion caret.
    """
    if (not before or not after or after.ts <= before.ts
            or (before.width, before.height) != (after.width, after.height)):
        return False
    if before.jpeg_bytes == after.jpeg_bytes:
        return bool(before.jpeg_bytes)
    try:
        with Image.open(io.BytesIO(before.jpeg_bytes)) as a, Image.open(io.BytesIO(after.jpeg_bytes)) as b:
            if a.size != b.size:
                return False
            diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
            bounds = diff.point(lambda x: 255 if x >= 32 else 0).getbbox()
            return bounds is None or (bounds[2] - bounds[0] <= 2 and 6 <= bounds[3] - bounds[1] <= 36)
    except (ValueError, OSError, Image.DecompressionBombError):
        return False


def _lookup_only(request):
    """Match a whole search request, never a guessed stage of a mixed task."""
    match = re.fullmatch(
        r"(?:请|请帮我|帮我|麻烦你)?(?:在|用|使用)?(?:当前)?(?:网页|浏览器|百度|谷歌|搜索框)?(?:中|里|上)?"
        r"(?:搜(?:索|一下)|查(?:询|看|找)|了解|检索|\bsearch(?: for)?\s+)(?:一下)?\s*"
        r"(?P<topic>[^,，;；。\n]{1,80})[。!?？！]*", request.strip(), re.I)
    if not match:
        return False
    topic = match.group("topic").strip("“”「」『』\"' ")
    if re.search(r"然后|并|接着|再|之后|最后|确认|点击|直接|帮我|给.{1,15}发|\b(?:and|then|click)\b", topic, re.I):
        return False
    return bool(re.fullmatch(
        r"[\w ]*(?:支付|付款|购买|下单|转账|卸载|删除|覆盖|清空|发送|发布|上传|提交)"
        r"(?:方式|方法|教程|指南|流程|政策|规则|记录|历史|说明|帮助|设置|问题|限制|失败|手续费|功能|选项|信息)?"
        r"|(?:payment|purchase|transfer|delete|upload|uninstall)(?: methods?| options?| history| guide)?",
        topic, re.I))


SUBMISSION = "可能发送消息或提交内容"


def commit_risk(command, request, composed, *, submit=False):
    """Identify common irreversible dispatches without asking on ordinary navigation."""
    from .routing import _DESTRUCTIVE, _FINANCIAL, _SUBMIT, effect_request
    keys = {str(k).lower() for k in command.args.get("keys", [])}
    if keys & {"delete", "del"} and (not composed or "shift" in keys):
        return "删除选中项目"
    if keys & {"ctrl", "control", "cmd", "command"}:
        if "s" in keys:
            return "写入或覆盖文件"
        if "enter" in keys:
            return "快捷键可能直接发送或提交"
    enter = bool(keys & {"enter", "return", "numpadenter", "send"})
    click = command.verb in ("click", "double_click", "mouse_down", "mouse_up")
    multiline = command.verb == "type" and any(c in command.args["text"] for c in "\r\n")
    if not (enter or click or multiline):
        return ""
    if not submit and not multiline and _lookup_only(request):
        return ""
    intent = "\n".join(effect_request(line) for line in request.splitlines())
    if _FINANCIAL.search(intent):
        return "可能产生交易"
    if _DESTRUCTIVE.search(intent) or "删除" in intent:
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
                ("click", "double_click", "right_click", "mouse_down", "mouse_up", "drag", "press", "hotkey")
                and command.args.get("keys") != ["ctrl", "a"])
