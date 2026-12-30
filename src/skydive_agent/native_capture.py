"""Explicit Windows screenshot requests. Never execute model-generated commands here."""
from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import io
from pathlib import Path
import re
import threading

from PIL import Image

from .actions import windows_executor as win
from .actions.local_windows import _instruction
from .desktop_skills import InputError
from .desktop_skills.vision import select_region


@dataclass(frozen=True)
class CaptureRequest:
    mode: str = "primary"
    clipboard: bool = False
    delay: int = 0


_TARGET = r'(?:当前的?|这个|此)?(?:屏幕|主屏幕?|全屏|页面|界面|桌面|窗口)'
_SHOT = r'截(?:(?:个|一下)?[图屏]|张图)'
_COMMAND = re.compile(
    r"(?:(?P<delay>[1-9]|10)秒后)?(?:直接|马上|立即)?"
    rf"(?P<what>(?:把|将)?{_TARGET},?{_SHOT}|(?:截取|{_SHOT}){_TARGET}|"
    rf"框选截图|区域截图|隐私截图|{_SHOT})"
    r"(?:,?(?:并|然后|并且)?(?P<out>保存(?:到桌面|至桌面)?|复制(?:到剪贴板|至剪贴板)?))?"
)


def defer_capture_partial(command: str) -> bool:
    # A partial may end before the verb, e.g. “把这个页面。” Never act on it.
    return '截' in command or bool(re.fullmatch(
        r'(?:(?:[1-9]|10)秒后?)?(?:直(?:接)?|马(?:上)?|立(?:即)?)?(?:把|将)?'
        r'(?:当(?:前的?)?|这个?|此)?(?:屏幕?|主(?:屏幕?)?|全屏?|页面?|界面?|桌面?|窗口?|框选?|区域?|隐私?)?,?',
        command))


def match_capture(text: str) -> CaptureRequest | None:
    if len(text) > 100 or '\n' in text or '\r' in text:
        return None
    match = _COMMAND.fullmatch(_instruction(text))
    if not match:
        return None
    what, out = match['what'], match['out'] or ''
    mode = {'框选截图': 'region', '区域截图': 'region', '隐私截图': 'redact'}.get(what, 'primary')
    if '窗口' in what:
        mode = 'window'
    return CaptureRequest(mode, out.startswith('复制'), int(match['delay'] or 0))


def _window_bounds():
    """Visible foreground rectangle, including monitors with negative origins."""
    win.enable_windows_dpi_awareness()
    user = ctypes.WinDLL('user32')
    user.GetForegroundWindow.restype = wintypes.HWND
    hwnd = wintypes.HWND(user.GetForegroundWindow())
    if not hwnd or user.IsIconic(hwnd) or not user.IsWindowVisible(hwnd):
        raise InputError('找不到可见的前台窗口。')
    rect = wintypes.RECT()
    # DWMWA_EXTENDED_FRAME_BOUNDS excludes the invisible resize border.
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect)):
        if not user.GetWindowRect(hwnd, ctypes.byref(rect)):
            raise InputError('无法读取当前窗口的位置。')
    x, y, w, h = win.get_windows_virtual_bounds()
    left, top = max(x, rect.left), max(y, rect.top)
    right, bottom = min(x+w, rect.right), min(y+h, rect.bottom)
    if right <= left or bottom <= top:
        raise InputError('当前窗口不在可见屏幕内。')
    return hwnd.value, (left, top, right-left, bottom-top)


def window_target():
    return str(_window_bounds()[0])


def capture(mode='primary', *, cancelled=None, expected_window=None) -> Image.Image:
    if mode == 'window':
        target, bounds = _window_bounds()
        if expected_window is not None and str(target) != expected_window:
            raise InputError('授权后前台窗口已变化，未保存截图。')
        image = win.capture_windows_image(bounds)
        if (target, bounds) != _window_bounds():
            raise InputError('前台窗口已变化，请重新截图。')
        return image
    if mode not in ('primary', 'region', 'redact'):
        raise ValueError('Unknown screenshot mode')
    image = win.capture_windows_image()
    if mode in ('region', 'redact'):
        prompt = '拖动框选要遮黑的隐私区域' if mode == 'redact' else '拖动框选截图区域'
        box = select_region(image, cancelled=cancelled, prompt=prompt + ' · Esc 取消')
        pixels = tuple(round(n*s) for n, s in zip(box, image.size * 2))
        if mode == 'region':
            return image.crop(pixels)
        image.paste((0, 0, 0), pixels)
    return image


def desktop() -> Path:
    folder = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 16, None, 0, folder) or not folder.value:
        raise InputError('未找到 Windows 桌面文件夹。')
    return Path(folder.value)


def save_png(image, path: Path) -> None:
    # Encode in memory before creating anything. Never overwrite another capture.
    buf = io.BytesIO()
    image.save(buf, format='PNG', compress_level=1)
    with path.open('xb') as f:
        try:
            f.write(buf.getbuffer())
            f.flush()
        except OSError:
            f.close()
            path.unlink(missing_ok=True)
            raise


def copy_image(image):
    """Transfer a movable CF_DIB handle to Windows. Leave the clipboard alone until ready."""
    bmp = io.BytesIO()
    image.convert('RGB').save(bmp, 'BMP')
    dib = bmp.getvalue()[14:]  # omit BITMAPFILEHEADER
    kernel, user = ctypes.WinDLL('kernel32'), ctypes.WinDLL('user32')
    kernel.GlobalAlloc.restype = kernel.GlobalLock.restype = ctypes.c_void_p
    user.CreateWindowExW.restype = user.SetClipboardData.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.GlobalAlloc(2, ctypes.c_size_t(len(dib))))
    if not handle:
        raise MemoryError
    owner = None
    try:
        data = kernel.GlobalLock(handle)
        if not data:
            raise MemoryError
        ctypes.memmove(data, dib, len(dib))
        kernel.GlobalUnlock(handle)
        # EmptyClipboard requires a real owner; use a message-only STATIC window.
        owner = wintypes.HWND(user.CreateWindowExW(0, 'STATIC', None, 0, 0, 0, 0, 0,
                                                  wintypes.HWND(-3), None, None, None))
        if not owner or not user.OpenClipboard(owner):
            raise InputError('剪贴板正忙，请稍后重试。')
        try:
            if not user.EmptyClipboard() or not user.SetClipboardData(8, handle):
                raise InputError('无法将截图写入剪贴板。')
            handle = None  # ownership transferred to the OS
        finally:
            user.CloseClipboard()
    finally:
        if handle:
            kernel.GlobalFree(handle)
        if owner:
            user.DestroyWindow(owner)


def deliver(image, clipboard=False):
    size = f'{image.width}×{image.height}'
    if clipboard:
        copy_image(image)
        return f'截图已复制到剪贴板（{size}）。'
    folder, stamp = desktop(), datetime.now()
    # Coarse Windows clocks can return identical timestamps for consecutive
    # frames. Keep the receipt format and exclusive creation on every attempt.
    for offset in range(32):
        path = folder / f'Windive_{stamp + timedelta(microseconds=offset):%Y%m%d_%H%M%S_%f}.png'
        try:
            save_png(image, path)
            break
        except FileExistsError:
            if offset == 31:
                raise
    return f'截图已保存到桌面：{path.name}（{size}）。'


CAPTURE_FILE = r'(?:Windive|MiniSkydive)_[0-9]{8}_[0-9]{6}_[0-9]{6}\.png'


def capture_receipt(result, target):
    """Only the bundled native tool can supply a receipt. Never accept a model path."""
    match = re.fullmatch(rf'截图已保存到桌面：({CAPTURE_FILE})（([0-9]+)×([0-9]+)）。',
                         result.strip())
    if not match:
        raise InputError("截图回执无效")
    return _file_receipt(match[1], target, [int(match[2]), int(match[3])])


def _file_receipt(filename, target, size):
    path = desktop() / filename
    if path.is_symlink():
        raise InputError("截图文件已替换")
    with path.open("rb") as stream:
        with Image.open(stream, formats=["PNG"]) as image:
            if list(image.size) != size:
                raise InputError("截图尺寸已变化")
            image.verify()
        stream.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return dict(target=target, file=filename, size=size, sha256=digest.hexdigest())


def verify_receipt(receipt, target):
    if (not isinstance(receipt, dict) or receipt.get("target") != target
            or not isinstance(receipt.get("file"), str) or not re.fullmatch(CAPTURE_FILE, receipt["file"])):
        return False
    try:
        return receipt == _file_receipt(receipt["file"], target, receipt.get("size"))
    except (InputError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False


def annotated_image(image, notes):
    """Map normalized OCR boxes to the original pixels. Put labels below the image."""
    from PIL import ImageDraw, ImageFont
    import textwrap

    size = max(14, min(36, image.width // 75))
    try:
        font = ImageFont.truetype('msyh.ttc', size)
    except OSError:
        font = ImageFont.load_default(size=size)
    width = max(320, image.width)
    lines = []
    for number, note in enumerate(notes, 1):
        lines.extend(textwrap.wrap(f"{number}. {note['text']}", width=width // size - 2,
                                   max_lines=6, placeholder='...'))
    result = Image.new('RGB', (width, image.height + (len(lines)+1) * (size+8)), '#122330')
    result.paste(image)
    draw = ImageDraw.Draw(result)
    for number, note in enumerate(notes, 1):
        for i, box in enumerate(note.get('line_boxes') or [note['box']]):
            x, y, r, b = [round(v*(s-1)) for v, s in zip(box, image.size * 2)]
            draw.rectangle((x, y, r, b), outline='#ffac24', width=max(2, size//7))
            if i == 0:
                draw.text((max(0, x-size), max(0, y-size-4)), str(number), font=font,
                          fill='#ffac24', stroke_width=2, stroke_fill='#122330')
    for i, line in enumerate(lines):
        draw.text((size, image.height + 6 + i*(size+8)), line, font=font, fill='white')
    return result


async def execute(request: CaptureRequest):
    if request.delay:
        await asyncio.sleep(request.delay)
    cancelled = threading.Event()
    try:
        image = await asyncio.to_thread(capture, request.mode, cancelled=cancelled)
        return await asyncio.to_thread(deliver, image, request.clipboard)
    except win.CaptureMaskError as exc:
        raise InputError(str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise InputError('截图失败，请检查屏幕是否可用及桌面写入权限。') from exc
    finally:
        cancelled.set()
