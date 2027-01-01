"""Local text locations for the exact JPEG sent to the realtime model.

One optional worker per live session. Neither engine can request another frame.
Pixels and recognition results travel over anonymous pipes, never command lines.
"""
from __future__ import annotations

import asyncio
import base64
from contextlib import suppress
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

from ..types import ScreenFrame


_WIN32 = sys.platform == "win32"
_TIMEOUT = 4


# Keep the Windows Runtime objects in one process. Unlike the English paragraph
# reader, desktop labels can mix Chinese and English on the same line.
_WINDOWS = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1'
} | Select-Object -First 1
function Wait-Operation($operation, $type) {
    $asTask.MakeGenericMethod($type).Invoke($null, @($operation)).GetAwaiter().GetResult()
}
$lang = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | Where-Object LanguageTag -Like 'zh-*' | Select-Object -First 1
$engine = if ($lang) { [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang) }
          else { [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if (!$engine) { [Console]::WriteLine('null'); exit }
while ($null -ne ($line = [Console]::ReadLine())) {
    $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
    $writer = [Windows.Storage.Streams.DataWriter]::new($stream)
    $writer.WriteBytes([Convert]::FromBase64String($line))
    $null = Wait-Operation $writer.StoreAsync() ([UInt32])
    $null = $writer.DetachStream()
    $writer.Dispose()
    $stream.Seek(0)
    $decoder = Wait-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $image = Wait-Operation $decoder.GetSoftwareBitmapAsync() ([Windows.Graphics.Imaging.SoftwareBitmap])
    $result = Wait-Operation $engine.RecognizeAsync($image) ([Windows.Media.Ocr.OcrResult])
    $image.Dispose()
    $stream.Dispose()
    $lines = @(foreach ($row in $result.Lines) {
        $words = @(foreach ($word in $row.Words) {
            $r = $word.BoundingRect
            @{text=$word.Text; box=@($r.X,$r.Y,($r.X+$r.Width),($r.Y+$r.Height))}
        })
        @{words=$words}
    })
    [Console]::WriteLine((ConvertTo-Json -Compress -Depth 6 -InputObject $lines))
    $line = $stream = $writer = $decoder = $image = $result = $lines = $words = $null
}
"""

# Never load the optional OCR profile's native libraries in the agent process.
_RAPID = r"""
import base64, json, sys
from skydive_agent.desktop_skills import use_packages
use_packages("ocr")
from rapidocr_onnxruntime import RapidOCR
engine = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1, max_side_len=3200)
for line in sys.stdin.buffer:
    rows, _ = engine(base64.b64decode(line), use_cls=False, text_score=.55)
    items = []
    for corners, text, score in rows or []:
        x, y = zip(*corners)
        items.append(dict(text=text, box=[min(x), min(y), max(x), max(y)], confidence=float(score)))
    print(json.dumps(items), flush=True)
    del line, rows, items
"""


def _engine():
    from .. import windows_skills
    from ..desktop_skills import installed
    if installed("ocr"):
        approved, _ = windows_skills.discover(enabled_only=True, only=windows_skills.bundled() / "ocr")
        if approved:
            return "rapidocr"
    return "windows"


def _prepare(frame, engine):
    data = frame.jpeg_bytes
    if not data or len(data) > 8 * 1024 * 1024 or not data.endswith(b"\xff\xd9"):
        raise ValueError("Invalid frame")
    with Image.open(io.BytesIO(data), formats=("JPEG",)) as image:
        if image.size != (frame.width, frame.height) or image.width * image.height > 16_000_000:
            raise ValueError("Mismatched frame")
        size = image.size
        if engine == "windows":
            # Desktop video frames frequently have 8–10px labels. Enlarge
            # those for WinRT, recording both rounded axes for inverse mapping.
            ratio = min(1.5, 1536 / max(size))
            size = tuple(max(1, round(n * ratio)) for n in size)
            if size != image.size:
                buf = io.BytesIO()
                image.resize(size, Image.Resampling.LANCZOS).save(buf, "JPEG", quality=95)
                data = buf.getvalue()
    return base64.b64encode(data) + b"\n", size


def _components(rows, size, frame):
    """Join adjacent WinRT words, keeping columns and separate buttons apart."""
    items = []
    sx, sy = frame.width / size[0], frame.height / size[1]
    for row in rows:
        if not isinstance(row, dict):
            continue
        words = row.get("words", [row])
        if not isinstance(words, list):
            continue
        previous = None
        for word in words:
            if not isinstance(word, dict) or not isinstance(word.get("text"), str):
                continue
            text = " ".join(word["text"].split())
            box = word.get("box")
            if not text or not isinstance(box, list) or len(box) != 4 or not all(
                    type(n) in (int, float) and math.isfinite(n) for n in box):
                continue
            l, t, r, b = [max(0, min(bound, round(n * scale))) for n, scale, bound in zip(
                box, (sx, sy, sx, sy), (frame.width, frame.height) * 2)]
            if l >= r or t >= b:
                continue
            if previous:
                pl, pt, pr, pb = previous["box"]
                h = min(pb - pt, b - t)
                gap = l - pr
                if -.3 * h <= gap <= .7 * h and min(pb, b) - max(pt, t) >= .5 * h:
                    previous["text"] += (" " if gap > h * .22 else "") + text
                    previous["box"] = [pl, min(t, pt), max(r, pr), max(b, pb)]
                    continue
            score = word.get("confidence")
            if type(score) not in (float, int) or not 0 <= score <= 1:
                score = None
            previous = {"text": text, "box": [l, t, r, b], "confidence": score}
            items.append(previous)
    return sorted(items, key=lambda item: (item["box"][1], item["box"][0]))


class Recognizer:
    """Lazy, serialized worker. Cancelled reads always discard the entire pipe."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._proc = None
        self._engine = None
        self._closed = False
        self._rapid_failed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.aclose()

    async def aclose(self):
        self._closed = True
        await self._stop()

    async def _stop(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.kill()
            # A large response can pause the pipe reader. Drain it before
            # waiting for the transport to finish, including on cancellation.
            with suppress(OSError, RuntimeError):
                await proc.stdout.read()
            await proc.wait()

    async def _run(self, engine, data):
        if self._proc is None or self._proc.returncode is not None or self._engine != engine:
            await self._stop()
            command = [sys.executable, "-I", "-B", "-c", _RAPID]
            if engine == "windows":
                exe = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
                command = [str(exe), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS]
            env = {k: v for k, v in os.environ.items() if k.upper() in {
                "SYSTEMROOT", "WINDIR", "PATH", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "TEMP", "TMP",
                "SYSTEMDRIVE", "PSMODULEPATH"}}
            self._engine = engine
            self._proc = await asyncio.create_subprocess_exec(
                *command, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                limit=1024 * 1024)
        if self._closed:
            await self._stop()
            return None
        proc = self._proc
        proc.stdin.write(data)
        await proc.stdin.drain()
        return json.loads(await proc.stdout.readline())

    async def extract(self, frame: ScreenFrame) -> dict:
        engine = "none"

        def result(status, items=None):
            return {"engine": engine, "status": status, "items": items or []}

        async with self._lock:
            if self._closed or not _WIN32:
                return result("unavailable")
            try:
                async with asyncio.timeout(_TIMEOUT):
                    engine = "windows" if self._rapid_failed else await asyncio.to_thread(_engine)
                    try:
                        data, size = await asyncio.to_thread(_prepare, frame, engine)
                    except (ValueError, OSError, Image.DecompressionBombError):
                        return result("invalid_frame")
                    rows = await self._run(engine, data)
                    if rows is None:
                        await self._stop()
                        return result("unavailable")
                    if not isinstance(rows, list):
                        raise ValueError("Invalid OCR response")
                    items = _components(rows, size, frame)
                    return result("ok" if items else "empty", items)
            except asyncio.CancelledError:
                await self._stop()
                raise
            except (TimeoutError, ValueError, OSError, KeyError, OverflowError) as exc:
                # A damaged optional wheel must not restart a broken OCR
                # process for every frame in the session.
                if engine == "rapidocr":
                    self._rapid_failed = True
                await self._stop()
                return result("timeout" if isinstance(exc, TimeoutError) else "error")


async def extract(frame: ScreenFrame) -> dict:
    async with Recognizer() as reader:
        return await reader.extract(frame)
