"""Exercise local frame OCR with generated panels only. Never capture a desktop."""
from __future__ import annotations

import asyncio
import io
import os
import sys
from unittest.mock import AsyncMock

import pytest
from PIL import Image, ImageDraw, ImageFont

from skydive_agent.agent import frame_ocr as ocr
from skydive_agent.types import ScreenFrame


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))


def panel(size=(103, 65), font=None, text="Open File"):
    image = Image.new("RGB", size, "white")
    if font:
        draw = ImageDraw.Draw(image)
        draw.text((100, 100), text, font=font, fill="black")
        draw.text((610, 100), "Cancel", font=font, fill="black")
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=80)
    return ScreenFrame(buf.getvalue(), *size)


def test_group_words_by_button_map_both_axes_and_drop_invalid_boxes():
    frame = panel()
    _, size = ocr._prepare(frame, "windows")
    assert size == (154, 98)
    rows = [{"words": [
        {"text": "打", "box": [-1, 15, 18, 42]},
        {"text": "开", "box": [19, 15, 38, 42]},
        {"text": "Save", "box": [60, 15, 106, 42]},
        {"text": "As", "box": [115, 15, 155, 42]},
    ]}, {"text": "关闭", "box": [20, 60, 40, 100], "confidence": .98},
        {"text": " ", "box": [0, 0, 20, 20]},
        {"text": "outside", "box": [160, 2, 166, 22]},
        {"text": "no", "box": [1, float("nan"), 3, 5]},
        {"text": "no", "box": [1, 2, 1, 2]}, None]
    assert ocr._components(rows, size, frame) == [
        {"text": "打开", "box": [0, 10, 25, 28], "confidence": None},
        {"text": "Save As", "box": [40, 10, 103, 28], "confidence": None},
        {"text": "关闭", "box": [13, 40, 27, 65], "confidence": .98},
    ]


def test_engine_needs_installed_and_trusted_builtin(monkeypatch):
    from skydive_agent import desktop_skills, windows_skills as skills
    monkeypatch.setattr(desktop_skills, "installed", lambda _: True)
    folder = skills.bundled() / "ocr"
    assert ocr._engine() == "windows"
    skill = skills.discover(only=folder)[0][0]
    skills.toggle(skill)
    assert ocr._engine() == "rapidocr"
    monkeypatch.setattr(skills, "_digest", lambda _: "changed")
    assert ocr._engine() == "windows"


def test_bad_frame_never_reaches_child(monkeypatch):
    monkeypatch.setattr(ocr, "_WIN32", True)
    monkeypatch.setattr(ocr, "_engine", lambda: "windows")

    async def run():
        async with ocr.Recognizer() as worker:
            worker._run = AsyncMock()
            frame = panel()
            for bad in (ScreenFrame(b"jpeg", 100, 100), ScreenFrame(frame.jpeg_bytes, 104, 65),
                        ScreenFrame(frame.jpeg_bytes[:-1], 103, 65)):
                assert (await worker.extract(bad))["status"] == "invalid_frame"
            worker._run.assert_not_awaited()
        assert (await worker.extract(frame))["status"] == "unavailable"
    asyncio.run(run())


def test_rapid_failure_falls_back_without_reusing_old_output(monkeypatch):
    monkeypatch.setattr(ocr, "_WIN32", True)
    monkeypatch.setattr(ocr, "_engine", lambda: "rapidocr")

    async def run():
        async with ocr.Recognizer() as worker:
            worker._run = AsyncMock(side_effect=[BrokenPipeError(), [], None])
            frame = panel()
            assert (await worker.extract(frame))["status"] == "error"
            assert await worker.extract(frame) == dict(engine="windows", items=[], status="empty")
            assert (await worker.extract(frame))["status"] == "unavailable"
    asyncio.run(run())


@pytest.mark.parametrize("cancel", [True, False])
def test_inflight_termination_reaps_worker_and_discards_pipe(monkeypatch, cancel):
    monkeypatch.setattr(ocr, "_WIN32", True)
    monkeypatch.setattr(ocr, "_engine", lambda: "rapidocr")
    monkeypatch.setattr(ocr, "_RAPID", "import time; time.sleep(20)")
    monkeypatch.setattr(ocr, "_TIMEOUT", 3 if cancel else 1)

    async def run():
        async with ocr.Recognizer() as worker:
            job = asyncio.create_task(worker.extract(panel()))
            async with asyncio.timeout(3):
                while worker._proc is None and not job.done():
                    await asyncio.sleep(.01)
            child = worker._proc
            assert child is not None
            if cancel:
                job.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await job
            else:
                assert (await job)["status"] == "timeout"
            assert child.returncode is not None and worker._proc is None
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Runtime OCR")
@pytest.mark.parametrize("engine", ["windows", "rapidocr"])
def test_synthetic_panel_and_warm_worker(monkeypatch, engine):
    from skydive_agent.desktop_skills import installed
    if engine == "rapidocr" and not installed("ocr"):
        pytest.skip("Optional OCR profile not installed")
    if engine == "windows" and os.getenv("WINDOWDIVE_TEST_OCR") == "rapidocr":
        pytest.skip("Windows Server without WinRT OCR languages")
    monkeypatch.setattr(ocr, "_engine", lambda: engine)
    font = ImageFont.truetype("arial.ttf", 28)

    async def run():
        async with ocr.Recognizer() as worker:
            frame = panel((1024, 576), font)
            result = await worker.extract(frame)
            if engine == "windows" and result["status"] == "unavailable":
                pytest.skip("No Windows OCR language installed")
            assert result["status"] == "ok" and result["engine"] == engine
            left = next(x for x in result["items"] if x["box"][0] < 200)
            right = next(x for x in result["items"] if x["box"][0] > 500)
            assert "open" in left["text"].lower().replace(" ", "")
            assert left["box"][0] == pytest.approx(100, abs=10)
            assert right["box"][0] == pytest.approx(610, abs=10)
            assert left["box"][1] == pytest.approx(100, abs=15)
            if engine == "rapidocr":
                assert 0 < left["confidence"] <= 1
            child = worker._proc
            empty = await worker.extract(panel((1024, 576)))
            assert empty == dict(engine=engine, items=[], status="empty")
            assert worker._proc is child
        assert child.returncode is not None
    asyncio.run(run())
