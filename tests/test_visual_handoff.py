"""Synthetic screen packets and offline HTTP transport. No desktop or remote model."""
import asyncio
from dataclasses import replace
from io import BytesIO
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from PIL import Image
import pytest

from skydive_agent.agent import frame_ocr, planner, visual_handoff as vh
from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import FastActionHTTPError, UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame


def image(seq=1, color="white", size=(101, 51)):
    data = BytesIO()
    Image.new("RGB", size, color).save(data, "JPEG")
    return ScreenFrame(data.getvalue(), *size, seq)


def mock_reader(items):
    return SimpleNamespace(aclose=AsyncMock(), extract=AsyncMock(
        return_value=dict(engine="windows", status="ok", items=items)))


def runtime():
    return SimpleNamespace(timing_task_id="19", cfg=SimpleNamespace(agent=SimpleNamespace(coord_space="pixel")))


@pytest.mark.parametrize("space,box,center", [
    ("pixel", [90, 40, 100, 50], [95, 45]),
    ("normalized", [900, 800, 1000, 1000], [950, 900]),
])
def test_video_and_action_frames_are_bound_by_content(space, box, center):
    async def run():
        frame = image()
        report = vh.ViewReport(components=[
            dict(text="保存", role="button", box=[890, 800, 1000, 1000]),
            dict(text="发送", role="link", box=[0, 0, 100, 200])])
        sample = vh.VideoSample(frame, "u32", report)
        voice = vh.VoiceOrigin(3, "点保存", lambda: sample)
        label = dict(text="保存", box=[90, 40, 101, 51], confidence=.9831)
        reader = mock_reader([label, label, dict(text="保存", box=[0, 0, 10, 10])])
        observer = vh.Observer(voice, 16, space, reader)
        packet = await observer.packet(frame, "plan")
        assert packet["schema"] == "windive.screen.v1" and packet["task_id"] == "16"
        assert packet["turn_id"] == 3 and packet["transcript"] == "点保存"
        assert packet["video_input_id"] == "u32" and packet["video_match"] == "matched"
        assert len(packet["components"]) == 2
        assert packet["components"][0] == dict(text="保存", role="button", box=box, center=center, confidence=.983)
        assert packet["components"][1]["role"] == "text"
        cached = await observer.packet(replace(frame, seq=2), "action")
        assert cached["frame"]["seq"] == 2 and reader.extract.await_count == 1
        changed = await observer.packet(image(3, "black"), "reflect")
        assert changed["video_match"] == "changed" and reader.extract.await_count == 2
        assert all(c["role"] == "text" for c in changed["components"])
        await observer.close()
        reader.aclose.assert_awaited_once()
    asyncio.run(run())


def test_untrusted_data_is_validated_redacted_and_bounded():
    async def run():
        invalid = [[1, 2, 4], [0, 0, 102, 30], [True, 0, 10, 10], [0, -1, 4, 6], [2, 2, 1, 1]]
        items = [dict(text="invalid", box=b) for b in invalid]
        items.extend([None, dict(text="invalid", box=[1, 2, 4, 5], confidence=float("nan")),
                      dict(text="密钥sk-" + "A"*25, box=[0, 0, 10, 10])])
        items.extend(dict(text="很长的一段文字"*15, box=[i, 3, i+1, 10]) for i in range(90))
        items.append(dict(text="继续", box=[98, 40, 101, 51]))
        observer = vh.Observer(vh.VoiceOrigin(5, "请按继续", None), "a", "pixel", mock_reader(items))
        packet = await observer.packet(image(), "action")
        wire = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        assert len(wire.encode()) <= vh.MAX_BYTES
        assert packet["ocr"]["truncated"] and len(packet["components"]) <= 32
        assert "invalid" not in wire and "[redacted]" in wire and "AAAA" not in wire
        assert packet["components"][0]["text"] == "继续"
        await observer.close()
    asyncio.run(run())


def test_stale_timeout_and_failed_warmup_never_supply_old_boxes():
    async def run():
        frame = image()
        reader = mock_reader([])
        observer = vh.Observer(vh.VoiceOrigin(5, "测试", None), "t", "pixel", reader)
        for f, state in ((None, "no_frame"), (replace(frame, width=1), "no_frame"),
                         (replace(frame, ts=time.time()-6), "stale")):
            out = await observer.packet(f, "reflect")
            assert out["ocr"]["status"] == state and not out["components"]
        reader.extract.assert_not_called()
        observer.cold = False
        pending = asyncio.Event()
        async def slow(_):
            await pending.wait()
            raise RuntimeError("worker stopped")
        reader.extract.side_effect = slow
        assert (await observer.packet(frame, "plan"))["ocr"]["status"] == "timeout"
        other = image(2, "black")
        assert (await observer.packet(other, "action"))["ocr"]["status"] == "busy"
        pending.set()
        await asyncio.sleep(0)
        reader.extract.side_effect = None
        reader.extract.return_value = {"status": "ok", "items": None}
        out = await observer.packet(other, "action")
        assert out["ocr"]["status"] == "error" and not out["components"]
        await observer.close()
    asyncio.run(run())


def test_planning_and_delivery_review_share_only_current_observation(monkeypatch):
    async def run():
        rt = runtime()
        rt._resume_event = asyncio.Event()
        rt._resume_event.set()
        rt._emit = AsyncMock()
        rt._latest_frame = image()
        rt.memory = SimpleNamespace(_format_message=lambda role, content, _: dict(role=role, content=content))
        proposals = [{"steps": ["查看编辑窗口", "选择保存"], "completed": 0, "tool": 0, "query": "", "facts": []},
                     {"observations": ["编辑窗口可见", "保存成功"], "missing": "", "blocked": False}]
        rt.llm = SimpleNamespace(reflect_low_thinking=AsyncMock(
            side_effect=[SimpleNamespace(content=json.dumps(p)) for p in proposals]))
        for mod in (planner.skills, planner.agent_skills):
            monkeypatch.setattr(mod, "discover", lambda **kw: ([], []))
        reader = mock_reader([dict(text="保存", box=[7, 8, 14, 18])])
        monkeypatch.setattr(frame_ocr, "Recognizer", lambda: reader)
        plan = planner.Plan("查看编辑窗口，然后点击保存")
        token = vh.origin.set(vh.VoiceOrigin(6, plan.goal, None))
        try:
            async with vh.task_observer(rt, "voice"):
                await plan.advance(rt, require_plan=True)
                await plan.review(rt, "click", image(2, "black"), "已保存")
            calls = rt.llm.reflect_low_thinking.await_args_list
            assert len(calls) == 2
            for i, stage in enumerate(["plan", "audit"]):
                content = calls[i].args[0][-1]["content"]
                packet = json.loads(content.split(vh.GUIDANCE)[-1])
                assert packet["stage"] == stage and packet["frame"]["seq"] == i + 1
                assert packet["components"][0]["center"] == [10, 12]
            assert "windive.screen.v1" not in plan.context()
        finally:
            vh.origin.reset(token)
    asyncio.run(run())


@pytest.mark.parametrize("first", ["action", "reflect"])
def test_only_explicit_image_rejection_retries_with_current_ocr(monkeypatch, first):
    async def run():
        sent = []
        def handle(request):
            payload = json.loads(request.content)
            sent.append(payload)
            if any(isinstance(m["content"], list) for m in payload["messages"]):
                return httpx.Response(422, json={"error": "unknown variant image_url, expected text"})
            if payload["stream"]:
                return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n')
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

        frame = image()
        reader = mock_reader([dict(text="保存", box=[1, 2, 11, 12])])
        monkeypatch.setattr(frame_ocr, "Recognizer", lambda: reader)
        token = vh.origin.set(vh.VoiceOrigin(6, "点保存", None))
        cfg = LLMConfig(base_url="https://api.deepseek.com/v1", api_key_value="offline-test")
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
                client = UnifiedDualModeLLM(cfg, http_client=http)
                async with vh.task_observer(runtime(), "voice"):
                    vh.prime(frame)
                    for stage in [first, "reflect" if first == "action" else "action"]:
                        view = await vh.observation(frame, stage)
                        messages = [{"role": "system", "content": "test"}, {"role": "user", "content": [
                            {"type": "text", "text": view},
                            {"type": "image_url", "image_url": {"url": frame.data_url()}}]}]
                        if stage == "action":
                            assert [c async for c in client.stream_fast_action(messages)] == ["ok"]
                            assert vh.pointer_supported(SimpleNamespace(verb="click", args={"x": 10, "y": 11}))
                            assert not vh.pointer_supported(SimpleNamespace(verb="click", args={"x": 12, "y": 11}))
                        else:
                            assert (await client.reflect_low_thinking(messages)).content == "ok"
                        assert isinstance(messages[1]["content"], list)
                        assert sent[-1]["messages"][1]["content"] == view
                        assert "image_url" not in str(sent[-1])
                    assert len(sent) == 3
                    async with vh.task_observer(runtime(), "text"):
                        assert not await vh.observation(frame, "action")
                    assert not await client._anchored_text(messages, httpx.Response(401))
                    reader.extract.assert_awaited_once()
                reader.aclose.assert_awaited_once()
                with pytest.raises(FastActionHTTPError):
                    await client.reflect_low_thinking(messages)
                assert len(sent) == 4
        finally:
            vh.origin.reset(token)
    asyncio.run(run())
