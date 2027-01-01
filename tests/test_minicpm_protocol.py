"""MiniCPM-o cloud wire contracts. No credentials, microphone or network needed."""
import asyncio
import base64
import json
import struct

import pytest

from skydive_agent.llm.minicpm import MiniCPMClient, MiniCPMError


TOOL = {"name": "task", "description": "任务", "parameters": {"type": "object"}}


class Socket:
    def __init__(self):
        self.received = []
        self.frames = [{"type": "session.queue_done"}, {"type": "session.created"}]
        self.closed = False

    async def send(self, body):
        self.received.append(json.loads(body))

    async def recv(self):
        return json.dumps(self.frames.pop(0))

    async def close(self):
        self.closed = True


@pytest.fixture
def socket(monkeypatch):
    instance = Socket()

    async def connect(url, *, additional_headers, **opts):
        instance.url = url
        instance.auth = additional_headers
        instance.protocols = opts["subprotocols"]
        return instance

    monkeypatch.setattr("skydive_agent.llm.minicpm.websockets.connect", connect)
    return instance


def client(**kwargs):
    return MiniCPMClient(api_key="unit-test-only", instructions="测试", tools=[TOOL], **kwargs)


def test_gateway_handshake_and_one_frame_per_audio_unit(socket):
    async def run():
        c = client(video=True)
        await c.connect()
        assert socket.url == "wss://api.modelbest.cn/v1/realtime?model=MiniCPM-o-5.5&mode=omni&ref_audio_lang=zh"
        assert socket.auth == {"Authorization": "Bearer unit-test-only"}
        assert socket.protocols == ["map.realtime"]
        init, = socket.received
        assert init["type"] == "session.init"
        data = init["payload"]
        assert data["fc_duplex"] and data["generate_audio"]
        assert data["system"] == {"segments": [{"kind": "text", "text": "测试"}],
                                  "tools": [{"type": "function", "function": TOOL}]}
        assert await c.push_audio_24k(bytes(47999)) is None
        assert len(socket.received) == 1
        assert await c.push_audio_24k(bytes(1)) == "u1"
        assert base64.b64decode(socket.received[1]["input"]["video_frames"][0]).startswith(b"\xff\xd8")
        await c.push_frame(b"old")
        await c.push_frame(b"new")
        assert await c.push_audio_24k(struct.pack("<hhh", -32768, 0, 16384) * 16000) == "u3"
        assert [evt["input"]["input_id"] for evt in socket.received[1:]] == ["u1", "u2", "u3"]
        for msg in socket.received[2:]:
            assert msg["type"] == "input.append"
            unit = msg["input"]
            assert unit["video_frames"] == ["bmV3"]
            assert unit["sample_rate"] == 16000
            assert base64.b64decode(unit["audio_base64"]) == struct.pack("<ff", -1, .25) * 8000
        # Local permission prompts explicitly clear any cached screen.
        await c.push_frame(b"")
        await c.push_audio_24k(bytes(48000))
        assert socket.received[-1]["input"]["video_frames"] == socket.received[1]["input"]["video_frames"]
        await c.close()
        await c.close()
        assert socket.received[-1] == {"type": "session.close"} and socket.closed

    asyncio.run(run())


def test_audio_only_and_notifications(socket):
    async def run():
        c = client(url="https://api.modelbest.ai/v1/")
        await c.connect()
        assert socket.url.startswith("wss://api.modelbest.ai/v1/realtime?")
        assert "mode=audio" in socket.url
        await c.push_frame(b"private")
        await c.push_audio_24k(bytes(48000))
        assert "video_frames" not in socket.received[1]["input"]
        await c.tool_result("a", "已排队")
        await c.notify("任务已完成")
        assert socket.received[-2:] == [
            {"type": "input.tool_result", "tool_call_id": "a", "content": "已排队"},
            {"type": "input.standalone_event", "content": "任务已完成"},
        ]
        await c.close()

    asyncio.run(run())


def test_duplex_speech_interrupt_and_completed_calls_only(socket):
    async def run():
        c = client()
        await c.connect()
        call = {"type": "response.tool_call.done", "tool_call_id": "a",
                "call": {"name": "task", "arguments": '{"goal":"测试"}'}}
        socket.frames.extend([
            {"type": "response.think.delta", "text": "ignore"},
            {"type": "response.spoken.end", "reason": "listen"},
            {"type": "response.spoken.delta", "steps": [{"kind": "text", "text": "你好"}],
             "audio": base64.b64encode(struct.pack("<fff", -1.2, 0.5, 1)).decode()},
            {"type": "response.spoken.end", "reason": "slot_end"},
            {"type": "response.spoken.end", "reason": "listen"},
            {"type": "response.spoken.delta", "text": "还有"},
            {"type": "response.spoken.end", "reason": "interrupted"},
            {"type": "response.tool_call.begin", "tool_call_id": "pending"},
            {"type": "response.tool_call.abort", "tool_call_id": "pending"},
            {**call, "tool_call_id": "pending"},
            {**call, "error": "failed", "tool_call_id": "fail"},
            {**call, "tool_call_id": "invalid", "call": {"name": "task", "arguments": "{"}},
            call, call,
            {**call, "tool_call_id": "b", "call": {"name": "status", "arguments": {}}},
            {"type": "response.spoken.delta", "text": "完成"},
            {"type": "response.spoken.end", "reason": "turn_eos"},
        ])
        events = c.events()
        assert [await anext(events) for _ in range(9)] == [
            {"type": "text", "text": "你好"},
            {"type": "audio", "pcm": struct.pack("<hhh", -32768, 16384, 32767)},
            {"type": "done"},
            {"type": "text", "text": "还有"},
            {"type": "interrupted"},
            {"type": "tool", "name": "task", "call_id": "a", "arguments": {"goal": "测试"}},
            {"type": "tool", "name": "status", "call_id": "b", "arguments": {}},
            {"type": "text", "text": "完成"},
            {"type": "done"},
        ]
        assert socket.received[-1]["tool_call_id"] == "invalid"
        await c.close()

    asyncio.run(run())


@pytest.mark.parametrize("url", [
    "ws://api.modelbest.cn", "https://api.deepseek.com", "https://api.modelbest.cn@invalid.example",
    "https://api.modelbest.cn?key=private", "https://api.modelbest.cn.invalid.example",
])
def test_reject_untrusted_endpoint(url):
    with pytest.raises(MiniCPMError):
        client(url=url)


def test_gateway_error_is_sanitized_and_socket_closed(socket):
    async def run():
        socket.frames[1] = {"type": "error", "error": {"code": "invalid_api_key",
                                                      "message": "secret-key"}}
        with pytest.raises(MiniCPMError, match="鉴权") as exc:
            await client().connect()
        assert "secret-key" not in str(exc.value)
        assert socket.closed

    asyncio.run(run())


def test_cancel_waiting_for_session_closes_socket(socket):
    async def run():
        started = asyncio.Event()

        async def recv():
            started.set()
            await asyncio.Future()

        socket.recv = recv
        task = asyncio.create_task(client().connect())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert socket.closed

    asyncio.run(run())


def test_reconnect_clears_unsent_audio_and_screen(socket):
    async def run():
        c = client(video=True)
        await c.connect()
        await c.push_audio_24k(b"\x22" * 24000)
        await c.push_frame(b"private")
        socket.frames.append({"type": "session.closed", "reason": "quota_exceeded"})
        with pytest.raises(MiniCPMError, match="额度"):
            await anext(c.events())
        await c.close()
        socket.frames.append({"type": "session.created"})
        await c.connect()
        await c.push_audio_24k(bytes(24000))
        assert socket.received[-1]["type"] == "session.init"
        await c.push_audio_24k(bytes(24000))
        unit = socket.received[-1]["input"]
        assert base64.b64decode(unit["video_frames"][0]) != b"private"
        assert base64.b64decode(unit["audio_base64"]) == bytes(64000)
        await c.close()

    asyncio.run(run())


def test_response_timeout_fails_without_echoing_payload(socket):
    async def run():
        c = client()
        await c.connect()

        async def timeout():
            raise TimeoutError("private")

        socket.recv = timeout
        with pytest.raises(MiniCPMError, match="超时") as exc:
            await anext(c.events())
        assert "private" not in str(exc.value)
        await c.close()

    asyncio.run(run())
