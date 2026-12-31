import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent.llm.realtime_bridge import RealtimeSessionBridge


def make_bridge():
    bridge = RealtimeSessionBridge(
        cfg_getter=lambda: None, coord_space_getter=lambda: "norm1000",
        max_steps_getter=lambda: 10, latest_frame_getter=lambda: None,
        fresh_frame_capturer=AsyncMock(return_value=None), action_executor=AsyncMock(),
        event_emitter=AsyncMock(), label_setter=AsyncMock(),
        on_task_open=AsyncMock(), on_task_close=AsyncMock(), pcm24_to_16k=bytes,
    )
    bridge.provider = "openai_realtime"
    bridge._ws = AsyncMock()
    return bridge


async def receive(bridge, *messages):
    async def frames():
        for message in messages:
            yield json.dumps(message)
    await bridge._consume_openai_realtime(frames())


def test_barge_in_retains_new_audio_and_discards_late_commands():
    async def run():
        bridge = make_bridge()
        await receive(bridge,
            {"type": "response.created", "response": {"id": "old"}},
            {"type": "input_audio_buffer.speech_started", "item_id": "utterance"},
            {"type": "input_audio_buffer.speech_stopped", "item_id": "utterance"},
            {"type": "response.created", "response": {"id": "new"}},
            {"type": "response.text.delta", "response_id": "new", "delta": "click 10 "},
            {"type": "response.text.delta", "response_id": "old", "delta": "99 left\n"},
            {"type": "response.done", "response": {"id": "old", "status": "cancelled"}},
            {"type": "response.text.delta", "response_id": "new", "delta": "20 left\n"},
            {"type": "response.done", "response": {"id": "new", "status": "completed"}},
            {"type": "response.done", "response": {"id": "new", "status": "completed"}},
        )
        assert [bridge._exec_queue.get_nowait() for _ in range(2)] == ["click 10 20 left", None]
        assert bridge._exec_queue.empty()
        sent = [json.loads(c.args[0])["type"] for c in bridge._ws.send.await_args_list]
        assert "input_audio_buffer.clear" not in sent
        await bridge.cancel_current()
        assert json.loads(bridge._ws.send.await_args.args[0])["type"] == "input_audio_buffer.clear"
    asyncio.run(run())


@pytest.mark.parametrize("status", ["incomplete", "failed", "cancelled"])
def test_unfinished_response_never_commits_tail_or_reports_success(status):
    async def run():
        bridge = make_bridge()
        bridge._active_turn_opened_task = True
        await receive(bridge,
            {"type": "response.created", "response": {"id": "r"}},
            {"type": "response.text.delta", "response_id": "r", "delta": "click 10 2"},
            {"type": "response.done", "response": {"id": "r", "status": status}},
        )
        assert bridge._exec_queue.empty() and not bridge._line_buf
        assert bridge._close_task.await_args.args[0] != "completed"
    asyncio.run(run())


def test_interruption_during_capture_cannot_continue_old_task():
    async def run():
        bridge = make_bridge()
        bridge._turn_acted_gui = True
        bridge._get_latest_frame = Mock(return_value=Mock(seq=7))

        async def interrupt(seq):
            await bridge.cancel_current("barge_in")
            bridge._reset_turn_state(reset_steps=True)
            return None

        bridge._capture_fresh = interrupt
        await bridge._on_turn_finished()
        bridge._get_latest_frame.assert_called_once_with()
        assert not any("response.create" in c.args[0] for c in bridge._ws.send.await_args_list)
    asyncio.run(run())


def test_disconnect_drops_pending_commands_and_partial_line():
    async def run():
        bridge = make_bridge()
        bridge._active_turn_opened_task = True
        await receive(bridge,
            {"type": "response.created", "response": {"id": "old"}},
            {"type": "response.text.delta", "response_id": "old", "delta": "click 5 5 left\nclick 7 "},
        )
        await bridge._disconnect()
        bridge._close_task.assert_awaited_once_with("failed", "realtime_disconnected")
        bridge._ws = AsyncMock()
        bridge._reset_turn_state(reset_steps=True)
        await receive(bridge,
            {"type": "response.created", "response": {"id": "next"}},
            {"type": "response.text.delta", "response_id": "next", "delta": 'done "new"'},
            {"type": "response.done", "response": {"id": "next", "status": "completed"}},
        )
        assert bridge._exec_queue.get_nowait() == 'done "new"'
        assert bridge._exec_queue.get_nowait() is None and bridge._exec_queue.empty()
    asyncio.run(run())


def test_waiting_for_socket_discards_old_request_but_keeps_microphone():
    async def run():
        bridge = make_bridge()
        async with bridge._send_lock:
            request = asyncio.create_task(bridge._ws_send({"type": "response.create"}))
            audio = asyncio.create_task(bridge._ws_send({"type": "input_audio_buffer.append"}))
            await asyncio.sleep(0)
            bridge._invalidate_turn()
            bridge._reset_turn_state(reset_steps=True)
        assert not await request
        assert await audio
        bridge._ws.send.assert_awaited_once()
    asyncio.run(run())


def test_interrupted_prompt_does_not_start_response():
    async def run():
        bridge = make_bridge()
        async def interrupted_send(raw):
            bridge._invalidate_turn()
            bridge._reset_turn_state(reset_steps=True)
        bridge._ws.send.side_effect = interrupted_send
        assert not await bridge._request_openai_response([{"type": "input_text", "text": "old"}])
        bridge._ws.send.assert_awaited_once()
    asyncio.run(run())


def test_late_transcript_cannot_open_another_task():
    async def run():
        bridge = make_bridge()
        await receive(bridge,
            {"type": "input_audio_buffer.speech_started", "item_id": "current"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "previous", "transcript": "old"},
            {"type": "conversation.item.input_audio_transcription.completed",
             "item_id": "current", "transcript": "new"},
        )
        bridge._open_task.assert_awaited_once_with("new")
    asyncio.run(run())
