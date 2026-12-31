"""Duplex output tests use a fake PortAudio device and synthetic PCM."""

import asyncio
import base64
import json
import queue
import sys
import threading
from types import SimpleNamespace

import numpy as np

from skydive_agent.audio.playback import BLOCK, MAX_PENDING, RATE, RealtimePlayback


def audio(pcm):
    return {"pcm": base64.b64encode(pcm).decode("ascii"), "sample_rate": RATE}


class Output:
    def __init__(self):
        self.writes = []
        self.played = threading.Event()
        self.resume = threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def write(self, data):
        self.writes.append(data)
        self.played.set()
        self.resume.wait(2)


def test_realtime_audio_standby_and_bad_data_do_not_open_device():
    live = False
    player = RealtimePlayback(lambda: live, lambda: None)
    player.submit(audio(bytes(BLOCK)))
    live = True
    for event in ({}, {"pcm": "*"}, audio(b"x"), audio(bytes(MAX_PENDING + 2)),
                  {**audio(bytes(BLOCK)), "sample_rate": 8_000}):
        player.submit(event)
    assert player._worker is None
    player.clear(close=True)
    player.submit(audio(bytes(BLOCK)))
    assert player._worker is None


def test_realtime_audio_interrupt_discards_pending_and_preserves_barge_in(monkeypatch):
    out = Output()
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawOutputStream=lambda **kw: out))
    errors = []
    player = RealtimePlayback(lambda: True, lambda: errors.append(1))
    data = np.random.default_rng(11).integers(-5000, 5000, BLOCK, dtype="<i2")
    try:
        player.submit(audio(data.tobytes()))
        assert out.played.wait(2)
        assert out.writes == [data.tobytes()[:BLOCK]]
        echo = (data[:BLOCK // 2] // 2).tobytes()
        assert player.filter_mic(echo) == bytes(BLOCK)
        distinct = data[BLOCK // 2:].tobytes()
        assert player.filter_mic(distinct) == distinct
        player.clear()
        out.played.clear()
        fresh = bytes(BLOCK)
        player.submit(audio(fresh))
        out.resume.set()
        assert out.played.wait(2)
    finally:
        out.resume.set()
        player.clear(close=True)
        player._worker.join(2)
    assert not player._worker.is_alive()
    assert out.writes == [data.tobytes()[:BLOCK], fresh]
    assert errors == []


def test_realtime_audio_retries_common_device_rates(monkeypatch):
    out = Output()
    rates = []

    def create(**kwargs):
        rates.append(kwargs["samplerate"])
        if rates[-1] == RATE:
            raise ValueError("24 kHz unavailable")
        return out

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(RawOutputStream=create))
    player = RealtimePlayback(lambda: True, lambda: None)
    try:
        player.submit(audio(bytes(BLOCK)))
        assert out.played.wait(2)
        assert rates == [RATE, 48_000]
        assert out.writes == [bytes(2 * BLOCK)]
    finally:
        player.clear(close=True)
        out.resume.set()
        player._worker.join(2)


def test_realtime_audio_missing_device_notifies_once(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    errors = []
    player = RealtimePlayback(lambda: True, lambda: errors.append(1))
    player.submit(audio(bytes(BLOCK)))
    player._worker.join(2)
    player.submit(audio(bytes(BLOCK)))
    assert errors == [1]
    assert not player._pending


def test_voice_bar_routes_audio_only_during_opt_in_and_clears_on_exit(monkeypatch):
    import websockets
    from windows import miniskydive_win as windows

    cls = windows.MiniSkydiveWindowsClient
    client = cls.__new__(cls)
    client.ws_url = "ws://127.0.0.1:1/v1/session"
    client.ui_queue, client.stop_flag = queue.Queue(), threading.Event()
    client._hydrate_saved_settings_to_backend = client._sync_runtime_config_from_backend = lambda: None
    client.live_on, client.panel, client.reasoning_mode = True, None, "auto"
    client.screen_w = client.screen_h = 1
    packet = audio(bytes(BLOCK))
    events = []

    class Speaker:
        def __init__(self, active, on_error):
            self.active = active

        def submit(self, data):
            events.append(("audio", self.active(), data))

        def clear(self, *, close=False):
            events.append(("clear", close))

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            client.stop_flag.set()

        async def send(self, payload):
            pass

        async def __aiter__(self):
            reply = json.dumps({"type": "live.audio", "data": packet})
            yield reply
            client._duplex_consent = {"minicpm": True}
            yield reply
            yield '{"type":"live.audio.clear"}'
            yield '{"type":"live.state","data":{"on":false}}'
            yield reply

    monkeypatch.setattr(windows, "_ensure_loopback_no_proxy", lambda: None)
    monkeypatch.setattr(windows, "RealtimePlayback", Speaker)
    monkeypatch.setattr(websockets, "connect", lambda *a, **k: Socket())
    asyncio.run(client._network_main())
    assert events == [
        ("audio", False, packet), ("audio", True, packet),
        ("clear", False), ("clear", False), ("audio", False, packet), ("clear", True),
    ]
