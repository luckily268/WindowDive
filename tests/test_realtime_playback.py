"""Duplex output tests use a fake PortAudio device and synthetic PCM."""

import asyncio
import base64
import json
import queue
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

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


@pytest.mark.parametrize('gain', [.5, -.5])
def test_delayed_echo_keeps_quiet_barge_in(gain):
    rng = np.random.default_rng(44)
    played = rng.integers(-12000, 12000, RATE // 2, dtype='<i2')
    near = rng.integers(-1200, 1200, BLOCK, dtype='<i2')
    player = RealtimePlayback(lambda: True, lambda: None)
    player._reference = played.tobytes()
    player._last_write = time.monotonic()
    echo = (played[1811:1811 + len(near)] * gain).astype('<i2')
    assert player.filter_mic(echo.tobytes()) == bytes(near.nbytes)
    assert player.filter_mic(near.tobytes()) == near.tobytes()
    mixed = (echo + near).tobytes()
    result = np.frombuffer(player.filter_mic(mixed), '<i2').astype(float)
    assert np.linalg.norm(result - near) < .1 * np.linalg.norm(near)


@pytest.mark.parametrize('action', ['interrupt', 'revoke', 'close'])
def test_clear_during_resampling_prevents_stale_device_write(monkeypatch, action):
    live = True
    out = Output()
    out.resume.set()
    player = RealtimePlayback(lambda: live, lambda: None)
    old = b'\x01\x00' * (BLOCK // 2)
    fresh = bytes(BLOCK)
    player._pending.extend(old)

    def convert(data, *_):
        nonlocal live
        if data == old:
            if action == 'revoke':
                live = False
            else:
                player.clear(close=action == 'close')
            if action == 'interrupt':
                player._pending.extend(fresh)
        else:
            out.write = lambda block: (out.writes.append(block), player.clear(close=True))
        return data

    monkeypatch.setattr('skydive_agent.audio.playback.resample_pcm16', convert)
    player._play(out, RATE)
    assert out.writes == ([fresh] if action == 'interrupt' else [])
    assert not player._reference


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


@pytest.mark.parametrize('case', ['boundary', 'delayed_gate', 'full_queue', 'no_clock', 'bad_adc'])
def test_wake_capture_boundary(tmp_path, monkeypatch, record_property, case):
    import websockets
    from unittest.mock import Mock
    from windows import miniskydive_win as windows

    cls = windows.MiniSkydiveWindowsClient
    client = cls.__new__(cls)
    client._teaching_only = False
    client.ws_url = 'ws://127.0.0.1:1/v1/session'
    client.ui_queue, client.stop_flag = queue.Queue(), threading.Event()
    client._hydrate_saved_settings_to_backend = client._sync_runtime_config_from_backend = lambda: None
    client._read_panel_settings = lambda: None
    client.live_on = client.standby = False
    client._want_standby = client.wake_word = True
    client.reasoning_mode, client.panel = 'auto', Mock(review_mode='default')
    client.voice_profile = SimpleNamespace(recording=tmp_path / 'recording')
    client.screen_w = client.screen_h = 1
    streams, received, gates = [], [], []
    busy, release = asyncio.Event(), asyncio.Event()
    old, fresh = b'aa' * 480, b'bb' * 480
    new_epoch = b'B' * 16
    reopen = case in ('no_clock', 'bad_adc')

    class Input:
        def __init__(self, callback, **kwargs):
            self.callback = callback
            self.time = 0 if case == 'no_clock' else 10.0

        def __enter__(self):
            streams.append(self)
            return self

        def __exit__(self, *_):
            pass

        def feed(self, pcm, start):
            self.callback(pcm, len(pcm)//2, SimpleNamespace(inputBufferAdcTime=start, currentTime=start+.04), None)

    class Gate:
        def __init__(self, profile):
            gates.append(self)

        async def feed(self, pcm):
            if case in ('delayed_gate', 'full_queue') and not busy.is_set():
                busy.set()
                await release.wait()
            return pcm

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            client.stop_flag.set()

        async def send(self, raw):
            if isinstance(raw, bytes):
                received.append(raw[windows.MEDIA_HEADER.size:])

        async def __aiter__(self):
            yield json.dumps(dict(type='session.created', session='active', data=dict(live_audio_epoch=True)))
            yield json.dumps(dict(type='live.state', session='active', data=dict(standby=True, mic_request=0, audio_epoch='41'*16)))
            while not streams:
                await asyncio.sleep(.001)
            if case in ('delayed_gate', 'full_queue'):
                streams[0].feed(old*2, 9.9)
                await busy.wait()
            if case == 'full_queue':
                for i in range(100):
                    streams[0].feed(old*2, 9.9)
                await asyncio.sleep(0)
            streams[0].feed(old*2, 9.94)
            yield json.dumps(dict(type='live.state', session='previous', data=dict(on=True, awakened=True,
                                                                                 mic_request=0, audio_epoch='43'*16)))
            yield json.dumps(dict(type='live.state', session='active', data=dict(on=True, awakened=True, mic_request=0,
                                                               audio_epoch=new_epoch.hex())))
            if not reopen:
                # The callback arrives after wake but the device recorded it before wake.
                streams[0].callback(old*2, 960, SimpleNamespace(inputBufferAdcTime=9.94, currentTime=10.02), None)
            streams[0].feed(old + fresh, float('nan') if case == 'bad_adc' else 9.98)
            release.set()
            await asyncio.sleep(.06)
            streams[-1].feed(fresh*2, 10.02)
            await asyncio.sleep(.05)

    monkeypatch.setattr(windows, 'VoiceGate', Gate)
    monkeypatch.setattr(windows, '_ensure_loopback_no_proxy', lambda: None)
    monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(RawInputStream=Input))
    monkeypatch.setattr(websockets, 'connect', lambda *a, **k: Socket())
    asyncio.run(asyncio.wait_for(client._network_main(), 3))
    record_property('opens', len(streams))
    record_property('fresh_samples', sum(packet[16:].count(b'bb') for packet in received))
    record_property('stale_samples', sum(packet[16:].count(b'aa') for packet in received))
    assert len(gates) >= 2
    assert len(streams) == (2 if reopen else 1)
    assert all(packet[:16] == new_epoch and b'aa' not in packet for packet in received)
    samples = b''.join(packet[16:] for packet in received)
    assert samples == (fresh*2 if reopen else fresh*3)


@pytest.mark.parametrize('epochs', [False, True])
def test_voice_bar_routes_audio_only_during_opt_in_and_clears_on_exit(monkeypatch, epochs):
    import websockets
    from windows import miniskydive_win as windows

    cls = windows.MiniSkydiveWindowsClient
    client = cls.__new__(cls)
    client._teaching_only = False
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
            reply = json.dumps({"type": "live.audio", "session": "active", "data": packet})
            yield reply  # No handshake yet.
            if epochs:
                def emit(kind, **data):
                    return json.dumps(dict(type=kind, session='active', data=data))
                client._duplex_consent = {'minicpm': True}
                yield emit('session.created', local_capture=True, live_audio_epoch=True, live_output_epoch=True)
                old, new = '11' * 16, '22' * 16
                yield emit('live.state', on=True, mic_request=0, audio_epoch=old)
                yield emit('say.preview', voice_reply=True, text='queued', audio_epoch=old)
                client._mic_generation = 2
                yield emit('live.state', on=True, mic_request=2, audio_epoch=new)
                for token in (old, None, new):
                    tags = dict(audio_epoch=token) if token else {}
                    yield emit('live.audio', **packet, **tags)
                    yield emit('live.audio.clear', **tags)
                    yield emit('say.preview', voice_reply=True, text='preview', **tags)
                    yield emit('say', voice_reply=True, text='final', **tags)
                yield emit('say', text='task')
                queued = []
                while not client.ui_queue.empty():
                    item = client.ui_queue.get_nowait()
                    if item[0] in ('voice.output', 'say', 'say.preview'):
                        queued.append(item)
                for item in queued:
                    client.ui_queue.put(item)
                # Exercise a second rollover while the UI thread is delayed.
                yield emit('say', voice_reply=True, text='queued', audio_epoch=new)
                client._mic_generation = 4
                yield emit('live.state', on=True, mic_request=4, audio_epoch='33'*16)
                yield emit('say', voice_reply=True, text='current', audio_epoch='33'*16)
                yield emit('say', text='task')
                client._ink_items = client._cursor_item_ids = client._caption_ids = []
                client._check_mic_idle = client._apply_live_state = lambda *a, **kw: None
                client.root = SimpleNamespace(after=lambda *args: None)
                client._show_caption = lambda text, ms: events.append(('caption', text))
                client._ui_tick()
                return
            yield '{"type":"session.created","session":"active","data":{"local_capture":true}}'
            yield reply
            client._duplex_consent = {"minicpm": True}
            yield json.dumps({"type": "live.audio", "session": "previous", "data": packet})
            yield json.dumps({"type": "live.audio", "data": packet})
            yield '{"type":"live.audio.clear","session":"previous"}'
            yield '{"type":"live.state","session":"previous","data":{"on":false}}'
            yield '{"type":"say.preview","session":"previous","data":{"text":"old"}}'
            yield '{"type":"say","session":"previous","data":{"text":"old"}}'
            yield reply
            yield '{"type":"live.audio.clear","session":"active"}'
            yield '{"type":"live.state","session":"active","data":{"on":false}}'
            yield reply

    monkeypatch.setattr(windows, "_ensure_loopback_no_proxy", lambda: None)
    monkeypatch.setattr(windows, "RealtimePlayback", Speaker)
    monkeypatch.setattr(websockets, "connect", lambda *a, **k: Socket())
    asyncio.run(client._network_main())
    if epochs:
        assert [e[2].get('audio_epoch') for e in events if e[0] == 'audio'] == ['22'*16]
        assert [e[1] for e in events if e[0] == 'caption'] == ['task', 'current', 'task']
        assert [e for e in events if e[0] == 'clear'] == [('clear', False)] * 3 + [('clear', True)]
        return
    assert not any(kind in ('say', 'say.preview') for kind, _ in client.ui_queue.queue)
    assert events == [
        ("audio", False, packet), ("audio", True, packet),
        ("clear", False), ("clear", False), ("audio", False, packet), ("clear", True),
    ]
