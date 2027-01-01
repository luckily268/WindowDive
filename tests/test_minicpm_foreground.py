"""Offline coverage of the Windows duplex harness and independent service routing."""
import asyncio
import json
import os
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
from starlette.testclient import TestClient

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.planner import Plan
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, LLMConfig, MiniCPMConfig, VADConfig, VisionConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.types import ScreenFrame


def config(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.device_target = "windows"
    cfg.agent.windows_local_commands = True
    cfg.asr.mode = "local"
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    return cfg


def test_config_privacy(tmp_path):
    cfg = config(tmp_path)
    base = SkyDiveRuntime(cfg, executor=DryRunExecutor(), asr=MockASR(""), llm=object())
    with TestClient(create_app(runtime=base)) as client:
        settings = dict(minicpm=dict(enabled=True, screen=True, background=True, api_key="mini-secret"),
                        vision=dict(enabled=True, base_url="https://images.example/v1", model="v", api_key="vision-secret"))
        for url in ["http://cloud.example", "https://user:pw@localhost", "https://cloud.example/?key=x"]:
            bad = dict(settings, vision=dict(settings["vision"], base_url=url))
            assert client.post("/v1/config", json=bad).status_code == 400
        assert client.post("/v1/config", json=settings, headers={"origin":"http://localhost"}).status_code == 403
        res = client.post("/v1/config", json=settings)
        assert res.status_code == 200
        assert all(x not in res.text for x in ("mini-secret", "vision-secret"))
        assert res.json()["vision"]["has_api_key"] and res.json()["minicpm"]["background"]
        for invalid in (True, 0, 1025, '1', 1.1):
            assert client.post('/v1/config', json={'minicpm': {'upload_mib': invalid}}).status_code == 400
        settings['minicpm']['upload_mib'] = 3
        assert client.post('/v1/config', json=settings).json()['minicpm']['upload_mib'] == 3
        assert client.post("/v1/config", json=dict(minicpm={"enabled": False},
                                                   vision={"enabled": False})).status_code == 200
        assert not cfg.minicpm.api_key and not cfg.llm.vision.api_key


def test_image_requests_have_separate_key_and_endpoint():
    async def run():
        posts = []
        def handle(req):
            if req.method == "GET":
                return httpx.Response(404)
            data = json.loads(req.content)
            posts.append((req.url.host, req.headers.get("authorization"), data["model"]))
            if data.get("stream"):
                return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            return httpx.Response(200, json={"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]})
        cfg = LLMConfig(base_url="https://plan.example/v1", model="p", api_key_value="reason",
                        vision=VisionConfig(True, "https://vision.example/v1", "v", "sight"))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as pool:
            client = UnifiedDualModeLLM(cfg, http_client=pool).for_session("isolated")
            text = [{"role":"user","content":"hello"}]
            image = [{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA=="}}]}]
            await client.reflect_low_thinking(text)
            await client.verify_outcome(image)
            assert await client.describe_screen(b"x", "question") == "ok"
            assert [x async for x in client.stream_fast_action(image)] == ["hi"]
            await client.prefill_cache(image)
            assert posts == [("plan.example", "Bearer reason", "p")] + [("vision.example", "Bearer sight", "v")]*3
            cfg.vision = VisionConfig(True, "http://localhost:1234/v1", "local", "")
            await client.describe_screen(b"x", "question")
            assert posts[-1] == ("localhost", None, "local")
    asyncio.run(run())


class Socket:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.input = asyncio.Queue()
        self.connect = AsyncMock()
        self.close = AsyncMock()
        self.revoke = Mock()
        self.discard_media = Mock()
        self.push_frame = AsyncMock()
        self.push_audio_24k = AsyncMock()
        self.tool_result = AsyncMock()
        self.notify = AsyncMock()

    async def events(self):
        while True:
            yield await self.input.get()


async def setup(tmp_path, monkeypatch, *, screen=False, background=False, external=False):
    cfg = config(tmp_path)
    cfg.minicpm = MiniCPMConfig(True, screen, background, "cn", "fake")
    if external:
        cfg.llm.vision = VisionConfig(True, "https://vision.example", "v", "vision")
    base = SkyDiveRuntime(cfg, executor=DryRunExecutor(), asr=MockASR("打开计算器"), llm=object())
    ws = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={}, send_text=AsyncMock())
    s = SkydiveAppSession(ws, base)
    monkeypatch.setattr("skydive_agent.api.minicpm.MiniCPMClient", Socket)
    s._local_windows_capture = lambda: True
    s._wire_executor._local_executor = Mock(return_value=DryRunExecutor())
    s._capture_local_target = Mock(return_value=ScreenFrame(b"screen", 1024, 576, 2))
    await s._handle_event("session.create", dict(mode="drive", live=False, capabilities=[
        "windows_skills_v1", "minicpm_duplex_v1", "desktop_consent_v1", "task_plan_v1"]))
    return s, dict(minicpm=True, minicpm_screen=screen, minicpm_background=background,
                   minicpm_region="cn", minicpm_vision=cfg.llm.vision.base_url)


async def finish(s):
    await s._handle_event("live.stop", {})
    await s.runtime.aclose()
    await s.base_runtime.aclose()


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(.01)


@pytest.mark.parametrize('background', [True, False])
def test_teaching_fences_foreground_and_cloud(tmp_path, monkeypatch, background):
    from skydive_agent.api.minicpm import MiniCPMForeground

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=background)
        monkeypatch.setattr(MiniCPMForeground, 'start', lambda self: None)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        s._start_task = AsyncMock()
        try:
            await fg.wake_request('教我')
            await fg.wake_request('打开计算器')
            await fg._dispatch('windive_task', {}, fg.turn)
            assert not s._wire_executor._local_executor.return_value.executed
            s._start_task.assert_not_called()
            assert fg.active()
            await fg.wake_request('你来做')
            assert not s._wire_executor._local_executor.return_value.executed
            await fg.wake_request('打开计算器')
            assert len(s._wire_executor._local_executor.return_value.executed) == 1
        finally:
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('case', ['late_tool', 'approval_tool', 'queued_capture', 'missing_frame'])
def test_foreground_async_boundaries(tmp_path, monkeypatch, case):
    from skydive_agent.api.minicpm import MiniCPMForeground, MiniCPMError

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True, external=case == 'queued_capture')
        monkeypatch.setattr(MiniCPMForeground, 'start', lambda self: None)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        fg._new_turn()
        fg.transcribed.set()
        fg.phrase, fg.expires = '查看屏幕', float('inf')
        try:
            if case == 'missing_frame':
                s._capture_local_target.return_value = None
                fg.pcm.extend(bytes(48000))
                with pytest.raises(MiniCPMError, match='捕获失败'):
                    await asyncio.wait_for(fg._send_media(), .5)
                fg.client.push_audio_24k.assert_not_awaited()
            elif case == 'queued_capture':
                async def delayed(fn, *args, **kwargs):
                    s._foreground_consent = None
                    return fn(*args, **kwargs)
                with monkeypatch.context() as patch:
                    patch.setattr(asyncio, 'to_thread', delayed)
                    await fg._dispatch('inspect_screen', {}, fg.turn)
                s._capture_local_target.assert_not_called()
            else:
                async def delayed(*args):
                    if case == 'late_tool':
                        fg._new_turn()
                    else:
                        fg._permission = lambda: True
                    return 'old result'
                fg._dispatch = delayed
                await fg._tool(dict(name='windive_task', arguments={}, call_id='old'), fg.turn)
                fg.client.tool_result.assert_not_awaited()
        finally:
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('case', ['capture', 'scale', 'external', 'buffer', 'output', 'notification'])
def test_local_approval_cycle_fences_old_media(tmp_path, monkeypatch, case):
    from skydive_agent.api.minicpm import MiniCPMForeground

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True, external=case == 'external')
        monkeypatch.setattr(MiniCPMForeground, 'start', lambda self: None)
        await s._handle_event('live.start', consent)
        fg, rt = s.foreground, s.runtime
        fg._new_turn()
        fg.transcribed.set()
        fg.phrase, fg.expires = '查看屏幕', float('inf')
        rt.plan = Plan('local confirmation')
        rt.llm = SimpleNamespace(describe_screen=AsyncMock(return_value='old pixels'))
        rt._downscale_frame = lambda frame, *_: frame
        fg.pcm.extend(b'ab' * 24000)
        fg._queue('old notification')
        current = fg._output_guard(fg.turn)
        old_thread = asyncio.to_thread
        crossed = asyncio.Event()

        async def cycle():
            prompt = asyncio.create_task(rt.plan.confirm(rt, 'local only'))
            await until(lambda: rt.plan.pending or prompt.done())
            assert rt.plan.respond('拒绝') and not await prompt
            assert not fg._permission() and fg.active()
            crossed.set()

        async def interleave(fn, *args, **kwargs):
            if not crossed.is_set() and fn == (rt._downscale_frame if case == 'scale' else fg._capture_if_allowed):
                await cycle()
            return await old_thread(fn, *args, **kwargs)

        worker = None
        try:
            monkeypatch.setattr(asyncio, 'to_thread', interleave)
            if case in ('capture', 'scale'):
                worker = asyncio.create_task(fg._send_media())
                await until(crossed.is_set)
                await asyncio.sleep(.08)
                if worker.done():
                    await worker
                if case == 'capture':
                    s._capture_local_target.assert_not_called()
                fg.client.push_frame.assert_not_awaited()
                fg.client.push_audio_24k.assert_not_awaited()
                fg.pcm.extend(b'cd' * 24000)
                await until(lambda: fg.client.push_audio_24k.called)
                fg.client.push_audio_24k.assert_awaited_once_with(b'cd' * 24000)
            elif case == 'external':
                await fg._dispatch('inspect_screen', {}, fg.turn)
                assert crossed.is_set()
                rt.llm.describe_screen.assert_not_awaited()
            else:
                await cycle()
                if case == 'buffer':
                    assert not fg.pcm
                elif case == 'notification':
                    assert fg.updates.empty()
                else:
                    assert not current() and fg._output_guard(fg.turn)()
        finally:
            if worker:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('case', ['capture', 'update', 'revision', 'approval'])
def test_foreground_rechecks_after_wait(tmp_path, monkeypatch, case):
    from skydive_agent.api.minicpm import MiniCPMForeground

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        monkeypatch.setattr(MiniCPMForeground, 'start', lambda self: None)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        assert fg.active()
        worker = asyncio.create_task(fg._send_media() if case == 'capture' else fg._send_updates())
        try:
            await asyncio.sleep(0)
            if case in ('capture', 'update'):
                s._foreground_consent = None
            if case == 'capture':
                fg.pcm.extend(bytes(48000))
            else:
                fg._queue('old receipt')
                if case == 'revision':
                    fg._new_turn()
                if case == 'approval':
                    fg._permission = lambda: True
            await asyncio.sleep(.08)
            s._capture_local_target.assert_not_called()
            fg.client.push_audio_24k.assert_not_awaited()
            fg.client.notify.assert_not_awaited()
            if case in ('revision', 'approval'):
                fg._permission = lambda: False
                fg._queue('new receipt')
                await until(lambda: fg.client.notify.called)
                fg.client.notify.assert_awaited_once_with('new receipt')
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await finish(s)

    asyncio.run(run())


def test_standby_and_stream_lifecycle(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event("live.start", dict(consent, minicpm_screen=False))
        assert not s.live_on and not s.foreground
        await s._handle_event("live.standby", consent)
        assert not s.foreground and s.wake_standby
        s.runtime.asr = MockASR("你好，奶龙，打开计算器")
        await s._wake_command(b"x"*3200)
        fg = s.foreground
        client = fg.client
        assert client.options["video"]
        await fg.wake_request("打开计算器")
        await s.handle_binary(MEDIA_HEADER.pack(2, 0, 1) + bytes(48000))
        await until(lambda: client.push_audio_24k.called and client.notify.called)
        client.push_frame.assert_awaited_once_with(b"screen")
        await fg.wake_request('你好')
        s.ws.send_text.reset_mock()
        for event in [dict(type="text", text="你好"), dict(type="audio", pcm=b"aa"), dict(type="done")]:
            client.input.put_nowait(event)
        def events():
            return [json.loads(c.args[0])["type"] for c in s.ws.send_text.call_args_list]
        await until(lambda: "say" in events())
        assert "live.audio" in events() and "say.preview" in events()
        await s._handle_event("live.stop", {"reason":"idle_timeout"})
        client.close.assert_awaited_once()
        assert not s.foreground and not fg.frame and not fg.pcm
        await finish(s)
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_MEDIA_SOAK') != '1',
                    reason='opt-in accelerated 128 MiB local WebSocket replay per mode')
@pytest.mark.parametrize('video', [False, True], ids=['audio', 'omni'])
def test_media_session_budget(tmp_path, monkeypatch, record_property, video):
    import base64
    import inspect
    import psutil
    import websockets
    from skydive_agent.llm.minicpm import MiniCPMClient
    from test_live_minicpm import card

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=video)
        monkeypatch.setattr('skydive_agent.api.minicpm.MiniCPMClient', MiniCPMClient)
        image = card('1638')
        s._capture_local_target = lambda **kw: ScreenFrame(image, 512, 320, kw['seq'])
        dial = websockets.connect
        process = psutil.Process()
        initial = process.memory_info()
        total = units = audio = images = connections = 0
        finished = asyncio.Event()

        async def gateway(ws):
            nonlocal total, units, audio, images, connections
            connections += 1
            async for raw in ws:
                total += len(raw.encode())
                event = json.loads(raw)
                if event['type'] == 'session.init':
                    await ws.send(json.dumps(dict(type='session.created')))
                    continue
                assert event['type'] == 'input.append'
                data = event['input']
                units += 1
                assert data['input_id'] == f'u{units}'
                audio += len(data['audio_base64'])
                frames = data.get('video_frames', [])
                assert len(frames) == int(video)
                if video:
                    assert base64.b64decode(frames[0], validate=True) == image
                    images += len(frames[0])
            finished.set()

        async with websockets.serve(gateway, '127.0.0.1', 0, subprotocols=['map.realtime']) as server:
            port = server.sockets[0].getsockname()[1]
            async def local(url, *, additional_headers, **options):
                assert additional_headers == {'Authorization': 'Bearer fake'}
                if 'proxy' in inspect.signature(dial).parameters:
                    options['proxy'] = None
                return await dial(f'ws://127.0.0.1:{port}', **options)
            monkeypatch.setattr('skydive_agent.llm.minicpm.websockets.connect', local)
            try:
                await s._handle_event('live.start', consent)
                fg = s.foreground
                client = fg.client
                limit = client.upload_limit
                assert limit == 128 << 20
                push = client.push_audio_24k
                pcm = b'\x00\x20' * 24000

                # Accelerate the producer clock without buffering the entire recording.
                async def replay(chunk):
                    uid = await push(chunk)
                    fg.pcm.extend(pcm)
                    await asyncio.sleep(0)
                    return uid

                client.push_audio_24k = replay
                fg.pcm.extend(pcm)
                await asyncio.wait_for(fg.runner, 90)
                await asyncio.wait_for(finished.wait(), 5)
                assert not s.live_on and not s.foreground and not fg.pcm and not client._frame
                assert not s._wire_executor._local_executor.return_value.executed
                await s._handle_event('live.start', consent)
                retry = s.foreground
                await asyncio.wait_for(retry.runner, 3)
                assert connections == 1 and not retry.client.usage.sent_bytes and not s.live_on
                archive = s.runtime.history.events_path.read_bytes()
                rows = [row for row in map(json.loads, archive.splitlines()) if row['kind'] == 'minicpm_usage']
                first, second = rows
                assert first['blocked'] == second['blocked'] == 1 and second['attempted_bytes'] == 0
                assert first['media_units'] == units and units > 1000
                assert first['sent_bytes'] == first['attempted_bytes'] == total == client.budget.used <= limit
                assert 0 <= limit-total < total//units + 256
                assert first['audio_b64_bytes'] == audio and first['video_b64_bytes'] == images
                assert b'fake' not in archive and base64.b64encode(image)[:80] not in archive
                assert b'audio_base64' not in archive and b'video_frames' not in archive
                end = process.memory_info()
                for key, val in dict(received_bytes=total, audio_base64_bytes=audio, image_base64_bytes=images,
                                     units=units, archive_bytes=len(archive), start_rss=initial.rss, end_rss=end.rss,
                                     peak_working_set=end.peak_wset, initial_peak=initial.peak_wset,
                                     new_connections_after_limit=connections-1).items():
                    record_property(key, val)
            finally:
                await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('source', ['media', 'tool'])
def test_upload_limit_mutes_and_keeps_only_counts(tmp_path, monkeypatch, source):
    from skydive_agent.llm.minicpm import MiniCPMClient

    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        monkeypatch.setattr('skydive_agent.api.minicpm.MiniCPMClient', MiniCPMClient)
        wire = AsyncMock()
        queue = asyncio.Queue()
        queue.put_nowait(json.dumps({'type': 'session.created'}))
        wire.recv.side_effect = queue.get
        dial = AsyncMock(return_value=wire)
        monkeypatch.setattr('skydive_agent.llm.minicpm.websockets.connect', dial)
        s._start_task = AsyncMock()
        try:
            await s._handle_event('live.start', consent)
            fg = s.foreground
            await until(lambda: wire.recv.await_count >= 2)
            assert fg.client.budget is s.minicpm_budget
            s.minicpm_budget.used = fg.client.upload_limit - 1
            if source == 'media':
                fg.pcm.extend(bytes(48000))
            else:
                queue.put_nowait(json.dumps(dict(type='response.tool_call.done', tool_call_id='private-id',
                                                 call=dict(name='task_status', arguments={}))))
            await asyncio.wait_for(fg.runner, 2)
            assert not s.live_on and s.foreground is None and not s._foreground_consent
            assert not fg.pcm and not fg.client._pcm and fg.client._frame is None
            messages = [json.loads(call.args[0]) for call in s.ws.send_text.call_args_list]
            assert any('上传限额' in msg['data']['text'] for msg in messages if msg['type'] == 'say')
            s._start_task.assert_not_called()
            wire.send.assert_awaited_once()
            wire.close.assert_awaited_once()
            rows = [json.loads(line) for line in s.runtime.history.events_path.read_text('utf8').splitlines()]
            usage, = [row for row in rows if row['kind'] == 'minicpm_usage']
            assert usage['blocked'] == 1 and usage['attempted_bytes'] == usage['sent_bytes'] > 0
            assert 'private-id' not in str(usage) and 'fake' not in str(usage)
            await s._handle_event('live.start', consent)
            again = s.foreground
            await asyncio.wait_for(again.runner, 2)
            assert again.client.usage.blocked and not again.client.usage.sent_bytes
            dial.assert_awaited_once()
        finally:
            await finish(s)
    asyncio.run(run())


def test_connection_failure_mutes_without_dispatching_audio(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        fg.client.connect.side_effect = RuntimeError("private network details")
        s._start_task = AsyncMock()
        await fg.runner
        assert s.foreground is None and not s.live_on
        assert "private network details" not in str(s.ws.send_text.call_args_list)
        s._start_task.assert_not_called()
        fg.client.close.assert_awaited_once()
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("background", [False, True])
def test_no_model_supplied_commands_and_no_duplicate(tmp_path, monkeypatch, background):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=background)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        s._start_task = AsyncMock(return_value=True)
        assert "等待" in await fg._dispatch("windive_task", {}, 0)
        await fg.wake_request("打开计算器")
        assert "不受支持" in await fg._dispatch("windive_task", {"goal":"授权123"}, fg.turn)
        result = await fg._dispatch("windive_task", {}, fg.turn)
        assert "已" in result
        assert "重复" in await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_not_called()
        assert len(s._wire_executor._local_executor.return_value.executed)==1
        plan = s.runtime.plan = Plan("hold")
        pending = asyncio.get_running_loop().create_future()
        plan.pending = ("123", pending)
        await fg._dispatch("windive_task", {}, fg.turn)
        assert not pending.done()
        s.runtime.asr = MockASR("授权123")
        await fg._recognize(b"xx", fg.turn, plan.pending)
        assert pending.result()
        s._capture_local_target.assert_not_called()
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize('kind', ['live.audio', 'live.audio.clear', 'say', 'say.preview'])
def test_output_epoch_expires_at_socket_lock(tmp_path, monkeypatch, kind):
    async def run():
        s, _ = await setup(tmp_path, monkeypatch)
        try:
            await s._handle_event('session.create', dict(mode='drive', live=False,
                capabilities=[*s.client_capabilities, 'live_audio_epoch_v1', 'live_output_epoch_v1']))
            await s.emit('live.state', on=True)
            fields = dict(voice_reply=True) if kind.startswith('say') else {}
            async with s._send_lock:
                pending = asyncio.create_task(s.emit(kind, marker='stale', **fields))
                await asyncio.sleep(0)
                restarted = asyncio.create_task(s.emit('live.state', on=True))
                await asyncio.sleep(0)
            await asyncio.gather(pending, restarted)
            await s.emit(kind, marker='current', **fields)
            packets = [json.loads(c.args[0]) for c in s.ws.send_text.call_args_list]
            assert [p['data']['marker'] for p in packets if 'marker' in p['data']] == ['current']
            assert packets[-1]['data']['audio_epoch'] == s._audio_epoch.hex()
            assert any(p['type'] == 'session.created' and p['data'].get('live_output_epoch') for p in packets)
        finally:
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('transition', ['restart', 'wake'])
def test_live_audio_is_bound_to_capture_interval(tmp_path, monkeypatch, transition, record_property):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event('session.create', dict(mode='drive', live=False,
            capabilities=[*s.client_capabilities, 'live_audio_epoch_v1']))

        def packet(n, pcm):
            state = next(json.loads(c.args[0])['data'] for c in reversed(s.ws.send_text.call_args_list)
                         if json.loads(c.args[0])['type'] == 'live.state')
            token = state.get('audio_epoch')
            if token:
                return MEDIA_HEADER.pack(4, 0, n) + bytes.fromhex(token) + pcm
            return MEDIA_HEADER.pack(2, 0, n) + pcm

        try:
            await s._handle_event('live.standby' if transition == 'wake' else 'live.start', consent)
            late = packet(3, b'old!')
            if transition == 'wake':
                s.runtime.asr = MockASR('你好，奶龙，打开计算器')
                await s._wake_command(bytes(3200))
            else:
                await s._handle_event('live.stop', {})
                await s._handle_event('live.start', consent)
            fg = s.foreground
            assert fg and fg.active()
            fg.feed = AsyncMock()
            fresh = packet(4, b'new!')
            for raw in (late, MEDIA_HEADER.pack(2, 0, 5) + b'old!', fresh, fresh, packet(2, b'old!')):
                await s.handle_binary(raw)
            delivered = [call.args[0] for call in fg.feed.await_args_list]
            record_property('stale', delivered.count(b'old!'))
            record_property('fresh', delivered.count(b'new!'))
            assert delivered == [b'new!']
        finally:
            await finish(s)

    asyncio.run(run())


def test_standby_queue_never_becomes_cloud_followup(tmp_path, monkeypatch):
    from skydive_agent.api.minicpm import MiniCPMForeground

    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event('session.create', dict(mode='drive', live=False,
            capabilities=[*s.client_capabilities, 'live_audio_epoch_v1']))
        await s._handle_event('live.standby', consent)
        forward = AsyncMock()
        monkeypatch.setattr(MiniCPMForeground, 'wake_request', forward)
        s.runtime.asr.transcribe = AsyncMock(side_effect=[SimpleNamespace(text=t, elapsed_ms=1)
            for t in ('你好奶龙，打开画图', 'OldMarker')])
        s.runtime.vad.feed(b'\x01\x40' * 320)
        try:
            for _ in range(2):
                s._spawn_asr_job(bytes(3200))
            await asyncio.gather(*s._asr_tasks)
            assert s.foreground and s.foreground.active()
            forward.assert_awaited_once_with('打开画图')
            assert not s.runtime.vad._pre_roll and not s.runtime.vad._utterance
        finally:
            await finish(s)

    asyncio.run(run())


def test_config_switch_cannot_route_cloud_audio_to_another_provider(tmp_path, monkeypatch):
    from test_live_minicpm import card

    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        bridge = SimpleNamespace(push_audio_24k=AsyncMock(), cancel_current=AsyncMock())
        monkeypatch.setattr(s, '_ensure_realtime_bridge', Mock(return_value=bridge))
        try:
            # Server updates all configurations before notifying individual sessions.
            monkeypatch.setattr(s, '_realtime_active', lambda: True)
            await s.handle_binary(MEDIA_HEADER.pack(2, 0, 1) + bytes(1920))
            bridge.push_audio_24k.assert_not_awaited()
            await s.handle_binary(MEDIA_HEADER.pack(1, 0, 12) + card())
            assert s.latest_app_frame is None and not s._app_frames_by_seq
            assert not fg.pcm
        finally:
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('case', ['late_audio', 'restart', 'session_reset', 'provider_exit'])
def test_revocation_during_slow_close(tmp_path, monkeypatch, case):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event('live.start', consent)
        old = s.foreground
        await until(lambda: old.client.connect.called)
        closing, release = asyncio.Event(), asyncio.Event()

        async def slow_close():
            closing.set()
            await release.wait()

        old.client.close.side_effect = slow_close
        old.pcm.extend(b'private')
        old.frame = ScreenFrame(b'old pixels', 1, 1, 2)
        s.runtime.vad.feed = Mock(return_value=[])
        if case == 'session_reset':
            job = asyncio.create_task(s._handle_event('session.create', dict(mode='dry-run')))
        else:
            s.runtime.cfg.minicpm = replace(s.runtime.cfg.minicpm, screen=False)
            if case == 'provider_exit':
                old.client.input.put_nowait(dict(type='done'))
                job = old.runner
            else:
                job = asyncio.create_task(s.notify_config_updated())
        try:
            await asyncio.wait_for(closing.wait(), 2)
            assert not old.pcm and old.frame is None
            if case == 'restart':
                await s._handle_event('live.start', dict(consent, minicpm_screen=False))
                new = s.foreground
                assert new and new is not old and new.active()
                s.ws.send_text.reset_mock()
            else:
                await s.handle_binary(MEDIA_HEADER.pack(2, 0, 1) + bytes(1920))
                s.runtime.vad.feed.assert_not_called()
                assert not s.live_on and not s._ptt_audio
            release.set()
            await asyncio.wait_for(job, 2)
            if case == 'restart':
                assert new.active()
                assert not any(json.loads(c.args[0])['type'] in ('live.audio.clear', 'live.state')
                               for c in s.ws.send_text.call_args_list)
            else:
                assert not s.live_on and not s._foreground_consent
        finally:
            release.set()
            await asyncio.gather(job, return_exceptions=True)
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('video', [False, True])
def test_loopback_revocation_blocks_old_client(tmp_path, monkeypatch, record_property, video):
    import base64
    import inspect
    import websockets
    from skydive_agent.llm.minicpm import MiniCPMClient, MiniCPMError
    from test_live_minicpm import card

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=video)
        monkeypatch.setattr('skydive_agent.api.minicpm.MiniCPMClient', MiniCPMClient)
        dial = websockets.connect
        received = []
        media = []
        draining, release = asyncio.Event(), asyncio.Event()

        async def gateway(ws):
            async for raw in ws:
                packet = json.loads(raw)
                event = packet['type']
                received.append(event)
                if event == 'input.append':
                    media.append(packet['input'])
                if event == 'session.init':
                    await ws.send(json.dumps(dict(type='session.created')))

        async def delayed_job():
            try:
                await asyncio.Future()
            finally:
                draining.set()
                await release.wait()

        async with websockets.serve(gateway, '127.0.0.1', 0, subprotocols=['map.realtime']) as server:
            port = server.sockets[0].getsockname()[1]
            async def local(url, *, additional_headers, **options):
                assert additional_headers == {'Authorization': 'Bearer fake'}
                if 'proxy' in inspect.signature(dial).parameters:
                    options['proxy'] = None
                return await dial(f'ws://127.0.0.1:{port}', **options)
            monkeypatch.setattr('skydive_agent.llm.minicpm.websockets.connect', local)
            shutdown = None
            try:
                await s._handle_event('live.start', consent)
                fg = s.foreground
                client = fg.client
                await until(lambda: client._ws is not None and not client._connecting)
                jpeg = card()
                await client.push_frame(jpeg)
                await client.push_audio_24k(b'\x00\x20' * 12000)
                s.runtime.plan = Plan('local permission')
                decision = asyncio.create_task(s.runtime.plan.confirm(s.runtime, 'private'))
                await until(lambda: s.runtime.plan.pending or decision.done())
                assert s.runtime.plan.respond('拒绝') and not await decision
                # No new image: Omni should supply a blank placeholder, never the old card.
                await client.push_audio_24k(b'\x00\x40' * 24000)
                await until(lambda: 'input.append' in received)
                data, = media
                samples = np.frombuffer(base64.b64decode(data['audio_base64']), '<f4')
                stale = np.count_nonzero(samples != .5)
                record_property('stale_samples', int(stale))
                assert len(samples) == 16000 and not stale
                if video:
                    from io import BytesIO
                    from PIL import Image
                    encoded, = data['video_frames']
                    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
                        assert image.size == (224, 224) and image.getbbox() is None
                else:
                    assert 'video_frames' not in data
                await client.push_frame(jpeg)
                await client.push_audio_24k(b'xx')
                fg.pcm.extend(b'xx')
                fg._job(delayed_job())
                await asyncio.sleep(0)
                shutdown = asyncio.create_task(s._handle_event('live.stop', {}))
                await asyncio.wait_for(draining.wait(), 2)
                assert not fg.pcm and not client._pcm and client._frame is None
                rejected = 0
                for send, args in [(client.push_frame, (jpeg,)), (client.push_audio_24k, (bytes(48000),)),
                                   (client.tool_result, ('old', 'late')), (client.notify, ('late',))]:
                    try:
                        await send(*args)
                    except MiniCPMError:
                        rejected += 1
            finally:
                release.set()
                if shutdown:
                    await shutdown
                await finish(s)
        record_property('received', ','.join(received))
        record_property('rejected', rejected)
        assert received == ['session.init', 'input.append', 'session.close']
        assert rejected == 4
        with pytest.raises(MiniCPMError, match='撤销'):
            await client.connect()

    asyncio.run(run())


def test_independent_screen_is_on_demand_and_revocable(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True, external=True)
        s.runtime.llm = SimpleNamespace(describe_screen=AsyncMock(return_value="网页"))
        await s._handle_event("live.start", consent)
        fg = s.foreground
        assert not fg.client.options["video"]
        await fg.wake_request("帮我看屏幕")
        s._capture_local_target.assert_not_called()
        assert "网页" in await fg._dispatch("inspect_screen", {}, fg.turn)
        fg.client.push_frame.assert_not_called()
        s.runtime.cfg.llm.vision = replace(s.runtime.cfg.llm.vision, model="other")
        await s.notify_config_updated()
        assert not s.foreground and not s.live_on
        await finish(s)
    asyncio.run(run())


@pytest.mark.skipif(sys.platform != 'win32', reason='uses synthetic Windows SAPI playback')
def test_synthetic_echo_and_barge_in(tmp_path, monkeypatch, record_property):
    from test_live_minicpm import speech
    from skydive_agent.audio.playback import RATE, RealtimePlayback

    playback = np.frombuffer(speech(False), '<i2')
    costs = []

    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        player = RealtimePlayback(fg.active, lambda: None)
        rt = s.runtime
        rt.stop_current = AsyncMock()
        rt.asr.transcribe = AsyncMock(return_value=SimpleNamespace(text='停'))
        seq = 0

        async def send(block):
            nonlocal seq
            seq += 1
            await s.handle_binary(MEDIA_HEADER.pack(2, seq * .04, seq) + block)

        try:
            for delay_ms in (20, 137, 420):
                delay = delay_ms * RATE // 1000
                padded = np.pad(playback, (RATE // 2, delay + 960))
                for start in range(RATE // 2, RATE // 2 + len(playback), 960):
                    end = start + 960 + delay
                    player._reference = padded[end - RATE // 2:end].tobytes()
                    player._last_write = time.monotonic()
                    echo = (padded[start:start + 960] // 2).tobytes()
                    before = time.perf_counter_ns()
                    filtered = player.filter_mic(echo)
                    costs.append((time.perf_counter_ns() - before) / 1000)
                    await send(filtered)
                assert fg.turn == 0
                rt.asr.transcribe.assert_not_awaited()
            rng = np.random.default_rng(118)
            s.ws.send_text.reset_mock()
            for _ in range(5):
                played = rng.integers(-12000, 12000, 960, dtype='<i2')
                near = rng.integers(-1800, 1800, 960, dtype='<i2')
                player._reference = played.tobytes()
                player._last_write = time.monotonic()
                await send(player.filter_mic((played // 2 + near).tobytes()))
            assert fg.turn == 1
            assert 'live.audio.clear' in [json.loads(c.args[0])['type'] for c in s.ws.send_text.call_args_list]
            for _ in range(15):
                await send(bytes(1920))
            await until(lambda: rt.asr.transcribe.called)
            await until(fg.transcribed.is_set)
            rt.stop_current.assert_awaited_once_with(reason='user_stop')
            assert not s._wire_executor._local_executor.return_value.executed
        finally:
            await finish(s)

    asyncio.run(run())
    record_property('frames', len(costs))
    for quantile in (50, 95):
        record_property(f'filter_p{quantile}_us', round(float(np.percentile(costs, quantile)), 2))


@pytest.mark.parametrize('source', ['wake', 'stream', 'superseded'])
def test_stop_while_waiting_for_local_approval(tmp_path, monkeypatch, source):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        rt = s.runtime
        rt.stop_current = AsyncMock()
        rt.asr = MockASR('停')
        rt.plan = Plan('test')
        token = rt.plan.pending = ('123', asyncio.get_running_loop().create_future())
        try:
            if source == 'superseded':
                rt.plan.pending = ('456', asyncio.get_running_loop().create_future())
            if source == 'wake':
                await fg.wake_request('停')
            else:
                await fg._recognize(b'pcm', fg.turn, token)
            if source == 'superseded':
                rt.stop_current.assert_not_awaited()
                assert not rt.plan.pending[1].done()
            else:
                rt.stop_current.assert_awaited_once_with(reason='user_stop')
                assert token[1].done() and token[1].result() is False
            fg.client.notify.assert_not_awaited()
        finally:
            rt.plan = None
            await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize('source', ['wake', 'stream'])
@pytest.mark.parametrize('command', ['停', '暂停', '继续'])
def test_voice_control_retires_old_speech_and_commands(tmp_path, monkeypatch, source, command):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        s._route_final_voice = AsyncMock()
        s.runtime.stop_current = AsyncMock()
        s.runtime.asr = MockASR(command)
        try:
            await fg.wake_request('你好')
            old = fg.turn
            s.ws.send_text.reset_mock()
            if source == 'wake':
                await fg.wake_request(command)
                s._route_final_voice.assert_awaited_once_with(command)
            else:
                fg._new_turn()
                await fg._recognize(b'pcm', fg.turn, None)
            for event in [dict(type='text', text='old'), dict(type='audio', pcm=b'aa'), dict(type='done'),
                          dict(type='tool', call_id='barrier', name='task_status', arguments={})]:
                fg.client.input.put_nowait(event)
            await until(lambda: fg.client.tool_result.called)
            assert fg.turn != old
            assert '失效' in await fg._dispatch('windive_task', {}, old)
            events = [json.loads(c.args[0]) for c in s.ws.send_text.call_args_list]
            assert not any(e['type'] == 'live.audio' or e.get('text') == 'old' for e in events)
            if source == 'wake':
                assert any(e['type'] == 'live.audio.clear' for e in events)
            await fg.wake_request('你好')
            fg.client.input.put_nowait(dict(type='audio', pcm=b'bb'))
            await until(lambda: any(json.loads(c.args[0])['type'] == 'live.audio'
                                    for c in s.ws.send_text.call_args_list))
        finally:
            await finish(s)

    asyncio.run(run())


def test_live_audio_locally_verified_and_tool_result_returned(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        # Mimic a voiceprint-approved utterance sent as a single large packet.
        await s.handle_binary(MEDIA_HEADER.pack(2, 0, 1) + b"\x01\x40"*24000 + bytes(48000))
        await until(lambda: fg.phrase == "打开计算器")
        await until(fg.transcribed.is_set)
        assert len(s._wire_executor._local_executor.return_value.executed) == 1
        fg.client.input.put_nowait(dict(type="tool", call_id="call", name="windive_task", arguments={}))
        await until(lambda: fg.client.tool_result.called)
        assert "已执行" in fg.client.tool_result.await_args.args[1]
        assert len(s._wire_executor._local_executor.return_value.executed) == 1
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("goal", [
    "打开浏览器，查找一篇文章并翻译",
    "桌面上有两个word文档，你把它打开，就那个网络安全学院体育锻炼的。",
    "帮我打开这两个表格。",
    "向下滚动看下一页",
    "请帮我把桌面的报价单打开",
    "搜索一篇英文文章并翻译",
    "请点击右上角的保存按钮",
    "在搜索框里输入天气预报",
    "双击桌面的文件夹",
    "把这个文档另存为副本",
    "按下回车",
])
def test_compound_request_delegates_even_without_cloud_tool(tmp_path, monkeypatch, goal):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        s._start_task = AsyncMock(return_value=True)
        fg = s.foreground
        await fg.wake_request(goal)
        s._start_task.assert_awaited_once_with(goal, source="voice")
        await fg._dispatch("windive_task", {}, fg.turn)
        await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_awaited_once_with(goal, source="voice")
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("goal", ["你好", "你打开了吗？", "打开了吗", "为什么打不开文件？",
    "怎么打开两个表格？", "不要打开这两个表格", "请解释一下打开文件是什么意思", "两个表格。",
    "帮我看屏幕", "把“打开记事本”翻译成英文", "如果打开失败怎么办", "别打开", "先别打开网页",
    "不要点击发送", "点击发送会怎样", "点击保存？", "别按回车", "打开文档是什么意思"])
def test_no_automatic_execution_for_conversation_or_status(tmp_path, monkeypatch, goal):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        s._start_task = AsyncMock(return_value=True)
        fg.outcome("1", "error")
        await fg.wake_request(goal)
        response = await fg._dispatch("windive_task", {}, fg.turn)
        if goal in ("你打开了吗？", "打开了吗"):
            assert "执行失败" in response
        s._start_task.assert_not_called()
        assert not s._wire_executor._local_executor.return_value.executed
        await finish(s)
    asyncio.run(run())


def test_shared_screen_handoff_uses_sent_video_id_and_backend_geometry(tmp_path, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from skydive_agent.agent import frame_ocr, visual_handoff as vh
    from skydive_agent.context.desktop import speech_frame

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True, background=True)
        data = BytesIO()
        Image.new("RGB", (1536, 864), "white").save(data, "JPEG")
        def capture(**kw):
            return ScreenFrame(data.getvalue(), 1536, 864, kw["seq"])
        s._capture_local_target = Mock(side_effect=capture)
        monkeypatch.setattr("skydive_agent.api.minicpm.desktop_snapshot", lambda: {"window": "sample"})
        reader = SimpleNamespace(aclose=AsyncMock(), extract=AsyncMock(return_value={
            "engine": "windows", "status": "ok", "items": [{"text": "保存", "box": [740, 410, 797, 455]}]}))
        monkeypatch.setattr(frame_ocr, "Recognizer", lambda: reader)
        await s._handle_event("live.start", consent)
        try:
            fg = s.foreground
            fg.client.push_audio_24k.return_value = "u17"
            fg._new_turn()
            fg.pcm.extend(bytes(48000))
            await until(lambda: fg.video_sample is not None)
            assert fg.video_sample.frame.width == 1024
            assert fg.client.push_frame.await_args.args[0] == fg.video_sample.frame.jpeg_bytes
            await fg._dispatch("report_view", {"components": [
                {"text": "保存", "role": "button", "box": [470, 470, 530, 530]}]}, fg.turn)
            observed = []
            async def dispatch(text, source):
                frame, _, _ = speech_frame.get()
                async with vh.task_observer(s.runtime, source):
                    observed.append(await vh.observation(frame, "action"))
                return True
            s._start_task = AsyncMock(side_effect=dispatch)
            s.runtime.asr = MockASR("点击保存")
            await fg._recognize(b"pcm", fg.turn, None)
            packet = json.loads(observed[0].split(vh.GUIDANCE)[1])
            assert packet["transcript"] == "点击保存" and packet["video_input_id"] == "u17"
            assert packet["video_match"] == "matched" and packet["frame"]["width"] == 1536
            assert packet["components"][0]["role"] == "button"
            assert packet["components"][0]["center"] == [768, 432]
            assert speech_frame.get() is None and vh.origin.get() is None
        finally:
            await finish(s)
    asyncio.run(run())


def test_reported_controls_cannot_dispatch_or_cross_turns(tmp_path, monkeypatch):
    from skydive_agent.agent.visual_handoff import VideoSample, origin

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        fg._new_turn()
        fg.video_sample = VideoSample(ScreenFrame(b"video", 1024, 576), "u12")
        s._start_task = AsyncMock(return_value=True)
        row = {"text": "保存", "role": "button", "box": [100, 100, 200, 200]}
        for bad in [dict(row, action="click"), dict(row, box=[30, 0, 1, 1]), dict(row, text="")]:
            result = await fg._dispatch("report_view", {"components": [bad]}, fg.turn)
            assert "无效" in result and fg.video_sample.report is None
        assert "未执行" in await fg._dispatch("report_view", {"components": [row]}, fg.turn)
        with fg._handoff(fg.turn):
            current = origin.get()
            assert current.sample().report.components[0].role == "button"
            fg._new_turn()
            assert current.sample() is None and not current.valid()
        assert fg.video_sample.report is None and origin.get() is None
        s._start_task.assert_not_called()
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize('case', ['own', 'pointer', 'keyboard', 'in_transit', 'after_ack', 'missing_ack',
                                 'unavailable', 'timeout', 'revoked', 'dry-run'])
def test_companion_takeover_handshake(tmp_path, monkeypatch, case):
    from skydive_agent.actions.local_windows import InputTurn, input_changed, acknowledge_input
    from skydive_agent.actions.parser import parse_action_line
    from skydive_agent.types import ActionResult

    async def run():
        s, _ = await setup(tmp_path, monkeypatch)
        s.client_capabilities.add('input_turn_v1')
        s.latest_app_frame = ScreenFrame(b'synthetic', 640, 360, 1)
        bridge = s._wire_executor
        ex = bridge._local_executor()
        state = (100, 15, 30)
        ex.input_activity = lambda: state
        action = parse_action_line('click 120 140')
        delivered = []

        async def execute(command, frame):
            nonlocal state
            delivered.append(command.raw)
            state = (110, 120, 140)
            acknowledge_input()
            return ActionResult(command=command, ok=True)

        async def receive(cid, item, timeout):
            nonlocal state
            from skydive_agent.actions.local_windows import execute_wire_input
            if case == 'in_transit':
                state = (101, 15, 30)
            # The client has a separate input-turn context from the server.
            with InputTurn(None).bind():
                result, ack = await execute_wire_input(ex, action, s.latest_app_frame, cid, item['input_guard'])
            if case == 'after_ack':
                state = (120, 120, 140)
            if case == 'timeout':
                return None
            return dict(ok=result.ok, error=result.error, input_ack=None if case == 'missing_ack' else ack)

        ex.execute = execute
        s.request_cmd = AsyncMock(side_effect=receive)
        try:
            with InputTurn.from_executor(bridge).bind():
                if case == 'pointer':
                    state = (100, 19, 30)
                if case == 'keyboard':
                    state = (101, 15, 30)
                if case == 'unavailable':
                    state = None
                if case == 'revoked':
                    s.drive_consent = False
                if case == 'dry-run':
                    s.mode = 'dry-run'
                assert input_changed() == (case in ('pointer', 'keyboard', 'unavailable'))
                result = await bridge.execute(action, s.latest_app_frame)
                assert result.ok == (case in ('own', 'dry-run'))
                assert result.simulated == (case == 'dry-run')
                assert len(delivered) == int(case in ('own', 'after_ack', 'missing_ack', 'timeout'))
                if case in ('after_ack', 'missing_ack', 'timeout'):
                    assert result.error == 'input_unverified'
                if case == 'own':
                    assert not input_changed()
                if case in ('pointer', 'keyboard', 'unavailable', 'revoked', 'dry-run'):
                    s.request_cmd.assert_not_awaited()
        finally:
            await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize('change', ['revoked', 'ending', 'manual'])
def test_input_turn_rechecks_control_after_socket_wait(tmp_path, monkeypatch, change):
    async def run():
        s, _ = await setup(tmp_path, monkeypatch)
        s.client_capabilities.add('input_turn_v1')
        s.ws.send_text.reset_mock()
        try:
            async with s._send_lock:
                job = asyncio.create_task(s.request_cmd('c1', dict(cmd_id='c1', line='click 1 2',
                                                       input_guard='test', mode='drive'), timeout=.1))
                await asyncio.sleep(0)
                assert 'c1' in s._pending and not job.done()
                if change == 'revoked':
                    s.drive_consent = False
                elif change == 'ending':
                    s.ending = True
                else:
                    s.collaboration = 'manual'
            reply = await job
            s.ws.send_text.assert_not_awaited()
            assert reply == {'ok': False, 'error': 'dispatch_target_changed'}
            assert 'c1' not in s._pending
        finally:
            await finish(s)
    asyncio.run(run())


def test_queued_receipts_keep_latest_per_task(tmp_path, monkeypatch):
    from skydive_agent.api.minicpm import MiniCPMForeground

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        monkeypatch.setattr(MiniCPMForeground, 'start', lambda self: None)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        fg._new_turn()
        fg.outcome('7', 'completed')
        fg.outcome('8', 'paused')
        fg.outcome('7', 'unverified')
        worker = asyncio.create_task(fg._send_updates())
        try:
            await until(fg.updates.empty)
            sent = [json.loads(call.args[0]) for call in fg.client.notify.await_args_list]
            assert [(r['task_id'], r['status']) for r in sent] == [('8', 'paused'), ('7', 'unverified')]
            assert not any(r['completed'] for r in sent)
            fg.client.notify.reset_mock()
            fg.outcome('8', 'paused')
            for _ in range(12):
                fg.outcome('7', 'running')
            fg.outcome('7', 'completed')
            await until(fg.updates.empty)
            sent = [json.loads(call.args[0]) for call in fg.client.notify.await_args_list]
            assert [(r['task_id'], r['status']) for r in sent] == [('8', 'paused'), ('7', 'completed')]
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize('part', ['text', 'audio', 'done', 'receipt', 'status', 'interrupted'])
@pytest.mark.parametrize('transition', ['same', 'interrupt', 'revoke', 'approval', 'replace'])
def test_pending_speech_rechecks_at_socket(tmp_path, monkeypatch, part, transition):
    from skydive_agent.api.minicpm import MiniCPMForeground

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        monkeypatch.setattr(MiniCPMForeground, 'start', lambda self: None)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        try:
            fg._new_turn()
            fg.phrase = '你好'
            fg.transcribed.set()
            fg.output = 'old'
            if part == 'status':
                fg.phrase = '你打开了吗？'
                fg.expires = time.monotonic() + 5
                fg.outcome('7', 'completed')
                async def claimed():
                    fg.task_subtitles = True
                fg._claim = claimed
                pending = fg._route_turn(fg.turn)
            elif part == 'receipt':
                fg.task_subtitles = True
                fg.turn_task = '7'
                fg.outcome('7', 'completed')
                assert fg.expected_speech
                await fg._receipt_audio(dict(type='text', text=fg.expected_speech))
                await fg._receipt_audio(dict(type='audio', pcm=b'old'))
                pending = fg._receipt_audio(dict(type='done'))
            else:
                pending = fg._speech(dict(type=part, text='old', pcm=b'old'))
            s.ws.send_text.reset_mock()
            async with s._send_lock:
                job = asyncio.create_task(pending)
                await asyncio.sleep(0)
                assert not job.done()
                if transition == 'interrupt':
                    fg._new_turn()
                    fg.output = 'new'
                elif transition == 'revoke':
                    s._foreground_consent = None
                elif transition == 'approval':
                    fg._permission = lambda: True
                elif transition == 'replace':
                    fg.task_subtitles = True
                    fg.turn_task = '7'
                    fg.outcome('7', 'unverified')
            await job
            if transition == 'same':
                s.ws.send_text.assert_awaited_once()
                event = json.loads(s.ws.send_text.await_args.args[0])
                assert event['type'] == {'text': 'say.preview', 'done': 'say', 'status': 'say',
                                         'interrupted': 'live.audio.clear'}.get(part, 'live.audio')
                if part == 'status':
                    assert '已完成' in event['data']['text']
            else:
                s.ws.send_text.assert_not_awaited()
                if transition == 'interrupt':
                    assert fg.output == 'new'
                if transition == 'approval' and part == 'text':
                    fg._permission = lambda: None
                    await fg._speech(dict(type='done'))
                    s.ws.send_text.assert_not_awaited()
        finally:
            await finish(s)

    asyncio.run(run())


@pytest.mark.parametrize('fault', ['empty', 'failed', 'oversize', 'too_many', 'handoff'])
def test_uncertain_turn_cannot_release_cloud_success(tmp_path, monkeypatch, fault):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        try:
            fg._new_turn()
            s.runtime.asr = MockASR('' if fault == 'empty' else '你好')
            if fault == 'failed':
                s.runtime.asr.transcribe = AsyncMock(side_effect=RuntimeError('local ASR unavailable'))
            if fault == 'handoff':
                s.runtime.asr = MockASR('提交草稿')
                s.task_command = AsyncMock(side_effect=RuntimeError('outcome unknown'))
            def push(text):
                for part in [dict(type='text', text=text), dict(type='audio', pcm=b'xx'), dict(type='done')]:
                    fg.client.input.put_nowait(part)
            push('任务已完成')
            if fault == 'oversize':
                fg.client.input.put_nowait(dict(type='audio', pcm=bytes(192001)))
            if fault == 'too_many':
                for _ in range(257):
                    fg.client.input.put_nowait(dict(type='text', text='x'))
            await until(fg.client.input.empty)
            await fg._recognize(b'pcm', fg.turn, None)
            push('任务已完成')
            await until(fg.client.input.empty)
            def outputs():
                return [json.loads(call.args[0]) for call in s.ws.send_text.call_args_list]
            assert not [e for e in outputs() if e['type'] == 'live.audio' or '任务已完成' in str(e)]
            if fault == 'handoff':
                s.task_command.assert_awaited_once()
                assert '不要重复操作' in str(outputs()) and '重新说' not in str(outputs())
                s.task_command = AsyncMock(return_value=False)
            await fg.wake_request('你好')
            push('你好呀')
            await until(lambda: any(e['type'] == 'live.audio' for e in outputs()))
            assert sum(e['type'] == 'live.audio' for e in outputs()) == 1
        finally:
            await finish(s)
    asyncio.run(run())


def test_voice_confirmation_must_match_the_real_outcome(tmp_path, monkeypatch):
    from skydive_agent.agent.visual_handoff import origin

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        goal = "点击窗口上的保存"
        s.runtime.asr = MockASR(goal)
        async def dispatch(text, source):
            assert text == goal and source == "voice"
            voice = origin.get()
            assert voice.transcript == goal and voice.valid() and not voice.screen
            voice.bind_task("23")
            fg.outcome("23", "error")
            return True
        s._start_task = AsyncMock(side_effect=dispatch)
        fg._new_turn()
        def speech(text):
            for item in [dict(type="text", text=text), dict(type="audio", pcm=b"bb"), dict(type="done")]:
                fg.client.input.put_nowait(item)
        speech("好的，我这就打开")
        await until(lambda: len(fg.held_speech) == 3)
        await fg._recognize(b"pcm", fg.turn, None)
        assert "执行失败" in await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_awaited_once()
        speech("任务已完成")
        speech("任务执行失败。")
        speech("任务执行失败。")
        await until(lambda: fg.client.input.empty() and fg.client.notify.called)
        receipt = json.loads(fg.client.notify.await_args.args[0])
        assert receipt["task_id"] == "23" and not receipt["completed"]
        assert receipt["speak"] == "任务执行失败"
        def sent():
            return [json.loads(c.args[0])["type"] for c in s.ws.send_text.call_args_list]
        assert sent().count("live.audio") == 1 and "say.preview" not in sent()
        fg._new_turn()
        s.runtime.asr = MockASR("你好")
        speech("你好呀")
        await until(lambda: len(fg.held_speech) == 3)
        await fg._recognize(b"pcm", fg.turn, None)
        assert sent().count("live.audio") == 2 and "say.preview" in sent()
        await finish(s)
    asyncio.run(run())


def test_interrupted_receipt_cannot_resume_from_replayed_speech(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        fg.expected_speech = '任务已完成'
        fg._speech = AsyncMock()
        for end in ('interrupted', 'done'):
            await fg._receipt_audio(dict(type='text', text='任务已完成'))
            await fg._receipt_audio(dict(type='audio', pcm=b'xx'))
            await fg._receipt_audio(dict(type=end))
        fg._speech.assert_not_awaited()
        await finish(s)
    asyncio.run(run())


def test_local_voice_amendment_and_queue_do_not_depend_on_cloud_tools(tmp_path, monkeypatch):
    from skydive_agent.agent.tasks import TaskShelf

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        rt = s.runtime
        rt.shelf = TaskShelf(None)
        s._active_task_id = "16"
        rt.plan = Plan("查找资料")
        rt.revise_voice_task = AsyncMock(return_value=True)
        s.enqueue = AsyncMock(return_value=True)
        s._start_task = AsyncMock()
        await fg.wake_request("只保留前三个来源")
        await fg._dispatch("amend_task", {}, fg.turn)
        rt.revise_voice_task.assert_awaited_once_with("只保留前三个来源")
        assert fg.turn_task == "16"
        await fg.wake_request("打开另一份文件")
        await fg._dispatch("windive_task", {}, fg.turn)
        s.enqueue.assert_awaited_once_with("打开另一份文件")
        assert "等待执行" in fg.local_result
        s._start_task.assert_not_called()
        s._active_task_id = ""
        await finish(s)
    asyncio.run(run())


def test_superseded_voice_cannot_open_late_file_match(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        names = Mock()
        monkeypatch.setattr(s, "_names", lambda: names)
        monkeypatch.setattr(s, "_names_allowed", lambda: True)
        loop = asyncio.get_running_loop()
        def resolve(*args, **kwargs):
            loop.call_soon_threadsafe(fg._new_turn)
            return SimpleNamespace(kind="open", confidential=False, filename="old.md")
        names.resolve.side_effect = resolve
        await fg.wake_request("打开桌面的旧文档")
        names.open_document.assert_not_called()
        assert not s._active_task_id
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("cloud_first", [True, False])
def test_local_asr_and_cloud_race_claim_one_turn(tmp_path, monkeypatch, cloud_first):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        goal = "打开桌面上两个 Word 文档"
        s.runtime.asr = MockASR(goal)
        s._start_task = AsyncMock(return_value=True)
        fg._new_turn()
        if cloud_first:
            job = asyncio.create_task(fg._dispatch("windive_task", {}, fg.turn))
            await asyncio.sleep(0)
        await fg._recognize(b"pcm", fg.turn, None)
        if cloud_first:
            await job
        else:
            await fg._dispatch("windive_task", {}, fg.turn)
        s._start_task.assert_awaited_once_with(goal, source="voice")
        await finish(s)
    asyncio.run(run())


@pytest.mark.parametrize("case,expected", [
    ("unique", "executed"), ("visible", "completed"), ("unchanged", "executed"),
    ("background_window", "completed"), ("refocused", "completed"),
    ("ambiguous", "choose_file"), ("missing", "needs_input"), ("blocked", "error"),
])
def test_spoken_desktop_file_roundtrip(tmp_path, monkeypatch, case, expected):
    from skydive_agent.actions.voice_targets import VoiceTargets
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        s.client_capabilities.add("voice_targets_v1")
        desktop = tmp_path / "Desktop"
        desktop.mkdir()
        doc = desktop / "2026年末来信_AI回复.md"
        if case != "missing":
            doc.touch()
        if case == "ambiguous":
            (desktop / "2025年末来信.md").touch()
        launch = Mock(side_effect=OSError() if case == "blocked" else None)
        monkeypatch.setattr("skydive_agent.actions.voice_targets._launch_document", launch)
        def visible(name, *, scan):
            assert name == doc.name
            if case == "unchanged" or (case == "background_window" and launch.called):
                return ({42} if scan else set()), None
            if case == "refocused" or (case == "visible" and launch.called):
                return {42}, 42 if launch.called else None
            return set(), None
        monkeypatch.setattr("skydive_agent.api.voice_choices._document_windows", visible)
        s._voice_targets = VoiceTargets(roots=[desktop])
        s.runtime.asr = MockASR("打开我桌面上的一篇年末来信。")
        s.runtime.submit_text = AsyncMock()
        await s._handle_event("live.start", consent)
        fg = s.foreground
        try:
            fg._new_turn()
            await fg._recognize(b"pcm", fg.turn, None)
            assert expected in fg.local_result
            assert expected in await fg._dispatch("windive_task", {}, fg.turn)
            for event in [dict(type="text", text="好的，这就打开"), dict(type="done"),
                          dict(type="tool", name="task_status", arguments={}, call_id="status")]:
                fg.client.input.put_nowait(event)
            await until(lambda: fg.client.tool_result.called)
            events = [json.loads(c.args[0]) for c in s.ws.send_text.call_args_list]
            assert [e["data"]["outcome"] for e in events if e["type"] == "task.outcome"] == [expected]
            assert len([e for e in events if e["type"] in ("say", "say.preview")]) == 1
            assert not s.runtime.submit_text.called
            if case not in ("ambiguous", "missing"):
                launch.assert_called_once_with(doc)
            else:
                launch.assert_not_called()
            if case == "ambiguous":
                await fg.wake_request("帮我打开桌面上的2026年末来信_AI回复.md")
                launch.assert_called_once_with(doc)
                assert "executed" in fg.local_result and not s._choice_token
            await fg.wake_request("你好")
            assert not fg.task_subtitles
        finally:
            await finish(s)
    asyncio.run(run())


def test_multi_document_voice_reaches_real_session_planner(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, background=True)
        await s._handle_event("live.start", consent)
        s.reasoning_mode = "auto"
        s._names_allowed = lambda: True
        s._resolve_target = AsyncMock(side_effect=AssertionError("single-file resolver"))
        s.runtime.submit_text = AsyncMock()
        goal = "桌面上有两个word文档，你把它打开，就那个网络安全学院体育锻炼的。"
        await s.foreground.wake_request(goal)
        assert s.runtime.plan.goal == goal and s.runtime.plan.review_required
        assert s.runtime.policy.plan and s._active_task_id
        assert s.runtime.submit_text.await_args.args == (goal,)
        await s._close_active_tasks("stopped", outcome="error")
        await s.foreground.wake_request("你打开了吗？")
        assert "执行失败" in s.foreground.local_result
        assert s.runtime.submit_text.await_count == 1
        await finish(s)
    asyncio.run(run())


def test_single_model_drops_speculative_success_before_local_asr(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        try:
            fg._new_turn()
            s.runtime.asr = MockASR('请点击右上角的保存按钮')
            for event in [dict(type='text', text='任务已完成'), dict(type='audio', pcm=b'aa'), dict(type='done')]:
                fg.client.input.put_nowait(event)
            await until(fg.client.input.empty)
            assert len(fg.held_speech) == 3
            await fg._recognize(b'pcm', fg.turn, None)
            assert not fg.held_speech and fg.task_subtitles
            kinds = [json.loads(c.args[0])['type'] for c in s.ws.send_text.call_args_list]
            assert not {'live.audio', 'say.preview', 'say'}.intersection(kinds)
        finally:
            await finish(s)
    asyncio.run(run())


def test_late_desktop_result_preserves_new_turn(tmp_path, monkeypatch):
    from skydive_agent.agent.desktop_step import DesktopStep

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed(*args):
            started.set()
            await release.wait()
            return '已发出'

        monkeypatch.setattr(DesktopStep, 'execute', delayed)
        try:
            await fg.wake_request('输入旧内容')
            fg.frame = ScreenFrame(b'same', 1024, 576, 1)
            job = asyncio.create_task(fg._dispatch('desktop_step', dict(operation='type', text='旧内容'), fg.turn))
            await asyncio.wait_for(started.wait(), 3)
            await fg.wake_request('改成输入新内容。')
            expires, last = fg.expires, fg.last_frame
            fg.serial += 1
            release.set()
            await asyncio.wait_for(job, 3)
            assert fg.expires == expires > time.monotonic() and fg.last_frame == last
        finally:
            release.set()
            await finish(s)
    asyncio.run(run())


def test_single_model_revision_rejects_late_tools_before_approval(tmp_path, monkeypatch):
    from skydive_agent.agent.desktop_step import DesktopStep

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        dispatched = AsyncMock(return_value='已发出')
        monkeypatch.setattr(DesktopStep, 'execute', dispatched)
        try:
            await fg.wake_request('输入旧内容')
            old = fg.turn
            await fg.wake_request('不对，改为输入新内容。')
            assert fg.task_subtitles
            fg.frame = ScreenFrame(b'same', 1024, 576, 1)
            latest = dict(operation='type', text='新内容')
            for turn, args in [(old, latest), (fg.turn, dict(operation='type', text='旧内容')),
                               (fg.turn, dict(operation='enter'))]:
                await fg._dispatch('desktop_step', args, turn)
            dispatched.assert_not_awaited()
            assert not fg.used and not fg.steps
            await fg._dispatch('desktop_step', latest, fg.turn)
            fg.frame = ScreenFrame(b'next', 1024, 576, 2)
            await fg._dispatch('desktop_step', latest, fg.turn)
            for phrase in ('改成输入新内容吗？', '改成输入新内容，不要提交'):
                await fg.wake_request(phrase)
                await fg._dispatch('desktop_step', latest, fg.turn)
            dispatched.assert_awaited_once()
        finally:
            await finish(s)
    asyncio.run(run())


def test_desktop_step_dispatch_is_not_task_proof(tmp_path, monkeypatch):
    from skydive_agent.agent.desktop_step import DesktopStep

    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event('live.start', consent)
        fg = s.foreground
        try:
            await fg.wake_request('点一下中间')
            fg.frame = ScreenFrame(b'same', 1024, 576, 1)
            dispatch = AsyncMock(return_value='已发出')
            monkeypatch.setattr(DesktopStep, 'execute', dispatch)
            args = dict(operation='click', x=500, y=500)
            reply = await fg._dispatch('desktop_step', args, fg.turn)
            dispatch.assert_awaited_once()
            assert '尚未核实' in reply
            assert fg.last_outcome == 'executed'
            assert fg.expires == 0
            s.ws.send_text.reset_mock()
            for phrase in ('任务已完成', '已发出操作请求，结果尚未核实'):
                for event in [dict(type='text', text=phrase), dict(type='audio', pcm=b'aa'), dict(type='done')]:
                    fg.client.input.put_nowait(event)
                await until(fg.client.input.empty)
                emitted = [json.loads(c.args[0])['type'] for c in s.ws.send_text.call_args_list]
                assert 'say.preview' not in emitted
                assert emitted.count('live.audio') == int(phrase != '任务已完成')
        finally:
            await finish(s)
    asyncio.run(run())


def test_desktop_action_requires_screen_consent_and_fresh_approval(tmp_path, monkeypatch):
    async def run():
        s, consent = await setup(tmp_path, monkeypatch, screen=True)
        await s._handle_event("live.start", consent)
        fg = s.foreground
        await fg.wake_request("点一下中间")
        fg.frame = ScreenFrame(b"same", 1024, 576, 1)
        s.runtime._capture_post_action_frame = AsyncMock(return_value=(fg.frame, True))
        s.runtime._confirm_dispatch = AsyncMock(return_value=False)
        args = dict(operation="click", x=500, y=500)
        assert "未完成" in await fg._dispatch("desktop_step", args, fg.turn)
        s.runtime._confirm_dispatch.assert_awaited_once()
        assert not s._wire_executor._local_executor.return_value.executed
        await finish(s)
    asyncio.run(run())
