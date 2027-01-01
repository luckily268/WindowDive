"""Opt-in, bounded ModelBest probe. Synthetic speech and a generated card only."""
import asyncio
import base64
from contextlib import suppress
import io
import inspect
import json
import os
import secrets
import subprocess
import sys
import time

from PIL import Image, ImageDraw
import pytest
import websockets

from skydive_agent.llm.minicpm import MiniCPMClient


def speech(video, code='7316'):
    # Windows SAPI writes to memory; neither a microphone nor a speaker is opened.
    script = r'''
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoiceByHints('NotSet','NotSet',0,[cultureinfo]'en-US')
$m = New-Object System.IO.MemoryStream
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, 'Sixteen', 'Mono')
$s.SetOutputToAudioStream($m, $format)
$s.Speak('PROMPT')
$s.SetOutputToNull()
[Convert]::ToBase64String($m.ToArray())
$s.Dispose()
'''
    if len(code) != 4 or not code.isascii() or not code.isdecimal():
        raise ValueError('Expected four digits')
    words = 'zero one two three four five six seven eight nine'.split()
    digits = ', '.join(words[int(d)] for d in code)
    prompt = ('Read the four digits on the card. Use the check code tool.' if video else
              f'Use the check code tool with the digits {digits}.')
    encoded = subprocess.check_output(
        ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script.replace('PROMPT', prompt)],
        timeout=12, env={k: v for k, v in os.environ.items() if k.upper() in {'SYSTEMROOT', 'WINDIR', 'PATH', 'TEMP', 'TMP'}})
    pcm = base64.b64decode(encoded)
    assert 0 < len(pcm) <= 8 * 48000 and any(pcm)
    return pcm


def card(code='4082'):
    image = Image.new('RGB', (512, 320), 'white')
    ImageDraw.Draw(image).text((256, 160), code, anchor='mm', font_size=108, fill='black')
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=92)
    return out.getvalue()


class ProbeClient(MiniCPMClient):
    """Observe media ACKs without blocking gateways that do not emit them."""

    async def connect(self):
        self.sent_at = {}
        self.started = {}
        self.acks = {}
        await super().connect()

    async def _send(self, event):
        if event['type'] == 'input.append':
            self.sent_at[event['input']['input_id']] = time.perf_counter()
        await super()._send(event)

    async def _read(self):
        event = await super()._read()
        uid, index = event.get('input_id'), event.get('unit_index')
        indexed = type(index) is int and index >= 0
        if event['type'] == 'response.unit.started' and indexed and len(self.started) < 16:
            if isinstance(uid, str) and uid in self.sent_at:
                self.started.setdefault(index, uid)
        elif event['type'] == 'response.unit.committed':
            if uid is None and indexed:
                uid = self.started.get(index)
            if isinstance(uid, str) and uid in self.sent_at:
                self.acks.setdefault(uid, round((time.perf_counter() - self.sent_at[uid]) * 1000))
        return event


async def probe(client, pcm, video, record_property=None, *, expected):
    started = time.perf_counter()
    metrics = {'mode': 'omni' if video else 'audio', 'units': 0, 'calls': 0,
               'input_ms': round(len(pcm)/48), 'return_pcm_bytes': 0,
               'verified_calls': 0, 'nonzero_pcm': 0, 'verified_reply': 0}
    reply = ''

    def elapsed():
        return round((time.perf_counter() - started) * 1000)

    async def send():
        if video:
            await client.push_frame(card(expected))
        padded = pcm.ljust(16 * 48000, b'\0')
        capture_start = time.perf_counter()
        metrics['input_start_ms'] = elapsed()
        for offset in range(0, 16 * 48000, 48000):
            # A one-second microphone unit cannot be delivered before it is captured.
            deadline = capture_start + offset / 48000 + 1
            await asyncio.sleep(max(0, deadline - time.perf_counter()))
            await client.push_audio_24k(padded[offset:offset + 48000])
            metrics['units'] += 1

    try:
        await client.connect()
        metrics['connect_ms'] = elapsed()
        sender = asyncio.create_task(send())
        try:
            async with asyncio.timeout(18):
                async for event in client.events():
                    kind = event['type']
                    if kind in ('audio', 'text', 'tool'):
                        metrics.setdefault('first_event_ms', elapsed() - metrics['connect_ms'])
                    if kind == 'tool':
                        metrics['calls'] += 1
                        assert metrics['calls'] == 1
                        assert event['name'] == 'check_code' and event['arguments'] == {'code': expected}
                        assert client.sent_at, 'Tool call preceded test input'
                        metrics['tool_ms'] = elapsed() - metrics['connect_ms']
                        await client.tool_result(event['call_id'], 'The test code matches. Reply with MATCH.')
                        metrics['verified_calls'] = 1
                        metrics['receipt_ms'] = elapsed() - metrics['connect_ms']
                    elif kind in ('text', 'audio'):
                        assert metrics['verified_calls'] == 1, 'Spoken output preceded the tool receipt'
                        if kind == 'text':
                            reply += event['text']
                        else:
                            metrics['return_pcm_bytes'] += len(event['pcm'])
                            if any(event['pcm']) and not metrics['nonzero_pcm']:
                                metrics['nonzero_pcm'] = 1
                                metrics['first_audio_ms'] = elapsed() - metrics['connect_ms']
                                metrics['audio_after_receipt_ms'] = metrics['first_audio_ms'] - metrics['receipt_ms']
                                metrics['audio_from_input_ms'] = elapsed() - metrics['input_start_ms']
                                metrics['audio_from_end_ms'] = metrics['audio_from_input_ms'] - metrics['input_ms']
                    elif kind == 'interrupted':
                        pytest.fail('Probe reply interrupted')
                    elif kind == 'done' and metrics['calls']:
                        assert reply.strip(' .!。！\n').upper() == 'MATCH'
                        assert metrics['nonzero_pcm'], 'Missing nonzero output audio'
                        metrics['verified_reply'] = 1
                        metrics['end_ms'] = elapsed() - metrics['connect_ms']
                        metrics['committed_units'] = len(client.acks)
                        if client.acks:
                            metrics['ack_rtt_ms'] = list(client.acks.values())
                        return metrics
                pytest.fail('Connection closed before the verified tool response')
        finally:
            sender.cancel()
            with suppress(asyncio.CancelledError):
                await sender
    finally:
        try:
            await client.close()
        finally:
            metrics.update(vars(client.usage))
            if record_property:
                for name, value in metrics.items():
                    record_property(name, value)


@pytest.mark.parametrize('video', [False, True])
@pytest.mark.parametrize('fault', ['normal', 'premature', 'no_audio', 'silent', 'wrong_code'])
def test_offline_probe(monkeypatch, video, fault):
    class Gateway:
        def __init__(self):
            self.events = asyncio.Queue()
            self.closed = False

        async def send(self, raw):
            packet = json.loads(raw)
            if packet['type'] == 'session.init':
                self.events.put_nowait({'type': 'session.created'})
            elif packet['type'] == 'input.append':
                data = packet['input']
                assert len(base64.b64decode(data['audio_base64'])) == 64000
                assert ('video_frames' in data) is video
                if video:
                    assert base64.b64decode(data['video_frames'][0]) == card()
                if fault == 'premature':
                    self.events.put_nowait({'type': 'response.spoken.delta', 'text': 'MATCH'})
                code = '9999' if fault == 'wrong_code' else ('4082' if video else '7316')
                self.events.put_nowait({'type': 'response.tool_call.done', 'tool_call_id': 'test',
                                        'call': {'name': 'check_code', 'arguments': {'code': code}}})
            elif packet['type'] == 'input.tool_result':
                assert packet['tool_call_id'] == 'test'
                spoken = {'type': 'response.spoken.delta', 'text': 'MATCH'}
                if fault != 'no_audio':
                    data = bytes(640) if fault == 'silent' else b'\x00\x00\x00\x3e' * 160
                    spoken['audio'] = base64.b64encode(data).decode()
                self.events.put_nowait(spoken)
                self.events.put_nowait({'type': 'response.spoken.end', 'reason': 'turn_eos'})

        async def recv(self):
            return json.dumps(await self.events.get())

        async def close(self):
            self.closed = True

    gateway = Gateway()

    async def connect(*args, **kwargs):
        return gateway

    monkeypatch.setattr('skydive_agent.llm.minicpm.websockets.connect', connect)
    client = ProbeClient(api_key='offline', video=video, tools=[], instructions='test')
    if fault != 'normal':
        recorded = {}
        with pytest.raises(AssertionError):
            asyncio.run(probe(client, bytes(48000), video, recorded.__setitem__, expected='4082' if video else '7316'))
        assert recorded['attempted_bytes'] > 0 and recorded['calls'] == int(fault != 'premature')
        assert not recorded['verified_reply']
        assert recorded['verified_calls'] == int(fault in ('no_audio', 'silent'))
    else:
        result = asyncio.run(probe(client, bytes(48000), video, expected='4082' if video else '7316'))
        assert result['verified_reply'] == result['verified_calls'] == result['nonzero_pcm'] == 1
        assert result['calls'] == result['units'] == 1
        assert result['committed_units'] == 0 and 'ack_rtt_ms' not in result
    assert gateway.closed


def probe_client(video, key, url):
    tool = dict(name='check_code', description='Check the four digits from the user or card.',
                parameters=dict(type='object', properties={'code': {'type': 'string'}}, required=['code']))
    return ProbeClient(api_key=key, video=video, tools=[tool], url=url,
                         instructions='Wait for the spoken request. Call check_code exactly once. '
                                      'Do not speak before the result. Then say only the requested word.')


@pytest.mark.skipif(sys.platform != 'win32', reason='uses Windows SAPI synthetic speech')
@pytest.mark.parametrize('video', [False, True], ids=['audio', 'omni'])
def test_loopback_minicpm(video, monkeypatch, record_property):
    """Real socket and synthetic media, scripted gateway. No provider request."""
    code = '0639' if video else '2854'
    pcm = speech(video, code)
    units = (len(pcm) + 47999) // 48000
    actual = []
    receipts = []
    received_sizes = []
    dial = websockets.connect

    async def gateway(ws):
        assert ws.subprotocol == 'map.realtime'
        raw_init = await ws.recv()
        received_sizes.append(len(raw_init.encode()))
        init = json.loads(raw_init)
        tools = init['payload']['system']['tools']
        assert [t['function']['name'] for t in tools] == ['check_code']
        await ws.send(json.dumps({'type': 'session.created'}))
        async for raw in ws:
            received_sizes.append(len(raw.encode()))
            msg = json.loads(raw)
            if msg['type'] == 'input.append':
                data = msg['input']
                assert data['input_id'] == f'u{len(actual)+1}' and data['sample_rate'] == 16000
                chunk = base64.b64decode(data['audio_base64'], validate=True)
                assert len(chunk) == 64000
                if video:
                    assert data['video_frames'] == [base64.b64encode(card(code)).decode()]
                else:
                    assert 'video_frames' not in data
                actual.append(chunk)
                index = len(actual) - 1
                await ws.send(json.dumps(dict(type='response.unit.started', unit_index=index,
                                              input_id=data['input_id'])))
                ack = dict(type='response.unit.committed', unit_index=index)
                if index % 2:
                    ack['input_id'] = data['input_id']
                await ws.send(json.dumps(dict(ack, input_id='unrelated')))
                await ws.send(json.dumps(ack))
                await ws.send(json.dumps(ack))
                if len(actual) == units:
                    call = dict(type='response.tool_call.done', tool_call_id='local-1',
                                call=dict(name='check_code', arguments=dict(code=code)))
                    await ws.send(json.dumps(call))
                    await ws.send(json.dumps(call))
            elif msg['type'] == 'input.tool_result':
                receipts.append(msg['tool_call_id'])
                assert 'matches' in msg['content']
                await ws.send(json.dumps(dict(type='response.spoken.delta', text='MATCH',
                                              audio=base64.b64encode(b'\x00\x00\x00\x3e' * 160).decode(), sample_rate=16000)))
                await ws.send(json.dumps(dict(type='response.spoken.end', reason='turn_eos')))
            elif msg['type'] == 'session.close':
                return

    async def run():
        async with websockets.serve(gateway, '127.0.0.1', 0, subprotocols=['map.realtime']) as server:
            port = server.sockets[0].getsockname()[1]
            async def local(url, *, additional_headers, **options):
                assert additional_headers == {'Authorization': 'Bearer offline'}
                assert ('mode=omni' if video else 'mode=audio') in url
                if 'proxy' in inspect.signature(dial).parameters:
                    options['proxy'] = None
                return await dial(f'ws://127.0.0.1:{port}', **options)
            monkeypatch.setattr('skydive_agent.llm.minicpm.websockets.connect', local)
            return await probe(probe_client(video, 'offline', 'https://api.modelbest.cn'), pcm, video, expected=code)

    metrics = asyncio.run(run())
    assert metrics['sent_bytes'] == metrics['attempted_bytes'] == sum(received_sizes)
    assert receipts == ['local-1'] and len(actual) == units and any(any(chunk) for chunk in actual)
    assert metrics['calls'] == 1 and metrics['units'] == units
    assert metrics['audio_from_end_ms'] >= 0
    assert metrics['committed_units'] == len(metrics['ack_rtt_ms']) == units
    for key, value in dict(metrics, audio_bytes=sum(map(len, actual)),
                           jpeg_bytes=len(card(code)) * units if video else 0).items():
        record_property(key, value)


@pytest.mark.skipif(os.getenv('WINDOWDIVE_LIVE_MINICPM') != '1' or sys.platform != 'win32',
                    reason='paid Windows MiniCPM probe requires explicit opt-in')
@pytest.mark.parametrize('video', [False, True], ids=['audio', 'omni'])
def test_live_minicpm(video, record_property):
    if not os.getenv('MODELBEST_API_KEY'):
        pytest.skip('MODELBEST_API_KEY not configured')
    client = probe_client(video, os.environ['MODELBEST_API_KEY'],
                          os.getenv('MODELBEST_BASE_URL', 'https://api.modelbest.cn'))
    code = f'{secrets.randbelow(10000):04d}'
    metrics = asyncio.run(probe(client, speech(video, code), video, record_property, expected=code))
    print(json.dumps(metrics))
