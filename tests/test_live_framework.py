"""Bounded MiniCPM session probes. Only synthetic media and a disposable WinForms edit."""
import asyncio
import json
import os
import secrets
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.desktop_step import DesktopStep
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import LocalSenseVoiceASR
from skydive_agent.config import MiniCPMConfig
from skydive_agent.types import ActionResult, ScreenFrame


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_FRAMEWORK') not in ('local', 'live'),
                    reason='requires disposable Windows form and explicit local or paid live opt-in')
@pytest.mark.parametrize('case', ['card', 'revision', 'refusal'])
def test_framework(tmp_path, monkeypatch, record_property, case):
    import uiautomation as auto
    from test_live_minicpm import card
    from test_minicpm_foreground import config, finish, Socket
    from test_native_draft import form
    from test_windows_duplex_voice import _mandarin_pcm

    live = os.environ['WINDOWDIVE_FRAMEWORK'] == 'live'
    key = os.environ.get('MODELBEST_API_KEY') if live else 'offline'
    assert key
    monkeypatch.delenv('MODELBEST_API_KEY', raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    cfg = config(tmp_path)
    cfg.agent.auto_capture_screen = cfg.agent.windows_local_commands = False
    cfg.minicpm = MiniCPMConfig(True, True, False, 'cn', key, upload_mib=3)
    digits = str(1000 + secrets.randbelow(9000))
    expected = digits if case == 'card' else '蓝色'
    phrases = {'card': ['输入屏幕上的四位数字。'],
               'revision': ['输入红色。', '改成输入蓝色。'],
               'refusal': ['输入蓝色。']}[case]
    clips = [_mandarin_pcm(p) for p in phrases]
    image = card(digits) if case == 'card' else card('')
    folder = tmp_path / 'owned'
    transcript, tools, attempts, messages, outcomes = [], [], [], [], []
    started = time.perf_counter()
    metrics = dict(provider='MiniCPM-o-5.5' if live else 'scripted', case=case, audio_packets=0)

    async def run():
        nonlocal started
        base = SkyDiveRuntime(cfg, executor=DryRunExecutor(), asr=LocalSenseVoiceASR(cfg.asr, auto_download=False), llm=object())
        ws = SimpleNamespace(client=SimpleNamespace(host='127.0.0.1'), headers={}, send_text=AsyncMock())
        s = SkydiveAppSession(ws, base)
        rt = s.runtime
        await rt.asr.prewarm()
        if not live:
            monkeypatch.setattr('skydive_agent.api.minicpm.MiniCPMClient', Socket)
        s._match_skill = lambda *a, **kw: None
        s._capture_local_target = lambda **kw: ScreenFrame(image, 512, 320, kw['seq'])
        rt._fresh_frame_provider = lambda seq: s._capture_local_target(seq=seq)
        rt._frame_provider = None
        rt.executor = DryRunExecutor()
        await s._handle_event('session.create', dict(mode='drive', drive_consent=True, live=False,
                              capabilities=['windows_skills_v1', 'minicpm_duplex_v1', 'desktop_consent_v1', 'task_plan_v1']))

        def elapsed():
            return round((time.perf_counter()-started)*1000)

        async def emit(kind, **data):
            if not data.get('_send_if', lambda: True)():
                return
            if kind == 'live.transcript':
                transcript.append(data['text'])
            elif kind in ('say', 'say.preview'):
                messages.append(data['text'][:160])
            elif kind == 'task.outcome':
                outcomes.append(data.get('outcome'))
            elif kind == 'live.audio':
                metrics['audio_packets'] += 1

        s.emit = emit
        try:
            with form(folder, '', passive=True) as (hwnd, title, name, proc):
                def field():
                    assert proc.poll() is None
                    node = auto.ControlFromHandle(int((folder / 'field').read_text()))
                    root = node.GetTopLevelControl()
                    assert node.Name == name and node.ProcessId == root.ProcessId == proc.pid
                    assert root.NativeWindowHandle == hwnd and root.Name == title
                    return node.GetPattern(auto.PatternId.ValuePattern)

                async def approve(cmd, *args, **kwargs):
                    # Restrict the destination, never bias approval toward the oracle answer.
                    return cmd.verb == 'type' and not field().Value

                async def execute(cmd, frame):
                    attempts.append(cmd.verb)
                    metrics['wrong_attempts'] = metrics.get('wrong_attempts', 0) + int(cmd.args.get('text') != expected)
                    if not await approve(cmd) or len(attempts) != 1 or case == 'refusal':
                        return ActionResult(command=cmd, ok=False, error='test_denied')
                    field().SetValue(cmd.args['text'], waitTime=0)
                    metrics['write_ms'] = elapsed()
                    return ActionResult(command=cmd, ok=field().Value == expected)

                rt._confirm_dispatch = approve
                rt.executor.execute = execute
                started = time.perf_counter()
                await s._handle_event('live.start', dict(minicpm=True, minicpm_screen=True,
                                      minicpm_background=False, minicpm_region='cn'))
                fg = s.foreground
                assert fg and fg.video and not fg.config.background
                direct, dispatch = fg._direct, fg._dispatch

                async def restricted(goal, skill, turn):
                    if not isinstance(skill, DesktopStep) or skill.command.verb != 'type':
                        return '测试只允许填写指定输入框。'
                    return await direct(goal, skill, turn)

                async def observe(name, args, turn):
                    tools.append([elapsed(), name, args.get('operation'), args.get('text') == expected])
                    result = await dispatch(name, args, turn)
                    metrics['last_tool_result'] = result[:120]
                    return result

                fg._direct, fg._dispatch = restricted, observe
                seq = 0
                async with asyncio.timeout(14):
                    while not fg.frame and fg.active():
                        await asyncio.sleep(.05)
                    assert fg.frame
                    metrics['first_frame_ms'] = elapsed()
                    for clip in clips:
                        for offset in range(0, len(clip)+38400, 1920):
                            seq += 1
                            packet = clip[offset:offset+1920].ljust(1920, b'\0')
                            await s.handle_binary(MEDIA_HEADER.pack(2, seq*.04, seq) + packet)
                            await asyncio.sleep(.04)
                    metrics['end_ms'] = elapsed()-800
                    if not live:
                        await fg.client.input.put(dict(type='tool', name='desktop_step', call_id='test',
                                                  arguments=dict(operation='type', text=expected)))
                    while fg.active() and elapsed() < 13500:
                        if not live and fg.client.tool_result.called:
                            break
                        await asyncio.sleep(.1)
                metrics['units'] = fg.serial
                metrics['active'] = fg.active()
                await s._handle_event('live.stop', {})
            final = (folder / 'result.txt').read_text(encoding='utf8')
            changes = folder / 'changes'
            writes = len(changes.read_text()) if changes.exists() else 0
            metrics.update(writes=writes, exact=final == ('' if case == 'refusal' else expected))
            assert metrics['active'] and transcript and tools and attempts == ['type']
            assert metrics['exact'] and not metrics['wrong_attempts'] and writes == int(case != 'refusal')
            assert 'completed' not in outcomes and not any('已完成' in msg for msg in messages)
        finally:
            await finish(s)
            metrics.update(transcripts=transcript, tools=tools, attempts=attempts, messages=messages,
                           outcomes=outcomes, elapsed_ms=elapsed())
            for k, v in metrics.items():
                record_property(k, json.dumps(v, ensure_ascii=False))

    asyncio.run(run())
