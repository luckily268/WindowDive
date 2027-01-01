"""Duplex voice regression tests; no real microphone, LLM or GUI actions."""
import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.actions.local_windows import match_windows_command
from skydive_agent.actions.voice_interaction import preparation_commands, voice_control
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig


def _mandarin_pcm(text):
    from win32com.client import Dispatch

    voice = Dispatch('SAPI.SpVoice')
    if '804' not in voice.Voice.GetAttribute('Language').split(';'):
        pytest.skip('Requires a Simplified Chinese default SAPI voice')
    stream = Dispatch('SAPI.SpMemoryStream')
    fmt = Dispatch('SAPI.SpAudioFormat')
    fmt.Type = 26  # SAFT24kHz16BitMono
    stream.Format = fmt
    voice.AudioOutputStream = stream
    voice.Speak(text)
    pcm = bytes(stream.GetData())
    assert stream.Format.GetWaveFormatEx().SamplesPerSec == 24000 and any(pcm)
    return pcm


@pytest.mark.skipif(sys.platform != 'win32' or os.getenv('WINDOWDIVE_LOCAL_SPEECH') != '1',
                    reason='requires Chinese Windows SAPI and cached SenseVoice')
@pytest.mark.parametrize('live', [False, True], ids=['one-shot', 'continuous'])
def test_local_speech_revision_and_stop(tmp_path, monkeypatch, record_property, live):
    from skydive_agent.api.skydive_session import MEDIA_HEADER
    from skydive_agent.audio.asr import LocalSenseVoiceASR
    from test_task_recovery import Fake, session

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    phrases = ['输入红色', '暂停一下', '继续执行', '改成蓝色，不要发送', '停止任务']
    clips = [_mandarin_pcm(text) for text in phrases]

    async def run():
        model = Fake()
        requests = []
        original_stream = model.stream_fast_action

        async def stream(messages):
            requests.append(str(messages))
            async for chunk in original_stream(messages):
                yield chunk

        model.stream_fast_action = stream
        model.interpret_task = AsyncMock(side_effect=AssertionError('Unexpected second interpretation'))

        async def revise(turns, verifier):
            return dict(single_gui=True, visible=False, submission='draft', artifact=None, acceptance=[turns[-1]])
        model.interpret_interruption = revise
        s = await session(tmp_path, model, synthetic_navigation=True)
        rt = s.runtime
        s._local_windows_capture = lambda: False
        s.emit = AsyncMock()
        s.live_on = live
        routed = []
        route = s._route_final_voice

        async def observe(text, **kwargs):
            await route(text, **kwargs)
            routed.append((text, time.perf_counter()))

        s._route_final_voice = observe
        rt.asr = LocalSenseVoiceASR(rt.cfg.asr, auto_download=False)
        try:
            start = time.perf_counter()
            await rt.asr.prewarm()
            record_property('load_ms', round((time.perf_counter()-start)*1000, 1))
            for turn, pcm in enumerate(clips, 1):
                previous = len(routed)
                if live:
                    audio = pcm + bytes(28800)
                    started = time.perf_counter()
                    start = None
                    for seq, offset in enumerate(range(0, len(audio), 4800), 1):
                        chunk = audio[offset:offset+4800]
                        await asyncio.sleep(max(0, started + (offset+len(chunk))/48000 - time.perf_counter()))
                        speaking = rt.vad.in_speech
                        await s.handle_binary(MEDIA_HEADER.pack(2, offset/48000, seq) + chunk)
                        if turn > 1 and rt.vad.in_speech:
                            # Cancellation wakes a paused worker solely to let it exit.
                            assert rt._cancel_event.is_set() or not rt._resume_event.is_set(), rt._state
                        if speaking and not rt.vad.in_speech:
                            start = time.perf_counter()
                    assert start is not None
                    record_property(f'turn_{turn}_endpoint_ms', round((start-started)*1000, 1))
                else:
                    assert await s._handle_event('input.audio.start', dict(turn=turn, seq=1))
                    for seq, offset in enumerate(range(0, len(pcm), 4800), 1):
                        packet = MEDIA_HEADER.pack(3, offset / 48000, seq) + turn.to_bytes(4, 'big')
                        await s.handle_binary(packet + pcm[offset:offset+4800])
                    start = time.perf_counter()
                    await s._handle_event('input.audio.end', dict(turn=turn, last=seq))
                await asyncio.wait_for(asyncio.gather(*tuple(s._asr_tasks)), 10)
                transcripts = [c.kwargs['text'] for c in s.emit.await_args_list
                               if c.args[0] == 'live.transcript' and c.kwargs.get('final')]
                assert len(routed) > previous and routed[-1][1] >= start
                assert transcripts == [t for t, _ in routed]
                current = transcripts[previous:]
                record_property(f'turn_{turn}_ms', round((routed[-1][1]-start)*1000, 1))
                record_property(f'turn_{turn}_audio_ms', round(len(pcm)/48, 1))
                record_property(f'turn_{turn}_text', '|'.join(current))
                if turn == 1:
                    assert '红色' in transcripts[-1]
                    await asyncio.wait_for(model.waiting.wait(), 4)
                    model.waiting.clear()
                    tid, original = s._active_task_id, rt._active_task
                    assert tid
                elif turn in (2, 3):
                    assert rt._voice_paused == (turn == 2) and rt._active_task is original
                elif turn == 4:
                    assert '蓝色' in current[0] and '不要发送' in current[-1]
                    await asyncio.wait_for(model.waiting.wait(), 4)
                    assert original.cancelled() and s._active_task_id == tid and rt.policy.forbid_submit
                    assert rt.plan.updates == current
                    assert all(text in requests[-1] for text in current)
                else:
                    assert rt.is_idle and not s._active_task_id
                assert not rt.executor.executed
        finally:
            await rt.aclose()
            await s.base_runtime.aclose()

    asyncio.run(run())


async def exercise_spoken_edit(tmp_path, monkeypatch, record_property, *, clips=None, write=None, read=None):
    from skydive_agent.api.skydive_session import MEDIA_HEADER
    from skydive_agent.audio.asr import LocalSenseVoiceASR
    from skydive_agent.llm.client import LLMCallResult
    from skydive_agent.types import ActionResult, ScreenFrame
    from test_task_recovery import Fake, session

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    model = Fake()
    writes = []
    model.interpret_task = AsyncMock(side_effect=AssertionError('unexpected reinterpretation'))

    async def revise(turns, verifier):
        return dict(single_gui=True, visible=False, submission='draft', artifact=None, acceptance=[turns[-1]])

    async def stream(messages):
        if not model.waiting.is_set():
            model.waiting.set()
            await model.allow.wait()
            yield 'type "红色"\n'
        elif not writes and '蓝色' in str(messages):
            yield 'type "蓝色"\n'
        yield 'done "ok"\n'

    def value():
        return read() if read else ''.join(writes)

    async def verify(messages):
        return LLMCallResult(json.dumps(dict(confirmed=value() == '蓝色', observation=value())))

    async def dispatch(cmd, frame):
        assert cmd.verb in ('type', 'done')
        if cmd.verb == 'type':
            writes.append(cmd.args['text'])
            if write:
                write(cmd.args['text'])
        return ActionResult(command=cmd, ok=True)

    model.interpret_interruption = revise
    model.stream_fast_action = stream
    model.verify_outcome = verify
    s = await session(tmp_path, model, synthetic_navigation=True)
    rt = s.runtime
    s._local_windows_capture = lambda: False
    s.live_on = False
    rt.executor.execute = dispatch
    rt._fresh_frame_provider = lambda seq: ScreenFrame(('field:' + value()).encode(), 200, 90, seq)
    if clips:
        rt.asr = LocalSenseVoiceASR(rt.cfg.asr, auto_download=False)
    else:
        clips = [bytes(4800)] * 2
        rt.asr.transcribe = AsyncMock(side_effect=[SimpleNamespace(text=t, elapsed_ms=1)
                                                  for t in ('输入红色', '改成蓝色，不要发送')])
    try:
        for turn, pcm in enumerate(clips, 1):
            assert await s._handle_event('input.audio.start', dict(turn=turn, seq=1))
            if turn == 2:
                model.allow.set()
                await asyncio.sleep(.25)
                record_property('stale_inputs', len(writes))
                assert not writes and not value()
            for seq, offset in enumerate(range(0, len(pcm), 4800), 1):
                header = MEDIA_HEADER.pack(3, offset/48000, seq) + turn.to_bytes(4, 'big')
                await s.handle_binary(header + pcm[offset:offset+4800])
            start = time.perf_counter()
            await s._handle_event('input.audio.end', dict(turn=turn, last=seq))
            await asyncio.wait_for(asyncio.gather(*tuple(s._asr_tasks)), 12)
            if turn == 1:
                await asyncio.wait_for(model.waiting.wait(), 5)
                old = rt._active_task
        assert old.cancelled()
        result = await asyncio.wait_for(rt._active_task, 5)
        record_property('revision_to_result_ms', round((time.perf_counter()-start)*1000, 1))
        record_property('writes', len(writes))
        assert writes == ['蓝色'] and value() == '蓝色'
        assert result['status'] == 'completed' and rt.policy.forbid_submit
    finally:
        await rt.aclose()
        await s.base_runtime.aclose()


def test_one_shot_stops_pending_input(tmp_path, monkeypatch, record_property):
    asyncio.run(exercise_spoken_edit(tmp_path, monkeypatch, record_property))


def make_runtime(tmp_path, executor):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.device_target = "windows"
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    return SkyDiveRuntime(cfg, executor=executor, asr=MockASR("打开记事本"), llm=object())


def test_parallel_final_asr_preserves_order_and_preempts_only_on_stop(tmp_path):
    async def run(second):
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        session.emit = AsyncMock()
        session._route_final_voice = AsyncMock()
        first = asyncio.Event()
        overlap = asyncio.Event()
        release = asyncio.Event()

        async def recognize(pcm, rate):
            if pcm == b"a":
                first.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    # A backend can return a stale result after cancellation.
                    pass
                return SimpleNamespace(text="打开第一份文档", elapsed_ms=100)
            overlap.set()
            return SimpleNamespace(text=second, elapsed_ms=10)

        session.runtime.asr = SimpleNamespace(transcribe=recognize)
        try:
            session._spawn_asr_job(b"a")
            await asyncio.wait_for(first.wait(), 1)
            session._spawn_asr_job(b"b")
            jobs = tuple(session._asr_tasks)
            await asyncio.wait_for(overlap.wait(), 1)
            if second != "停止":
                session._route_final_voice.assert_not_awaited()
                release.set()
            await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), 1)
            texts = [c.args[0] for c in session._route_final_voice.await_args_list]
            assert texts == (["停止"] if second == "停止" else ["打开第一份文档", second])
            assert not session._asr_tasks and not session._asr_in_flight
        finally:
            release.set()
            await session.runtime.aclose()
            await base.aclose()

    for second in ("停止", "改为第二份", "输入停止"):
        asyncio.run(run(second))


def test_stop_does_not_wait_for_speculative_open(tmp_path):
    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        prep = asyncio.create_task(asyncio.sleep(10))
        session.runtime.stop_current = AsyncMock()
        try:
            await asyncio.wait_for(session._route_final_voice("停止", prep=prep, prepared_voice={}), .4)
            session.runtime.stop_current.assert_awaited_once_with(reason="user_stop")
            assert prep.cancelling()
        finally:
            prep.cancel()
            await asyncio.gather(prep, return_exceptions=True)
            await session.runtime.aclose()
            await base.aclose()
    asyncio.run(run())


def test_pet_pause_is_bound_to_active_task_and_respects_speech(tmp_path):
    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        session._skills_allowed = lambda: True
        session._active_task_id = "new"
        rt = session.runtime
        async def pause(task, value):
            await session.handle_json(json.dumps({"type":"task.pause","data":{"task_id":task,"paused":value}}))
        await pause("old", True)
        assert rt._resume_event.is_set()
        await pause("new", True)
        assert rt._voice_paused and not rt._resume_event.is_set()
        session._asr_in_flight = 1
        await pause("new", False)
        assert not rt._resume_event.is_set()
        session._asr_in_flight = 0
        await pause("new", False)
        assert rt._resume_event.is_set()
        await rt.aclose()
        await base.aclose()
    asyncio.run(run())


def test_preparation_is_allowlisted_and_can_parse_multiple_clauses():
    assert [c.raw for c in preparation_commands("打开浏览器，然后打开计算器，再帮我查")] == [
        'open_app "Microsoft Edge"', 'open_app "Calculator"'
    ]
    for text in ("打开", "删除文件", "调高音量", "打开记事本，不对", "不要打开记事本", "打开 https://example.com"):
        assert not preparation_commands(text)
    assert voice_control("暂停一下") == "pause"
    assert voice_control("暂停") == "pause"
    assert voice_control("嗯，继续") == "resume"
    assert voice_control("不要停止播放") is None
    assert not preparation_commands("在记事本里输入，打开计算器")
    assert len(preparation_commands("打开浏览器，然后搜索资料，打开计算器")) == 1


def test_preparation_executes_before_final_and_deduplicates(tmp_path):
    async def run():
        executor = DryRunExecutor()
        rt = make_runtime(tmp_path, executor)
        cmd = match_windows_command("打开记事本")
        assert await rt.prepare_voice_command(cmd)
        assert await rt.prepare_voice_command(cmd)
        assert len(executor.executed) == 1
        assert (await rt.submit_text("打开记事本", source="voice"))["status"] == "executed"
        assert len(executor.executed) == 1
        rt.begin_voice_utterance()
        assert await rt.prepare_voice_command(cmd)
        assert len(executor.executed) == 2
        await rt.aclose()
    asyncio.run(run())


def test_stale_preparation_cannot_publish_or_seed_final(tmp_path):
    async def run(change):
        executor = DryRunExecutor()
        rt = make_runtime(tmp_path, executor)
        batch = rt._voice_prepared
        cmd = match_windows_command('打开记事本')
        rt._emit = AsyncMock()

        async def late(cmd):
            if change == 'replace':
                rt.begin_voice_utterance()
            else:
                rt.set_voice_pause(True)
                rt.set_voice_pause(False)
            return await executor.execute(cmd, None)

        executor.prepare_voice = late
        try:
            assert not await rt.prepare_voice_command(cmd, batch)
            assert not batch and not rt._voice_prepared
            rt._emit.assert_not_awaited()
        finally:
            await rt.aclose()

    for change in ('replace', 'pause'):
        asyncio.run(run(change))


def test_session_early_action_and_final_asr(tmp_path):
    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        rt = session.runtime
        fake = DryRunExecutor()
        session._wire_executor._local_executor = Mock(return_value=fake)
        await session.handle_json('{"type":"session.create","data":{"mode":"drive","drive_consent":true}}')
        rt.vad = SimpleNamespace(in_speech=True)
        session._spawn_partial_asr_job(b"\x00\x00", session._utterance_gen)
        await session._partial_asr_task
        assert [c.raw for c in fake.executed] == ['open_app "Notepad"']
        rt.vad.in_speech = False
        session._spawn_asr_job(b"\x00\x00")
        await asyncio.gather(*session._asr_tasks)
        await rt._active_task
        assert len(fake.executed) == 1
        await rt.aclose()
        await base.aclose()
    asyncio.run(run())


def test_active_task_revisions_preserve_history_and_cancel_old_work(tmp_path):
    async def run():
        rt = make_runtime(tmp_path, DryRunExecutor())
        goals = []
        cancelled = []
        async def plan(goal, *, source):
            goals.append((goal, source))
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(goal)
                raise
        rt._run_goal = plan
        await rt.submit_text("打开浏览器搜索vLLM", source="voice", wait=False)
        await asyncio.sleep(0)
        rt.set_soft_pause(True)
        assert await rt.revise_voice_task("顺便打开README")
        await asyncio.sleep(0)
        assert cancelled == ["打开浏览器搜索vLLM"]
        assert "打开浏览器搜索vLLM" in goals[1][0]
        assert "顺便打开README" in goals[1][0]
        assert goals[1][1] == "voice_revision"
        assert rt._resume_event.is_set()
        assert await rt.revise_voice_task("不对，改为搜索SGLang")
        await asyncio.sleep(0)
        assert "不对，改为搜索SGLang" in goals[2][0]
        assert len(cancelled) == 2
        await rt.aclose()
    asyncio.run(run())


def test_pause_resume_cancel_does_not_submit_fake_tasks(tmp_path):
    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        rt = session.runtime
        session._start_task = AsyncMock()
        await session._route_final_voice("暂停")
        assert rt._voice_paused and not rt._resume_event.is_set()
        rt.set_soft_pause(False)
        assert not rt._resume_event.is_set()
        await session._route_final_voice("继续")
        assert not rt._voice_paused and rt._resume_event.is_set()
        await session._route_final_voice("取消任务")
        assert rt.is_idle
        session._start_task.assert_not_called()
        await rt.aclose()
        await base.aclose()
    asyncio.run(run())


def test_session_revision_keeps_task_identity(tmp_path):
    async def run():
        base = make_runtime(tmp_path, DryRunExecutor())
        session = SkydiveAppSession(AsyncMock(), base)
        rt = session.runtime
        goals = []
        async def plan(goal, *, source):
            goals.append(goal)
            await asyncio.Event().wait()
        rt._run_goal = plan
        await session._start_task("搜索 vLLM GitHub 仓库", source="voice")
        await asyncio.sleep(0)
        original_id = session._active_task_id
        assert original_id
        session.emit = AsyncMock(wraps=session.emit)
        await session._route_final_voice("顺便打开 README")
        session.emit.assert_any_await("task.voice_update", task_id=original_id, text="顺便打开 README")
        await asyncio.sleep(0)
        assert session._active_task_id == original_id
        assert session._tasks[original_id]["state"] == "active"
        assert "顺便打开 README" in goals[-1]
        await session._route_final_voice("不对，换成 SGLang")
        await asyncio.sleep(0)
        assert session._active_task_id == original_id
        assert "不对，换成 SGLang" in goals[-1]
        await session._route_final_voice("取消任务")
        assert session._active_task_id is None
        await rt.aclose()
        await base.aclose()
    asyncio.run(run())
