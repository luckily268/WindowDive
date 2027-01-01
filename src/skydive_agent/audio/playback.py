"""Session-scoped 24 kHz mono PCM playback for the Windows voice bar."""

from __future__ import annotations

import base64
import threading
import time
from collections.abc import Callable

import numpy as np

from skydive_agent.api.skydive_session import resample_pcm16

RATE = 24_000
BLOCK = RATE * 2 // 50  # check interruption between 20 ms writes
MAX_PENDING = RATE * 2 * 5


class RealtimePlayback:
    """Only a live reply opens an output device. No audio is saved to disk."""

    def __init__(self, active: Callable[[], bool], on_error: Callable[[], None]):
        self.active = active
        self.on_error = on_error
        self._ready = threading.Condition()
        self._pending = bytearray()
        self._generation = 0
        self._closed = False
        self._worker: threading.Thread | None = None
        self._reference = b""
        self._last_write = 0.0

    def submit(self, data: dict) -> None:
        encoded = data.get("pcm")
        if (not self.active() or data.get("sample_rate", RATE) != RATE
                or not isinstance(encoded, str) or len(encoded) > MAX_PENDING * 4 // 3):
            return
        try:
            pcm = base64.b64decode(encoded, validate=True)
        except ValueError:
            return
        if not pcm or len(pcm) % 2:
            return
        with self._ready:
            if self._closed or not self.active():
                return
            if len(self._pending) + len(pcm) > MAX_PENDING:
                # Fall back to the latest chunk if playback cannot keep up.
                self._generation += 1
                self._pending.clear()
            self._pending.extend(pcm)
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="voice-playback", daemon=True)
                self._worker.start()
            self._ready.notify()

    def clear(self, *, close=False) -> None:
        with self._ready:
            self._generation += 1
            self._pending.clear()
            if close:
                self._closed = True
            if close or not self.active():
                self._reference = b""
            self._ready.notify()

    def _run(self) -> None:
        try:
            import sounddevice as sd

            while True:
                with self._ready:
                    self._ready.wait_for(lambda: self._closed or self._pending)
                    if self._closed:
                        return
                for rate in (RATE, 48_000, 44_100):
                    try:
                        with sd.RawOutputStream(samplerate=rate, channels=1,
                                                dtype="int16", latency="low") as output:
                            self._play(output, rate)
                        break
                    except Exception:
                        if rate == 44_100:
                            raise
        except Exception:
            # Missing or unavailable audio output must leave subtitles and tasks running.
            if not self._closed and self.active():
                self.on_error()
            self.clear(close=True)

    def _play(self, output, rate: int) -> None:
        while True:
            with self._ready:
                if not self._pending and not self._closed:
                    self._ready.wait(timeout=1)
                if not self.active():
                    self._pending.clear()
                if self._closed or not self._pending:
                    return
                block = bytes(self._pending[:BLOCK])
                del self._pending[:BLOCK]
                generation = self._generation
            converted = resample_pcm16(block, RATE, rate)
            with self._ready:
                if self._closed or not self.active():
                    self._pending.clear()
                    self._reference = b''
                    return
                if generation != self._generation:
                    continue
                now = time.monotonic()
                if now - self._last_write > .5:
                    self._reference = b""
                self._reference = (self._reference + block)[-RATE:]
                self._last_write = now
            output.write(converted)

    def filter_mic(self, pcm: bytes) -> bytes:
        """Silence strong, delayed playback copies without pausing the microphone.

        This guards against direct speaker loopback, not arbitrary room echoes.
        Leave distinct speech intact so users can still interrupt a reply.
        """
        if not self._reference:
            return pcm
        with self._ready:
            if time.monotonic() - self._last_write > .5:
                self._reference = b""
            ref = self._reference
        if not BLOCK <= len(pcm) <= len(ref):
            return pcm
        voice = np.frombuffer(pcm, "<i2").astype(np.float32)
        energy = float(voice @ voice)
        if not energy:
            return pcm
        played = np.frombuffer(ref, "<i2").astype(np.float32)
        # Normalize at each candidate delay so changes of speaker volume do not matter.
        corr = np.correlate(played, voice, mode="valid")
        sums = np.cumsum(np.r_[0, played * played], dtype=np.float64)
        power = sums[voice.size:] - sums[:-voice.size]
        score = np.divide(corr * corr, power, out=np.zeros_like(power), where=power > 0)
        lag = int(score.argmax())
        if score[lag] <= .85 ** 2 * energy:
            return pcm
        # Subtract the best-fit delayed copy, not the user's simultaneous speech.
        gain = float(corr[lag] / power[lag])
        residual = voice - gain * played[lag:lag + voice.size]
        if residual @ residual <= voice.size:  # PCM quantization noise
            return bytes(len(pcm))
        return np.clip(np.rint(residual), -32768, 32767).astype('<i2').tobytes()
