"""ModelBest MiniCPM-o 5.5 cloud full-duplex function calling client.

Wire format follows OpenBMB/MiniCPM-o-Demo's playground session controller
and app/shared/core/realtime-client.js. The public gateway chooses a reference
voice via ref_audio_lang. Never use microphone input as a reference voice.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

import numpy as np
import websockets
from PIL import Image

from .realtime_bridge import resolve_ws_proxy


class MiniCPMError(RuntimeError):
    """Safe to display. Never expose upstream payloads, URLs or auth headers."""


class UploadLimit(MiniCPMError):
    """The next message would exceed this app session's upload allowance."""


@dataclass
class UploadBudget:
    used: int = 0
    exhausted_at: int = 0


@dataclass
class UploadUsage:
    # UTF-8 application payload, excluding HTTP upgrade, TLS and WS framing.
    attempted_bytes: int = 0
    sent_bytes: int = 0
    audio_b64_bytes: int = 0
    video_b64_bytes: int = 0
    media_units: int = 0
    blocked: int = 0


def _endpoint(url: str, model: str, video: bool) -> str:
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        raise MiniCPMError("MiniCPM-o API 地址无效。") from None
    if (parsed.scheme not in ("https", "wss")
            or parsed.netloc not in ("api.modelbest.cn", "api.modelbest.ai")
            or parsed.path.rstrip("/") not in ("", "/v1", "/v1/realtime")
            or parsed.query or parsed.fragment):
        raise MiniCPMError("请使用 https://api.modelbest.cn 或 https://api.modelbest.ai。")
    query = urlencode({"model": model, "mode": "omni" if video else "audio", "ref_audio_lang": "zh"})
    return f"wss://{parsed.netloc}/v1/realtime?{query}"


def _audio_input(pcm: bytes) -> str:
    # One second of mono PCM16 at 24 kHz -> 16000 little-endian float32 samples.
    samples = np.frombuffer(pcm, "<i2").astype("<f4") / 32768.0
    down = np.empty(16000, dtype="<f4")
    down[::2] = samples[::3]
    down[1::2] = (samples[1::3] + samples[2::3]) * 0.5
    return base64.b64encode(down).decode("ascii")


def _audio_output(data: str, rate: int) -> bytes:
    try:
        samples = np.frombuffer(base64.b64decode(data, validate=True), "<f4")
        if not len(samples) or not 8000 <= rate <= 48000 or not np.isfinite(samples).all():
            raise ValueError
    except (ValueError, TypeError):
        raise MiniCPMError("MiniCPM-o 返回了无效音频。") from None
    if rate != 24000:
        samples = np.interp(np.arange(0, len(samples), rate / 24000), np.arange(len(samples)), samples)
    return np.clip(np.rint(samples * 32768), -32768, 32767).astype("<i2").tobytes()


def _server_error(code: Any) -> MiniCPMError:
    # Don't display server-supplied details. Some gateways echo the request.
    if code in (401, 403, "unauthorized", "invalid_api_key", "authentication_error"):
        return MiniCPMError("MiniCPM-o 鉴权失败，请检查 ModelBest API Key 和服务权限。")
    if code in (429, "rate_limit_exceeded", "worker_busy", "quota_exceeded"):
        return MiniCPMError("MiniCPM-o 服务繁忙或额度受限，请检查额度或稍后重试。")
    if code in ("invalid_request", "input_mode_error", "init_timeout"):
        return MiniCPMError("MiniCPM-o 会话参数无效或初始化超时，请检查模型与输入模式。")
    return MiniCPMError("MiniCPM-o 会话异常结束，请检查网络和服务状态。")


class MiniCPMClient:
    """One active connection. The caller drives the audio clock and reads events."""

    def __init__(self, *, api_key: str, instructions: str, tools: list[dict],
                 url: str = "https://api.modelbest.cn", model: str = "MiniCPM-o-5.5",
                 video: bool = False, budget: UploadBudget | None = None, upload_limit: int = 128 << 20):
        self.budget = budget or UploadBudget()
        self.upload_limit = upload_limit
        self.usage = UploadUsage()
        self._url = _endpoint(url, model, video)
        self._key = api_key.strip()
        self._video = video
        self._instructions = instructions
        self._tools = tools
        self._ws = None
        self._generation = 0
        self._revoked = False
        self._connecting = False
        self._pcm = bytearray()
        self._frame: bytes | None = None
        self._serial = 0
        self._calls: set[str] = set()
        self._speaking = False

    def _require_ready(self):
        if self._revoked or self._ws is None or self._connecting:
            raise MiniCPMError('MiniCPM-o 会话尚未就绪。')

    def _require_current(self, generation):
        if self._revoked or generation != self._generation:
            raise MiniCPMError('MiniCPM-o 会话已失效。')

    async def connect(self) -> None:
        if self._revoked:
            raise MiniCPMError('MiniCPM-o 会话已撤销。')
        if self._ws is not None or self._connecting:
            raise MiniCPMError("MiniCPM-o 会话已连接。")
        if self.budget.exhausted_at >= self.upload_limit or self.budget.used >= self.upload_limit:
            self.usage.blocked += 1
            raise UploadLimit('MiniCPM-o 本次会话上传预算不足。')
        if not self._key or not self._key.isascii() or not self._key.isprintable():
            raise MiniCPMError("请填写有效的 ModelBest API Key。")
        params = inspect.signature(websockets.connect).parameters
        headers = "additional_headers" if "additional_headers" in params else "extra_headers"
        options: dict[str, Any] = {
            headers: {"Authorization": f"Bearer {self._key}"},
            "subprotocols": ["map.realtime"], "max_size": 4 * 1024 * 1024,
            "open_timeout": 10, "close_timeout": 2, "compression": None,
        }
        generation = self._generation
        self._connecting = True
        try:
            async with asyncio.timeout(30):
                if "proxy" in params:
                    options["proxy"] = await asyncio.to_thread(resolve_ws_proxy, self._url)
                    self._require_current(generation)
                ws = await websockets.connect(self._url, **options)
                if self._revoked or generation != self._generation:
                    # close() could not see a socket that was still dialing.
                    with suppress(Exception):
                        await ws.close()
                    self._require_current(generation)
                self._ws = ws
                await self._send({
                    "type": "session.init",
                    "payload": {
                        "fc_duplex": True, "generate_audio": True,
                        "system": {
                            "segments": [{"kind": "text", "text": self._instructions}],
                            "tools": [{"type": "function", "function": tool} for tool in self._tools],
                        },
                        **({"max_slice_nums": 2} if self._video else {}),
                    },
                })
                # The gateway may emit session.queued / queue_update / queue_done first.
                while (await self._read())["type"] != "session.created":
                    pass
                self._connecting = False
        except (MiniCPMError, asyncio.CancelledError):
            if generation == self._generation:
                await self.close()
            raise
        except TimeoutError:
            if generation == self._generation:
                await self.close()
            raise MiniCPMError("MiniCPM-o 连接或排队超时，请稍后重试。") from None
        except Exception as exc:
            if generation == self._generation:
                await self.close()
            status = getattr(getattr(exc, "response", exc), "status_code", None)
            raise _server_error(status) from None

    async def _write(self, ws, raw, media=None):
        size = len(raw.encode('utf-8'))
        # Reserve without yielding: concurrent tools and media share the cap.
        # A failed/cancelled write may already have reached the provider.
        if self.budget.exhausted_at >= self.upload_limit or self.budget.used + size > self.upload_limit:
            self.budget.exhausted_at = max(self.budget.exhausted_at, self.upload_limit)
            self.usage.blocked += 1
            raise UploadLimit('MiniCPM-o 本次会话上传预算不足。')
        self.budget.used += size
        self.usage.attempted_bytes += size
        if media:
            self.usage.media_units += 1
            self.usage.audio_b64_bytes += len(media['audio_base64'])
            self.usage.video_b64_bytes += sum(map(len, media.get('video_frames', ())))
        await ws.send(raw)
        self.usage.sent_bytes += size

    async def _send(self, event: dict) -> None:
        if event['type'] != 'session.init':
            self._require_ready()
        generation = self._generation
        try:
            async with asyncio.timeout(8):
                await self._write(self._ws, json.dumps(event, ensure_ascii=False), event.get('input'))
        except UploadLimit:
            raise
        except Exception:
            raise MiniCPMError("MiniCPM-o 发送失败，请检查连接。") from None
        self._require_current(generation)

    async def _read(self) -> dict:
        generation = self._generation
        try:
            async with asyncio.timeout(30):
                event = json.loads(await self._ws.recv())
        except TimeoutError:
            raise MiniCPMError("MiniCPM-o 响应超时。") from None
        except Exception:
            raise MiniCPMError("MiniCPM-o 连接中断或响应无效。") from None
        self._require_current(generation)
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise MiniCPMError("MiniCPM-o 事件格式无效。")
        if event["type"] in ("error", "session.closed"):
            error = event.get("error")
            code = error.get("code") if isinstance(error, dict) else event.get("reason")
            raise _server_error(code)
        return event

    async def push_frame(self, jpeg: bytes) -> None:
        self._require_ready()
        if self._video:
            self._frame = jpeg

    async def push_audio_24k(self, pcm: bytes) -> str | None:
        self._require_ready()
        self._pcm.extend(pcm)
        sent = None
        while len(self._pcm) >= 48000:
            self._serial += 1
            data = {
                "input_id": f"u{self._serial}",
                "audio_base64": _audio_input(self._pcm[:48000]),
                "sample_rate": 16000,
            }
            del self._pcm[:48000]
            if self._video:
                if not self._frame:
                    # Omni requires exactly one image even before screen capture starts.
                    out = io.BytesIO()
                    Image.new("RGB", (224, 224)).save(out, "JPEG")
                    self._frame = out.getvalue()
                data["video_frames"] = [base64.b64encode(self._frame).decode("ascii")]
            await self._send({"type": "input.append", "input": data})
            sent = data["input_id"]
        return sent

    async def tool_result(self, call_id: str, result: str) -> None:
        await self._send({"type": "input.tool_result", "tool_call_id": call_id, "content": result})

    async def notify(self, text: str) -> None:
        if text.strip():
            await self._send({"type": "input.standalone_event", "content": text})

    async def events(self) -> AsyncIterator[dict]:
        """Emit speech and completed tool calls. Never expose think tokens or partial calls."""
        self._require_ready()
        generation = self._generation
        while self._ws is not None and generation == self._generation:
            try:
                event = await self._read()
            except MiniCPMError:
                if self._ws is None or generation != self._generation:
                    return
                raise
            if generation != self._generation:
                return
            kind = event["type"]
            if kind == "response.spoken.delta":
                steps = event.get("steps", [])
                if not isinstance(steps, list):
                    steps = []
                text = "".join(s["text"] for s in steps
                               if isinstance(s, dict) and s.get("kind") == "text"
                               and isinstance(s.get("text"), str)) or event.get("text")
                if isinstance(text, str) and text:
                    self._speaking = True
                    yield {"type": "text", "text": text}
                if generation != self._generation:
                    return
                if event.get("audio"):
                    pcm = _audio_output(event["audio"], event.get("sample_rate", 24000))
                    self._speaking = True
                    yield {"type": "audio", "pcm": pcm}
            elif kind == "response.spoken.end" and self._speaking:
                # slot_eos, slot_end and tts_pad only end a slice within the turn.
                # A transition to listen ends a turn without flushing its audio tail.
                reason = event.get("reason")
                if reason in ("turn_eos", "listen", "interrupted"):
                    self._speaking = False
                    yield {"type": "interrupted" if reason == "interrupted" else "done"}
            elif kind in ("response.tool_call.done", "response.tool_call.abort"):
                call_id, call = event.get("tool_call_id"), event.get("call")
                if not isinstance(call_id, str) or not call_id or call_id in self._calls:
                    continue
                # A late replay after an abort must not resurrect the cancelled operation.
                self._calls.add(call_id)
                if kind.endswith(".abort") or event.get("error") or not isinstance(call, dict):
                    continue
                name, args = call.get("name"), call.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = None
                if not isinstance(name, str) or not name or not isinstance(args, dict):
                    await self.tool_result(call_id, "工具调用参数格式无效，请检查后重试。")
                    continue
                yield {"type": "tool", "name": name, "call_id": call_id, "arguments": args}

    def revoke(self) -> None:
        # Invalidate even late callbacks while the foreground waits for jobs to drain.
        self._revoked = True
        self.discard_media()

    def discard_media(self) -> None:
        self._pcm.clear()
        self._frame = None

    async def close(self) -> None:
        self._generation += 1
        self._connecting = False
        ws, self._ws = self._ws, None
        self.discard_media()
        self._serial = 0
        self._speaking = False
        self._calls.clear()
        if ws is not None:
            if not self.usage.blocked:
                with suppress(Exception):
                    async with asyncio.timeout(1):
                        await self._write(ws, '{"type":"session.close"}')
            with suppress(Exception):
                await ws.close()
