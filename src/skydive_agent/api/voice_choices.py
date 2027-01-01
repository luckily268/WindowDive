"""Windows companion only. Keep candidate lists, file identities and the dictionary local."""
import asyncio
import os
import sqlite3
from ..actions.voice_targets import VoiceTargets, TargetResult, CHOICE_TTL
from ..windows_skills import home


def _document_windows(filename, *, scan):
    """Keep only matching window handles, never titles, screenshots or contents."""
    if os.name != "nt" or not filename:
        return set(), None
    import ctypes as ct
    from ctypes import wintypes as wt
    user = ct.WinDLL("user32")
    user.GetForegroundWindow.restype = wt.HWND
    active = user.GetForegroundWindow()
    matched = set()
    buf = ct.create_unicode_buffer(1024)
    name = filename.casefold()

    @ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def observe(hwnd, _):
        h = wt.HWND(hwnd)
        if not user.IsWindowVisible(h) or user.IsIconic(h) or not user.GetWindowTextW(h, buf, len(buf)):
            return True
        title = buf.value.casefold()
        if title == name or title.startswith((name + " - ", name + " — ", name + " – ")):
            matched.add(hwnd)
        return True

    if scan:
        if not user.EnumWindows(observe, 0):
            return None, None
    elif active:
        observe(active, 0)
    return matched, active if active in matched else None


class VoiceChoices:
    def _names_allowed(self):
        return ("voice_targets_v1" in self.client_capabilities and self._skills_allowed()
                and self.runtime.cfg.agent.windows_local_commands and not self.ending)

    def _names(self):
        if self._voice_targets is None:
            state = home() if self.runtime.cfg.context.persistent_desktop_memory else None
            self._voice_targets = VoiceTargets(state)
        return self._voice_targets

    async def _clear_choices(self):
        if timer := getattr(self, "_choice_timer", None):
            timer.cancel()
            self._choice_timer = None
        if self._voice_targets:
            self._voice_targets.clear()
        if self._choice_token:
            self._choice_token = ""
            await self.emit("target.choices", choices=[])

    async def _expire_choices(self, token):
        async with self.dispatch_lock:
            if self._choice_token == token and not self.ending:
                await self._clear_choices()

    async def _voice_choice(self, transcript, token):
        if not VoiceTargets.choice_reply(transcript):
            return False
        async with self.dispatch_lock:
            if (token == self._choice_token and self._names_allowed() and self._names().pending
                    and self.runtime.is_idle and not self._active_task_id):
                await self._dispatch(transcript, source="voice")
            self.runtime.set_soft_pause(False)
            return True

    async def _dictionary(self, data):
        if not self._names_allowed():
            return False
        op = data.get("op")
        alias, target = data.get("alias"), data.get("target")
        if op not in ("list", "remove", "set"):
            return False
        if op != "list" and (not isinstance(alias, str) or not 0 < len(alias) <= 32):
            return False
        if op == "set" and (not isinstance(target, str) or not 0 < len(target) <= 512):
            return False
        names = self._names()
        msg = ""
        try:
            if op == "set":
                await asyncio.to_thread(names.set_alias, alias, target)
                msg = "已保存别名"
            if op == "remove":
                await asyncio.to_thread(names.remove_alias, alias)
                msg = "已移除别名"
            items = await asyncio.to_thread(names.aliases)
        except (sqlite3.Error, OSError, ValueError) as exc:
            await self.emit("target.dictionary", message=str(exc) if isinstance(exc, ValueError) else "个人词典暂时不可用")
            return False
        await self.emit("target.dictionary", items=items, message=msg,
                        persistent=self.runtime.cfg.context.persistent_desktop_memory)
        return True

    async def _pick_candidate(self, data):
        async with self.dispatch_lock:
            if (not self._names_allowed() or self._active_task_id or not self.runtime.is_idle
                    or not self._choice_token or data.get("token") != self._choice_token
                    or type(data.get("index")) is not int or not 0 <= data["index"] <= 3):
                return False
            if not data["index"]:
                await self._clear_choices()
                return True
            return await self._dispatch(f"第{data['index']}个", source="text", selection=data)

    async def _resolve_target(self, text, source, selection):
        from ..agent.visual_handoff import origin
        voice = origin.get() if source == "voice" else None
        names = self._names()
        generation = self._speech_cancel_gen
        try:
            if selection:
                result = await asyncio.to_thread(names.select, selection["token"], selection["index"])
            else:
                result = await asyncio.to_thread(names.resolve, text, voice=source == "voice")
        except (OSError, ValueError, sqlite3.Error, ImportError):
            result = TargetResult("reply", message="本地匹配暂时不可用，请检查个人词典和文件位置。")
        if voice and not voice.valid():
            return None
        if generation != self._speech_cancel_gen or not self._names_allowed():
            await self._clear_choices()
            return None
        if self._choice_token or result.kind == "choose":
            if timer := getattr(self, "_choice_timer", None):
                timer.cancel()
            self._choice_token = result.token if result.kind == "choose" else ""
            if token := self._choice_token:
                loop = asyncio.get_running_loop()
                self._choice_timer = loop.call_later(CHOICE_TTL, lambda: loop.create_task(self._expire_choices(token)))
            await self.emit("target.choices", choices=list(result.choices), token=self._choice_token)
        if result.kind == "prepare" and not result.confidential:
            # Don't depend on the model guessing which directory held a selected basename.
            # Keep the full path and launch token in this process. Recheck the foreground
            # on the next turn instead of using a frame captured while the user spoke.
            from ..context.desktop import speech_frame
            try:
                await self._open_target(result, generation)
            except (ValueError, OSError, sqlite3.Error):
                return TargetResult("reply", message="未能打开匹配的文件，已暂停后续操作，请检查文件位置。")
            speech_frame.set(None)
            if generation != self._speech_cancel_gen or not self._names_allowed():
                return None
        return result

    async def _open_target(self, result, generation):
        from ..agent.visual_handoff import origin
        voice = origin.get()
        epoch = self.runtime._pause_generation
        def allowed():
            return ((voice is None or voice.valid())
                    and generation == self._speech_cancel_gen and self._names_allowed()
                    and epoch == self.runtime._pause_generation and not self.runtime._cancel_event.is_set())
        return await asyncio.to_thread(self._names().open_document, result.token, allowed=allowed)

    def _private_open(self, result):
        """Bind one local file to one approval. The runtime worker keeps the socket free for the reply."""
        generation = self._speech_cancel_gen
        async def launch():
            return await self._open_target(result, generation)
        return launch

    async def _answer_target(self, goal, result):
        """Local replies do not create a model conversation or hold the desktop queue."""
        generation = self._speech_cancel_gen
        self._task_serial += 1
        tid = self._active_task_id = str(self._task_serial)
        from ..agent.visual_handoff import origin
        if voice := origin.get():
            voice.bind_task(tid)
        rec = self._tasks[tid] = dict(task_id=tid, title=goal, state="active", notes=[], skill=True)
        await self.emit("task.updated", **rec)
        answer = result.message
        status = "completed" if result.kind != "reply" or answer.startswith("已") else "needs_input"
        try:
            if result.kind == "choose":
                status = "choose_file"
                rows = [f"{i}. {item}" for i, item in enumerate(result.choices, 1)]
                answer = "\n".join([answer, *rows])
            elif result.kind == "open":
                status = "cancelled"
                if generation != self._speech_cancel_gen or not self._names_allowed():
                    return False
                try:
                    before, focused = await asyncio.to_thread(_document_windows, result.filename, scan=True)
                    answer = await self._open_target(result, generation)
                    status = "executed"
                    # A successful shell dispatch can still leave an app chooser
                    # or another file in front. Never launch twice to verify it.
                    for delay, scan in ((0, False), (.08, False), (.16, True), (.32, False), (.55, True)):
                        await asyncio.sleep(delay)
                        if generation != self._speech_cancel_gen or not self._names_allowed():
                            break
                        visible, active = await asyncio.to_thread(_document_windows, result.filename, scan=scan)
                        if before is not None and visible and (visible - before or (active and active != focused)):
                            answer = f"已打开 {result.filename}。"
                            status = "completed"
                            break
                except (OSError, ValueError, sqlite3.Error) as exc:
                    answer = str(exc) if isinstance(exc, ValueError) else "未能打开文档，请检查文件和默认应用。"
                    status = "error"
            self.append_task_note(answer)
            await self.emit("say", text=answer, task_id=tid)
            return True
        finally:
            if self._active_task_id == tid:
                await self._close_active_tasks("stopped" if status == "error" else "done",
                                               outcome=status, reason=answer if status == "error" else "")
                await self.set_label("Listening" if self.live_on else "Idle")
            self.runtime.set_soft_pause(False)
