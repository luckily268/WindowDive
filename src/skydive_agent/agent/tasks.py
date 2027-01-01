"""Windows checkpoints. A queue is live only in the session that created it."""
from collections import deque
import asyncio
import json
import os
import re
import sqlite3
import time
from uuid import uuid4

from ..context.layers import _PRIVATE, private_request
from .delivery import capture_name, capture_session

WEEK = 7 * 86400
# The service can have several connected desktop clients. Never offer a live job.
_live = set()
# Resume can yield to another client before the runtime claims its checkpoint.
_resuming = {}

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes

    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    _kernel.CreateMutexW.restype = _kernel.OpenMutexW.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = [wintypes.HANDLE]


def _owner_name(ident):
    return 'Global\\WindowDive.Checkpoint.' + ident


def _busy(ident):
    if ident in _live:
        return True
    if os.name != 'nt':
        return False
    if not isinstance(ident, str) or not re.fullmatch('[a-f0-9]{32}', ident):
        return True
    handle = _kernel.OpenMutexW(0x00100000, False, _owner_name(ident))  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() != 2  # Only ERROR_FILE_NOT_FOUND proves absence.
    _kernel.CloseHandle(handle)
    return True


def clean(value):
    if isinstance(value, str):
        return "[敏感内容已省略]" if _PRIVATE.search(value) else value
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: v if k in ("sha256", "来源", "url_digest", "采集摘要") and isinstance(v, str)
                and re.fullmatch("[a-f0-9]{64}", v) else clean(v) for k, v in value.items()}
    return value


def clean_captures(records):
    cleaned = clean(records)
    for original, saved in zip(records, cleaned):
        if capture_name(original.get("file")):
            saved["file"] = original["file"]
            if capture_session(original.get("capture_session")):
                saved["capture_session"] = original["capture_session"]
    return cleaned


def unresolved_effect(job):
    if job.get('external_pending') or job.get('uncertain_effect'):
        return True
    inflight = job.get('inflight') or ''
    if not inflight:
        return False
    # Older GUI checkpoints only had a verb; a review is not replay permission.
    return bool(job.get('pending_key') or ('external_pending' not in job and (
        inflight.startswith('直接调用技能 · ') or inflight.rsplit(' · ', 1)[-1] in {
            'hotkey', 'press', 'type', 'click', 'double_click', 'right_click', 'mouse_down', 'mouse_up', 'drag'})))


def resume_number(text):
    text = text.replace("继续执行", "继续").replace("恢复执行", "恢复")
    match = re.fullmatch(r"(?:请)?(?:继续|恢复)(?:刚才|上次|之前|昨天)?的?(?:未完成的?)?(?:任务)?(?:第?([一二三四五六七八九\d]+)(?:个任务|号)?)?", text.strip(" 。！"))
    if not match:
        return None
    raw = match[1] or "0"
    return int(raw.translate(str.maketrans("一二三四五六七八九", "123456789"))) if len(raw) <= 4 else -1


class TaskShelf:
    def __init__(self, path):
        self.db = sqlite3.connect(path or ":memory:", timeout=.3)
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, stamp REAL, payload TEXT)")
        self.queue = deque()
        self.current = None
        self._owners = {}
        self.prune()

    def _reserve(self, ident):
        # Keep a non-inheritable handle for the job lifetime, not a thread lock.
        # Windows closes it on process exit even when no cleanup code runs.
        if ident in _live:
            return False
        handle = None
        if os.name == 'nt':
            ctypes.set_last_error(0)
            handle = _kernel.CreateMutexW(None, False, _owner_name(ident))
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                _kernel.CloseHandle(handle)
                return False
        self._owners[ident] = handle
        _live.add(ident)
        return True

    def release(self, ident):
        if ident in self._owners:
            handle = self._owners.pop(ident)
            if handle:
                _kernel.CloseHandle(handle)
            _live.discard(ident)

    def prune(self):
        cutoff = time.time() - WEEK
        with self.db:
            expired = self.db.execute("SELECT id FROM jobs WHERE stamp <= ?", (cutoff,)).fetchall()
            self.db.executemany("DELETE FROM jobs WHERE id=? AND stamp <= ?",
                                ((ident, cutoff) for ident, in expired if not _busy(ident) and ident not in _resuming))

    def put(self, job, *, expected=None):
        with self.db:
            if any(private_request(text) for text in (job['goal'], *job['updates'])):
                # Do not let a private task leak through facts, check keys or tool outputs.
                job = {key: job[key] for key in ('id', 'created', 'mode') if key in job} | dict(
                    external_pending=unresolved_effect(job),
                    goal='[敏感内容已省略]', reason='私密任务，不可恢复', steps=[], updates=[], facts=[], results=[],
                    actions=[], completed=0, calls=0, inflight='请核对未决操作' if job.get('inflight') else '')
            payload = {k: v if k in ("id", "handled", "pending_key") else clean(v)
                       for k, v in job.items() if k != "evidence"}
            if "evidence" in job:
                payload["evidence"] = clean_captures(job["evidence"])
            # A verifier fingerprint can contain a run of eight digits. Keep
            # this typed field only, never exempt user text from redaction.
            for query, report in job.get("checks", {}).items():
                digest = report.get("文件摘要")
                if isinstance(digest, str) and re.fullmatch("[0-9a-f]{16}", digest):
                    payload["checks"][query]["文件摘要"] = digest
            receipt = job.get("desktop_receipt")
            if isinstance(receipt, dict):
                from ..native_capture import CAPTURE_FILE
                # Preserve only the generated PNG basename, never arbitrary tool text.
                name = receipt.get("file")
                if isinstance(name, str) and re.fullmatch(CAPTURE_FILE, name):
                    payload["desktop_receipt"]["file"] = name
            values = (job['id'], time.time(), json.dumps(payload, ensure_ascii=False))
            if expected is not None:
                # Never recreate a discarded checkpoint or replace a newer revision.
                return self.db.execute('INSERT OR REPLACE INTO jobs SELECT ?,?,? FROM jobs '
                                       'WHERE id=? AND rowid=? AND stamp=?',
                                       (*values, job['id'], *expected)).rowcount == 1
            self.db.execute('INSERT OR REPLACE INTO jobs VALUES(?,?,?)', values)
            return True

    def make(self, goal, mode, queued=False):
        job = dict(id=uuid4().hex, goal=goal, mode=mode, created=time.time(), reason="等待执行" if queued else "运行中断",
                   actions=[], inflight="", steps=[], updates=[], facts=[], results=[], completed=0, calls=0)
        if not self._reserve(job['id']):
            raise RuntimeError('checkpoint already in use')
        try:
            self.put(job)
        except BaseException:
            self.release(job['id'])
            raise
        if queued:
            self.queue.append(job)
        else:
            self.current = job
        return job

    def available(self, *, versions=None):
        self.prune()
        jobs = []
        for ident, row_id, stamp, raw in self.db.execute("SELECT id,rowid,stamp,payload FROM jobs ORDER BY stamp DESC"):
            if not _busy(ident):
                try:
                    jobs.append(json.loads(raw))
                except ValueError:
                    continue
                if versions is not None:
                    # put() replaces the row, so changes are distinct even on
                    # Windows clocks that report the same time for two saves.
                    versions[ident] = (row_id, stamp)
        return jobs

    def clear_saved(self, versions):
        """Delete only displayed checkpoints that haven't changed or been claimed."""
        # A competing claim replaces the row. Check both ownership and version.
        with self.db:
            removed = self.db.executemany(
                "DELETE FROM jobs WHERE id=? AND rowid=? AND stamp=?",
                ((ident, *version) for ident, version in versions.items()
                 if not _busy(ident) and ident not in _resuming))
        return removed.rowcount

    def remove(self, ident):
        if ident not in self._owners and _busy(ident):
            return
        with self.db:
            self.db.execute("DELETE FROM jobs WHERE id=?", (ident,))
        self.queue = deque(j for j in self.queue if j["id"] != ident)
        self.release(ident)

    def resume_current(self, job):
        ticket = _resuming.get(job['id'])
        return bool(ticket and ticket[0] is self and ticket[2]())

    def claim(self, job, *, resume=False):
        expected = None
        if resume:
            if not self.resume_current(job) or job['id'] in _live or self.current:
                return False
            expected = _resuming[job['id']][1]
        reserved = job['id'] not in self._owners
        if reserved and not self._reserve(job['id']):
            return False
        saved = False
        try:
            saved = self.put(dict(job, reason='运行中断'), expected=expected)
            if not saved:
                return False
        finally:
            if not saved and reserved:
                self.release(job['id'])
        job['reason'] = '运行中断'
        self.current = job
        return True

    def snapshot(self, plan, policy):
        job = self.current
        if not job:
            return
        if plan and not plan.direct:
            job.update(steps=plan.steps, completed=plan.completed, facts=plan.facts,
                       graph=plan.graph.snapshot(),
                       contract=plan.contract, contract_verifier=plan.contract_verifier,
                       desktop_receipt=plan.desktop_receipt,
                       review_required=plan.review_required, evidence_page=plan.evidence_page,
                       review_feedback=plan.review_feedback, review_progress=plan.review_progress,
                       review_retries=plan.review_retries, repairs=plan.repairs, repair_gaps=plan.repair_gaps,
                       pending_recheck=plan.pending_recheck, pending_batch=plan.pending_batch, prior_facts=plan.prior_facts,
                       control_scan_done=plan.control_scan_done, controls_unavailable=plan.controls_unavailable,
                       verification_issue=plan.failed_check(), results=plan.results[-6:], checks=plan.checks, evidence=plan.evidence,
                       updates=plan.updates, calls=plan.calls,
                       status=plan.status, handled=list(plan.handled), uncertain_effect=plan.uncertain_effect)
        if policy:
            job.update(mode=policy.key, executed=policy.steps)
        self.put(job)

    def before(self, description, key="", *, external=False):
        if self.current:
            self.current["pending_key"] = key
            self.current["inflight"] = description
            self.current["external_pending"] = external
            self.put(self.current)

    def after(self, description):
        if self.current:
            job = self.current
            job["actions"] = (job["actions"] + [description])[-32:]
            job["inflight"] = ""
            job.pop("pending_key", None)
            job.pop("external_pending", None)
            self.put(job)

    def finish(self, discard, reason):
        if self.current:
            job = self.current
            if discard:
                self.remove(job["id"])
            else:
                job["reason"] = reason or "任务中断"
                self.put(job)
                self.release(job['id'])
            self.current = None

    def detach_queue(self):
        while self.queue:
            self.release(self.queue.popleft()['id'])

    def close(self):
        self.detach_queue()
        for ident in list(self._owners):
            self.release(ident)
        self.db.close()


def review(job):
    """Read-only projection of a checkpoint. Never execute saved actions."""
    lines = list(job.get("actions", [])[-12:])
    checks = job.get("checks", {})
    for report in checks.values():
        lines.extend(report.get("问题", [])[:3])
    issue = job.get("verification_issue")
    if issue:
        lines.append(issue)
    return lines


class TaskControl:
    """Foreground ownership and queue transitions on the session event loop."""

    def _progress_reply(self):
        # Speak only task state. Never feed screenshots, tool output or model notes
        # into the interruption classifier, or equate a click with a completed goal.
        rt = self.runtime
        plan = rt.plan
        prefix = "任务已暂停。" if rt._voice_paused else ""
        if plan and plan.steps:
            total = len(plan.steps)
            done = min(plan.completed, total)
            current = ("当前步骤是" + clean(plan.steps[done])[:80]) if done < total else "正在确认最终结果"
            return f"{prefix}当前计划进度 {done}/{total}，{current}。"
        if rt.shelf.current.get("inflight"):
            return prefix + "当前操作已发出，正在等待结果。"
        if plan and not plan.calls:
            return prefix + "正在规划，还没有确认完成的步骤。"
        return prefix + "任务仍在处理中，还没有确认最终结果。"

    async def handle_voice_update(self, text, utterance_gen):
        """Resolve one final utterance against the worker it interrupted."""
        rt = self.runtime
        tid, worker, plan = self._active_task_id, rt._active_task, rt.plan
        interpret = getattr(rt.llm, "interpret_interruption", None)
        if utterance_gen is None:
            utterance_gen = self._utterance_gen
        contract = None
        if (interpret and tid and worker and not worker.done() and rt._state == "running"
                and rt.policy and rt.policy.automatic and rt.shelf and rt.shelf.current
                and self._skills_allowed() and not self._tasks.get(tid, {}).get("skill")
                and not (plan and (plan.pending or plan.direct or plan.private_document))
                and not text.startswith("补充要求")):
            # Keep consuming audio while the worker computes. Desktop dispatch remains
            # gated until we know whether the user is retracting the previous command.
            if rt._resume_event.is_set():
                rt.set_soft_pause(True)
            generation = self._speech_cancel_gen
            job = rt.shelf.current
            turns = [plan.goal, *plan.updates] if plan else [rt._current_goal]
            started = time.monotonic()
            try:
                async with asyncio.timeout(5):
                    decision = await interpret([*turns, text], plan.verifier if plan else None)
                outcome = "amend" if isinstance(decision, dict) else decision
            except Exception as exc:
                # Unknown intent must neither resume a rejected operation nor enqueue speech.
                decision = None
                outcome = type(exc).__name__
            print(f"[VOICE] route={outcome} elapsed_ms={(time.monotonic()-started)*1000:.0f}", flush=True)
            if (asyncio.current_task().cancelling() or generation != self._speech_cancel_gen or tid != self._active_task_id
                    or worker is not rt._active_task or worker.done() or rt._state != "running"
                    or self.ending or not self._skills_allowed()):
                return True
            if (not rt.shelf or rt.shelf.current is not job or rt.plan is not plan
                    or (plan and (plan.pending or turns != [plan.goal, *plan.updates]))):
                decision = None
            if decision == "cancel":
                await rt.stop_current(reason="user_stop")
                return True
            if decision in ("progress", "new"):
                self._pending_asr_elapsed_ms = None
                if decision == "new":
                    await self.enqueue(text)
                else:
                    await self.emit("say", text=self._progress_reply(), task_id=tid)
                if worker is rt._active_task and not rt.vad.in_speech and utterance_gen == self._utterance_gen:
                    rt.set_soft_pause(False)
                    await self.set_label("Paused" if rt._voice_paused else "Working")
                return True
            if not isinstance(decision, dict):
                rt.set_voice_pause(True)
                await self.set_label("Paused", detail="Task paused")
                if decision != "pause":
                    await self.emit("say", task_id=tid, text="没能确认这句要求，任务已暂停。请再说一次，或说「继续」。")
                return True
            contract = decision
        revising = worker is not None and not worker.done() and rt._state == 'running'
        if not await rt.revise_voice_task(text, contract=contract):
            # A stop that won during cancellation must not turn the amendment into a new task.
            return revising
        # submit_text opens the dispatch gate. A later utterance still owns its
        # pause, even if its recognition finishes before this coroutine returns.
        if rt.vad.in_speech or utterance_gen != self._utterance_gen:
            rt.set_soft_pause(True)
        self.append_task_note(f"Voice update: {text}")
        if tid and tid == self._active_task_id:
            await self.emit("task.voice_update", task_id=tid, text=text)
        await self.set_label("Working", detail="Action")
        return True

    async def publish_tasks(self, note="", *, clear_ack=None):
        shelf = self.runtime.shelf
        if not shelf or not self._skills_allowed():
            return
        versions = {}
        try:
            saved = shelf.available(versions=versions)
        except sqlite3.Error:
            note = "任务列表暂时无法刷新，请稍后重试。"
        else:
            if versions != self.saved_versions:
                self.clear_token = uuid4().hex if versions else ""
                self.saved_versions = versions
            self.saved_tasks = saved
        def item(job):
            return {k: job[k] for k in ("id", "goal", "reason", "inflight", "completed")} | {
                "review": review(job),
                "total": len(job["steps"]), "last": job.get("status", ""),
                "update": job["updates"][-1] if job["updates"] else ""}
        await self.emit("task.shelf", saved=[item(j) for j in self.saved_tasks],
                        queue=[item(j) for j in shelf.queue], note=note,
                        clear_token=self.clear_token, clear_ack=clear_ack)

    async def clear_saved_tasks(self, token):
        # Serialise with resume, which can yield between choosing and claiming.
        async with self.dispatch_lock:
            if self.ending or not self.runtime.shelf or not self._skills_allowed():
                return
            if not self.clear_token or token != self.clear_token:
                await self.publish_tasks("待恢复任务已变化，请核对最新列表。")
                return
            try:
                count = self.runtime.shelf.clear_saved(self.saved_versions)
            except sqlite3.Error:
                note = "清除失败，未移除任务，请稍后重试。"
            else:
                note = f"已清除 {count} 项待恢复任务"
                if count != len(self.saved_versions):
                    note += "，已跳过状态发生变化的任务"
                self.saved_tasks = []
                self.saved_versions = {}
                self.clear_token = ""
            await self.publish_tasks(note, clear_ack=token)

    async def takeover(self, task_id):
        shelf = self.runtime.shelf
        active = self._tasks.get(task_id) if isinstance(task_id, str) else None
        if (not shelf or not shelf.current or task_id != self._active_task_id
                or not active or not active.get("can_takeover") or not self._skills_allowed()):
            return False
        # The voice task invoking takeover must not cancel itself.
        self._discard_pending_speech(keep=asyncio.current_task())
        self._watch_paused_by_escape = True
        shelf.snapshot(self.runtime.plan, self.runtime.policy)
        await self.runtime.stop_current(reason="takeover")
        return True

    async def task_command(self, text):
        shelf = self.runtime.shelf
        if not shelf or not self._skills_allowed():
            return False
        command = text.strip(" 。！")
        if command in ("我来操作", "我来接管", "交给我操作", "我要接管"):
            if not await self.takeover(self._active_task_id):
                await self.publish_tasks("当前没有可接管的桌面任务")
            return True
        if command.lower() in ("交还ai", "交还 ai", "交还给你", "你接着操作"):
            jobs = [job for job in self.saved_tasks if job.get('takeover') or job['reason'] == '已交给你操作']
            if len(jobs) == 1:
                await self.resume_job(jobs[0]["id"])
            else:
                await self.publish_tasks("请在任务面板选择要交还的任务")
            return True
        if command in ("暂停并保存", "保存进度", "保存并暂停") and shelf.current:
            await self.runtime.stop_current(reason="checkpoint")
            return True
        if command.startswith(("排队", "加入队列", "插队")):
            self.runtime.set_soft_pause(False)
            goal = re.sub(r"^(排队|加入队列|插队)[，,:： ]*", "", command)
            if not goal:
                await self.publish_tasks("请说明要加入队列的任务")
                return True
            if self.runtime.is_idle:
                await self._start_task(goal, source="text")
            else:
                await self.enqueue(goal, command.startswith("插队"))
            return True
        checked = command.startswith("已核对")
        n = resume_number(command.removeprefix("已核对").lstrip("，, "))
        if n is None or not self.runtime.is_idle:
            return False
        if n == 0 and len(self.saved_tasks) == 1:
            n = 1
        if not 1 <= n <= len(self.saved_tasks):
            await self.publish_tasks("请在任务面板选择，或说「恢复任务一」" if self.saved_tasks else "没有可恢复的任务")
        else:
            await self.resume_job(self.saved_tasks[n-1]["id"], checked)
        return True

    async def enqueue(self, goal, priority=False):
        shelf = self.runtime.shelf
        if len(shelf.queue) >= 32:
            await self.publish_tasks("队列已满，请先完成或移除任务")
            return
        job = shelf.make(goal, self.reasoning_mode, queued=True)
        if priority:
            shelf.queue.rotate(1)
            job["priority"] = True
        await self.publish_tasks("已加入队列 · " + goal[:30])
        return True

    async def resume_job(self, ident, checked=False):
        shelf = self.runtime.shelf
        if not self.runtime.is_idle or self._active_task_id:
            await self.publish_tasks("请等当前任务结束再恢复")
            return
        versions = {}
        job = next((j for j in shelf.available(versions=versions) if j["id"] == ident), None)
        if not job or ident in _resuming:
            await self.publish_tasks("该任务已过期或正在运行")
            return
        version = versions[ident]
        if ident in self.saved_versions and self.saved_versions[ident] != version:
            await self.publish_tasks('任务已变化，请核对最新要求后重新选择。')
            return
        if unresolved_effect(job):
            await self.publish_tasks('上次操作结果未知，已保留任务且不会重发。请核对目标应用后单独提出剩余要求。')
            return
        if job["inflight"] and not checked:
            index = next((i for i, row in enumerate(self.saved_tasks, 1) if row["id"] == ident), 1)
            await self.publish_tasks(f"上次操作结果未知，请先核对，再点确认或说「已核对，恢复任务{index}」")
            return
        if "[敏感内容已省略]" in job["goal"] or any("[敏感内容已省略]" in s for s in job["updates"]):
            await self.publish_tasks("原要求含敏感信息，未完整保存，请重新提交")
            return
        if job["inflight"]:
            if job.get("pending_key"):
                job.setdefault("handled", []).append(job.pop("pending_key"))
            job["actions"].append("用户已核对，禁止重复上次操作：" + job["inflight"])
            job["inflight"] = ""
        epoch = self._speech_cancel_gen, self.control_epoch
        turn = None

        def current():
            return (not self.ending and self._skills_allowed() and self.runtime.shelf is shelf
                    and epoch == (self._speech_cancel_gen, self.control_epoch)
                    and (turn is None or (not turn.changed() and 0 <= time.time() - frame.ts < 1)))

        _resuming[ident] = (shelf, version, current)
        try:
            if job['reason'] == '已交给你操作' or job.get('takeover'):
                job['takeover'] = True
                # An explicit hand-back is not permission to reuse the pre-handoff frame.
                from ..actions.local_windows import InputTurn
                turn = InputTurn.from_executor(self.runtime.executor)
                started = time.time()
                if not self._skills_allowed():
                    return
                frame, fresh = await self.runtime._capture_post_action_frame('handoff', fresh_after=started)
                if (not fresh or frame is None or frame.ts <= started or not current()
                        or not self.runtime.is_idle or self._active_task_id
                        or not any(j['id'] == ident for j in shelf.available())):
                    await self.publish_tasks('未确认交还后的新画面或控制权，任务保持暂停。')
                    return
            await self._start_task(job["goal"], source="text", restored=job)
        finally:
            _resuming.pop(ident, None)

    async def terminal(self, status, reason):
        shelf = self.runtime.shelf
        if not shelf or not self._active_task_id:
            return
        done = status in ("completed", "executed")
        cancelled = status == "cancelled" and (
            reason in ("user_stop", "user_esc", "task.dismiss") or reason.startswith("nack:"))
        reason = {"shutdown": "程序退出或连接中断", "checkpoint": "已手动保存",
                  "live_stop": "语音会话结束", "drive_consent_revoked": "桌面控制已关闭",
                  "superseded_by_new_input": "收到新任务"}.get(reason, reason)
        if shelf.current and reason == '已交给你操作':
            shelf.current['takeover'] = True
        if shelf.current and unresolved_effect(shelf.current) and status != 'completed':
            done = cancelled = False
            reason = '外部操作结果未核实，请核对目标，禁止自动重发。'
        shelf.finish(done or cancelled, reason)
        if not done:
            shelf.detach_queue()
        elif shelf.queue:
            worker = self.runtime._active_task
            if worker:
                worker.add_done_callback(self.schedule_next)
        await self.publish_tasks()

    def schedule_next(self, worker):
        if not self.ending and self.runtime._active_task is worker:
            self.pump = asyncio.create_task(self.run_next())

    async def run_next(self):
        shelf = self.runtime.shelf
        if (self.ending or not shelf or not self._skills_allowed() or not self.runtime.is_idle
                or self._active_task_id or not shelf.queue):
            return
        job = shelf.queue.popleft()
        if time.time() - job["created"] >= WEEK:
            shelf.remove(job["id"])
            await self.publish_tasks("已清理过期任务")
            return await self.run_next()
        try:
            await self._start_task(job["goal"], source="text", queued=job)
        finally:
            if shelf.current is not job and job not in shelf.queue:
                shelf.release(job['id'])
