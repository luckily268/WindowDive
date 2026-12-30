"""Bounded submission receipts shared across local desktop reconnections.

Only opaque request IDs and disposition are kept. No prompts, files, grants
or replayable commands are stored here. Durable recovery uses TaskShelf.
"""
from collections import OrderedDict
import re
import time
from uuid import uuid4


TRACKED = frozenset({"input.text.append", "input.attachments", "task.amend", "task.permission"})
UNKNOWN = "未能确认是否受理，请先核对任务和结果，系统不会自动重发。"


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value) is not None


class ReceiptBook:
    """Accessed only by the backend event loop. Reserve before the first await."""

    def __init__(self):
        self.entries = OrderedDict()

    def reserve(self, key):
        if key in self.entries:
            return False
        if len(self.entries) >= 2048:
            self.entries.popitem(last=False)
        self.entries[key] = None
        return True

    def record(self, key, accepted, task_id=None):
        if key in self.entries:
            self.entries[key] = {
                "status": "accepted" if accepted else "rejected",
                "message": "" if accepted else "服务未受理，请检查当前任务状态或输入。",
                "task_id": task_id,
            }

    def lookup(self, key):
        result = self.entries.get(key)
        return dict(request_id=key, **(result or {"status": "unknown", "message": UNKNOWN}))


class PendingInputs:
    """Tk-thread tracker. A timeout or reconnect asks for status, never replays."""

    def __init__(self):
        self.pending = {}
        self.enabled = False

    def track(self, post, packet):
        if not self.enabled or packet.get("type") not in TRACKED:
            return post(packet)
        if len(self.pending) >= 32:
            return False
        key = uuid4().hex
        if not post(dict(packet, data=dict(packet["data"], request_id=key))):
            return False
        self.pending[key] = time.monotonic()
        return key

    def resolve(self, data):
        key = data.get("request_id")
        if valid_id(key) and data.get("status") in ("accepted", "rejected", "unknown"):
            return self.pending.pop(key, None) is not None
        return False

    def reconcile(self, post, *, reconnect=False):
        now = time.monotonic()
        for key, started in list(self.pending.items()):
            if now - started >= 20 or (reconnect and not self.enabled):
                del self.pending[key]
                yield dict(request_id=key, status="unknown", message=UNKNOWN)
            elif reconnect and self.enabled:
                post({"type": "input.status", "data": {"request_id": key}})
