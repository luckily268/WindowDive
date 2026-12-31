"""Per-submission timings. Spans may overlap (streaming and GUI work run concurrently)."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter


_current = ContextVar("task_timing", default=None)
voice_endpoint = ContextVar("voice_endpoint", default=None)


class TaskTiming:
    def __init__(self, route, started=None):
        self.started = perf_counter() if started is None else started
        self.routes = [route]
        self.replans = 0
        self.first_action_ms = None
        self.first_response_ms = None
        self.recovery_started = None
        self.recoveries = 0
        self.recovery_ms = []
        self.delivery = {}
        self.phases = {}
        self.level = None
        self.review = None
        self.efforts = {}

    def phase(self, name, seconds):
        count, total = self.phases.get(name, (0, 0))
        self.phases[name] = count + 1, total + max(0, seconds)

    @contextmanager
    def bind(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)

    def report(self):
        # ASR is nested inside endpoint-to-dispatch. Never add it twice.
        voice = self.phases.get("voice_dispatch")
        voice_ms = (round(voice[1] * 1000 + self.first_response_ms, 1)
                    if voice and self.first_response_ms is not None else None)
        return dict(elapsed_ms=round((perf_counter() - self.started) * 1000, 1),
                    voice_to_response_ms=voice_ms,
                    first_action_ms=self.first_action_ms, first_response_ms=self.first_response_ms,
                    routes=list(self.routes), delivery=dict(self.delivery),
                    recovery_attempts=self.recoveries, recovery_ms=list(self.recovery_ms),
                    level=self.level, review=self.review, efforts=dict(self.efforts), replans=self.replans,
                    phases={k: dict(count=n, ms=round(t * 1000, 1)) for k, (n, t) in self.phases.items()})


def responded():
    """First answer or successful action result, including streaming text."""
    trace = _current.get()
    if trace and trace.first_response_ms is None:
        trace.first_response_ms = round((perf_counter() - trace.started) * 1000, 1)


def delivery_result(passed, receipt):
    trace = _current.get()
    if trace:
        trace.delivery = dict(attempts=trace.delivery.get("attempts", 0) + 1,
                              passed=passed, receipt=receipt)


def route(name):
    trace = _current.get()
    if not trace:
        return
    if name == "replan":
        trace.replans += 1
    # Count attempts independently of the bounded route display. Esc and Back
    # during the same detour belong to one recovery.
    elif name == "detour" and trace.recovery_started is None:
        trace.recovery_started = perf_counter()
        trace.recoveries += 1
    elif name == "restored" and trace.recovery_started is not None:
        trace.recovery_ms.append(round((perf_counter() - trace.recovery_started) * 1000, 1))
        trace.recovery_started = None
    if trace.routes[-1] != name and len(trace.routes) < 16:
        trace.routes.append(name)


def current_report():
    trace = _current.get()
    return trace.report() if trace else None


def reasoning(effort, level):
    trace = _current.get()
    if trace:
        trace.level = level
        trace.efforts[effort] = trace.efforts.get(effort, 0) + 1


@contextmanager
def measure(name):
    trace = _current.get()
    if trace is None:
        yield
        return
    start = perf_counter()
    if name == "action" and trace.first_action_ms is None:
        trace.first_action_ms = round((start - trace.started) * 1000, 1)
    try:
        yield
    finally:
        trace.phase(name, perf_counter() - start)


def timed(name):
    def decorate(fn):
        @wraps(fn)
        async def wrapped(*args, **kwargs):
            with measure(name):
                return await fn(*args, **kwargs)
        return wrapped
    return decorate
