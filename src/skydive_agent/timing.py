"""Per-submission timings. Spans may overlap (streaming and GUI work run concurrently)."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter


_current = ContextVar("task_timing", default=None)


class TaskTiming:
    def __init__(self, route, started=None):
        self.started = perf_counter() if started is None else started
        self.routes = [route]
        self.first_action_ms = None
        self.phases = {}

    @contextmanager
    def bind(self):
        token = _current.set(self)
        try:
            yield
        finally:
            _current.reset(token)

    def report(self):
        return dict(elapsed_ms=round((perf_counter() - self.started) * 1000, 1),
                    first_action_ms=self.first_action_ms, routes=list(self.routes),
                    phases={k: dict(count=n, ms=round(t * 1000, 1)) for k, (n, t) in self.phases.items()})


def route(name):
    trace = _current.get()
    if trace and trace.routes[-1] != name and len(trace.routes) < 16:
        trace.routes.append(name)


def current_report():
    trace = _current.get()
    return trace.report() if trace else None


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
        count, seconds = trace.phases.get(name, (0, 0))
        trace.phases[name] = count + 1, seconds + (perf_counter() - start)


def timed(name):
    def decorate(fn):
        @wraps(fn)
        async def wrapped(*args, **kwargs):
            with measure(name):
                return await fn(*args, **kwargs)
        return wrapped
    return decorate
