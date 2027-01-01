import json
import multiprocessing

from skydive_agent.context.history_store import HistoryStore


def _store(root, name):
    store = HistoryStore(root, name, summary_only=True)
    store.SUMMARY_LIMIT = 4096
    store.SUMMARY_TOTAL_LIMIT = 6144
    store.SUMMARY_BLOCK = 1024
    return store


def _size(root):
    return sum(path.stat().st_size for path in root.glob('*/events.jsonl'))


def test_budget_preserves_other_archives_and_reclaims_after_clear(tmp_path):
    legacy = HistoryStore(tmp_path, 'legacy')
    legacy.events_path.write_bytes(b'x' * 1900)
    first = _store(tmp_path, 'first')
    for i in range(15):
        first.log_timing('text', 'paused', dict(elapsed_ms=i))
    original = first.events_path.read_bytes()
    next_store = _store(tmp_path, 'next')
    next_store.log_timing('text', 'paused', dict(elapsed_ms=1))
    assert not next_store.events_path.exists()
    assert next_store.summary_review()[0]['capacity'] == 0
    assert first.events_path.read_bytes() == original
    assert first.change_summary(first.summary_review()[1], None, lambda: True) == 'cleared'
    for i in range(60):
        next_store.log_timing('text', 'paused', dict(elapsed_ms=i))
        assert _size(tmp_path) <= 6144
    assert json.loads(next_store.events_path.read_bytes().splitlines()[-1])['elapsed_ms'] == 59
    assert legacy.events_path.read_bytes() == b'x' * 1900


def _write(root, name, ready):
    store = _store(root, name)
    ready.wait(15)
    for i in range(80):
        store.log_timing('text', 'paused', dict(elapsed_ms=i))
        assert _size(root) <= 6144


def test_budget_serializes_growth_between_processes(tmp_path):
    ctx = multiprocessing.get_context('spawn')
    ready = ctx.Barrier(2)
    jobs = [ctx.Process(target=_write, args=(tmp_path, name, ready)) for name in ('a', 'b')]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(30)
    assert [job.exitcode for job in jobs] == [0, 0]
    assert _size(tmp_path) <= 6144
    for name in ('a', 'b'):
        rows = (tmp_path / name / 'events.jsonl').read_bytes().splitlines()
        assert json.loads(rows[-1])['elapsed_ms'] == 79
