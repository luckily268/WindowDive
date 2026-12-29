import json

from skydive_agent.timing import TaskTiming, route
from skydive_agent.timing_report import summarize


def test_costs_separate_foreground_from_actual_completion(tmp_path):
    trace = TaskTiming("preflight")
    with trace.bind():
        route("replan")
        route("replan")
    record = dict(trace.report(), kind="task_timing", source="text", level="L1", review="smart",
                  task_id="42", writer_id="w", status="executed", elapsed_ms=100, ts=5, goal="private")
    background = dict(record, source="idle_review", elapsed_ms=50, ts=6, status="confirmed")
    events = [record, dict(background, writer_id="other"), dict(background, status="interrupted"),
              background, dict(record, status="paused", task_id="43", elapsed_ms=250, first_action_ms=55)]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n{", encoding="utf8")
    result = summarize(tmp_path)
    assert "private" not in str(result)
    stats = result["text/L1/smart"]
    assert stats["samples"] == 2 and stats["outcomes"] == {"completed": 1, "paused": 1}
    assert stats["counts"]["replans"] == 4 and stats["counts"]["idle_review"] == 2
    assert stats["foreground_ms"] == {"p50": 100, "p95": 250}
    assert stats["first_action_ms"]["p50"] == 55
    assert stats["completion_ms"]["p95"] == 1100
