import json

from skydive_agent.timing import TaskTiming, route
from skydive_agent.timing_report import summarize


def test_voice_endpoint_to_feedback_includes_asr_once(tmp_path):
    trace = TaskTiming("direct")
    trace.phase("asr", .080)
    trace.phase("voice_dispatch", .130)
    assert trace.report()["voice_to_response_ms"] is None
    trace.first_response_ms = 200
    record = dict(trace.report(), kind="task_timing", source="voice", level="L1", review="smart",
                  task_id="v", status="completed", elapsed_ms=250)
    assert record["voice_to_response_ms"] == 330
    (tmp_path / "events.jsonl").write_text(json.dumps(record), "utf8")
    stats = summarize(tmp_path)["voice/L1/smart"]
    assert stats["voice_to_response_ms"]["p50"] == 330
    assert stats["first_response_ms"]["p50"] == 200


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
    assert stats["quality"] == {"idle_confirmed": 1}
    assert stats["measured"]["first_response_ms"] == 0


def test_speed_quality_and_navigation_use_separate_denominators(tmp_path, monkeypatch):
    from skydive_agent import timing
    now = 1.0
    monkeypatch.setattr(timing, "perf_counter", lambda: now)
    trace = TaskTiming("direct")
    with trace.bind():
        trace.phase("planning", .8)
        trace.phase("permission", .5)
        trace.phase("interpret", .1)
        trace.phase("planner_model", .2)
        now = 1.8
        timing.responded()
        route("detour")
        now = 2.0
        timing.responded()
        route("detour")
        timing.delivery_result(False, False)
        now = 2.5
        route("restored")
        timing.delivery_result(True, True)
    row = dict(trace.report(), kind="task_timing", source="voice", level="L2", review="smart",
               task_id="1", writer_id="w", status="completed")
    events = [row, dict(row, status="paused", recovery_ms=[], delivery={}, task_id="2"),
              dict(row, status="executed", task_id="3", delivery={}, ts=6),
              dict(row, source="idle_review", task_id="3", status="confirmed", elapsed_ms=110, ts=7),
              dict(row, status="completed", recovery_attempts=0, recovery_ms=[], task_id="4",
                   delivery=dict(attempts=1, passed=True, receipt=False))]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
    stats = summarize(tmp_path)["voice/L2/smart"]
    assert stats["samples"] == 4
    assert stats["first_response_ms"]["p50"] == 800
    assert stats["planning_model_ms"]["p95"] == 300
    assert stats["permission_ms"]["p50"] == 500
    assert stats["recovery_ms"]["p50"] == 700
    assert stats["quality"] == {"delivery_evaluated": 2, "delivery_first_pass": 1,
                                "delivery_passed": 2, "passed_with_receipt": 1, "idle_confirmed": 1}
    assert stats["recovery"] == {"attempts": 3, "resumed": 2, "tasks_resumed": 2,
                                 "tasks_completed_after_resume": 2}
