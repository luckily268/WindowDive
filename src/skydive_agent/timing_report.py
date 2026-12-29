"""Offline summary of task_timing records. No prompts, screenshots or paths in output."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def _valid(n):
    return type(n) in (float, int) and 0 <= n < math.inf


def _percentiles(values):
    ordered = sorted(v for v in values if _valid(v))
    return {f"p{p}": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 1) if ordered else None
            for p in (50, 95)}


def _events(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # The app may still be writing the last event.
            if isinstance(row, dict) and row.get("kind") == "task_timing" and _valid(row.get("elapsed_ms")):
                yield row


def summarize(root):
    """Join deferred verdicts within one writer only. Each foreground submission counts once."""
    files = [root] if root.is_file() else root.rglob("events.jsonl")
    groups = {}
    for path in files:
        pending = {}
        for event in _events(path):
            key = (event.get("writer_id"), event.get("task_id"))
            status, source = event.get("status"), event.get("source")
            elapsed = event["elapsed_ms"]
            if source == "idle_review":
                if not all(isinstance(k, str) and k for k in key) or key not in pending:
                    continue
                group, foreground, end = pending[key]
                group["counts"]["idle_review"] += 1
                group["idle_ms"].append(elapsed)
                if status != "interrupted":
                    del pending[key]
                    group["outcomes"]["executed"] -= 1
                    group["outcomes"]["completed" if status == "confirmed" else "unverified"] += 1
                    if status == "confirmed" and _valid(end) and _valid(event.get("ts")) and event["ts"] >= end:
                        group["completion_ms"].append(foreground + (event["ts"] - end) * 1000)
                continue
            level, review = event.get("level"), event.get("review")
            name = "/".join([source if source in ("text", "voice", "voice_revision") else "other",
                             level if level in ("L0", "L1", "L2", "L3") else "unknown",
                             review if review in ("smart", "always") else "unknown"])
            group = groups.setdefault(name, dict(outcomes=Counter(), counts=Counter(), first_action_ms=[],
                                                foreground_ms=[], completion_ms=[], idle_ms=[]))
            group["foreground_ms"].append(elapsed)
            group["first_action_ms"].append(event.get("first_action_ms"))
            if status not in ("executed", "completed", "paused", "error", "stopped", "interrupted", "max_steps"):
                status = "other"
            group["outcomes"][status] += 1
            if status == "completed":
                group["completion_ms"].append(elapsed)
            elif status == "executed" and all(isinstance(k, str) and k for k in key):
                pending[key] = group, elapsed, event.get("ts")
            phases = event.get("phases")
            for phase in ("interpret", "planner_model", "action_model", "reflection", "delivery_review"):
                span = phases.get(phase) if isinstance(phases, dict) else None
                if isinstance(span, dict) and _valid(span.get("count")):
                    group["counts"][phase] += span["count"]
            if _valid(event.get("replans")):
                group["counts"]["replans"] += event["replans"]
    for group in groups.values():
        group["samples"] = len(group["foreground_ms"])
        group["outcomes"] = +group["outcomes"]  # Drop pending counts resolved by an idle verdict.
        for key in ("first_action_ms", "foreground_ms", "completion_ms", "idle_ms"):
            group[key] = _percentiles(group[key])
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="runs directory or events.jsonl")
    args = parser.parse_args()
    if not args.path.exists():
        parser.error("No such log directory or file")
    print(json.dumps(summarize(args.path), indent=2, sort_keys=True))
