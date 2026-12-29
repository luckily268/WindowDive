"""Paid, opt-in planning and tool loop against isolated, synthetic pages only."""
import asyncio
from contextlib import AsyncExitStack
from functools import partial
from hashlib import sha256
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
import time
from types import SimpleNamespace

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.agent.browser import Browser
from skydive_agent.agent.planner import Plan, Proposal
from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.timing import TaskTiming


@pytest.mark.skipif(os.getenv("WINDOWDIVE_LIVE_PLANNER") != "1", reason="requires paid model and Chrome")
def test_live_planner(tmp_path, monkeypatch):
    report = Path(os.environ["WINDOWDIVE_REPORT"]).absolute()
    cfg = LLMConfig(base_url="https://api.deepseek.com", model=os.environ["DEEPSEEK_MODEL"],
                    api_key_value=os.environ["DEEPSEEK_API_KEY"])
    assert cfg.api_key_value.strip()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "playwright"))
    assert [i.folder.name for i in skills.discover()[0] if i.enabled] == ["playwright"]
    site = tmp_path / "site"
    site.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(site)))
    Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_port}/"

    async def trial(n):
        prices = (4190, 3800, 4530)
        expected = {}
        for i in range(3):
            name, price = f"Item-{n}{i}", prices[(n+i) % 3]
            path = f"{n}-{i}.html"
            expected[root+path] = (name, price)
            link = f'<a href="{n}-{i+1}.html">Next</a>' if i < 2 else ""
            (site / path).write_text(f"<h1>{name} &yen;{price}</h1>{link}", encoding="utf8")
        start_url = next(iter(expected))
        plan = Plan(f"用独立 Chrome 浏览器技能打开 {start_url} ，沿 Next 链接依次访问共三页。"
                    "每页各保存一张页面截图，在任务事实里分别记下三个产品的名称和价格，并明确指出哪款最便宜。全程可见。")
        actions = []
        timing = TaskTiming("live_planner")
        start = time.monotonic()
        record = dict(trial=n, model=cfg.model, actions=actions, success=False, model_calls=0, model_ms=0)

        async def emit(*args, **kwargs):
            pass

        async def authorize(runtime, item, query):
            op, _, arg = query.strip().partition(" ")
            allowed = (item.folder == skills.bundled() / "playwright" and len(actions) < 10 and
                       ((op == "打开" and arg == start_url) or op in ("点击", "快照", "查找", "截图", "整页截图")))
            if not actions:
                record.update(first_tool_s=round(time.monotonic() - start, 2),
                              first_tool_calls=record["model_calls"], first_phases=timing.report()["phases"])
            actions.append(op if allowed else "blocked")
            if op == "点击":
                record.setdefault("clicks", []).append([arg, list(rt._task_browser.refs)])
            return allowed

        plan.authorize = authorize
        async with AsyncExitStack() as stack:
            client = UnifiedDualModeLLM(cfg)
            generate = client.reflect_low_thinking

            async def trace(messages, **kwargs):
                record["model_calls"] += 1
                requested = time.monotonic()
                try:
                    reply = await generate(messages, **kwargs)
                except Exception as exc:
                    record.setdefault("requests_failed", []).append(type(exc).__name__)
                    raise
                finally:
                    record["model_ms"] += round((time.monotonic() - requested) * 1000)
                if not kwargs.get("extraction"):
                    try:
                        Proposal.model_validate_json(reply.content.strip().removeprefix('```json').removesuffix('```'))
                    except ValueError:
                        record.setdefault("invalid", []).append(reply.content[:350])
                return reply

            client.reflect_low_thinking = trace
            stack.push_async_callback(client.aclose)
            folder = Path(f"run-{n}") / "evidence"
            rt = SimpleNamespace(_task_browser=Browser(stack, folder), _emit=emit,
                                 _resume_event=asyncio.Event(), llm=client)
            rt._resume_event.set()
            try:
                with timing.bind():
                    await asyncio.wait_for(plan.advance(rt), 150)
                facts = [line.casefold().replace(",", "") for line in plan.facts]
                captures = [folder / e["file"] for e in plan.evidence]
                complete = ([e["source"] for e in plan.evidence] == list(expected)
                            and len({e["sha256"] for e in plan.evidence}) == 3
                            and all(sha256(f.read_bytes()).hexdigest() == e["sha256"]
                                    for f,e in zip(captures, plan.evidence)))
                coverage = all(any(name.casefold() in line and str(price) in line for line in facts)
                               for name, price in expected.values())
                cheapest = min(expected.values(), key=lambda x: x[1])[0]
                comparison = any(cheapest.casefold() in line and any(word in line for word in
                                 ("最便宜", "最低", "最划算", "cheapest", "lowest")) for line in facts)
                record.update(status=plan.status, facts=plan.facts, files_ok=complete,
                              values_present=coverage, visible=plan.visible(), fallbacks=plan.planner_fallbacks,
                              cheapest=cheapest, comparison=comparison)
                record["success"] = (complete and coverage and comparison and plan.visible()
                                     and not plan.denied and not plan.planner_fallbacks)
            except Exception as exc:
                record["error"] = type(exc).__name__
        record["elapsed_s"] = round(time.monotonic()-start, 2)
        with report.open("a", encoding="utf8") as f:
            f.write(json.dumps(record, ensure_ascii=False)+"\n")
        return record["success"]

    async def run():
        return [await trial(n) for n in range(3)]

    try:
        results = asyncio.run(run())
        assert all(results), results
    finally:
        server.shutdown()
        server.server_close()
