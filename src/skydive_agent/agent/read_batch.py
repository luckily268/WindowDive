"""Bounded independent reads for two host-known, digest-approved pure operations."""
import asyncio
import json
from pathlib import PureWindowsPath
import re
from uuid import uuid4

from .. import windows_skills as skills
from ..timing import route, timed

_END = r"(?![a-z0-9_-]|\.[a-z0-9])"
_START = (r"(?:^|[\s、，,；;“「\"'（(]|(?<=\.xlsx)(?:和|与|以及)|"
          r"^(?:调用技能\s*)?(?:请帮我|帮我|请)?(?:对比|核对|比较|比对|检查|核验|查看|读取|打开)(?:工作簿)?)")


def multiple_workbooks(text):
    return len(re.findall(r"\.xlsx" + _END, text, re.I)) >= 2


async def analyze_independent_files(runtime, goal, batch):
    """No tools, shared conversation, or GUI. Preserve input order on partial failure."""
    slots = asyncio.Semaphore(2)
    completed, failed = set(), set()
    ids = list(range(1, len(batch.names) + 1))
    steps = [f"处理附件 {i} · {name[:60]}" for i, name in zip(ids, batch.names)]
    progress_lock = asyncio.Lock()

    async def report():
        async with progress_lock:
            label = f"分批处理附件 · 已完成 {len(completed)}/{len(ids)}"
            if failed:
                label += f" · {len(failed)} 份未完成"
            await runtime._emit("task.plan", goal=goal, steps=steps, completed=len(completed),
                                status=label, amendable=False,
                                milestones=dict(ids=ids, done=sorted(completed),
                                                ready=[i for i in ids if i not in completed | failed]))

    async def read(i, messages):
        async with slots:
            await runtime._resume_event.wait()
            if runtime._cancel_event.is_set():
                raise asyncio.CancelledError
            try:
                # An independent prefix and dedup state per document, same HTTP pool.
                model = runtime.llm.for_session("file_" + uuid4().hex)
                parts = [chunk async for chunk in model.stream_fast_action(messages)]
                result = "".join(parts).strip()
                if not result:
                    raise ValueError
                completed.add(i)
            except Exception:
                failed.add(i)
                result = "这份附件未得到完整回复，请单独重试。"
            await report()
            return f"{i}. {batch.names[i-1]}\n{result}"

    route("parallel_files")
    await report()
    jobs = [asyncio.create_task(read(i, prompt)) for i, prompt in zip(ids, batch.prompts)]
    try:
        answers = await asyncio.gather(*jobs)
        return "\n\n".join(answers), len(failed)
    finally:
        for job in jobs:
            if not job.done():
                job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


def count_excerpts(text):
    """Allow only exact, delimited excerpts supplied by the user for counting."""
    if not re.search(r"字数|词数|字符数|word count|count words", text, re.I):
        return set()
    return {a or b for a, b in re.findall(r'“([^“”\r\n]{1,1000})”|"([^"\r\n]{1,1000})"', text)}


def supports_count(item):
    spec = item.manifest
    return (item.enabled and item.folder == skills.bundled() / "word-count"
            and spec.command == "server.py" and spec.tool == "count" and not spec.args
            and spec.arguments == {"text": "$input"} and spec.output == "text")


def supports_batch(item):
    # A screen reader, a third-party MCP claiming to be read-only or an Excel
    # editor sharing a session is never a candidate for parallel dispatch.
    spec = item.manifest
    return (skills.verification_skill([item]) is not None and spec.command == "server.py"
            and not spec.args and spec.arguments == {"query": "$input"} and spec.output == "text")


def _name(query):
    return query.partition("|")[0].strip().casefold()


def requested_workbook(request, query):
    name = query.partition("|")[0].strip()
    path = PureWindowsPath(name)
    return (query.isprintable() and len(query) <= 200 and path.name == name
            and path.suffix.lower() == ".xlsx" and not path.is_reserved()
            and not any(c in name for c in ':*?"<>')
            and bool(re.search(_START + re.escape(name) + _END, request, re.I)))


def _validate(plan, item, queries):
    request = plan.updates[-1] if plan.updates else plan.goal
    if supports_count(item):
        if (plan.visible() or plan.pending_recheck or not 2 <= len(queries) <= 4
                or len(queries) != len(set(queries)) or not set(queries).issubset(count_excerpts(request))):
            raise skills.SkillError("只能并行统计用户本次用引号明确给出的 2 至 4 段不同文本。")
        return
    if (not supports_batch(item) or plan.visible() or plan.pending_recheck
            or not 2 <= len(queries) <= 4 or not multiple_workbooks(request)):
        raise skills.SkillError("仅允许并行核验用户明确指定的 2 至 4 份独立工作簿。")
    seen = {_name(q) for q, report in plan.checks.items() if not report.get("stale")}
    for query in queries:
        if not requested_workbook(request, query):
            raise skills.SkillError("并行核验只接受本次明确指定的工作簿文件名。")
        if _name(query) in seen:
            raise skills.SkillError("检测到重复工作簿，请复用已有核验结果。")
        seen.add(_name(query))


@timed("parallel_checks")
async def run_checks(plan, runtime, item, queries):
    """Collect separate grants, then run at most two isolated MCPs at a time.

    Do not publish partial results from a cancelled or superseded request.
    Calls count against the budget as they are actually dispatched.
    """
    _validate(plan, item, queries)
    revision = tuple(plan.updates)
    policy = getattr(runtime, "policy", None)
    counting = supports_count(item)
    # Word counts are deterministic. Never cache file, browser or screen observations here.
    cached = {q: plan.text_counts[item.digest, q] for q in queries
              if counting and (item.digest, q) in plan.text_counts}
    pending = [q for q in queries if q not in cached]
    if not all(policy.allow_tool(i) if policy else i < 12
               for i in range(plan.calls, plan.calls + len(pending))):
        raise skills.SkillError("剩余技能调用额度不足，未执行并行核验。")

    async def ready():
        await runtime._resume_event.wait()
        cancel = getattr(runtime, "_cancel_event", None)
        if plan.denied or revision != tuple(plan.updates) or (cancel and cancel.is_set()):
            raise asyncio.CancelledError

    for query in queries:
        await ready()
        await skills._check_approval(item)
        if not await plan.authorize(runtime, item, query):
            raise skills.SkillError("未取得全部核验授权，本组工作簿均未读取。")

    label = "统计文本" if counting else "核验工作簿"
    done = len(cached)
    await plan.show(runtime, f"并行{label} · {done}/{len(queries)}" + (f" · 复用 {done} 项" if done else ""))
    route("parallel_checks")
    slots = asyncio.Semaphore(2)

    async def read(query):
        nonlocal done
        async with slots:
            await ready()
            plan.calls += 1
            # run_skill validates the live grant and tool digest again.
            text, _ = await skills.run_skill((item, query), runtime.llm, confirmed=True)
            if not counting:
                report = json.loads(text)
                if not isinstance(report, dict) or type(report.get("通过")) is not bool:
                    raise skills.SkillError("核验结果格式错误，请检查工作簿。")
            await ready()
            done += 1
            await plan.show(runtime, f"并行{label} · {done}/{len(queries)}")
            return text

    jobs = [asyncio.create_task(read(query)) for query in pending]
    try:
        results = await asyncio.gather(*jobs)
        await ready()
        cached.update(zip(pending, results))
        if counting:
            for query in pending:
                plan.text_counts[item.digest, query] = cached[query]
            while len(plan.text_counts) > 16:
                plan.text_counts.pop(next(iter(plan.text_counts)))
        return [cached[q] for q in queries]
    finally:
        for job in jobs:
            if not job.done():
                job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
