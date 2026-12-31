"""Bounded independent reads for two host-known, digest-approved pure operations."""
import asyncio
import json
from pathlib import PureWindowsPath
import re
from uuid import uuid4

from .. import windows_skills as skills
from ..timing import route, timed

_END = r"(?![a-z0-9_-]|\.[a-z0-9])"
_CHECK = re.compile(r"^(?:调用技能\s*)?(?:请帮我|帮我|请)?(?:对比|核对|比较|比对|检查|核验|查看|读取|打开|"
                    r"compare\b|check\b|verify\b|/checkxlsx\b)(?:工作簿)?\s*", re.I)
_SEPARATOR = re.compile(r"(?:(?<=\.xlsx)|(?<=\.xlsx[”」\"']))\s*(?:、|和|与|以及|\band\b|\s+)\s*", re.I)


def multiple_workbooks(text):
    return len(re.findall(r"\.xlsx" + _END, text, re.I)) >= 2


async def analyze_independent_files(runtime, goal, batch):
    """No tools, shared conversation, or GUI. Preserve input order on partial failure."""
    from ..attachments import stream_answer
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
                parts = [chunk async for chunk in stream_answer(model, messages)]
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
    """Only a direct file list is eligible for implicit scope, never a mention in prose."""
    name = query.partition("|")[0].strip()
    path = PureWindowsPath(name)
    match = _CHECK.match(request.strip())
    if not match:
        return False
    # A new clause can describe exclusions. It cannot extend the implicit grant,
    # even when it contains another list of filenames.
    direct = re.split(r"[,，;；。！？!?\r\n]", request.strip()[match.end():], maxsplit=1)[0].rstrip(".")
    names = []
    for token in _SEPARATOR.split(direct):
        candidate = token.strip()
        if candidate[:1] + candidate[-1:] in ("“”", "「」", '""', "''"):
            candidate = candidate[1:-1]
        elif any(c.isspace() for c in candidate):
            break
        if not candidate.casefold().endswith(".xlsx"):
            break
        names.append(candidate.casefold())
    return (query.isprintable() and len(query) <= 200 and path.name == name
            and path.suffix.lower() == ".xlsx" and not path.is_reserved()
            and not any(c in name for c in ':*?"<>')
            and name.casefold() in names)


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

    Return valid reports in request order, including negative findings. Missing
    reports must block completion. Cancellation or a changed grant drops all.
    """
    _validate(plan, item, queries)
    revision = tuple(plan.updates)
    policy = getattr(runtime, "policy", None)
    counting = supports_count(item)
    # Word counts are deterministic. Never cache file, browser or screen observations here.
    cached = {q: plan.text_counts[item.digest, q] for q in queries
              if counting and (item.digest, q) in plan.text_counts}

    async def ready():
        await runtime._resume_event.wait()
        cancel = getattr(runtime, "_cancel_event", None)
        if plan.denied or revision != tuple(plan.updates) or (cancel and cancel.is_set()):
            raise asyncio.CancelledError

    reused = []
    if plan.pending_batch and not counting:
        await ready()
        await skills._check_approval(item)
        for query in queries:
            await ready()
            report = plan.checks.get(query)
            if (report and report.get("文件摘要") and plan.automatic_read(runtime, item, query)
                    and await asyncio.to_thread(plan.verifier.unchanged, query, report)):
                reused.append(query)
        route("resume_checks")

    pending = [q for q in queries if q not in cached and q not in reused]
    if not all(policy.allow_tool(i) if policy else i < 12
               for i in range(plan.calls, plan.calls + len(pending))):
        raise skills.SkillError("剩余技能调用额度不足，未执行并行核验。")

    for query in pending:
        await ready()
        await skills._check_approval(item)
        if not await plan.authorize(runtime, item, query):
            raise skills.SkillError("未取得全部核验授权，本组工作簿均未读取。")

    label = "统计文本" if counting else "核验工作簿"
    done = len(cached) + len(reused)
    await plan.show(runtime, f"并行{label} · {done}/{len(queries)}" + (f" · 复用 {done} 项" if done else ""))
    route("parallel_checks")
    slots = asyncio.Semaphore(2)
    timed_out = set()

    async def read(query):
        nonlocal done
        async with slots:
            await ready()
            plan.calls += 1
            # run_skill validates the live grant and tool digest again.
            try:
                text, _ = await skills.run_skill((item, query), runtime.llm, confirmed=True)
                if not counting:
                    report = json.loads(text)
                    if not isinstance(report, dict) or type(report.get("通过")) is not bool:
                        return None
            except TimeoutError:
                timed_out.add(query)
                return None
            except skills.SkillError:
                # A per-file failure is recoverable; revocation is not.
                await skills._check_approval(item)
                return None
            except (OSError, ValueError, TypeError):
                return None
            await ready()
            done += 1
            await plan.show(runtime, f"并行{label} · {done}/{len(queries)}")
            return text

    jobs = [asyncio.create_task(read(query)) for query in pending]
    try:
        results = await asyncio.gather(*jobs)
    finally:
        for job in jobs:
            if not job.done():
                job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

    # First attempts have priority. Never reuse a single-operation grant.
    for i, query in enumerate(pending):
        if query not in timed_out or not policy or not plan.automatic_read(runtime, item, query):
            continue
        await ready()
        if not policy.allow_tool(plan.calls):
            break
        await skills._check_approval(item)
        route("parallel_retry")
        results[i] = await read(query)
    await skills._check_approval(item)
    await ready()
    for query in reused:
        plan.checks[query].pop("stale", None)
    completed = {q: text for q, text in zip(pending, results) if text is not None}
    if not counting:
        return completed
    if len(completed) != len(pending):
        raise skills.SkillError("部分文本统计未取得结果，已暂停。")
    for query, text in completed.items():
        plan.text_counts[item.digest, query] = text
    while len(plan.text_counts) > 16:
        plan.text_counts.pop(next(iter(plan.text_counts)))
    return {q: cached[q] if q in cached else completed[q] for q in queries}
