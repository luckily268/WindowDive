"""Opt-in integration test with real Chrome and synthetic, loopback-only pages."""
import asyncio
from contextlib import AsyncExitStack
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
import shutil
import sys
from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from threading import Thread

import pytest

from skydive_agent.agent.browser import Browser, progress_key
from skydive_agent.windows_skills import SkillError
from skydive_agent.agent.planner import Plan, complex_request
from skydive_agent.agent.policy import TaskPolicy
from skydive_agent.desktop_skills import workbook_check
from skydive_agent.agent.tasks import TaskShelf, review
from skydive_agent import windows_skills as skills


def verified_plan(goal):
    plan = Plan(goal)
    plan.bind_verifier(workbook_check)
    return plan


def resumed_captures(root, evidence):
    plan = verified_plan("汇总五款5000元以内的电脑到Excel，含理由和对应截图")
    plan.evidence = evidence
    plan.results = [{"result": str(i)} for i in range(15)]
    shelf = TaskShelf(root / "resume.db")
    try:
        shelf.make(plan.goal, "deep")
        shelf.snapshot(plan, None)
        shelf.finish(False, "暂停")
        resumed = verified_plan(plan.goal)
        resumed.restore(shelf.available()[0])
        resumed.capture_root = root
        return json.loads(resumed.context())["evidence"]
    finally:
        shelf.close()


@pytest.mark.parametrize("session", ["desktop", "s_1234567890abcdef", "20260101-120000-abcdef"])
def test_capture_context_survives_tool_window_and_checkpoint(tmp_path, session):
    records = [dict(file=f"{i:024x}.png", capture_session=session, source=f"https://example.org/{i}",
                    prices=[f"{4000+i}.00"], private="密码 12345678") for i in range(5)]
    records.append(dict(file="../123456789.png", source="密码 12345678", capture_session=session))
    records.append(dict(file="legacy.png", source="https://example.org"))
    captures = resumed_captures(tmp_path, records)
    for i, item in enumerate(captures[:5]):
        assert item["file"] == str(tmp_path / session / "evidence" / records[i]["file"])
        assert item["observations"]["candidate_prices"] == records[i]["prices"]
    assert "12345678" not in json.dumps(captures[-2])
    assert all("private" not in item for item in captures)
    assert captures[-1]["file"] == "legacy.png"


def test_planner_pages_without_dropping_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    plan = Plan("整理全部资料")
    plan.facts = ["已有资料"]
    plan.evidence = [dict(source=f"https://example.org/{i}", file=f"{i}.png") for i in range(45)]
    pages = []
    async def plan_page(messages):
        state, _ = json.JSONDecoder().raw_decode(messages[1]["content"])
        pages.append([i["file"] for i in state["evidence"]])
        assert state["verified_facts"] == plan.facts == ["已有资料"]
        return SimpleNamespace(content=json.dumps(dict(steps=["整理"], completed=0,
                                    evidence_page=[1, 2, 0][len(pages)-1])))
    rt = SimpleNamespace(llm=SimpleNamespace(reflect_low_thinking=plan_page), _emit=AsyncMock())
    asyncio.run(plan.advance(rt))
    assert not plan.denied and not plan.planner_fallbacks and plan.calls == 0
    assert [len(page) for page in pages] == [5, 20, 20]
    assert pages[1] + pages[2] + pages[0] == [item["file"] for item in plan.evidence]
    shelf = TaskShelf(tmp_path / "pages.db")
    try:
        shelf.make(plan.goal, "deep")
        shelf.snapshot(plan, None)
        shelf.finish(False, "暂停")
        resumed = Plan(plan.goal)
        resumed.restore(shelf.available()[0])
        assert json.loads(resumed.context())["evidence_index"] == {"page": 2, "pages": 3, "total": 45}
    finally:
        shelf.close()


def test_image_handoff_is_task_bound_and_temporary(tmp_path):
    from hashlib import sha256
    from skydive_agent.agent.delivery import workbook_image
    workspace = tmp_path / "workbooks"
    workspace.mkdir()
    source = tmp_path / "desktop" / "evidence" / ("a" * 24 + ".png")
    source.parent.mkdir(parents=True)
    source.write_bytes(b"\x89PNG\r\n\x1a\ncontent")
    record = dict(file=source.name, capture_session="desktop", sha256=sha256(source.read_bytes()).hexdigest())
    query = json.dumps(dict(name="insert_image", arguments=dict(image_path=str(source))))
    with pytest.raises(SkillError):
        with workbook_image(query, [], tmp_path, workspace):
            pytest.fail("unregistered capture")
    with pytest.raises(RuntimeError, match="cancel"):
        with workbook_image(query, [record], tmp_path, workspace) as request:
            staged = Path(json.loads(request)["arguments"]["image_path"])
            assert staged.is_relative_to(workspace) and staged.read_bytes() == source.read_bytes()
            raise RuntimeError("cancel")
    assert not staged.exists() and source.exists()
    source.write_bytes(source.read_bytes() + b"tampered")
    with pytest.raises(SkillError):
        with workbook_image(query, [record], tmp_path, workspace):
            pytest.fail("modified capture")


def test_no_implicit_task_policy():
    plan = Plan("生成带截图的 Excel，预算 800 元")
    plan.bind_verifier(skills.verification_skill([]))
    assert not plan.criteria and not plan.failed_check()
    assert not verified_plan("打开网页看价格").criteria


@pytest.mark.parametrize("phrase, expected", [
    ("预算 5,000 元", "5000"), ("5,000元以内", "5000"),
    ("预算：￥4,999.99", "4999.99"), ("预算 5,00元以内", ""),
])
def test_budget_formats(phrase, expected):
    assert verified_plan(f"生成 Excel，{phrase}").criteria["budget"] == expected


def test_latest_picture_instruction_wins():
    plan = verified_plan("汇总五款电脑到Excel，预算5000元，附截图")
    plan.supplement("不需要截图，预算改为 4,900 元")
    assert not plan.criteria["pictures"] and plan.criteria["budget"] == "4900"
    plan.supplement("还是要截图")
    assert plan.criteria["pictures"] and plan.criteria["budget"] == "4900"


def test_replay_and_changed_requirements(tmp_path):
    plan = verified_plan("汇总五款5000元以内的电脑到Excel，含理由和截图")
    assert "缺少" in plan.failed_check()
    report = json.dumps({"通过": True, "理由完整": True, "数据行": 5, "配图行": 5})
    plan.record_check("电脑.xlsx|4|6000", report)
    assert plan.failed_check()
    plan.record_check("电脑.xlsx|5|5000|配图", report)
    assert not plan.failed_check()
    desktop = verified_plan("帮我去网上搜索五款5000元以内的适合大学生的电脑，汇总到桌面的excel表格，并填入价格、理由、以及对应界面截图")
    desktop.record_check("电脑.xlsx|5|5000|配图", report)
    assert "桌面" in desktop.failed_check()
    plan.supplement("预算改为 4900")
    assert plan.failed_check()
    plan.record_check("电脑.xlsx|5|4900|配图", report)
    assert not plan.failed_check()
    shelf = TaskShelf(tmp_path / "tasks.db")
    try:
        shelf.make(plan.goal, "deep")
        shelf.after("保存 · click 成功")
        plan.evidence.append({"source": "https://example.org", "url_digest": "1"*64,
                              "file": "sample.png", "sha256": "2"*64})
        shelf.snapshot(plan, None)
        shelf.finish(False, "暂停")
        job = shelf.available()[0]
        assert review(job) == ["保存 · click 成功", "逐行图片证据不完整"]
        restored = verified_plan(plan.goal)
        restored.restore(job)
        assert restored.evidence == plan.evidence
        assert restored.failed_check() and restored.criteria["budget"] == "4900"
    finally:
        shelf.close()


@pytest.mark.parametrize("tool,approve", [("playwright", True), ("playwright", False), ("browser_view", True)])
def test_planner_boundary(tmp_path, monkeypatch, tool, approve):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    item = next(s for s in skills.discover()[0] if s.manifest.id == tool)
    skills.toggle(item)
    plan = Plan("读取网页控件并核对页面" if tool == "browser_view" else "使用技能查看页面")
    plan.confirm = AsyncMock(return_value=approve)
    frame = object()
    browser = SimpleNamespace(revision="", run=AsyncMock(return_value="成功"))
    replies = [SimpleNamespace(content=json.dumps(dict(steps=["查看"], completed=0, tool=n, query="快照")))
               for n in (1, 0)]
    runtime = SimpleNamespace(_resume_event=asyncio.Event(), _emit=AsyncMock(), _task_browser=browser,
        _latest_frame=object(), memory=SimpleNamespace(_format_message=Mock(return_value={})),
        llm=SimpleNamespace(reflect_low_thinking=AsyncMock(side_effect=replies)),
        _capture_post_action_frame=AsyncMock(return_value=(frame, True)))
    runtime._resume_event.set()
    monkeypatch.setattr(skills, "run_skill", AsyncMock(return_value=("无可见控件", [])))
    asyncio.run(plan.advance(runtime))
    plan.confirm.assert_awaited_once()
    assert browser.run.await_count == int(tool == "playwright" and approve)
    assert plan.denied == (not approve)
    if tool == "browser_view":
        assert runtime.memory._format_message.call_args.args[-1] is frame


def test_repeated_pages_do_not_buy_more_tool_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "playwright"))
    goal = "查找折扣条款并截图"
    policy = TaskPolicy("auto", goal, complex_request(goal))
    assert policy.plan
    plan = Plan(goal)
    plan.confirm = AsyncMock(return_value=True)
    browser = Browser(None, tmp_path)
    pages = iter(["列表", "详情", "列表", "详情", "列表", "不应访问"])

    async def snapshot(tool, args):
        page = next(pages)
        return f'- Page URL: https://example.org/{page}\n- heading "{page}" [ref=e{plan.calls}]'

    browser.call = snapshot
    reply = SimpleNamespace(content=json.dumps(dict(steps=["查找", "截图"], completed=0, tool=1, query="快照")))
    rt = SimpleNamespace(_resume_event=asyncio.Event(), _emit=AsyncMock(), _task_browser=browser,
                         policy=policy, llm=SimpleNamespace(reflect_low_thinking=AsyncMock(return_value=reply)))
    rt._resume_event.set()
    asyncio.run(plan.advance(rt))
    assert plan.denied and plan.calls == 5 and policy.tool_progress == 2
    assert next(pages) == "不应访问"
    plan.supplement("改查退货规定")
    assert not plan.stagnant and not plan.recent_views


def test_capture_progress_depends_on_image_and_content():
    first = "已登记网页截图：a.png\n12abcdef:e1 价格 15 [ref=e1]"
    second = "已登记网页截图：b.png\n98abcdef:e7 价格 15 [ref=e7]"
    key = progress_key(first, "url", "image")
    assert key == progress_key(second, "url", "image")
    assert key != progress_key(second, "url", "changed")
    assert key != progress_key(second.replace("15", "16"), "url", "image")


def test_private_browser_actions_become_local_guide(tmp_path, monkeypatch):
    from skydive_agent import agent_skills
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "playwright"))
    plan = Plan("查找内部编号并截图")
    plan.confirm = AsyncMock(return_value=True)
    queries = ["打开 https://internal.example/records", "查找 ABC789", "截图 8765abcd:e4", ""]
    replies = [SimpleNamespace(content=json.dumps(dict(steps=["查找", "截图"], completed=0,
                                                        tool=int(bool(q)), query=q))) for q in queries]
    browser = SimpleNamespace(revision="", run=AsyncMock(side_effect=["首页", "ABC789", "已截图"]))
    rt = SimpleNamespace(_resume_event=asyncio.Event(), _emit=AsyncMock(), _task_browser=browser,
                         llm=SimpleNamespace(reflect_low_thinking=AsyncMock(side_effect=replies)))
    rt._resume_event.set()
    asyncio.run(plan.advance(rt))
    assert not plan.denied and plan.calls == 3
    assert not agent_skills.learn(plan, 'completed')
    rt.llm.reflect_low_thinking = AsyncMock(return_value=SimpleNamespace(content=json.dumps(
        dict(observations=['已看到目标编号', '截图与编号匹配'], missing='', blocked=False))))
    assert asyncio.run(plan.review(rt, '已读取截图', None, '')) == ('', False)
    folder = agent_skills.learn(plan, "completed")
    raw = (folder / "SKILL.md").read_text("utf8")
    assert "playwright.navigate → playwright.find → playwright.capture_element" in raw
    assert all(token not in raw for token in ("internal.example", "ABC789", "8765abcd", "内部编号"))


def test_capture_reuses_only_intact_matching_evidence(tmp_path):
    from PIL import Image

    async def run():
        browser = Browser(None, tmp_path)
        evidence = []
        page, color = 1, "white"

        async def call(tool, args):
            if tool == "browser_snapshot":
                return f'- Page URL: https://example.org/?page={page}\n- heading "Title" [ref=e2]'
            assert tool == "browser_take_screenshot"
            Image.new("RGB", (4, 4), color).save(tmp_path / args["filename"])

        browser.call = call
        await browser.run("截图", evidence)
        original = tmp_path / evidence[0]["file"]
        first_ref = next(iter(browser.refs))
        assert str(original) in await browser.run("截图", evidence)
        assert first_ref not in browser.refs and list(tmp_path.glob("*.png")) == [original]
        original.write_bytes(b"corrupted")
        await browser.run("截图", evidence)
        assert len(evidence) == 1 and (tmp_path / evidence[0]["file"]) != original
        assert original.read_bytes() == b"corrupted"
        await browser.run("再次截图", evidence)
        await browser.run("整页截图", evidence)
        await browser.run("截图 " + next(iter(browser.refs)), evidence)
        assert len(evidence) == 4 and len({r["scope"] for r in evidence}) == 3
        page = 2
        await browser.run("截图", evidence)
        color = "blue"
        await browser.run("截图", evidence)
        assert len(evidence) == 6 and evidence[-2]["sha256"] != evidence[-1]["sha256"]
        assert all(r["source"] == "https://example.org/" for r in evidence)

    asyncio.run(run())


def test_duplicate_capture_cannot_extend_tool_budget(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(s for s in skills.discover()[0] if s.folder.name == "playwright"))
    plan = Plan("保存页面截图")
    plan.confirm = AsyncMock(return_value=True)
    browser = Browser(None, tmp_path)

    async def call(tool, args):
        if tool == "browser_snapshot":
            return '- Page URL: https://example.org/\n- heading "Title" [ref=e2]'
        assert tool == "browser_take_screenshot"
        Image.new("RGB", (4, 4), "white").save(tmp_path / args["filename"])

    browser.call = call
    reply = SimpleNamespace(content=json.dumps(dict(steps=["查看"], completed=0, tool=1, query="截图")))
    rt = SimpleNamespace(_resume_event=asyncio.Event(), _emit=AsyncMock(), _task_browser=browser,
                         policy=TaskPolicy("standard", plan.goal, False),
                         llm=SimpleNamespace(reflect_low_thinking=AsyncMock(return_value=reply)))
    rt._resume_event.set()
    asyncio.run(plan.advance(rt))
    assert plan.denied and plan.calls == 4 and plan.stagnant == 3
    assert rt.policy.tool_progress == len(plan.evidence) == len(list(tmp_path.glob("*.png"))) == 1


@pytest.mark.parametrize("case", ["ok", "deny", "cancel", "revoke", "changed", "failure", "budget", "invalid"])
def test_capture_after_navigation_still_checks_each_operation(tmp_path, monkeypatch, case):
    from PIL import Image
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    skills.toggle(next(s for s in skills.discover()[0] if s.folder.name == "playwright"))
    plan = Plan("打开网页并截图")
    browser = Browser(None, tmp_path)
    query = "快照" if case == "invalid" else "打开 https://example.org/"
    replies = [SimpleNamespace(content=json.dumps(dict(steps=["查看"], completed=0, tool=1,
                                                       query=query, capture_after="截图"))),
               SimpleNamespace(content=json.dumps(dict(steps=["查看"], completed=0)))]
    llm = SimpleNamespace(reflect_low_thinking=AsyncMock(side_effect=replies))
    rt = SimpleNamespace(_resume_event=asyncio.Event(), _cancel_event=asyncio.Event(),
                         _emit=AsyncMock(), _task_browser=browser, llm=llm)
    rt._resume_event.set()
    if case == "budget":
        plan.calls = 11
    prompts, calls = [], []

    async def confirm(runtime, prompt):
        prompts.append(prompt)
        if len(prompts) == 2:
            if case == "revoke":
                skills.toggle(next(s for s in skills.discover()[0] if s.folder.name == "playwright"))
            return case != "deny"
        return True

    async def call(tool, args):
        calls.append(tool)
        if tool == "browser_navigate" and case == "failure":
            raise SkillError("加载失败")
        if tool == "browser_snapshot":
            if case == "cancel":
                rt._cancel_event.set()
            title = "Changed" if case == "changed" and len(prompts) == 2 else "Title"
            return f'- Page URL: https://example.org/\n- heading "{title}" [ref=e1]'
        if tool == "browser_take_screenshot":
            Image.new("RGB", (4, 4), "white").save(tmp_path / args["filename"])

    plan.confirm, browser.call = confirm, call
    asyncio.run(plan.advance(rt))
    assert calls.count("browser_navigate") == int(case != "invalid")
    assert calls.count("browser_take_screenshot") == len(plan.evidence) == int(case == "ok")
    assert len(prompts) == (0 if case == "invalid" else 1 if case in ("failure", "cancel", "budget") else 2)
    if len(prompts) == 2:
        assert "当前网页 https://example.org/" in prompts[-1]
    if case == "ok":
        assert not plan.denied and plan.calls == 2 and llm.reflect_low_thinking.await_count == 2
        assert plan.operations == ["playwright.navigate", "playwright.capture_viewport"]
    elif case != "cancel":
        assert plan.denied


def test_target_change_before_capture(tmp_path):
    async def run():
        browser = Browser(None, tmp_path)
        responses = [f'- Page URL: https://example.org\n- heading "商品 ¥{n}" [ref=e2]' for n in (100, 200)]
        browser.call = AsyncMock(side_effect=responses)
        evidence = []
        view = await browser.run("查找 商品", evidence)
        ref = view.splitlines()[1].split()[0]
        with pytest.raises(SkillError, match="目标已变化"):
            await browser.run("截图 " + ref, evidence)
        assert not evidence
        assert all(call.args[0] == "browser_snapshot" for call in browser.call.await_args_list)
    asyncio.run(run())


@pytest.mark.skipif(os.getenv("WINDOWDIVE_LONG_PAGE") != "1", reason="requires Chrome and Playwright MCP")
def test_long_page_target_capture(tmp_path):
    """Find an item below the initial snapshot and collect just its own price."""
    from PIL import Image
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text('<meta charset="utf-8">' + ''.join(
        f'<h2>Item {i} &yen;{4000+i}</h2>' for i in range(45)), encoding="utf8")
    (site / "lazy.html").write_text("""
        <style>body {margin:0} section {height:68vh}</style>
        <section>First</section><section>Middle</section>
        <script>
          window.addEventListener('scroll', () => setTimeout(() => {
            document.body.insertAdjacentHTML('beforeend', '<section><h2>Lazy result 42</h2></section>');
          }, 80), {once: true});
        </script>
    """, encoding="utf8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(site)))
    Thread(target=server.serve_forever, daemon=True).start()

    async def collect():
        evidence = []
        async with AsyncExitStack() as stack:
            cli = Path(sys.prefix) / "browser-host/node_modules/@playwright/mcp/cli.js"
            params = StdioServerParameters(command=shutil.which("node"), args=[
                str(cli), "--browser", "chrome", "--headless", "--isolated",
                "--image-responses", "omit", "--output-dir", str(tmp_path)], cwd=tmp_path)
            streams = await stack.enter_async_context(stdio_client(params))
            browser = Browser(stack, tmp_path)
            browser.client = await stack.enter_async_context(ClientSession(*streams))
            await browser.client.initialize()
            first = await browser.run(f"打开 http://127.0.0.1:{server.server_port}/", evidence)
            assert "Item 42" not in first and "查找" in first
            for i in (42, 43):
                view = await browser.run(f"查找 item {i}", evidence)
                ref = next(line.split()[0] for line in view.splitlines() if f"Item {i}" in line)
                await browser.run("截图 " + ref, evidence, workbook_check.observe)
                assert evidence[-1]["prices"] == [f"{4000+i}.00"]
                with pytest.raises(SkillError):
                    await browser.run("截图 " + ref, evidence)
            await browser.run("整页截图", evidence)
            assert len(evidence) == 3
            assert evidence[0]["sha256"] != evidence[1]["sha256"]
            with Image.open(tmp_path / evidence[0]["file"]) as element, Image.open(
                    tmp_path / evidence[2]["file"]) as full:
                assert full.height > element.height * 40
            view = await browser.run(f"打开 http://127.0.0.1:{server.server_port}/lazy.html", evidence)
            assert "向下滚动" in view and "Lazy result" not in view
            view = await browser.run("向下滚动", evidence)
            assert "Lazy result 42" in view and "下方还有内容" in view
            last = await browser.run("向下滚动", evidence)
            assert "已到当前页底" in last
            assert "Lazy result" not in await browser.run("向上滚动", evidence)

    try:
        asyncio.run(collect())
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(os.getenv("MINISKYDIVE_BROWSER_TEST") != "1", reason="requires headed Chrome and official MCP")
def test_local_delivery(tmp_path):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image
    from skydive_agent.desktop_skills.workbook_check import audit
    from skydive_agent.desktop_skills.workbook_check import requirements, verify

    evidence = collect_product_pages(tmp_path)
    book = Workbook()
    ws = book.active
    ws.append(["型号", "价格", "理由", "来源", "截图"])
    for i, item in enumerate(resumed_captures(tmp_path, evidence), 1):
        prices = item["observations"]["candidate_prices"]
        assert prices == [f"{4000+i}.00"]
        ws.append([f"Model {i}", float(prices[0]), "test", item["source"]])
        ws.add_image(Image(item["file"]), f"E{i+1}")
    file = tmp_path / "demo.xlsx"
    book.save(file)
    criteria = requirements("汇总五款5000元以内的电脑到Excel，含理由和对应截图")
    def check():
        return verify(criteria, {"demo.xlsx|5|5000|配图": audit(file.read_bytes(),5,5000,True)}, evidence)
    assert not check()
    first, second = ws._images[:2]
    first.anchor, second.anchor = second.anchor, first.anchor
    book.save(file)
    assert "不匹配" in check()
    first.anchor, second.anchor = second.anchor, first.anchor
    ws["B2"] = 3999
    book.save(file)
    assert "报价" in check()
    ws["B2"] = 4001
    ws["D2"].value, ws["D3"].value = ws["D3"].value, ws["D2"].value
    book.save(file)
    assert "不匹配" in check()
    ws["B2"] = 5001
    book.save(file)
    assert "重新核验" in check()


def test_snapshot_exposes_only_current_click_token(tmp_path):
    browser = Browser(None, tmp_path)
    browser.call = AsyncMock(return_value='- Page URL: https://example.org/\n- link "Next" [ref=e3]')
    first = asyncio.run(browser.snapshot())
    token = first.splitlines()[-1].split()[0]
    assert token.endswith(":e3") and "[ref=" not in first
    asyncio.run(browser.snapshot())
    for stale in ("e3", token):
        with pytest.raises(SkillError):
            asyncio.run(browser.run("点击 " + stale, []))
    assert browser.call.await_count == 2


def test_snapshot_shows_product_data_and_defers_sidebar(tmp_path):
    browser = Browser(None, tmp_path)
    raw = ('- Page URL: https://example.org/\n- complementary [ref=e1]:\n'
           + ''.join(f'  - link "Category {i}" [ref=e{i + 10}]\n' for i in range(50))
           + '''- main [ref=f1e1] [box=0,0,900,400]:
  - link "Mountain" [ref=f1e2] [cursor=pointer] [box=1,2,3,4]:
    - /url: /book
  - paragraph [ref=f1e3] [box=0,0,90,22]: £23.21
  - paragraph [ref=f1e4]:
    - generic [ref=f1e5]: \uf00c
    - text: In stock (3 available)
  - textbox "Private" [ref=f1e6]:
    - text: secret-value
  - combobox [ref=f1e7]: other-secret
  - text: Password hidden
''')
    browser.call = AsyncMock(return_value=raw)
    view = asyncio.run(browser.run("快照", []))
    assert view.index("Mountain") < view.index("£23.21") < view.index("In stock") < view.index("Category")
    assert all(value not in view for value in ("secret", "Private", "Password", "/url", "\uf00c", "[box="))
    assert "快照 2" in view and len(browser.refs) <= 24
    price = asyncio.run(browser.run("查找 £", []))
    assert "£23.21" in price and list(browser.refs.values()) == ["f1e3"]
    assert "3 available" in asyncio.run(browser.run("查找 IN STOCK", []))
    assert not browser.refs
    assert "Category 49" in asyncio.run(browser.run("查找 Category 49", []))


def test_scroll_only_uses_fixed_operations_and_visible_content(tmp_path):
    browser = Browser(None, tmp_path)
    browser.source = "https://example.org/"
    browser.refs = {"deadbeef:e11": "e11"}
    browser.call = AsyncMock(side_effect=["### Result\n[640,800,1440]\n### Ran Playwright code",
        '''- Page URL: https://example.org/
- paragraph [ref=e11] [box=0,-60,20,50]:
  - text: old
- paragraph [ref=e12] [box=0,-10,20,30]: overlap
- paragraph [ref=e13] [box=0,799,20,30]: visible
- paragraph [ref=e14] [box=0,801,20,30]: later'''])
    view = asyncio.run(browser.run("向下滚动", []))
    assert "old" not in view and "later" not in view and "overlap" in view and "visible" in view
    assert "已到当前页底" in view
    for query in ("点击 deadbeef:e11", "向下滚动 9000", "向上滚动 alert()"):
        with pytest.raises(SkillError):
            asyncio.run(browser.run(query, []))
    assert browser.call.await_count == 2
    assert "window.scrollBy" in browser.call.await_args_list[0].args[1]["function"]


def test_long_article_preserves_paragraph_and_search_context(tmp_path):
    browser = Browser(None, tmp_path)
    text = "正文" * 2500 + "结论：已通过"
    browser.call = AsyncMock(return_value=f'- Page URL: https://example.org/\n- paragraph [ref=e1]: {text}')
    first = asyncio.run(browser.run("快照", []))
    assert "快照 2" in first and len(browser.refs) == 1
    assert "结论：已通过" in asyncio.run(browser.run("快照 2", []))
    assert not browser.refs
    assert "结论：已通过" in asyncio.run(browser.run("查找 已通过", []))
    assert browser.labels["e1"].endswith(text)


def test_snapshot_paging_is_read_only_and_expires_previous_tokens(tmp_path):
    browser = Browser(None, tmp_path)
    browser.call = AsyncMock(return_value='- Page URL: https://example.org/\n' + ''.join(
        f'- heading "Result {i}" [ref=e{i}]\n' for i in range(25)))
    first = asyncio.run(browser.run("快照", []))
    old = next(iter(browser.refs))
    second = asyncio.run(browser.run("快照 2", []))
    assert "Result 24" not in first and "Result 24" in second and len(browser.refs) == 1
    assert "快照 3" not in second
    for query in ("点击 " + old, "快照 0", "快照 -1", "快照 2 点击 e1", "快照 10000"):
        with pytest.raises(SkillError):
            asyncio.run(browser.run(query, []))
    assert browser.call.await_count == 2
    assert all(call.args[0] == "browser_snapshot" for call in browser.call.await_args_list)


def collect_product_pages(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    for i in range(6):
        (site / f"{i}.html").write_text(f'<h1>Model {i} &yen;{4000+i}</h1><a href="{i+1}.html">Next</a>')
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(site)))
    Thread(target=server.serve_forever, daemon=True).start()
    evidence = []
    async def collect():
        async with AsyncExitStack() as stack:
            browser = Browser(stack, tmp_path / "desktop" / "evidence")
            view = await browser.run(f"打开 http://127.0.0.1:{server.server_port}/0.html", evidence)
            for i in range(1, 6):
                ref = next(line.split()[0] for line in view.splitlines() if 'link "Next"' in line)
                view = await browser.run("点击 " + ref, evidence)
                assert f"Model {i} " in view, view
                with pytest.raises(SkillError):
                    await browser.run("点击 " + ref, evidence)
                await browser.run("截图", evidence, workbook_check.observe)
                assert evidence[-1]["source"].endswith(f"/{i}.html")
                view = await browser.run("快照", evidence)
    try:
        asyncio.run(collect())
    finally:
        server.shutdown()
        server.server_close()
    return evidence


@pytest.mark.parametrize("count,suffix", [
    (20, ""),
    (21, ""), (100, ""), (1, "?sku=blue"), (1, "#details"),
])
def test_delivery_using_visible_sources(count, suffix, tmp_path, monkeypatch):
    from hashlib import sha256
    from io import BytesIO
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image
    from PIL import Image as PILImage
    from skydive_agent.agent.delivery import public_source

    plan = verified_plan(f"汇总{count}款5000元以内的电脑到Excel，含理由和对应截图")
    book = Workbook()
    sheet = book.active
    sheet.append(["型号", "价格", "理由", "来源", "截图"])
    for i in range(count):
        url = f"https://example.org/{i}{suffix}"
        image = BytesIO()
        PILImage.new("RGB", (48, 48), (i, 22, 5)).save(image, "PNG")
        plan.evidence.append(dict(file=f"{i}.png", source=public_source(url),
                                  url_digest=sha256(url.encode()).hexdigest(),
                                  sha256=sha256(image.getvalue()).hexdigest(), prices=["4200.00"]))
        sheet.append([f"Model {i}", 4200, "符合预算", public_source(url)])
        sheet.add_image(Image(image), f"E{i+2}")
    output = BytesIO()
    book.save(output)
    report = workbook_check.audit(output.getvalue(), count, 5000, True)
    if count == 100 and sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        folder = skills.home() / "workbooks"
        folder.mkdir(parents=True)
        (folder / "large-evidence.xlsx").write_bytes(output.getvalue())
        skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "workbook_check"))
        checker = next(i for i in skills.discover()[0] if i.enabled)
        text, _ = asyncio.run(skills.run_skill((checker, "large-evidence.xlsx|100|5000|配图"),
                                             None, confirmed=True))
        assert len(text) > 16000
        assert json.loads(text)["逐行证据"] == report["逐行证据"]
    if not report["通过"]:
        pytest.fail(str(report["问题"]))
    plan.checks[f"test.xlsx|{count}|5000|配图"] = report
    assert not plan.failed_check(), plan.failed_check()
    if suffix:
        from copy import deepcopy
        duplicate = deepcopy(plan.evidence[0])
        duplicate.update(file="other.png", url_digest=sha256(b"https://example.org/0?sku=red").hexdigest(),
                         sha256="a" * 64)
        plan.evidence.append(duplicate)
        assert "不匹配" in plan.failed_check()
        proof = report["逐行证据"][0]
        proof["采集摘要"] = sha256(b"other.png").hexdigest()
        assert "不匹配" in plan.failed_check()
        proof["采集摘要"] = sha256(b"0.png").hexdigest()
        assert not plan.failed_check()
    if count > 20:
        report["逐行证据"][-1]["价格"] = "1.00"
        assert "报价" in plan.failed_check()


async def check_browser_to_excel(tmp_path, excel, checker):
    """Compare direct access with approved planner-mediated image handoff."""
    from uuid import uuid4
    evidence = await asyncio.to_thread(collect_product_pages, tmp_path)
    items = resumed_captures(tmp_path, evidence)
    folder = skills.home() / "workbooks"
    path = folder / (uuid4().hex + ".xlsx")

    async def call(op, **values):
        request = {"name": op, "arguments": dict(path=str(path), **values)}
        await skills.run_skill((excel, json.dumps(request)), None, confirmed=True)

    await call("create_workbook", sheets=["Report"])
    rows = [["型号", "价格", "理由", "来源", "截图"]]
    for i, item in enumerate(items, 1):
        price, = item["observations"]["candidate_prices"]
        rows.append([f"Model {i}", float(price), "符合预算", item["source"]])
    await call("write_range", sheet="Report", at="A1", rows=rows)
    with pytest.raises(SkillError):
        await call("insert_image", sheet="Report", at="E2", image_path=items[0]["file"])
    plan = verified_plan("汇总五款5000元以内的电脑到Excel，含理由和对应截图")
    plan.evidence = evidence
    plan.confirm = AsyncMock(return_value=True)
    replies = []
    for row, item in enumerate(items, 2):
        op = dict(steps=["插图", "核验"], completed=0, tool=2, query="insert_image")
        args = dict(path=str(path), sheet="Report", at=f"E{row}", image_path=item["file"])
        if row == 2:
            replies.extend([op, args])
        else:
            replies.append(dict(op, arguments=args))
    replies.append(dict(steps=["插图", "核验"], completed=1))
    rt = SimpleNamespace(history=SimpleNamespace(session_dir=tmp_path / "desktop"), _emit=AsyncMock(),
                         _resume_event=asyncio.Event(), llm=SimpleNamespace(reflect_low_thinking=AsyncMock(
                             side_effect=[SimpleNamespace(content=json.dumps(v)) for v in replies])))
    rt._resume_event.set()
    await plan.advance(rt)
    assert not plan.denied and plan.calls == plan.confirm.await_count == 5, plan.status
    assert rt.llm.reflect_low_thinking.await_count == 7
    assert not list(folder.glob("capture-*"))
    query = path.name + "|5|5000|配图"
    report, _ = await skills.run_skill((checker, query), None, confirmed=True)
    plan.record_check(query, report)
    assert not plan.final_check(), plan.final_check()
    assert len(plan.checks[query]["逐行证据"]) == 5


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("WINDOWDIVE_LIVE_MCP") != "1"
                    or os.getenv("MINISKYDIVE_BROWSER_TEST") != "1", reason="requires both live MCP suites")
def test_browser_to_excel(tmp_path, monkeypatch):
    from skydive_agent import skill_install
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        rt = SimpleNamespace(plan=Plan("安装 Excel MCP"), _emit=AsyncMock())
        rt.plan.confirm = AsyncMock(return_value=True)
        await skill_install.install(rt, skill_install.requested(rt.plan.goal))
        skills.toggle(next(i for i in skills.discover()[0] if i.folder.name == "workbook_check"))
        checker, excel = [i for i in skills.discover()[0] if i.enabled]
        await check_browser_to_excel(tmp_path, excel, checker)
    asyncio.run(run())
