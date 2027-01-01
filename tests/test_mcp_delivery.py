"""Opt-in Windows integration. Install the pinned PyPI package in an isolated profile."""
import asyncio
import json
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from skydive_agent import agent_skills, skill_install, windows_skills as skills
from skydive_agent.agent.planner import Plan


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("WINDOWDIVE_LIVE_MCP") != "1",
                    reason="Opt in to downloading and executing Excel MCP")
def test_real_excel_delivery(tmp_path, monkeypatch):
    from openpyxl import load_workbook
    from PIL import Image

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def run():
        rt = NS(plan=Plan("安装 Excel MCP"), _emit=AsyncMock(), _resume_event=asyncio.Event())
        rt._resume_event.set()
        rt.plan.confirm = AsyncMock(return_value=True)
        await skill_install.install(rt, skill_install.requested(rt.plan.goal))
        checker = next(i for i in skills.discover()[0] if i.folder.name == "workbook_check")
        skills.toggle(checker)
        catalog = [i for i in skills.discover()[0] if i.enabled]
        checker, excel = catalog
        assert "insert_image" in await skills.check_service(excel)
        path = skills.home() / "workbooks" / "windowdive-fixture.xlsx"
        image = path.with_suffix(".png")
        Image.new("RGB", (80, 32), "blue").save(image)
        plan = Plan("创建 Excel 工作簿，填写一款预算5000元以内的产品，提供理由和配图")
        plan.confirm = AsyncMock(return_value=True)
        steps = ["创建", "写入", "插图", "核验", "交付"]
        replies = []
        for n, (op, values) in enumerate([
            ("create_workbook", dict(sheets=["Report"])),
            ("write_range", dict(sheet="Report", at="A1", rows=[
                ["名称", "价格", "理由", "图片"], ["样品A", 4500, "符合预算"]])),
            ("insert_image", dict(sheet="Report", at="D2", image_path=str(image))),
        ]):
            replies.extend([dict(steps=steps, completed=n, tool=2, query=op),
                            dict(path=str(path), **values)])
        replies.extend([dict(steps=steps, completed=3, tool=1, query=path.name+"|1|5000|配图"),
                        dict(steps=steps, completed=4)])
        rt.llm = NS(reflect_low_thinking=AsyncMock(side_effect=[
            NS(content=json.dumps(r)) for r in replies]))
        await plan.advance(rt)
        assert not plan.denied and plan.calls == plan.confirm.await_count == 4, plan.status
        assert plan.checks and not plan.final_check()
        assert not agent_skills.learn(plan, 'completed')
        rt.llm.reflect_low_thinking = AsyncMock(return_value=NS(content=json.dumps(dict(
            observations=['工作簿已创建', '价格4500', '已嵌入图片', '独立检查通过', '工作簿可读'],
            missing='', blocked=False))))
        assert await plan.review(rt, '工作簿独立检查通过', None, '') == ('', False)
        book = load_workbook(path)
        try:
            assert book.active["B2"].value == 4500 and len(book.active._images) == 1
        finally:
            book.close()
        assert agent_skills.learn(plan, "completed")
        learned, errors = agent_skills.discover()
        assert not errors and len(learned) == 1 and not learned[0].enabled
        raw = (learned[0].folder / "SKILL.md").read_text("utf8")
        assert "insert_image" in raw and "样品A" not in raw and path.name not in raw
        text, _ = await skills.run_skill((checker, path.name+"|1|4000|配图"), None, confirmed=True)
        assert json.loads(text)["通过"] is False

    asyncio.run(run())
