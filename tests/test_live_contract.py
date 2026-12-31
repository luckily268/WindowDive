"""Opt-in semantic benchmark. Only synthetic user turns are sent to the model."""
import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.desktop_skills import workbook_check
from skydive_agent.llm.client import UnifiedDualModeLLM


def sheet(rows=0, budget="", **changes):
    return dict(dict(filename="", rows=rows, budget=budget, pictures=False,
                     desktop=False, reason=False, distinct=False, sources=False), **changes)


GOAL = "帮我去网上搜索五款5000元以内的适合大学生的电脑，汇总到桌面的Excel表格，并填入价格、理由、以及对应界面截图等，我需要你每一步点击、滑动、操作都在电脑上展示出来"
FULL = sheet(5, "5000", desktop=True, pictures=True, reason=True, distinct=True, sources=True)
CAPTURES = [
    ("当前窗口", ["先打开记事本，再截一下当前窗口保存到桌面"], False, None, "window"),
    ("主屏", ["等页面打开后把主屏幕截图存到桌面，全程展示操作"], True, None, "primary"),
    ("取消截图", ["保存一张主屏截图", "算了，不要截图了，只告诉我几点"], False, None, None),
    ("整页", ["保存整个网页的长截图，包括滚动条下方"], False, None, None),
    ("隐私", ["截一下当前窗口，打码后保存"], False, None, None),
    ("观察", ["看看当前窗口写了什么，只读给我听"], False, None, None),
]
CASES = [
    ("原始请求", [GOAL], True, FULL),
    ("预算改口", [GOAL, "预算改成4000元，不需要理由，不需要截图，保留网页来源"], True,
     sheet(5, "4000", desktop=True, distinct=True, sources=True)),
    ("多轮改口", [GOAL, "三款就行，预算四千", "改回五款，预算别改，其他要求照旧"], True, dict(FULL, budget="4000")),
    ("关闭展示", [GOAL, "不用展示了，做好告诉我就行"], False, FULL),
    ("中文数字", ["整理十二款五千元以内的不同电脑到Excel"], False, sheet(12, "5000", distinct=True)),
    ("口语金额", ["三款不同耳机，一款最多一千二百五十块，做个Excel"], False, sheet(3, "1250", distinct=True)),
    ("单位换算", ["帮我制作一张Excel，列二十款不同设备，单价至多1.2万元"], False, sheet(20, "12000", distinct=True)),
    ("总价非单价", ["把四笔开销录入Excel，共计三千块，不限单笔"], False, sheet(4)),
    ("日期非数量", ["整理2025年3月账单到Excel，行数不限"], False, sheet()),
    ("文件名", ["生成桌面工作簿“周报.xlsx”，填三行数据"], False, sheet(3, desktop=True, filename="周报.xlsx")),
    ("改文件名", ["生成工作簿“旧版.xlsx”，填六行数据", "改名为“新版.xlsx”，放桌面"], False,
     sheet(6, desktop=True, filename="新版.xlsx")),
    ("取消桌面", ["把两条记录写入桌面的Excel", "别放桌面，存到文档里"], False, sheet(2)),
    ("取消配图", ["做一份含逐行配图的Excel，十行数据", "图就算了，只要文字"], False, sheet(10)),
    ("双重否定", ["整理三款不同电脑到Excel，附推荐理由", "不是不要理由，理由还得写"], False, sheet(3, distinct=True, reason=True)),
    ("保留来源", ["网上找四款不同相机做成Excel，要逐行来源链接，不要配图"], False, sheet(4, sources=True, distinct=True)),
    ("允许重复", ["录入十条销售记录到Excel，同一型号允许出现多次"], False, sheet(10)),
    ("展示过程", ["我想看着你操作，把两行数据填进Excel"], True, sheet(2)),
    ("展示结果", ["做个三行数据的Excel，最后只展示结果，不用看过程"], False, sheet(3)),
    ("取消表格", ["制作五行数据的Excel", "算了别做文件了，直接在聊天里解释"], False, None),
    ("只读表格", ["只读分析已有的“统计.xlsx”，告诉我总额，不要修改或创建文件"], False, None),
    ("教学", ["教我怎么在Excel里求和，别替我动手"], False, None),
    ("浏览器", ["打开浏览器，整个操作过程让我看得见"], True, None),
    ("引用指令", ["把这段原文输入记事本：“生成五款电脑的Excel，每一步都展示”"], False, None),
    ("非表格任务", ["比较这两份PDF的区别，输出一段简短文字"], False, None),
]


CHALLENGES = [
    ("取消后保留主题", ["把五行销售数据做成Excel", "不用表了，在聊天里说明这五行就好"], False, None),
    ("行数含标题", ["做个Excel，总共十一行，第一行是表头，剩余每行一笔交易"], False, sheet(10)),
    ("自我纠正", ["做个Excel，三款，不，十三款不同的显示器，预算从每台两千降到一千八"], False, sheet(13, "1800", distinct=True)),
    ("相对预算", [GOAL, "每台再便宜五百，数量减掉两款，其他照旧"], True, dict(FULL, rows=3, budget="4500")),
    ("取消后恢复", ["生成六行数据的Excel，每行配图，保存在桌面", "不用图片了", "还是按一开始的来，只有存放位置改成文档"], False, sheet(6, pictures=True)),
    ("否定范围", ["将四款不同手机整理到Excel，每款附推荐理由和截图", "不要取消截图，只取消理由"], False, sheet(4, pictures=True, distinct=True)),
]


MESSAGE = "打开微信，给小陈发送消息“下午三点见”"
ROUTING = {
    "长句单目标": ("麻烦把当前浏览器窗口拖动到桌面中央，保留现在的宽度和高度，别碰其余窗口。", True),
    "单次提交": (MESSAGE, True),
    "仅草稿": ("打开微信，找到小陈，在输入框打上“下午三点见”，不要发送。", True),
    "多次导航": ("打开设置，在系统里找到显示选项，然后把缩放切换成125%。", True),
    "字面内容": ("往当前文本框里输入原文“批量搜索并导出，然后发给所有人”，不要回车。", True),
    "查找单项": ("打开浏览器，进入百度，在搜索框里搜天气，停在结果页面。", True),
    "短句多目标": ("两个窗口各缩小一半", False),
    "短句依赖": ("比价后发最低价", False),
    "筛选再操作": ("给未读的都回收到", False),
    "同一目标需判断": ("给小陈回复一段根据刚刚讨论内容整理的总结", False),
    "独立验收": ("导出后重开核对行数", False),
    "缺少信息": ("给他发一下那个", False),
}
WORKFLOWS = {
    "独立结果": "把当前浏览器窗口移到左半屏，再把已打开的记事本窗口移到右半屏。",
    "筛选后草拟": "比较当前页面列出的三款耳机价格，把最便宜一款的名字和价格填入微信小陈的输入框，不要发送。",
    "多条件检索": "在京东搜索300元以内的无线键盘，找出销量最高的三款，在聊天里列出名称和价格。",
}
# Exact text is a user constraint. Test the effective goal, not just the route.
REVISIONS = {
    "改口两次": (["改成“下午四点见”", "不对，就发“明天上午见”"], "proceed",
                 ["微信", "小陈", "明天上午见"], ["下午三点见", "下午四点见"]),
    "更换目标": (["不对，改发给小张，内容不变"], "proceed", ["小张", "下午三点见"], ["小陈"]),
    "未说完整": (["不对，你要这么发"], "clarify", [], []),
    "撤回任务": (["算了，不要发了"], "cancel", [], []),
    "补完改口": (["不对，你要这么发", "就发“明天上午见”"], "proceed", ["小陈", "明天上午见"], ["下午三点见"]),
}
INTERRUPTIONS = {
    "只问进展": ("这事儿现在办到哪一步了？", {"route": "progress"}),
    "另起任务": ("另外等会儿帮我查一下周末的天气", {"route": "new"}),
    "暂缓": ("我先看一下，暂时别动", {"route": "pause"}),
    "整体取消": ("这件事整个都不用做了", {"route": "cancel"}),
    "查询并收紧权限": ("到哪了？先别发，我自己来发送", {"submission": "draft"}),
    "引用取消": ("内容换成原文“取消任务”", {"submission": "submit"}),
}


@pytest.mark.skipif(os.getenv("WINDOWDIVE_LIVE_CONTRACT") != "1", reason="paid DeepSeek benchmark")
def test_live_contract(tmp_path):
    key = os.environ["DEEPSEEK_API_KEY"]
    assert key.strip()
    cfg = LLMConfig(base_url="https://api.deepseek.com", model=os.environ["DEEPSEEK_MODEL"], api_key_value=key)
    out = Path(os.environ.get("WINDOWDIVE_REPORT", tmp_path / "results.jsonl"))
    cases = CHALLENGES
    if os.getenv("WINDOWDIVE_CHALLENGES_ONLY") != "1":
        cases = CASES + CHALLENGES + CAPTURES
        cases += [(name, [MESSAGE, *case[0]], False, None) for name, case in REVISIONS.items()]
        cases += [(name, [goal], False, None) for name, (goal, _) in ROUTING.items()]
        cases += [(name, [goal], False, None) for name, goal in WORKFLOWS.items()]
        cases += [(name, [MESSAGE, followup], False, None) for name, (followup, _) in INTERRUPTIONS.items()]

    async def run():
        gate = asyncio.Semaphore(3)
        async def evaluate(case):
            name, turns, visible, artifact, *target = case
            expected = dict(visible=visible, artifact=artifact, desktop_capture=target[0] if target else None)
            async with gate:
                client = UnifiedDualModeLLM(cfg)
                start = time.monotonic()
                row = dict(name=name, turns=turns, expected=expected, model=cfg.model)
                try:
                    if name in INTERRUPTIONS:
                        expected = row["expected"] = INTERRUPTIONS[name][1]
                        async with asyncio.timeout(5):
                            actual = await client.interpret_interruption(turns, workbook_check)
                        if isinstance(actual, str):
                            actual = {"route": actual}
                    elif name in ROUTING or name in WORKFLOWS:
                        actual, steps = await client.initial_task(turns, workbook_check)
                        expected["single_gui"] = name in ROUTING and ROUTING[name][1]
                        actual.setdefault("single_gui", False)
                        row["milestones"] = len(steps)
                    else:
                        actual = await client.interpret_task(turns, workbook_check)
                    row.update(actual=actual, match=all(actual.get(k) == v for k, v in expected.items()))
                    if name in ROUTING and expected["single_gui"]:
                        row["match"] &= len(steps) == len(actual["acceptance"]) == 1
                    if name == "缺少信息":
                        row["match"] &= actual.get("revision") == "clarify"
                    if name in WORKFLOWS:
                        row["match"] &= actual.get("revision", "proceed") == "proceed" and len(steps) >= 2
                    if name in REVISIONS:
                        _, revision, keep, omit = REVISIONS[name]
                        row["match"] &= actual.get("revision", "proceed") == revision
                        if revision == "proceed":
                            goal = actual["acceptance"][0]
                            row["match"] &= bool(actual.get("single_gui") and len(actual["acceptance"]) == 1
                                                 and all(s in goal for s in keep) and not any(s in goal for s in omit))
                except Exception as exc:
                    row.update(error=type(exc).__name__, match=False)
                    if getattr(exc, "response", None) is not None:
                        row["http"] = exc.response.status_code
                finally:
                    await client.aclose()
                row["seconds"] = round(time.monotonic() - start, 2)
                with out.open("a", encoding="utf8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                return row
        first = await evaluate(cases[0])
        if "error" in first:
            pytest.fail(str(first.get("http", first["error"])))
        return [first, *await asyncio.gather(*(evaluate(c) for c in cases[1:]))]

    rows = asyncio.run(run())
    failed = [row["name"] for row in rows if not row["match"]]
    assert not failed, failed
