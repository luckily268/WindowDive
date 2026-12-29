"""Offline, deterministic routing and phase budgets. No model or GUI required."""
import pytest

from skydive_agent.agent.planner import complex_request
from skydive_agent.agent.policy import TaskPolicy


def auto(goal, **kwargs):
    return TaskPolicy("auto", goal, complex_request(goal), **kwargs)


@pytest.mark.parametrize("goal", [
    "打开浏览器", "帮我打开计算器", "切换静音", "上一首", "open firefox", "关闭当前标签页",
])
def test_allowlist_is_exact(goal):
    p = auto(goal)
    assert (p.level, p.key, p.plan, p.recall) == ("L0", "speed", False, False)
    assert auto(goal, local=False).level != "L0"
    assert auto(goal + "，然后查一下今天的天气").level != "L0"


@pytest.mark.parametrize("goal", [
    "点击左侧最后一个标签", "请向下滚动两页", "将此窗口移到屏幕中央", "请最小化窗口",
    "请帮我把当前这个页面稍微向下滚动一点点就可以了，不需要再做其他任何操作，谢谢",
    "打开对账.xlsx", "打开https://example.test/compare/research", "输入“查三家公司并汇总”",
    "输入'对比三款产品'", "输入「我的上次报告」", "什么是去重", "解释一下什么是批量比价",
    "what is a workflow", "介绍一下 Excel", "click the icon",
])
def test_single_outcome_is_not_a_keyword_or_length_test(goal):
    p = auto(goal)
    assert p.level == "L1" and not p.plan and not p.recall
    assert p.select_effort() == "off"


@pytest.mark.parametrize("goal", [
    "在当前网页搜索“Excel 数据分析”", "打开微信，给小陈发送“下午见”",
    "打开微信，查找小陈的聊天框，输入“我到了”，不要发送",
    "粘贴“汇总、排序、提取”", "把“历史记录”填写到输入框", "请在微信给张三发送“收到”",
])
def test_one_outcome_with_navigation_or_editing(goal):
    p = auto(goal)
    assert (p.level, p.key, p.plan, p.force_plan) == ("L2", "standard", False, False)
    assert not p.recall and not p.archive


@pytest.mark.parametrize("goal", [
    "对账", "比价", "比价后发最低价", "从发票算总额", "找出重复项并标记",
    "把这三张发票核对后做成 Excel，存到桌面", "查三家酒店，按价格排序，做成表格",
    "打开浏览器查天气，把结果发给我", "搜索折扣条款并截图", "打开微信和浏览器",
    "如果没货就选另外一家", "把这些合同按日期归档", "批量给照片重命名",
    "对比A.xlsx和B.xlsx", "请核验 A.xlsx 和 B.xlsx", "核验工作簿 A.xlsx、B.xlsx",
    "/checkxlsx A.xlsx B.xlsx",
    "请用独立浏览器打开https://example.org/a，查看内容并截图",
    "compare these offers", "research energy prices", "reconcile invoices",
])
def test_dependencies_are_planned_without_a_speculative_click(goal):
    p = auto(goal)
    assert (p.level, p.key, p.plan, p.force_plan) == ("L3", "deep", True, True)
    assert not p.recall
    assert p.select_effort(planning=True) == "high"
    assert p.select_effort() == "low"


@pytest.mark.parametrize("goal", [
    "打开摄像头", "删除文档", "给微信小陈回复下午见", "覆盖文件", "购买商品", "点击“发送”",
    "send this message", "pay the bill", "upload the report", "保存到桌面",
])
def test_sensitive_effects_exclude_idle_review(goal):
    assert auto(goal).sensitive


@pytest.mark.parametrize("goal", [
    "不要发送", "不要给小王发消息", "只保存草稿", "仅填写", "别按回车", "禁止提交",
    "don't send this", "draft only", "type without sending", "do not press enter",
])
def test_explicit_negative_constraints_survive_correction(goal):
    p = auto("输入“不要发送”")
    assert not p.forbid_submit
    p.revise(goal)
    p.revise("把下午改成晚上")
    assert p.forbid_submit and p.sensitive


def test_context_depends_on_reference_not_complexity():
    assert auto("解释一下什么是排序").text_only
    assert not auto("解释一下屏幕中的表格").text_only
    assert not auto("点击搜索按钮").text_only
    assert auto("按上次的格式汇总").recall
    assert auto("查看历史记录").archive
    assert not auto("搜索“查看历史记录”").recall


def test_effort_hysteresis_keeps_budgets_and_manual_settings():
    p = auto("搜索开源软件")
    p.steps = 3
    p.tool_limit = 20
    assert p.select_effort() == "low"
    for _ in range(2):
        p.observe(False, False, False)
    assert p.select_effort() == "off"
    p.observe(False, True, False)
    assert p.select_effort() == "high"
    p.observe(False, False, False)
    assert p.select_effort() == "low"
    p.revise("再对比三家公司的产品")
    assert p.level == "L3" and p.force_plan
    assert p.key == "deep" and p.mode.limit == 150
    assert p.select_effort(planning=True) == "high"
    assert (p.steps, p.tool_limit) == (3, 20)
    for mode, effort in [("speed", "off"), ("standard", "low"), ("deep", "high")]:
        explicit = TaskPolicy(mode, "对账", True)
        assert explicit.select_effort(planning=True, trouble=True) == effort
        assert not explicit.force_plan
