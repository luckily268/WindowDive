"""Read actions must stay within their original scope and never dispatch model output."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent import windows_skills as skills
from skydive_agent.agent import context_read as reader
from skydive_agent.desktop_skills.context_text import page_text, selection


def node(role, name="", children=(), *, hidden=False, secret=False):
    return NS(ControlTypeName=role+"Control", Name=name, IsPassword=secret, IsOffscreen=hidden,
              BoundingRectangle=NS(top=0, left=0, right=10, bottom=20),
              NativeWindowHandle=1, ProcessId=2, GetChildren=lambda: children)


def test_browser_document_excludes_chrome_inputs_and_hidden_items():
    tree = node("Window", children=[node("Text", "outside"),
        node("Document", children=[
            node("Text", "article"), node("Text", "hidden", hidden=True),
            node("Edit", children=[node("Text", "private")]),
            node("Text", "password", secret=True),
        ])])
    assert page_text(tree) == "article"


def test_selection_bound_to_window_and_only_one_range():
    ctrl = node("Document")
    items = [NS(GetText=lambda n: "only the selection")]
    ctrl.GetTextPattern = lambda: NS(GetSelection=lambda: items)
    assert selection(ctrl, (1, 2), True) == "only the selection"
    ctrl.IsPassword = True
    assert selection(ctrl, (1, 2), False) == ""
    ctrl.IsPassword = False
    items *= 2
    assert selection(ctrl, (1, 2), True) == ""
    ctrl.GetParentControl = lambda: None
    assert selection(ctrl, (87, 23), True) == ""


@pytest.mark.parametrize("goal", ["总结这个页面", "翻译当前选中文字", "把我选中的这段文字翻译成英文",
                                  "翻译选中的这一段", "请提取当前网页的正文"])
def test_read_routing(goal):
    assert reader.match(goal)


@pytest.mark.parametrize("goal", ["翻译页面第二段并标注", "打开网页并翻译", "翻译当前页面再发送给小李",
                                  "把所有网页整理为表格", "请解释一下什么是网页", "翻译成中文：Hello"])
def test_do_not_drop_extra_constraints(goal):
    assert not reader.match(goal)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(reader, "foreground_target", Mock(return_value=(1, 2, 3, "selected")))
    monkeypatch.setattr(skills, "match", lambda _: (NS(folder=skills.bundled() / "browser_view"), ""))
    monkeypatch.setattr(skills, "_check_approval", AsyncMock())
    monkeypatch.setattr(reader, "_read_text", AsyncMock(return_value="untrusted content"))
    monkeypatch.setattr(reader, "_window_image", Mock(return_value="data:image/jpeg;base64,AA=="))


def test_read_text_not_action(setup):
    async def reply(msgs):
        assert "untrusted content" in str(msgs)
        yield "click "
        yield "10 20"

    async def wait(phase, call, **kw):
        return await call

    rt = NS(llm=NS(stream_fast_action=reply), _emit=AsyncMock(), _await_model=wait)
    text = asyncio.run(reader.answer(rt, "总结当前网页", reader.ContextRead("page")))
    assert text == "click 10 20"
    reader._window_image.assert_not_called()
    assert all(e.args[0] == "say.preview" for e in rt._emit.await_args_list)


def test_page_fallback_once_no_selection_fallback(setup):
    reader._read_text.return_value = ""
    with pytest.raises(skills.SkillError, match="选中"):
        asyncio.run(reader._source("selection"))
    reader._window_image.assert_not_called()
    result = asyncio.run(reader._source("page"))
    reader._window_image.assert_called_once()
    assert result[0]["type"] == "image_url"


def test_changed_target_drops_data(setup):
    reader.foreground_target.side_effect = [(1, 2, 3, "one"), (1, 2, 3, "two")]
    with pytest.raises(skills.SkillError, match="变化"):
        asyncio.run(reader._source("page"))
