"""Final transcript resolution. Synthetic documents, no shell invocations."""
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from skydive_agent.actions import voice_targets as vt
from skydive_agent.actions.voice_targets import VoiceTargets


@pytest.fixture(autouse=True)
def opened(monkeypatch):
    calls = []
    monkeypatch.setattr(os, "startfile", lambda name, op: calls.append((Path(name), op)), raising=False)
    return calls


def document(folder, name, days=0):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("fixture", encoding="utf-8")
    stamp = datetime.combine(date.today() - timedelta(days=days), time(10)).timestamp()
    os.utime(path, (stamp, stamp))
    return path


@pytest.mark.parametrize(("heard", "action"), [
    ("打开微心", "打开微信"),
    ("打开飞输", "打开飞书"),
    ("打开爱克塞尔", "打开Excel"),
    ("打开微斯扣得", "打开VS Code"),
    ("帮我打开一下斗音。", "打开抖音"),
    ("请打开飞输，然后搜索公司周报", "打开飞书，然后搜索公司周报"),
])
def test_app_only_corrects_final_voice(heard, action):
    targets = VoiceTargets(roots=[])
    assert targets.resolve(heard).kind == "pass"
    result = targets.resolve(heard, voice=True)
    assert result.kind == "rewrite" and result.text == action


@pytest.mark.parametrize("text", [
    "不要打开飞输", "打开微信", "打开密码文件", "打开飞输，算了取消", "打开飞输吗？",
    "打开飞输然后发给李明", "授权123", "暂停", "发送微信给微心", "输入“打开飞输”",
    "打开微心并删除消息", "打开 http://a.example", r"打开 \\server\share\a.pdf", "打开 abc.exe",
    "打开报告和合同", "打开报告？", "打开报告，不用打开了", "打开报告\n删除文件",
])
def test_non_targets_never_open_or_rewrite(tmp_path, text):
    document(tmp_path, "报告.pdf")
    targets = VoiceTargets(roots=[tmp_path])
    result = targets.resolve(text, voice=True)
    assert result.kind == "pass" and result.text == text


@pytest.mark.parametrize("goal", [
    "打开我桌面上的一篇年末来信。", "你帮我打开我的桌面上面那篇年末来信",
    "帮我把我桌面上的年末来信打开一下", "打开桌面上的那篇叫做《年末来信》的文档",
    "我桌面上有一篇年末来信，你帮我打开", "请你打开桌面上的2026年末来信_AI回复.md",
])
def test_spoken_location_and_title_are_independent(tmp_path, monkeypatch, opened, goal):
    from skydive_agent.agent.routing import voice_intent
    monkeypatch.setattr(vt, "_needs_editor", lambda ext: False)
    desktop, docs = tmp_path / "Desktop", tmp_path / "Documents"
    doc = document(desktop, "2026年末来信_AI回复.md")
    other = document(docs, "年末来信.md")
    targets = VoiceTargets(roots=[desktop, docs])
    targets.set_alias("年末来信", other)
    assert voice_intent(goal) == "action"
    r = targets.resolve(goal, voice=True)
    assert r.kind == "open"
    targets.open_document(r.token)
    assert opened == [(doc, "open")]


@pytest.mark.skipif(os.name != "nt", reason="Windows text editor fallback")
def test_markdown_chooser_uses_system_editor_only_for_plain_text(tmp_path, monkeypatch, opened):
    calls = []
    monkeypatch.setattr(os, "startfile", lambda *args: calls.append(args))
    monkeypatch.setattr(vt, "_needs_editor", lambda ext: True)
    md = document(tmp_path, "一封 年末来信.md")
    vt._launch_document(md)
    editor, op, arg = calls.pop()
    assert Path(editor).is_absolute() and Path(editor).name == "notepad.exe"
    assert op == "open" and arg == f'"{md}"'
    vt._launch_document(tmp_path / "example.docx")
    assert calls == [(str(tmp_path / "example.docx"), "open")]


def test_private_alias_survives_compound_rewrite_and_does_not_create_recent_entry(tmp_path):
    ordinary = document(tmp_path, "业务清单.xlsx")
    targets = VoiceTargets(tmp_path / "state", roots=[tmp_path])
    targets.set_alias("机密清单", ordinary)
    request = targets.resolve("打开机密清单，然后总结")
    assert request.kind == "prepare" and request.confidential
    assert "机密清单" not in request.text
    targets.open_document(request.token)
    assert targets.resolve("打开刚才那个文件").kind == "reply"


def test_literal_credential_filename_always_needs_approval(tmp_path, opened):
    document(tmp_path, "密码表.xlsx")
    targets = VoiceTargets(roots=[tmp_path])
    request = targets.resolve("打开密码表.xlsx")
    assert request.kind == "open" and request.confidential
    for phrase in ("打开密码表.xlsx并发送", "打开密码表.xlsx然后删除", "打开验证码", "打开密码表.exe"):
        assert targets.resolve(phrase).kind == "pass"
    assert not opened


def test_short_name_type_date_followup_and_token_replay(tmp_path, opened):
    document(tmp_path, "业务部报价表1.xlsx", days=2)
    desired = document(tmp_path, "业务部报价表2.xlsx", days=1)
    document(tmp_path, "业务部报价表3.pdf", days=1)
    targets = VoiceTargets(roots=[tmp_path])
    result = targets.resolve("打开报价表", voice=True)
    assert result.kind == "choose" and len(result.choices) == 3
    with pytest.raises(ValueError):
        targets.open_document(result.token)
    result2 = targets.resolve("昨天改过的那份", voice=True)
    assert result2.kind == "choose" and len(result2.choices) == 2
    assert targets.select(result.token, 1).kind == "reply"
    result3 = targets.resolve("Excel那个", voice=True)
    assert result3.kind == "open"
    targets.open_document(result3.token)
    with pytest.raises(ValueError):
        targets.open_document(result3.token)
    assert opened == [(desired, "open")]


def test_chooser_more_than_three_index_stale_click_and_cancel(tmp_path):
    for i in range(6):
        document(tmp_path, f"月报{i}.docx", days=i)
    targets = VoiceTargets(roots=[tmp_path])
    result = targets.resolve("打开月报")
    assert result.kind == "choose" and len(result.choices) == 3
    for index in (0, 4, True, -1):
        assert targets.select(result.token, index).kind == "reply"
    assert targets.pending
    assert targets.resolve("取消").kind == "reply"
    assert not targets.pending
    assert targets.select(result.token, 1).kind == "reply"
    again = targets.resolve("打开月报")
    assert targets.select(result.token, 1).kind == "reply"
    assert targets.select(again.token, 2).kind == "open"


def test_expiry_and_unrelated_new_task_clear_old_choice(tmp_path, monkeypatch):
    document(tmp_path, "商务周报.docx")
    document(tmp_path, "研发周报.docx")
    targets = VoiceTargets(roots=[tmp_path])
    clock = [0]
    monkeypatch.setattr(vt.time, "monotonic", lambda: clock[0])
    req = targets.resolve("打开周报")
    clock[0] += 61
    assert not targets.pending and targets.select(req.token, 1).kind == "reply"
    targets.resolve("打开周报")
    assert targets.resolve("帮我翻译一篇文章").kind == "pass"
    assert not targets.pending


def test_duplicate_names_choose_by_voice_and_recent_order(tmp_path, opened):
    desktop, docs = tmp_path / "Desktop", tmp_path / "Documents"
    first = document(desktop, "总结.docx")
    second = document(docs, "总结.docx", days=1)
    targets = VoiceTargets(tmp_path / "state", roots=[desktop, docs])
    assert targets.resolve("打开总结").kind == "choose"
    selected = targets.resolve("第二个")
    targets.open_document(selected.token)
    assert opened == [(second, "open")]
    new = VoiceTargets(tmp_path / "state", roots=[desktop, docs])
    assert "Documents" in new.resolve("打开总结").choices[0]
    assert new.resolve("打开上次用过的总结").kind == "open"
    only = new.resolve("打开桌面上的总结")
    new.open_document(only.token)
    assert opened[-1] == (first, "open")


def test_exact_path_binding_and_replacement(tmp_path, opened):
    path = document(tmp_path, "项目报价表.xlsx")
    targets = VoiceTargets(roots=[tmp_path])
    req = targets.resolve("打开报价表")
    assert req.kind == "open"
    path.write_text("changed content", encoding="utf-8")
    with pytest.raises(ValueError):
        targets.open_document(req.token)
    assert not opened


def test_alias_file_and_app_crud(tmp_path):
    doc = document(tmp_path, "销售部报表2026.xlsx")
    folder = tmp_path / "state"
    targets = VoiceTargets(folder, roots=[tmp_path])
    targets.open_document(targets.resolve("打开销售部报表").token)
    assert "记住" in targets.resolve("以后叫它销售表").message
    new = VoiceTargets(folder, roots=[tmp_path])
    assert new.aliases() == {"销售表": str(doc)}
    assert new.resolve("打开销售表").kind == "open"
    new.set_alias("销售表", "wechat")
    assert new.resolve("打开销售表").text == "打开微信"
    assert new.remove_alias("销售表") and not new.remove_alias("销售表")
    assert not new.aliases()
    assert new.resolve("打开微信").kind == "pass"
    assert new.resolve("以后就叫它小绿").kind == "reply"
    assert new.resolve("打开小绿").text == "打开微信"
    assert new.resolve("忘记别名小绿").kind == "reply"
    assert new.aliases() == {}


def test_alias_retired_file_must_not_open_another_file(tmp_path):
    root = tmp_path / "Desktop"
    path = document(root, "方案.pdf")
    targets = VoiceTargets(roots=[root])
    targets.set_alias("项目书", str(path))
    path.rename(root / "旧版.pdf")
    document(root, "方案.pdf")
    assert targets.resolve("打开项目书").kind == "reply"


@pytest.mark.parametrize("name", ["app.exe", "run.ps1", "word.docm", "hack.lnk", "file.pdf.bat", "A.url", ".hidden.pdf"])
def test_no_script_macro_shortcut_or_unknown_targets(tmp_path, name):
    path = document(tmp_path, name)
    targets = VoiceTargets(roots=[tmp_path])
    with pytest.raises(ValueError):
        targets.set_alias("项目材料", str(path))
    assert targets.resolve("打开" + name).kind not in {"open", "choose", "rewrite"}


def test_block_unapproved_paths_and_protected_aliases(tmp_path):
    allowed = tmp_path / "Desktop"
    doc = document(allowed, "方案.pdf")
    other = document(tmp_path, "隐私.pdf")
    targets = VoiceTargets(roots=[allowed])
    for name in (str(other), r"\\server\folder\材料.pdf", str(allowed / ".." / doc.name), "test.exe"):
        with pytest.raises(ValueError):
            targets.set_alias("别名", name)
    for name in ("微信", "授权", "拒绝", "取消", "退出"):
        with pytest.raises(ValueError):
            targets.set_alias(name, str(doc))


def test_homophone_and_compound_filename_only(tmp_path):
    document(tmp_path, "年报.pdf")
    targets = VoiceTargets(roots=[tmp_path])
    assert targets.resolve("打开年抱").kind == "pass"
    assert targets.resolve("打开年抱", voice=True).kind == "open"
    result = targets.resolve("打开年抱，然后总结其中的重点", voice=True)
    assert result.kind == "prepare" and result.text == "打开“年报.pdf”，然后总结其中的重点"
    assert result.token and str(tmp_path) not in result.text
    with pytest.raises(ValueError, match="取消"):
        targets.open_document(result.token, allowed=lambda: False)
    with pytest.raises(ValueError, match="失效"):
        targets.open_document(result.token)


def test_latest_after_spoken_demonstrative(tmp_path, opened):
    document(tmp_path, "第一季度报价单.xlsx", days=3)
    latest = document(tmp_path, "第二季度报价单.xlsx", days=1)
    targets = VoiceTargets(roots=[tmp_path])
    targets.open_document(targets.resolve("打开那个最新的报价单").token)
    assert opened == [(latest, "open")]
    assert targets.resolve("打开那个报价表").kind == "choose"


def test_recent_history_and_type_are_constraints(tmp_path, opened):
    yesterday = document(tmp_path, "报价表2024.xlsx", days=1)
    document(tmp_path, "报价表2026.pdf")
    targets = VoiceTargets(roots=[tmp_path])
    targets.open_document(targets.resolve("打开昨天的报价表Excel").token)
    assert opened == [(yesterday, "open")]
    assert targets.resolve("打开昨天的报价表PDF").kind == "reply"
    assert targets.resolve("打开今天的报价表Word").kind == "reply"
    yesterday_date = date.today() - timedelta(days=1)
    req = targets.resolve(f"打开{yesterday_date:%Y年%m月%d日}的报价表")
    assert req.kind == "open"


def test_no_enumeration_or_db_side_effect_for_unrelated_task(tmp_path, monkeypatch):
    state = tmp_path / "state"
    targets = VoiceTargets(state, roots=[tmp_path])
    monkeypatch.setattr(targets, "_documents", lambda *_: pytest.fail("unexpected document enumeration"))
    for prompt in ("搜三篇文章", "打开抖音", "打开微信", "这是我的命令", "取消任务"):
        assert targets.resolve(prompt, voice=True).kind == "pass"
    assert not state.exists()


def test_describe_app_alias_and_speak_it(tmp_path):
    targets = VoiceTargets(roots=[tmp_path])
    reply = targets.resolve("以后我说小绿，就是指微信。", voice=True)
    assert reply.kind == "reply" and targets.aliases() == {"小绿": "微信"}
    assert targets.resolve("打开小绿").text == "打开微信"
    assert targets.resolve("打开小律", voice=True).text == "打开微信"
    assert targets.resolve("以后我说小绿，就是指飞书").kind == "reply"
    assert targets.aliases() == {"小绿": "微信"}
    targets.resolve("以后我说蓝色，就是指cmd.exe")
    assert targets.aliases() == {"小绿": "微信"}


def test_date_and_type_only_and_last_document(tmp_path, opened):
    doc = document(tmp_path / "Documents" / "销售", "预算2026.xlsx", days=1)
    document(tmp_path / "Documents", "统计.xlsx")
    document(tmp_path / "Documents", "会议记录.docx", days=1)
    targets = VoiceTargets(roots=[tmp_path / "Documents"])
    req = targets.resolve("打开我昨天编辑过的那个 Excel", voice=True)
    assert req.kind == "open"
    targets.open_document(req.token)
    again = targets.resolve("打开刚才那个文件", voice=True)
    assert again.kind == "open"
    targets.open_document(again.token)
    assert opened == [(doc, "open"), (doc, "open")]
    assert targets.resolve("打开昨天的爱克塞尔表格", voice=True).kind == "open"
    assert targets.resolve("打开Excel", voice=True).kind == "pass"
    assert targets.resolve("打开昨天的 Excel 文件").kind == "open"


def test_only_one_level_in_workbooks_and_documents(tmp_path):
    workbooks = tmp_path / "workbooks"
    allowed = document(workbooks / "开发", "研发周报.xlsx")
    hidden = document(workbooks / "开发" / "私有", "秘密.xlsx")
    desktop = tmp_path / "Desktop"
    ignored = document(desktop / "其他", "新闻.pdf")
    targets = VoiceTargets(roots=[workbooks, desktop])
    targets.set_alias("研报", allowed)
    assert targets.resolve("打开研抱", voice=True).kind == "choose"
    for path in (hidden, ignored):
        assert targets.resolve("打开" + path.name).kind == "reply"
        with pytest.raises(ValueError):
            targets.set_alias("越界", path)
