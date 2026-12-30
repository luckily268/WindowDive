"""State projections are exercised without starting Windows or a model."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

from windows.companion import Companion, Conversation
from windows.pet_bubbles import Stack, task_progress
from windows.pet_hud import PetHUD


def test_out_of_order_card_matches_bubbles_and_hud():
    plan = dict(task_id="5", steps=["阅读 A", "阅读 B", "阅读 C", "汇总"],
                milestones=dict(ids=[11, 12, 13, 14], done=[12, 13], ready=[11]), completed=0)
    projected = task_progress(plan)
    assert projected == dict(total=4, done=[1, 2], ready=[0], step="阅读 A")
    stack = Stack()
    stack.update("task.updated", dict(task_id="5", state="active"), 1)
    stack.update("task.plan", plan, 2)
    assert "2/4" in stack.items[-1].progress
    state = NS(plan=plan, chat=NS(active=NS(started=1)), hearing=False, task_paused=False,
               task_phase=lambda: "执行中")
    label, _, fraction, _, badge = PetHUD.task_state(NS(owner=state), 3)
    assert "2/4" in badge and fraction == .5 and "阅读 A" in label
    plan["milestones"].update(done=[13], ready=[11, 12])
    assert task_progress(plan)["done"] == [2]


def test_preview_replaced_no_duplicate_history_and_controls_are_bound():
    view = object.__new__(Companion)
    view.chat = Conversation()
    view.chat.receive("task.updated", dict(task_id="x", title="标题", state="active",
                                           can_takeover=True, can_pause=True))
    view.task_paused = view.preview = False
    view.task_control = Mock(return_value=True)
    view.plan = {"task_id": "x"}
    view.receive("say.preview", {"task_id": "previous", "text": "过期"})
    assert not view.chat.active.preview
    for preview in ("你", "你好"):
        view.chat.receive("say.preview", preview)
        assert view.chat.active.preview == preview and not view.chat.active.replies
    view.chat.receive("say", "你好")
    assert not view.chat.active.preview and view.chat.active.replies == ["你好"]
    assert not view.control_task("takeover", "old")
    assert view.control_task("pause", "x", True)
    view.task_control.assert_called_once_with("task.pause", dict(task_id="x", paused=True))
    assert view.control_task("takeover", "x")
    view.task_control.assert_called_with("task.takeover", {"task_id": "x"})
    view.plan["code"] = "123"
    assert not view.control_task("takeover", "x")


def test_receipt_does_not_clear_new_input_or_unacknowledged_files():
    view = object.__new__(Companion)
    view.entry, view.draw, view.liquid = Mock(), Mock(), Mock()
    view.pending_permission = None
    view.liquid.files = ["a.xlsx"]
    view.entry.get.return_value = "new text"
    assert view.wait_for_input("one", "original", source="message", files=True)
    view.input_receipt(dict(request_id="stray", status="accepted"))
    assert view.pending_input
    view.input_receipt(dict(request_id="one", status="unknown"))
    assert view.web_draft == "original" and view.liquid.files == ["a.xlsx"]
    assert not view.pending_input
    assert view.wait_for_input("two", "original", source="message", files=True)
    view.web_draft = "new text"
    view.input_receipt(dict(request_id="two", status="accepted"))
    view.entry.delete.assert_not_called()
    assert view.web_draft == "new text" and view.liquid.files == []


def test_consent_waits_for_receipt_and_old_receipt_cannot_close_new_prompt():
    view = object.__new__(Companion)
    view.pending_permission = view.pending_input = None
    view.task_control = Mock(return_value="id")
    view.draw, view.permission_bubble = Mock(), Mock()
    view.plan = {"task_id": "t", "code": "123"}
    view.reply_permission(True)
    view.reply_permission(True)
    view.task_control.assert_called_once()
    assert "code" in view.plan
    view.plan["code"] = "321"
    view.input_receipt(dict(request_id="id", status="accepted"))
    view.permission_bubble.close.assert_not_called()
    assert view.plan["code"] == "321"
