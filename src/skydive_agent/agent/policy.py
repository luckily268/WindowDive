"""Windows reasoning policy. Zero is the runtime's unlimited step sentinel."""
from dataclasses import dataclass
import re

from ..actions.local_windows import match_windows_command
from .routing import classify, restrictions


@dataclass(frozen=True)
class Mode:
    tokens: int
    burst: int
    limit: int
    effort: str
    planning: str
    correction: str
    recall: str


MODES = {
    "speed": Mode(16384, 16, 10, "off", "off", "basic", "off"),
    "standard": Mode(65536, 12, 50, "low", "auto", "standard", "auto"),
    "deep": Mode(131072, 6, 150, "high", "on", "enhanced", "on"),
    "autonomous": Mode(262144, 8, 0, "high", "on", "standard", "on"),
}


def _mode_for(route, complex_task):
    if complex_task and route.force_plan:
        return "deep"
    if complex_task or route.recall or route.level in ("L2", "L3"):
        return "standard"
    return "speed"


def automatic_mode(goal, complex_task):
    """Estimate work from scope and dependencies. Unlimited execution is opt-in."""
    return _mode_for(classify(goal), complex_task)


def guarded_effect(command):
    """Compare dispatched effects, independent of spelling or model output format."""
    verb, args = command.verb, command.args
    if verb in ("click", "right_click", "double_click"):
        button = "right" if verb == "right_click" else str(args.get("button", "left")).lower()
        return "click", button, args.get("x"), args.get("y")
    if verb == "type":
        return "type", args.get("text")
    if verb in ("press", "hotkey"):
        keys = tuple(str(k).lower() for k in args.get("keys") or ())
        if "enter" in keys or "return" in keys:
            return ("enter",)
        if keys in (("ctrl", "v"), ("control", "v"), ("shift", "insert")):
            return ("paste",)
    return None


def can_review_at_idle(results):
    """Require an explicit reversible outcome and check the whole sequence, including earlier steps."""
    commands = [r.command for r in results if r.command.verb != "say"]
    if len(commands) < 2 or commands[-1].verb != "done" or commands[-1].args.get("text") != "待核实":
        return False
    *prep, last, _ = commands
    # A final click may commit a change. Never infer its effect from coordinates or screen motion.
    if last.verb == "type":
        text = last.args.get("text", "")
        if not text or not text.isprintable():
            return False
        if prep and prep[-1].verb == "hotkey" and prep[-1].args.get("keys") in (["ctrl", "a"], ["ctrl", "l"]):
            prep.pop()
    elif last.verb not in ("scroll", "drag"):
        return False
    return all(c.verb == "scroll" or (c.verb == "click" and c.args.get("button", "left") == "left")
               for c in prep)


class TaskPolicy:
    def __init__(self, key, goal, complex_task, *, local=None):
        self.automatic = key == "auto"
        route = classify(goal)
        if local is None:
            local = bool(match_windows_command(goal))
        self.level = "L0" if local else route.level
        self.force_plan = bool(self.automatic and not local and complex_task and route.force_plan)
        self.forbid_submit, self.sensitive = restrictions(goal)
        self.requires_submit_check = False
        self.composed = False
        # A question *about* payments has no desktop side effect. The runtime
        # enforces a no-action allowlist for this path regardless of vocabulary.
        self.text_only = route.text_only and not (local or complex_task)
        if self.automatic:
            key = "speed" if local else _mode_for(route, complex_task)
        self.key = key
        self.mode = mode = MODES[key]
        self.tool_limit = {"speed": 3, "standard": 15, "deep": 40, "autonomous": 60}[key]
        self.tool_ceiling = {"speed": 3, "standard": 50, "deep": 150, "autonomous": 0}[key]
        self.tool_progress = 0
        self.burst = mode.burst
        self.effort = mode.effort
        self.steps = self.clean = self.failures = 0
        self.plan = mode.planning == "on" or (mode.planning == "auto" and complex_task)
        self.recall = mode.recall == "on" or (mode.recall == "auto" and (
            complex_task or bool(re.search(
                r"上次|之前|刚才|继续|接着|偏好|习惯|常用|默认|记得|以前|我的|往常|照旧|平时|usual|previous|continue", goal, re.I))))
        self.archive = mode.recall != "off" and bool(re.search(
            r"历史记录|回放|之前的截图|查看历史|recall history", goal, re.I))
        if self.automatic:
            self.recall = not local and route.recall
            self.archive = not local and route.archive

    def constrain_submission(self, intent):
        """An interpretation may only tighten user constraints, never grant consent."""
        if intent in ("draft", "submit"):
            self.sensitive = True
            self.forbid_submit |= intent == "draft"
            self.requires_submit_check |= intent == "submit"

    def revise(self, update):
        """Tighten restrictions without resetting progress or granting permission."""
        draft, sensitive = restrictions(update)
        self.forbid_submit |= draft
        self.sensitive |= sensitive
        self.text_only = False
        if self.automatic and classify(update).force_plan:
            self.force_plan = self.plan = True
            self.level = "L3"
            if self.key != "deep":
                # Widen the execution window without erasing work or replenishing grants.
                self.key, self.mode = "deep", MODES["deep"]
                self.effort, self.burst = self.mode.effort, self.mode.burst
                self.tool_ceiling = max(self.tool_ceiling, self.mode.limit)

    def select_effort(self, *, planning=False, trouble=False):
        """Select for this phase only. Keep the task's budget and manual mode."""
        if not self.automatic:
            return self.effort
        if trouble or self.failures:
            return "high"
        if planning:
            return "high" if self.level == "L3" else "low"
        if self.level in ("L0", "L1"):
            return "off"
        if self.level == "L2" and not self.sensitive and self.clean >= 2:
            return "off"
        return "low"

    def allow_tool(self, calls):
        if calls < self.tool_limit:
            return True
        if not self.tool_progress or (self.tool_ceiling and calls >= self.tool_ceiling):
            return False
        expanded = self.tool_limit + max(5, self.tool_limit // 2)
        self.tool_limit = min(self.tool_ceiling, expanded) if self.tool_ceiling else expanded
        self.tool_progress = 0
        return True

    def direct_limit(self):
        # A high initial complexity estimate should not force a checkpoint after
        # just six clicks on a single target. The total task cap still applies.
        return max(self.burst, MODES["standard"].burst) if self.automatic else self.burst

    def observe(self, failed, repeated, stale):
        trouble = failed or repeated or stale
        self.clean = 0 if trouble else self.clean + 1
        self.failures = self.failures + 1 if trouble else 0
        if self.key == "autonomous":
            if trouble:
                self.burst = max(2, self.burst // 2)
                self.effort = "high"
            elif self.clean % 4 == 0:
                self.burst = min(24, self.burst + 2)
                self.effort = "low"
        return trouble and (not stale or failed or repeated or self.mode.correction == "enhanced")

    def correction_note(self):
        if not self.failures:
            return ""
        return {
            "basic": "Check the last action result before retrying.",
            "standard": "Check the latest screen and target. Change approach if blocked. Never repeat side effects.",
            "enhanced": ("Verify the active window, target and outcome against fresh evidence. Identify the failed "
                         "assumption, revise milestones and choose a different strategy. Pause if unverifiable."),
        }[self.mode.correction]
