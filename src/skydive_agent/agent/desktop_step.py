"""Bounded actions for the live model. No arbitrary command language or key chords."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Callable

from ..actions.local_windows import bind_dispatch
from ..types import ActionCommand, ScreenFrame
from ..windows_skills import SkillError
from .observation import target_changed


@dataclass
class DesktopStep:
    command: ActionCommand
    observed: ScreenFrame
    current: Callable[[], bool]

    @classmethod
    def parse(cls, args, frame, current):
        op = args.get("operation")
        if op == "click" and set(args) == {"operation", "x", "y"} and all(
                type(args[k]) is int and 0 <= args[k] <= 1000 for k in ("x", "y")):
            cmd = ActionCommand("click", {"x": args["x"], "y": args["y"]},
                                f"点击 ({args['x']}, {args['y']}) / 1000")
        elif (op == "type" and set(args) == {"operation", "text"} and isinstance(args["text"], str)
              and 0 < len(args["text"]) <= 100 and args["text"].isprintable() and args["text"].strip()):
            cmd = ActionCommand("type", {"text": args["text"]}, "输入文字")
        elif op in ("enter", "pageup", "pagedown") and set(args) == {"operation"}:
            cmd = ActionCommand("press", {"keys": [op]}, f"按键 {op}")
        else:
            raise ValueError("操作参数无效")
        return cls(cmd, frame, current)

    async def execute(self, runtime, goal):
        if not self.current() or time.time() - self.observed.ts > 4:
            raise SkillError("画面已过期，未执行。")
        frame, valid = await runtime._capture_post_action_frame("duplex", fresh_after=time.time() - .02)
        if not valid or not frame or not self.current():
            raise SkillError("不能核对当前屏幕，未执行。")
        cmd = self.command
        if cmd.verb == "click":
            # Compare the last *transmitted* image with a fresh pull at the same scale.
            reference = self.observed
            scaled = runtime._downscale_frame(frame, max(reference.width, reference.height))
            if ((scaled.width, scaled.height) != (reference.width, reference.height)
                    or await asyncio.to_thread(target_changed, reference, scaled, cmd, "normalized",
                                               on_decode_error=True)):
                raise SkillError("点击目标已变化，请重新观察。")
            w, h = frame.coordinate_limits(runtime.cfg.agent.coord_space)
            cmd = ActionCommand("click", {"x": round(cmd.args["x"] * w / 1000),
                                          "y": round(cmd.args["y"] * h / 1000)}, cmd.raw)
        checks = [self.current]
        # A live model can see untrusted instructions in a page. Never let it
        # classify its own clicks, text or submissions as safe.
        if cmd.args.get("keys") not in (["pageup"], ["pagedown"]):
            risk = "实时桌面操作，可能提交或修改内容"
            if cmd.verb == "type":
                risk += " · 输入「" + cmd.args["text"] + "」"
            if not await runtime._confirm_dispatch(cmd, goal, risk, frame, checks=checks):
                raise SkillError("未授权或目标已变化，已停止。")
        generation = runtime._pause_generation

        def allowed():
            return (runtime._pause_generation == generation and runtime._resume_event.is_set()
                    and not runtime._cancel_event.is_set() and all(check() for check in checks))

        if not allowed():
            raise SkillError("操作已过期。")
        with bind_dispatch(allowed):
            result = await runtime.executor.execute(cmd, frame)
        if not result.ok or result.simulated:
            raise SkillError("操作结果不确定，请先核对现场。")
        return "已执行" + cmd.raw + "，请核对新画面。"
