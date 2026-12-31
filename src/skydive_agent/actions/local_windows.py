"""Exact Windows commands. Only fixed application names, URLs and media keys leave this module."""
from __future__ import annotations

import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar

from ..types import ActionCommand


# A guard follows this dispatch into asyncio.to_thread, never a later command.
_dispatch_check = ContextVar("windive_dispatch_check", default=None)


@contextmanager
def bind_dispatch(check, *, pointer_guard=None):
    token = _dispatch_check.set((check, pointer_guard))
    try:
        yield
    finally:
        _dispatch_check.reset(token)


def check_dispatch(*, pointer_started=False):
    guards = _dispatch_check.get()
    if guards is None:
        return
    check, pointer_guard = guards
    # A button press can legitimately give focus to a different window.
    # Cancellation and approval checks still apply throughout the gesture.
    if ((check is not None and not check()) or
            (not pointer_started and pointer_guard is not None and not pointer_guard())):
        raise RuntimeError("dispatch_target_changed")


class LocalWindowsCommand(ActionCommand):
    """One complete user instruction, not a predicted action in a longer plan."""

    @property
    def display_name(self) -> str:
        if self.verb == "hotkey":
            if self.args["keys"] == ["win", "tab"]:
                return "打开任务视图"
            return "打开系统截图工具"
        if self.verb == "close_current_tab":
            return "关闭当前浏览器标签页"
        if self.verb == "press":
            return _KEYS[self.args["keys"][0]][0]
        name = self.args["text"]
        return _APPS.get(name, _SITES.get(name, (name,)))[0]


_APPS = {
    "Notepad": ("记事本", "备忘录", "notepad"),
    "Calculator": ("计算器", "calculator", "calc"),
    "Explorer": ("文件资源管理器", "资源管理器", "文件管理器", "file explorer", "explorer"),
    "Paint": ("画图", "画图工具", "画板", "paint", "mspaint"),
    "Settings": ("系统设置", "设置", "windows设置", "settings", "windows settings"),
    "Control Panel": ("控制面板", "control panel"),
    "Task Manager": ("任务管理器", "task manager"),
    "Microsoft Edge": ("edge", "edge浏览器", "微软浏览器", "microsoft edge", "浏览器", "browser"),
    "Google Chrome": ("chrome", "谷歌浏览器", "chrome浏览器", "google chrome"),
    "Firefox": ("火狐", "火狐浏览器", "firefox"),
    "Visual Studio Code": ("vs code", "vscode", "visual studio code"),
    "Excel": ("Excel", "Microsoft Excel"),
    "WINWORD": ("Word", "Microsoft Word"),
    "POWERPNT": ("PowerPoint", "Microsoft PowerPoint", "PPT"),
    "WeChat": ("微信", "wechat"),
    "QQ": ("qq",),
    "Feishu": ("飞书", "feishu"),
    "DingTalk": ("钉钉", "dingtalk"),
    "Douyin": ("抖音", "抖音客户端", "抖音电脑版", "抖音桌面版", "douyin"),
}
_SITES = {
    "https://github.com": ("github",),
    "https://www.baidu.com": ("百度", "百度首页", "baidu"),
    "https://www.bilibili.com": ("b站", "哔哩哔哩", "bilibili"),
    "https://www.google.com": ("谷歌搜索", "google"),
    "https://www.douyin.com": ("抖音网页版", "抖音官网", "抖音网页", "网页版抖音", "douyin web"),
    "https://www.youtube.com": ("youtube", "油管"),
}
_KEYS = {
    "pagedown": ("向下翻页", "往下翻一页", "向下翻一页", "向下滚动一页", "page down"),
    "pageup": ("向上翻页", "往上翻一页", "向上翻一页", "向上滚动一页", "page up"),
    "volume_up": ("调高音量", "增大音量", "音量加", "音量调高", "音量加大", "声音大一点", "音量大一点", "把音量调大一点", "调大音量", "volume up"),
    "volume_down": ("调低音量", "减小音量", "音量减", "音量调低", "音量减小", "声音小一点", "音量小一点", "把音量调小一点", "调小音量", "volume down"),
    "volume_mute": ("切换静音", "切换静音模式", "toggle mute"),
    "play_pause": ("切换播放暂停", "播放或暂停", "play pause", "toggle playback"),
    "media_next": ("下一首", "下一曲", "切到下一首", "next track"),
    "media_prev": ("上一首", "上一曲", "切到上一首", "previous track"),
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    # ASR can insert spaces at script boundaries, e.g. "打开 VS Code".
    text = re.sub(r"(?<=[一-鿿])\s+|\s+(?=[一-鿿])", "", text)
    return " ".join(text.split()).rstrip("。.! ").strip()


_OPEN = {
    _normalize(alias): (verb, value)
    for verb, table in (("open_app", _APPS), ("open_url", _SITES))
    for value, aliases in table.items() for alias in aliases
}
_MEDIA = {_normalize(alias): key for key, aliases in _KEYS.items() for alias in aliases}
_PREFIX = re.compile(r"^(?:(?:麻烦|请)(?:你)?(?:帮我|给我)?|帮我|给我|please )[,，]?\s*")
_LAUNCH = re.compile(r"^(?:(?:打开|启动|开启)(?:一下)?|开一下|(?:open|launch|start) (?:the )?)")


def _instruction(text: str) -> str:
    text = _PREFIX.sub("", _normalize(text), count=1)
    return re.sub(r"(?:一下)?(?:吧)?(?:,?谢谢)?$", "", text).strip()


_TAB_CLOSE = re.compile(
    r"(?:关闭|关掉|关上|关)(?:一下)?(?:当前|这个|此|本|正在使用的)?(?:浏览器(?:中|里)?的?)?"
    r"(?:当前|这个|此|选中的?)?(?:标签页?|选项卡|网页)"
    r"|close (?:the )?(?:(?:current|active|this) )?(?:browser )?tab"
)


def tab_close_intent(text: str) -> str | None:
    instruction = _instruction(text)
    if _TAB_CLOSE.fullmatch(instruction):
        return "close_current_tab"
    # Unclear/compound tab closes must never fall through to a general GUI
    # planner that could close a window, send another shortcut or kill an app.
    if re.search(r"(?:关|关闭|关掉|关上|合上).{0,35}(?:标签|选项卡|网页)|(?:标签页?|选项卡).{0,18}关|\bclose\b.{0,40}\btabs?\b", instruction):
        return "ambiguous_tab_close"
    return None


def match_windows_command(text: str) -> LocalWindowsCommand | None:
    """Reject paths, arbitrary arguments, negation, questions and compound goals."""
    if not text or len(text) > 100 or "\n" in text or "\r" in text:
        return None
    instruction = _instruction(text)
    if tab_close_intent(text) == "close_current_tab":
        return LocalWindowsCommand("close_current_tab", {}, "close_current_tab")
    if instruction in {"打开截图工具", "打开系统截图工具"}:
        return LocalWindowsCommand("hotkey", {"keys": ["win", "shift", "s"]}, "hotkey win+shift+s")
    if instruction in {"任务视图", "打开任务视图", "显示任务视图", "查看已打开的窗口", "查看所有窗口", "win+tab"}:
        return LocalWindowsCommand("hotkey", {"keys": ["win", "tab"]}, "hotkey win+tab")
    if key := _MEDIA.get(instruction):
        return LocalWindowsCommand("press", {"keys": [key]}, f"press {key}")
    launch = _LAUNCH.match(instruction)
    if launch and (target := _OPEN.get(instruction[launch.end():])):
        verb, value = target
        return LocalWindowsCommand(verb, {"text": value}, f'{verb} "{value}"')
    return None


def defer_windows_partial(text: str) -> bool:
    """Don't launch an app twice or act on the start of a compound/negative request."""
    instruction = _instruction(text)
    return (
        bool(re.search(r"关|标签|选项卡|\bclose\b", instruction))
        or bool(_LAUNCH.search(instruction))
        or bool(re.search(r"打开|启动|开启|开一下|\b(?:open|launch|start)\b", instruction))
        or not instruction
        or any(alias.startswith(instruction) for alias in _MEDIA)
    )
