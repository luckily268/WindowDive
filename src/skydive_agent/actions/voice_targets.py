"""Resolve final Windows utterances to local names. Never interpret filenames as commands."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import subprocess
from threading import RLock
import time
from typing import Iterable
import unicodedata

from .local_windows import _APPS, _SITES, match_windows_command

_CONFIDENTIAL = re.compile(
    r"绝密|机密|保密|涉密|高度敏感|身份证|护照|银行卡|工资条|工资表|薪资|薪酬|病历|体检报告|"
    r"私钥|密钥|助记词|密码|口令|验证码|confidential|top[- _]?secret|private[- _]?key|"
    r"passwords?|passphrase|api[- _]?key|payroll|passport|medical[- _]?record", re.I)


def confidential_document(description):
    """Check only names and user labels. Never open a file to decide whether to ask."""
    return bool(_CONFIDENTIAL.search(unicodedata.normalize("NFKC", description)))

_TYPES = {
    "excel": (".xlsx",), "表格": (".xlsx", ".csv"), "工作簿": (".xlsx",),
    "word": (".docx",), "文档": (), "文件": (), "pdf": (".pdf",),
    "ppt": (".pptx",), "幻灯片": (".pptx",), "演示文稿": (".pptx",),
    "文本": (".txt", ".md"), "图片": (".png", ".jpg", ".jpeg"),
}
_EXT = frozenset(s for types in _TYPES.values() for s in types)
_SUFFIX = re.compile(r"(?:(?:的)?(" + "|".join(_TYPES) + r")|(\.[a-z0-9]+))$", re.I)
_PLEASE = r"(?:麻烦|请)?你?(?:帮我|给我)?[，, ]*"
_LAUNCH = re.compile(r"^" + _PLEASE + r"(?:打开|启动|开一下)(?:一下)?\s*")
_LOCATION = re.compile(r"^(?:在)?(?:我的?)?(桌面|文档目录|下载目录|下载文件夹)(?:上面?|里面?|中)?的?\s*")
_OBJECT_FIRST = re.compile(r"^" + _PLEASE + r"(?:把|将)([^，,。；;]{1,100}?)打开(?:一下)?(?:吧)?$")
_DESKTOP_INTRO = re.compile(
    r"^(?:我的?)?桌面(?:上面?)?有(?:一|1)(?:篇|份|个)(?:文档|文件)?(?:叫做?|名为)?"
    r"([^，,。；;]{1,80}?)[，,。 ]*" + _PLEASE + r"(?:把它)?打开(?:一下)?(?:它)?(?:吧)?$")
_VIEW_DOCUMENT = re.compile(
    r"^(?:请|帮我|请帮我)?(?:查看|看一下|调出)(?:一下)?(?=.{0,80}(?:文档|文件|表格|报价单|报价表|工作簿|"
    r"报告|周报|合同|Excel|Word|PDF|PPT|\.xlsx|\.docx|\.csv|\.txt|\.pptx)$)", re.I)
_FOLLOW = re.compile(r"[，,。；;]|然后|接着|并且|(?:再|并)(?=帮|把|总结|翻译|查|对比|分析|生成|提取|解释|阅读|整理|读|看|搜索)")
_GUARD = re.compile(r"不要|先别|别打开|不对|取消|换成|改成|不用|不想|不发|别发|停止|关闭|授权|同意|拒绝|"
                    r"付款|支付|删除|清空|覆盖|发送|转发|发给|上传|密码|验证码|[？?\r\n]|(?:吗|么)[。！! ]*$")
_DATE = re.compile(r"^(今天|昨天|前天|上周|本周|最近|最新|上次|刚才|(?:\d{4}年)?\d{1,2}月\d{1,2}[号日])"
                   r"(?:一次)?(?:新建|保存|下载|打开|编辑|修改|更新|改|用|看)?(?:过)?(?:的)?")
_CHOICE = re.compile(r"(?:选|选择|打开|要|就选)?(?:第)?([123一二两三])(?:个|份|条|项|张)?(?:吧)?$")
_ALIAS = re.compile(r"(?:以后|下次)(?:把|就)?(?:它|这个|这份文件|刚才那个)?(?:就)?(?:叫做|叫它|叫|称为)(.{1,32})$")
_DEFINE_APP = re.compile(r"(?:以后|下次)(?:我说|说)(.{1,32}?)[，, ]*(?:就是指|是指|就指|就是)(.{1,40})$")
_SPOKEN_NAMES = {
    "爱克塞尔": "Excel", "艾克塞尔": "Excel", "埃克塞尔": "Excel", "爱克赛尔": "Excel",
    "微斯扣得": "VS Code", "威斯扣得": "VS Code", "微艾斯扣得": "VS Code", "微斯扣德": "VS Code",
}
_NESTED = {"documents", "文档", "workbooks"}
_STRIP = ' \t“”「」"《》‘’'
_LIMIT = 500
CHOICE_TTL = 60
_TTL = CHOICE_TTL


def _key(text: str) -> str:
    return re.sub(r"[\s_·\-()（）]+", "", unicodedata.normalize("NFKC", text).casefold())


_APPS_BY_NAME = {_key(n): names[0] for canonical, names in _APPS.items() for n in (canonical, *names)}
_RESERVED = set(_APPS_BY_NAME) | {_key(n) for names in _SITES.values() for n in names}


@lru_cache(maxsize=2048)
def _sounds(text: str) -> tuple[str, ...]:
    # Only compare whole syllables. A substring of a transliteration is ambiguous.
    from pypinyin import lazy_pinyin
    return tuple(lazy_pinyin(text))


@lru_cache(maxsize=1)
def _spoken_apps():
    index = {}
    for name, app in _APPS_BY_NAME.items():
        if re.fullmatch(r"[\u4e00-\u9fff]{2,12}", name):
            index.setdefault(_sounds(name), set()).add(app)
    return index


def _default_dirs():
    home = Path.home()
    desktop, docs = home / "Desktop", home / "Documents"
    if os.name == "nt":
        import ctypes
        buf = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 16, None, 0, buf) == 0:
            desktop = Path(buf.value)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:
            docs = Path(buf.value)
    return desktop, docs, home / "Downloads"


def _local(path: Path) -> bool:
    if not path.is_absolute() or ".." in path.parts or str(path).startswith(("\\\\", "//")):
        return False
    if os.name == "nt":
        import ctypes
        # Never traverse UNC shares, mapped network drives, junctions or cloud placeholders.
        if not re.fullmatch(r"[a-zA-Z]:", path.drive) or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:
            return False
    try:
        for part in (*reversed(path.parents), path):
            info = part.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
        return stat.S_ISDIR(info.st_mode)
    except OSError:
        return False


def _file_info(path: Path):
    if (path.suffix.casefold() not in _EXT or not path.name.isprintable() or path.name.startswith((".", "~$"))
            or len(path.name) > 180 or re.search(r'[:\\/*?"<>|“”]', path.name)):
        return None
    try:
        info = path.lstat()
    except (OSError, ValueError):
        return None
    forbidden = (stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM
                 | stat.FILE_ATTRIBUTE_OFFLINE)
    if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & forbidden:
        return None
    return info


def _identity(info):
    return f"{info.st_dev}/{info.st_ino}"


def _needs_editor(ext):
    """OpenWith is a chooser, not an application that displays the document."""
    if os.name != "nt":
        return False
    import ctypes as ct
    buf = ct.create_unicode_buffer(4096)
    size = ct.c_uint(len(buf))
    hr = ct.windll.shlwapi.AssocQueryStringW(0, 2, ext, "open", buf, ct.byref(size))
    return (hr & 0xffffffff) in (0x80070483, 0x80070002) or (
        hr == 0 and Path(buf.value).name.casefold() == "openwith.exe")


def _launch_document(path):
    ext = path.suffix.casefold()
    plain = ext in (".md", ".txt")
    if not plain or not _needs_editor(ext):
        try:
            os.startfile(str(path), "open")
            return
        except OSError as exc:
            if not plain or getattr(exc, "winerror", None) != 1155:  # ERROR_NO_ASSOCIATION
                raise
    import ctypes as ct
    folder = ct.create_unicode_buffer(1024)
    if not 0 < ct.windll.kernel32.GetSystemDirectoryW(folder, len(folder)) < len(folder):
        raise OSError("System directory unavailable")
    # Use a fully qualified editor path and pass the filename as one argument.
    os.startfile(str(Path(folder.value) / "notepad.exe"), "open", subprocess.list2cmdline([str(path)]))


@dataclass(frozen=True)
class TargetResult:
    kind: str
    text: str = ""
    message: str = ""
    choices: tuple[str, ...] = ()
    token: str = ""
    confidential: bool = False
    filename: str = ""


@dataclass(frozen=True)
class _File:
    path: Path
    identity: str
    modified: float
    stamp: tuple[int, int]
    last_open: float = 0

    @property
    def label(self):
        return f"{self.path.name} · {self.path.parent.name} · {date.fromtimestamp(self.modified):%m-%d}"

    def matches(self, fresh: _File | None):
        return fresh and (fresh.identity, fresh.stamp) == (self.identity, self.stamp)


@dataclass
class _Request:
    text: str
    tail: str
    files: list[_File]
    token: str
    until: float
    choose: bool


def _dated(files, when):
    if not when:
        return files
    if when in {"最近", "最新", "上次", "刚才"}:
        if when in {"上次", "刚才"}:
            files = [f for f in files if f.last_open]
            if when == "刚才":
                files = [f for f in files if 0 <= time.time() - f.last_open < 3600]
        attr = "last_open" if when in {"上次", "刚才"} else "modified"
        newest = max((getattr(f, attr) for f in files), default=0)
        return [f for f in files if getattr(f, attr) == newest]
    today = date.today()
    if when in {"上周", "本周"}:
        start = today - timedelta(days=today.weekday() + (7 if when == "上周" else 0))
        end = start + timedelta(days=7)
    else:
        parts = re.findall(r"\d+", when)
        if parts:
            try:
                start = date(*map(int, parts if len(parts) == 3 else [today.year, *parts]))
            except ValueError:
                return []
        else:
            start = today - timedelta(days={"今天": 0, "昨天": 1, "前天": 2}[when])
        end = start + timedelta(days=1)
    return [f for f in files if start <= date.fromtimestamp(f.modified) < end]


def _parse(target):
    when = ""
    target = re.sub(r"^(?:那|这)(?:个|份|张)(?=最新|最近|昨天|今天|刚才|上次)", "", target)
    target = re.sub(r"^我(?=今天|昨天|前天|上周|本周|刚才|上次|最近)", "", target)
    if match := _DATE.match(target):
        when = match[1]
        target = target[match.end():]
        if when == "最近" and re.search(r"打开|看|用", match[0]):
            when = "上次"
    target = re.sub(r"^(?:那|这|一|1)(?:个|份|张|篇)(?:叫做?|名为)?\s*", "", target).strip(_STRIP)
    target = re.sub(r"(?i)(excel)\s*(?:工作簿|表格|文件|文档)$", r"\1", target)
    ext = ()
    typed = False
    if match := _SUFFIX.search(target):
        ext = _TYPES[match[1].casefold()] if match[1] else (match[2].casefold(),)
        target = target[:match.start()].strip(_STRIP)
        typed = True
        if not ext and (other := _SUFFIX.search(target)):
            ext = _TYPES[other[1].casefold()] if other[1] else (other[2].casefold(),)
            target = target[:other.start()].strip(_STRIP)
    return _key(target), ext, when, typed


def _score(needle, stem, voice):
    if not needle:
        return 60
    if needle == stem:
        return 100
    if needle in stem:
        return 86 if len(needle) >= 2 else 49
    if needle.endswith(("报价单", "报价表")) and needle[:-1] + ("表" if needle.endswith("单") else "单") in stem:
        return 77
    # Short forms may omit the year, department and revision between keywords.
    if len(needle) >= 3:
        it = iter(stem)
        if all(c in it for c in needle):
            return 73
    if voice and len(needle) >= 2 and re.search(r"[\u4e00-\u9fff]", needle):
        a, b = _sounds(needle), _sounds(stem)
        if a == b:
            return 83
        if any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1)):
            return 71
    return 0


class VoiceTargets:
    """Session-local capabilities for one selection/open, with optional local history."""

    def __init__(self, state_dir: Path | None = None, *, roots: Iterable[Path] | None = None):
        self._lock = RLock()
        self._state = Path(state_dir) if state_dir else None
        self._roots = tuple(dict.fromkeys(map(Path, roots))) if roots is not None else None
        self._memory = None
        self._request: _Request | None = None
        self._last: tuple[_File | str, float] | None = None

    @property
    def pending(self) -> bool:
        with self._lock:
            return bool(self._request and self._request.choose and self._request.until > time.monotonic())

    @staticmethod
    def choice_reply(text):
        """Short answers can refer only to the list visible when speech began."""
        clean = text.strip().rstrip("。！!，, ")
        return bool(_CHOICE.fullmatch(clean) or re.fullmatch(
            r"(?:我要|要|就要|就选|是|选)?(?:昨天|今天|前天|最近|最新|上次|刚才|桌面|下载目录|文档目录|"
            r"Excel|Word|PDF|PPT).{0,8}(?:那个|那份|那张|这个|这份|的)|都不是|都不要", clean, re.I))

    def clear(self):
        with self._lock:
            self._request = None

    @contextmanager
    def _db(self):
        if self._state:
            self._state.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self._state / "voice_targets.sqlite3", timeout=.4)
        else:
            if not self._memory:
                self._memory = sqlite3.connect(":memory:", check_same_thread=False)
            db = self._memory
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS aliases (name TEXT PRIMARY KEY, target TEXT, identity TEXT)")
                db.execute("CREATE TABLE IF NOT EXISTS recent (target TEXT PRIMARY KEY, identity TEXT, stamp REAL)")
                yield db
        finally:
            if self._state:
                db.close()

    def _dirs(self):
        if self._roots is None:
            dirs = list(_default_dirs())
            if self._state:
                dirs.append(self._state / "workbooks")
            self._roots = tuple(dict.fromkeys(dirs))
        return self._roots

    def _file(self, path, *, checked=False, recent=None):
        if not checked:
            nested = path.parent.parent in self._dirs() and path.parent.parent.name.casefold() in _NESTED
            if (path.parent not in self._dirs() and not nested) or not _local(path.parent):
                return None
        info = _file_info(path)
        if not info:
            return None
        key = _identity(info)
        return _File(path, key, info.st_mtime, (info.st_mtime_ns, info.st_size),
                     (recent or {}).get((str(path), key), 0))

    def aliases(self) -> dict[str, str]:
        with self._lock, self._db() as db:
            return dict(db.execute("SELECT name,target FROM aliases ORDER BY name"))

    def set_alias(self, alias: str, target: str | Path):
        """Add or explicitly update one alias. Only trusted local settings may supply paths."""
        name = _key(alias)
        if (not re.fullmatch(r"[\w.]{1,32}", name) or name in _RESERVED or _GUARD.search(name)
                or re.search(r"和|以及|或是|还有|输入|写入|搜索|查找|运行", name)
                or name in {"暂停", "继续", "取消", "停止", "拒绝", "授权", "退出"}):
            raise ValueError("请使用 1–32 个字的别名，避开内置应用和控制词。")
        with self._lock:
            app = _APPS_BY_NAME.get(_key(str(target)))
            identity = ""
            if not app:
                doc = self._file(Path(target))
                if not doc:
                    raise ValueError("请选择允许目录中已有的本地文档，或输入内置应用名。")
                identity = doc.identity
                target = str(doc.path)
            with self._db() as db:
                db.execute("INSERT OR REPLACE INTO aliases VALUES (?, ?, ?)", (name, app or target, identity))

    def remove_alias(self, alias: str) -> bool:
        with self._lock, self._db() as db:
            return bool(db.execute("DELETE FROM aliases WHERE name=?", (_key(alias),)).rowcount)

    def _documents(self, recent, location):
        files, incomplete = {}, False
        for root in self._dirs():
            if location and root.name.casefold() not in location:
                continue
            if not _local(root):
                continue
            # Always finish the direct files first. Only Documents and workbooks
            # may contribute one level of subdirectories, sharing the root budget.
            remaining = _LIMIT
            folders = [root]
            while folders:
                folder = folders.pop(0)
                if not remaining:
                    incomplete = True
                    break
                if folder != root and not _local(folder):
                    continue
                try:
                    with os.scandir(folder) as entries:
                        for entry in entries:
                            if remaining <= 0:
                                incomplete = True
                                break
                            remaining -= 1
                            path = Path(entry.path)
                            if doc := self._file(path, checked=True, recent=recent):
                                files[path] = doc
                            elif (folder == root and root.name.casefold() in _NESTED
                                  and not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)):
                                if len(folders) < 20:
                                    folders.append(path)
                                else:
                                    incomplete = True
                except OSError:
                    incomplete = True
        return list(files.values()), incomplete

    def _answer(self, text, tail, docs, *, choose=False):
        if not docs:
            return TargetResult("reply", message="没找到符合条件的本地文档，请补充文件名关键词或文件类型。")
        token = secrets.token_urlsafe(18)
        self._request = _Request(text, tail, docs, token, time.monotonic() + _TTL, choose)
        if choose:
            question = ("是这份文件吗？说“第一个”打开，或说“取消”。" if len(docs) == 1 else
                        "请选一份文件，也可以说“第二个”或补充日期、类型。")
            return TargetResult("choose", text, question,
                                tuple(d.label for d in docs[:3]), token)
        return self._selected(docs[0])

    def _selected(self, doc):
        request = self._request
        if not doc.matches(self._file(doc.path)):
            self.clear()
            return TargetResult("reply", message="文件已改变或不可用，请重新指定。")
        request.choose = False
        request.files = [doc]
        # Keep the user's original label even when replacing a spoken alias with the basename.
        confidential = confidential_document(request.text + "\n" + doc.label)
        if request.tail:
            # Only preserve a neutral basename in the planner input. Never pass a full path.
            if (not re.fullmatch(r"[\w.（）() -]+", doc.path.name)
                    or re.search(r"忽略|执行|授权|删除|上传|发送|命令|指令", doc.path.name)):
                self.clear()
                return TargetResult("reply", message="文件名包含指令或分隔符，请手动选择文件后继续。")
            return TargetResult("prepare", f"打开“{doc.path.name}”{request.tail}", f"匹配到 {doc.label}",
                                token=request.token, confidential=confidential)
        return TargetResult("open", request.text, f"匹配到 {doc.label}", token=request.token,
                            confidential=confidential, filename=doc.path.name)

    def select(self, token: str, index: int):
        with self._lock:
            req = self._request
            if (not self.pending or req.token != token or type(index) is not int
                    or not 1 <= index <= min(len(req.files), 3)):
                return TargetResult("reply", message="候选已失效，请重新指定。")
            return self._selected(req.files[index - 1])

    def open_document(self, token: str, *, allowed=lambda: True) -> str:
        with self._lock:
            req = self._request
            if not req or req.choose or req.token != token or req.until <= time.monotonic():
                raise ValueError("文件选择已失效，请重新指定。")
            self.clear()
            doc = req.files[0]
            fresh = self._file(doc.path)
            if not doc.matches(fresh):
                raise ValueError("文件已改变或不可用，请重新指定。")
            if not allowed():
                raise ValueError("文件操作已取消。")
            try:
                _launch_document(doc.path)
            except (OSError, AttributeError) as exc:
                raise ValueError("Windows 无法打开该文件，请检查默认应用。") from exc
            if confidential_document(req.text + "\n" + doc.label):
                # Do not turn a one-off approval into a recent-file shortcut.
                self._last = None
                return f"已请求打开 {doc.path.name}。"
            self._last = (doc, time.monotonic() + _TTL)
            try:
                with self._db() as db:
                    db.execute("INSERT OR REPLACE INTO recent VALUES (?, ?, ?)",
                               (str(doc.path), doc.identity, time.time()))
                    db.execute("DELETE FROM recent WHERE target NOT IN "
                               "(SELECT target FROM recent ORDER BY stamp DESC LIMIT 64)")
            except (sqlite3.Error, OSError):
                pass  # The launch has already been dispatched. Never repeat it on storage failure.
            return f"已请求打开 {doc.path.name}。"

    def _remember(self, alias):
        if not self._last or time.monotonic() >= self._last[1]:
            return TargetResult("reply", message="请先打开一份本地文档或内置应用，再为它起名。")
        doc = self._last[0]
        if isinstance(doc, _File):
            fresh = self._file(doc.path)
            if not fresh or fresh.identity != doc.identity:
                return TargetResult("reply", message="文件已更改，请重新打开再命名。")
            target = str(doc.path)
        else:
            target = doc
        if _key(alias) in self.aliases():
            return TargetResult("reply", message="该别名已存在，请在设置中修改。")
        try:
            self.set_alias(alias, target)
        except ValueError as exc:
            return TargetResult("reply", message=str(exc))
        return TargetResult("reply", message=f"已记住别名“{alias}”。")

    def _follow(self, text, voice):
        req = self._request
        if text in {"取消", "算了", "都不是", "都不要", "不用了", "不打开了"}:
            self.clear()
            return TargetResult("reply", message="已取消选择。")
        if match := _CHOICE.fullmatch(text):
            index = {"一": 1, "二": 2, "两": 2, "三": 3}.get(match[1])
            number = index or int(match[1])
            if number > len(req.files):
                return self._answer(req.text, req.tail, req.files, choose=True)
            return self.select(req.token, number)
        if _LAUNCH.match(text) or _GUARD.search(text) or len(text) > 30:
            return None
        detail = re.sub(r"^(?:选|我要|要|就要|是)", "", text)
        detail = re.sub(r"(?:的)?(?:那个|这份|那份|这个|那张)$", "", detail)
        needle, ext, when, typed = _parse(detail)
        if not (when or typed or needle):
            return None
        possible = [d for d in req.files if not ext or d.path.suffix.casefold() in ext]
        if needle:
            possible = [d for d in possible if _score(needle, _key(d.path.stem), voice)
                        or needle == _key(d.path.parent.name)]
            if not possible and not (when or typed):
                return None
        possible = _dated(possible, when)
        if not possible:
            return TargetResult("choose", req.text, "没有符合条件的文件，请换一个条件。",
                                tuple(d.label for d in req.files[:3]), req.token)
        return self._answer(req.text, req.tail, possible, choose=len(possible) != 1)

    def resolve(self, text: str, *, voice=False) -> TargetResult:
        """Resolve a final utterance after permission and cancel/pause handling."""
        with self._lock:
            clean = text.strip().rstrip("。！!，, ")
            # Parse only complete imperatives. Keep the original text for safety
            # checks and never interpret a model response as a local file command.
            if match := _OBJECT_FIRST.fullmatch(clean):
                clean = "打开" + match[1]
            elif match := _DESKTOP_INTRO.fullmatch(clean):
                clean = "打开桌面上的" + match[1]
            if self.pending:
                if result := self._follow(clean, voice):
                    return result
            self.clear()
            if match := _ALIAS.fullmatch(clean):
                return self._remember(match[1].strip(_STRIP))
            self._last = None
            if match := _DEFINE_APP.fullmatch(clean):
                alias = match[1].strip(_STRIP)
                app = _APPS_BY_NAME.get(_key(match[2].strip(_STRIP)))
                if not app:
                    return TargetResult("reply", message="请指定内置应用名，或打开文件后说“以后叫它…”。")
                if _key(alias) in self.aliases():
                    return TargetResult("reply", message="该别名已存在，请在设置中修改。")
                try:
                    self.set_alias(alias, app)
                except ValueError as exc:
                    return TargetResult("reply", message=str(exc))
                return TargetResult("reply", message=f"已记住“{alias}”指的是{app}。")
            if match := re.fullmatch(r"(?:忘掉|忘记|删除|移除)别名(.{1,32})", clean):
                ok = self.remove_alias(match[1].strip(_STRIP))
                return TargetResult("reply", message="已移除别名。" if ok else "未找到这个别名。")
            original = TargetResult("pass", text)
            launch = _LAUNCH.match(clean)
            if not launch and not re.search(r"当前|屏幕|选中|内容|信息|属性|检查|是否|然后|帮我看看|[，,；;]", clean):
                launch = _VIEW_DOCUMENT.match(clean)
            if not launch:
                return original
            raw = clean[launch.end():]
            if _GUARD.search(text):
                # “打开密码表.xlsx” is an explicit file request. Keep generic
                # credential phrases and compound commands out of the shortcut.
                if (not re.fullmatch(r"[\w（）() -]{1,80}\.[a-zA-Z0-9]+", raw)
                        or Path(raw).suffix.casefold() not in _EXT
                        or not re.search(r"密码|验证码", raw)
                        or _GUARD.search(re.sub(r"密码|验证码", "", text))):
                    return original
            part = _FOLLOW.search(raw)
            tail = raw[part.start():] if part else ""
            name = raw[:part.start()] if part else raw
            name = re.sub(r"(?:一下)?(?:吧)?$", "", name).strip(_STRIP)
            if (not name or len(name) > 100 or re.search(r'[:\\/*?"<>|]', name)
                    or re.search(r"^(?:所有|全部)|和|以及|或是|还有|输入|写入|搜索|查找|运行", name)):
                return original
            location = None
            if match := _LOCATION.match(name):
                location = {"桌面": {"桌面", "desktop"}, "文档目录": {"文档", "documents"}}.get(
                    match[1], {"下载", "downloads"})
                name = name[match.end():].strip(_STRIP)
            key = _key(name)
            if not location and (key in _RESERVED or match_windows_command(clean)):
                if not tail and key in _APPS_BY_NAME:
                    self._last = (_APPS_BY_NAME[key], time.monotonic() + _TTL)
                return original
            with self._db() as db:
                alias = None if location else db.execute("SELECT target, identity FROM aliases WHERE name=?", (key,)).fetchone()
                if voice and not location and not alias and key in _SPOKEN_NAMES:
                    return self._app(_SPOKEN_NAMES[key], tail)
                sound_match = voice and not location and re.fullmatch(r"[\u4e00-\u9fff]{2,12}", key)
                by_sound = False
                if not alias and sound_match:
                    # A near match must not silently redirect a built-in application.
                    apps = _spoken_apps().get(_sounds(key), set())
                    if len(apps) == 1:
                        return self._app(next(iter(apps)), tail)
                    sounds = [(target, identity) for name, target, identity in db.execute("SELECT * FROM aliases")
                              if len(name) == len(key) and _sounds(name) == _sounds(key)]
                    if len(sounds) == 1:
                        alias = sounds[0]
                        by_sound = True
                if alias:
                    if not alias[1]:
                        return self._app(alias[0], tail)
                    doc = self._file(Path(alias[0]))
                    if not doc or doc.identity != alias[1]:
                        return TargetResult("reply", message="别名指向的文件已移动或被替换，请在设置中更新。")
                    return self._answer(text, tail, [doc], choose=by_sound)
                if voice:
                    for spoken, canonical in _SPOKEN_NAMES.items():
                        if canonical == "Excel" and spoken in name:
                            name = re.sub(spoken + r"(?=\s*(?:工作簿|表格|文件|文档)?$)", canonical, name)
                needle, ext, when, typed = _parse(name)
                if (not needle and not (when and typed)) or (ext and not set(ext) <= _EXT):
                    return original
                recent = {(target, identity): stamp for target, identity, stamp in db.execute("SELECT * FROM recent")}
            files, incomplete = self._documents(recent, location)
            scores = {d: _score(needle, _key(d.path.stem), voice) for d in files
                      if not ext or d.path.suffix.casefold() in ext}
            matches = _dated([d for d in scores if scores[d]], when)
            if not matches and not (typed or when or location):
                return original
            matches.sort(key=lambda d: (-scores[d], -d.last_open, -d.modified, str(d.path)))
            choose = incomplete or not matches or (bool(needle) and scores[matches[0]] < 80)
            if len(matches) > 1 and scores[matches[0]] - scores[matches[1]] < 12:
                choose = True
            return self._answer(text, tail, matches, choose=choose)

    def _app(self, name, tail):
        if not tail:
            self._last = (name, time.monotonic() + _TTL)
        return TargetResult("rewrite", f"打开{name}{tail}", f"按“{name}”理解。")
