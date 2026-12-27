"""Shared redaction for web evidence."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit, urlunsplit


def capture_name(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{24}\.png", value))


def capture_session(value):
    return isinstance(value, str) and bool(re.fullmatch(
        r"desktop|s_[a-f0-9]{16}|[0-9]{8}-[0-9]{6}-[a-f0-9]{6}", value))


def capture_path(record, root):
    name = record.get("file")
    session = record.get("capture_session")
    if root and capture_session(session) and capture_name(name):
        return root / session / "evidence" / name


@contextmanager
def workbook_image(query, evidence, root, workspace):
    """Bridge only the approved, task-owned PNG into the restricted Excel workspace."""
    from ..windows_skills import SkillError
    request = json.loads(query)
    args = request["arguments"]
    source = Path(args["image_path"])
    # Preserve native Excel handling for relative paths and workbook subdirectories.
    # Only the brokered copy of an external capture requires task ownership.
    if not source.is_absolute() or source.is_relative_to(workspace):
        yield query
        return
    record = next((r for r in evidence if capture_path(r, root) == source), None)
    if not record:
        raise SkillError("只能插入当前任务登记的截图或工作簿目录内的图片。")
    try:
        if (source.resolve(strict=True) != root.resolve() / record["capture_session"] / "evidence" / record["file"]
                or source.stat().st_size > 48 * 1024**2):
            raise SkillError("截图路径已变化或文件过大，请重新采集。")
        data = source.read_bytes()
    except OSError as exc:
        raise SkillError("无法读取已登记的截图，请重新采集。") from exc
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or sha256(data).hexdigest() != record["sha256"]:
        raise SkillError("截图内容已变化，请重新采集。")
    with TemporaryDirectory(prefix="capture-", dir=workspace) as folder:
        staged = Path(folder) / record["file"]
        staged.write_bytes(data)
        args["image_path"] = str(staged)
        yield json.dumps(request, ensure_ascii=False)


def capture_context(record, root, verifier):
    """Reconstruct only app-owned paths. Never interpret a checkpoint as an arbitrary path."""
    info = {"source": record["source"], "file": str(capture_path(record, root) or record["file"])}
    summarize = getattr(verifier, "capture_summary", None)
    if summarize:
        info["observations"] = summarize(record)
    return info


def public_source(url):
    try:
        p = urlsplit(url)
        if p.scheme in ("http", "https") and p.hostname and not p.username and not p.password:
            return urlunsplit((p.scheme, p.netloc, p.path, "", ""))
    except ValueError:
        pass
    return ""
