"""Shared redaction for web evidence."""
import re
from urllib.parse import urlsplit, urlunsplit


def capture_name(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{24}\.png", value))


def capture_session(value):
    return isinstance(value, str) and bool(re.fullmatch(
        r"desktop|s_[a-f0-9]{16}|[0-9]{8}-[0-9]{6}-[a-f0-9]{6}", value))


def capture_context(record, root, verifier):
    """Reconstruct only app-owned paths. Never interpret a checkpoint as an arbitrary path."""
    name = record["file"]
    session = record.get("capture_session")
    if root and capture_session(session) and capture_name(name):
        name = str(root / session / "evidence" / name)
    info = {"source": record["source"], "file": name}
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
