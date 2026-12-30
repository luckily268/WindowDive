"""Isolated Windows accessibility reads, limited to a user-selected source."""
import itertools
import json
import sys
import time


LIMIT = 12000


def selection(control, target, browser):
    """Only the focused text range. Never copy, inspect Value, or read an entire editor."""
    if not control or control.IsPassword or control.IsOffscreen:
        return ""
    role = control.ControlTypeName
    if role not in ("DocumentControl", "TextControl", "EditControl"):
        return ""
    if browser and role == "EditControl":
        return ""
    owner = control
    for _ in range(24):
        if not owner or owner.IsPassword or owner.IsOffscreen:
            return ""
        if browser and owner.ControlTypeName in ("EditControl", "ComboBoxControl"):
            return ""
        if owner.NativeWindowHandle == target[0] and owner.ProcessId == target[1]:
            break
        owner = owner.GetParentControl()
    else:
        return ""
    ranges = control.GetTextPattern().GetSelection()
    if len(ranges) != 1:
        return ""
    text = ranges[0].GetText(LIMIT + 1)
    return text.strip() if len(text) <= LIMIT else ""


def page_text(root):
    """Collect rendered page text in document order, ignoring chrome and form fields."""
    stack = [(root, False, 0)]
    lines, seen = [], set()
    deadline = time.monotonic() + 1.5
    size = 0
    for _ in range(1100):
        if not stack:
            break
        if time.monotonic() > deadline:
            return ""
        item, document, depth = stack.pop()
        role = item.ControlTypeName
        if item.IsPassword or role in ("EditControl", "ComboBoxControl"):
            continue
        if role == "DocumentControl":
            if item.IsOffscreen:
                continue
            document = True
        if document and role in ("TextControl", "HeadingControl", "HyperlinkControl") and not item.IsOffscreen:
            text = item.Name.strip()
            box = item.BoundingRectangle
            key = text, box.top, box.left
            if text and box.right > box.left and box.bottom > box.top and key not in seen:
                size += len(text) + 1
                if size > LIMIT:
                    return ""
                lines.append(text)
                seen.add(key)
                continue
        if depth < 32:
            children = list(itertools.islice(item.GetChildren(), 201))
            if len(children) > 200:
                return ""
            stack.extend((child, document, depth + 1) for child in reversed(children))
    if stack:
        return ""
    return "\n".join(lines)


def read(target, scope, browser):
    import uiautomation as auto
    from ..actions.tab_target import foreground_target

    if foreground_target(browser_only=browser) != target:
        return ""
    if scope == "selection":
        text = selection(auto.GetFocusedControl(), target, browser)
    elif scope == "page" and browser:
        root = auto.ControlFromHandle(target[0])
        text = page_text(root) if root and root.ProcessId == target[1] else ""
    else:
        return ""
    return text if foreground_target(browser_only=browser) == target else ""


if __name__ == "__main__":
    try:
        window, scope, browser = json.loads(sys.stdin.buffer.readline())
        data = read(tuple(window), scope, browser)
    except Exception:
        data = ""
    sys.stdout.buffer.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))
