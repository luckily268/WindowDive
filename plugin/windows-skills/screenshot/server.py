from skydive_agent.desktop_skills import InputError, serve
from skydive_agent.native_capture import capture, deliver


def screenshot(query):
    mode = {"主屏": "primary", "窗口": "window"}.get(query.strip())
    if not mode:
        raise InputError("请指定主屏或窗口。")
    return deliver(capture(mode))


if __name__ == "__main__":
    serve("screenshot", screenshot)
