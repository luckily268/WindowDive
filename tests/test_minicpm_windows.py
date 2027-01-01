"""Windows ModelBest settings, consent and restart. No device access or cloud requests."""

import io
import json
import queue
import sys
from unittest.mock import Mock

import pytest

from windows import liquid_panel
from windows import miniskydive_win as win


def settings(**changes):
    return dict({
        "url": "https://api.deepseek.com", "model": "deepseek-flash", "dialect": "deepseek",
        "token": "", "asr_mode": "local", "asr_api_key": "", "virtual_cursor": True,
        "device_target": "windows", "minicpm_enabled": True, "minicpm_api_key": "modelbest-example",
    }, **changes)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(win, "_win_settings_path", lambda: tmp_path / "settings.json")
    monkeypatch.setattr(win, "_protect", lambda b, *, decrypt=False: b[::-1])
    app = object.__new__(win.MiniSkydiveWindowsClient)
    app.ws_url = "ws://127.0.0.1:8790/v1/session"
    app.live_on = app.standby = app._want_standby = False
    app.ui_queue = queue.Queue()
    app._push_settings_to_backend = Mock(return_value=(True, ""))
    app._post_net = Mock()
    app._apply_live_state = Mock()
    return app


def save(client, data):
    client._save_panel_settings(data)
    while True:
        kind, value = client.ui_queue.get(timeout=3)
        if kind == "saved":
            return value


@pytest.mark.parametrize('available', [True, False])
def test_panel_shortcut_never_activates_microphone(client, available):
    user = Mock()
    user.RegisterHotKey.return_value = available
    client.stop_flag = Mock()
    client.stop_flag.wait.side_effect = [False, True]

    def peek(msg, *_):
        msg._obj.wParam = 1
        return True

    user.PeekMessageW.side_effect = peek
    client._panel_shortcut(user)
    user.RegisterHotKey.assert_called_once_with(None, 1, 0x4006, 0x77)
    assert client.ui_queue.get_nowait() == (('tray', '对话') if available else ('shortcut_failed', None))
    assert not client._mic_enabled and not client._post_net.called
    assert user.UnregisterHotKey.called == available


@pytest.mark.parametrize('change', ['unsupported', 'remote', 'minicpm', 'mute', 'timeout', 'wave'])
def test_one_shot_never_falls_back_or_submits_on_mute(client, change):
    client._one_shot_supported = change != 'unsupported'
    client.panel = Mock(ready=True)
    client.out_queue = Mock()
    client._live_state_event = client.net_loop = None
    if change == 'remote':
        client.ws_url = 'ws://remote.invalid/v1/session'
    if change == 'minicpm':
        client._duplex_consent = {'minicpm':True}
    if change == 'wave':
        assert client._toggle_one_shot()
        client._toggle_mic()
        assert [call.args[1]['type'] for call in client._post_net.call_args_list] == ['input.audio.start', 'input.audio.cancel']
    elif change in ('mute', 'timeout'):
        assert client._toggle_one_shot()
        if change == 'mute':
            client._mute_mic()
        else:
            client._check_mic_idle(client._mic_deadline + 1)
        assert [call.args[1]['type'] for call in client._post_net.call_args_list] == [
            'input.audio.start', 'input.audio.cancel', 'live.stop']
    else:
        assert not client._toggle_one_shot()
        client._post_net.assert_not_called()
    assert not client._mic_enabled


@pytest.mark.parametrize('state', ['same', 'reconnected', 'offline'])
def test_saved_voice_settings_cannot_rearm_another_connection(client, state):
    client._connection_generation = 1
    client.panel = Mock(voice_setup=None)
    client._ink_items = client._cursor_item_ids = client._caption_ids = []
    client.stop_flag = Mock()
    client._check_mic_idle = Mock()
    client._refresh_overlay_platform_mask = Mock()
    client.wake_word = False
    if state == 'offline':
        client._reconnect_request = object()
    client._save_panel_settings(settings(wake_word=True, minicpm_screen=True))
    pending = []
    while True:
        event = client.ui_queue.get(timeout=3)
        if event[0] == 'saved':
            break
        pending.append(event)
    for item in pending:
        client.ui_queue.put(item)
    if state == 'reconnected':
        client._connection_generation += 1
    client._ui_tick()
    assert win._load_saved_win_settings()['wake_word']
    if state == 'same':
        assert client._duplex_consent['minicpm_screen'] and client._want_standby
        client._post_net.assert_called_once()
    else:
        assert not client._duplex_consent and not client._want_standby
        client._post_net.assert_not_called()
        if state == 'offline':
            client._push_settings_to_backend.assert_not_called()


def test_standalone_and_dual_settings(client, monkeypatch):
    assert save(client, settings()) == "已保存并应用"
    payload, target = client._push_settings_to_backend.call_args.args
    assert target == "windows" and "token" not in payload
    assert payload["minicpm"] == dict(enabled=True, region="cn", background=False, screen=False,
                                     api_key="modelbest-example")
    assert not any(k.startswith("minicpm_") for k in payload)
    saved = win._load_saved_win_settings()
    assert saved["minicpm_key_dpapi"] and "minicpm_api_key" not in saved
    assert "modelbest-example" not in json.dumps(saved)
    assert "minicpm_api_key" not in liquid_panel.FIELDS
    assert save(client, settings(minicpm_api_key="", token="deepseek-example",
                                 minicpm_background=True, minicpm_screen=True, minicpm_upload_mib=37)) == "已保存并应用"
    payload, _ = client._push_settings_to_backend.call_args.args
    assert payload['minicpm']['upload_mib'] == win._load_saved_win_settings()['minicpm_upload_mib'] == 37
    assert payload["minicpm"]["api_key"] == "modelbest-example"
    assert payload["token"] == "deepseek-example" and payload["minicpm"]["screen"]

    sent = []

    def post(request, **kwargs):
        sent.append(json.loads(request.data))
        return io.BytesIO(b"{}")

    monkeypatch.setattr(win._NO_PROXY_OPENER, "open", post)
    client._hydrate_saved_settings_to_backend()
    assert sent[0]["minicpm"] == payload["minicpm"] and sent[0]["token"] == "deepseek-example"
    consent = dict(minicpm=True, minicpm_screen=True, minicpm_region="cn", minicpm_background=True)
    client._toggle_mic()
    client._post_net.assert_called_with("json", {"type": "live.start", "data": consent})
    client.wake_word, client.panel = True, Mock()
    client._mute_mic(standby=True)
    client._post_net.assert_called_with("json", {"type": "live.standby", "data": consent})
    client._mute_mic()
    client._post_net.assert_called_with("json", {"type": "live.stop", "data": {}})

    client.ws_url = "ws://remote.invalid/v1/session"
    sent.clear()
    client._hydrate_saved_settings_to_backend()
    assert not client._duplex_consent and "minicpm" not in sent[0]
    assert "modelbest-example" not in json.dumps(sent)


def test_independent_vision_key_is_bound_to_address(client):
    data = settings(vision_enabled=True, vision_model="sight", vision_url="https://see.example/v1",
                    vision_api_key="private-example", minicpm_screen=True, minicpm_background=True)
    assert save(client, data.copy()) == "已保存并应用"
    payload, _ = client._push_settings_to_backend.call_args.args
    assert payload["vision"]["api_key"] == "private-example"
    assert payload["minicpm"]["api_key"] == "modelbest-example"
    assert "private-example" not in json.dumps(win._load_saved_win_settings())
    assert not any(k.startswith("vision_") for k in payload)
    assert "vision_api_key" not in liquid_panel.FIELDS
    consent = win._minicpm_consent(payload["minicpm"], payload["vision"])
    assert consent["minicpm_vision"] == data["vision_url"]
    data.update(vision_url="https://different.example", vision_api_key="")
    assert "视觉" in save(client, data)
    assert client._push_settings_to_backend.call_count == 1


def test_region_change_and_failed_dpapi_cannot_reuse_or_leak_credentials(client, monkeypatch):
    save(client, settings())
    previous = win._load_saved_win_settings()
    client._push_settings_to_backend.reset_mock()
    assert "密钥" in save(client, settings(minicpm_api_key="", minicpm_region="global"))
    monkeypatch.setattr(win, "_protect", Mock(side_effect=OSError("unavailable")))
    assert "密钥" in save(client, settings())
    assert win._load_saved_win_settings() == previous
    client.ws_url = "ws://remote.invalid/v1/session"
    assert "本机" in save(client, settings())
    client._push_settings_to_backend.assert_not_called()


def test_changing_or_revoking_live_consent_mutes_first(client):
    client.live_on = True
    client._duplex_consent = dict(minicpm=True, minicpm_region="cn", minicpm_screen=False, minicpm_background=False)
    assert "重新开麦" in save(client, settings(minicpm_screen=True))
    client._post_net.assert_called_once_with("json", {"type": "live.stop", "data": {}})
    assert not client._duplex_consent
    assert "重新开麦" in save(client, settings(minicpm_enabled=False, minicpm_screen=True))
    payload, _ = client._push_settings_to_backend.call_args.args
    assert payload["minicpm"] == dict(enabled=False, region="cn", background=False, screen=False, api_key="")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI")
def test_dpapi_round_trip():
    data = settings()
    first = win._minicpm_config(data, {})
    assert "minicpm_api_key" not in data
    assert bytes.fromhex(data["minicpm_key_dpapi"]) != b"modelbest-example"
    assert win._minicpm_config(dict(data), data) == first
