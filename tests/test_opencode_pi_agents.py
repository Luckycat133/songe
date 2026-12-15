import json

from songe.agents.opencode import OpenCode
from songe.agents.pi import Pi


def test_empty_env_vars_fall_back_to_home_defaults(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    monkeypatch.setenv("XDG_STATE_HOME", "   ")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "")

    assert OpenCode.folder(home) == home / ".config/opencode"
    assert Pi.folder(home) == home / ".pi/agent"

    # Verify OpenCode.binding reads state from home/.local/state when XDG_STATE_HOME is blank.
    oc_dir = home / ".config/opencode"
    oc_dir.mkdir(parents=True)
    (oc_dir / "opencode.json").write_text(
        json.dumps(
            {
                "model": "other/old",
                "provider": {"songe": {"options": {"baseURL": "http://127.0.0.1:7613/v1/"}}},
            }
        ),
        encoding="utf-8",
    )
    state_file = home / ".local/state/opencode/model.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(
        json.dumps({"recent": [{"providerID": "songe", "modelID": "qwen3"}]}),
        encoding="utf-8",
    )
    assert OpenCode().binding(home) == ("qwen3", "http://127.0.0.1:7613/v1")
