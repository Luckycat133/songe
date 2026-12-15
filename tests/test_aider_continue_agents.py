import json

from songe.agents.continue_ import Continue


def test_continue_on_songe_reads_commented_and_uses_configs(tmp_path, monkeypatch):
    monkeypatch.delenv("CONTINUE_GLOBAL_DIR", raising=False)
    home = tmp_path / "home"
    cfg_dir = home / ".continue"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.yaml").write_text(
        "# User comment keeps CODEC.load non-editable\n"
        "name: Main Config\n"
        "version: 1.0.0\n"
        "schema: v1\n"
        "models:\n"
        "  - name: songe/qwen3\n"
        "    provider: openai\n"
        "    model: songe/qwen3\n"
        "    apiBase: http://127.0.0.1:7613/v1\n"
        "  - uses: org/other-model-pack\n",
        encoding="utf-8",
    )

    assert Continue().on_songe(home) is True


def test_continue_on_songe_ignores_blank_chat_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("CONTINUE_GLOBAL_DIR", raising=False)
    home = tmp_path / "home"
    cfg_dir = home / ".continue"
    (cfg_dir / "index").mkdir(parents=True)
    (cfg_dir / "config.yaml").write_text(
        "name: Main Config\n"
        "version: 1.0.0\n"
        "schema: v1\n"
        "models:\n"
        "  - name: songe/qwen3\n"
        "    provider: openai\n"
        "    model: songe/qwen3\n"
        "    apiBase: http://127.0.0.1:7613/v1\n",
        encoding="utf-8",
    )
    (cfg_dir / "index/globalContext.json").write_text(
        json.dumps({"selectedModelsByProfileId": {"local": {"chat": "   "}}}),
        encoding="utf-8",
    )

    assert Continue().on_songe(home) is True
