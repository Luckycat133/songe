import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from songe.artifacts import export
from songe.artifacts import tools as tools_mod


def test_fetch_restores_installed_toolchain_when_rename_fails(tmp_path, monkeypatch):
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("llama-quantize", b"new-binary")
        zf.writestr("convert_hf_to_gguf.py", b"print('new')")
        zf.writestr("convert_lora_to_gguf.py", b"print('new-lora')")

    import platform as std_platform

    platform = SimpleNamespace(name="darwin", data_dir=lambda: tmp_path)
    monkeypatch.setattr(std_platform, "machine", lambda: "arm64")
    cache = tmp_path / "tools" / f"llama.cpp-{tools_mod.RELEASE}-darwin-arm64"
    installed = cache / "installed"
    installed.mkdir(parents=True)
    (installed / "llama-quantize").write_bytes(b"old-binary")
    (installed / "convert_hf_to_gguf.py").write_bytes(b"print('old')")
    # Corrupt receipt so fetch() proceeds to reinstall.
    (installed / "checksums.json").write_text(json.dumps({"llama-quantize": "wrong"}), encoding="utf-8")

    monkeypatch.setattr(tools_mod, "download", lambda item, dst, transport=None: archive)

    real_rename = Path.rename

    def flaky_rename(self, target):
        if self.name.startswith(".install-") and Path(target) == installed:
            raise OSError("simulated rename failure")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky_rename)

    with pytest.raises(OSError, match="simulated rename failure"):
        tools_mod.fetch(platform)

    assert installed.is_dir()
    assert (installed / "llama-quantize").read_bytes() == b"old-binary"
    assert (installed / "convert_hf_to_gguf.py").read_bytes() == b"print('old')"


def test_export_gguf_reports_missing_output_before_read_gguf(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    dest = tmp_path / "out.gguf"

    fake_tools = SimpleNamespace(
        convert_hf=tmp_path / "convert_hf.py",
        quantize=tmp_path / "quantize",
        env=lambda: {},
    )
    monkeypatch.setattr("songe.artifacts.interpreter_for", lambda p, r: "python3")
    monkeypatch.setattr("songe.models.convert.require_disk", lambda *a, **kw: None)

    def fail_if_called(_path):
        raise AssertionError("read_gguf should not be called when GGUF file was not created")

    monkeypatch.setattr("songe.artifacts.read_gguf", fail_if_called)

    platform = SimpleNamespace(name="darwin", data_dir=lambda: tmp_path)
    with pytest.raises(RuntimeError, match="Converter did not produce a GGUF"):
        export(
            "gguf-full",
            base,
            adapter,
            dest,
            platform,
            tools=fake_tools,
            runner=lambda argv, platform=None, env=None: None,
            ref=SimpleNamespace(format="safetensors"),
            merged_base=base,
        )
