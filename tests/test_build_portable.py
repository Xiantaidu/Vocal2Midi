from __future__ import annotations

from pathlib import Path

import pytest

from scripts import build_portable


def test_detect_runtime_mode_prefers_copy_without_conda_pack(monkeypatch, tmp_path):
    (tmp_path / "conda-meta").mkdir()
    monkeypatch.setattr(build_portable, "has_conda_pack", lambda: False)

    assert build_portable.detect_runtime_mode(tmp_path, "auto") == "copy"


def test_get_model_copy_plan_uses_onnx_rmvpe_only():
    plan = build_portable.get_model_copy_plan(["rmvpe"])

    assert len(plan) == 1
    assert plan[0].source == build_portable.PROJECT_ROOT / Path("models/RMVPE/rmvpe.onnx")
    assert plan[0].kind == "file"


def test_portable_copies_japanese_resources_and_notices(monkeypatch, tmp_path):
    project = tmp_path / "source"
    monkeypatch.setattr(build_portable, "PROJECT_ROOT", project)
    for name, files in build_portable.JAPANESE_ASSET_FILES.items():
        directory = project / build_portable.MODEL_SPECS[name][0]
        for file in files:
            path = directory / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(file, encoding="utf-8")

    output = tmp_path / "portable"
    build_portable.copy_models(output, ["kashi", "unidic"])
    assert (output / "models/kashi-g2p-onnx-v1.1.0/THIRD_PARTY_NOTICES.md").is_file()
    assert (output / "models/unidic/2025.12/license/BSD").is_file()


def test_write_launcher_creates_both_cli_launchers(tmp_path):
    build_portable.write_launcher(tmp_path, runtime_mode_used="copy")

    slice_cli = tmp_path / "Run Slice ASR CLI.bat"
    auto_lyric_cli = tmp_path / "Run Auto Lyric CLI.bat"
    assert slice_cli.is_file()
    assert auto_lyric_cli.is_file()
    content = auto_lyric_cli.read_text(encoding="utf-8")
    assert "scripts\\auto_lyric_cli.py %*" in content  # arguments pass through
    assert "V2M_PORTABLE_ROOT" in content  # same portable env block as the other launchers


def test_validate_game_model_source_requires_windows_vulkan_runtime(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        build_portable.validate_model_source("game", tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="GAME ggml runtime is incomplete"):
        build_portable.validate_model_source("game", empty)

    game = tmp_path / "game"
    game.mkdir()
    (game / "game_ggml_cli.exe").write_bytes(b"not a PE")
    (game / "config.json").write_text("{}", encoding="utf-8")
    (game / "game_medium.gguf").write_bytes(b"gguf")
    for library in ("ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll", "ggml.dll"):
        (game / library).write_bytes(b"dll")
    with pytest.raises(ValueError, match="not a Windows executable"):
        build_portable.validate_model_source("game", game)

    (game / "game_ggml_cli.exe").write_bytes(b"MZ fake PE")
    with pytest.raises(FileNotFoundError, match="manifest is missing"):
        build_portable.validate_model_source("game", game)
    (game / "oudep.yaml").write_text(
        "id: game-ggml-medium\ndescription: GAME GGML inference engine (macos-arm64-metal) + full FP32 weights\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="windows-x64-vulkan"):
        build_portable.validate_model_source("game", game)

    (game / "oudep.yaml").write_text(
        "id: game-ggml-medium\ndescription: GAME GGML inference engine (windows-x64-vulkan) + full FP32 weights\n",
        encoding="utf-8",
    )
    build_portable.validate_model_source("game", game)
    (game / "ggml-vulkan.dll").unlink()
    with pytest.raises(FileNotFoundError, match="ggml-vulkan.dll"):
        build_portable.validate_model_source("game", game)
