from __future__ import annotations

import os
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pytest

from scripts import download_game_runtime as dl


def test_platform_asset_selection_is_full_precision_not_q8():
    cases = {
        ("win32", "AMD64"): "game_ggml-windows-x64-vulkan.oudep",
        ("linux", "x86_64"): "game_ggml-linux-x64-vulkan.oudep",
        ("darwin", "arm64"): "game_ggml-macos-arm64-metal.oudep",
        ("darwin", "x86_64"): "game_ggml-macos-x64-metal.oudep",
        ("darwin", "AMD64"): "game_ggml-macos-x64-metal.oudep",
    }
    for (system, machine), expected in cases.items():
        asset = dl.select_platform_asset(system, machine)
        assert asset == expected
        assert "-q8" not in asset
        assert "vulkan" in asset or "metal" in asset


def test_platform_asset_selection_rejects_unknown_platforms():
    with pytest.raises(RuntimeError, match="Unsupported platform"):
        dl.select_platform_asset("freebsd", "x86_64")
    with pytest.raises(RuntimeError, match="Unsupported macOS architecture"):
        dl.select_platform_asset("darwin", "ppc64")


def test_release_assets_have_pinned_checksums():
    platforms = [
        ("win32", "AMD64"),
        ("linux", "x86_64"),
        ("darwin", "arm64"),
        ("darwin", "x86_64"),
    ]
    for system, machine in platforms:
        asset = dl.select_platform_asset(system, machine)
        assert urlparse(dl.release_url(asset)).path.endswith(f"/{dl.GAME_GGML_TAG}/{asset}")
        checksum = dl.ASSET_SHA256.get(asset, "")
        assert len(checksum) == 64, f"missing pinned SHA-256 for {asset}"
        int(checksum, 16)


def _make_package(tmp_path: Path, *, description: str = "full FP32 medium GGUF weights") -> Path:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / dl._cli_filename()).write_bytes(b"cli")
    (package / "config.json").write_text("{}", encoding="utf-8")
    (package / "game_medium.gguf").write_bytes(b"gguf")
    for library in _ALL_LIBRARIES:
        (package / library).write_bytes(b"lib")
    (package / "oudep.yaml").write_text(
        f"id: game-ggml-medium\ndescription: GAME GGML inference engine (test) + {description}\n",
        encoding="utf-8",
    )
    return package


def test_validate_package_accepts_full_precision_package(tmp_path):
    package = _make_package(tmp_path)
    dl._validate_package(package, "game_ggml-linux-x64-vulkan.oudep")


def test_validate_package_rejects_quantized_package(tmp_path):
    package = _make_package(tmp_path, description="Q8_0 quantized medium GGUF weights")
    with pytest.raises(RuntimeError, match="full-precision"):
        dl._validate_package(package, "game_ggml-linux-x64-vulkan-q8.oudep")


def test_validate_package_rejects_q8_manifest_without_suffix(tmp_path):
    package = _make_package(tmp_path, description="Q8_0 quantized medium GGUF weights")
    with pytest.raises(RuntimeError, match="full-precision FP32"):
        dl._validate_package(package, "renamed.oudep")


def test_validate_package_requires_runtime_files(tmp_path):
    package = _make_package(tmp_path)
    (package / "game_medium.gguf").unlink()
    with pytest.raises(RuntimeError, match="missing game_medium.gguf"):
        dl._validate_package(package, "game_ggml-linux-x64-vulkan.oudep")


def test_only_game_runtime_dirs_are_replaceable(tmp_path):
    package = _make_package(tmp_path)
    assert dl._looks_like_game_runtime(package)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("do not delete", encoding="utf-8")
    assert not dl._looks_like_game_runtime(foreign)
    (foreign / "oudep.yaml").write_text("id: some-other-package\n", encoding="utf-8")
    assert not dl._looks_like_game_runtime(foreign)


def test_is_installed_requires_matching_release_marker(tmp_path):
    package = _make_package(tmp_path)
    asset = dl.select_platform_asset()
    if os.name != "nt":
        (package / dl._cli_filename()).chmod(0o755)
    try:
        assert not dl.is_installed(package, asset)  # no marker yet
        marker = package / dl._RELEASE_MARKER
        marker.write_text('{"tag": "v0.0.0", "asset": "x", "sha256": "y"}', encoding="utf-8")
        assert not dl.is_installed(package, asset)
        marker.write_text(
            f'{{"tag": "{dl.GAME_GGML_TAG}", "asset": "{asset}", '
            f'"sha256": "{dl.ASSET_SHA256[asset]}"}}',
            encoding="utf-8",
        )
        assert dl.is_installed(package, asset)
    finally:
        # No-op cleanup; tmp_path removes the folder.
        pass


def _write_game_package(directory: Path, description: str = "full FP32 medium GGUF weights") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / dl._cli_filename()).write_bytes(b"cli")
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "game_medium.gguf").write_bytes(b"gguf")
    for library in _ALL_LIBRARIES:
        (directory / library).write_bytes(b"lib")
    (directory / "oudep.yaml").write_text(
        "id: game-ggml-medium\n"
        f"version: 0.1.0\ndescription: GAME GGML inference engine (test) + {description}\n",
        encoding="utf-8",
    )


_ALL_LIBRARIES = (
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml-vulkan.dll",
    "ggml.dll",
    "libggml-base.so.0",
    "libggml-cpu.so.0",
    "libggml-vulkan.so.0",
    "libggml.so.0",
    "libggml-base.0.dylib",
    "libggml-cpu.0.dylib",
    "libggml-metal.0.dylib",
    "libggml.0.dylib",
    "libggml-blas.0.dylib",
    "default.metallib",
)


def _make_fake_archive(tmp_path: Path) -> Path:
    source = tmp_path / "archive-source"
    _write_game_package(source)
    archive = tmp_path / "fake.oudep"
    with zipfile.ZipFile(archive, "w") as zf:
        for item in sorted(source.iterdir()):
            zf.write(item, item.name)
    return archive


def test_install_replaces_runtime_with_backup_and_marker(tmp_path, monkeypatch):
    asset = dl.select_platform_asset()
    archive = _make_fake_archive(tmp_path)
    target = tmp_path / "runtime"
    _write_game_package(target)
    (target / "old-marker.txt").write_text("old", encoding="utf-8")

    def fake_download(url, destination, expected_sha256=""):
        destination.write_bytes(archive.read_bytes())
        return "f" * 64

    monkeypatch.setattr(dl, "_download", fake_download)
    dl.install_asset(asset, target, force=True)

    assert not (target / "old-marker.txt").exists()
    marker = (target / dl._RELEASE_MARKER).read_text(encoding="utf-8")
    assert f'"asset": "{asset}"' in marker
    assert f'"tag": "{dl.GAME_GGML_TAG}"' in marker


def test_install_restores_previous_runtime_when_publish_fails(tmp_path, monkeypatch):
    asset = dl.select_platform_asset()
    archive = _make_fake_archive(tmp_path)
    target = tmp_path / "runtime"
    _write_game_package(target)
    (target / "old-marker.txt").write_text("old", encoding="utf-8")

    def fake_download(url, destination, expected_sha256=""):
        destination.write_bytes(archive.read_bytes())
        return "f" * 64

    monkeypatch.setattr(dl, "_download", fake_download)
    real_replace = os.replace
    state = {"failed": False}

    def flaky_replace(src, dst):
        if Path(src).name == "extract" and Path(dst) == target and not state["failed"]:
            state["failed"] = True
            raise OSError("simulated publish failure")
        return real_replace(src, dst)

    monkeypatch.setattr(dl.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated publish failure"):
        dl.install_asset(asset, target, force=True)
    assert (target / "old-marker.txt").read_text(encoding="utf-8") == "old"


def test_install_restores_previous_runtime_on_keyboard_interrupt(tmp_path, monkeypatch):
    asset = dl.select_platform_asset()
    archive = _make_fake_archive(tmp_path)
    target = tmp_path / "runtime"
    _write_game_package(target)
    (target / "old-marker.txt").write_text("old", encoding="utf-8")

    def fake_download(url, destination, expected_sha256=""):
        destination.write_bytes(archive.read_bytes())
        return "f" * 64

    monkeypatch.setattr(dl, "_download", fake_download)
    real_replace = os.replace
    state = {"failed": False}

    def interrupting_replace(src, dst):
        if Path(src).name == "extract" and Path(dst) == target and not state["failed"]:
            state["failed"] = True
            raise KeyboardInterrupt
        return real_replace(src, dst)

    monkeypatch.setattr(dl.os, "replace", interrupting_replace)
    with pytest.raises(KeyboardInterrupt):
        dl.install_asset(asset, target, force=True)
    assert (target / "old-marker.txt").read_text(encoding="utf-8") == "old"


def test_recover_interrupted_install_restores_missing_destination(tmp_path):
    target = tmp_path / "runtime"
    backup = dl._backup_dir_for(target)
    _write_game_package(backup)
    (backup / "old-marker.txt").write_text("old", encoding="utf-8")
    dl._recover_interrupted_install(target)
    assert (target / "old-marker.txt").read_text(encoding="utf-8") == "old"
    assert not backup.exists()


def test_recover_interrupted_install_removes_stale_backup(tmp_path):
    target = tmp_path / "runtime"
    _write_game_package(target)
    backup = dl._backup_dir_for(target)
    _write_game_package(backup)
    dl._recover_interrupted_install(target)
    assert target.is_dir()
    assert not backup.exists()


def test_recover_preserves_backup_when_destination_is_not_a_runtime(tmp_path):
    target = tmp_path / "runtime"
    target.mkdir()
    (target / "unrelated.txt").write_text("not a runtime", encoding="utf-8")
    backup = dl._backup_dir_for(target)
    _write_game_package(backup)
    dl._recover_interrupted_install(target)
    assert backup.is_dir()
    assert (target / "unrelated.txt").is_file()


def test_validate_package_requires_bundled_libraries(tmp_path):
    package = _make_package(tmp_path)
    (package / "ggml-vulkan.dll").unlink()
    with pytest.raises(RuntimeError, match="ggml-vulkan.dll"):
        dl._validate_package(package, "game_ggml-windows-x64-vulkan.oudep")
