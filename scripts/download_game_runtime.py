#!/usr/bin/env python3
"""Download the full-precision GAME ggml runtime for this platform.

The GAME backend is now ``game.cpp`` (``game_ggml_cli``) instead of the ONNX
model suite.  This helper fetches the matching **non-Q8** release package:

* Windows / Linux x64: Vulkan build, full FP32 weights
* macOS Apple Silicon: Metal build (arm64), full FP32 weights
* macOS Intel: Metal build (x64), full FP32 weights

Usage::

    python scripts/download_game_runtime.py
    python scripts/download_game_runtime.py --force
    python scripts/download_game_runtime.py --output-dir path/to/runtime
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAME_CPP_REPO = "KakaruHayate/game.cpp"
# Runtime release that speaks the V2 serve protocol (known word durations +
# explicit D3PM schedule) expected by inference/game/ggml_runtime.py.
GAME_GGML_TAG = "v0.2.0"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "GAME-1.0-medium-ggml"

# SHA-256 of the full-precision .oudep assets published for GAME_GGML_TAG.
# Filled from the release artifacts; a mismatch aborts before extraction.
ASSET_SHA256 = {
    "game_ggml-windows-x64-vulkan.oudep": "0efa037aa0bbdac635dbd7ecb0b1710a2fd87fdadc48e8624855f1787d24e14a",
    "game_ggml-linux-x64-vulkan.oudep": "f3a838f4d2ab9e9e8f9b7e0200c060db58380145df71b0c5c40edeb69303f278",
    "game_ggml-macos-arm64-metal.oudep": "8958a31a3b5dc7a60deda57db622823eb2966f0c945c010a16b22ae93671cbe0",
    "game_ggml-macos-x64-metal.oudep": "d0f7c428e837b7ba607ba8bcf6f61dc2aaa2ce953b7840d0f4527ab7bb517ad5",
}

_RELEASE_MARKER = ".vocal2midi-runtime.json"


def select_platform_asset(system: str | None = None, machine: str | None = None) -> str:
    """Return the non-Q8 release asset name for the current OS/architecture."""
    system = (system or sys.platform).lower()
    machine = (machine or platform.machine()).lower()
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "amd64": "x64", "x64": "x64"}.get(
        machine, machine
    )
    if system.startswith("win"):
        return "game_ggml-windows-x64-vulkan.oudep"
    if system == "darwin":
        if arch == "arm64":
            return "game_ggml-macos-arm64-metal.oudep"
        if arch == "x64":
            return "game_ggml-macos-x64-metal.oudep"
        raise RuntimeError(f"Unsupported macOS architecture: {machine!r}")
    if system.startswith("linux"):
        if arch != "x64":
            raise RuntimeError(f"Unsupported Linux architecture: {machine!r} (only x64 is published)")
        return "game_ggml-linux-x64-vulkan.oudep"
    raise RuntimeError(f"Unsupported platform: {system!r}")


def release_url(asset: str, tag: str = GAME_GGML_TAG) -> str:
    return f"https://github.com/{GAME_CPP_REPO}/releases/download/{tag}/{asset}"


def _cli_filename(system: str | None = None) -> str:
    system = (system or sys.platform).lower()
    return "game_ggml_cli.exe" if system.startswith("win") else "game_ggml_cli"


def _required_bundled_libraries(asset: str) -> list[str]:
    """Libraries (and Metal shader archive) the CLI needs next to the model."""
    if "windows" in asset:
        backend = "ggml-vulkan.dll" if "vulkan" in asset else "ggml-cuda.dll"
        return ["ggml-base.dll", "ggml-cpu.dll", backend, "ggml.dll"]
    if "macos" in asset:
        backend = "libggml-metal.0.dylib" if "metal" in asset else "libggml-cuda.0.dylib"
        return [
            "libggml-base.0.dylib",
            "libggml-cpu.0.dylib",
            backend,
            "libggml.0.dylib",
            "libggml-blas.0.dylib",
            "default.metallib",
        ]
    if "linux" in asset:
        if "vulkan" in asset:
            backend = "libggml-vulkan.so.0"
        elif "cuda" in asset:
            backend = "libggml-cuda.so.0"
        else:
            backend = "libggml-cpu.so.0"
        libs = ["libggml-base.so.0", "libggml.so.0", backend]
        if backend != "libggml-cpu.so.0":
            libs.append("libggml-cpu.so.0")
        return libs
    raise RuntimeError(f"Unsupported GAME runtime package: {asset}")


def _download(url: str, destination: Path, expected_sha256: str = "") -> str:
    """Stream *url* to *destination*; return the downloaded SHA-256."""
    request = urllib.request.Request(url, headers={"User-Agent": "Vocal2Midi-game-runtime-downloader"})
    digest = hashlib.sha256()
    total = 0
    last_report = 0
    print(f"Downloading {url}")
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            digest.update(chunk)
            total += len(chunk)
            if total - last_report >= 32 * 1024 * 1024:
                last_report = total
                print(f"  {total / (1024 * 1024):.0f} MiB...")
    actual = digest.hexdigest()
    print(f"  downloaded {total / (1024 * 1024):.1f} MiB (sha256 {actual[:16]}...)")
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}"
        )
    return actual


def _validate_package(package_dir: Path, archive_name: str) -> None:
    """Reject quantized packages and verify the extracted runtime layout."""
    if archive_name.endswith("-q8.oudep"):
        raise RuntimeError("Refusing to install a Q8 package; GAME must use the full-precision (non-Q8) build.")
    manifest = package_dir / "oudep.yaml"
    if not manifest.is_file():
        raise RuntimeError(f"Invalid GAME ggml package: missing {manifest.name}")
    text = manifest.read_text(encoding="utf-8", errors="replace")
    if "full FP32" not in text or "Q8" in text:
        raise RuntimeError(
            "Invalid GAME ggml package: expected the full-precision FP32 variant, "
            "not the quantized Q8 variant."
        )
    required = [_cli_filename(), "config.json", "game_medium.gguf", *_required_bundled_libraries(archive_name)]
    missing = [name for name in required if not (package_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Invalid GAME ggml package: missing {', '.join(missing)}")


def _mark_executable(package_dir: Path) -> None:
    """Zip archives lose the POSIX executable bit; restore it for the CLI/libs."""
    if os.name == "nt":
        return
    for path in package_dir.iterdir():
        if not path.is_file():
            continue
        if path.name == _cli_filename() or path.name.endswith(".dylib") or ".so" in path.name:
            mode = path.stat().st_mode
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _looks_like_game_runtime(path: Path) -> bool:
    """True for an existing GAME runtime folder (safe for --force to replace)."""
    if not path.is_dir():
        return False
    manifest = path / "oudep.yaml"
    if manifest.is_file():
        try:
            text = manifest.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if re.search(r"(?m)^id:\s*game-ggml-medium(?:-q8)?\s*$", text) or (
            "GAME GGML inference engine" in text
        ):
            return True
    return (
        (path / "game_medium.gguf").is_file()
        and (path / _cli_filename()).is_file()
        and (path / "config.json").is_file()
    )


def _read_release_marker(output_dir: Path) -> dict:
    try:
        data = json.loads((output_dir / _RELEASE_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def is_installed(output_dir: Path, asset: str | None = None) -> bool:
    asset = asset or select_platform_asset()
    if not output_dir.is_dir():
        return False
    if _cli_filename() == "game_ggml_cli" and not os.access(output_dir / _cli_filename(), os.X_OK):
        return False
    try:
        _validate_package(output_dir, asset)
    except RuntimeError:
        return False
    # Bind reuse to the exact release asset and checksum; a runtime copied
    # from another OS/architecture must be re-downloaded rather than skipped.
    marker = _read_release_marker(output_dir)
    return (
        marker.get("tag") == GAME_GGML_TAG
        and marker.get("asset") == asset
        and marker.get("sha256") == ASSET_SHA256.get(asset)
    )


def _backup_dir_for(output_dir: Path) -> Path:
    return output_dir.parent / f".{output_dir.name}.previous-runtime"


def _recover_interrupted_install(output_dir: Path) -> None:
    """Restore a previous runtime left aside by an interrupted publication."""
    backup = _backup_dir_for(output_dir)
    if not backup.exists():
        return
    if not output_dir.exists():
        if _looks_like_game_runtime(backup):
            try:
                os.replace(backup, output_dir)
                print(f"Restored the previous GAME ggml runtime from an interrupted install: {output_dir}")
            except OSError as exc:
                print(
                    f"warning: could not restore previous GAME runtime from {backup}: {exc}",
                    file=sys.stderr,
                )
        return
    if _looks_like_game_runtime(backup):
        if not _looks_like_game_runtime(output_dir):
            print(
                f"warning: destination {output_dir} is not a usable GAME runtime; "
                f"preserving the previous runtime backup at {backup}",
                file=sys.stderr,
            )
            return
        try:
            shutil.rmtree(backup)
        except OSError as exc:
            print(
                f"warning: could not remove stale GAME runtime backup {backup}: {exc}",
                file=sys.stderr,
            )


def install_asset(asset: str, output_dir: Path, *, force: bool = False) -> Path:
    output_dir = Path(output_dir).expanduser().resolve()
    _recover_interrupted_install(output_dir)
    if is_installed(output_dir, asset) and not force:
        print(f"GAME ggml runtime already present at {output_dir} (use --force to re-download).")
        return output_dir

    url = release_url(asset)
    expected = ASSET_SHA256.get(asset, "")
    if not expected:
        raise RuntimeError(f"No pinned SHA-256 is configured for {asset}; refusing an unverified download.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.download-", dir=str(output_dir.parent)))
    preserve_temp = False
    try:
        archive = temp_root / asset
        actual_sha256 = _download(url, archive, expected)
        extract_dir = temp_root / "extract"
        extract_dir.mkdir()
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                # Reject path traversal / absolute paths before extracting.
                target = (extract_dir / info.filename).resolve()
                if extract_dir.resolve() not in target.parents and target != extract_dir.resolve():
                    raise RuntimeError(f"Unsafe path in archive: {info.filename!r}")
            zf.extractall(extract_dir)
        _validate_package(extract_dir, asset)
        _mark_executable(extract_dir)
        (extract_dir / _RELEASE_MARKER).write_text(
            json.dumps(
                {"tag": GAME_GGML_TAG, "asset": asset, "sha256": actual_sha256},
                indent=2,
            ),
            encoding="utf-8",
        )

        backup_dir: Path | None = None
        try:
            if output_dir.exists():
                if not output_dir.is_dir():
                    raise RuntimeError(f"Output path exists and is not a directory: {output_dir}")
                if any(output_dir.iterdir()) and not _looks_like_game_runtime(output_dir):
                    raise RuntimeError(
                        f"Refusing to replace non-empty directory that is not a GAME ggml runtime: {output_dir}"
                    )
                # Keep the previous generation at a deterministic sibling path
                # so a crash or KeyboardInterrupt can be recovered next run.
                backup_dir = _backup_dir_for(output_dir)
                if backup_dir.exists():
                    if not _looks_like_game_runtime(backup_dir):
                        raise RuntimeError(
                            f"Refusing to remove an unrecognized backup path: {backup_dir}"
                        )
                    shutil.rmtree(backup_dir)
                os.replace(output_dir, backup_dir)
            os.replace(extract_dir, output_dir)
        except BaseException as publish_exc:
            if backup_dir is not None and backup_dir.exists() and not output_dir.exists():
                try:
                    os.replace(backup_dir, output_dir)
                except BaseException as restore_exc:
                    preserve_temp = True
                    raise RuntimeError(
                        "Failed to publish the GAME runtime and failed to restore the previous "
                        f"installation. Previous runtime: {backup_dir}; staged runtime: {extract_dir}."
                    ) from restore_exc
            elif backup_dir is not None and backup_dir.exists() and output_dir.exists():
                if not _looks_like_game_runtime(output_dir):
                    preserve_temp = True
                    raise RuntimeError(
                        "Could not publish the GAME runtime because the destination changed; "
                        f"the previous installation is kept at {backup_dir} and the new runtime at {extract_dir}."
                    ) from publish_exc
            raise
        if backup_dir is not None and backup_dir.exists():
            try:
                shutil.rmtree(backup_dir)
            except OSError as cleanup_exc:
                print(
                    f"warning: could not remove previous GAME runtime backup {backup_dir}: {cleanup_exc}",
                    file=sys.stderr,
                )
    finally:
        if not preserve_temp:
            try:
                shutil.rmtree(temp_root)
            except OSError as cleanup_exc:
                print(
                    f"warning: could not remove temporary GAME download directory {temp_root}: {cleanup_exc}",
                    file=sys.stderr,
                )

    print(f"Installed full-precision GAME ggml runtime to {output_dir}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if a runtime is already installed")
    args = parser.parse_args(argv)

    try:
        asset = select_platform_asset()
        install_asset(asset, args.output_dir, force=args.force)
    except Exception as exc:  # noqa: BLE001 - user-facing CLI error
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print("Next: start Vocal2Midi (or the CLI) with the default GAME model path.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
