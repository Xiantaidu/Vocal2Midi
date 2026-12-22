"""Dependency-free helpers for locating a native GAME (game.cpp) runtime.

Kept separate from :mod:`inference.game.ggml_runtime` so lightweight modules
(the GUI model page and the CLI settings loader) can inspect a runtime
directory without importing numpy or starting any process.
"""

from __future__ import annotations

import os
import pathlib
import sys

GAME_GGML_CLI_EXE = "game_ggml_cli.exe"
GAME_GGML_CLI_POSIX = "game_ggml_cli"
GAME_MODEL_FILENAME = "game_medium.gguf"

LEGACY_GAME_DEFAULT = "models/GAME-1.0.3-medium-onnx"
DEFAULT_GAME_MODEL_DIR = "models/GAME-1.0-medium-ggml"


def cli_filename(system: str | None = None) -> str:
    system = (system or sys.platform).lower()
    return GAME_GGML_CLI_EXE if system.startswith("win") else GAME_GGML_CLI_POSIX


def has_native_game_runtime(directory: str | pathlib.Path, system: str | None = None) -> bool:
    """True when *directory* contains the native CLI, config and a GGUF."""
    path = pathlib.Path(directory)
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    cli_name = cli_filename(system)
    override = os.environ.get("V2M_GAME_GGML_CLI", "").strip()
    if override:
        # The resolver gives the explicit override precedence, so a broken
        # override must not be reported as a usable native runtime here.
        has_cli = pathlib.Path(override).expanduser().is_file()
    else:
        candidates = (
            path / cli_name,
            path / "bin" / cli_name,
            pathlib.Path(__file__).resolve().parent / "bin" / cli_name,
        )
        has_cli = any(candidate.is_file() for candidate in candidates)
    if not has_cli:
        return False
    if (path / GAME_MODEL_FILENAME).is_file():
        return True
    return any(candidate.is_file() for candidate in path.glob("*.gguf"))


def is_stale_legacy_game_default(value: str, project_root: str | pathlib.Path) -> bool:
    """Whether a saved GAME path is the old default that should be migrated.

    Only the actual project default (relative or resolved) is eligible.  A
    custom external directory that merely ends with the legacy name is kept,
    and a directory that already holds a working native runtime is never
    rewritten.
    """
    raw = str(value or "").strip()
    if not raw:
        return False
    root = pathlib.Path(project_root)
    legacy_path = root / LEGACY_GAME_DEFAULT
    normalized = raw.replace("\\", "/").rstrip("/")
    is_legacy = normalized == LEGACY_GAME_DEFAULT
    if not is_legacy:
        try:
            is_legacy = pathlib.Path(raw).expanduser().resolve() == legacy_path.resolve()
        except OSError:
            return False
    if not is_legacy:
        return False
    return not has_native_game_runtime(legacy_path)
