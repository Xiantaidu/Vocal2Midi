"""Shared loader for the packaged Kashi ONNX model and UniDic."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inference.kashi_g2p_ja.g2p_onnx_runtime import G2POnnxRuntime

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = "models/kashi-g2p-onnx-v1.1.0"
_PREVIOUS_MODEL_PATHS = ("models/kashi-g2p-onnx", "models/ja_g2p_onnx")
_lock = threading.Lock()
_runtime = None


def resolve_ja_model_dir(model_dir: str | Path | None = None, *,
                         project_root: Path = PROJECT_ROOT) -> Path:
    default_dir = project_root / DEFAULT_MODEL_PATH
    previous_dirs = [project_root / path for path in _PREVIOUS_MODEL_PATHS]
    if model_dir:
        requested = Path(model_dir)
        if (project_root / requested).resolve() not in {path.resolve() for path in (default_dir, *previous_dirs)}:
            return requested
        requested = project_root / requested
    else:
        requested = default_dir
    # Migrate the built-in defaults when the new bundle is installed.
    return next(
        (path for path in (default_dir, requested, *previous_dirs) if (path / "model.onnx").is_file()),
        requested,
    )


def has_local_unidic() -> bool:
    from inference.kashi_g2p_ja.segmentation import UNIDIC_DIR, UNIDIC_FILES

    return all((UNIDIC_DIR / name).is_file() for name in UNIDIC_FILES)


def get_ja_onnx_runtime(model_dir: str | Path | None = None) -> G2POnnxRuntime | None:
    """Reuse one ONNX session across TiFA and LyricFA."""
    from inference.kashi_g2p_ja.g2p_onnx_runtime import G2POnnxRuntime
    from inference.kashi_g2p_ja.segmentation import UNIDIC_DIR

    global _runtime
    resolved = resolve_ja_model_dir(model_dir).resolve()
    if _runtime is not None and _runtime.model_dir == resolved:
        return _runtime
    with _lock:
        if _runtime is not None and _runtime.model_dir == resolved:
            return _runtime
        if not (resolved / "model.onnx").is_file():
            return None
        if not has_local_unidic():
            logger.warning("Kashi requires the local UniDic dictionary at %s", UNIDIC_DIR)
            return None
        try:
            runtime = G2POnnxRuntime(model_dir=resolved, prefer_dml=True)
        except Exception as error:
            logger.warning("Kashi ONNX runtime unavailable (%s); using the Japanese fallback", error)
            return None
        logger.info("Kashi ONNX loaded from %s (%s)", resolved, runtime.provider_name)
        _runtime = runtime
        return runtime
