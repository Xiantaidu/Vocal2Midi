"""Python host for the native game.cpp (GAME-ggml) inference runtime.

The runtime is a long-lived ``game_ggml_cli serve <model.gguf>`` process.  A
small binary protocol (the V2 ``SVR2`` request) is written to its stdin and the
notes come back as one JSON line on stdout.  Keeping the process alive avoids
re-loading the GGUF weights for every sliced chunk; ``shutdown`` releases the
Vulkan/Metal device again.
"""

from __future__ import annotations

import json
import logging
import math
import os
import pathlib
import queue
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from inference.game.runtime_layout import GAME_MODEL_FILENAME, cli_filename

logger = logging.getLogger(__name__)

# serve-protocol constants (mirror src/cli/main.cpp in game.cpp)
_MAGIC_INFERENCE_V2 = 0x32525653  # "SVR2"
_MAGIC_QUIT = 0x54495155  # "UQIT"
_REQUEST_V2 = struct.Struct("<IiQififIIIf")

# D3PM boundary removal is stochastic in game.cpp.  The ONNX graph it replaces
# was deterministic, so use a fixed seed for reproducible transcriptions.
_DEFAULT_SEED = 42


def _is_windows() -> bool:
    return sys.platform == "win32"


def _cli_filename() -> str:
    return cli_filename()


def _env_timeout(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive number, got {raw!r}")
    return value


def _resolve_runtime_paths(model_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Locate the executable, GGUF model and config.json for *model_dir*."""
    model_dir = pathlib.Path(model_dir).expanduser()
    explicit_model_path: pathlib.Path | None = None
    if model_dir.is_file() and model_dir.suffix.lower() == ".gguf":
        explicit_model_path = model_dir.resolve()
        model_dir = explicit_model_path.parent
    else:
        model_dir = model_dir.resolve()

    cli_name = _cli_filename()
    override = os.environ.get("V2M_GAME_GGML_CLI", "").strip()
    if override:
        executable = pathlib.Path(override).expanduser().resolve()
    else:
        candidates = [
            model_dir / cli_name,
            model_dir / "bin" / cli_name,
            pathlib.Path(__file__).resolve().parent / "bin" / cli_name,
        ]
        executable = next((path for path in candidates if path.is_file()), candidates[0])

    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"GAME ggml config not found: {config_path}")

    preferred = model_dir / GAME_MODEL_FILENAME
    if explicit_model_path is not None:
        model_path = explicit_model_path
    elif preferred.is_file():
        model_path = preferred
    else:
        ggufs = sorted(model_dir.glob("*.gguf"))
        if not ggufs:
            raise FileNotFoundError(f"No GAME gguf model found in: {model_dir}")
        if len(ggufs) > 1:
            names = ", ".join(path.name for path in ggufs)
            raise ValueError(
                f"Multiple GAME gguf models found in {model_dir} ({names}); "
                "keep one model or name the intended one game_medium.gguf"
            )
        model_path = ggufs[0]

    if not executable.is_file():
        raise FileNotFoundError(
            f"GAME ggml runtime not found in '{model_dir}' (expected {cli_name}). "
            "Download the full-precision package with "
            "`python scripts/download_game_runtime.py`."
        )
    return executable, model_path, config_path


def _prepend_env_path(env: dict[str, str], name: str, directory: str) -> None:
    current = env.get(name, "")
    env[name] = directory if not current else directory + os.pathsep + current


def _build_request(
    *,
    language: int,
    seed: int,
    nsteps: int,
    seg_threshold: float,
    seg_radius: int,
    est_threshold: float,
    waveform: np.ndarray,
    known_durations: np.ndarray,
    d3pm_ts: np.ndarray,
    t0: float,
) -> bytes:
    """Pack one V2 inference request (header + waveform + optional arrays)."""
    waveform = np.ascontiguousarray(waveform, dtype="<f4")
    known = np.ascontiguousarray(known_durations, dtype="<f4")
    ts = np.ascontiguousarray(d3pm_ts, dtype="<f4")
    header = _REQUEST_V2.pack(
        _MAGIC_INFERENCE_V2,
        int(language),
        int(seed),
        int(nsteps),
        float(seg_threshold),
        int(seg_radius),
        float(est_threshold),
        int(waveform.size),
        int(known.size),
        int(ts.size),
        float(t0),
    )
    return header + waveform.tobytes() + known.tobytes() + ts.tobytes()


class GameGgmlModel:
    """game.cpp-backed replacement for the former GAME ONNX session suite."""

    def __init__(self, model_dir: pathlib.Path, *, requested_device: str | None = None):
        self.model_dir = pathlib.Path(model_dir)
        self.executable, self.model_path, config_path = _resolve_runtime_paths(self.model_dir)
        self.model_dir = config_path.parent

        self._load_config()
        self.requested_device = str(requested_device)
        self.backend_name = self._probe_backend()
        self.provider_name = f"game_ggml:{self.backend_name}"

        self._process: subprocess.Popen[bytes] | None = None
        self._messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=80)
        self._stderr_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stopped = False
        self._start_process()

    def _load_config(self) -> None:
        config_path = self.model_dir / "config.json"
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.config = config
        self.samplerate = int(config["samplerate"])
        self.timestep = float(config["timestep"])
        self.loop = bool(config.get("loop", True))
        self.languages = dict(config.get("languages") or {})

    # ------------------------------------------------------------------
    # Process lifecycle
    # ------------------------------------------------------------------
    def _child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        directory = str(self.model_dir)
        _prepend_env_path(env, "PATH", directory)
        _prepend_env_path(env, "LD_LIBRARY_PATH", directory)
        _prepend_env_path(env, "DYLD_LIBRARY_PATH", directory)
        _prepend_env_path(env, "DYLD_FALLBACK_LIBRARY_PATH", directory)
        return env

    def _probe_backend(self) -> str:
        """Ask `--version` which ggml backend was compiled in / selected."""
        try:
            completed = subprocess.run(
                [str(self.executable), "--version"],
                cwd=str(self.model_dir),
                env=self._child_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if _is_windows() else 0,
            )
        except Exception:  # noqa: BLE001 - probing is informational only
            return "unknown"
        for line in completed.stdout.decode("utf-8", "replace").splitlines():
            if line.lower().startswith("active backend:"):
                return line.split(":", 1)[1].strip() or "unknown"
        return "unknown"

    def _drain_stdout(self, process: subprocess.Popen[bytes], messages: queue.Queue) -> None:
        try:
            stream = process.stdout
            if stream is None:
                return
            while True:
                line = stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                try:
                    messages.put(json.loads(text))
                except json.JSONDecodeError:
                    logger.debug("[game_ggml] non-JSON stdout: %s", text)
            messages.put(None)
        except Exception as exc:  # noqa: BLE001 - propagate via the sentinel
            logger.debug("[game_ggml] stdout reader stopped: %s", exc)
            messages.put(None)

    def _drain_stderr(self, process: subprocess.Popen[bytes]) -> None:
        try:
            stream = process.stderr
            if stream is None:
                return
            while True:
                line = stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    with self._stderr_lock:
                        self._stderr_tail.append(text)
                    logger.debug("[game_ggml] %s", text)
        except Exception:  # noqa: BLE001 - best-effort log drain
            return

    def _stderr_text(self) -> str:
        with self._stderr_lock:
            return "\n".join(self._stderr_tail)

    def _start_process(self) -> None:
        self._messages = queue.Queue()
        self._stderr_tail.clear()
        # A restart must not keep the previous package generation's timing
        # configuration if config.json was replaced in the meantime.
        self._load_config()
        with self._state_lock:
            self._stopped = False
        command = [str(self.executable), "serve", str(self.model_path)]
        logger.info("Starting GAME ggml runtime: %s %s (backend: %s)", self.executable, self.model_path, self.backend_name)
        # Validate the timeout before spawning, so a bad env value cannot
        # leave a child process and reader threads behind.
        timeout = _env_timeout("V2M_GAME_GGML_START_TIMEOUT", 120.0)
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self.model_dir),
                env=self._child_env(),
                bufsize=0,
                creationflags=subprocess.CREATE_NO_WINDOW if _is_windows() else 0,
            )
        except OSError as exc:
            raise RuntimeError(f"Failed to start GAME ggml runtime '{self.executable}': {exc}") from exc

        with self._state_lock:
            self._process = process
            shutdown_requested = self._stopped
        if shutdown_requested:
            self._terminate_process(graceful=False)
            raise RuntimeError("GAME ggml runtime was shut down during startup.")

        threading.Thread(
            target=self._drain_stdout,
            args=(process, self._messages),
            name="game-ggml-stdout",
            daemon=True,
        ).start()
        threading.Thread(
            target=self._drain_stderr,
            args=(process,),
            name="game-ggml-stderr",
            daemon=True,
        ).start()

        try:
            self._wait_for_ready(timeout)
        except BaseException:
            self._terminate_process(graceful=False)
            raise
        with self._state_lock:
            shutdown_requested = self._stopped
        if shutdown_requested:
            self._terminate_process(graceful=False)
            raise RuntimeError("GAME ggml runtime was shut down during startup.")

    def _wait_for_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + max(timeout, 0.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"GAME ggml runtime did not become ready within {timeout:g}s."
                    + (f"\n{self._stderr_text()}" if self._stderr_text() else "")
                )
            try:
                message = self._messages.get(timeout=remaining)
            except queue.Empty:
                continue
            if message is None:
                raise RuntimeError(
                    "GAME ggml runtime exited before becoming ready."
                    + (f"\n{self._stderr_text()}" if self._stderr_text() else "")
                )
            kind = message.get("type")
            if kind == "ready":
                return
            if kind == "error":
                raise RuntimeError(f"GAME ggml runtime failed to start: {message.get('message', 'unknown error')}")

    def _wait_for_response(self, timeout: float, abort_event: threading.Event | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + max(timeout, 0.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"GAME ggml inference timed out after {timeout:g}s.")
            if abort_event is not None and abort_event.is_set():
                raise RuntimeError("GAME ggml request write failed.")
            try:
                wait = remaining if abort_event is None else min(remaining, 0.2)
                message = self._messages.get(timeout=wait)
            except queue.Empty:
                continue
            if message is None:
                raise RuntimeError(
                    "GAME ggml runtime exited during inference."
                    + (f"\n{self._stderr_text()}" if self._stderr_text() else "")
                )
            return message

    @staticmethod
    def _send_quit(process: subprocess.Popen[bytes]) -> None:
        try:
            if process.stdin is not None:
                process.stdin.write(struct.pack("<I", _MAGIC_QUIT))
                process.stdin.flush()
        except Exception:  # noqa: BLE001 - best effort graceful quit
            pass

    @staticmethod
    def _write_payload(
        process: subprocess.Popen[bytes],
        payload: bytes,
        errors: list[BaseException],
        abort_event: threading.Event,
    ) -> None:
        """Write the complete payload on a worker thread, honouring short writes."""
        try:
            stream = process.stdin
            if stream is None:
                raise RuntimeError("GAME ggml runtime stdin is unavailable.")
            view = memoryview(payload)
            sent = 0
            while sent < len(payload):
                try:
                    count = stream.write(view[sent:])
                except BlockingIOError:
                    time.sleep(0.01)
                    continue
                if count is None:
                    # Non-blocking stream: wait briefly for pipe capacity.
                    time.sleep(0.01)
                    continue
                if count <= 0:
                    raise BrokenPipeError("GAME ggml runtime wrote zero bytes.")
                sent += int(count)
            stream.flush()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the caller
            errors.append(exc)
            abort_event.set()

    def _terminate_process(self, *, graceful: bool = True) -> None:
        with self._state_lock:
            process = self._process
            self._process = None
        if process is None:
            return
        try:
            if process.poll() is None:
                if graceful:
                    # Never let a full/stalled stdin pipe block cleanup: the
                    # quit frame is sent from a helper thread with a timeout.
                    quitter = threading.Thread(
                        target=self._send_quit,
                        args=(process,),
                        name="game-ggml-quit",
                        daemon=True,
                    )
                    quitter.start()
                    quitter.join(timeout=1.0)
                    if process.poll() is None:
                        try:
                            process.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                if process.poll() is None:
                    try:
                        process.kill()
                    except Exception:  # noqa: BLE001
                        process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
        except Exception:  # noqa: BLE001 - shutdown must never leak an exception
            pass
        finally:
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:  # noqa: BLE001
                    pass

    def shutdown(self) -> None:
        """Stop the runtime process and release its GPU resources."""
        # Do not wait for _io_lock: if an inference is blocked waiting for the
        # child, killing it here must be able to interrupt that exchange.
        with self._state_lock:
            self._stopped = True
        self._terminate_process()

    release = shutdown

    def __del__(self):
        try:
            self.shutdown()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def infer_batch(
        self,
        *,
        waveforms: np.ndarray,
        durations: np.ndarray,
        known_durations: np.ndarray | None,
        boundary_threshold: float,
        boundary_radius: int,
        score_threshold: float,
        language: int = 0,
        ts: list[float] | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        waveforms = np.asarray(waveforms, dtype=np.float32)
        if waveforms.ndim != 2 or waveforms.shape[0] == 0:
            return []
        durations = np.asarray(durations, dtype=np.float32).reshape(-1)
        batch_size = int(waveforms.shape[0])

        ts_list = [float(value) for value in ts] if ts is not None else []
        if self.loop and ts_list:
            request_ts = ts_list
            nsteps = len(request_ts)
            t0 = request_ts[0]
        else:
            # Mirrors the ONNX loop: without a schedule the segmenter runs a
            # single deterministic pass at t=0.
            request_ts = []
            nsteps = 1
            t0 = 0.0
        ts_array = np.asarray(request_ts, dtype=np.float32)

        timeout = _env_timeout("V2M_GAME_GGML_TIMEOUT", 900.0)
        results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        with self._io_lock:
            if self._stopped:
                raise RuntimeError("GAME ggml runtime has been shut down.")
            if self._process is None or self._process.poll() is not None:
                self._terminate_process(graceful=False)
                self._start_process()

            for index in range(batch_size):
                total_samples = int(waveforms.shape[1])
                duration = float(durations[index]) if index < durations.size else 0.0
                if duration > 0.0:
                    n_samples = int(round(duration * self.samplerate))
                    n_samples = min(total_samples, max(1, n_samples))
                else:
                    n_samples = total_samples

                known: list[float] = []
                if known_durations is not None:
                    row = np.asarray(known_durations[index], dtype=np.float32).reshape(-1)
                    known = [float(value) for value in row if float(value) > 0.0]

                payload = _build_request(
                    language=int(language),
                    seed=_DEFAULT_SEED,
                    nsteps=nsteps,
                    seg_threshold=float(boundary_threshold),
                    seg_radius=int(boundary_radius),
                    est_threshold=float(score_threshold),
                    waveform=waveforms[index, :n_samples],
                    known_durations=np.asarray(known, dtype=np.float32),
                    d3pm_ts=ts_array,
                    t0=t0,
                )
                process = self._process
                if process is None or process.stdin is None:
                    self._terminate_process(graceful=False)
                    raise RuntimeError("GAME ggml runtime is not running.")
                deadline = time.monotonic() + timeout
                writer_errors: list[BaseException] = []
                abort_event = threading.Event()
                writer = threading.Thread(
                    target=self._write_payload,
                    args=(process, payload, writer_errors, abort_event),
                    name="game-ggml-stdin",
                    daemon=True,
                )
                writer.start()
                try:
                    message = self._wait_for_response(
                        max(0.0, deadline - time.monotonic()), abort_event
                    )
                except BaseException as exc:
                    # Kill the child so a blocked stdin write is released;
                    # never send a synchronous quit frame on this path.
                    self._terminate_process(graceful=False)
                    writer.join(timeout=2.0)
                    if writer_errors and not isinstance(exc, (TimeoutError, KeyboardInterrupt)):
                        stderr = self._stderr_text()
                        raise RuntimeError(
                            f"GAME ggml request write failed: {writer_errors[0]}"
                            + (f"\n{stderr}" if stderr else "")
                        ) from writer_errors[0]
                    raise
                writer.join(timeout=2.0)
                if writer.is_alive():
                    self._terminate_process(graceful=False)
                    raise TimeoutError(f"GAME ggml request write timed out after {timeout:g}s.")
                if writer_errors:
                    self._terminate_process(graceful=False)
                    stderr = self._stderr_text()
                    raise RuntimeError(
                        f"GAME ggml request write failed: {writer_errors[0]}"
                        + (f"\n{stderr}" if stderr else "")
                    ) from writer_errors[0]
                kind = message.get("type")
                if kind == "error":
                    self._terminate_process(graceful=False)
                    raise RuntimeError(f"GAME ggml inference failed: {message.get('message', 'unknown error')}")
                if kind != "notes":
                    self._terminate_process(graceful=False)
                    raise RuntimeError(f"Unexpected GAME ggml response: {message!r}")

                notes = message.get("notes") or []
                note_durations = np.asarray([float(note.get("d", 0.0)) for note in notes], dtype=np.float32)
                presence = np.asarray([int(note.get("v", 0)) for note in notes], dtype=np.int64)
                scores = np.asarray([float(note.get("p", 0.0)) for note in notes], dtype=np.float32)
                results.append((note_durations, presence, scores))

        return results
