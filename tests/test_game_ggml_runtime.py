from __future__ import annotations

import json
import struct
import threading
from pathlib import Path

import numpy as np
import pytest

from inference.game import ggml_runtime


class _Pipe:
    def __init__(self, lines=None):
        self._lines = list(lines or [])

    def readline(self):
        return self._lines.pop(0) if self._lines else b""

    def close(self):
        pass


class _Stdin:
    def __init__(self):
        self.data = bytearray()
        self.closed = False

    def write(self, payload):
        self.data.extend(payload)
        return len(payload)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeProcess:
    instances = []
    response = (
        b'{"type":"notes","count":2,"notes":['
        b'{"o":0.0,"d":0.5,"p":60.2,"v":1},'
        b'{"o":0.5,"d":0.4,"p":0.0,"v":0}]}\n'
    )

    def __init__(self, command, **kwargs):
        self.command = command
        self.kwargs = kwargs
        self.stdin = _Stdin()
        # infer_batch sends one request per item; provide one notes reply each.
        self.stdout = _Pipe([b'{"type":"ready"}\n', self.response, self.response])
        self.stderr = _Pipe([b"[serve] loading model\n", b"[serve] model loaded\n"])
        self.returncode = None
        self.terminated = False
        _FakeProcess.instances.append(self)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.terminate()


def _make_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "game"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "samplerate": 44100,
                "timestep": 0.01,
                "loop": True,
                "languages": {"en": 1, "ja": 2, "yue": 3, "zh": 4},
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "game_medium.gguf").write_bytes(b"fake gguf")
    (model_dir / ggml_runtime._cli_filename()).write_bytes(b"fake cli")
    return model_dir


@pytest.fixture
def fake_backend(monkeypatch):
    _FakeProcess.instances = []
    monkeypatch.setattr(ggml_runtime.GameGgmlModel, "_probe_backend", lambda self: "Vulkan0")
    monkeypatch.setattr(ggml_runtime.subprocess, "Popen", _FakeProcess)
    return _FakeProcess


def test_game_ggml_loads_runtime_and_reports_backend(monkeypatch, tmp_path, fake_backend):
    model_dir = _make_model_dir(tmp_path)
    model = ggml_runtime.GameGgmlModel(model_dir, requested_device="cpu")
    try:
        assert model.provider_name == "game_ggml:Vulkan0"
        assert model.samplerate == 44100
        assert model.timestep == pytest.approx(0.01)
        process = fake_backend.instances[-1]
        assert process.command == [
            str(model_dir / ggml_runtime._cli_filename()),
            "serve",
            str(model_dir / "game_medium.gguf"),
        ]
        assert process.kwargs["cwd"] == str(model_dir)
        assert process.kwargs["bufsize"] == 0
    finally:
        model.shutdown()


def test_game_ggml_infer_batch_packs_v2_request_and_decodes_notes(tmp_path, fake_backend):
    model_dir = _make_model_dir(tmp_path)
    model = ggml_runtime.GameGgmlModel(model_dir)
    try:
        waveforms = np.zeros((2, 44100), dtype=np.float32)
        waveforms[0, :5] = [0.1, 0.2, 0.3, 0.4, 0.5]
        durations = np.array([0.5, 1.0], dtype=np.float32)
        known = np.array([[0.2, 0.3, 0.0], [0.1, 0.0, 0.0]], dtype=np.float32)

        results = model.infer_batch(
            waveforms=waveforms,
            durations=durations,
            known_durations=known,
            boundary_threshold=0.2,
            boundary_radius=2,
            score_threshold=0.25,
            language=0,
            ts=[0.0, 0.5],
        )

        assert len(results) == 2
        note_durations, presence, scores = results[0]
        assert note_durations.tolist() == pytest.approx([0.5, 0.4])
        assert presence.tolist() == [1, 0]
        assert scores.tolist() == pytest.approx([60.2, 0.0])

        process = fake_backend.instances[-1]
        payload = bytes(process.stdin.data)
        header = ggml_runtime._REQUEST_V2.unpack_from(payload, 0)
        assert header[0] == ggml_runtime._MAGIC_INFERENCE_V2
        assert header[1] == 0  # language
        assert header[2] == ggml_runtime._DEFAULT_SEED
        assert header[3] == 2  # nsteps = len(ts)
        assert header[4] == pytest.approx(0.2)
        assert header[5] == 2
        assert header[6] == pytest.approx(0.25)
        assert header[7] == 22050  # trimmed from 44100 to duration 0.5s
        assert header[8] == 2  # known durations (zeros dropped)
        assert header[9] == 2  # ts count
        assert header[10] == pytest.approx(0.0)

        offset = 48
        first_waveform = np.frombuffer(payload, dtype="<f4", count=22050, offset=offset)
        assert first_waveform[:5].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
        offset += 22050 * 4
        first_known = np.frombuffer(payload, dtype="<f4", count=2, offset=offset)
        assert first_known.tolist() == pytest.approx([0.2, 0.3])
        offset += 2 * 4
        first_ts = np.frombuffer(payload, dtype="<f4", count=2, offset=offset)
        assert first_ts.tolist() == pytest.approx([0.0, 0.5])
        offset += 2 * 4
        # The second item is its own V2 request: 48-byte header + 1.0s = 44100
        # samples + one known duration [0.1] + the two ts values.
        second_offset = offset
        second_header = ggml_runtime._REQUEST_V2.unpack_from(payload, second_offset)
        assert second_header[0] == ggml_runtime._MAGIC_INFERENCE_V2
        assert second_header[7] == 44100
        assert second_header[8] == 1
        assert second_header[9] == 2
        assert second_offset + 48 + 44100 * 4 + 4 + 8 == len(payload)
    finally:
        process = fake_backend.instances[-1]
        model.shutdown()
        assert bytes(process.stdin.data).endswith(struct.pack("<I", ggml_runtime._MAGIC_QUIT))
        assert process.stdin.closed


def test_loop_disabled_uses_single_step_without_explicit_ts(tmp_path, fake_backend):
    model_dir = _make_model_dir(tmp_path)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config["loop"] = False
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    model = ggml_runtime.GameGgmlModel(model_dir)
    try:
        model.infer_batch(
            waveforms=np.zeros((1, 100), dtype=np.float32),
            durations=np.array([100 / 44100], dtype=np.float32),
            known_durations=None,
            boundary_threshold=0.2,
            boundary_radius=2,
            score_threshold=0.2,
            ts=[0.0, 0.5],
        )
        payload = bytes(fake_backend.instances[-1].stdin.data)
        header = ggml_runtime._REQUEST_V2.unpack_from(payload, 0)
        assert header[3] == 1  # nsteps
        assert header[9] == 0  # no explicit ts sent
    finally:
        model.shutdown()


def test_resolve_runtime_paths_accepts_direct_gguf_and_explains_missing_cli(tmp_path):
    model_dir = _make_model_dir(tmp_path)
    alternate = model_dir / "alternate.gguf"
    alternate.write_bytes(b"alternate gguf")
    executable, model_path, config = ggml_runtime._resolve_runtime_paths(model_dir / "game_medium.gguf")
    assert executable == model_dir / ggml_runtime._cli_filename()
    assert model_path == model_dir / "game_medium.gguf"
    assert config == model_dir / "config.json"

    # An explicitly selected GGUF must win over the preferred default name.
    _executable, alternate_path, _config = ggml_runtime._resolve_runtime_paths(alternate)
    assert alternate_path == alternate.resolve()

    (model_dir / ggml_runtime._cli_filename()).unlink()
    with pytest.raises(FileNotFoundError, match="download_game_runtime.py"):
        ggml_runtime._resolve_runtime_paths(model_dir)


def test_invalid_start_timeout_is_rejected_before_spawning(monkeypatch, tmp_path, fake_backend):
    model_dir = _make_model_dir(tmp_path)
    monkeypatch.setenv("V2M_GAME_GGML_START_TIMEOUT", "not-a-number")
    with pytest.raises(ValueError, match="V2M_GAME_GGML_START_TIMEOUT"):
        ggml_runtime.GameGgmlModel(model_dir)
    assert fake_backend.instances == []


class _ShortWriteStdin(_Stdin):
    def write(self, payload):
        chunk = bytes(payload[:7])
        self.data.extend(chunk)
        return len(chunk)


def test_request_write_loop_handles_short_writes(tmp_path, fake_backend, monkeypatch):
    class _ShortWriteProcess(_FakeProcess):
        def __init__(self, command, **kwargs):
            super().__init__(command, **kwargs)
            self.stdin = _ShortWriteStdin()

    _FakeProcess.instances = []
    monkeypatch.setattr(ggml_runtime.subprocess, "Popen", _ShortWriteProcess)
    model_dir = _make_model_dir(tmp_path)
    model = ggml_runtime.GameGgmlModel(model_dir)
    try:
        model.infer_batch(
            waveforms=np.zeros((1, 100), dtype=np.float32),
            durations=np.array([100 / 44100], dtype=np.float32),
            known_durations=None,
            boundary_threshold=0.2,
            boundary_radius=2,
            score_threshold=0.2,
        )
        payload = bytes(_FakeProcess.instances[-1].stdin.data)
        header = ggml_runtime._REQUEST_V2.unpack_from(payload, 0)
        assert header[7] == 100
        assert len(payload) == 48 + 100 * 4
    finally:
        model.shutdown()


def test_blocked_stdin_write_is_bounded_by_inference_deadline(tmp_path, fake_backend, monkeypatch):
    class _BlockingStdin(_Stdin):
        def __init__(self):
            super().__init__()
            self.released = threading.Event()

        def write(self, payload):
            self.released.wait(timeout=5)
            raise BrokenPipeError("child was killed")

    class _BlockingProcess(_FakeProcess):
        def __init__(self, command, **kwargs):
            super().__init__(command, **kwargs)
            self.stdin = _BlockingStdin()
            # No notes response: the server appears alive but never replies.
            done = threading.Event()
            lines = [b'{"type":"ready"}\n']

            class _SilentPipe(_Pipe):
                def readline(self):
                    if lines:
                        return lines.pop(0)
                    done.wait(timeout=5)
                    return b""

                def close(self):
                    done.set()

            self.stdout = _SilentPipe()
            self.killed = False

        def kill(self):
            self.killed = True
            self.stdin.released.set()
            self.returncode = 0

    _FakeProcess.instances = []
    monkeypatch.setattr(ggml_runtime.subprocess, "Popen", _BlockingProcess)
    monkeypatch.setenv("V2M_GAME_GGML_TIMEOUT", "0.2")
    model_dir = _make_model_dir(tmp_path)
    model = ggml_runtime.GameGgmlModel(model_dir)
    try:
        with pytest.raises(TimeoutError):
            model.infer_batch(
                waveforms=np.zeros((1, 100), dtype=np.float32),
                durations=np.array([100 / 44100], dtype=np.float32),
                known_durations=None,
                boundary_threshold=0.2,
                boundary_radius=2,
                score_threshold=0.2,
            )
        assert _FakeProcess.instances[-1].killed is True
    finally:
        model.shutdown()


def test_stale_legacy_migration_preserves_custom_and_native_paths(tmp_path):
    from inference.game.runtime_layout import is_stale_legacy_game_default

    project = tmp_path / "project"
    (project / "models").mkdir(parents=True)
    # A custom external directory with the legacy name is not the old default.
    custom = tmp_path / "models" / "GAME-1.0.3-medium-onnx"
    custom.mkdir(parents=True)
    assert not is_stale_legacy_game_default(str(custom), project)
    # The real old default (without a native runtime) is migrated.
    legacy = project / "models" / "GAME-1.0.3-medium-onnx"
    legacy.mkdir()
    assert is_stale_legacy_game_default("models/GAME-1.0.3-medium-onnx", project)
    # If a native runtime was placed in the old default folder, keep it.
    _make_game_files(legacy)
    assert not is_stale_legacy_game_default("models/GAME-1.0.3-medium-onnx", project)


def _make_game_files(directory: Path) -> None:
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / ggml_runtime._cli_filename()).write_bytes(b"cli")
    (directory / "game_medium.gguf").write_bytes(b"gguf")


def test_native_runtime_layout_accepts_bin_and_override(monkeypatch, tmp_path):
    from inference.game.runtime_layout import has_native_game_runtime, is_stale_legacy_game_default

    monkeypatch.delenv("V2M_GAME_GGML_CLI", raising=False)
    project = tmp_path / "project"
    legacy = project / "models" / "GAME-1.0.3-medium-onnx"
    (legacy / "bin").mkdir(parents=True)
    (legacy / "config.json").write_text("{}", encoding="utf-8")
    (legacy / "game_medium.gguf").write_bytes(b"gguf")
    (legacy / "bin" / ggml_runtime._cli_filename()).write_bytes(b"cli")
    assert has_native_game_runtime(legacy)
    assert not is_stale_legacy_game_default("models/GAME-1.0.3-medium-onnx", project)

    directory = tmp_path / "model-only"
    directory.mkdir()
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "game_medium.gguf").write_bytes(b"gguf")
    override = tmp_path / "custom-cli"
    override.write_bytes(b"cli")
    monkeypatch.setenv("V2M_GAME_GGML_CLI", str(override))
    assert has_native_game_runtime(directory)
    monkeypatch.setenv("V2M_GAME_GGML_CLI", str(tmp_path / "missing-cli"))
    assert not has_native_game_runtime(directory)
