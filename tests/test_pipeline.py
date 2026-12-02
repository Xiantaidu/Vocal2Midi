import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from application.config import PipelineConfig
from application.pipeline import run_auto_lyric_job, _validate_model_paths
from application.exceptions import (
    ModelNotFoundError,
    CancellationError,
    Vocal2MidiError,
)


class TestValidateModelPaths:

    @pytest.fixture
    def base_cfg(self):
        return PipelineConfig(
            audio_path="test.wav",
            output_filename="output",
            output_dir=Path("/tmp"),
            game_model_dir="/does/not/exist/game",
            hfa_model_dir="/does/not/exist/hfa",
            asr_model_path="/does/not/exist/asr",
            alignment_engine="hfa",
            device="cpu",
            language="zh",
            ts=[0.0],
        )

    def test_missing_all_paths_raises(self, base_cfg):
        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "GAME" in exc_info.value.details
        assert "HubertFA" in exc_info.value.details
        assert "ASR" in exc_info.value.details

    def test_missing_partial_paths_raises(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        # hfa_model_dir and asr_model_path still invalid

        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "GAME" not in exc_info.value.details
        assert "HubertFA" in exc_info.value.details
        assert "ASR" in exc_info.value.details

    def test_all_valid_paths_passes(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing
        base_cfg.asr_model_path = existing

        _validate_model_paths(base_cfg)

    def test_svp_pitch_curve_requires_rmvpe_model(self, base_cfg, tmp_path):
        base_cfg.output_lyrics = False
        base_cfg.game_model_dir = str(tmp_path)
        base_cfg.output_formats = ["svp"]
        base_cfg.output_pitch_curve = True

        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "RMVPE" in exc_info.value.details

    def test_empty_string_path_raises(self, base_cfg):
        base_cfg.game_model_dir = ""
        base_cfg.hfa_model_dir = "/exists"
        base_cfg.asr_model_path = "/exists"

        with pytest.raises(ModelNotFoundError):
            _validate_model_paths(base_cfg)

    def test_no_lyrics_mode_only_requires_game_model(self, base_cfg, tmp_path):
        base_cfg.output_lyrics = False
        base_cfg.game_model_dir = str(tmp_path)
        base_cfg.hfa_model_dir = "/does/not/exist/hfa"
        base_cfg.asr_model_path = "/does/not/exist/asr"

        _validate_model_paths(base_cfg)

    def test_zh_pinyin_engine_skips_qwen_path_check(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing
        base_cfg.pinyin_asr_model_path = existing
        base_cfg.asr_model_path = "/does/not/exist/asr"
        base_cfg.chinese_asr_engine = "pinyin"

        _validate_model_paths(base_cfg)

    def test_zh_qwen_engine_requires_qwen_path(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing

        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "Pinyin ASR" not in exc_info.value.details
        assert "ASR" in exc_info.value.details

    def test_ja_qwen_engine_bypasses_romaji_path_check(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing
        base_cfg.asr_model_path = existing
        base_cfg.language = "ja"
        base_cfg.japanese_asr_engine = "qwen"
        base_cfg.phoneme_asr_model_path = "/does/not/exist/romaji"

        _validate_model_paths(base_cfg)

    def test_cantonese_requires_tifa_model_path(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.asr_model_path = existing
        base_cfg.language = "yue"
        base_cfg.tifa_model_path = ""
        base_cfg.hfa_model_dir = existing

        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "TiFA" in exc_info.value.details

    def test_ja_romaji_engine_requires_existing_romaji_path(self, base_cfg, tmp_path):
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing
        base_cfg.language = "ja"
        base_cfg.phoneme_asr_model_path = "/does/not/exist/romaji"

        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "Phoneme ASR" in exc_info.value.details

    def test_ja_romaji_engine_does_not_require_qwen_path(self, base_cfg, tmp_path):
        # Regression: selecting RomajiASR must not demand the unused Qwen model.
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing
        base_cfg.language = "ja"
        base_cfg.phoneme_asr_model_path = existing
        base_cfg.asr_model_path = "/does/not/exist/qwen"

        _validate_model_paths(base_cfg)

    def test_ja_romaji_engine_with_unset_path_falls_back_to_qwen(
        self, base_cfg, tmp_path, monkeypatch
    ):
        # No romaji model resolves at all: runtime degrades to Qwen, so it is
        # required even though the engine selection says "romaji".
        import application.pipeline as pipeline_module

        monkeypatch.setattr(pipeline_module, "_select_romaji_asr_path", lambda path: None)
        existing = str(tmp_path)
        base_cfg.game_model_dir = existing
        base_cfg.hfa_model_dir = existing
        base_cfg.language = "ja"
        base_cfg.phoneme_asr_model_path = ""

        with pytest.raises(ModelNotFoundError) as exc_info:
            _validate_model_paths(base_cfg)
        assert "ASR" in exc_info.value.details


class TestRunAutoLyricJob:

    @pytest.fixture
    def valid_cfg(self, tmp_path):
        return PipelineConfig(
            audio_path="test.wav",
            output_filename="output",
            output_dir=tmp_path,
            game_model_dir=str(tmp_path),
            hfa_model_dir=str(tmp_path),
            tifa_model_path=str(tmp_path),
            asr_model_path=str(tmp_path),
            device="cpu",
            language="zh",
            ts=[0.0],
        )

    @patch("application.pipeline.auto_lyric_hybrid_pipeline")
    def test_successful_execution(self, mock_pipeline, valid_cfg):
        run_auto_lyric_job(valid_cfg)

        mock_pipeline.assert_called_once()
        call_args = mock_pipeline.call_args.kwargs
        assert call_args["audio_path"] == "test.wav"
        assert call_args["language"] == "zh"
        assert call_args["device"] == "cpu"

    @patch("application.pipeline.auto_lyric_hybrid_pipeline")
    def test_cancellation_before_start(self, mock_pipeline, valid_cfg):
        valid_cfg.cancel_checker = lambda: True

        with pytest.raises(CancellationError) as exc_info:
            run_auto_lyric_job(valid_cfg)

        assert "cancelled before starting" in str(exc_info.value).lower()
        mock_pipeline.assert_not_called()

    @patch("application.pipeline.auto_lyric_hybrid_pipeline")
    def test_cancel_checker_not_called_when_none(self, mock_pipeline, valid_cfg):
        valid_cfg.cancel_checker = None

        run_auto_lyric_job(valid_cfg)
        mock_pipeline.assert_called_once()

    @patch("application.pipeline.auto_lyric_hybrid_pipeline")
    def test_pipeline_interrupted_error_converted(self, mock_pipeline, valid_cfg):
        mock_pipeline.side_effect = InterruptedError("interrupted")

        with pytest.raises(CancellationError):
            run_auto_lyric_job(valid_cfg)

    @patch("application.pipeline.auto_lyric_hybrid_pipeline")
    def test_generic_exception_converted(self, mock_pipeline, valid_cfg):
        mock_pipeline.side_effect = RuntimeError("Something went wrong")

        with pytest.raises(Vocal2MidiError) as exc_info:
            run_auto_lyric_job(valid_cfg)

        assert "Pipeline execution failed" in str(exc_info.value)
        assert "Something went wrong" in exc_info.value.details
