"""Per-song work performed by the batch stage scheduler."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from inference.pipeline import auto_lyric_hybrid as pipeline


@dataclass
class BatchJobServices:
    log: Callable[[str], None]
    cancel_checker: Callable[[], bool] | None
    asr_session: object | None
    text_dir: Callable[[object], Path]
    matcher_cache: dict


def run_asr_for(item, services: BatchJobServices) -> None:
    from inference.pipeline import lyric_alignment

    cfg = item.config
    item.chunks = pipeline.read_chunk_audio(item.base_chunks, 44100, item.storage_dir)
    try:
        temp_dir = services.text_dir(item)
        temp_dir.mkdir(parents=True, exist_ok=True)
        ctx = pipeline._prepare_context(
            cfg.audio_path, cfg.output_filename, cfg.output_dir, cfg.output_formats,
            cfg.language, cfg.chinese_asr_engine, cfg.lyric_output_mode,
            cfg.tempo, cfg.batch_size, cfg.asr_batch_size,
            cfg.slice_min_sec, cfg.slice_max_sec, cfg.device,
        )
        matcher = pipeline.prepare_lyric_matcher(cfg, cache=services.matcher_cache)
        services.log(f"[{item.name}] Speech recognition")

        engine, ja_wants_romaji, phoneme_asr_path = lyric_alignment._select_phoneme_engine(
            ctx.language,
            ctx.lyric_output_mode,
            ctx.use_pinyin_asr,
            cfg.japanese_asr_engine,
            cfg.phoneme_asr_model_path,
            cfg.pinyin_asr_model_path,
        )
        if engine == "romaji":
            chars_dict, chunk_logs = lyric_alignment.run_romaji_asr(
                item.chunks, 44100, temp_dir, matcher,
                asr_model_path=phoneme_asr_path or cfg.phoneme_asr_model_path,
                device=ctx.device,
                language=ctx.language,
                lyric_output_mode=ctx.lyric_output_mode,
                asr_batch_size=cfg.asr_batch_size,
                cancel_checker=services.cancel_checker,
            )
        elif engine == "pinyin":
            chars_dict, chunk_logs = lyric_alignment.run_pinyin_asr(
                item.chunks, 44100, temp_dir, matcher,
                asr_model_path=phoneme_asr_path or cfg.pinyin_asr_model_path,
                device=ctx.device,
                language=ctx.language,
                lyric_output_mode=ctx.lyric_output_mode,
                asr_batch_size=cfg.asr_batch_size,
                cancel_checker=services.cancel_checker,
            )
        else:
            if ctx.language == "ja" and ctx.lyric_output_mode in {"romaji", "kana"} and ja_wants_romaji:
                services.log(
                    f"[{item.name}] mora ASR model missing; falling back to text ASR + Japanese G2P."
                )
            chars_dict, chunk_logs = lyric_alignment.run_qwen_asr_and_fa(
                item.chunks, 44100, temp_dir, matcher,
                asr_model_path=cfg.asr_model_path,
                device=ctx.device,
                asr_batch_size=cfg.asr_batch_size,
                language=ctx.language,
                lyric_output_mode=ctx.lyric_output_mode,
                cancel_checker=services.cancel_checker,
                asr_session=services.asr_session,
                japanese_g2p_engine=cfg.japanese_g2p_engine,
                kashi_g2p_model_path=cfg.kashi_g2p_model_path,
                lrc_context_text=cfg.original_lyrics if cfg.lrc_context else None,
            )
        if not chars_dict:
            services.log(f"[{item.name}] no usable ASR text; falling back to pitch-only notes.")
        item.asr = lyric_alignment._AlignmentOutcome(
            chars_dict=chars_dict,
            pred_dict={},
            chunk_logs=chunk_logs,
            aligned=False,
        )
    finally:
        pipeline.release_chunk_audio(item.chunks)
        item.chunks = None


def run_alignment_for(item, services: BatchJobServices) -> None:
    from inference.pipeline import lyric_alignment

    cfg = item.config
    if item.asr is None or not item.asr.chars_dict:
        return
    item.chunks = pipeline.read_chunk_audio(item.base_chunks, 44100, item.storage_dir)
    ctx = pipeline._prepare_context(
        cfg.audio_path, cfg.output_filename, cfg.output_dir, cfg.output_formats,
        cfg.language, cfg.chinese_asr_engine, cfg.lyric_output_mode,
        cfg.tempo, cfg.batch_size, cfg.asr_batch_size,
        cfg.slice_min_sec, cfg.slice_max_sec, cfg.device,
    )
    matcher = pipeline.prepare_lyric_matcher(cfg, cache=services.matcher_cache)
    services.log(f"[{item.name}] Forced alignment")

    try:
        outcome = lyric_alignment._run_lyric_alignment(
            item.chunks, 44100, ctx, matcher,
            asr_model_path=cfg.asr_model_path,
            hfa_model_dir=cfg.hfa_model_dir,
            tifa_model_path=cfg.tifa_model_path,
            alignment_engine=cfg.alignment_engine,
            phoneme_asr_model_path=cfg.phoneme_asr_model_path,
            pinyin_asr_model_path=cfg.pinyin_asr_model_path,
            japanese_asr_engine=cfg.japanese_asr_engine,
            japanese_g2p_engine=cfg.japanese_g2p_engine,
            kashi_g2p_model_path=cfg.kashi_g2p_model_path,
            asr_batch_size=cfg.asr_batch_size,
            asr_session=services.asr_session,
            cancel_checker=services.cancel_checker,
            text_dir=services.text_dir(item),
            asr_result=(item.asr.chars_dict, item.asr.chunk_logs),
        )
    finally:
        pipeline.release_chunk_audio(item.chunks)
        item.chunks = None
    item.outcome = lyric_alignment._AlignmentOutcome(
        chars_dict=outcome.chars_dict or item.asr.chars_dict,
        pred_dict=outcome.pred_dict,
        chunk_logs=outcome.chunk_logs or item.asr.chunk_logs,
        aligned=outcome.aligned,
    )


def run_game_for(item, services: BatchJobServices) -> None:
    from inference.pipeline.auto_lyric_hybrid import pipeline_stage_game

    item.chunks = pipeline.read_chunk_audio(item.base_chunks, 44100, item.storage_dir)
    services.log(f"[{item.name}] Note extraction")
    try:
        item.chunk_notes = pipeline_stage_game(
            item.config,
            item.chunks,
            cancel_checker=services.cancel_checker,
        )
    finally:
        pipeline.release_chunk_audio(item.chunks)
        item.chunks = None


def run_legacy_game_for(item, services: BatchJobServices) -> None:
    from inference.pipeline.auto_lyric_hybrid import pipeline_stage_legacy_game

    item.chunks = pipeline.read_chunk_audio(item.base_chunks, 44100, item.storage_dir)
    services.log(f"[{item.name}] Lyric-constrained note extraction")
    outcome = item.outcome if item.outcome is not None else item.asr
    try:
        item.chunk_notes = pipeline_stage_legacy_game(
            item.config,
            item.chunks,
            outcome,
            cancel_checker=services.cancel_checker,
        )
    finally:
        pipeline.release_chunk_audio(item.chunks)
        item.chunks = None


def run_export_for(item, services: BatchJobServices) -> None:
    from inference.pipeline.auto_lyric_hybrid import pipeline_stage_export

    services.log(f"[{item.name}] Lyric mapping and export")
    outcome = item.outcome if item.outcome is not None else item.asr
    pipeline_stage_export(
        item.config,
        item.base_chunks or [],
        item.chunk_notes or [],
        outcome,
        rmvpe_result=item.rmvpe_result,
        storage_dir=item.storage_dir,
        cancel_checker=services.cancel_checker,
    )
