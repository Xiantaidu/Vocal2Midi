import pathlib
import sys
from dataclasses import dataclass

from application.config import (
    DEFAULT_SLICE_MAX_SEC,
    DEFAULT_SLICE_MIN_SEC,
    validate_slice_bounds,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.API.slicer_api import slice_audio_with_custom_bounds as slice_audio
from inference.io.audio_io import load_audio
from inference.io.note_io import _save_midi, _save_text
from inference.quant.quantization import quantize_notes, should_apply_quantization

from inference.API.lfa_api import create_lyric_matcher, _normalize_lyric_output_mode
from inference.API.game_api import load_game_model, extract_pitches_and_align, extract_pitches_only
from inference.API.rmvpe_api import RmvpeTranscriber
from inference.API.ustx_api import save_ustx
from inference.API.vsqx_api import save_vsqx
from inference.API.svp_api import save_svp
from inference.device_utils import normalize_runtime_device
from inference.pipeline.lyric_alignment import (
    PINYIN_ASR_DEFAULT_DIR,
    PINYIN_ASR_LANGUAGE,
    ROMAJI_ASR_DEFAULT_DIR,
    _run_lyric_alignment,
    _select_pinyin_asr_path,
    _select_romaji_asr_path,
    run_pinyin_asr,
    run_qwen_asr_and_fa,
    run_romaji_asr,
)
from inference.TiFA.textgrid import save_full_song_textgrid
from inference.pipeline.memory_utils import free_memory

import logging

logger = logging.getLogger(__name__)

def _normalize_output_formats(output_formats) -> list[str]:
    if output_formats is None:
        return []
    if isinstance(output_formats, str):
        return [output_formats.lower()]
    return [str(fmt).lower() for fmt in output_formats if fmt]


def _resolve_output_key(output_filename: str, audio_path: str) -> str:
    source_name = output_filename or pathlib.Path(audio_path).name
    output_key = pathlib.Path(source_name).stem
    if not output_key:
        raise ValueError("Output filename cannot be empty")
    return output_key


def normalize_pipeline_language(language: str | None) -> tuple[str, bool]:
    """Map language to the pipeline value and the pinyin-ASR flag."""
    value = str(language or "").strip().lower()
    if value == PINYIN_ASR_LANGUAGE:
        return PINYIN_ASR_LANGUAGE, True
    return value or "zh", False


def _validate_runtime_options(tempo: float, batch_size: int, asr_batch_size: int) -> None:
    if tempo <= 0:
        raise ValueError(f"tempo must be greater than 0, got {tempo}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be greater than 0, got {batch_size}")
    if asr_batch_size <= 0:
        raise ValueError(f"asr_batch_size must be greater than 0, got {asr_batch_size}")


def _validate_slice_runtime_options(
    tempo: float,
    batch_size: int,
    asr_batch_size: int,
    slice_min_sec: float,
    slice_max_sec: float,
) -> None:
    _validate_runtime_options(tempo, batch_size, asr_batch_size)
    validate_slice_bounds(slice_min_sec, slice_max_sec)


def _export_chunk_wavs(chunks, sr: int, output_key: str, output_dir: pathlib.Path, cancel_checker=None) -> None:
    import soundfile as sf

    for chunk_idx, chunk in enumerate(chunks):
        if cancel_checker and cancel_checker():
            raise InterruptedError("Slicing export task was cancelled")
        sf.write(output_dir / f"{output_key}_{chunk_idx:03d}.wav", chunk["waveform"], sr)


def _resolve_rmvpe_path(model_path: str) -> str:
    if not model_path:
        raise ValueError("RMVPE model path cannot be empty")
    return model_path


@dataclass(frozen=True)
class _PipelineContext:
    device: str
    output_key: str
    output_dir: pathlib.Path
    output_formats: list
    output_format_set: frozenset
    language: str
    fa_language: str
    lyric_output_mode: str
    use_pinyin_asr: bool


def _prepare_context(
    audio_path: str,
    output_filename: str,
    output_dir,
    output_formats,
    language: str,
    chinese_asr_engine: str,
    lyric_output_mode: str,
    tempo: float,
    batch_size: int,
    asr_batch_size: int,
    slice_min_sec: float,
    slice_max_sec: float,
    device: str,
) -> _PipelineContext:
    device = normalize_runtime_device(device)
    _validate_slice_runtime_options(tempo, batch_size, asr_batch_size, slice_min_sec, slice_max_sec)
    output_key = _resolve_output_key(output_filename, audio_path)
    output_formats = _normalize_output_formats(output_formats)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    language, use_pinyin_asr = normalize_pipeline_language(language)
    # An explicit "pinyin" Chinese engine routes plain zh to the direct
    # pinyin ASR, exactly like the legacy 'zh-pinyin' language value.
    if language == "zh" and str(chinese_asr_engine or "").strip().lower() == "pinyin":
        language = PINYIN_ASR_LANGUAGE
        use_pinyin_asr = True
    lyric_output_mode = _normalize_lyric_output_mode(language, lyric_output_mode)
    # HFA/GAME/VSQX only know base languages; pinyin ASR is a zh variant.
    fa_language = "zh" if language == PINYIN_ASR_LANGUAGE else language
    return _PipelineContext(
        device=device,
        output_key=output_key,
        output_dir=output_dir,
        output_formats=output_formats,
        output_format_set=frozenset(output_formats),
        language=language,
        fa_language=fa_language,
        lyric_output_mode=lyric_output_mode,
        use_pinyin_asr=use_pinyin_asr,
    )


_RMVPE_TRANSCRIBER_CACHE: dict[tuple[str, str], RmvpeTranscriber] = {}


def _extract_pitch_curve(
    waveform,
    sr,
    *,
    rmvpe_model_path,
    output_format_set,
    output_pitch_curve,
    device,
    cancel_checker,
):
    """RMVPE pitch curve for singing-project export; None when not requested.

    The transcriber is process-cached: recreating its DirectML session per
    song access-violates onnxruntime on the next song.
    """
    if not (output_format_set.intersection({"ustx", "vsqx", "svp"}) and output_pitch_curve):
        return None
    rmvpe_model = _resolve_rmvpe_path(rmvpe_model_path)
    logger.info(f"[Hybrid Pipeline] Running RMVPE from: {rmvpe_model}")
    key = (rmvpe_model, str(device or "").strip().lower() or "auto")
    rmvpe = _RMVPE_TRANSCRIBER_CACHE.get(key)
    if rmvpe is None:
        rmvpe = RmvpeTranscriber(rmvpe_model, device=device)
        _RMVPE_TRANSCRIBER_CACHE[key] = rmvpe
    rmvpe_result = rmvpe.infer(waveform, sr, cancel_checker=cancel_checker)
    logger.info(f"[Hybrid Pipeline] RMVPE done. Frames={len(rmvpe_result.midi_pitch)} step={rmvpe_result.time_step_seconds:.4f}s")
    return rmvpe_result


def _slice_chunks(
    waveform,
    sr,
    *,
    slicing_method,
    slice_min_sec,
    slice_max_sec,
    rmvpe_result,
    cancel_checker,
):
    rmvpe_voiced_mask = None
    rmvpe_step = None
    if rmvpe_result is not None and getattr(rmvpe_result, "voiced_mask", None) is not None:
        rmvpe_voiced_mask = rmvpe_result.voiced_mask
        rmvpe_step = rmvpe_result.time_step_seconds

    chunks = slice_audio(
        waveform,
        sr,
        slicing_method,
        min_len_sec=slice_min_sec,
        max_len_sec=slice_max_sec,
        rmvpe_voiced_mask=rmvpe_voiced_mask,
        rmvpe_time_step_seconds=rmvpe_step,
    )
    if cancel_checker and cancel_checker():
        raise InterruptedError("Task was cancelled")
    if not chunks:
        raise RuntimeError("No audio chunks generated in slicing stage, aborted.")
    return chunks


def _run_game_stage(
    chunks,
    sr,
    ctx: _PipelineContext,
    outcome,
    *,
    ts,
    game_model_dir,
    batch_size,
    seg_threshold,
    seg_radius,
    est_threshold,
    cancel_checker,
):
    """Stage 3: GAME note extraction with per-chunk pitch-only fallback."""
    all_notes = []
    if outcome is not None and outcome.aligned:
        logger.info("\n--- Stage 3/3: Loading GAME model ---")
    else:
        if "chunks" in ctx.output_format_set:
            _export_chunk_wavs(chunks, sr, ctx.output_key, ctx.output_dir, cancel_checker=cancel_checker)
        if outcome is not None:
            logger.warning("\n--- Fallback: Loading GAME model (pitch-only mode) ---")
        else:
            logger.info("\n--- Stage 1/1: Loading GAME model (No-Lyrics Mode) ---")

    game_model = load_game_model(game_model_dir, device=ctx.device)
    try:
        if cancel_checker and cancel_checker():
            raise InterruptedError("Task was cancelled")
        logger.info("--------------------------------------\n")

        if outcome is not None and outcome.aligned:
            aligned_result = extract_pitches_and_align(
                chunks, sr, outcome.pred_dict, outcome.chars_dict, game_model, ts,
                seg_threshold, seg_radius, est_threshold, batch_size,
                cancel_checker=cancel_checker,
                language=ctx.fa_language,
            )
            if isinstance(aligned_result, tuple):
                all_notes, processed_aligned_chunks = aligned_result
            else:
                all_notes = aligned_result
                processed_aligned_chunks = set()
            fallback_chunks = []
            for chunk_idx, chunk in enumerate(chunks):
                if chunk_idx not in processed_aligned_chunks:
                    fallback_chunks.append(chunk)
            if fallback_chunks:
                logger.warning(
                    f"[Warning] Running pitch-only GAME fallback for "
                    f"{len(fallback_chunks)} chunk(s) without usable lyric alignment."
                )
                all_notes.extend(
                    extract_pitches_only(
                        fallback_chunks, sr, game_model, ts,
                        seg_threshold, seg_radius, est_threshold, batch_size,
                        cancel_checker=cancel_checker,
                        language=ctx.fa_language,
                    )
                )
        else:
            all_notes = extract_pitches_only(
                chunks, sr, game_model, ts,
                seg_threshold, seg_radius, est_threshold, batch_size,
                cancel_checker=cancel_checker,
                language=ctx.fa_language,
            )
        if cancel_checker and cancel_checker():
            raise InterruptedError("Task was cancelled")
    finally:
        # Model stays cached in load_game_model across runs; tearing the
        # DirectML session down per song access-violates onnxruntime next song.
        free_memory()
    return all_notes


def _export_outputs(
    all_notes,
    ctx: _PipelineContext,
    *,
    rmvpe_result,
    chunk_logs,
    output_lyrics,
    aligned,
    tempo,
    quantization_step,
    quantization_mode,
    quant_simplicity,
    pitch_format,
    round_pitch,
    chunks,
    total_duration,
    alignment_predictions,
    cancel_checker,
):
    all_notes.sort(key=lambda x: x.onset)

    if "full_textgrid" in ctx.output_format_set:
        if not output_lyrics:
            raise ValueError("full_textgrid output requires lyric alignment")
        save_full_song_textgrid(
            alignment_predictions or {},
            chunks,
            total_duration,
            ctx.output_dir / f"{ctx.output_key}.TextGrid",
            cancel_checker=cancel_checker,
            sample_rate=44100,
        )

    export_asr_match_log = output_lyrics and (("asr_match_log" in ctx.output_format_set) or ("chunks" in ctx.output_format_set))
    if export_asr_match_log:
        log_path = ctx.output_dir / f"{ctx.output_key}_asr_match_log.txt"
        log_path.write_text("\n".join(chunk_logs), encoding="utf-8")

    if should_apply_quantization(quantization_mode, quantization_step):
        quantize_notes(all_notes, tempo, quantization_step, mode=quantization_mode, simplicity=quant_simplicity)

    lyric_status = "with lyrics" if aligned else "without lyrics"
    logger.info(f"Extracted {len(all_notes)} notes {lyric_status}.")

    if "mid" in ctx.output_format_set:
        _save_midi(all_notes, ctx.output_dir / f"{ctx.output_key}.mid", int(tempo))
    if "txt" in ctx.output_format_set:
        _save_text(all_notes, ctx.output_dir / f"{ctx.output_key}.txt", "txt", pitch_format, round_pitch)
    if "csv" in ctx.output_format_set:
        _save_text(all_notes, ctx.output_dir / f"{ctx.output_key}.csv", "csv", pitch_format, round_pitch)
    if "ustx" in ctx.output_format_set:
        save_ustx(all_notes, ctx.output_dir / f"{ctx.output_key}.ustx", tempo=float(tempo), rmvpe_result=rmvpe_result)
    if "vsqx" in ctx.output_format_set:
        save_vsqx(all_notes, ctx.output_dir / f"{ctx.output_key}.vsqx", tempo=float(tempo), language=ctx.fa_language, rmvpe_result=rmvpe_result)
    if "svp" in ctx.output_format_set:
        save_svp(all_notes, ctx.output_dir / f"{ctx.output_key}.svp", tempo=float(tempo), language=ctx.fa_language, rmvpe_result=rmvpe_result)


def auto_lyric_hybrid_pipeline(
    audio_path: str,
    output_filename: str,
    game_model_dir: str,
    device: str,
    hfa_model_dir: str,
    asr_model_path: str,
    ts: list[float],
    language: str,
    lyric_output_mode: str,
    original_lyrics: str,
    output_dir: pathlib.Path,
    output_formats: list,
    slicing_method: str,
    tempo: float,
    quantization_step: int,
    pitch_format: str,
    round_pitch: bool,
    quantization_mode: str,
    seg_threshold: float,
    seg_radius: float,
    est_threshold: float,
    batch_size: int = 4,
    asr_batch_size: int = 4,
    quant_simplicity: float = 0.0,
    slice_min_sec: float = DEFAULT_SLICE_MIN_SEC,
    slice_max_sec: float = DEFAULT_SLICE_MAX_SEC,
    output_lyrics: bool = True,
    output_pitch_curve: bool = False,
    rmvpe_model_path: str = "",
    phoneme_asr_model_path: str = "",
    pinyin_asr_model_path: str = "",
    chinese_asr_engine: str = "qwen",
    japanese_asr_engine: str = "romaji",
    alignment_engine: str = "tifa",
    tifa_model_path: str = "",
    japanese_g2p_engine: str = "kashi-g2p-onnx",
    kashi_g2p_model_path: str = "",
    asr_session=None,
    cancel_checker=None,
):
    ctx = _prepare_context(
        audio_path, output_filename, output_dir, output_formats,
        language, chinese_asr_engine, lyric_output_mode,
        tempo, batch_size, asr_batch_size, slice_min_sec, slice_max_sec, device,
    )
    logger.info(f"\n[Hybrid Pipeline] Processing audio: {audio_path}")

    def _check_cancel():
        if cancel_checker and cancel_checker():
            raise InterruptedError("Task was cancelled")

    _check_cancel()
    sr = 44100
    waveform, sr = load_audio(audio_path, sr)
    _check_cancel()

    rmvpe_result = _extract_pitch_curve(
        waveform, sr,
        rmvpe_model_path=rmvpe_model_path,
        output_format_set=ctx.output_format_set,
        output_pitch_curve=output_pitch_curve,
        device=ctx.device,
        cancel_checker=cancel_checker,
    )

    chunks = _slice_chunks(
        waveform, sr,
        slicing_method=slicing_method,
        slice_min_sec=slice_min_sec,
        slice_max_sec=slice_max_sec,
        rmvpe_result=rmvpe_result,
        cancel_checker=cancel_checker,
    )

    outcome = None
    chunk_logs = []
    if output_lyrics:
        matcher = create_lyric_matcher(
            ctx.language,
            original_lyrics,
            engine=japanese_g2p_engine,
            model_dir=kashi_g2p_model_path,
        )
        _check_cancel()
        free_memory()
        _check_cancel()
        outcome = _run_lyric_alignment(
            chunks, sr, ctx, matcher,
            asr_model_path=asr_model_path,
            hfa_model_dir=hfa_model_dir,
            tifa_model_path=tifa_model_path,
            alignment_engine=alignment_engine,
            phoneme_asr_model_path=phoneme_asr_model_path,
            pinyin_asr_model_path=pinyin_asr_model_path,
            japanese_asr_engine=japanese_asr_engine,
            japanese_g2p_engine=japanese_g2p_engine,
            kashi_g2p_model_path=kashi_g2p_model_path,
            asr_batch_size=asr_batch_size,
            asr_session=asr_session,
            cancel_checker=cancel_checker,
        )
        chunk_logs = outcome.chunk_logs
    else:
        logger.warning("\n--- No-Lyrics Mode: skipping ASR/HFA, extracting pitch via GAME only ---\n")

    note_formats = {"mid", "txt", "csv", "ustx", "vsqx", "svp"}
    textgrid_only = (
        "full_textgrid" in ctx.output_format_set
        and not ctx.output_format_set.intersection(note_formats)
    )
    if textgrid_only:
        all_notes = []
    else:
        all_notes = _run_game_stage(
            chunks, sr, ctx, outcome,
            ts=ts,
            game_model_dir=game_model_dir,
            batch_size=batch_size,
            seg_threshold=seg_threshold,
            seg_radius=seg_radius,
            est_threshold=est_threshold,
            cancel_checker=cancel_checker,
        )

    _export_outputs(
        all_notes, ctx,
        rmvpe_result=rmvpe_result,
        chunk_logs=chunk_logs,
        output_lyrics=output_lyrics,
        aligned=outcome is not None and outcome.aligned,
        tempo=tempo,
        quantization_step=quantization_step,
        quantization_mode=quantization_mode,
        quant_simplicity=quant_simplicity,
        pitch_format=pitch_format,
        round_pitch=round_pitch,
        chunks=chunks,
        total_duration=len(waveform) / sr,
        alignment_predictions=outcome.pred_dict if outcome is not None else {},
        cancel_checker=cancel_checker,
    )
