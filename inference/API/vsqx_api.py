from __future__ import annotations
import math
from pathlib import Path
from typing import Any
import numpy as np
from inference.LyricFA.tools.ZhG2p import ZhG2p
from inference.API.ustx_api import RmvpeResult, _to_ticks, _PitchPoint, _append_smoothed_points
import logging

logger = logging.getLogger(__name__)
PPQ=480
_PITCH_MAX=8191
_PITCH_MIN=-8192
_PITCH_BEND_RANGE_CENTS=2400
_DEFAULT_PBS=2
_MIN_SECTION_BREAK=480
_TICK_STEP=5
_G2P=None
def _t(s,b): return int(round(s*b*8.0))
def _vsqx_lyric(value):
    global _G2P
    value=(value or 'a').strip()
    if any(0x4E00<=ord(ch)<=0x9FFF for ch in value):
        if _G2P is None: _G2P=ZhG2p('mandarin')
        value=_G2P.convert(value,include_tone=False,convert_number=True)
    return value.split()[0] if value.split() else 'a'


def _vocaloid_pitch_transitions(notes, tempo: float) -> list[dict[str, float]]:
    ticks_per_second = tempo * 8.0

    def actual_seconds(tick: int) -> float:
        return tick / ticks_per_second

    def max_portamento(note) -> tuple[float, float]:
        length = max(1, _t(note.offset, tempo) - _t(note.onset, tempo))
        max_ticks = 0.15 * length
        if max_ticks >= 60:
            max_ticks = 60
        elif length <= 120:
            max_ticks = length / 2
        end_tick = _t(note.offset, tempo)
        max_seconds = actual_seconds(int(end_tick - max_ticks * 0.4)) - actual_seconds(
            int(end_tick - max_ticks * 1.4)
        )
        return max_ticks, max_seconds

    transitions = []
    ordered_notes = sorted(notes, key=lambda note: note.onset)
    for left, right in zip(ordered_notes, ordered_notes[1:]):
        left_start = _t(left.onset, tempo)
        left_end = _t(left.offset, tempo)
        right_start = _t(right.onset, tempo)
        right_end = _t(right.offset, tempo)
        if right_start != left_end:
            continue

        left_pitch = int(np.clip(round(left.pitch), 0, 127))
        right_pitch = int(np.clip(round(right.pitch), 0, 127))
        if left_pitch == right_pitch:
            continue

        max_ticks, max_seconds = max_portamento(left)
        current_length = max(1, left_end - left_start)
        current_portamento = min(current_length / ticks_per_second * 0.15, max_seconds)
        next_length = max(1, right_end - right_start)
        next_portamento = min(next_length / ticks_per_second * 0.15, max_seconds)
        middle_tick = (right_start + left_end) / 2 - max_ticks * 0.4
        middle_time = actual_seconds(int(middle_tick))
        interval = actual_seconds(int(middle_tick)) - actual_seconds(
            int(middle_tick - max_ticks)
        )
        if interval <= max_seconds:
            start_time = middle_time - current_portamento
            end_time = middle_time + next_portamento
        else:
            start_time = middle_time - max_seconds
            end_time = middle_time + max_seconds
        transitions.append(
            {
                "start": start_time,
                "end": end_time,
                "left_pitch_cents": left_pitch * 100.0,
                "pitch_change_cents": (right_pitch - left_pitch) * 100.0,
            }
        )
    return transitions


def _vocaloid_baseline_pitch_cents(
    time_seconds: float,
    note_pitch: int,
    transitions: list[dict[str, float]],
) -> float:
    for transition in reversed(transitions):
        if transition["start"] <= time_seconds < transition["end"]:
            ratio = (time_seconds - transition["start"]) / (
                transition["end"] - transition["start"]
            )
            interpolation = math.sin(ratio * math.pi) / 2 if ratio <= 0.5 else ratio
            return transition["left_pitch_cents"] + (
                transition["pitch_change_cents"] * interpolation
            )
    return note_pitch * 100.0


def _build_pitch_data(notes, rmvpe, tempo):
    if (
        not notes
        or rmvpe.midi_pitch.size == 0
        or not np.isfinite(rmvpe.time_step_seconds)
        or rmvpe.time_step_seconds <= 0
    ):
        return []

    ordered_notes = sorted(notes, key=lambda note: note.onset)
    transitions = _vocaloid_pitch_transitions(ordered_notes, tempo)
    ticks_per_second = tempo * 8.0
    points_by_tick: dict[int, int] = {}
    segments: list[list[_PitchPoint]] = []
    pending: list[_PitchPoint] = []
    max_fill_gap_seconds = 12 * _TICK_STEP / ticks_per_second
    note_index = 0
    previous_time: float | None = None
    previous_note_index: int | None = None
    for frame_index, pitch_value in enumerate(rmvpe.midi_pitch):
        time_seconds = frame_index * rmvpe.time_step_seconds
        while note_index + 1 < len(ordered_notes) and ordered_notes[note_index].offset <= time_seconds:
            note_index += 1
        if note_index >= len(ordered_notes):
            break
        note = ordered_notes[note_index]
        if not (note.onset <= time_seconds < note.offset):
            continue
        voiced = rmvpe.voiced_mask is None or (
            frame_index < rmvpe.voiced_mask.size and bool(rmvpe.voiced_mask[frame_index])
        )
        midi_pitch = float(pitch_value)
        if not voiced or not np.isfinite(midi_pitch):
            continue

        duration = note.offset - note.onset
        offset = time_seconds - note.onset
        edge_trim = min(0.025, duration * 0.15)
        if duration > edge_trim * 2 and (offset < edge_trim or duration - offset <= edge_trim):
            continue

        if pending and previous_time is not None and previous_note_index is not None:
            note_gap = max(0.0, note.onset - ordered_notes[previous_note_index].offset)
            if time_seconds - previous_time > max_fill_gap_seconds or (
                note_index != previous_note_index and note_gap > max_fill_gap_seconds
            ):
                segments.append(pending)
                pending = []

        tick = int(round(_to_ticks(time_seconds, tempo) / _TICK_STEP) * _TICK_STEP)
        note_pitch = int(np.clip(round(note.pitch), 0, 127))
        baseline_time = tick / ticks_per_second
        baseline = _vocaloid_baseline_pitch_cents(
            baseline_time,
            note_pitch,
            transitions,
        )
        cents = int(
            round(
                np.clip(
                    midi_pitch * 100.0 - baseline,
                    -_PITCH_BEND_RANGE_CENTS,
                    _PITCH_BEND_RANGE_CENTS,
                )
            )
        )
        if pending and pending[-1].x == tick:
            pending[-1] = _PitchPoint(x=tick, y=cents)
        else:
            pending.append(_PitchPoint(x=tick, y=cents))
        previous_time = time_seconds
        previous_note_index = note_index

    if pending:
        segments.append(pending)

    for segment_index, segment in enumerate(segments):
        xs: list[int] = []
        ys: list[int] = []
        _append_smoothed_points(xs, ys, segment)
        if not xs:
            continue

        start_tick = max(0, xs[0] - _TICK_STEP)
        if segment_index == 0:
            start_tick = max(0, start_tick - 35)
        points_by_tick[start_tick] = 0
        points_by_tick.update(zip(xs, ys))
        points_by_tick[xs[-1] + _TICK_STEP] = 0

    if not points_by_tick:
        return []

    sections: list[list[tuple[int, int]]] = []
    for point in sorted(points_by_tick.items()):
        if sections and point[0] - sections[-1][-1][0] >= _MIN_SECTION_BREAK:
            sections.append([])
        if not sections:
            sections.append([])
        sections[-1].append(point)

    events = []
    for section in sections:
        max_abs_cents = max(abs(value) for _tick, value in section)
        sensitivity = min(24, max(_DEFAULT_PBS, int(np.ceil(max_abs_cents / 100.0))))
        if sensitivity > _DEFAULT_PBS:
            events.append(("S", section[0][0], sensitivity))
        for tick, cents in section:
            pit = int(np.clip(cents * _PITCH_MAX / (sensitivity * 100.0), _PITCH_MIN, _PITCH_MAX))
            events.append(("P", tick, pit))
        if sensitivity > _DEFAULT_PBS:
            reset_tick = section[-1][0] + _MIN_SECTION_BREAK // 2
            events.append(("S", reset_tick, _DEFAULT_PBS))
    return sorted(events, key=lambda event: (event[1], 0 if event[0] == "S" else 1))


def save_vsqx(notes:list[Any],filepath:Path,tempo:float=120.0,language:str='zh',rmvpe_result:RmvpeResult|None=None)->None:
    filepath=Path(filepath)
    valid=[]
    for n in notes:
        vals=[getattr(n,k,math.nan) for k in ('onset','offset','pitch')]
        if all(np.isfinite(v) for v in vals) and vals[1]>vals[0]: valid.append(n)
    valid.sort(key=lambda n:n.onset)
    end=max((_t(n.offset,tempo) for n in valid),default=PPQ)
    pitch_events=_build_pitch_data(valid,rmvpe_result,tempo) if rmvpe_result is not None else []
    logger.info(f'[VSQX] rmvpe_result={rmvpe_result is not None}, pitch_events={len(pitch_events)}')
    P=[]
    P.append('<?xml version="1.0" encoding="UTF-8" standalone="no"?>')
    P.append('<vsq4 xmlns="http://www.yamaha.co.jp/vocaloid/schema/vsq4/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://www.yamaha.co.jp/vocaloid/schema/vsq4/ vsq4.xsd">')
    P.append('\t<vender><![CDATA[Yamaha corporation]]></vender>')
    P.append('\t<version><![CDATA[4.0.0.3]]></version>')
    P.append('\t<vVoiceTable>')
    P.append('\t\t<vVoice>')
    P.append('\t\t\t<bs>0</bs>')
    P.append('\t\t\t<pc>0</pc>')
    P.append('\t\t\t<id><![CDATA[BCXDC6CZLSZHZCB4]]></id>')
    P.append('\t\t\t<name><![CDATA[VY2V3]]></name>')
    P.append('\t\t\t<vPrm>')
    for x in ('bre','bri','cle','gen','ope'): P.append(f'\t\t\t\t<{x}>0</{x}>')
    P.append('\t\t\t</vPrm>')
    P.append('\t\t</vVoice>')
    P.append('\t</vVoiceTable>')
    P.append('\t<mixer>')
    P.append('\t\t<masterUnit>')
    P.append('\t\t\t<oDev>0</oDev>')
    P.append('\t\t\t<rLvl>0</rLvl>')
    P.append('\t\t\t<vol>0</vol>')
    P.append('\t\t</masterUnit>')
    P.append('\t\t<vsUnit>')
    P.append('\t\t\t<tNo>0</tNo>')
    P.append('\t\t\t<iGin>0</iGin>')
    P.append('\t\t\t<sLvl>-898</sLvl>')
    P.append('\t\t\t<sEnable>0</sEnable>')
    P.append('\t\t\t<m>0</m>')
    P.append('\t\t\t<s>0</s>')
    P.append('\t\t\t<pan>64</pan>')
    P.append('\t\t\t<vol>0</vol>')
    P.append('\t\t</vsUnit>')
    P.append('\t\t<monoUnit>')
    P.append('\t\t\t<iGin>0</iGin>')
    P.append('\t\t\t<sLvl>-898</sLvl>')
    P.append('\t\t\t<sEnable>0</sEnable>')
    P.append('\t\t\t<m>0</m>')
    P.append('\t\t\t<s>0</s>')
    P.append('\t\t\t<pan>64</pan>')
    P.append('\t\t\t<vol>0</vol>')
    P.append('\t\t</monoUnit>')
    P.append('\t\t<stUnit>')
    P.append('\t\t\t<iGin>0</iGin>')
    P.append('\t\t\t<m>0</m>')
    P.append('\t\t\t<s>0</s>')
    P.append('\t\t\t<vol>-129</vol>')
    P.append('\t\t</stUnit>')
    P.append('\t</mixer>')
    P.append('\t<masterTrack>')
    P.append('\t\t<seqName><![CDATA[Untitled0]]></seqName>')
    P.append('\t\t<comment><![CDATA[Generated by Vocal2Midi]]></comment>')
    P.append(f'\t\t<resolution>{PPQ}</resolution>')
    P.append('\t\t<preMeasure>1</preMeasure>')
    P.append('\t\t<timeSig>')
    P.append('\t\t\t<m>0</m>')
    P.append('\t\t\t<nu>4</nu>')
    P.append('\t\t\t<de>4</de>')
    P.append('\t\t</timeSig>')
    P.append('\t\t<tempo>')
    P.append('\t\t\t<t>0</t>')
    P.append(f'\t\t\t<v>{int(round(tempo*100))}</v>')
    P.append('\t\t</tempo>')
    P.append('\t</masterTrack>')
    P.append('\t<vsTrack>')
    P.append('\t\t<tNo>0</tNo>')
    P.append('\t\t<name><![CDATA[Track 1]]></name>')
    P.append('\t\t<comment><![CDATA[Track]]></comment>')
    P.append('\t\t<vsPart>')
    start=PPQ*4
    P.append(f'\t\t\t<t>{start}</t>')
    P.append(f'\t\t\t<playTime>{end}</playTime>')
    P.append(f'\t\t\t<name><![CDATA[{filepath.stem}]]></name>')
    P.append('\t\t\t<comment><![CDATA[New Musical Part]]></comment>')
    P.append('\t\t\t<sPlug>')
    P.append('\t\t\t\t<id><![CDATA[ACA9C502-A04B-42b5-B2EB-5CEA36D16FCE]]></id>')
    P.append('\t\t\t\t<name><![CDATA[VOCALOID2 Compatible Style]]></name>')
    P.append('\t\t\t\t<version><![CDATA[3.0.0.1]]></version>')
    P.append('\t\t\t</sPlug>')
    P.append('\t\t\t<pStyle>')
    for k,x in [('accent',50),('bendDep',8),('bendLen',0),('decay',50),('fallPort',0),('opening',127),('risePort',0)]:
        P.append(f'\t\t\t\t<v id="{k}">{x}</v>')
    P.append('\t\t\t</pStyle>')
    P.append('\t\t\t<singer>')
    P.append('\t\t\t\t<t>0</t>')
    P.append('\t\t\t\t<bs>0</bs>')
    P.append('\t\t\t\t<pc>0</pc>')
    P.append('\t\t\t</singer>')
    for kind,tick,val in pitch_events:
        P.append('\t\t\t<cc>')
        P.append(f'\t\t\t\t<t>{tick}</t>')
        P.append(f'\t\t\t\t<v id="{kind}">{val}</v>')
        P.append('\t\t\t</cc>')
    note_lines=[]
    for n0 in valid:
        z=_t(n0.onset,tempo); dur=max(1,_t(n0.offset,tempo)-z)
        lyric=_vsqx_lyric(getattr(n0,'lyric',''))
        tone=int(np.clip(round(n0.pitch),0,127))
        note_lines.append('\t\t\t<note>')
        note_lines.append(f'\t\t\t\t<t>{z}</t>')
        note_lines.append(f'\t\t\t\t<dur>{dur}</dur>')
        note_lines.append(f'\t\t\t\t<n>{tone}</n>')
        note_lines.append('\t\t\t\t<v>64</v>')
        note_lines.append(f'\t\t\t\t<y><![CDATA[{lyric}]]></y>')
        note_lines.append('\t\t\t\t<p><![CDATA[a]]></p>')
        note_lines.append('\t\t\t\t<nStyle>')
        for k,x in [('accent',50),('bendDep',0),('bendLen',0),('decay',50),('fallPort',0),('opening',127),('risePort',0),('vibLen',0),('vibType',0)]:
            note_lines.append(f'\t\t\t\t\t<v id="{k}">{x}</v>')
        note_lines.append('\t\t\t\t</nStyle>')
        note_lines.append('\t\t\t</note>')
    raw_notes='\n'.join(note_lines)
    raw_notes=raw_notes.replace('</note>\n\t\t\t<note>','</note><note>')
    P.append(raw_notes)
    P.append('\t\t\t<plane>0</plane>')
    P.append('\t\t</vsPart>')
    P.append('\t</vsTrack>')
    P.append('\t<monoTrack>')
    P.append('\t</monoTrack>')
    P.append('\t<stTrack>')
    P.append('\t</stTrack>')
    P.append('\t<aux>')
    P.append('\t\t<id><![CDATA[AUX_VST_HOST_CHUNK_INFO]]></id>')
    P.append('\t\t<content><![CDATA[VlNDSwAAAAADAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=]]></content>')
    P.append('\t</aux>')
    P.append('</vsq4>')
    filepath.parent.mkdir(parents=True,exist_ok=True)
    raw=P[0]+P[1]+'\n'+'\n'.join(P[2:])
    raw=raw.replace('</cc>\n\t\t\t<cc>','</cc><cc>')
    filepath.write_text(raw,encoding='utf-8')
    logger.info(f'Saved VSQX file: {filepath}')
