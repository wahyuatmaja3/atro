"""Local background music mixing, opening voiceover concatenation, and sidechain ducking."""

from __future__ import annotations

import math
import random
import sys
import wave
from pathlib import Path
from typing import Optional

import numpy as np

_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


def get_builtin_backsound_dir() -> Path:
    """Locate bundled default backsound loops cleanly for dev and PyInstaller frozen exe."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "atro" / "assets" / "backsound"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parents[2] / "assets" / "backsound"


def _write_loop_wav(path: Path, stereo: np.ndarray, sample_rate: int = 48000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    norm = stereo * min(1.0, 0.38 / max(1e-6, peak))
    pcm = (np.clip(norm, -0.96, 0.96) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _render_pluck_loop(
    sr: int,
    bpm: float,
    chords: list[list[float]],
    melody_notes: list[tuple[int, float, float]],
    mode: str,
) -> np.ndarray:
    """Synthesize a warm, non-intrusive loopable podcast comedy/chill instrumental bed."""
    beat_sec = 60.0 / bpm
    total_beats = 16
    dur = total_beats * beat_sec
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(101 if mode == "pizzicato" else (202 if mode == "rhodes" else 303))

    def _add_note(beat_idx: float, freq: float, length_beats: float, amp: float, pan: float = 0.0, bright: float = 0.35) -> None:
        s0 = int(round(beat_idx * beat_sec * sr))
        ln = int(round(length_beats * beat_sec * sr))
        if ln <= 16:
            return
        nt = np.arange(ln, dtype=np.float64) / sr
        att = min(0.014, ln / sr * 0.15)
        env = np.minimum(1.0, nt / max(1e-4, att)) * np.exp(-nt * (5.2 if mode != "rhodes" else 2.2))
        wave_sig = (
            np.sin(2.0 * math.pi * freq * nt)
            + bright * 0.42 * np.sin(2.0 * math.pi * 2.0 * freq * nt)
            + bright * 0.14 * np.sin(2.0 * math.pi * 3.0 * freq * nt)
        ) * env * amp
        lg = math.sqrt(0.5 * (1.0 - pan))
        rg = math.sqrt(0.5 * (1.0 + pan))
        # Wrap seamlessly across loop boundary
        end = s0 + ln
        if end <= n:
            left[s0:end] += wave_sig * lg
            right[s0:end] += wave_sig * rg
        else:
            split_k = n - s0
            if split_k > 0:
                left[s0:n] += wave_sig[:split_k] * lg
                right[s0:n] += wave_sig[:split_k] * rg
            rem = end - n
            if rem > 0:
                left[:rem] += wave_sig[split_k:split_k + rem] * lg
                right[:rem] += wave_sig[split_k:split_k + rem] * rg

    # Chords & walking bass (4 chords x 4 beats)
    for bar, chord in enumerate(chords):
        b0 = bar * 4.0
        bass_f = chord[0] * 0.5
        if mode == "pizzicato":
            for step in (0.0, 1.0, 2.0, 3.0):
                _add_note(b0 + step, bass_f if step in (0.0, 2.0) else bass_f * 1.498, 0.75, 0.24, pan=-0.1, bright=0.12)
            for step in (0.5, 1.5, 2.5, 3.5):
                for idx_c, cf in enumerate(chord[1:]):
                    _add_note(b0 + step, cf, 0.45, 0.11, pan=0.18 if idx_c % 2 else -0.18, bright=0.32)
        elif mode == "rhodes":
            for cf in chord:
                _add_note(b0, cf, 3.85, 0.14, pan=0.0, bright=0.18)
            _add_note(b0, bass_f, 1.8, 0.22, pan=0.0, bright=0.08)
            _add_note(b0 + 2.0, bass_f * 1.498, 1.8, 0.18, pan=0.0, bright=0.08)
        else:  # bounce ukulele
            for step, strum in ((0.0, 0.14), (1.5, 0.11), (2.0, 0.13), (3.0, 0.10), (3.5, 0.11)):
                _add_note(b0 + step, bass_f if step in (0.0, 2.0) else chord[1] * 0.5, 0.55, strum, pan=-0.12, bright=0.18)
                for idx_c, cf in enumerate(chord):
                    _add_note(b0 + step + idx_c * 0.015, cf * 2.0 if idx_c == 2 else cf, 0.55, strum * 0.65, pan=0.2, bright=0.45)

    for b_idx, freq, dur_b in melody_notes:
        _add_note(float(b_idx), freq, dur_b, 0.15 if mode != "rhodes" else 0.12, pan=0.15, bright=0.35)

    # Very soft brushed hat / rim pulse for subtle groove (low level so voice stays primary)
    for beat in range(total_beats):
        for sub in (0.0, 0.5):
            s0 = int(round((beat + sub) * beat_sec * sr))
            ln = int(0.032 * sr)
            if s0 + ln <= n:
                nt = np.arange(ln, dtype=np.float64) / sr
                burst = rng.normal(0.0, 1.0, ln) * np.exp(-nt * 95.0) * (0.045 if sub == 0.5 else 0.025)
                left[s0:s0 + ln] += burst
                right[s0:s0 + ln] += burst * 0.9

    # Low-pass tilt + gentle crossfade at edges for glitch-free looping
    xf = int(0.015 * sr)
    ramp = np.linspace(0.0, 1.0, xf)
    stereo = np.stack([left, right], axis=1)
    stereo[:xf] = stereo[:xf] * ramp[:, None] + stereo[-xf:] * (1.0 - ramp[:, None])
    stereo[-xf:] = stereo[-xf:] * ramp[::-1, None] + stereo[:xf] * (1.0 - ramp[::-1, None])
    _ = t
    return stereo


def ensure_builtin_backsound_assets(target_dir: Optional[Path] = None) -> list[Path]:
    """Generate clean, warm comedy/podcast instrumental loop WAVs if missing and return paths."""
    bgm_dir = target_dir or get_builtin_backsound_dir()
    bgm_dir.mkdir(parents=True, exist_ok=True)
    sr = 48000
    specs = [
        (
            "comedy_pizzicato_groove.wav",
            116.0,
            [
                [261.63, 329.63, 392.00],  # C
                [220.00, 261.63, 329.63],  # Am
                [174.61, 220.00, 261.63],  # F
                [196.00, 246.94, 293.66],  # G
            ],
            [(0, 523.25, 0.5), (1.5, 659.25, 0.5), (2.5, 587.33, 0.5), (4.0, 523.25, 0.6), (6.0, 440.0, 0.5), (8.0, 523.25, 0.5), (10.5, 493.88, 0.5), (12.0, 587.33, 0.6), (14.5, 392.0, 0.5)],
            "pizzicato",
        ),
        (
            "banter_ukulele_bounce.wav",
            112.0,
            [
                [293.66, 369.99, 440.00],  # D
                [220.00, 277.18, 329.63],  # A
                [246.94, 293.66, 369.99],  # Bm
                [196.00, 246.94, 293.66],  # G
            ],
            [(0.5, 587.33, 0.6), (2.0, 739.99, 0.5), (4.5, 659.25, 0.5), (6.5, 554.37, 0.5), (8.5, 587.33, 0.6), (10.5, 659.25, 0.5), (12.5, 493.88, 0.7), (14.5, 440.00, 0.5)],
            "bounce",
        ),
        (
            "podcast_chill_rhodes.wav",
            94.0,
            [
                [261.63, 329.63, 392.00, 493.88],  # Cmaj7
                [220.00, 261.63, 329.63, 392.00],  # Am7
                [174.61, 220.00, 261.63, 329.63],  # Fmaj7
                [196.00, 246.94, 293.66, 349.23],  # G7
            ],
            [(1.5, 659.25, 1.0), (5.5, 587.33, 1.0), (9.5, 523.25, 1.2), (13.5, 493.88, 1.0)],
            "rhodes",
        ),
    ]
    out: list[Path] = []
    for fname, bpm, chords, mel, mode in specs:
        p = bgm_dir / fname
        if not p.is_file() or p.stat().st_size < 4096:
            stereo = _render_pluck_loop(sr, bpm, chords, mel, mode)
            _write_loop_wav(p, stereo, sr)
        out.append(p.resolve())
    return out


def scan_backsound_tracks(backsound_dir: Optional[Path]) -> list[Path]:
    """Return sorted list of valid audio files inside backsound_dir."""
    if backsound_dir is None or not backsound_dir.is_dir():
        return []
    tracks = [
        p.resolve()
        for p in backsound_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
    ]
    tracks.sort(key=lambda p: p.name.lower())
    return tracks


def resolve_backsound_tracks(
    backsound_dir: Optional[Path],
    allow_builtin_fallback: bool = False,
) -> list[Path]:
    """Scan user backsound folder first and fall back to bundled loops only when requested."""
    tracks = scan_backsound_tracks(backsound_dir)
    if tracks or not allow_builtin_fallback:
        return tracks
    return ensure_builtin_backsound_assets(get_builtin_backsound_dir())


def pick_backsound_for_clip(tracks: list[Path], clip_index: int) -> Optional[Path]:
    """Deterministically rotate through available local backsound tracks per clip."""
    if not tracks:
        return None
    idx = max(0, clip_index - 1) % len(tracks)
    return tracks[idx]


def select_backsound_track(
    tracks: list[Path],
    mode: str,
    clip_index: int,
    selected_filename: Optional[str] = None,
) -> Optional[Path]:
    """Select a local backsound track using manual filename, random, or clip rotation."""
    if not tracks:
        return None
    if mode == "manual" and selected_filename:
        target_name = selected_filename.strip().lower()
        for t in tracks:
            if t.name.lower() == target_name:
                return t
    if mode == "random":
        return random.choice(tracks)
    return pick_backsound_for_clip(tracks, clip_index)


def build_audio_filter_chain(
    has_source_audio: bool,
    has_backsound: bool,
    duration_sec: float,
    bgm_volume: float,
    enable_ducking: bool,
    enable_voice_polish: bool,
    intro_tts_input_idx: Optional[int] = None,
    intro_duration_sec: float = 0.0,
    bgm_input_idx: int = 1,
    enable_loudnorm: bool = False,
    transition_sfx_events: Optional[list[tuple[float, int, float] | tuple[float, int, float, Optional[float]]]] = None,
    mute_source_spans: Optional[list[tuple[float, float]]] = None,
) -> tuple[list[str], Optional[str]]:
    """Build FFmpeg filter_complex audio lines and return `(lines, output_label)`."""
    dur_main = max(0.5, round(float(duration_sec), 3))
    dur_intro = max(0.0, round(float(intro_duration_sec), 3))
    has_intro = intro_tts_input_idx is not None and dur_intro > 0.0
    total_dur = round(dur_main + (dur_intro if has_intro else 0.0), 3)
    vol = max(0.0, min(1.0, float(bgm_volume)))
    valid_sfx: list[tuple[float, int, float, Optional[float]]] = []
    for ev in transition_sfx_events or []:
        t_val = float(ev[0])
        idx_val = int(ev[1])
        sv_val = float(ev[2])
        max_d = float(ev[3]) if len(ev) > 3 and ev[3] is not None else None
        if 0.0 <= t_val < max(0.05, total_dur - 0.05) and sv_val > 0.005:
            valid_sfx.append(
                (max(0.0, round(t_val, 3)), idx_val, max(0.0, min(1.0, sv_val)), max_d)
            )
    has_sfx = bool(valid_sfx)

    valid_mutes: list[tuple[float, float]] = []
    for ms, me in mute_source_spans or []:
        s_c = max(0.0, round(float(ms), 3))
        e_c = min(dur_main, round(float(me), 3))
        if e_c - s_c >= 0.04:
            valid_mutes.append((s_c, e_c))

    if not has_source_audio and not has_backsound and not has_intro and not has_sfx:
        return [], None

    lines: list[str] = []
    has_speech_stream = has_source_audio or has_intro
    final_base_lbl = "base_aout" if has_sfx else "aout"

    def _voice_mute_filters() -> list[str]:
        return [f"volume=enable='between(t,{ms:.3f},{me:.3f})':volume=0" for ms, me in valid_mutes]

    if has_intro:
        lines.append(
            f"[{intro_tts_input_idx}:a]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
            f"silenceremove=start_periods=1:start_threshold=-40dB,"
            f"apad=whole_dur={dur_intro:.3f},atrim=0:{dur_intro:.3f},asetpts=PTS-STARTPTS,"
            f"dynaudnorm=f=100:g=11:p=0.92:m=4[a_intro]"
        )
        if has_source_audio:
            voice_parts = ["aresample=async=1:first_pts=0", *_voice_mute_filters()]
            if enable_voice_polish:
                voice_parts.append("highpass=f=80,dynaudnorm=f=150:g=15:p=0.90:m=5")
            if enable_loudnorm:
                voice_parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
            voice_parts.append("aformat=sample_rates=48000:channel_layouts=stereo")
            voice_parts.append(f"atrim=0:{dur_main:.3f},asetpts=PTS-STARTPTS")
            lines.append(f"[0:a]{','.join(voice_parts)}[a_main]")
        else:
            lines.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={dur_main:.3f}[a_main]")

        target_lbl = "voice_clean" if has_backsound else final_base_lbl
        lines.append(f"[a_intro][a_main]concat=n=2:v=0:a=1[{target_lbl}]")
    elif has_source_audio:
        voice_parts = ["aresample=async=1:first_pts=0", *_voice_mute_filters()]
        if enable_voice_polish:
            voice_parts.append("highpass=f=80,dynaudnorm=f=150:g=15:p=0.90:m=5")
        if enable_loudnorm:
            voice_parts.append("loudnorm=I=-14:TP=-1.5:LRA=11")
        voice_parts.append("aformat=sample_rates=48000:channel_layouts=stereo")
        voice_chain = ",".join(voice_parts)

        if not has_backsound:
            lines.append(f"[0:a]{voice_chain}[{final_base_lbl}]")
        else:
            lines.append(f"[0:a]{voice_chain}[voice_clean]")

    if has_backsound:
        fade_in = round(min(1.2, total_dur * 0.25), 3)
        fade_out = round(min(1.5, total_dur * 0.30), 3)
        fade_out_start = max(0.0, round(total_dur - fade_out, 3))
        lines.append(
            f"[{bgm_input_idx}:a]atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates=48000:channel_layouts=stereo,"
            f"volume={vol:.3f},"
            f"afade=t=in:st=0:d={fade_in:.3f},"
            f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}[bgm_base]"
        )

        if has_speech_stream:
            if enable_ducking:
                lines.append("[voice_clean]asplit=2[voice_main][voice_sc]")
                lines.append(
                    "[bgm_base][voice_sc]sidechaincompress=threshold=0.03:ratio=4:attack=25:release=350[bgm_duck]"
                )
                lines.append(
                    f"[voice_main][bgm_duck]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
                    f"alimiter=limit=0.95[{final_base_lbl}]"
                )
            else:
                lines.append(
                    f"[voice_clean][bgm_base]amix=inputs=2:duration=first:dropout_transition=2:normalize=0,"
                    f"alimiter=limit=0.95[{final_base_lbl}]"
                )
        else:
            lines.append(f"[bgm_base]alimiter=limit=0.95[{final_base_lbl}]")
    elif not has_speech_stream and has_sfx:
        lines.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={total_dur:.3f}[{final_base_lbl}]")

    if has_sfx:
        # Group events by input index so shared WAV inputs get asplit cleanly
        counts_by_idx: dict[int, int] = {}
        for _, in_idx, _, _ in valid_sfx:
            counts_by_idx[in_idx] = counts_by_idx.get(in_idx, 0) + 1
        split_cursor: dict[int, int] = {}
        for in_idx, cnt in counts_by_idx.items():
            if cnt > 1:
                outs = "".join(f"[sfx_in_{in_idx}_{j}]" for j in range(cnt))
                lines.append(f"[{in_idx}:a]asplit={cnt}{outs}")
                split_cursor[in_idx] = 0

        sfx_lbls: list[str] = []
        for k, (ev_t, in_idx, sfx_vol, max_dur) in enumerate(valid_sfx):
            if in_idx in split_cursor:
                slot = split_cursor[in_idx]
                split_cursor[in_idx] = slot + 1
                in_lbl = f"sfx_in_{in_idx}_{slot}"
            else:
                in_lbl = f"{in_idx}:a"
            delay_ms = max(0, int(round(ev_t * 1000.0)))
            out_sfx = f"sfx_ev_{k}"
            trim_fade = ""
            if max_dur is not None and max_dur > 0.35:
                cap_d = round(float(max_dur), 3)
                fade_d = round(min(0.55, cap_d * 0.22), 3)
                fade_st = max(0.05, round(cap_d - fade_d, 3))
                trim_fade = f"atrim=0:{cap_d:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={fade_st:.3f}:d={fade_d:.3f},"
            lines.append(
                f"[{in_lbl}]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                f"{trim_fade}"
                f"volume={sfx_vol:.3f},adelay={delay_ms}|{delay_ms},"
                f"apad=whole_dur={total_dur:.3f},atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS[{out_sfx}]"
            )
            sfx_lbls.append(f"[{out_sfx}]")

        mix_inputs = f"[{final_base_lbl}]" + "".join(sfx_lbls)
        lines.append(
            f"{mix_inputs}amix=inputs={1 + len(sfx_lbls)}:duration=first:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.95[aout]"
        )

    return lines, "aout"
