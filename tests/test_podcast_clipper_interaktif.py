"""Tests for Interactive Podcast Clipper Shorts: BGM loops, podcast SFX/censor, 2/3-split hybrid shots, adaptive captions & branding."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from atro.config import AppSettings
from atro.core.composer_schema import (
    ClipComposerConfig,
    ComposerSfxCue,
    CropBoxConfig,
    FaceAnchorBox,
    LayoutLayerConfig,
    ShotCropSegment,
    TransitionConfig,
)
from atro.core.logging_utils import JobLogger
from atro.core.preflight import check_startup_dependencies
from atro.core.presets import READY_TEMPLATES, build_ready_template_config
from atro.core.schemas import (
    AnalysisResult,
    ClipCandidate,
    DownloadResult,
    FocusHintItem,
    JobRequest,
    TranscriptSegment,
    TranscriptWord,
)
from atro.core.template_packs import (
    load_all_template_packs,
    recommend_templates_for_context,
    render_template_thumbnail_qimage,
)
from atro.modules.analyzer.prompts import build_system_instruction
from atro.modules.analyzer.validator import (
    build_heuristic_sfx_cues,
    extract_profanity_censor_events,
    sanitize_sfx_cues,
)
from atro.modules.cutter import composer_renderer as cr
from atro.modules.cutter import sfx
from atro.modules.cutter.backsound import (
    build_audio_filter_chain,
    ensure_builtin_backsound_assets,
    resolve_backsound_tracks,
    scan_backsound_tracks,
)
from atro.modules.cutter.framing.diarization import SpeakerSegment
from atro.modules.cutter.framing.face_identity import DetectedFaceObs
from atro.modules.cutter.framing.face_tracking import FaceBox
from atro.modules.cutter.framing.shot_planner import _SampleFrame, plan_podcast_shots_from_observations
from atro.modules.cutter.service import CutterService, apply_initial_style_overrides
from atro.modules.cutter.subtitle_anchors import (
    compute_three_split_panel_heights,
    resolve_chunks_anchor_positions,
    resolve_interactive_zoom_windows,
)
from atro.modules.cutter.subtitle_burner import build_composer_caption_chunks, generate_composer_ass_file


def _w(word: str, s: float, e: float) -> TranscriptWord:
    return TranscriptWord(word=word, start=s, end=e)


def test_builtin_backsound_and_isolated_scan(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_bgm"
    empty_dir.mkdir()
    assert scan_backsound_tracks(empty_dir) == []
    assert resolve_backsound_tracks(empty_dir, allow_builtin_fallback=False) == []

    tracks = resolve_backsound_tracks(empty_dir, allow_builtin_fallback=True)
    assert len(tracks) >= 3
    for tr in tracks:
        assert tr.is_file() and tr.stat().st_size > 4096

    custom_dir = tmp_path / "gen_bgm"
    gen = ensure_builtin_backsound_assets(custom_dir)
    assert len(gen) == 3
    assert len(scan_backsound_tracks(custom_dir)) == 3


def test_podcast_sfx_catalog_censor_and_mute_audio_chain() -> None:
    avail = sfx.list_all_sfx_names()
    prompt_cat = sfx.format_sfx_catalog_for_prompt(avail, edit_format="podcast")
    assert "Vine Boom:" in prompt_cat
    assert "Censor:" in prompt_cat
    assert "punchline" in prompt_cat.lower() or "sindiran" in prompt_cat.lower()

    sys_inst = build_system_instruction(
        JobRequest(url="https://youtu.be/abc", edit_format="podcast"),
        video_duration_sec=120.0,
        available_sfx=avail,
    )
    assert "3-8" in sys_inst
    assert "Censor" in sys_inst

    segs = [
        TranscriptSegment(
            index=0,
            start=0.5,
            end=3.2,
            text="Sindiran politik itu pecah banget anjing wkwk!",
            words=[
                _w("Sindiran", 0.5, 0.9),
                _w("politik", 0.9, 1.3),
                _w("itu", 1.3, 1.5),
                _w("pecah", 1.5, 1.9),
                _w("banget", 1.9, 2.3),
                _w("anjing", 2.35, 2.75),
                _w("wkwk!", 2.8, 3.15),
            ],
        ),
        TranscriptSegment(index=1, start=4.5, end=6.0, text="Gimana serius tuh?", words=[_w("Gimana", 4.5, 5.0), _w("serius", 5.0, 5.5), _w("tuh?", 5.5, 6.0)]),
        TranscriptSegment(index=2, start=7.2, end=9.0, text="Iya beneran, kita bahas duit omzet!", words=[_w("Iya", 7.2, 7.6), _w("beneran,", 7.6, 8.1), _w("duit!", 8.2, 8.9)]),
    ]
    mute_spans = extract_profanity_censor_events(segs, 0.0, 10.0)
    assert len(mute_spans) == 1
    assert 2.25 <= mute_spans[0][0] <= 2.40 and 2.70 <= mute_spans[0][1] <= 2.85

    cues = build_heuristic_sfx_cues(segs, 0.0, 10.0, avail, edit_format="podcast")
    assert any(c.sfx_name.lower() == "censor" for c in cues)
    assert len(cues) >= 3

    sanitized = sanitize_sfx_cues(
        [{"t_sec": t, "sfx_name": "Vine Boom", "volume": 0.7} for t in (0.5, 1.8, 3.1, 4.4, 5.7, 7.0, 8.3, 9.5)],
        0.0,
        10.0,
        avail,
    )
    assert len(sanitized) == 8

    a_lines, a_out = build_audio_filter_chain(
        has_source_audio=True,
        has_backsound=True,
        duration_sec=10.0,
        bgm_volume=0.14,
        enable_ducking=True,
        enable_voice_polish=True,
        transition_sfx_events=[(2.35, 2, 0.74, 0.8)],
        mute_source_spans=mute_spans,
    )
    assert a_out == "aout"
    joined = "\n".join(a_lines)
    assert "volume=enable='between(t,2.320,2.790)':volume=0" in joined


def test_podcast_clipper_template_and_overrides() -> None:
    packs = load_all_template_packs()
    assert "podcast_clipper_interaktif" in packs
    assert "podcast_clipper_interaktif" in READY_TEMPLATES

    recs = recommend_templates_for_context(title="Podcast Ngakak Sindiran Komedi", edit_format="podcast", packs=packs)
    assert "podcast_clipper_interaktif" in recs

    cfg = build_ready_template_config("podcast_clipper_interaktif", clip_title="Sindiran Pecah Banget!")
    assert cfg.subtitles.primary_color_hex == "#FDD700"
    assert cfg.subtitles.highlight_color_hex == "#FFFFFF"
    assert cfg.subtitles.uppercase is True
    assert cfg.subtitles.adaptive_split_anchor is True
    assert cfg.layout.interactive_reaction_cuts is True
    assert cfg.layout.divider.enabled is False
    assert cfg.layout.min_shot_sec == pytest.approx(0.45)
    assert cfg.layout.transition.type == "none"
    assert cfg.overlays.hook_banner.enabled is False
    assert cfg.overlays.source_credit.enabled is True
    assert cfg.overlays.share_cta.enabled is True
    assert cfg.overlays.watermark.enabled is True
    assert cfg.overlays.watermark.circle_crop is True
    assert cfg.audio.contextual_sfx_enabled is True
    assert cfg.audio.censor_profanity_enabled is True
    assert cfg.timing.silence_trim_enabled is True

    # Applying Step-2 overrides with template's own recipe must preserve yellow+uppercase
    ov = {
        "ready_template_id": "podcast_clipper_interaktif",
        "caption_recipe": "clipper_pop_kuning",
        "subtitle_highlight_hex": "#FFFFFF",
    }
    applied = apply_initial_style_overrides(
        build_ready_template_config("podcast", clip_title="Test"),
        ov,
    )
    assert applied.subtitles.primary_color_hex == "#FDD700"
    assert applied.subtitles.uppercase is True

    thumb = render_template_thumbnail_qimage("podcast_clipper_interaktif", width=135, height=240)
    assert thumb.width() == 135 and thumb.height() == 240


def test_shot_planner_dynamic_hybrid_2_and_3_split() -> None:
    def _obs(fid: str, cx: float, cy: float, m: float = 0.2) -> DetectedFaceObs:
        return DetectedFaceObs(
            face_id=fid,
            box=FaceBox(x=cx - 0.05, y=cy - 0.1, w=0.10, h=0.20, conf=0.92, activity=m),
        )

    samples: list[_SampleFrame] = []
    for k in range(45):
        t = round(k * 0.2, 2)
        if t < 2.2:
            faces = [_obs("F1", 0.25, 0.35, 0.9), _obs("F2", 0.75, 0.35, 0.1)]
        elif t < 4.6:
            # Group laughter moment with 3 visible faces -> should auto-insert three_speaker_split
            faces = [_obs("F1", 0.20, 0.35, 0.7), _obs("F2", 0.50, 0.35, 0.8), _obs("F3", 0.82, 0.35, 0.7)]
        elif t < 6.8:
            # Shared reaction with 2 faces -> should auto-insert multi_speaker_split
            faces = [_obs("F1", 0.25, 0.35, 0.8), _obs("F2", 0.75, 0.35, 0.8)]
        else:
            faces = [_obs("F2", 0.75, 0.35, 0.9)]
        samples.append(_SampleFrame(rel_t=t, abs_t=t, angle_id=0, is_cut=(k in (11, 23, 34)), faces=faces))

    diar = [
        SpeakerSegment(start=0.0, end=2.2, speaker_id="SPEAKER_1", confidence=0.9),
        SpeakerSegment(start=2.2, end=3.4, speaker_id="SPEAKER_2", confidence=0.9),
        SpeakerSegment(start=3.4, end=4.6, speaker_id="SPEAKER_1", confidence=0.9),
        SpeakerSegment(start=4.6, end=5.7, speaker_id="SPEAKER_2", confidence=0.9),
        SpeakerSegment(start=5.7, end=6.8, speaker_id="SPEAKER_1", confidence=0.9),
        SpeakerSegment(start=6.8, end=9.0, speaker_id="SPEAKER_2", confidence=0.9),
    ]
    hints = [FocusHintItem(t_start=2.2, t_end=6.8, role="group", target_hint="semua", reason="Tawa bersama")]
    layout = LayoutLayerConfig(
        mode="single_focus",
        focus_strategy="auto_topic",
        group_mode="grid",
        interactive_reaction_cuts=True,
        min_shot_sec=0.45,
    )
    shots = plan_podcast_shots_from_observations(samples, 9.0, layout, diar, focus_hints=hints)
    modes = {s.shot_mode for s in shots}
    assert "single_focus" in modes
    assert "three_speaker_split" in modes
    assert "multi_speaker_split" in modes
    split3 = next(s for s in shots if s.shot_mode == "three_speaker_split")
    assert split3.mid_crop is not None and split3.bottom_crop is not None


def test_adaptive_split_subtitle_anchors_and_zoom_target() -> None:
    cfg = build_ready_template_config("podcast_clipper_interaktif", clip_title="Tes Split Anchor", start_time=0.0, end_time=12.0)
    cfg.layout.shot_crops = [
        ShotCropSegment(
            t_start=0.0,
            t_end=4.0,
            top_crop=CropBoxConfig(x=0.1, y=0.0, w=0.34, h=1.0),
            shot_mode="single_focus",
            speaker_id="SPK_1",
            speaker_faces={"SPK_1": FaceAnchorBox(x=0.22, y=0.20, w=0.12, h=0.22, confidence=0.95)},
        ),
        ShotCropSegment(
            t_start=4.0,
            t_end=8.0,
            top_crop=CropBoxConfig(x=0.05, y=0.0, w=0.36, h=0.65),
            bottom_crop=CropBoxConfig(x=0.55, y=0.0, w=0.36, h=0.65),
            shot_mode="multi_speaker_split",
        ),
        ShotCropSegment(
            t_start=8.0,
            t_end=12.0,
            top_crop=CropBoxConfig(x=0.02, y=0.0, w=0.30, h=0.60),
            mid_crop=CropBoxConfig(x=0.35, y=0.0, w=0.30, h=0.60),
            bottom_crop=CropBoxConfig(x=0.68, y=0.0, w=0.30, h=0.60),
            shot_mode="three_speaker_split",
        ),
    ]
    cfg.audio.sfx_cues = [ComposerSfxCue(time_sec=1.5, sfx_name="Vine Boom", volume=0.75)]
    wins = resolve_interactive_zoom_windows(cfg, 12.0)
    assert wins
    # In single_focus at 1.5s, anchor should aim at speaker face (~y 0.29) instead of static center 0.42
    assert wins[0].anchor_y < 0.36

    segs = [
        TranscriptSegment(index=0, start=0.5, end=3.5, text="SATU PEMBICARA", words=[_w("SATU", 0.5, 1.5), _w("PEMBICARA", 1.5, 3.5)]),
        TranscriptSegment(index=1, start=4.5, end=7.5, text="DUA PEMBICARA", words=[_w("DUA", 4.5, 5.5), _w("PEMBICARA", 5.5, 7.5)]),
        TranscriptSegment(index=2, start=8.5, end=11.5, text="TIGA PEMBICARA", words=[_w("TIGA", 8.5, 9.5), _w("PEMBICARA", 9.5, 11.5)]),
    ]
    chunks = build_composer_caption_chunks(cfg, segs, clip_start_sec=0.0, clip_end_sec=12.0)
    anchors = resolve_chunks_anchor_positions(chunks, cfg, canvas_w=1080, canvas_h=1920)
    assert len(anchors) == 3
    h1, h2, _ = compute_three_split_panel_heights(1920)
    assert anchors[0][1] == pytest.approx(1152.0)
    assert anchors[1][1] == pytest.approx(960.0)
    assert anchors[2][1] == pytest.approx(float(h1 + h2))

    ass_path = generate_composer_ass_file(
        Path(cfg.clip_title + ".ass") if False else Path(__file__).parent / "_tmp_check_clipper.ass",
        cfg,
        segs,
        clip_duration_sec=12.0,
        clip_start_sec=0.0,
        clip_end_sec=12.0,
    )
    try:
        assert ass_path is not None and ass_path.is_file()
        txt = ass_path.read_text(encoding="utf-8")
        assert "\\pos(540,960)" in txt
        assert f"\\pos(540,{h1 + h2})" in txt
    finally:
        if ass_path is not None:
            ass_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_clipper_interaktif_real_ffmpeg_render(tmp_path: Path) -> None:
    settings = AppSettings(workspace_dir=tmp_path / "ws", bin_dir=tmp_path / "bin", backsound_dir=tmp_path / "bgm")
    preflight = check_startup_dependencies(settings)
    assert preflight.ok and preflight.ffmpeg.path and preflight.ffprobe.path

    ensure_builtin_backsound_assets(settings.backsound_dir)

    job_dir = tmp_path / "job_clipper"
    job_dir.mkdir(parents=True)
    src_mp4 = job_dir / "source.mp4"
    gen_cmd = [
        preflight.ffmpeg.path,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=6:size=1280x720:rate=25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        str(src_mp4),
    ]
    res_gen = subprocess.run(gen_cmd, capture_output=True, text=True, check=False)
    assert res_gen.returncode == 0, res_gen.stderr

    # Tiny custom circular logo image
    logo_png = tmp_path / "logo.png"
    logo_arr = np.full((120, 120, 3), (40, 200, 250), dtype=np.uint8)
    cv2.circle(logo_arr, (60, 60), 40, (20, 20, 20), -1)
    cv2.imwrite(str(logo_png), logo_arr)

    cfg = build_ready_template_config(
        "podcast_clipper_interaktif",
        clip_title="Sindiran Pecah!",
        start_time=0.0,
        end_time=6.0,
        clip_index=1,
        padding_sec=0.0,
        backsound_dir=str(settings.backsound_dir),
    )
    cfg.timing.silence_trim_enabled = False  # Keep synthetic tone length deterministic for 3-shot check
    cfg.overlays.watermark.logo_path = str(logo_png)
    cfg.overlays.watermark.text = "Ketawa Itu Sehat"
    cfg.overlays.source_credit.text = "YT HAS CREATIVE - PWK"
    cfg.layout.shot_crops = [
        ShotCropSegment(t_start=0.0, t_end=2.0, top_crop=CropBoxConfig(x=0.1, y=0.0, w=0.35, h=1.0), shot_mode="single_focus"),
        ShotCropSegment(
            t_start=2.0,
            t_end=4.0,
            top_crop=CropBoxConfig(x=0.05, y=0.0, w=0.35, h=0.65),
            bottom_crop=CropBoxConfig(x=0.55, y=0.0, w=0.35, h=0.65),
            shot_mode="multi_speaker_split",
        ),
        ShotCropSegment(
            t_start=4.0,
            t_end=6.0,
            top_crop=CropBoxConfig(x=0.02, y=0.0, w=0.30, h=0.60),
            mid_crop=CropBoxConfig(x=0.35, y=0.0, w=0.30, h=0.60),
            bottom_crop=CropBoxConfig(x=0.68, y=0.0, w=0.30, h=0.60),
            shot_mode="three_speaker_split",
        ),
    ]
    cfg.audio.sfx_cues = [ComposerSfxCue(time_sec=1.4, sfx_name="Vine Boom", volume=0.75, reason="Punchline")]

    segs = [
        TranscriptSegment(
            index=0,
            start=0.2,
            end=2.5,
            text="Ini lucu banget anjing pecah!",
            words=[
                _w("Ini", 0.2, 0.6),
                _w("lucu", 0.6, 1.0),
                _w("banget", 1.0, 1.4),
                _w("anjing", 1.5, 2.0),
                _w("pecah!", 2.0, 2.5),
            ],
        ),
        TranscriptSegment(
            index=1,
            start=3.0,
            end=5.5,
            text="Semua langsung ngakak!",
            words=[_w("Semua", 3.0, 3.8), _w("langsung", 3.8, 4.6), _w("ngakak!", 4.6, 5.5)],
        ),
    ]

    # Verify Qt Live Preview runs across all 3 shot modes + Share CTA active frame
    cr.ensure_qt_gui_app()
    sample_frame = np.full((720, 1280, 3), (50, 90, 140), dtype=np.uint8)
    for rt in (0.8, 2.8, 5.2):
        qimg = cr.render_preview_frame(sample_frame, cfg, rel_time_sec=rt, segments=segs, clip_start_sec=0.0, clip_end_sec=6.0)
        assert qimg.width() == 1080 and qimg.height() == 1920

    download = DownloadResult(
        job_id="job_clipper",
        url="local://source.mp4",
        video_id="vid_clipper",
        title="Source",
        channel="Ketawa Itu Sehat",
        duration_sec=6.0,
        source_video_path=str(src_mp4),
        width=1280,
        height=720,
        fps=25.0,
        has_audio=True,
    )
    rendered = await CutterService().render_clip_with_composer_config(
        job_id="job_clipper",
        download=download,
        config=cfg,
        job_dir=job_dir,
        preflight=preflight,
        logger=JobLogger("job_clipper", job_dir / "job.log"),
        transcript_segments=segs,
        settings=settings,
    )
    out_mp4 = Path(rendered.output_path)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 10_000
    assert rendered.subtitles_burned is True
    assert rendered.backsound_used is not None
