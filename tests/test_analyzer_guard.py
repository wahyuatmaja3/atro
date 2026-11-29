"""Guard tests ensuring gemini-4-neon never receives sampling parameters and validator sanitizes clips."""

from __future__ import annotations

import pytest

from atro.core.schemas import GeminiClipItem, GeminiClipSelectionSchema, JobRequest, TranscriptSegment
from atro.modules.analyzer.prompts import build_system_instruction
from atro.modules.analyzer.service import build_gemini_config
from atro.modules.analyzer.validator import validate_and_sanitize_clips


def test_gemini_config_forbids_sampling_params() -> None:
    cfg = build_gemini_config("Pilih 3 klip terbaik.")
    dumped = cfg.model_dump(exclude_none=True)

    assert cfg.temperature is None
    assert cfg.top_p is None
    assert cfg.top_k is None
    assert "temperature" not in dumped
    assert "top_p" not in dumped
    assert "top_k" not in dumped
    assert dumped["response_mime_type"] == "application/json"
    assert dumped["response_schema"] is not None


def test_validator_clamps_and_resolves_overlaps() -> None:
    req = JobRequest(
        url="https://youtu.be/abc",
        clip_count=3,
        min_duration_sec=30,
        max_duration_sec=60,
    )
    raw = GeminiClipSelectionSchema(
        clips=[
            GeminiClipItem(
                title="Hook Terbaik",
                start_time=-2.0,  # should clamp to 0.0
                end_time=42.0,
                virality_score=12,  # should clamp to 10
                reason="Pembuka sangat kuat.",
            ),
            GeminiClipItem(
                title="Klip Tumpang Tindih Parah",
                start_time=20.0,
                end_time=58.0,
                virality_score=6,  # lower score, overlaps 22s -> dropped
                reason="Tumpang tindih.",
            ),
            GeminiClipItem(
                title="Klip Overlap Tipis",
                start_time=41.0,  # 1.0s overlap <= 1.5s -> trimmed to 42.0
                end_time=85.0,
                virality_score=9,
                reason="Klimaks emosional.",
            ),
            GeminiClipItem(
                title="Klip Akhir Melebihi Durasi",
                start_time=90.0,
                end_time=150.0,  # video_duration_sec=120 -> clamp to 120.0
                virality_score=8,
                reason="Penutup kuat.",
            ),
        ]
    )

    clips, warnings = validate_and_sanitize_clips(raw, video_duration_sec=120.0, request=req)
    assert len(clips) == 3
    assert clips[0].start_time == 0.0
    assert clips[0].virality_score == 10
    assert clips[1].start_time == 42.0
    assert clips[2].end_time == 120.0
    assert all(c1.end_time <= c2.start_time for c1, c2 in zip(sorted(clips, key=lambda x: x.start_time), sorted(clips, key=lambda x: x.start_time)[1:]))
    assert len(warnings) >= 2


def test_validator_raises_when_empty() -> None:
    req = JobRequest(url="https://youtu.be/abc")
    with pytest.raises(ValueError):
        validate_and_sanitize_clips(GeminiClipSelectionSchema(clips=[]), video_duration_sec=100.0, request=req)


def test_prompts_prioritize_self_contained_hooks_and_story_completion() -> None:
    req_shorts = JobRequest(
        url="https://youtu.be/abc",
        platform_preset="youtube_shorts",
        min_duration_sec=30,
        max_duration_sec=60,
    )
    sys_prompt = build_system_instruction(req_shorts, video_duration_sec=180.0)
    assert "<= 60 detik" not in sys_prompt
    assert "Pemilihan Hook Kuat & Mandiri" in sys_prompt
    assert "KETUNTASAN CERITA SELALU LEBIH PENTING DARI BATAS DURASI KAKU" in sys_prompt


def test_validator_rescues_dangling_hook_and_extends_unfinished_story_without_pulling_new_topic() -> None:
    segments = [
        TranscriptSegment(index=0, start=0.0, end=8.0, text="Intro acara malam ini."),
        TranscriptSegment(index=1, start=10.5, end=16.0, text="Jadi dulu waktu gua masih kerja di bengkel tua."),
        TranscriptSegment(index=2, start=16.2, end=23.0, text="Nah terus tiba-tiba bos gua datang bawa koper."),
        TranscriptSegment(index=3, start=23.3, end=42.0, text="Semua orang panik karena isinya ternyata"),
        TranscriptSegment(index=4, start=42.2, end=53.0, text="catatan utang selama sepuluh tahun dan kita disuruh beresin malam itu juga"),
        TranscriptSegment(index=5, start=53.2, end=66.5, text="untungnya masih ada kunci brankas jadi semuanya beres dan dia langsung minta maaf."),
        TranscriptSegment(index=6, start=71.0, end=76.0, text="Oke pertanyaan berikutnya nih tentang hobi mancing lo."),
        TranscriptSegment(index=7, start=76.5, end=95.0, text="Kalau mancing gua biasanya berangkat subuh ke danau."),
    ]
    req = JobRequest(
        url="https://youtu.be/abc",
        clip_count=2,
        min_duration_sec=30,
        max_duration_sec=60,
    )
    raw = GeminiClipSelectionSchema(
        clips=[
            GeminiClipItem(
                title="Bos Bawa Koper Malam Itu",
                # Starts on dangling continuation ("Nah terus...") and cuts mid-story at 53.0 before conclusion at 66.5
                start_time=16.5,
                end_time=53.0,
                virality_score=9,
                reason="Cerita klimaks.",
            ),
            GeminiClipItem(
                title="Berangkat Subuh Demi Mancing",
                start_time=71.0,
                end_time=95.0,
                virality_score=8,
                reason="Cerita kedua.",
            ),
        ]
    )

    clips, _warnings = validate_and_sanitize_clips(
        raw,
        video_duration_sec=120.0,
        request=req,
        transcript_segments=segments,
    )
    assert len(clips) == 2
    first = clips[0]
    # Hook rescued back to segment 1 ("Jadi dulu waktu...") instead of "Nah terus..."
    assert first.start_time == pytest.approx(10.5, abs=0.2)
    # Extended through segment 5 completion (66.5s) and stopped before segment 6 new-topic pivot (4.5s pause)
    assert first.end_time == pytest.approx(66.5, abs=0.2)
    assert clips[1].start_time == pytest.approx(71.0, abs=0.2)
