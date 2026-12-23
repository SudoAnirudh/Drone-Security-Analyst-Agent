from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.analyst import answer_question, generate_summary, validate_citations
from src.index import DroneIndex
from src.ingest import load_mission_file
from src.rules import evaluate_rules
from src.schemas import PolicyConfig
from src.tracker import build_visit_rollups, track_entities

SAMPLE_PATH = Path(__file__).parent.parent / "data" / "sample_mission.json"


def test_validate_citations_strips_hallucinated_ids() -> None:
    cleaned, valid, invalid = validate_citations(
        "Intruder seen at [F001] and possibly [F999] before returning [F004].",
        allowed_frame_ids={"F001", "F004"},
    )
    assert valid == ["F001", "F004"]
    assert invalid == ["F999"]
    assert "[F999]" not in cleaned
    assert "[F001]" in cleaned
    assert "[F004]" in cleaned


def test_validate_citations_normalizes_comma_separated_brackets() -> None:
    cleaned, valid, invalid = validate_citations(
        "Vehicle spotted in [F001, F999].",
        allowed_frame_ids={"F001"},
    )
    assert valid == ["F001"]
    assert invalid == ["F999"]
    assert "[F001]" in cleaned
    assert "[F999]" not in cleaned
    assert "," not in cleaned


def test_summary_fallback_and_force_deterministic() -> None:
    frames, hints = load_mission_file(SAMPLE_PATH)
    tracked_frames, tracks = track_entities(frames, hints_by_frame=hints)
    rollups = build_visit_rollups(tracks.values())
    alerts = evaluate_rules(tracked_frames, PolicyConfig())

    resp = generate_summary(alerts, tracked_frames, rollups, api_key="", force_deterministic=True)
    assert resp.mode == "fallback"
    assert resp.cited_frame_ids
    assert resp.text.count(".") == 1
    assert "f150" in resp.text.lower() or "2 visits" in resp.text.lower()


def test_gemini_response_strips_invalid_citation_and_keeps_valid(tmp_path: Path) -> None:
    frames, hints = load_mission_file(SAMPLE_PATH)
    tracked_frames, tracks = track_entities(frames, hints_by_frame=hints)
    rollups = build_visit_rollups(tracks.values())
    alerts = evaluate_rules(tracked_frames, PolicyConfig())

    idx = DroneIndex(tmp_path / "qa.db")
    idx.index_all(tracked_frames, tracks.values(), alerts)

    with patch("src.analyst._call_gemini", return_value="Blue Ford F150 appeared twice [F005] and [F999]."):
        resp = answer_question(
            "Where was the F150?",
            idx,
            alerts,
            rollups,
            api_key="fake-key-for-test",
            force_deterministic=False,
        )
    assert resp.mode == "gemini"
    assert "F005" in resp.cited_frame_ids
    assert "F999" in resp.dropped_invalid_citations
    assert "[F999]" not in resp.text


def test_gemini_error_triggers_deterministic_fallback(tmp_path: Path) -> None:
    frames, hints = load_mission_file(SAMPLE_PATH)
    tracked_frames, tracks = track_entities(frames, hints_by_frame=hints)
    rollups = build_visit_rollups(tracks.values())
    alerts = evaluate_rules(tracked_frames, PolicyConfig())

    idx = DroneIndex(tmp_path / "qa2.db")
    idx.index_all(tracked_frames, tracks.values(), alerts)

    with patch("src.analyst._call_gemini", side_effect=RuntimeError("quota exceeded")):
        resp = answer_question(
            "Repeat visits?",
            idx,
            alerts,
            rollups,
            api_key="fake-key-for-test",
            force_deterministic=False,
        )
    assert resp.mode == "fallback"
    assert "quota exceeded" in (resp.fallback_reason or "")
    assert "2 separate visits" in resp.text
