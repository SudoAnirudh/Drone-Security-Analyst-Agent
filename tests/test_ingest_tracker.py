from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from src.ingest import load_mission_file, load_mission_payload, synchronize_streams
from src.schemas import EntityHint, RawFrameDescription, TelemetryRecord
from src.tracker import build_visit_rollups, track_entities

SAMPLE_PATH = Path(__file__).parent.parent / "data" / "sample_mission.json"


def test_sync_streams_tolerance_and_unmatched() -> None:
    frames = [
        RawFrameDescription(
            frame_id="F1",
            timestamp=datetime(2026, 12, 23, 8, 0, 10),  # naive -> UTC
            description="Person walking.",
        ),
        RawFrameDescription(
            frame_id="F2",
            timestamp=datetime(2026, 12, 23, 8, 0, 30, tzinfo=timezone.utc),
            description="Frame without nearby telemetry.",
        ),
    ]
    telemetry = [
        TelemetryRecord(
            timestamp=datetime(2026, 12, 23, 8, 0, 11, 500000, tzinfo=timezone.utc),
            lat=18.52,
            lon=73.85,
            altitude_m=25.0,
            zone="courtyard",
        ),
    ]
    synced = synchronize_streams(frames, telemetry, tolerance_s=2.0)
    assert synced[0].sync_status == "joined"
    assert synced[0].sync_delta_s == 1.5
    assert synced[0].telemetry is not None
    assert synced[0].telemetry.zone == "courtyard"
    assert synced[1].sync_status == "unmatched"
    assert synced[1].telemetry is None


def test_load_jsonl_payload() -> None:
    jsonl = "\n".join(
        [
            '{"frame_id":"J1","timestamp":"2026-12-23T10:00:00Z","description":"Van in parking_lot","lat":18.5,"lon":73.8,"altitude_m":30,"zone":"parking_lot"}',
            '{"frame_id":"J2","timestamp":"2026-12-23T10:00:10Z","description":"Person in courtyard","lat":18.5,"lon":73.8,"altitude_m":28,"zone":"courtyard"}',
        ]
    )
    frames, _ = load_mission_payload(jsonl)
    assert [f.frame_id for f in frames] == ["J1", "J2"]
    assert all(f.sync_status == "pre_synced" for f in frames)


def test_track_entities_no_same_frame_self_merge() -> None:
    frames = [
        RawFrameDescription(
            frame_id="F1",
            timestamp=datetime(2026, 12, 23, 9, 0, 0, tzinfo=timezone.utc),
            description="Two people wearing red jackets.",
            lat=18.52,
            lon=73.85,
            altitude_m=25.0,
            zone="courtyard",
            entities=[
                EntityHint(entity_type="person", label="red jacket person", attributes=["red"]),
                EntityHint(entity_type="person", label="red jacket person", attributes=["red"]),
            ],
        )
    ]
    synced = synchronize_streams(frames, [])
    hints = {"F1": frames[0].entities}
    tracked_frames, tracks = track_entities(synced, hints_by_frame=hints)
    assert len(tracks) == 2
    assert len({e.track_id for e in tracked_frames[0].entities}) == 2


def test_sample_mission_blue_f150_repeat_visit_rollup() -> None:
    frames, hints = load_mission_file(SAMPLE_PATH)
    tracked_frames, tracks = track_entities(frames, hints_by_frame=hints, track_timeout_s=90.0)
    assert len(tracked_frames) == len(frames)

    rollups = build_visit_rollups(tracks.values())
    f150 = next(r for r in rollups if "f150" in r.canonical_label)
    # 08:14 and 12:00 are separated by >90s so continuous tracking yields 2 tracks, rollup yields 2 visits
    assert f150.visit_count == 2
    assert len(f150.track_ids) == 2
    assert f150.total_frames == 4
