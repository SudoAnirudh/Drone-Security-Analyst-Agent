from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
from unittest.mock import patch

import pytest

from src.index import DroneIndex, sanitize_fts_query
from src.ingest import load_mission_file
from src.rules import evaluate_rules
from src.schemas import EntityHint, FrameRecord, PolicyConfig, RuleId, Severity, TelemetryRecord
from src.tracker import track_entities

SAMPLE_PATH = Path(__file__).parent.parent / "data" / "sample_mission.json"


def _make_frame(fid: str, hour: int, minute: int, second: int, zone: str, alt: float, desc: str) -> FrameRecord:
    ts = datetime(2026, 12, 23, hour, minute, second, tzinfo=timezone.utc)
    return FrameRecord(
        frame_id=fid,
        timestamp=ts,
        description=desc,
        telemetry=TelemetryRecord(timestamp=ts, lat=18.52, lon=73.85, altitude_m=alt, zone=zone),
        sync_status="pre_synced",
    )


def test_fts5_sanitizes_malformed_queries(tmp_path: Path) -> None:
    sanitized = sanitize_fts_query('person AND (red OR NOT "bag-black"')
    assert "(" not in sanitized
    assert "NOT" not in sanitized

    frames, hints = load_mission_file(SAMPLE_PATH)
    tracked_frames, tracks = track_entities(frames, hints_by_frame=hints)
    idx = DroneIndex(tmp_path / "test.db")
    idx.index_all(tracked_frames, tracks.values(), [])

    assert idx.count_frames() == len(tracked_frames)
    # Malformed syntax must not raise sqlite3.OperationalError
    results = idx.search_frames(query='F150 AND (blue OR NOT "unattended')
    assert any("F150" in f.description for f in results)


def test_all_five_rules_fire_on_sample_mission() -> None:
    frames, hints = load_mission_file(SAMPLE_PATH)
    policy = PolicyConfig(after_hours_start_hour=22, after_hours_end_hour=5)
    tracked_frames, _ = track_entities(frames, hints_by_frame=hints, track_timeout_s=policy.track_timeout_s)
    alerts = evaluate_rules(tracked_frames, policy)
    rule_ids = {a.rule_id for a in alerts}

    assert RuleId.RESTRICTED_ZONE in rule_ids
    assert RuleId.LOITERING in rule_ids
    assert RuleId.HIGH_RISK_OBJECT in rule_ids
    assert RuleId.LOW_ALTITUDE in rule_ids
    assert RuleId.AFTER_HOURS in rule_ids

    # Midnight main-gate frames (F001–F004) must trigger after-hours + loitering
    after_hours_main = [a for a in alerts if a.rule_id == RuleId.AFTER_HOURS and a.zone == "main_gate"]
    assert after_hours_main
    loiter_main = [a for a in alerts if a.rule_id == RuleId.LOITERING and a.zone == "main_gate"]
    assert loiter_main
    assert loiter_main[0].severity == Severity.HIGH  # escalated by after-hours

    # Benign daytime delivery van at loading_bay (F010–F011) must produce ZERO alerts
    loading_bay_alerts = [a for a in alerts if a.zone == "loading_bay"]
    assert loading_bay_alerts == []


def test_rule3_word_boundary_and_vehicle_zone_gating() -> None:
    policy = PolicyConfig()
    # "begun" and "scarf" must not falsely trigger weapon or car; van in parking_lot must be suppressed
    frames = [
        _make_frame("F1", 10, 0, 0, "parking_lot", 30.0, "Worker wearing a scarf has begun unloading a delivery van."),
        _make_frame("F2", 10, 1, 0, "pedestrian_plaza", 30.0, "Delivery van drove into pedestrian_plaza."),
    ]
    hints = {
        "F1": [EntityHint(entity_type="vehicle", label="delivery van")],
        "F2": [EntityHint(entity_type="vehicle", label="delivery van")],
    }
    tracked, _ = track_entities(frames, hints_by_frame=hints)
    alerts = evaluate_rules(tracked, policy)

    assert all(a.zone != "parking_lot" for a in alerts)
    assert any(a.rule_id == RuleId.HIGH_RISK_OBJECT and a.zone == "pedestrian_plaza" for a in alerts)


def test_cooldown_deduplication_merges_consecutive_low_alt() -> None:
    policy = PolicyConfig(min_safe_altitude_m=15.0, alert_cooldown_s=60.0)
    frames = [
        _make_frame("F1", 10, 0, 0, "courtyard", 12.0, "Clear."),
        _make_frame("F2", 10, 0, 15, "courtyard", 10.0, "Clear."),
        _make_frame("F3", 10, 0, 30, "courtyard", 6.0, "Clear."),
    ]
    alerts = evaluate_rules(frames, policy)
    low_alt = [a for a in alerts if a.rule_id == RuleId.LOW_ALTITUDE]
    assert len(low_alt) == 1
    assert low_alt[0].occurrence_count == 3
    assert low_alt[0].frame_ids == ["F1", "F2", "F3"]
    assert low_alt[0].severity == Severity.CRITICAL
    assert low_alt[0].evidence["min_altitude_m"] == 6.0


def test_sqlite_connections_always_closed_and_windows_cleanup() -> None:
    close_count = 0
    open_count = 0

    class TrackingConnection:
        def __init__(self, real_conn: sqlite3.Connection) -> None:
            object.__setattr__(self, "_real", real_conn)

        def __getattr__(self, name: str):
            return getattr(self._real, name)

        def __setattr__(self, name: str, value) -> None:
            setattr(self._real, name, value)

        def __enter__(self):
            self._real.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._real.__exit__(exc_type, exc, tb)

        def close(self) -> None:
            nonlocal close_count
            close_count += 1
            self._real.close()

    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "lifecycle.db"
        orig_connect = sqlite3.connect

        def wrapped_connect(*args, **kwargs):
            nonlocal open_count
            open_count += 1
            return TrackingConnection(orig_connect(*args, **kwargs))

        with patch("src.index.sqlite3.connect", side_effect=wrapped_connect):
            idx = DroneIndex(db_path)
            frames = [_make_frame("F1", 10, 0, 0, "  Main_Gate ", 25.0, "Gate check.")]
            idx.index_all(frames, [], [])
            assert idx.count_frames() == 1
            assert idx.get_all_zones() == ["main_gate"]
            assert len(idx.search_frames(zone="MAIN_GATE")) == 1

            # Verify connection closes even when an operation raises
            with pytest.raises(sqlite3.OperationalError):
                with idx._connection() as conn:
                    conn.execute("SELECT * FROM nonexistent_table_xyz")

        assert open_count > 0
        assert close_count == open_count
    # Exiting TemporaryDirectory without WinError 32 confirms file locks are released.


def test_loitering_evidence_completeness_and_cooldown() -> None:
    policy = PolicyConfig(
        loitering_threshold_s=30.0,
        loitering_min_frames=2,
        loitering_max_gap_s=20.0,
        alert_cooldown_s=60.0,
    )
    frames = [
        _make_frame("F1", 10, 0, 0, "courtyard", 25.0, "Person standing."),
        _make_frame("F2", 10, 0, 15, "courtyard", 25.0, "Person still standing."),
        _make_frame("F3", 10, 0, 30, "courtyard", 25.0, "Person still standing."),
        _make_frame("F4", 10, 0, 45, "courtyard", 25.0, "Person still standing."),
        # Gap > loitering_max_gap_s resets dwell window; cooldown also expires before F6
        _make_frame("F5", 10, 2, 0, "courtyard", 25.0, "Person returned."),
        _make_frame("F6", 10, 2, 15, "courtyard", 25.0, "Person waiting."),
        _make_frame("F7", 10, 2, 30, "courtyard", 25.0, "Person still waiting."),
    ]
    hints = {f.frame_id: [EntityHint(entity_id="P1", entity_type="person", label="guard")] for f in frames}
    tracked, _ = track_entities(frames, hints_by_frame=hints, track_timeout_s=180.0)
    alerts = evaluate_rules(tracked, policy)
    loiter = sorted([a for a in alerts if a.rule_id == RuleId.LOITERING], key=lambda a: a.first_seen)

    assert len(loiter) == 2
    assert loiter[0].frame_ids == ["F1", "F2", "F3", "F4"]
    assert loiter[0].evidence["dwell_s"] == 45.0
    assert loiter[1].frame_ids == ["F5", "F6", "F7"]
    assert loiter[1].evidence["dwell_s"] == 30.0


def test_restricted_zone_separates_actors_from_objects() -> None:
    policy = PolicyConfig()
    frames = [
        _make_frame("R1", 10, 0, 0, "substation", 25.0, "Person inside."),
        _make_frame("R2", 10, 1, 0, "substation", 25.0, "Pickup truck inside."),
        _make_frame("R3", 10, 2, 0, "substation", 25.0, "Rifle on ground."),
        _make_frame("R4", 10, 3, 0, "substation", 25.0, "Unattended bag near fence."),
        _make_frame("R5", 10, 4, 0, "substation", 25.0, "Armed individual holding rifle."),
        _make_frame("P1", 10, 5, 0, "parking_lot", 25.0, "White delivery van parked."),
    ]
    hints = {
        "R1": [EntityHint(entity_type="person", label="intruder")],
        "R2": [EntityHint(entity_type="vehicle", label="pickup truck")],
        "R3": [EntityHint(entity_type="weapon", label="rifle")],
        "R4": [EntityHint(entity_type="bag", label="unattended bag")],
        "R5": [
            EntityHint(entity_type="person", label="armed individual"),
            EntityHint(entity_type="weapon", label="rifle"),
        ],
        "P1": [EntityHint(entity_type="vehicle", label="white delivery van")],
    }
    tracked, _ = track_entities(frames, hints_by_frame=hints)
    alerts = evaluate_rules(tracked, policy)

    r1_alerts = [a for a in alerts if a.rule_id == RuleId.RESTRICTED_ZONE]
    r3_alerts = [a for a in alerts if a.rule_id == RuleId.HIGH_RISK_OBJECT]

    # Actors only (R1 person, R2 vehicle, R5 person) trigger RULE_1
    r1_frames = sorted(fid for a in r1_alerts for fid in a.frame_ids)
    assert r1_frames == ["R1", "R2", "R5"]
    assert all("weapon" not in a.title.lower() and "bag" not in a.title.lower() for a in r1_alerts)

    # Weapons and unattended bags remain detected by RULE_3
    assert any("R3" in a.frame_ids and a.severity == Severity.CRITICAL for a in r3_alerts)
    assert any("R4" in a.frame_ids and a.severity == Severity.HIGH for a in r3_alerts)
    assert any("R5" in a.frame_ids and a.severity == Severity.CRITICAL for a in r3_alerts)

    # Benign vehicle in parking_lot produces ZERO alerts
    assert all("P1" not in a.frame_ids for a in alerts)
