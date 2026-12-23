from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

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
