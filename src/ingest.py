from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.schemas import EntityHint, FrameRecord, RawFrameDescription, TelemetryRecord


def _parse_json_or_jsonl(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return [row for row in parsed if isinstance(row, dict)]
        if isinstance(parsed, dict):
            # Support wrapper format {"frames": [...], "telemetry": [...]}
            if "frames" in parsed and isinstance(parsed["frames"], list):
                return [row for row in parsed["frames"] if isinstance(row, dict)]
            return [parsed]
    except json.JSONDecodeError:
        pass

    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL line {line_no} must be a JSON object")
        records.append(obj)
    return records


def _validate_unique_frame_ids(raw_frames: list[RawFrameDescription]) -> None:
    seen: set[str] = set()
    for frame in raw_frames:
        if frame.frame_id in seen:
            raise ValueError(f"Duplicate frame_id detected: '{frame.frame_id}'")
        seen.add(frame.frame_id)


def load_mission_payload(
    raw_text: str,
    sync_tolerance_s: float = 2.0,
) -> tuple[list[FrameRecord], dict[str, list[EntityHint]]]:
    """Load pre-synced JSON/JSONL or wrapper {'frames': [...], 'telemetry': [...]} payload.

    Returns (synchronized_frames, hints_by_frame_id).
    Raises ValueError if duplicate frame_ids are present.
    """
    stripped = raw_text.strip()
    if not stripped:
        return [], {}

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict) and "frames" in parsed:
        raw_frames = [RawFrameDescription.model_validate(item) for item in parsed.get("frames", [])]
        _validate_unique_frame_ids(raw_frames)
        raw_telemetry = [
            TelemetryRecord.model_validate(item) for item in parsed.get("telemetry", [])
        ]
        hints = {
            f.frame_id: list(f.entities)
            for f in raw_frames
            if "entities" in f.model_fields_set
        }
        return synchronize_streams(raw_frames, raw_telemetry, tolerance_s=sync_tolerance_s), hints

    rows = _parse_json_or_jsonl(stripped)
    raw_frames = [RawFrameDescription.model_validate(row) for row in rows]
    _validate_unique_frame_ids(raw_frames)
    hints = {
        f.frame_id: list(f.entities)
        for f in raw_frames
        if "entities" in f.model_fields_set
    }
    return synchronize_streams(raw_frames, [], tolerance_s=sync_tolerance_s), hints


def load_mission_file(
    path: str | Path,
    sync_tolerance_s: float = 2.0,
) -> tuple[list[FrameRecord], dict[str, list[EntityHint]]]:
    return load_mission_payload(
        Path(path).read_text(encoding="utf-8"),
        sync_tolerance_s=sync_tolerance_s,
    )


def _inline_telemetry(frame: RawFrameDescription) -> TelemetryRecord | None:
    if (
        frame.lat is not None
        and frame.lon is not None
        and frame.altitude_m is not None
        and frame.zone is not None
    ):
        return TelemetryRecord(
            timestamp=frame.timestamp,
            lat=frame.lat,
            lon=frame.lon,
            altitude_m=frame.altitude_m,
            zone=frame.zone,
        )
    return None


def synchronize_streams(
    frames: list[RawFrameDescription],
    telemetry: list[TelemetryRecord],
    tolerance_s: float = 2.0,
) -> list[FrameRecord]:
    """Synchronize frame descriptions with telemetry using UTC nearest-timestamp matching.

    Pre-synced frames (those carrying inline lat/lon/altitude_m/zone) keep their inline telemetry.
    Remaining frames are matched against sorted telemetry records within `tolerance_s`.
    Frames with no match within tolerance are preserved with `sync_status='unmatched'`.
    """
    sorted_frames = sorted(frames, key=lambda f: f.timestamp)
    sorted_tel = sorted(telemetry, key=lambda t: t.timestamp)

    synced: list[FrameRecord] = []
    tel_idx = 0
    tel_count = len(sorted_tel)

    for frame in sorted_frames:
        inline = _inline_telemetry(frame)
        if inline is not None:
            synced.append(
                FrameRecord(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    description=frame.description,
                    telemetry=inline,
                    sync_status="pre_synced",
                    sync_delta_s=0.0,
                )
            )
            continue

        if tel_count == 0:
            synced.append(
                FrameRecord(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    description=frame.description,
                    telemetry=None,
                    sync_status="unmatched",
                    sync_delta_s=0.0,
                )
            )
            continue

        # Advance pointer to the telemetry point just before or at frame.timestamp
        while tel_idx + 1 < tel_count and sorted_tel[tel_idx + 1].timestamp <= frame.timestamp:
            tel_idx += 1

        candidates = [sorted_tel[tel_idx]]
        if tel_idx + 1 < tel_count:
            candidates.append(sorted_tel[tel_idx + 1])

        best = min(candidates, key=lambda t: abs((t.timestamp - frame.timestamp).total_seconds()))
        delta_s = abs((best.timestamp - frame.timestamp).total_seconds())

        if delta_s <= tolerance_s:
            synced.append(
                FrameRecord(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    description=frame.description,
                    telemetry=best,
                    sync_status="joined",
                    sync_delta_s=round(delta_s, 3),
                )
            )
        else:
            synced.append(
                FrameRecord(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    description=frame.description,
                    telemetry=None,
                    sync_status="unmatched",
                    sync_delta_s=round(delta_s, 3),
                )
            )

    return synced


def attach_raw_hints(raw_frames: list[RawFrameDescription]) -> dict[str, RawFrameDescription]:
    return {frame.frame_id: frame for frame in raw_frames}
