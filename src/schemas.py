from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _reject_non_finite(value: Optional[float]) -> Optional[float]:
    if value is not None and not math.isfinite(value):
        raise ValueError("Value must be finite (not NaN or infinity)")
    return value


def normalize_zone(value: str) -> str:
    """Canonicalize zone identifiers consistently across ingest, tracking, rules, and search."""
    cleaned = value.strip().lower()
    return cleaned or "unknown"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class RuleId(str, Enum):
    RESTRICTED_ZONE = "RULE_1_RESTRICTED_ZONE"
    LOITERING = "RULE_2_LOITERING"
    HIGH_RISK_OBJECT = "RULE_3_HIGH_RISK_OBJECT"
    LOW_ALTITUDE = "RULE_4_LOW_ALTITUDE"
    AFTER_HOURS = "RULE_5_AFTER_HOURS"


class EntityHint(BaseModel):
    """Optional structured entity annotation supplied by an upstream detector."""

    model_config = ConfigDict(extra="ignore")

    entity_id: Optional[str] = None
    entity_type: str = Field(..., min_length=1, description="e.g. person, vehicle, bag, weapon")
    label: Optional[str] = None
    attributes: list[str] = Field(default_factory=list, description="e.g. ['red jacket', 'backpack']")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TelemetryRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    timestamp: datetime
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    altitude_m: float = Field(..., ge=-50.0, le=5000.0)
    zone: str = Field(..., min_length=1)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("zone")
    @classmethod
    def canonicalize_zone(cls, value: str) -> str:
        return normalize_zone(value)

    @field_validator("lat", "lon", "altitude_m")
    @classmethod
    def check_finite(cls, value: float) -> float:
        result = _reject_non_finite(value)
        assert result is not None
        return result


class RawFrameDescription(BaseModel):
    """Frame description before telemetry join (or already pre-synced)."""

    model_config = ConfigDict(extra="ignore")

    frame_id: str = Field(..., min_length=1)
    timestamp: datetime
    description: str = Field(..., min_length=1)
    entities: list[EntityHint] = Field(default_factory=list)
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: Optional[float] = Field(default=None, ge=-50.0, le=5000.0)
    zone: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("zone")
    @classmethod
    def canonicalize_optional_zone(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return normalize_zone(value)

    @field_validator("lat", "lon", "altitude_m")
    @classmethod
    def check_finite(cls, value: Optional[float]) -> Optional[float]:
        return _reject_non_finite(value)


class TrackedEntity(BaseModel):
    """Continuous entity observation tracked within track_timeout_s."""

    track_id: str
    entity_type: str
    canonical_label: str
    attributes: list[str] = Field(default_factory=list)
    match_method: Literal["explicit_id", "heuristic", "new"]
    first_seen: datetime
    last_seen: datetime
    seen_count: int = Field(default=1, ge=1)
    zones_visited: list[str] = Field(default_factory=list)

    @field_validator("first_seen", "last_seen")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class EntityVisitRollup(BaseModel):
    """Mission-wide repeat-visit rollup grouped by normalized (entity_type, canonical_label)."""

    rollup_key: str
    entity_type: str
    canonical_label: str
    visit_count: int = Field(default=1, ge=1)
    total_frames: int = Field(default=1, ge=1)
    track_ids: list[str] = Field(default_factory=list)
    zones_visited: list[str] = Field(default_factory=list)
    visit_windows: list[str] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime


class FrameRecord(BaseModel):
    """Canonical synchronized frame stored in SQLite + FTS5."""

    frame_id: str
    timestamp: datetime
    description: str
    telemetry: Optional[TelemetryRecord] = None
    sync_status: Literal["pre_synced", "joined", "unmatched"] = "pre_synced"
    sync_delta_s: float = 0.0
    entities: list[TrackedEntity] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class PolicyConfig(BaseModel):
    """Editable deterministic rule thresholds (configurable in Streamlit sidebar)."""

    restricted_zones: list[str] = Field(
        default_factory=lambda: ["restricted_alpha", "helipad", "substation", "perimeter_north"]
    )
    non_vehicle_zones: list[str] = Field(
        default_factory=lambda: [
            "restricted_alpha",
            "helipad",
            "pedestrian_plaza",
            "courtyard",
            "substation",
        ]
    )
    loitering_threshold_s: float = Field(default=30.0, ge=5.0, le=600.0)
    loitering_min_frames: int = Field(default=2, ge=2, le=50)
    loitering_max_gap_s: float = Field(default=20.0, ge=1.0, le=300.0)
    min_safe_altitude_m: float = Field(default=15.0, ge=1.0, le=200.0)
    alert_cooldown_s: float = Field(default=60.0, ge=0.0, le=600.0)
    sync_tolerance_s: float = Field(default=2.0, ge=0.1, le=30.0)
    track_timeout_s: float = Field(default=90.0, ge=5.0, le=600.0)
    after_hours_start_hour: int = Field(default=22, ge=0, le=23)
    after_hours_end_hour: int = Field(default=5, ge=0, le=23)
    high_risk_keywords: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "weapon": ["weapon", "gun", "rifle", "pistol", "firearm", "knife"],
            "unattended_bag": [
                "unattended bag",
                "abandoned bag",
                "suspicious package",
                "unattended backpack",
            ],
            "vehicle": ["vehicle", "car", "truck", "van", "suv", "pickup", "sedan", "f150"],
        }
    )

    def is_after_hours(self, ts: datetime) -> bool:
        hour = _ensure_utc(ts).hour
        start = self.after_hours_start_hour
        end = self.after_hours_end_hour
        if start == end:
            return False
        if start < end:
            return start <= hour < end
        # Overnight window, e.g. 22:00 -> 05:00
        return hour >= start or hour < end


class AlertEvent(BaseModel):
    alert_id: str
    rule_id: RuleId
    severity: Severity
    title: str
    reason: str
    zone: str
    entity_key: str
    first_seen: datetime
    last_seen: datetime
    occurrence_count: int = Field(default=1, ge=1)
    frame_ids: list[str] = Field(default_factory=list)
    evidence: dict[str, float | int | str] = Field(default_factory=dict)

    @field_validator("first_seen", "last_seen")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class AnalystResponse(BaseModel):
    text: str
    cited_frame_ids: list[str] = Field(default_factory=list)
    dropped_invalid_citations: list[str] = Field(default_factory=list)
    mode: Literal["gemini", "fallback"]
    fallback_reason: Optional[str] = None
