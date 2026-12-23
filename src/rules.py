from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import re

from src.schemas import (
    AlertEvent,
    FrameRecord,
    PolicyConfig,
    RuleId,
    SEVERITY_RANK,
    Severity,
    normalize_zone,
)

# Entity types that represent actors capable of restricted-zone intrusion (RULE_1).
# Passive objects (weapon, bag) are reported through RULE_3_HIGH_RISK_OBJECT.
_ACTOR_ENTITY_TYPES = {"person", "vehicle"}


def _higher_severity(a: Severity, b: Severity) -> Severity:
    return a if SEVERITY_RANK[a] >= SEVERITY_RANK[b] else b


def _escalate_one(severity: Severity) -> Severity:
    if severity == Severity.LOW:
        return Severity.MEDIUM
    if severity == Severity.MEDIUM:
        return Severity.HIGH
    return Severity.CRITICAL


def _compile_keyword_patterns(keywords: dict[str, list[str]]) -> dict[str, list[re.Pattern[str]]]:
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for cls_name, words in keywords.items():
        compiled[cls_name] = [
            re.compile(rf"\b{re.escape(word.strip().lower())}\b")
            for word in words
            if word.strip()
        ]
    return compiled


class _AlertAccumulator:
    """Deduplicates raw rule hits per (rule_id, entity_key, zone) within cooldown_s."""

    def __init__(self, cooldown_s: float) -> None:
        self.cooldown_s = cooldown_s
        self.alerts: list[AlertEvent] = []
        self._last_by_key: dict[tuple[RuleId, str, str], AlertEvent] = {}

    def record(
        self,
        rule_id: RuleId,
        severity: Severity,
        title: str,
        reason: str,
        zone: str,
        entity_key: str,
        timestamp: datetime,
        frame_id: str,
        evidence: dict[str, float | int | str] | None = None,
        extra_frame_ids: list[str] | None = None,
    ) -> None:
        key = (rule_id, entity_key, zone)
        existing = self._last_by_key.get(key)
        ev = evidence or {}
        incoming_frames = list(dict.fromkeys([*(extra_frame_ids or []), frame_id]))

        if existing is not None:
            gap_s = (timestamp - existing.last_seen).total_seconds()
            if gap_s <= self.cooldown_s:
                existing.last_seen = max(existing.last_seen, timestamp)
                existing.occurrence_count += 1
                for fid in incoming_frames:
                    if fid not in existing.frame_ids:
                        existing.frame_ids.append(fid)
                existing.severity = _higher_severity(existing.severity, severity)
                # Preserve worst-case numeric evidence metrics
                for k, v in ev.items():
                    if k == "min_altitude_m" and k in existing.evidence:
                        existing.evidence[k] = min(float(existing.evidence[k]), float(v))
                    elif k == "dwell_s" and k in existing.evidence:
                        existing.evidence[k] = max(float(existing.evidence[k]), float(v))
                    else:
                        existing.evidence[k] = v
                existing.reason = reason if len(reason) >= len(existing.reason) else existing.reason
                return

        alert = AlertEvent(
            alert_id=f"ALR-{len(self.alerts) + 1:04d}",
            rule_id=rule_id,
            severity=severity,
            title=title,
            reason=reason,
            zone=zone,
            entity_key=entity_key,
            first_seen=timestamp,
            last_seen=timestamp,
            occurrence_count=1,
            frame_ids=incoming_frames,
            evidence=ev,
        )
        self.alerts.append(alert)
        self._last_by_key[key] = alert


def evaluate_rules(
    frames: list[FrameRecord],
    policy: PolicyConfig,
) -> list[AlertEvent]:
    """Run all 5 deterministic security & safety rules over synchronized frames."""
    sorted_frames = sorted(frames, key=lambda f: f.timestamp)
    restricted = {normalize_zone(z) for z in policy.restricted_zones}
    non_vehicle = {normalize_zone(z) for z in policy.non_vehicle_zones} | restricted
    patterns = _compile_keyword_patterns(policy.high_risk_keywords)

    acc = _AlertAccumulator(cooldown_s=policy.alert_cooldown_s)

    # Track per-(track_id, zone) observations for occlusion-tolerant loitering dwell
    loiter_state: dict[tuple[str, str], dict[str, object]] = defaultdict(dict)

    for frame in sorted_frames:
        tel = frame.telemetry
        zone = normalize_zone(tel.zone) if tel else "unknown"
        is_restricted = zone in restricted
        is_non_vehicle = zone in non_vehicle
        is_after_hours = policy.is_after_hours(frame.timestamp)
        desc_lower = frame.description.lower()

        # RULE 4: Low-altitude drone safety breach
        if tel is not None and tel.altitude_m < policy.min_safe_altitude_m:
            sev = (
                Severity.CRITICAL
                if tel.altitude_m < policy.min_safe_altitude_m * 0.5
                else Severity.MEDIUM
            )
            acc.record(
                rule_id=RuleId.LOW_ALTITUDE,
                severity=sev,
                title=f"Low-altitude flight in {zone}",
                reason=(
                    f"Drone altitude {tel.altitude_m:.1f}m is below safe floor "
                    f"{policy.min_safe_altitude_m:.1f}m."
                ),
                zone=zone,
                entity_key="drone_telemetry",
                timestamp=frame.timestamp,
                frame_id=frame.frame_id,
                evidence={
                    "min_altitude_m": round(tel.altitude_m, 2),
                    "threshold_m": policy.min_safe_altitude_m,
                },
            )

        # RULE 1: Restricted-zone intrusion (actors only; passive objects handled by RULE_3)
        if is_restricted and frame.entities:
            for ent in frame.entities:
                if ent.entity_type not in _ACTOR_ENTITY_TYPES:
                    continue
                sev = _escalate_one(Severity.HIGH) if is_after_hours else Severity.HIGH
                acc.record(
                    rule_id=RuleId.RESTRICTED_ZONE,
                    severity=sev,
                    title=f"Restricted zone intrusion ({ent.canonical_label})",
                    reason=(
                        f"Entity {ent.track_id} ({ent.canonical_label}) entered restricted zone "
                        f"'{zone}'{' during after-hours' if is_after_hours else ''}."
                    ),
                    zone=zone,
                    entity_key=ent.track_id,
                    timestamp=frame.timestamp,
                    frame_id=frame.frame_id,
                    evidence={
                        "entity_type": ent.entity_type,
                        "label": ent.canonical_label,
                        "after_hours": int(is_after_hours),
                    },
                )

        # RULE 2: Loitering duration (occlusion-tolerant via loitering_max_gap_s)
        for ent in frame.entities:
            lkey = (ent.track_id, zone)
            state = loiter_state[lkey]
            last_ts: datetime | None = state.get("last_ts")  # type: ignore[assignment]
            if last_ts is None or (frame.timestamp - last_ts).total_seconds() > policy.loitering_max_gap_s:
                state["start_ts"] = frame.timestamp
                state["last_ts"] = frame.timestamp
                state["frame_ids"] = [frame.frame_id]
            else:
                state["last_ts"] = frame.timestamp
                fids: list[str] = state["frame_ids"]  # type: ignore[assignment]
                if frame.frame_id not in fids:
                    fids.append(frame.frame_id)

            start_ts: datetime = state["start_ts"]  # type: ignore[assignment]
            fids = state["frame_ids"]  # type: ignore[assignment]
            dwell_s = (frame.timestamp - start_ts).total_seconds()
            if dwell_s >= policy.loitering_threshold_s and len(fids) >= policy.loitering_min_frames:
                sev = Severity.HIGH if (is_restricted or is_after_hours) else Severity.MEDIUM
                acc.record(
                    rule_id=RuleId.LOITERING,
                    severity=sev,
                    title=f"Loitering detected in {zone} ({ent.canonical_label})",
                    reason=(
                        f"Entity {ent.track_id} ({ent.canonical_label}) dwelled in '{zone}' "
                        f"for {dwell_s:.0f}s across {len(fids)} frames"
                        f"{' (after-hours escalated)' if is_after_hours else ''}."
                    ),
                    zone=zone,
                    entity_key=ent.track_id,
                    timestamp=frame.timestamp,
                    frame_id=frame.frame_id,
                    evidence={
                        "dwell_s": round(dwell_s, 1),
                        "frames_in_window": len(fids),
                        "after_hours": int(is_after_hours),
                    },
                    extra_frame_ids=fids,
                )

        # RULE 3: High-risk object class (weapon/unattended_bag always; vehicle only in non-vehicle/restricted zones)
        matched_classes: set[str] = set()
        for cls_name, regex_list in patterns.items():
            if any(rx.search(desc_lower) for rx in regex_list):
                matched_classes.add(cls_name)
        for ent in frame.entities:
            if ent.entity_type in ("weapon", "vehicle"):
                matched_classes.add(ent.entity_type)
            elif ent.entity_type == "bag" and (
                "unattended" in ent.canonical_label
                or "abandoned" in ent.canonical_label
                or "suspicious" in ent.canonical_label
            ):
                matched_classes.add("unattended_bag")

        for cls_name in sorted(matched_classes):
            if cls_name == "vehicle" and not is_non_vehicle:
                # False-positive suppression: benign vehicles in allowed zones (parking_lot, loading_bay, roadway)
                continue

            if cls_name == "weapon":
                sev = Severity.CRITICAL
            elif cls_name == "unattended_bag":
                sev = Severity.HIGH
            else:
                sev = Severity.HIGH if is_restricted else Severity.MEDIUM

            if is_after_hours and cls_name != "weapon":
                sev = _escalate_one(sev)

            # Associate with matching entity track if present
            matched_ent = next(
                (
                    e
                    for e in frame.entities
                    if e.entity_type == cls_name
                    or (cls_name == "unattended_bag" and e.entity_type == "bag")
                ),
                None,
            )
            ekey = f"{cls_name}:{matched_ent.track_id if matched_ent else frame.frame_id}"
            acc.record(
                rule_id=RuleId.HIGH_RISK_OBJECT,
                severity=sev,
                title=f"High-risk object ({cls_name.replace('_', ' ')}) in {zone}",
                reason=(
                    f"Detected '{cls_name.replace('_', ' ')}' in zone '{zone}'"
                    f"{' (non-vehicle zone violation)' if cls_name == 'vehicle' else ''}"
                    f"{' during after-hours' if is_after_hours else ''}."
                ),
                zone=zone,
                entity_key=ekey,
                timestamp=frame.timestamp,
                frame_id=frame.frame_id,
                evidence={
                    "object_class": cls_name,
                    "after_hours": int(is_after_hours),
                },
            )

        # RULE 5: After-hours activity
        if is_after_hours and frame.entities:
            for ent in frame.entities:
                sev = Severity.HIGH if is_restricted else Severity.MEDIUM
                acc.record(
                    rule_id=RuleId.AFTER_HOURS,
                    severity=sev,
                    title=f"After-hours activity in {zone} ({ent.canonical_label})",
                    reason=(
                        f"Entity {ent.track_id} ({ent.canonical_label}) detected in '{zone}' at "
                        f"{frame.timestamp.strftime('%H:%M UTC')} during after-hours window "
                        f"({policy.after_hours_start_hour:02d}:00–{policy.after_hours_end_hour:02d}:00 UTC)."
                    ),
                    zone=zone,
                    entity_key=ent.track_id,
                    timestamp=frame.timestamp,
                    frame_id=frame.frame_id,
                    evidence={
                        "hour_utc": frame.timestamp.hour,
                        "window": f"{policy.after_hours_start_hour:02d}:00-{policy.after_hours_end_hour:02d}:00",
                    },
                )

    acc.alerts.sort(key=lambda a: (-SEVERITY_RANK[a.severity], a.first_seen))
    return acc.alerts
