from __future__ import annotations

from collections import defaultdict
import re
from typing import Iterable

from src.schemas import EntityHint, EntityVisitRollup, FrameRecord, TrackedEntity, normalize_zone

_COLOR_WORDS = {
    "black",
    "white",
    "red",
    "blue",
    "green",
    "yellow",
    "gray",
    "grey",
    "silver",
    "brown",
    "orange",
    "purple",
    "dark",
}

_STOP_ATTRS = {
    "a",
    "an",
    "the",
    "in",
    "on",
    "at",
    "with",
    "near",
    "by",
    "of",
    "to",
    "from",
    "and",
    "wearing",
    "carrying",
    "parked",
    "standing",
    "walking",
    "moving",
    "loitering",
}


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def _normalize_label(entity_type: str, label: str | None, attributes: Iterable[str]) -> str:
    if label and label.strip():
        return _normalize_text(label)
    attr_tokens = [tok for a in attributes for tok in _normalize_text(a).split() if tok not in _STOP_ATTRS]
    if attr_tokens:
        return " ".join(sorted(set(attr_tokens[:3])))
    return _normalize_text(entity_type)


def _extract_attr_tokens(label: str | None, attributes: Iterable[str], description: str) -> set[str]:
    tokens: set[str] = set()
    if label:
        tokens.update(t for t in _normalize_text(label).split() if t not in _STOP_ATTRS)
    for attr in attributes:
        tokens.update(t for t in _normalize_text(attr).split() if t not in _STOP_ATTRS)
    if not tokens:
        desc_tokens = _normalize_text(description).split()
        tokens.update(t for t in desc_tokens if t in _COLOR_WORDS)
    return tokens


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


_NEGATION_BEFORE_RE = re.compile(
    r"(?:\b(?:no|zero|none|without|never)\b)[^.;:]{0,35}$"
)


def _is_negated(lower_text: str, match_start: int) -> bool:
    """Conservative lookback negation check within the current clause."""
    window = lower_text[max(0, match_start - 40) : match_start]
    # Limit lookback to the current clause after punctuation boundaries
    clause = re.split(r"[.;:]", window)[-1]
    return bool(_NEGATION_BEFORE_RE.search(clause))


def _infer_hints_from_description(description: str) -> list[EntityHint]:
    """Lightweight deterministic fallback when no structured entity hints are supplied."""
    lower = description.lower()
    hints: list[EntityHint] = []

    color_hits = [w for w in _normalize_text(lower).split() if w in _COLOR_WORDS]

    weapon_match = re.search(r"\b(weapon|gun|rifle|pistol|firearm|knife)\b", lower)
    if weapon_match and not _is_negated(lower, weapon_match.start()):
        hints.append(EntityHint(entity_type="weapon", label="weapon", attributes=color_hits[:2]))

    bag_match = re.search(
        r"\b(unattended bag|abandoned bag|suspicious package|unattended backpack|bag|backpack)\b",
        lower,
    )
    if bag_match and not _is_negated(lower, bag_match.start()):
        label = (
            "unattended bag"
            if "unattended" in lower or "abandoned" in lower or "suspicious" in lower
            else "bag"
        )
        hints.append(EntityHint(entity_type="bag", label=label, attributes=color_hits[:2]))

    vehicle_match = re.search(r"\b(ford f150|f150|delivery van|truck|van|suv|pickup|sedan|car|vehicle)\b", lower)
    if vehicle_match and not _is_negated(lower, vehicle_match.start()):
        base_label = vehicle_match.group(1)
        label = f"{color_hits[0]} {base_label}" if color_hits and color_hits[0] not in base_label else base_label
        hints.append(EntityHint(entity_type="vehicle", label=label, attributes=color_hits[:2]))

    person_match = re.search(
        r"\b(person|man|woman|individual|guard|intruder|driver|courier|worker|people)\b",
        lower,
    )
    if person_match and not _is_negated(lower, person_match.start()):
        base_label = person_match.group(1)
        hints.append(EntityHint(entity_type="person", label=base_label, attributes=color_hits[:2]))

    return hints


def track_entities(
    frames: list[FrameRecord],
    hints_by_frame: dict[str, list[EntityHint]] | None = None,
    track_timeout_s: float = 90.0,
) -> tuple[list[FrameRecord], dict[str, TrackedEntity]]:
    """Assign deterministic track IDs to entities across chronologically ordered frames.

    Continuous tracks break if an entity is absent longer than `track_timeout_s` so
    continuous loitering calculations stay bounded. Use `build_visit_rollups()` for
    mission-wide repeat-visit counting across hours.
    """
    hints_map = hints_by_frame or {}
    sorted_frames = sorted(frames, key=lambda f: f.timestamp)

    active_tracks: dict[str, TrackedEntity] = {}
    explicit_to_track: dict[str, str] = {}
    next_num = 1

    updated_frames: list[FrameRecord] = []

    for frame in sorted_frames:
        zone = normalize_zone(frame.telemetry.zone) if frame.telemetry else "unknown"
        if frame.frame_id in hints_map:
            hints = hints_map[frame.frame_id]
        else:
            hints = _infer_hints_from_description(frame.description)

        frame_entities: list[TrackedEntity] = []
        used_track_ids_in_frame: set[str] = set()

        for hint in hints:
            entity_type = _normalize_text(hint.entity_type) or "unknown"
            canonical_label = _normalize_label(entity_type, hint.label, hint.attributes)
            hint_attrs = _extract_attr_tokens(hint.label, hint.attributes, frame.description)

            matched_track: TrackedEntity | None = None
            match_method: str = "new"

            # 1) Explicit detector ID within timeout window
            if hint.entity_id:
                existing_tid = explicit_to_track.get(hint.entity_id)
                if existing_tid and existing_tid not in used_track_ids_in_frame:
                    cand = active_tracks[existing_tid]
                    gap_s = (frame.timestamp - cand.last_seen).total_seconds()
                    if gap_s <= track_timeout_s:
                        matched_track = cand
                        match_method = "explicit_id"

            # 2) Deterministic heuristic fallback (type + label/attribute overlap + zone + timeout)
            if matched_track is None:
                best_score = 0.0
                best_cand: TrackedEntity | None = None
                for tid, cand in active_tracks.items():
                    if tid in used_track_ids_in_frame:
                        continue
                    if cand.entity_type != entity_type:
                        continue
                    gap_s = (frame.timestamp - cand.last_seen).total_seconds()
                    if gap_s < 0 or gap_s > track_timeout_s:
                        continue

                    cand_attrs = _extract_attr_tokens(cand.canonical_label, cand.attributes, "")
                    same_label = cand.canonical_label == canonical_label
                    same_zone = zone in cand.zones_visited
                    overlap = _jaccard(hint_attrs, cand_attrs)

                    score = 0.0
                    if same_label:
                        score += 0.65
                    score += 0.35 * overlap
                    if same_zone:
                        score += 0.15

                    if score >= 0.55 and score > best_score:
                        best_score = score
                        best_cand = cand

                if best_cand is not None:
                    matched_track = best_cand
                    match_method = "heuristic"

            if matched_track is None:
                track_id = f"TRK-{next_num:03d}"
                next_num += 1
                merged_attrs = sorted(set(a.strip().lower() for a in hint.attributes if a.strip()))
                matched_track = TrackedEntity(
                    track_id=track_id,
                    entity_type=entity_type,
                    canonical_label=canonical_label,
                    attributes=merged_attrs,
                    match_method="new",
                    first_seen=frame.timestamp,
                    last_seen=frame.timestamp,
                    seen_count=1,
                    zones_visited=[zone],
                )
                active_tracks[track_id] = matched_track
                if hint.entity_id:
                    explicit_to_track[hint.entity_id] = track_id
            else:
                matched_track.last_seen = frame.timestamp
                matched_track.seen_count += 1
                matched_track.match_method = match_method  # type: ignore[assignment]
                if zone not in matched_track.zones_visited:
                    matched_track.zones_visited.append(zone)
                merged_attrs = sorted(
                    set(matched_track.attributes) | {a.strip().lower() for a in hint.attributes if a.strip()}
                )
                matched_track.attributes = merged_attrs
                if hint.entity_id:
                    explicit_to_track[hint.entity_id] = matched_track.track_id

            used_track_ids_in_frame.add(matched_track.track_id)
            frame_entities.append(matched_track.model_copy(deep=True))

        updated_frames.append(frame.model_copy(update={"entities": frame_entities}))

    return updated_frames, active_tracks


def build_visit_rollups(
    tracks: Iterable[TrackedEntity],
    visit_gap_s: float | None = None,
) -> list[EntityVisitRollup]:
    """Roll up tracks mission-wide by normalized (entity_type, canonical_label).

    Each separate track_id represents a distinct visit when separated by > track_timeout_s.
    If `visit_gap_s` is provided, visits closer than that gap are merged into one visit.
    """
    grouped: dict[tuple[str, str], list[TrackedEntity]] = defaultdict(list)
    for track in tracks:
        key = (_normalize_text(track.entity_type), _normalize_text(track.canonical_label))
        grouped[key].append(track)

    rollups: list[EntityVisitRollup] = []
    for (etype, label), group in grouped.items():
        group_sorted = sorted(group, key=lambda t: t.first_seen)
        merged_windows: list[tuple] = []
        for trk in group_sorted:
            if (
                visit_gap_s is not None
                and merged_windows
                and (trk.first_seen - merged_windows[-1][1]).total_seconds() <= visit_gap_s
            ):
                start, end = merged_windows[-1]
                merged_windows[-1] = (start, max(end, trk.last_seen))
            else:
                merged_windows.append((trk.first_seen, trk.last_seen))

        zones: list[str] = []
        for trk in group_sorted:
            for z in trk.zones_visited:
                if z not in zones:
                    zones.append(z)

        window_strs = [
            f"{s.strftime('%H:%M')}–{e.strftime('%H:%M')}"
            if s.strftime("%H:%M") != e.strftime("%H:%M")
            else s.strftime("%H:%M")
            for s, e in merged_windows
        ]

        rollups.append(
            EntityVisitRollup(
                rollup_key=f"{etype}:{label}",
                entity_type=etype,
                canonical_label=label,
                visit_count=len(merged_windows),
                total_frames=sum(t.seen_count for t in group_sorted),
                track_ids=[t.track_id for t in group_sorted],
                zones_visited=zones,
                visit_windows=window_strs,
                first_seen=group_sorted[0].first_seen,
                last_seen=group_sorted[-1].last_seen,
            )
        )

    rollups.sort(key=lambda r: (-r.visit_count, -r.total_frames, r.canonical_label))
    return rollups
