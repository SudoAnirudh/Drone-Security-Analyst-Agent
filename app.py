from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile

import streamlit as st

from src.analyst import answer_question, generate_summary, get_gemini_api_key
from src.index import DroneIndex
from src.ingest import load_mission_file, load_mission_payload
from src.rules import evaluate_rules
from src.schemas import EntityHint, FrameRecord, PolicyConfig, SEVERITY_RANK, TelemetryRecord
from src.tracker import build_visit_rollups, track_entities

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_mission.json"

st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🛸",
    layout="wide",
)


def _init_session_db() -> str:
    if "db_path" not in st.session_state:
        tmp = tempfile.NamedTemporaryFile(prefix="drone_fts_", suffix=".db", delete=False)
        tmp.close()
        st.session_state["db_path"] = tmp.name
    return str(st.session_state["db_path"])


def _load_default_data() -> None:
    if "raw_frames" not in st.session_state:
        frames, hints = load_mission_file(SAMPLE_PATH)
        st.session_state["raw_frames"] = frames
        st.session_state["raw_hints"] = hints
        st.session_state["source_label"] = "Built-in sample_mission.json"
        st.session_state["chat_history"] = []


def _parse_zone_list(raw: str) -> list[str]:
    return [z.strip().lower() for z in raw.split(",") if z.strip()]


def _rebuild_pipeline(policy: PolicyConfig) -> tuple[list[FrameRecord], dict, list, list, DroneIndex]:
    base_frames: list[FrameRecord] = st.session_state["raw_frames"]
    hints: dict[str, list[EntityHint]] = st.session_state["raw_hints"]

    tracked_frames, tracks = track_entities(
        base_frames,
        hints_by_frame=hints,
        track_timeout_s=policy.track_timeout_s,
    )
    rollups = build_visit_rollups(tracks.values())
    alerts = evaluate_rules(tracked_frames, policy)

    db_path = _init_session_db()
    index = DroneIndex(db_path)
    index.index_all(tracked_frames, tracks.values(), alerts)
    return tracked_frames, tracks, rollups, alerts, index


def _severity_badge(sev: str) -> str:
    colors = {
        "critical": "🔴 CRITICAL",
        "high": "🟠 HIGH",
        "medium": "🟡 MEDIUM",
        "low": "🔵 LOW",
    }
    return colors.get(sev.lower(), sev.upper())


_load_default_data()

# --- Sidebar: Data Source, PolicyConfig & Analyst Mode ---
with st.sidebar:
    st.title("🛸 Drone Analyst")
    st.caption("Deterministic rules + SQLite FTS5 + grounded Gemini Flash")

    st.subheader("1. Mission Data")
    uploaded = st.file_uploader("Upload JSON / JSONL", type=["json", "jsonl"])
    col_u1, col_u2 = st.columns(2)
    if uploaded is not None and col_u1.button("Load Upload", use_container_width=True):
        try:
            text = uploaded.read().decode("utf-8")
            frames, hints = load_mission_payload(text)
            if not frames:
                st.error("Uploaded file contained no valid frames.")
            else:
                st.session_state["raw_frames"] = frames
                st.session_state["raw_hints"] = hints
                st.session_state["source_label"] = uploaded.name
                st.session_state["chat_history"] = []
                st.success(f"Loaded {len(frames)} frames.")
        except Exception as exc:
            st.error(f"Failed to parse upload: {exc}")

    if col_u2.button("Reset Sample", use_container_width=True):
        frames, hints = load_mission_file(SAMPLE_PATH)
        st.session_state["raw_frames"] = frames
        st.session_state["raw_hints"] = hints
        st.session_state["source_label"] = "Built-in sample_mission.json"
        st.session_state["chat_history"] = []
        st.rerun()

    st.info(f"Active: **{st.session_state['source_label']}** ({len(st.session_state['raw_frames'])} frames)")

    st.subheader("2. Analyst Mode")
    analyst_mode = st.radio(
        "LLM Mode",
        options=["Auto (Gemini + fallback)", "Force Deterministic"],
        index=0,
        help="Auto uses Gemini 2.5 Flash when GEMINI_API_KEY is configured and falls back cleanly on error or invalid citations.",
    )
    force_det = analyst_mode == "Force Deterministic"
    has_key = bool(get_gemini_api_key())
    st.caption(f"GEMINI_API_KEY detected: {'Yes' if has_key else 'No (will use fallback)'}")

    st.subheader("3. PolicyConfig Thresholds")
    defaults = PolicyConfig()
    restricted_str = st.text_input(
        "Restricted zones (comma-sep)",
        value=", ".join(defaults.restricted_zones),
    )
    non_vehicle_str = st.text_input(
        "Non-vehicle zones (comma-sep)",
        value=", ".join(defaults.non_vehicle_zones),
    )
    loiter_s = st.slider("Loitering threshold (s)", 10, 180, int(defaults.loitering_threshold_s), 5)
    min_alt = st.slider("Min safe altitude (m)", 5, 50, int(defaults.min_safe_altitude_m), 1)
    track_timeout = st.slider("Continuous track timeout (s)", 30, 300, int(defaults.track_timeout_s), 15)
    cooldown_s = st.slider("Alert cooldown (s)", 0, 300, int(defaults.alert_cooldown_s), 15)
    after_start = st.slider("After-hours start (UTC hr)", 0, 23, defaults.after_hours_start_hour)
    after_end = st.slider("After-hours end (UTC hr)", 0, 23, defaults.after_hours_end_hour)

policy = PolicyConfig(
    restricted_zones=_parse_zone_list(restricted_str),
    non_vehicle_zones=_parse_zone_list(non_vehicle_str),
    loitering_threshold_s=float(loiter_s),
    min_safe_altitude_m=float(min_alt),
    track_timeout_s=float(track_timeout),
    alert_cooldown_s=float(cooldown_s),
    after_hours_start_hour=int(after_start),
    after_hours_end_hour=int(after_end),
)

frames, tracks, rollups, alerts, index = _rebuild_pipeline(policy)

# --- Header & KPIs ---
st.title("Drone Security Analyst Agent")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Indexed Frames", len(frames))
kpi2.metric("Continuous Tracks", len(tracks))
kpi3.metric("Repeat-Visit Entities", sum(1 for r in rollups if r.visit_count >= 2))
kpi4.metric(
    "Deterministic Alerts",
    len(alerts),
    delta=f"{sum(1 for a in alerts if a.severity.value in ('critical', 'high'))} high/crit",
    delta_color="inverse",
)

# --- Executive Summary (cached in session_state to avoid redundant Gemini calls) ---
summary_cache_key = (
    st.session_state["source_label"],
    len(frames),
    tuple((a.alert_id, a.occurrence_count, a.severity.value) for a in alerts),
    tuple((r.rollup_key, r.visit_count, r.total_frames) for r in rollups),
    force_det,
)
if st.session_state.get("summary_cache_key") != summary_cache_key:
    st.session_state["summary_cache_value"] = generate_summary(
        alerts=alerts,
        frames=frames,
        rollups=rollups,
        force_deterministic=force_det,
    )
    st.session_state["summary_cache_key"] = summary_cache_key
summary_resp = st.session_state["summary_cache_value"]
with st.container(border=True):
    badge = "GEMINI 2.5 FLASH" if summary_resp.mode == "gemini" else "DETERMINISTIC FALLBACK"
    st.markdown(f"**Executive Summary (1 Sentence)** · `{badge}`")
    st.write(summary_resp.text)
    if summary_resp.fallback_reason:
        st.caption(f"Fallback reason: {summary_resp.fallback_reason}")

# --- Main Tabs ---
tab_alerts, tab_frames, tab_entities, tab_qa, tab_test = st.tabs(
    [
        f"Alerts ({len(alerts)})",
        f"Indexed Frames ({len(frames)})",
        f"Entities & Repeat Visits ({len(rollups)})",
        "Follow-up Q&A",
        "Test a Single Frame",
    ]
)

with tab_alerts:
    st.subheader("Deterministic Rule Alerts")
    if not alerts:
        st.success("No security or safety rule violations detected under the current PolicyConfig.")
    else:
        for alert in sorted(alerts, key=lambda a: (-SEVERITY_RANK[a.severity], a.first_seen)):
            with st.expander(
                f"{_severity_badge(alert.severity.value)} | {alert.alert_id} — {alert.title} "
                f"({alert.occurrence_count}x, frames: {', '.join(alert.frame_ids)})",
                expanded=alert.severity.value in ("critical", "high"),
            ):
                st.write(alert.reason)
                c1, c2, c3, c4 = st.columns(4)
                c1.write(f"**Rule:** `{alert.rule_id.value}`")
                c2.write(f"**Zone:** `{alert.zone}`")
                c3.write(f"**First:** `{alert.first_seen.strftime('%H:%M:%S UTC')}`")
                c4.write(f"**Last:** `{alert.last_seen.strftime('%H:%M:%S UTC')}`")
                if alert.evidence:
                    st.json(alert.evidence)

with tab_frames:
    st.subheader("Indexed Frames (SQLite FTS5)")
    fcol1, fcol2, fcol3 = st.columns([2, 1, 1])
    search_text = fcol1.text_input("Object / text search", placeholder="e.g. F150, dark hoodie, unattended bag")
    zone_options = ["all"] + index.get_all_zones()
    zone_filter = fcol2.selectbox("Zone", options=zone_options)

    if frames:
        min_dt = min(f.timestamp for f in frames)
        max_dt = max(f.timestamp for f in frames)
        start_hr, end_hr = fcol3.slider(
            "UTC hour range",
            min_value=0,
            max_value=23,
            value=(0, 23),
            help=f"Mission span: {min_dt.strftime('%H:%M')}–{max_dt.strftime('%H:%M')} UTC",
        )
    else:
        start_hr, end_hr = 0, 23

    filtered = index.search_frames(query=search_text, zone=zone_filter, limit=200)
    filtered = [f for f in filtered if start_hr <= f.timestamp.hour <= end_hr]

    st.caption(f"Showing {len(filtered)} of {len(frames)} indexed frames")
    rows = []
    for f in filtered:
        tel = f.telemetry
        rows.append(
            {
                "frame_id": f.frame_id,
                "time_utc": f.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "zone": tel.zone if tel else "unknown",
                "alt_m": round(tel.altitude_m, 1) if tel else None,
                "after_hours": policy.is_after_hours(f.timestamp),
                "tracks": ", ".join(f"{e.track_id} ({e.canonical_label})" for e in f.entities),
                "description": f.description,
                "sync": f.sync_status,
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

with tab_entities:
    st.subheader("Mission-Wide Repeat-Visit Rollup")
    st.caption(
        f"Continuous tracks break after `{int(policy.track_timeout_s)}s` for loitering accuracy; "
        "this rollup groups by normalized `(entity_type, canonical_label)` across the entire mission."
    )
    rollup_rows = [
        {
            "entity": r.canonical_label,
            "type": r.entity_type,
            "visits": r.visit_count,
            "visit_windows_utc": ", ".join(r.visit_windows),
            "total_frames": r.total_frames,
            "track_ids": ", ".join(r.track_ids),
            "zones": ", ".join(r.zones_visited),
        }
        for r in rollups
    ]
    st.dataframe(rollup_rows, use_container_width=True, hide_index=True)

with tab_qa:
    st.subheader("Frame-Cited Follow-Up Q&A")
    sample_qs = [
        "Which entities returned for repeat visits?",
        "What happened at the main gate after midnight?",
        "Where was the unattended bag or weapon detected?",
    ]
    q_cols = st.columns(len(sample_qs))
    preset_q = None
    for idx, q in enumerate(sample_qs):
        if q_cols[idx].button(q, use_container_width=True):
            preset_q = q

    user_q = st.chat_input("Ask about any entity, zone, alert, or timestamp...")
    active_q = preset_q or user_q

    if active_q:
        resp = answer_question(
            question=active_q,
            index=index,
            alerts=alerts,
            rollups=rollups,
            force_deterministic=force_det,
        )
        st.session_state["chat_history"].append((active_q, resp))

    for q_text, resp in st.session_state.get("chat_history", []):
        with st.chat_message("user"):
            st.write(q_text)
        with st.chat_message("assistant"):
            mode_tag = "GEMINI" if resp.mode == "gemini" else "FALLBACK"
            st.write(resp.text)
            st.caption(
                f"Mode: `{mode_tag}` · Cited frames: `{', '.join(resp.cited_frame_ids) or 'none'}`"
                + (
                    f" · Dropped invalid citations: `{', '.join(resp.dropped_invalid_citations)}`"
                    if resp.dropped_invalid_citations
                    else ""
                )
            )
            if resp.fallback_reason:
                st.caption(f"Fallback reason: {resp.fallback_reason}")

with tab_test:
    st.subheader("Test a Single Frame (No JSON Upload Required)")
    st.caption("Append a synthetic frame to the active session to watch tracking, FTS5 indexing, and rule alerts update live.")
    with st.form("single_frame_form"):
        t1, t2, t3 = st.columns(3)
        next_num = len(st.session_state["raw_frames"]) + 1
        new_fid = t1.text_input("Frame ID", value=f"F{next_num:03d}")
        new_zone = t2.text_input("Zone", value="main_gate")
        new_alt = t3.number_input("Altitude (m)", min_value=0.0, max_value=500.0, value=10.5, step=0.5)

        t4, t5, t6 = st.columns(3)
        new_ts = t4.text_input("UTC Timestamp (ISO-8601)", value="2026-12-23T00:12:00Z")
        new_ent_type = t5.selectbox("Entity Type (optional)", ["(auto from text)", "person", "vehicle", "bag", "weapon"])
        new_ent_label = t6.text_input("Entity Label (optional)", value="Blue Ford F150")

        new_desc = st.text_area(
            "Frame Description",
            value="Blue Ford F150 spotted inside main_gate after midnight while drone hovered low.",
        )
        submitted = st.form_submit_button("Ingest Frame & Re-run Rules")

    if submitted:
        try:
            candidate_fid = new_fid.strip()
            existing_fids = {f.frame_id for f in st.session_state["raw_frames"]}
            if not candidate_fid:
                st.error("Frame ID cannot be empty.")
                st.stop()
            if candidate_fid in existing_fids:
                st.error(f"Duplicate Frame ID `{candidate_fid}` already exists in the mission.")
                st.stop()

            parsed_ts = datetime.fromisoformat(new_ts.replace("Z", "+00:00"))
            if parsed_ts.tzinfo is None:
                parsed_ts = parsed_ts.replace(tzinfo=timezone.utc)
            new_frame = FrameRecord(
                frame_id=candidate_fid,
                timestamp=parsed_ts,
                description=new_desc.strip(),
                telemetry=TelemetryRecord(
                    timestamp=parsed_ts,
                    lat=18.5205,
                    lon=73.8568,
                    altitude_m=float(new_alt),
                    zone=new_zone.strip().lower(),
                ),
                sync_status="pre_synced",
            )
            st.session_state["raw_frames"] = [*st.session_state["raw_frames"], new_frame]
            if new_ent_type != "(auto from text)":
                st.session_state["raw_hints"] = {
                    **st.session_state["raw_hints"],
                    new_frame.frame_id: [
                        EntityHint(
                            entity_type=new_ent_type,
                            label=new_ent_label.strip() or new_ent_type,
                        )
                    ],
                }
            st.success(f"Added frame `{new_frame.frame_id}` and recomputed index + alerts.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not ingest frame: {exc}")
