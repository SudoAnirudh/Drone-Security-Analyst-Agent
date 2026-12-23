from __future__ import annotations

import os
import re
from typing import Iterable

from src.index import DroneIndex
from src.schemas import (
    AlertEvent,
    AnalystResponse,
    EntityVisitRollup,
    FrameRecord,
    SEVERITY_RANK,
)

_CITATION_RE = re.compile(r"\[(F[A-Za-z0-9_-]+)\]")
_MULTI_CITATION_RE = re.compile(r"\[(F[A-Za-z0-9_-]+(?:\s*,\s*F[A-Za-z0-9_-]+)+)\]")


def get_gemini_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st

        secret = st.secrets.get("GEMINI_API_KEY", "")
        if isinstance(secret, str) and secret.strip():
            return secret.strip()
    except Exception:
        pass
    return None


def _normalize_citation_brackets(text: str) -> str:
    """Split comma-separated citation brackets like [F001, F002] into [F001] [F002]."""
    def _expand(match: re.Match[str]) -> str:
        ids = [part.strip() for part in match.group(1).split(",") if part.strip()]
        return " ".join(f"[{fid}]" for fid in ids)

    return _MULTI_CITATION_RE.sub(_expand, text)


def validate_citations(
    text: str,
    allowed_frame_ids: set[str],
) -> tuple[str, list[str], list[str]]:
    """Extract [F...] citations, keep only allowed IDs, and strip hallucinated tags."""
    normalized = _normalize_citation_brackets(text)
    found = _CITATION_RE.findall(normalized)
    valid: list[str] = []
    invalid: list[str] = []
    for fid in found:
        if fid in allowed_frame_ids:
            if fid not in valid:
                valid.append(fid)
        else:
            if fid not in invalid:
                invalid.append(fid)

    cleaned = normalized
    for bad_id in invalid:
        cleaned = re.sub(rf"\s*\[{re.escape(bad_id)}\]", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned, valid, invalid


def _enforce_single_sentence(text: str) -> str:
    single = " ".join(text.strip().splitlines()).strip()
    if not single:
        return single
    parts = re.split(r"(?<=[.!?])\s+", single, maxsplit=1)
    result = parts[0].strip()
    if result and result[-1] not in ".!?":
        result += "."
    return result


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.5-flash") -> str:
    from google import genai  # Lazy import so offline/test runs stay lightweight

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    text = getattr(response, "text", None)
    if not text or not text.strip():
        raise ValueError("Gemini returned an empty response")
    return text.strip()


def _format_context(
    frames: Iterable[FrameRecord],
    alerts: Iterable[AlertEvent],
    rollups: Iterable[EntityVisitRollup],
) -> str:
    frame_lines: list[str] = []
    for f in frames:
        tel = f.telemetry
        tel_str = (
            f"zone={tel.zone}, alt={tel.altitude_m:.1f}m"
            if tel
            else "zone=unknown, sync=unmatched"
        )
        ent_str = ", ".join(f"{e.track_id}({e.canonical_label})" for e in f.entities) or "none"
        frame_lines.append(
            f"[{f.frame_id}] {f.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')} | {tel_str} | "
            f"entities={ent_str} | {f.description}"
        )

    alert_lines = [
        f"{a.alert_id} ({a.severity.value.upper()} | {a.rule_id.value}) {a.title} "
        f"frames={a.frame_ids} reason={a.reason}"
        for a in alerts
    ]

    repeat_lines = [
        f"{r.canonical_label} ({r.entity_type}): {r.visit_count} visits "
        f"({', '.join(r.visit_windows)}) across {r.total_frames} frames in {r.zones_visited}"
        for r in rollups
        if r.visit_count >= 2
    ]

    return (
        "<frames>\n"
        + ("\n".join(frame_lines) or "None")
        + "\n</frames>\n\n<alerts>\n"
        + ("\n".join(alert_lines) or "None")
        + "\n</alerts>\n\n<repeat_visits>\n"
        + ("\n".join(repeat_lines) or "None")
        + "\n</repeat_visits>"
    )


def _deterministic_summary(
    alerts: list[AlertEvent],
    frames: list[FrameRecord],
    rollups: list[EntityVisitRollup],
) -> tuple[str, list[str]]:
    if not frames:
        return "No frames have been indexed yet.", []

    if not alerts:
        first_id = frames[0].frame_id
        return (
            f"Mission recorded {len(frames)} synchronized frames with no security or safety rule violations [{first_id}].",
            [first_id],
        )

    top_alert = sorted(alerts, key=lambda a: (-SEVERITY_RANK[a.severity], a.first_seen))[0]
    cited = list(dict.fromkeys(top_alert.frame_ids[:3]))
    cite_str = " ".join(f"[{fid}]" for fid in cited)
    repeats = [r for r in rollups if r.visit_count >= 2]
    repeat_clause = (
        f", with {repeats[0].canonical_label} visiting {repeats[0].visit_count} times ({', '.join(repeats[0].visit_windows)})"
        if repeats
        else ""
    )
    sentence = (
        f"Mission logged {len(alerts)} deterministic alerts led by {top_alert.severity.value.upper()} "
        f"'{top_alert.title}' in {top_alert.zone}{repeat_clause} {cite_str}."
    )
    return _enforce_single_sentence(sentence), cited


def _deterministic_qa(
    question: str,
    retrieved: list[FrameRecord],
    alerts: list[AlertEvent],
    rollups: list[EntityVisitRollup],
) -> tuple[str, list[str]]:
    q_lower = question.lower()
    if any(w in q_lower for w in ("visit", "return", "repeat", "twice", "how many times")):
        repeats = [r for r in rollups if r.visit_count >= 2]
        if repeats:
            parts = [
                f"{r.canonical_label} ({r.entity_type}) appeared in {r.visit_count} separate visits "
                f"({', '.join(r.visit_windows)}) across {r.total_frames} frames"
                for r in repeats
            ]
            cited = [f.frame_id for f in retrieved[:3]]
            cite_str = " ".join(f"[{fid}]" for fid in cited)
            return f"Mission-wide repeat visits detected: {'; '.join(parts)} {cite_str}.", cited

    if not retrieved:
        return "No matching indexed frames were found for that query.", []

    snippets: list[str] = []
    cited: list[str] = []
    for f in retrieved[:4]:
        zone = f.telemetry.zone if f.telemetry else "unknown"
        ts = f.timestamp.strftime("%H:%M:%S UTC")
        snippets.append(f"[{f.frame_id}] ({ts}, {zone}): {f.description}")
        cited.append(f.frame_id)

    relevant_alerts = [
        a for a in alerts if any(fid in cited for fid in a.frame_ids)
    ]
    alert_note = (
        f" Related alerts: {', '.join(f'{a.alert_id} ({a.severity.value}: {a.title})' for a in relevant_alerts[:3])}."
        if relevant_alerts
        else " No rule alerts fired on these frames."
    )
    return "Matched frames: " + " | ".join(snippets) + alert_note, cited


def generate_summary(
    alerts: list[AlertEvent],
    frames: list[FrameRecord],
    rollups: list[EntityVisitRollup],
    api_key: str | None = None,
    force_deterministic: bool = False,
) -> AnalystResponse:
    """Generate a strictly grounded 1-sentence executive summary."""
    allowed_ids = {f.frame_id for f in frames}
    fallback_text, fallback_cites = _deterministic_summary(alerts, frames, rollups)

    if force_deterministic:
        return AnalystResponse(
            text=fallback_text,
            cited_frame_ids=fallback_cites,
            mode="fallback",
            fallback_reason="Force Deterministic mode enabled",
        )

    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    if not resolved_key:
        return AnalystResponse(
            text=fallback_text,
            cited_frame_ids=fallback_cites,
            mode="fallback",
            fallback_reason="GEMINI_API_KEY not configured",
        )

    context = _format_context(frames, alerts, rollups)
    prompt = (
        "You are a concise Drone Security Analyst. Write EXACTLY ONE sentence summarizing the mission's "
        "most important security/safety findings and any repeat-visit entities. Cite supporting frame IDs "
        "strictly using separate bracketed tags per citation (e.g. [F001] [F002], never [F001, F002]) "
        "from the provided <frames> only. Do not invent facts or IDs.\n\n"
        f"{context}"
    )

    try:
        raw = _call_gemini(prompt, resolved_key)
        cleaned, valid, invalid = validate_citations(_enforce_single_sentence(raw), allowed_ids)
        if not valid and allowed_ids:
            return AnalystResponse(
                text=fallback_text,
                cited_frame_ids=fallback_cites,
                dropped_invalid_citations=invalid,
                mode="fallback",
                fallback_reason="Gemini output lacked valid frame citations",
            )
        return AnalystResponse(
            text=cleaned,
            cited_frame_ids=valid,
            dropped_invalid_citations=invalid,
            mode="gemini",
        )
    except Exception as exc:
        return AnalystResponse(
            text=fallback_text,
            cited_frame_ids=fallback_cites,
            mode="fallback",
            fallback_reason=f"Gemini call failed: {exc}",
        )


def answer_question(
    question: str,
    index: DroneIndex,
    alerts: list[AlertEvent],
    rollups: list[EntityVisitRollup],
    api_key: str | None = None,
    force_deterministic: bool = False,
    limit: int = 8,
) -> AnalystResponse:
    """Answer a follow-up question grounded in BM25 FTS5 retrieved frames."""
    retrieved = index.search_frames(query=question, limit=limit)
    if not retrieved and alerts:
        top_alert_fids = [fid for a in alerts[:3] for fid in a.frame_ids]
        retrieved = index.get_frames_by_ids(top_alert_fids)[:limit]

    allowed_ids = {f.frame_id for f in retrieved}
    fallback_text, fallback_cites = _deterministic_qa(question, retrieved, alerts, rollups)

    if force_deterministic:
        return AnalystResponse(
            text=fallback_text,
            cited_frame_ids=fallback_cites,
            mode="fallback",
            fallback_reason="Force Deterministic mode enabled",
        )

    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    if not resolved_key:
        return AnalystResponse(
            text=fallback_text,
            cited_frame_ids=fallback_cites,
            mode="fallback",
            fallback_reason="GEMINI_API_KEY not configured",
        )

    context = _format_context(retrieved, alerts, rollups)
    prompt = (
        "You are a grounded Drone Security Analyst. Answer the user's question concisely using ONLY "
        "the <frames>, <alerts>, and <repeat_visits> context below. Cite frame IDs strictly using separate "
        "bracketed tags per citation (e.g. [F001] [F002], never [F001, F002]) using only IDs present in <frames>. "
        "If the context does not contain the answer, say so clearly.\n\n"
        f"{context}\n\nQuestion: {question}"
    )

    try:
        raw = _call_gemini(prompt, resolved_key)
        cleaned, valid, invalid = validate_citations(raw, allowed_ids)
        if not valid and allowed_ids:
            return AnalystResponse(
                text=fallback_text,
                cited_frame_ids=fallback_cites,
                dropped_invalid_citations=invalid,
                mode="fallback",
                fallback_reason="Gemini output lacked valid frame citations",
            )
        return AnalystResponse(
            text=cleaned,
            cited_frame_ids=valid,
            dropped_invalid_citations=invalid,
            mode="gemini",
        )
    except Exception as exc:
        return AnalystResponse(
            text=fallback_text,
            cited_frame_ids=fallback_cites,
            mode="fallback",
            fallback_reason=f"Gemini call failed: {exc}",
        )
