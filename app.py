"""Unified Dashboard — Cross-system log-anomaly correlation, prediction & advisor UI."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from advisor.advisor import advise, template_advice
from agent4.correlator import correlate, evaluate
from make_fake_events import generate_demo_events

# ---------------------------------------------------------------------------
# Constants & visual palettes
# ---------------------------------------------------------------------------

DEFAULT_EVENTS_PATH = Path(__file__).resolve().parent / "events.json"
VALID_SEVERITIES = ["low", "medium", "high", "critical"]
SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}
SEVERITY_COLORS = {
    "low": "#22c55e",       # green
    "medium": "#f59e0b",    # amber
    "high": "#f97316",      # orange
    "critical": "#ef4444",  # red
}
SEVERITY_BADGE_EMOJI = {
    "low": "🟢",
    "medium": "🟡",
    "high": "🟠",
    "critical": "🔴",
}

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def parse_timestamp(ts: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp (including trailing 'Z') into naive UTC datetime."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def validate_severity(value: Any) -> str:
    """Ensure severity is one of [low, medium, high, critical]."""
    if isinstance(value, str):
        sev = value.strip().lower()
        if sev in SEVERITY_RANK:
            return sev
    return "low"


def clamp_confidence(value: Any) -> float:
    """Parse and clamp confidence score into [0.0, 1.0]."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return 0.5
    return round(max(0.0, min(1.0, val)), 4)


def normalize_events(raw_data: Any) -> tuple[list[dict[str, Any]], int]:
    """Normalize raw JSON into validated event dicts sorted by timestamp.

    Returns (normalized_events, skipped_count).
    """
    if not isinstance(raw_data, list):
        return [], 0

    normalized: list[tuple[datetime, dict[str, Any]]] = []
    skipped = 0

    for idx, item in enumerate(raw_data, start=1):
        if not isinstance(item, dict):
            skipped += 1
            continue

        dt = parse_timestamp(item.get("timestamp"))
        if dt is None:
            skipped += 1
            continue

        raw_ev = item.get("evidence")
        if isinstance(raw_ev, list):
            evidence = [str(line) for line in raw_ev if line is not None]
        elif isinstance(raw_ev, str) and raw_ev.strip():
            evidence = [raw_ev.strip()]
        else:
            evidence = []

        event = {
            "event_id": str(item.get("event_id") or f"evt-{idx}"),
            "agent": str(item.get("agent") or "unknown").strip().lower(),
            "timestamp": dt.strftime("%Y-%m-%dT%H:%M:%S"),
            "timestamp_raw": str(item.get("timestamp")),
            "severity": validate_severity(item.get("severity")),
            "anomaly_type": str(item.get("anomaly_type") or "unknown_anomaly").strip(),
            "confidence": clamp_confidence(item.get("confidence")),
            "entity": str(item.get("entity") or "unknown-entity").strip(),
            "evidence": evidence,
        }
        normalized.append((dt, event))

    normalized.sort(key=lambda pair: pair[0])
    return [ev for _, ev in normalized], skipped


@st.cache_data(show_spinner=False)
def load_and_normalize_json(raw_bytes: bytes) -> tuple[list[dict[str, Any]], int, str | None]:
    """Decode uploaded or disk JSON bytes and normalize events."""
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [], 0, f"Invalid JSON file: {exc}"
    if not isinstance(parsed, list):
        return [], 0, "Expected a JSON list of event objects."
    events, skipped = normalize_events(parsed)
    return events, skipped, None


@st.cache_data(show_spinner=False)
def run_correlate_cached(events_json: str, window_min: int) -> list[dict[str, Any]]:
    """Run Agent 4 correlation with Streamlit caching."""
    events = json.loads(events_json)
    return correlate(events, window_min=window_min)


@st.cache_data(show_spinner=False)
def get_cached_advice(incident_json: str, use_llm: bool) -> str:
    """Compute and cache Advisor output per incident and LLM toggle."""
    incident = json.loads(incident_json)
    return advise(incident) if use_llm else template_advice(incident)


def events_to_dataframe(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert normalized events into a DataFrame ready for Altair & tables."""
    if not events:
        return pd.DataFrame(
            columns=[
                "event_id",
                "agent",
                "timestamp",
                "timestamp_str",
                "severity",
                "anomaly_type",
                "confidence",
                "entity",
                "evidence_text",
            ]
        )

    rows = []
    for ev in events:
        evidence_list = ev.get("evidence") or []
        rows.append(
            {
                "event_id": ev.get("event_id", ""),
                "agent": ev.get("agent", "unknown"),
                "timestamp": parse_timestamp(ev.get("timestamp")),
                "timestamp_str": ev.get("timestamp_raw") or ev.get("timestamp", ""),
                "severity": validate_severity(ev.get("severity")),
                "anomaly_type": ev.get("anomaly_type", ""),
                "confidence": clamp_confidence(ev.get("confidence")),
                "entity": ev.get("entity", ""),
                "evidence_text": " | ".join(str(x) for x in evidence_list) if evidence_list else "—",
            }
        )
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def build_timeline_chart(
    df: pd.DataFrame,
    height: int = 320,
    x_domain: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    interactive: bool = True,
) -> alt.Chart:
    """Build an Altair scatter timeline chart colored by severity and sized by confidence."""
    x_kwargs: dict[str, Any] = {"title": "Time"}
    if x_domain is not None and x_domain[0] < x_domain[1]:
        x_kwargs["scale"] = alt.Scale(domain=[x_domain[0].isoformat(), x_domain[1].isoformat()])

    chart = (
        alt.Chart(df)
        .mark_circle(opacity=0.9, stroke="#0e1117", strokeWidth=1)
        .encode(
            x=alt.X("timestamp:T", **x_kwargs),
            y=alt.Y("agent:N", title="Agent", sort=alt.SortField("agent")),
            color=alt.Color(
                "severity:N",
                title="Severity",
                scale=alt.Scale(
                    domain=VALID_SEVERITIES,
                    range=[SEVERITY_COLORS[s] for s in VALID_SEVERITIES],
                ),
            ),
            size=alt.Size(
                "confidence:Q",
                title="Confidence",
                scale=alt.Scale(domain=[0.0, 1.0], range=[70, 420]),
            ),
            tooltip=[
                alt.Tooltip("event_id:N", title="Event ID"),
                alt.Tooltip("agent:N", title="Agent"),
                alt.Tooltip("timestamp_str:N", title="Timestamp"),
                alt.Tooltip("severity:N", title="Severity"),
                alt.Tooltip("anomaly_type:N", title="Anomaly Type"),
                alt.Tooltip("confidence:Q", title="Confidence", format=".2f"),
                alt.Tooltip("entity:N", title="Entity"),
                alt.Tooltip("evidence_text:N", title="Evidence"),
            ],
        )
        .properties(height=height)
    )
    return chart.interactive() if interactive else chart


def parse_advice_sections(advice_text: str) -> dict[str, str]:
    """Parse advisor output into the four labeled sections."""
    labels = ["What happened", "Why", "What next", "What to do"]
    sections = {label: "" for label in labels}

    pattern = re.compile(
        r"(?im)^\s*(?:\*\*)?(What happened|Why|What next|What to do)\s*:?(?:\*\*)?\s*"
    )
    matches = list(pattern.finditer(advice_text or ""))
    if not matches:
        sections["What happened"] = (advice_text or "").strip()
        return sections

    canonical = {label.lower(): label for label in labels}
    for idx, match in enumerate(matches):
        key = canonical[match.group(1).lower()]
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(advice_text)
        sections[key] = advice_text[start:end].strip()

    return sections


def format_recommendations_export(incidents: list[dict[str, Any]], advice_map: dict[int, str]) -> str:
    """Build a plain-text export bundle of all incident recommendations."""
    lines = [
        "Unified Dashboard — Incident Recommendations Export",
        "=" * 54,
        "",
    ]
    for inc in incidents:
        inc_id = inc["incident_id"]
        lines.append(
            f"Incident #{inc_id} | Severity: {inc['max_severity'].upper()} | "
            f"Agents: {', '.join(inc['agents_involved'])} | {inc['start']} -> {inc['end']}"
        )
        lines.append("-" * 54)
        lines.append(advice_map.get(inc_id, ""))
        lines.append("")
    return "\n".join(lines)


def reset_replay_state() -> None:
    """Clear live simulation session state when data or window changes."""
    st.session_state["replay_running"] = False
    st.session_state["replay_done"] = False
    st.session_state["replay_count"] = 0


# ---------------------------------------------------------------------------
# Page setup & sidebar
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Unified Dashboard", page_icon="🛡️", layout="wide")

st.title("Unified Dashboard")
st.caption("Live simulation · incident timeline · anomaly scores · predictions · recommendations")

with st.sidebar:
    st.header("Controls")
    uploaded_file = st.file_uploader("Upload events.json", type=["json"])
    window_min = st.slider("Incident window (minutes)", min_value=1, max_value=30, value=5)
    use_llm = st.checkbox("Use local LLM (Ollama) for advice", value=False)

    if st.button("Regenerate demo data", width="stretch"):
        generate_demo_events(DEFAULT_EVENTS_PATH, seed=None)
        st.cache_data.clear()
        reset_replay_state()
        st.rerun()

# ---------------------------------------------------------------------------
# Load & validate events
# ---------------------------------------------------------------------------

events: list[dict[str, Any]] = []
skipped_count = 0
load_error: str | None = None

if uploaded_file is not None:
    events, skipped_count, load_error = load_and_normalize_json(uploaded_file.getvalue())
else:
    if not DEFAULT_EVENTS_PATH.exists():
        st.warning(
            f"No `events.json` found at `{DEFAULT_EVENTS_PATH}`. "
            "Generate demo data or upload an `events.json` file in the sidebar."
        )
        if st.button("Generate demo data now", type="primary"):
            generate_demo_events(DEFAULT_EVENTS_PATH, seed=42)
            st.cache_data.clear()
            reset_replay_state()
            st.rerun()
        st.stop()

    raw_bytes = DEFAULT_EVENTS_PATH.read_bytes()
    events, skipped_count, load_error = load_and_normalize_json(raw_bytes)

if load_error:
    st.error(load_error)
    st.stop()

if skipped_count > 0:
    st.toast(f"Skipped {skipped_count} malformed event(s) without valid timestamps.", icon="⚠️")

if not events:
    st.info("The loaded events list is empty. Regenerate demo data or upload a non-empty `events.json`.")
    if st.button("Generate demo data", type="primary"):
        generate_demo_events(DEFAULT_EVENTS_PATH, seed=42)
        st.cache_data.clear()
        reset_replay_state()
        st.rerun()
    st.stop()

# Correlate all events for dashboard tabs
events_json_str = json.dumps(events, sort_keys=True)
incidents = run_correlate_cached(events_json_str, window_min)
all_df = events_to_dataframe(events)

# ---------------------------------------------------------------------------
# Top KPI row
# ---------------------------------------------------------------------------

agents_present = sorted({ev["agent"] for ev in events})
highest_severity = max((ev["severity"] for ev in events), key=lambda s: SEVERITY_RANK[s])

kpi_cols = st.columns(4)
kpi_cols[0].metric("Total Events", len(events))
kpi_cols[1].metric("Number of Incidents", len(incidents))
kpi_cols[2].metric("Agents Reporting", f"{len(agents_present)} ({', '.join(agents_present)})")
kpi_cols[3].metric(
    "Highest Severity",
    f"{SEVERITY_BADGE_EMOJI[highest_severity]} {highest_severity.upper()}",
)

# ---------------------------------------------------------------------------
# Main 5 Tabs
# ---------------------------------------------------------------------------

tab_live, tab_timeline, tab_scores, tab_predictions, tab_recommendations = st.tabs(
    [
        "Live simulation",
        "Incident timeline",
        "Anomaly scores",
        "Predictions",
        "Recommendations",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live simulation
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Live Event Replay")
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
    delay_sec = ctrl_col1.slider(
        "Replay delay (seconds per event)",
        min_value=0.1,
        max_value=2.0,
        value=0.3,
        step=0.1,
    )
    start_clicked = ctrl_col2.button("Start replay", type="primary", width="stretch")
    stop_clicked = ctrl_col3.button("Stop", width="stretch")

    if "replay_running" not in st.session_state:
        st.session_state["replay_running"] = False
    if "replay_done" not in st.session_state:
        st.session_state["replay_done"] = False
    if "replay_count" not in st.session_state:
        st.session_state["replay_count"] = 0

    if stop_clicked:
        st.session_state["replay_running"] = False
        st.session_state["replay_done"] = False

    if start_clicked:
        st.session_state["replay_running"] = True
        st.session_state["replay_done"] = False
        st.session_state["replay_count"] = 0

    status_ph = st.empty()
    metrics_ph = st.empty()
    chart_ph = st.empty()
    table_ph = st.empty()

    min_ts = all_df["timestamp"].min()
    max_ts = all_df["timestamp"].max()
    if min_ts == max_ts:
        x_domain = (min_ts - pd.Timedelta(minutes=1), max_ts + pd.Timedelta(minutes=1))
    else:
        pad = (max_ts - min_ts) * 0.04
        x_domain = (min_ts - pad, max_ts + pad)

    def render_replay_frame(seen_events: list[dict[str, Any]]) -> None:
        seen_incidents = correlate(seen_events, window_min=window_min)
        latest = seen_events[-1]

        with metrics_ph.container():
            m1, m2, m3 = st.columns(3)
            m1.metric("Events Seen", f"{len(seen_events)} / {len(events)}")
            m2.metric("Incidents So Far", len(seen_incidents))
            m3.metric("Latest Anomaly Type", f"{latest['anomaly_type']} ({latest['agent']})")

        seen_df = events_to_dataframe(seen_events)
        chart = build_timeline_chart(seen_df, height=280, x_domain=x_domain, interactive=False)
        chart_ph.altair_chart(chart, width="stretch")

        display_cols = [
            "event_id",
            "timestamp_str",
            "agent",
            "severity",
            "anomaly_type",
            "confidence",
            "entity",
        ]
        newest_first = seen_df.iloc[::-1][display_cols].rename(
            columns={"timestamp_str": "timestamp"}
        )
        table_ph.dataframe(newest_first, width="stretch", hide_index=True)

    if st.session_state["replay_running"]:
        for idx in range(len(events)):
            if not st.session_state.get("replay_running", False):
                break
            st.session_state["replay_count"] = idx + 1
            status_ph.info(f"Streaming event {idx + 1} of {len(events)}...")
            render_replay_frame(events[: idx + 1])
            time.sleep(delay_sec)
        else:
            st.session_state["replay_running"] = False
            st.session_state["replay_done"] = True
            status_ph.success(
                f"Replay complete! Processed all {len(events)} events into "
                f"{len(incidents)} correlated incident(s)."
            )
    elif st.session_state["replay_count"] > 0:
        count = min(st.session_state["replay_count"], len(events))
        render_replay_frame(events[:count])
        if st.session_state["replay_done"]:
            status_ph.success(
                f"Replay complete! Processed all {len(events)} events into "
                f"{len(incidents)} correlated incident(s)."
            )
        else:
            status_ph.warning(f"Replay stopped at {count} / {len(events)} events.")
    else:
        status_ph.info("Click **Start replay** to stream events chronologically.")

# ---------------------------------------------------------------------------
# Tab 2: Incident timeline
# ---------------------------------------------------------------------------
with tab_timeline:
    st.subheader("Cross-System Event Timeline")
    timeline_chart = build_timeline_chart(all_df, height=340, interactive=True)
    st.altair_chart(timeline_chart, width="stretch")

    st.subheader("Correlated Incidents")
    inc_rows = []
    for inc in incidents:
        candidates = inc.get("root_cause_candidates") or []
        top_entity = candidates[0]["entity"] if candidates else "—"
        inc_rows.append(
            {
                "id": inc["incident_id"],
                "start": inc["start"],
                "end": inc["end"],
                "agents": ", ".join(inc["agents_involved"]),
                "event count": inc["num_events"],
                "max severity": inc["max_severity"],
                "top root-cause entity": top_entity,
            }
        )
    inc_df = pd.DataFrame(inc_rows)
    st.dataframe(inc_df, width="stretch", hide_index=True)

    st.subheader("Inspect Incident Details")
    inc_options = {
        inc["incident_id"]: (
            f"Incident #{inc['incident_id']} — {inc['max_severity'].upper()} | "
            f"{inc['num_events']} event(s) | {', '.join(inc['agents_involved'])} | "
            f"{inc['start']}"
        )
        for inc in incidents
    }
    selected_id = st.selectbox(
        "Select an incident to inspect its events and evidence",
        options=list(inc_options.keys()),
        format_func=lambda iid: inc_options[iid],
    )
    selected_inc = next(inc for inc in incidents if inc["incident_id"] == selected_id)

    sel_df = events_to_dataframe(selected_inc["events"])
    st.dataframe(
        sel_df[
            [
                "event_id",
                "timestamp_str",
                "agent",
                "severity",
                "anomaly_type",
                "confidence",
                "entity",
            ]
        ].rename(columns={"timestamp_str": "timestamp"}),
        width="stretch",
        hide_index=True,
    )

    st.markdown("**Evidence Log Lines**")
    for ev in selected_inc["events"]:
        ev_lines = ev.get("evidence") or ["(no evidence lines)"]
        header = (
            f"{SEVERITY_BADGE_EMOJI[ev['severity']]} `[{ev['timestamp']}]` "
            f"**{ev['agent']}** · `{ev['entity']}` · `{ev['anomaly_type']}`"
        )
        st.markdown(header)
        st.code("\n".join(ev_lines), language="text")

# ---------------------------------------------------------------------------
# Tab 3: Anomaly scores
# ---------------------------------------------------------------------------
with tab_scores:
    st.subheader("Confidence Over Time by Agent")
    score_line = (
        alt.Chart(all_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("timestamp:T", title="Time"),
            y=alt.Y("confidence:Q", title="Confidence", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("agent:N", title="Agent"),
            tooltip=[
                alt.Tooltip("event_id:N", title="Event ID"),
                alt.Tooltip("agent:N", title="Agent"),
                alt.Tooltip("timestamp_str:N", title="Timestamp"),
                alt.Tooltip("severity:N", title="Severity"),
                alt.Tooltip("anomaly_type:N", title="Anomaly Type"),
                alt.Tooltip("confidence:Q", title="Confidence", format=".2f"),
                alt.Tooltip("entity:N", title="Entity"),
            ],
        )
        .properties(height=300)
        .interactive()
    )
    st.altair_chart(score_line, width="stretch")

    col_avg, col_sev = st.columns(2)
    with col_avg:
        st.subheader("Average Anomaly Score per Agent")
        avg_df = all_df.groupby("agent", as_index=False)["confidence"].mean()
        avg_bar = (
            alt.Chart(avg_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("agent:N", title="Agent"),
                y=alt.Y("confidence:Q", title="Avg Confidence", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("agent:N", legend=None),
                tooltip=[
                    alt.Tooltip("agent:N", title="Agent"),
                    alt.Tooltip("confidence:Q", title="Avg Score", format=".3f"),
                ],
            )
            .properties(height=250)
        )
        st.altair_chart(avg_bar, width="stretch")

    with col_sev:
        st.subheader("Event Count per Severity")
        sev_counts = (
            all_df["severity"]
            .value_counts()
            .reindex(VALID_SEVERITIES, fill_value=0)
            .reset_index()
        )
        sev_counts.columns = ["severity", "count"]
        sev_bar = (
            alt.Chart(sev_counts)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("severity:N", title="Severity", sort=VALID_SEVERITIES),
                y=alt.Y("count:Q", title="Event Count"),
                color=alt.Color(
                    "severity:N",
                    legend=None,
                    scale=alt.Scale(
                        domain=VALID_SEVERITIES,
                        range=[SEVERITY_COLORS[s] for s in VALID_SEVERITIES],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("severity:N", title="Severity"),
                    alt.Tooltip("count:Q", title="Count"),
                ],
            )
            .properties(height=250)
        )
        st.altair_chart(sev_bar, width="stretch")

    st.subheader("All Events")
    st.dataframe(
        all_df[
            [
                "event_id",
                "timestamp_str",
                "agent",
                "severity",
                "anomaly_type",
                "confidence",
                "entity",
                "evidence_text",
            ]
        ].rename(columns={"timestamp_str": "timestamp", "evidence_text": "evidence"}),
        width="stretch",
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# Tab 4: Predictions
# ---------------------------------------------------------------------------
with tab_predictions:
    st.subheader("Incident Predictions & Root-Cause Ranking")
    for inc in incidents:
        pred = inc.get("prediction") or {}
        label = pred.get("label", "unknown")
        prob = clamp_confidence(pred.get("probability", 0.0))
        pred_text = pred.get("text", "No prediction summary available.")
        sev = inc["max_severity"]

        expander_title = (
            f"{SEVERITY_BADGE_EMOJI[sev]} Incident #{inc['incident_id']} — "
            f"{label} ({prob:.0%}) · {', '.join(inc['agents_involved'])}"
        )
        with st.expander(expander_title, expanded=(inc["cross_system"] or sev in ("high", "critical"))):
            st.markdown(f"**Predicted Label:** `{label}`")
            st.progress(prob, text=f"Probability: {prob:.0%}")
            st.write(pred_text)

            candidates = inc.get("root_cause_candidates") or []
            if candidates:
                rc_df = pd.DataFrame(candidates)[["agent", "entity", "anomaly_type", "score"]]
                rc_df = rc_df.sort_values("score", ascending=False).reset_index(drop=True)
                st.markdown("**Root-Cause Candidates**")
                st.dataframe(rc_df, width="stretch", hide_index=True)

    with st.expander("Evaluate predictions", expanded=False):
        default_inc = next((i for i in incidents if i["cross_system"]), incidents[0])
        c1, c2 = st.columns(2)
        truth_start = c1.text_input("True incident start (ISO)", value=default_inc["start"])
        truth_end = c2.text_input("True incident end (ISO)", value=default_inc["end"])

        if parse_timestamp(truth_start) is None or parse_timestamp(truth_end) is None:
            st.warning("Enter valid ISO-8601 timestamps (e.g. 2026-12-08T09:10:10) to evaluate.")
        else:
            scores = evaluate(incidents, [(truth_start.strip(), truth_end.strip())])
            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", f"{scores['precision']:.2%}")
            m2.metric("Recall", f"{scores['recall']:.2%}")
            m3.metric("F1 Score", f"{scores['f1']:.2%}")

# ---------------------------------------------------------------------------
# Tab 5: Recommendations
# ---------------------------------------------------------------------------
with tab_recommendations:
    st.subheader("Advisor Recommendations")
    if use_llm:
        st.caption("Advisor mode: Local Ollama LLM (with automatic template fallback)")
    else:
        st.caption("Advisor mode: Fast template engine (enable Ollama in sidebar for local LLM)")

    advice_map: dict[int, str] = {}
    for inc in incidents:
        inc_json = json.dumps(inc, sort_keys=True)
        advice_text = get_cached_advice(inc_json, use_llm)
        advice_map[inc["incident_id"]] = advice_text

    export_text = format_recommendations_export(incidents, advice_map)
    st.download_button(
        label="Download all recommendations (.txt)",
        data=export_text,
        file_name="incident_recommendations.txt",
        mime="text/plain",
    )

    for inc in incidents:
        inc_id = inc["incident_id"]
        sev = inc["max_severity"]
        sections = parse_advice_sections(advice_map[inc_id])

        header = (
            f"{SEVERITY_BADGE_EMOJI[sev]} Incident #{inc_id} ({sev.upper()}) · "
            f"{', '.join(inc['agents_involved'])} · {inc['start']} → {inc['end']}"
        )
        with st.expander(header, expanded=(inc["cross_system"] or sev in ("high", "critical"))):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("#### What happened")
                st.write(sections["What happened"] or "—")
                st.markdown("#### Why")
                st.write(sections["Why"] or "—")
            with col_b:
                st.markdown("#### What next")
                st.write(sections["What next"] or "—")
                st.markdown("#### What to do")
                st.write(sections["What to do"] or "—")
