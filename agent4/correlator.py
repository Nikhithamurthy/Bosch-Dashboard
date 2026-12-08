"""Incident correlation, root-cause ranking, prediction, and evaluation."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

VALID_SEVERITIES = ("low", "medium", "high", "critical")
SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}
SEVERITY_WEIGHT = {"low": 0.25, "medium": 0.50, "high": 0.80, "critical": 1.00}


def _parse_iso(ts: Any) -> datetime | None:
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


def _norm_severity(value: Any) -> str:
    """Normalize severity to one of low, medium, high, critical."""
    if isinstance(value, str):
        sev = value.strip().lower()
        if sev in SEVERITY_RANK:
            return sev
    return "low"


def _norm_confidence(value: Any) -> float:
    """Clamp confidence score to [0.0, 1.0]."""
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, conf))


def _norm_evidence(value: Any) -> list[str]:
    """Ensure evidence is a list of strings."""
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _normalize_event(event: dict[str, Any], fallback_idx: int) -> tuple[datetime, dict[str, Any]] | None:
    """Validate and normalize a raw event dict; return (parsed_dt, event) or None."""
    if not isinstance(event, dict):
        return None
    dt = _parse_iso(event.get("timestamp"))
    if dt is None:
        return None

    normalized = {
        "event_id": str(event.get("event_id") or f"evt-{fallback_idx}"),
        "agent": str(event.get("agent") or "unknown").strip().lower(),
        "timestamp": str(event.get("timestamp")),
        "severity": _norm_severity(event.get("severity")),
        "anomaly_type": str(event.get("anomaly_type") or "unknown_anomaly").strip(),
        "confidence": _norm_confidence(event.get("confidence")),
        "entity": str(event.get("entity") or "unknown-entity").strip(),
        "evidence": _norm_evidence(event.get("evidence")),
    }
    return dt, normalized


def _rank_root_causes(
    cluster: list[tuple[datetime, dict[str, Any]]],
    entity_agent_counts: dict[str, set[str]],
) -> list[dict[str, Any]]:
    """Score and rank root-cause candidates within a correlated incident."""
    if not cluster:
        return []

    start_dt = cluster[0][0]
    end_dt = cluster[-1][0]
    span_sec = max((end_dt - start_dt).total_seconds(), 1.0)

    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for dt, ev in cluster:
        key = (ev["agent"], ev["entity"], ev["anomaly_type"])
        earliness = 1.0 - ((dt - start_dt).total_seconds() / span_sec) * 0.35
        sev_w = SEVERITY_WEIGHT[ev["severity"]]
        cross_bonus = 0.15 if len(entity_agent_counts.get(ev["entity"], set())) > 1 else 0.0
        raw_score = min(1.0, (0.45 * sev_w + 0.35 * ev["confidence"] + 0.20 * earliness) + cross_bonus)

        entry = grouped.get(key)
        if entry is None:
            grouped[key] = {
                "agent": ev["agent"],
                "entity": ev["entity"],
                "anomaly_type": ev["anomaly_type"],
                "score": round(raw_score, 3),
                "evidence": list(ev["evidence"]),
            }
        else:
            entry["score"] = round(max(entry["score"], raw_score), 3)
            for line in ev["evidence"]:
                if line not in entry["evidence"]:
                    entry["evidence"].append(line)

    candidates = list(grouped.values())
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates


def _build_prediction(
    agents: list[str],
    max_sev: str,
    cross_system: bool,
    shared_entity: bool,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Predict likely next-stage progression for an incident."""
    top = candidates[0] if candidates else {}
    top_entity = top.get("entity", "affected node")
    top_type = top.get("anomaly_type", "anomaly")
    sev_w = SEVERITY_WEIGHT.get(max_sev, 0.25)

    if cross_system and shared_entity and max_sev in ("high", "critical"):
        label = "cascading_node_outage"
        prob = round(min(0.96, 0.65 + 0.22 * sev_w + 0.03 * len(agents)), 2)
        text = (
            f"High risk of cascading service failure originating from {top_entity} ({top_type}). "
            f"Correlated faults across {', '.join(agents)} indicate workload eviction and "
            "storage/compute unavailability if unmitigated."
        )
    elif cross_system:
        label = "cross_layer_degradation"
        prob = round(min(0.85, 0.48 + 0.22 * sev_w + 0.04 * len(agents)), 2)
        text = (
            f"Multi-layer degradation detected across {', '.join(agents)}. "
            f"Expect elevated RPC latency, job retries, and secondary alarms near {top_entity}."
        )
    elif max_sev in ("high", "critical"):
        label = "localized_service_disruption"
        prob = round(min(0.75, 0.40 + 0.25 * sev_w), 2)
        text = (
            f"Localized high-severity {top_type} on {top_entity} ({agents[0] if agents else 'unknown'}). "
            "May escalate to dependent storage or scheduler services if persistent."
        )
    else:
        label = "transient_isolated_anomaly"
        prob = round(min(0.35, 0.12 + 0.18 * sev_w), 2)
        text = (
            f"Low-impact {top_type} on {top_entity} shows no cross-system propagation; "
            "likely transient noise or self-recovering condition."
        )

    return {"label": label, "probability": prob, "text": text}


def correlate(events: list[dict[str, Any]], window_min: int = 5) -> list[dict[str, Any]]:
    """Group time-ordered anomaly events into incidents and enrich with RCA & predictions."""
    if not events:
        return []

    parsed: list[tuple[datetime, dict[str, Any]]] = []
    for idx, raw_event in enumerate(events, start=1):
        norm = _normalize_event(raw_event, idx)
        if norm is not None:
            parsed.append(norm)

    if not parsed:
        return []

    parsed.sort(key=lambda item: item[0])
    gap_limit = timedelta(minutes=max(1, int(window_min)))

    clusters: list[list[tuple[datetime, dict[str, Any]]]] = [[parsed[0]]]
    for dt, ev in parsed[1:]:
        prev_dt = clusters[-1][-1][0]
        if dt - prev_dt <= gap_limit:
            clusters[-1].append((dt, ev))
        else:
            clusters.append([(dt, ev)])

    incidents: list[dict[str, Any]] = []
    for inc_id, cluster in enumerate(clusters, start=1):
        ev_list = [ev for _, ev in cluster]
        agents = sorted({ev["agent"] for ev in ev_list})
        max_sev = max((ev["severity"] for ev in ev_list), key=lambda s: SEVERITY_RANK[s])

        entity_agents: dict[str, set[str]] = defaultdict(set)
        entity_counts: dict[str, int] = defaultdict(int)
        for ev in ev_list:
            entity_agents[ev["entity"]].add(ev["agent"])
            entity_counts[ev["entity"]] += 1

        cross_system = len(agents) > 1
        shared_entity = any(len(ags) > 1 or entity_counts[ent] > 1 for ent, ags in entity_agents.items())

        candidates = _rank_root_causes(cluster, entity_agents)
        prediction = _build_prediction(agents, max_sev, cross_system, shared_entity, candidates)

        incidents.append(
            {
                "incident_id": inc_id,
                "start": ev_list[0]["timestamp"],
                "end": ev_list[-1]["timestamp"],
                "agents_involved": agents,
                "num_events": len(ev_list),
                "max_severity": max_sev,
                "cross_system": cross_system,
                "shared_entity": shared_entity,
                "root_cause_candidates": candidates,
                "prediction": prediction,
                "events": ev_list,
            }
        )

    return incidents


def evaluate(incidents: list[dict[str, Any]], truth: list[tuple[str, str]]) -> dict[str, float]:
    """Compute precision, recall, and F1 by greedy 1-to-1 time-interval overlap."""
    pred_intervals: list[tuple[datetime, datetime]] = []
    for inc in incidents or []:
        s = _parse_iso(inc.get("start"))
        e = _parse_iso(inc.get("end"))
        if s is not None and e is not None:
            pred_intervals.append((min(s, e), max(s, e)))

    truth_intervals: list[tuple[datetime, datetime]] = []
    for pair in truth or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        s = _parse_iso(pair[0])
        e = _parse_iso(pair[1])
        if s is not None and e is not None:
            truth_intervals.append((min(s, e), max(s, e)))

    if not pred_intervals or not truth_intervals:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    matched_truth: set[int] = set()
    tp = 0
    for p_start, p_end in pred_intervals:
        for t_idx, (t_start, t_end) in enumerate(truth_intervals):
            if t_idx in matched_truth:
                continue
            if p_start <= t_end and t_start <= p_end:
                matched_truth.add(t_idx)
                tp += 1
                break

    precision = tp / len(pred_intervals)
    recall = tp / len(truth_intervals)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
