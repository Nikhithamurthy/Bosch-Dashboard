"""Incident explanation and remediation advisor (Ollama + template fallback)."""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any

OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
_OLLAMA_UNAVAILABLE_UNTIL = 0.0

REMEDIATION_PLAYBOOK = {
    "hardware_failure": "Cordon and drain the affected node, inspect SMART/ECC/IPMI hardware counters, and schedule hardware replacement or reboot after workload evacuation.",
    "disk_io_error": "Check SMART health and filesystem mount status on the host, trigger HDFS/Cinder block replication checks, and isolate failing drives.",
    "memory_ecc_error": "Run memory diagnostics (edac-util / IPMI SEL), migrate running VMs/containers off the node, and schedule DIMM replacement.",
    "network_flap": "Inspect NIC link flaps, switch port CRC errors, and OpenStack Neutron OVS bridges; fail over traffic to redundant links.",
    "rpc_timeout": "Verify network reachability and thread-pool saturation across DataNode/NameNode/Nova RPC endpoints; increase queue limits or restart stalled daemons.",
    "datanode_unreachable": "Confirm HDFS DataNode process health and heartbeat connectivity to the NameNode; allow under-replicated blocks to re-replicate.",
    "vm_migration_failure": "Check libvirt/nova-compute logs and shared storage locks on source/destination hosts before retrying live migration.",
    "volume_io_stall": "Inspect Cinder storage backend latency and multipath I/O paths; evacuate affected instances if storage stalls persist.",
    "thermal_throttling": "Verify chassis fans, BMC thermal sensors, and rack cooling airflow; shed non-critical compute load until temperatures normalize.",
}


def template_advice(incident: dict[str, Any]) -> str:
    """Return a deterministic 4-part incident explanation without requiring an LLM."""
    inc_id = incident.get("incident_id", "?")
    start = incident.get("start", "unknown")
    end = incident.get("end", "unknown")
    agents = incident.get("agents_involved") or ["unknown"]
    num_events = incident.get("num_events", 0)
    max_sev = incident.get("max_severity", "low")
    cross_system = bool(incident.get("cross_system"))
    shared_entity = bool(incident.get("shared_entity"))
    candidates = incident.get("root_cause_candidates") or []
    prediction = incident.get("prediction") or {}

    top = candidates[0] if candidates else {}
    top_agent = top.get("agent", agents[0])
    top_entity = top.get("entity", "unknown-entity")
    top_type = top.get("anomaly_type", "unknown_anomaly")
    top_score = top.get("score", 0.0)
    top_evidence = top.get("evidence") or []
    evidence_snippet = top_evidence[0] if top_evidence else "No log evidence recorded."

    scope = "cross-system cascading" if cross_system else "single-system"
    what_happened = (
        f"Incident #{inc_id} ({max_sev.upper()}) captured {num_events} {scope} anomaly event(s) "
        f"between {start} and {end} across {', '.join(agents)}. "
        f"Primary impact centered on {top_entity}."
    )

    if shared_entity and cross_system:
        why = (
            f"Events across {', '.join(agents)} converged on shared entity {top_entity}. "
            f"The highest-ranked root cause is {top_type} detected by {top_agent} "
            f"(score {top_score:.2f}), supported by: \"{evidence_snippet}\"."
        )
    else:
        why = (
            f"Root-cause analysis points to {top_type} on {top_entity} reported by {top_agent} "
            f"(score {top_score:.2f}). Key evidence: \"{evidence_snippet}\"."
        )

    pred_label = prediction.get("label", "unknown")
    pred_prob = float(prediction.get("probability", 0.0))
    pred_text = prediction.get("text", "Monitor system metrics for follow-on anomalies.")
    what_next = f"[{pred_label} · {pred_prob:.0%} probability] {pred_text}"

    action = REMEDIATION_PLAYBOOK.get(
        top_type.lower(),
        f"Inspect {top_agent} logs on {top_entity}, verify dependent services, and isolate the host if errors recur.",
    )
    if max_sev in ("high", "critical") or cross_system:
        what_do = (
            f"1) Triage {top_entity} immediately. {action} "
            f"2) Verify health across {', '.join(agents)} before clearing the alert."
        )
    else:
        what_do = (
            f"Monitor {top_entity} during the next collection window. "
            f"No immediate intervention required unless severity escalates. ({action})"
        )

    return (
        f"What happened:\n{what_happened}\n\n"
        f"Why:\n{why}\n\n"
        f"What next:\n{what_next}\n\n"
        f"What to do:\n{what_do}"
    )


def _pick_ollama_model(timeout: float = 0.5) -> str | None:
    """Return the first locally available Ollama model name, or None if unreachable."""
    global _OLLAMA_UNAVAILABLE_UNTIL
    now = time.monotonic()
    if now < _OLLAMA_UNAVAILABLE_UNTIL:
        return None

    try:
        with socket.create_connection((OLLAMA_HOST, OLLAMA_PORT), timeout=0.2):
            pass
        req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models") or []
        if not models:
            _OLLAMA_UNAVAILABLE_UNTIL = now + 5.0
            return None
        return models[0].get("name")
    except Exception:
        _OLLAMA_UNAVAILABLE_UNTIL = now + 5.0
        return None


def advise(incident: dict[str, Any]) -> str:
    """Generate incident advice via local Ollama LLM, falling back to template_advice."""
    try:
        model = _pick_ollama_model(timeout=0.5)
        if not model:
            return template_advice(incident)

        compact_incident = {
            "incident_id": incident.get("incident_id"),
            "start": incident.get("start"),
            "end": incident.get("end"),
            "agents_involved": incident.get("agents_involved"),
            "num_events": incident.get("num_events"),
            "max_severity": incident.get("max_severity"),
            "cross_system": incident.get("cross_system"),
            "shared_entity": incident.get("shared_entity"),
            "root_cause_candidates": (incident.get("root_cause_candidates") or [])[:3],
            "prediction": incident.get("prediction"),
        }
        prompt = (
            "You are an SRE incident advisor. Given this correlated log-anomaly incident JSON, "
            "respond concisely using EXACTLY these four section headers on their own lines:\n"
            "What happened:\nWhy:\nWhat next:\nWhat to do:\n\n"
            f"Incident:\n{json.dumps(compact_incident, indent=2)}"
        )
        payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = (body.get("response") or "").strip()
        if all(h in text for h in ("What happened:", "Why:", "What next:", "What to do:")):
            return text
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError):
        pass
    except Exception:
        pass

    return template_advice(incident)
