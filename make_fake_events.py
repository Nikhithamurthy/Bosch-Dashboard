"""Generate realistic demo anomaly events for the Unified Dashboard."""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


def _iso(base: datetime, minutes: int, seconds: int = 0) -> str:
    return (base + timedelta(minutes=minutes, seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")


def build_demo_events(seed: int | None = 42) -> list[dict[str, Any]]:
    """Build 32 realistic events across hdfs, bgl, and openstack with 3 cascading incidents."""
    rng = random.Random(seed)
    base = datetime(2026, 12, 8, 8, 15, 0)

    def jitter_conf(val: float) -> float:
        return round(max(0.15, min(0.99, val + rng.uniform(-0.03, 0.03))), 2)

    raw_specs: list[tuple[int, int, str, str, str, float, str, list[str]]] = [
        # Early isolated low-severity noise
        (0, 12, "hdfs", "low", "block_checksum_warning", 0.34, "node-R03", [
            "WARN dfs.DataNode: Minor checksum retry on blk_1048291032 from 10.12.3.14",
            "INFO dfs.DataNode: Checksum verified on second read pass",
        ]),
        (24, 40, "openstack", "low", "metadata_cache_miss", 0.28, "node-R19", [
            "WARNING nova.api.metadata: Cache miss for instance-0004a21c, fell back to DB",
        ]),
        (46, 5, "bgl", "low", "fan_rpm_drift", 0.31, "node-R05", [
            "BGL-ENV: Chassis fan-2 RPM 3820 briefly below nominal 4000 threshold",
        ]),

        # Cascading Incident 1 (t+55m .. t+60m): Hardware/ECC -> HDFS block loss -> OpenStack VM migration failure on node-R12
        (55, 10, "bgl", "high", "memory_ecc_error", jitter_conf(0.88), "node-R12", [
            "RAS KERNEL FATAL: Uncorrectable ECC memory error on DIMM_B2 slot 3 (node-R12)",
            "BGL-HW: Machine check exception raised on core 14, rank 1",
        ]),
        (56, 22, "bgl", "critical", "hardware_failure", jitter_conf(0.95), "node-R12", [
            "RAS KERNEL FATAL: PCIe bus error & NVMe controller reset on node-R12",
            "BGL-MMCS: Node card R12-M0-N04 entered degraded hardware state",
        ]),
        (57, 5, "hdfs", "high", "disk_io_error", jitter_conf(0.86), "node-R12", [
            "ERROR dfs.DataNode: IOException in BlockReceiver for blk_883920144 on /data/dn2",
            "WARN dfs.DataNode: Volume /data/dn2 on node-R12 marked failed after 3 I/O errors",
        ]),
        (57, 48, "hdfs", "critical", "datanode_unreachable", jitter_conf(0.93), "node-R12", [
            "WARN dfs.FSNamesystem: Heartbeat lost for DataNode node-R12:9866 (last seen 42s ago)",
            "ERROR dfs.BlockManager: 142 under-replicated blocks queued for emergency replication",
        ]),
        (58, 30, "openstack", "high", "vm_migration_failure", jitter_conf(0.85), "node-R12", [
            "ERROR nova.compute.manager: Live migration failed for instance-0009f31a on node-R12",
            "ERROR oslo.messaging: Timed out waiting for nova-compute reply from node-R12",
        ]),
        (59, 45, "openstack", "critical", "compute_host_down", jitter_conf(0.92), "node-R12", [
            "CRITICAL nova.scheduler: Host node-R12 marked down; 6 tenant VMs in ERROR state",
            "ERROR neutron.agent: L2 OVS agent heartbeat timeout on host node-R12",
        ]),
        (60, 20, "hdfs", "medium", "replication_backlog", jitter_conf(0.74), "node-R14", [
            "WARN dfs.BlockManager: Replication queue spike on rack-12 peer node-R14",
        ]),

        # Mid-morning isolated noise
        (88, 15, "bgl", "low", "clock_skew_notice", 0.25, "node-R21", [
            "BGL-NTP: Minor clock offset +14ms corrected on node-R21",
        ]),
        (112, 33, "hdfs", "low", "slow_client_ack", 0.38, "node-R08", [
            "INFO dfs.DataNode: Slow BlockReceiver write packet 410ms from client 10.12.8.44",
        ]),

        # Cascading Incident 2 (t+135m .. t+141m): Network flap on node-R07 across OpenStack -> HDFS -> BGL
        (135, 8, "openstack", "medium", "network_flap", jitter_conf(0.76), "node-R07", [
            "WARNING neutron.plugins.ml2: Port tap8c31a2f0 link down/up flap on node-R07",
            "WARN kernel: igb 0000:04:00.0 eth0: NIC Link is Down on node-R07",
        ]),
        (136, 19, "openstack", "high", "rpc_timeout", jitter_conf(0.84), "node-R07", [
            "ERROR neutron.agent.rpc: RabbitMQ heartbeat missed from node-R07 (3200ms)",
            "ERROR nova.virt.libvirt: Metadata socket timeout on compute host node-R07",
        ]),
        (137, 42, "hdfs", "high", "rpc_timeout", jitter_conf(0.82), "node-R07", [
            "WARN ipc.Client: Failed to connect to server node-R07/10.12.7.12:9866: SocketTimeoutException",
            "ERROR dfs.DFSClient: Slow waitForAckedSeqno took 6214ms in pipeline via node-R07",
        ]),
        (138, 55, "bgl", "high", "link_packet_drop", jitter_conf(0.87), "node-R07", [
            "RAS LINKCARD ERROR: Torus link CRC error burst on node-R07 (1,482 dropped frames)",
            "BGL-MPI: Collective Allreduce stalled >5s waiting on rank 19 (node-R07)",
        ]),
        (140, 12, "bgl", "medium", "job_checkpoint_delay", jitter_conf(0.68), "node-R07", [
            "WARN bgl.scheduler: Job #4419 checkpoint flush delayed due to interconnect retries on node-R07",
        ]),
        (141, 5, "hdfs", "medium", "pipeline_recovery", jitter_conf(0.71), "node-R07", [
            "INFO dfs.DFSClient: Pipeline recovery succeeded after excluding node-R07",
        ]),

        # Isolated noise between incidents 2 and 3
        (168, 50, "openstack", "low", "token_validation_retry", 0.29, "node-R15", [
            "WARNING keystonemiddleware.auth_token: Transient 503 retrying token verify on node-R15",
        ]),
        (192, 18, "hdfs", "medium", "gc_pause_warning", 0.54, "node-R02", [
            "WARN jvm.JvmPauseMonitor: Detected pause in JVM or host machine (~1.8s) on node-R02",
        ]),

        # Cascading Incident 3 (t+210m .. t+216m): Thermal / Storage stall back on node-R12 across BGL -> OpenStack -> HDFS
        (210, 4, "bgl", "high", "thermal_throttling", jitter_conf(0.83), "node-R12", [
            "BGL-THERMAL WARNING: CPU package 0 temp 91C on node-R12; clock throttled to 1.2GHz",
            "RAS KERNEL WARNING: Power supply unit PSU-2 voltage sag detected in rack R12",
        ]),
        (211, 25, "bgl", "critical", "hardware_failure", jitter_conf(0.91), "node-R12", [
            "RAS KERNEL FATAL: Thermal trip threshold exceeded on node-R12 backplane sensor",
        ]),
        (212, 40, "openstack", "high", "volume_io_stall", jitter_conf(0.86), "node-R12", [
            "ERROR cinder.volume.drivers: iSCSI target latency >12s for volume vol-7721a on node-R12",
            "ERROR nova.compute: Instance-0009f440 root filesystem mounted read-only on node-R12",
        ]),
        (213, 52, "hdfs", "high", "corrupt_block_detected", jitter_conf(0.88), "node-R12", [
            "ERROR dfs.NameNode: Corrupt replica reported for blk_991042811 on node-R12",
            "WARN dfs.LeaseManager: Lease recovery triggered for /user/etl/part-0018.parquet",
        ]),
        (215, 10, "openstack", "medium", "scheduler_eviction", jitter_conf(0.73), "node-R12", [
            "WARNING nova.scheduler: Evacuating remaining instances from degraded host node-R12",
        ]),
        (216, 2, "hdfs", "medium", "block_re_replication", jitter_conf(0.69), "node-R11", [
            "INFO dfs.BlockManager: Scheduled 38 replacement replicas to peer node-R11",
        ]),

        # Late afternoon isolated low-severity noise
        (245, 14, "bgl", "low", "ecc_corrected_single_bit", 0.33, "node-R04", [
            "BGL-ECC: Single-bit corrected ECC event on node-R04 (within normal threshold)",
        ]),
        (272, 29, "openstack", "low", "dhcp_lease_renewal_lag", 0.27, "node-R18", [
            "WARNING neutron.dhcp: dnsmasq reload took 1.4s on network net-prod-02 (node-R18)",
        ]),
        (298, 41, "hdfs", "low", "balancer_bandwidth_cap", 0.22, "node-R09", [
            "INFO dfs.Balancer: Bandwidth throttle engaged on node-R09 during off-peak rebalance",
        ]),
        (324, 17, "bgl", "low", "sensor_poll_jitter", 0.24, "node-R16", [
            "BGL-IPMI: Delayed sensor poll response (620ms) from BMC on node-R16",
        ]),
        (350, 55, "openstack", "low", "api_rate_limit_notice", 0.30, "node-R20", [
            "INFO nova.api: Soft rate-limit triggered for telemetry poller on node-R20",
        ]),
        (378, 8, "hdfs", "low", "editlog_sync_lag", 0.36, "node-R01", [
            "WARN dfs.FSEditLog: Sync to journal node-R01 took 310ms",
        ]),
    ]

    events: list[dict[str, Any]] = []
    for idx, (mins, secs, agent, sev, atype, conf, entity, evidence) in enumerate(raw_specs, start=1):
        events.append(
            {
                "event_id": str(idx),
                "agent": agent,
                "timestamp": _iso(base, mins, secs),
                "severity": sev,
                "anomaly_type": atype,
                "confidence": conf,
                "entity": entity,
                "evidence": evidence,
            }
        )
    return events


def generate_demo_events(output_path: str | Path = "events.json", seed: int | None = 42) -> list[dict[str, Any]]:
    """Write demo events to output_path and return the generated list."""
    events = build_demo_events(seed=seed)
    target = Path(output_path)
    target.write_text(json.dumps(events, indent=2), encoding="utf-8")
    return events


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent / "events.json"
    generated = generate_demo_events(out_file)
    agents = sorted({e["agent"] for e in generated})
    print(f"Wrote {len(generated)} demo events across {agents} to {out_file}")
