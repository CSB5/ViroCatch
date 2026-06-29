from __future__ import annotations

import csv
import gzip
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Iterator

import numpy as np

from .ani_fast_benchmark import _save_fast_paper_figure
from .simreaduntil_ads_live_proxy import _base_case_config, _sample_chunks, live_proxy_cases, percentile, validate_live_proxy_cases
from .simreaduntil_virocatch import (
    ACTION_LOG_FIELDS,
    ACTION_RESULT_FIELDS,
    ViroCatchChunkDecider,
    ViroCatchDecision,
    _chunk_tensor_row,
    _decision_log_row,
    _ensure_simreaduntil_importable,
    _existing_plain_or_gzip,
    _gzip_file,
    _load_minimap2_config_with_tool_overrides,
    _read_json_path,
    _read_tsv_path,
    _source_from_read_id,
    _write_channel_status,
    classifier_mode,
    plot_simreaduntil_virocatch_outputs,
    simreaduntil_paths,
    split_control_ads_channels,
    virtual_mixed_read_records,
)
from .utils import ensure_dir, get_git_commit, load_config


EVENT_FIELDS = [
    "run_kind",
    "gpu_profile",
    "read_id",
    "channel",
    "source",
    "arrival_wall_seconds",
    "batch_start_wall_seconds",
    "decision_submit_wall_seconds",
    "decision_latency_ms",
    "estimated_additional_bases",
    "queue_depth_at_arrival",
    "batch_size",
    "mapping_ms",
    "cnn_ms",
    "decision_ms",
    "action_submit_ms",
    "decision_stage",
    "final_decision",
    "action",
]

QUEUE_FIELDS = ["wall_seconds", "queue_depth", "received_chunks", "submitted_decisions", "dropped_chunks"]

CONTROLLER_CAPACITY_FIELDS = [
    "run_kind",
    "gpu_profile",
    "profile_label",
    "result_type",
    "measured_gpu_name",
    "case_label",
    "target_load_rps",
    "target_decisions",
    "offered_chunks",
    "offered_fraction",
    "processed_decisions",
    "processed_fraction",
    "achieved_arrival_rps",
    "achieved_decision_rps",
    "replicate",
    "duration_seconds",
    "dropped_chunks",
    "p99_decision_latency_ms",
    "p99_additional_bases",
    "max_queue_depth",
    "net_queue_growth",
    "queue_slope_reads_per_second",
    "minimap2_decisions",
    "cnn_fallback_decisions",
    "cnn_fallback_fraction",
    "mapping_ms_total",
    "cnn_ms_total",
    "decision_ms_total",
    "peak_gpu_memory_gb",
    "cuda_oom",
    "arrival_rate_pass",
    "processing_rate_pass",
    "p99_latency_pass",
    "queue_pass",
    "drop_pass",
    "additional_bases_pass",
    "memory_pass",
    "capacity_pass",
    "run_root",
]

CAPACITY_FIELDS = [
    "run_kind",
    "gpu_profile",
    "profile_label",
    "result_type",
    "measured_gpu_name",
    "case_label",
    "load_rps",
    "acceleration_factor",
    "replicate",
    "duration_seconds",
    "received_chunks",
    "submitted_decisions",
    "dropped_chunks",
    "action_results",
    "successful_actions",
    "action_success_fraction",
    "p99_decision_latency_ms",
    "p99_additional_bases",
    "max_queue_depth",
    "net_queue_growth",
    "queue_slope_reads_per_second",
    "mapping_ms_total",
    "cnn_ms_total",
    "decision_ms_total",
    "action_submit_ms_total",
    "peak_gpu_memory_gb",
    "cuda_oom",
    "simulator_keepup_warnings",
    "p99_latency_pass",
    "queue_pass",
    "drop_pass",
    "action_pass",
    "additional_bases_pass",
    "memory_pass",
    "capacity_pass",
    "run_root",
]

ACTION_AUDIT_FIELDS = [
    "run_kind",
    "action_processing_mode",
    "gpu_profile",
    "profile_label",
    "result_type",
    "measured_gpu_name",
    "case_label",
    "load_rps",
    "replicate",
    "total_actions",
    "successful_actions",
    "already_ineligible_at_submit",
    "eligible_at_submit_but_missed",
    "unknown_actions",
    "raw_action_success_fraction",
    "eligible_action_count",
    "eligible_action_success_fraction",
    "action_pass",
    "unknown_pass",
    "audit_pass",
    "run_root",
]

ACTION_AUDIT_DETAIL_FIELDS = [
    "run_kind",
    "action_processing_mode",
    "gpu_profile",
    "case_label",
    "read_id",
    "channel",
    "action_type",
    "submit_time",
    "action_result_time",
    "read_end_time",
    "success",
    "outcome",
    "run_root",
]

BIOLOGICAL_FIELDS = [
    "gpu_profile",
    "case_label",
    "ani_bin",
    "spike_accession",
    "realtime_aef_auc",
    "synchronous_aef_auc",
    "aef_auc_ratio",
    "realtime_spike_coverage",
    "synchronous_spike_coverage",
    "coverage_ratio",
    "run_root",
    "synchronous_run_root",
]

READINESS_FIELDS = [
    "gpu_profile",
    "profile_label",
    "result_type",
    "required_load_rps",
    "required_replicates",
    "completed_required_replicates",
    "capacity_pass",
    "action_audit_runs",
    "action_audit_pass",
    "min_eligible_action_success_fraction",
    "max_unknown_actions",
    "worst_p99_decision_latency_ms",
    "worst_net_queue_growth",
    "worst_queue_slope_reads_per_second",
    "min_action_success_fraction",
    "worst_p99_additional_bases",
    "max_peak_gpu_memory_gb",
    "headroom_1400_pass",
    "biological_cases",
    "median_aef_auc_ratio",
    "aef_auc_ratio_bootstrap_lower_ci",
    "median_coverage_ratio",
    "biological_pass",
    "live_ready",
    "interpretation",
]

UPSTREAM_BUDGET_FIELDS = [
    "gpu_profile",
    "profile_label",
    "result_type",
    "measured_gpu_name",
    "required_load_rps",
    "latency_source",
    "virocatch_p99_ms",
    "chunk_cadence_label",
    "chunk_cadence_ms",
    "safety_margin_fraction",
    "safety_margin_ms",
    "max_upstream_budget_ms",
    "assumed_upstream_ms",
    "projected_total_pipeline_ms",
    "projected_remaining_margin_ms",
    "scenario_pass",
]


def _log(message: str, *, verbose: bool = True) -> None:
    if verbose:
        print(f"[virocatch-realtime] {message}", flush=True)


def realtime_root(config: dict[str, Any]) -> Path:
    return Path(config["outputs"]["root"])


def gpu_profiles(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profiles = dict(config.get("gpu_profiles", {}) or {})
    if not profiles:
        raise RuntimeError("Realtime-readiness config has no gpu_profiles.")
    return profiles


def expand_profile_selector(config: dict[str, Any], selector: str) -> list[str]:
    profiles = gpu_profiles(config)
    if selector in profiles:
        return [selector]
    groups = dict(config.get("profile_groups", {}) or {})
    if selector not in groups:
        raise RuntimeError(f"Unknown GPU profile or profile group: {selector}")
    selected = list(groups[selector] or [])
    missing = [name for name in selected if name not in profiles]
    if missing:
        raise RuntimeError(f"Profile group {selector} contains unknown profiles: {', '.join(missing)}")
    return selected


def readiness_flags(summary: dict[str, Any], controller_cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "p99_latency_pass": int(float(summary["p99_decision_latency_ms"]) <= float(controller_cfg["p99_latency_threshold_ms"])),
        "queue_pass": int(
            int(summary["net_queue_growth"]) <= int(controller_cfg["max_queue_growth_reads"])
            and float(summary["queue_slope_reads_per_second"])
            <= float(controller_cfg.get("max_queue_slope_reads_per_second", 0.01))
        ),
        "drop_pass": int(int(summary["dropped_chunks"]) == 0),
        "action_pass": int(float(summary["action_success_fraction"]) >= float(controller_cfg["min_action_success_fraction"])),
        "additional_bases_pass": int(float(summary["p99_additional_bases"]) <= float(controller_cfg["max_p99_additional_bases"])),
        "memory_pass": int(int(summary["cuda_oom"]) == 0),
    }


def controller_capacity_flags(summary: dict[str, Any], controller_cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "arrival_rate_pass": int(float(summary["offered_fraction"]) >= float(controller_cfg.get("min_rate_fraction", 0.99))),
        "processing_rate_pass": int(
            float(summary["processed_fraction"]) >= float(controller_cfg.get("min_rate_fraction", 0.99))
        ),
        "p99_latency_pass": int(
            float(summary["p99_decision_latency_ms"]) <= float(controller_cfg["p99_latency_threshold_ms"])
        ),
        "queue_pass": int(
            int(summary["net_queue_growth"]) <= int(controller_cfg["max_queue_growth_reads"])
            and float(summary["queue_slope_reads_per_second"])
            <= float(controller_cfg.get("max_queue_slope_reads_per_second", 0.01))
        ),
        "drop_pass": int(int(summary["dropped_chunks"]) == 0),
        "additional_bases_pass": int(
            float(summary["p99_additional_bases"]) <= float(controller_cfg["max_p99_additional_bases"])
        ),
        "memory_pass": int(int(summary["cuda_oom"]) == 0),
    }


def exact_rate_due_count(load_rps: float, elapsed_seconds: float, duration_seconds: float) -> int:
    bounded = min(max(0.0, float(elapsed_seconds)), max(0.0, float(duration_seconds)))
    return min(int(round(float(load_rps) * float(duration_seconds))), int(math.floor(float(load_rps) * bounded)))


def classify_action_outcome(success: bool, submit_time: float | None, read_end_time: float | None) -> str:
    if success:
        return "successful"
    if submit_time is None or read_end_time is None or not math.isfinite(submit_time) or not math.isfinite(read_end_time):
        return "unknown"
    if submit_time >= read_end_time:
        return "already_ineligible_at_submit"
    return "eligible_at_submit_but_missed"


def action_audit_flags(summary: dict[str, Any], controller_cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "action_pass": int(
            float(summary["eligible_action_success_fraction"]) >= float(controller_cfg["min_action_success_fraction"])
        ),
        "unknown_pass": int(int(summary["unknown_actions"]) == 0),
    }


class PersistentViroCatchChunkDecider(ViroCatchChunkDecider):
    """ViroCatch controller with a persistent in-memory minimap2 index."""

    def __init__(
        self,
        sim_config: dict[str, Any],
        minimap2_config: dict[str, Any],
        ml_config: dict[str, Any],
        checkpoint: Path,
        *,
        verbose: bool,
    ) -> None:
        super().__init__(sim_config, minimap2_config, ml_config, checkpoint, verbose=verbose)
        try:
            import mappy
        except ImportError as exc:
            raise RuntimeError(
                "Persistent ViroCatch requires mappy. Install it in genomic-transformer "
                "(for example: python -m pip install mappy)."
            ) from exc
        self.mappy = mappy
        self.mapper = mappy.Aligner(str(self.index_path), preset=self.preset, best_n=5)
        if not self.mapper:
            raise RuntimeError(f"mappy could not load minimap2 index: {self.index_path}")

    def decide(self, chunks: list[tuple[int, str, str, str, int]]) -> list[ViroCatchDecision]:
        decisions, _timings = self.decide_with_timings(chunks)
        return decisions

    def decide_with_timings(
        self, chunks: list[tuple[int, str, str, str, int]]
    ) -> tuple[list[ViroCatchDecision], dict[str, float]]:
        if not chunks:
            return [], {"mapping_ms": 0.0, "cnn_ms": 0.0, "decision_ms": 0.0}
        total_start = time.perf_counter()
        mapping_start = time.perf_counter()
        alignments: dict[str, dict[str, Any]] = {}
        for _channel, read_id, sequence, _quality, _estimated in chunks:
            best: dict[str, Any] | None = None
            query = str(sequence)[: self.chunk_bases].upper()
            for hit in self.mapper.map(query):
                block_len = max(1, int(getattr(hit, "blen", 0) or 0))
                matches = int(getattr(hit, "mlen", 0) or 0)
                aligned = max(0, int(getattr(hit, "q_en", 0) or 0) - int(getattr(hit, "q_st", 0) or 0))
                score = (matches / block_len) * (aligned / max(1, len(query)))
                row = {"mapq": int(getattr(hit, "mapq", 0) or 0), "score": score}
                if best is None or float(row["score"]) > float(best["score"]):
                    best = row
            if best is not None:
                alignments[read_id] = best
        mapping_ms = (time.perf_counter() - mapping_start) * 1000.0

        cnn_rows: list[dict[str, Any]] = []
        base: dict[str, ViroCatchDecision] = {}
        for channel, read_id, sequence, _quality, _estimated in chunks:
            aln = alignments.get(read_id, {})
            mapped = int(bool(aln))
            mapq = int(aln.get("mapq", 0) or 0)
            mm_decision = int(mapped and mapq >= self.mapq)
            source, source_accession = _source_from_read_id(read_id)
            decision = ViroCatchDecision(
                classifier_mode="virocatch",
                channel=int(channel),
                read_id=read_id,
                chunk_bases=len(str(sequence)[: self.chunk_bases]),
                source=source,
                source_accession=source_accession,
                decision_stage="minimap2" if mm_decision else "cnn",
                minimap2_mapped=mapped,
                minimap2_mapq=mapq,
                minimap2_decision=mm_decision,
                cnn_probability="",
                cnn_threshold="",
                cnn_decision="",
                final_decision=mm_decision,
            )
            base[read_id] = decision
            if not mm_decision:
                cnn_rows.append(_chunk_tensor_row(read_id, str(sequence)[: self.chunk_bases], self.chunk_bases, source, source_accession))
        cnn_start = time.perf_counter()
        for read_id, probability, threshold, cnn_decision in self._predict_cnn(cnn_rows):
            decision = base[read_id]
            decision.cnn_probability = f"{probability:.8f}"
            decision.cnn_threshold = f"{threshold:.8f}"
            decision.cnn_decision = str(cnn_decision)
            decision.final_decision = int(cnn_decision)
        cnn_ms = (time.perf_counter() - cnn_start) * 1000.0
        decisions = [base[read_id] for _channel, read_id, _sequence, _quality, _estimated in chunks]
        return decisions, {
            "mapping_ms": mapping_ms,
            "cnn_ms": cnn_ms,
            "decision_ms": (time.perf_counter() - total_start) * 1000.0,
        }


def _profile(config: dict[str, Any], name: str) -> dict[str, Any]:
    profiles = gpu_profiles(config)
    if name not in profiles:
        raise RuntimeError(f"Unknown GPU profile: {name}")
    return {"name": name, **profiles[name]}


def _case_config(
    config: dict[str, Any], case: dict[str, Any], output_root: Path, device: str | None
) -> dict[str, Any]:
    run = _base_case_config(config, case, output_root=output_root, device=device or config["controller"].get("device"))
    run.setdefault("storage", {}).update(dict(config.get("storage", {}) or {}))
    run.setdefault("simreaduntil", {})["channels"] = int(config["simreaduntil"]["total_channels"])
    run["simreaduntil"]["chunk_bases"] = int(config["controller"]["chunk_bases"])
    run["simreaduntil"]["bp_per_second"] = float(config["simreaduntil"]["bp_per_second"])
    return run


def indexed_cuda_device_name(device_name: str | None, current_index: int = 0) -> str:
    name = str(device_name or "cuda")
    if name == "cuda":
        return f"cuda:{int(current_index)}"
    return name


def _apply_memory_limit(run_config: dict[str, Any], profile: dict[str, Any]) -> None:
    limit = profile.get("memory_limit_gb")
    if limit in {None, "", 0, 0.0}:
        return
    from .ml_models import require_torch

    torch = require_torch()
    device = torch.device(run_config.get("virocatch", {}).get("device") or "cuda")
    if device.type != "cuda":
        return
    if device.index is None:
        device = torch.device(indexed_cuda_device_name(str(device), torch.cuda.current_device()))
    torch.cuda.empty_cache()
    total = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
    fraction = min(1.0, float(limit) / max(total, 1e-9))
    torch.cuda.set_per_process_memory_fraction(fraction, device=device)


def _peak_memory_gb(decider: PersistentViroCatchChunkDecider) -> float:
    if decider.torch is None or decider.device is None or decider.device.type != "cuda":
        return 0.0
    decider.torch.cuda.synchronize(decider.device)
    return float(decider.torch.cuda.max_memory_allocated(decider.device)) / (1024.0**3)


def _contention_worker(
    stop_event: Any,
    device_name: str,
    target_utilization: float,
    reservation_gb: float,
    matrix_size: int,
) -> None:
    import torch

    device = torch.device(indexed_cuda_device_name(device_name, torch.cuda.current_device()))
    torch.cuda.set_device(device)
    reservations = []
    remaining = int(max(0.0, reservation_gb) * (1024**3))
    chunk_bytes = 256 * 1024 * 1024
    while remaining > 0:
        size = min(chunk_bytes, remaining)
        reservations.append(torch.empty(size, dtype=torch.uint8, device=device))
        remaining -= size
    a = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float16)
    b = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float16)
    period = 0.1
    busy_target = period * max(0.0, min(1.0, target_utilization))
    while not stop_event.is_set():
        start = time.perf_counter()
        while time.perf_counter() - start < busy_target and not stop_event.is_set():
            torch.mm(a, b)
            torch.cuda.synchronize(device)
        sleep_for = period - (time.perf_counter() - start)
        if sleep_for > 0:
            time.sleep(sleep_for)
    del reservations, a, b


def next_calibration_duty(
    current: float,
    measured_percent: float,
    target_percent: float,
    lower_duty: float | None,
    upper_duty: float | None,
) -> float:
    if lower_duty is not None and upper_duty is not None:
        return (float(lower_duty) + float(upper_duty)) / 2.0
    if measured_percent <= 0:
        return min(0.99, max(0.05, float(current) + 0.20))
    return min(0.99, max(0.05, float(current) * float(target_percent) / float(measured_percent)))


def _calibrated_worker_duty(config: dict[str, Any], profile: dict[str, Any]) -> float:
    target = float(profile.get("target_gpu_utilization_percent", 0) or 0) / 100.0
    if not bool(profile.get("require_calibration", False)):
        return target
    path = _calibration_path(config, profile)
    if not path.exists():
        return target
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload.get("calibrated_worker_duty_fraction", target) or target)


def _calibration_path(config: dict[str, Any], profile: dict[str, Any]) -> Path:
    calibration_profile = str(profile.get("calibration_profile", profile["name"]))
    return realtime_root(config) / "calibration" / f"{calibration_profile}.json"


@contextmanager
def _contention_context(
    config: dict[str, Any],
    profile: dict[str, Any],
    device: str,
    *,
    worker_duty_fraction: float | None = None,
) -> Iterator[None]:
    duty = _calibrated_worker_duty(config, profile) if worker_duty_fraction is None else float(worker_duty_fraction)
    if duty <= 0:
        yield
        return
    context = mp.get_context("spawn")
    event = context.Event()
    process = context.Process(
        target=_contention_worker,
        args=(
            event,
            device,
            duty,
            float(profile.get("reservation_gb", 0) or 0),
            int(config.get("contention", {}).get("matrix_size", 2048)),
        ),
    )
    process.start()
    time.sleep(3)
    if not process.is_alive():
        raise RuntimeError(f"GPU contention worker failed to start for profile {profile['name']}.")
    try:
        yield
    finally:
        event.set()
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join()


def nvidia_smi_device_selector(device_name: str | None, visible_devices: str | None = None) -> str:
    indexed = indexed_cuda_device_name(device_name, 0)
    if not indexed.startswith("cuda:"):
        return "0"
    visible_index = int(indexed.split(":", 1)[1])
    visible = [item.strip() for item in str(visible_devices or "").split(",") if item.strip()]
    if visible:
        if visible_index >= len(visible):
            raise RuntimeError(
                f"CUDA device {indexed} is outside CUDA_VISIBLE_DEVICES={visible_devices}"
            )
        return visible[visible_index]
    return str(visible_index)


def _query_gpu_stats(device_name: str | None = None) -> dict[str, float | str]:
    selector = nvidia_smi_device_selector(device_name, os.environ.get("CUDA_VISIBLE_DEVICES"))
    cmd = [
        "nvidia-smi",
        "--id",
        selector,
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if completed.returncode != 0 or not completed.stdout.strip():
        raise RuntimeError(f"nvidia-smi query failed: {(completed.stderr or '').strip()}")
    parts = [part.strip() for part in completed.stdout.splitlines()[0].split(",")]
    return {
        "gpu_name": parts[0],
        "utilization_percent": float(parts[1]),
        "memory_used_mb": float(parts[2]),
        "memory_total_mb": float(parts[3]),
    }


def calibrate_contention(
    config: dict[str, Any],
    gpu_profile: str,
    *,
    device: str | None,
    force: bool,
    verbose: bool,
) -> dict[str, str]:
    profile = _profile(config, gpu_profile)
    root = ensure_dir(realtime_root(config) / "calibration")
    path = root / f"{gpu_profile}.json"
    if path.exists() and not force:
        raise RuntimeError(f"Calibration already exists: {path}. Use --force to overwrite.")
    seconds = float(config["contention"].get("calibration_seconds", 60))
    interval = float(config["contention"].get("sample_interval_seconds", 2))
    target = float(profile.get("target_gpu_utilization_percent", 0) or 0)
    tolerance = float(config.get("contention", {}).get("utilization_tolerance_percent", 5))
    max_attempts = int(config.get("contention", {}).get("calibration_attempts", 3))
    attempt_seconds = max(interval * 2, seconds / max(1, max_attempts))
    duty = target / 100.0
    lower_duty: float | None = None
    upper_duty: float | None = None
    attempts: list[dict[str, Any]] = []
    _log(f"calibrating {gpu_profile} for {seconds:g}s", verbose=verbose)
    for attempt_index in range(1, max_attempts + 1):
        samples: list[dict[str, Any]] = []
        with _contention_context(
            config,
            profile,
            device or config["controller"].get("device", "cuda"),
            worker_duty_fraction=duty,
        ):
            start = time.perf_counter()
            while time.perf_counter() - start < attempt_seconds:
                sample = _query_gpu_stats(device or config["controller"].get("device", "cuda"))
                sample["wall_seconds"] = time.perf_counter() - start
                samples.append(sample)
                time.sleep(interval)
        utilizations = [float(row["utilization_percent"]) for row in samples[1:]] or [
            float(row["utilization_percent"]) for row in samples
        ]
        measured = median(utilizations) if utilizations else 0.0
        attempts.append(
            {
                "attempt": attempt_index,
                "worker_duty_fraction": duty,
                "median_utilization_percent": measured,
                "p99_utilization_percent": percentile(utilizations, 99),
                "samples": samples,
            }
        )
        _log(
            f"calibration attempt {attempt_index}: duty={duty:.3f}, measured median={measured:.1f}%",
            verbose=verbose,
        )
        if abs(measured - target) <= tolerance:
            break
        if measured < target:
            lower_duty = duty
        else:
            upper_duty = duty
        duty = next_calibration_duty(duty, measured, target, lower_duty, upper_duty)
    best = min(attempts, key=lambda row: abs(float(row["median_utilization_percent"]) - target))
    samples = list(best["samples"])
    utilizations = [float(row["utilization_percent"]) for row in samples[1:]] or [
        float(row["utilization_percent"]) for row in samples
    ]
    payload = {
        "git_commit": get_git_commit(),
        "gpu_profile": gpu_profile,
        "profile": profile,
        "measured_gpu_name": str(samples[0].get("gpu_name", "")) if samples else "",
        "calibration_attempts": attempts,
        "calibrated_worker_duty_fraction": float(best["worker_duty_fraction"]),
        "samples": samples,
        "median_utilization_percent": median(utilizations) if utilizations else 0.0,
        "p99_utilization_percent": percentile(utilizations, 99),
    }
    payload["pass"] = int(target <= 0 or abs(float(payload["median_utilization_percent"]) - target) <= tolerance)
    expected_hardware = str(profile.get("hardware_class", "")).lower().replace(" ", "")
    measured_hardware = str(payload["measured_gpu_name"]).lower().replace(" ", "")
    payload["hardware_label_match"] = int(not expected_hardware or expected_hardware in measured_hardware)
    if not payload["hardware_label_match"]:
        _log(
            f"WARNING: profile {gpu_profile} expects {profile.get('hardware_class')}, "
            f"but calibration measured {payload['measured_gpu_name']}",
            verbose=verbose,
        )
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"calibration": str(path)}


def _require_calibration(config: dict[str, Any], profile: dict[str, Any]) -> None:
    if not bool(profile.get("require_calibration", False)):
        return
    path = _calibration_path(config, profile)
    if not path.exists():
        raise RuntimeError(f"Missing contention calibration for {profile['name']}: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not int(payload.get("pass", 0)):
        raise RuntimeError(
            f"Contention calibration for {profile['name']} did not meet the configured utilization target: {path}"
        )


def validate_persistent_controller(
    config: dict[str, Any],
    *,
    device: str | None,
    force: bool,
    verbose: bool,
) -> dict[str, str]:
    validate_live_proxy_cases(config)
    root = ensure_dir(realtime_root(config) / "controller_validation")
    summary_path = root / "controller_equivalence.json"
    disagreements_path = root / "controller_disagreements.csv"
    if summary_path.exists() and not force:
        raise RuntimeError(f"Controller validation output already exists: {summary_path}. Use --force to overwrite.")
    case = live_proxy_cases(config)[0]
    count = int(config["controller"].get("equivalence_reads", 100000))
    chunks = _sample_chunks(config, case, count)
    persistent_config = _case_config(config, case, root / "persistent", device)
    legacy_config = _case_config(config, case, root / "legacy", device)
    _apply_memory_limit(persistent_config, _profile(config, "a100_native"))
    minimap2_config = _load_minimap2_config_with_tool_overrides(persistent_config)
    ml_config = load_config(persistent_config["inputs"]["ml_config"])
    checkpoint = Path(persistent_config["inputs"]["checkpoint"])
    persistent = PersistentViroCatchChunkDecider(persistent_config, minimap2_config, ml_config, checkpoint, verbose=verbose)
    legacy = ViroCatchChunkDecider(legacy_config, minimap2_config, ml_config, checkpoint, verbose=verbose)
    disagreements: list[dict[str, Any]] = []
    compared = 0
    for start in range(0, len(chunks), int(config["controller"]["max_batch_size"])):
        batch = chunks[start : start + int(config["controller"]["max_batch_size"])]
        old = legacy.decide(batch)
        new = persistent.decide(batch)
        for old_decision, new_decision in zip(old, new):
            compared += 1
            if old_decision.final_decision != new_decision.final_decision:
                disagreements.append(
                    {
                        "read_id": old_decision.read_id,
                        "source": old_decision.source,
                        "legacy_minimap2_decision": old_decision.minimap2_decision,
                        "persistent_minimap2_decision": new_decision.minimap2_decision,
                        "legacy_final_decision": old_decision.final_decision,
                        "persistent_final_decision": new_decision.final_decision,
                    }
                )
    fraction = (compared - len(disagreements)) / max(1, compared)
    _write_csv(
        disagreements_path,
        disagreements,
        [
            "read_id",
            "source",
            "legacy_minimap2_decision",
            "persistent_minimap2_decision",
            "legacy_final_decision",
            "persistent_final_decision",
        ],
    )
    payload = {
        "git_commit": get_git_commit(),
        "compared_reads": compared,
        "disagreements": len(disagreements),
        "equivalence_fraction": fraction,
        "required_fraction": float(config["controller"]["min_equivalence_fraction"]),
        "pass": int(fraction >= float(config["controller"]["min_equivalence_fraction"])),
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not payload["pass"]:
        raise RuntimeError(
            f"Persistent-controller equivalence failed: {fraction:.6f} < {payload['required_fraction']:.6f}. "
            f"See {disagreements_path}"
        )
    return {"controller_equivalence": str(summary_path), "controller_disagreements": str(disagreements_path)}


def _capacity_run_root(config: dict[str, Any], profile: str, load: int, replicate: int) -> Path:
    return realtime_root(config) / "capacity" / profile / f"load_{load}" / f"replicate_{replicate}"


def _controller_capacity_run_root(config: dict[str, Any], profile: str, load: int, replicate: int) -> Path:
    return realtime_root(config) / "controller_capacity" / profile / f"load_{load}" / f"replicate_{replicate}"


def _action_audit_run_root(config: dict[str, Any], profile: str, load: int, replicate: int) -> Path:
    return realtime_root(config) / "action_audit" / profile / f"load_{load}" / f"replicate_{replicate}"


def _biological_run_root(config: dict[str, Any], profile: str, case: dict[str, Any]) -> Path:
    return realtime_root(config) / "biological" / profile / str(case["label"])


def run_smoke_test(
    config: dict[str, Any],
    gpu_profile: str,
    *,
    device: str | None,
    duration_seconds: float | None,
    force: bool,
    skip_complete: bool,
    verbose: bool,
) -> dict[str, str]:
    case = live_proxy_cases(config)[-1]
    duration = duration_seconds or float(config["simreaduntil"]["smoke_duration_seconds"])
    root = realtime_root(config) / "smoke" / gpu_profile
    result = _run_realtime_case(
        config,
        case,
        _profile(config, gpu_profile),
        root,
        run_kind="smoke",
        load_rps=int(config["simreaduntil"]["required_load_rps"]),
        duration_seconds=duration,
        replicate=1,
        ads_fraction=1.0,
        device=device,
        force=force,
        skip_complete=skip_complete,
        verbose=verbose,
        action_processing_mode=str(config["simreaduntil"].get("action_processing_mode", "immediate")),
    )
    return {"smoke_summary": str(result)}


def run_capacity_suite(
    config: dict[str, Any],
    gpu_profile: str,
    *,
    device: str | None,
    loads: list[int] | None,
    replicates: int | None,
    duration_seconds: float | None,
    force: bool,
    skip_complete: bool,
    verbose: bool,
) -> dict[str, str]:
    validate_live_proxy_cases(config)
    outputs: dict[str, str] = {}
    selected_loads = loads or [int(value) for value in config["simreaduntil"]["capacity_loads"]]
    n_replicates = int(replicates or config["simreaduntil"]["capacity_replicates"])
    case = live_proxy_cases(config)[-1]
    for profile_name in expand_profile_selector(config, gpu_profile):
        profile = _profile(config, profile_name)
        _require_calibration(config, profile)
        for load in selected_loads:
            duration_map = config["simreaduntil"]["capacity_duration_seconds"]
            if duration_seconds is not None:
                configured_duration = float(duration_seconds)
            elif str(load) in duration_map:
                configured_duration = float(duration_map[str(load)])
            elif load in duration_map:
                configured_duration = float(duration_map[load])
            else:
                raise RuntimeError(f"No capacity duration configured for load {load}; provide --duration-seconds.")
            for replicate in range(1, n_replicates + 1):
                root = _controller_capacity_run_root(config, profile_name, int(load), replicate)
                summary = _run_exact_rate_capacity(
                    config,
                    case,
                    profile,
                    root,
                    load_rps=int(load),
                    duration_seconds=configured_duration,
                    replicate=replicate,
                    device=device,
                    force=force,
                    skip_complete=skip_complete,
                    verbose=verbose,
                )
                outputs[f"{profile_name}_{load}_{replicate}"] = str(summary)
    return outputs


def run_action_audit_suite(
    config: dict[str, Any],
    gpu_profile: str,
    *,
    device: str | None,
    loads: list[int] | None,
    replicates: int | None,
    duration_seconds: float | None,
    force: bool,
    skip_complete: bool,
    verbose: bool,
) -> dict[str, str]:
    validate_live_proxy_cases(config)
    outputs: dict[str, str] = {}
    selected_loads = loads or [int(config["simreaduntil"]["required_load_rps"])]
    n_replicates = int(replicates or config["simreaduntil"]["capacity_replicates"])
    case = live_proxy_cases(config)[-1]
    for profile_name in expand_profile_selector(config, gpu_profile):
        profile = _profile(config, profile_name)
        _require_calibration(config, profile)
        for load in selected_loads:
            configured_duration = float(
                config["simreaduntil"]["capacity_duration_seconds"].get(
                    str(load), config["simreaduntil"]["capacity_duration_seconds"].get(load, 3600)
                )
            )
            for replicate in range(1, n_replicates + 1):
                root = _action_audit_run_root(config, profile_name, int(load), replicate)
                summary = _run_realtime_case(
                    config,
                    case,
                    profile,
                    root,
                    run_kind="action_audit",
                    load_rps=int(load),
                    duration_seconds=duration_seconds or configured_duration,
                    replicate=replicate,
                    ads_fraction=1.0,
                    device=device,
                    force=force,
                    skip_complete=skip_complete,
                    verbose=verbose,
                    action_processing_mode="immediate",
                )
                audit = audit_action_run(config, root, force=force)
                outputs[f"{profile_name}_{load}_{replicate}_run"] = str(summary)
                outputs[f"{profile_name}_{load}_{replicate}_audit"] = str(audit)
    return outputs


def _unique_capacity_chunk(chunk: tuple[int, str, str, str, int], index: int) -> tuple[int, str, str, str, int]:
    channel, read_id, sequence, quality, estimated = chunk
    return channel, f"{read_id}__capacity_{index}", sequence, quality, estimated


def _run_exact_rate_capacity(
    config: dict[str, Any],
    case: dict[str, Any],
    profile: dict[str, Any],
    root: Path,
    *,
    load_rps: int,
    duration_seconds: float,
    replicate: int,
    device: str | None,
    force: bool,
    skip_complete: bool,
    verbose: bool,
) -> Path:
    summary_path = root / "controller_capacity_summary.json"
    if summary_path.exists() and skip_complete and not force:
        _log(f"skipping complete exact-rate run: {root}", verbose=verbose)
        return summary_path
    if root.exists() and any(root.iterdir()) and not force:
        raise RuntimeError(f"Exact-rate capacity output already exists: {root}. Use --force or --skip-complete.")
    if force and root.exists():
        shutil.rmtree(root)
    ensure_dir(root)
    run_config = _case_config(config, case, root, device)
    run_config.setdefault("project", {})["seed"] = int(case.get("seed", 42)) + int(replicate) - 1
    _apply_memory_limit(run_config, profile)
    controller_cfg = config["controller"]
    device_name = device or str(controller_cfg.get("device", "cuda"))
    measured_gpu_name = str(_query_gpu_stats(device_name).get("gpu_name", ""))
    pool_size = int(controller_cfg.get("exact_rate_replay_pool_size", 8192))
    chunks = _sample_chunks(config, case, pool_size)
    minimap2_config = _load_minimap2_config_with_tool_overrides(run_config)
    ml_config = load_config(run_config["inputs"]["ml_config"])
    checkpoint = Path(run_config["inputs"]["checkpoint"])
    queue_path = root / "queue_depth_over_time.csv"
    event_path = root / "controller_capacity_events.tsv.gz"
    retain_events = bool(config.get("storage", {}).get("retain_chunk_decisions", False))
    queue_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    queue: deque[tuple[float, tuple[int, str, str, str, int], int]] = deque()
    received = 0
    processed = 0
    dropped = 0
    minimap2_decisions = 0
    cnn_fallback_decisions = 0
    max_depth = 0
    cuda_oom = 0
    stage_totals = {"mapping_ms": 0.0, "cnn_ms": 0.0, "decision_ms": 0.0}
    max_batch = int(controller_cfg["max_batch_size"])
    batch_wait_seconds = float(controller_cfg["max_batch_wait_ms"]) / 1000.0
    queue_capacity = int(controller_cfg["queue_capacity"])
    poll_seconds = min(float(controller_cfg["poll_interval_ms"]) / 1000.0, 0.001)
    target_decisions = int(round(float(load_rps) * float(duration_seconds)))
    offered = 0
    next_queue_sample = 0.0

    def enqueue_due(due: int, wall_start: float) -> None:
        nonlocal offered, received, dropped, max_depth
        while offered < due:
            scheduled = wall_start + offered / max(float(load_rps), 1e-9)
            chunk = _unique_capacity_chunk(chunks[offered % len(chunks)], offered)
            offered += 1
            if len(queue) >= queue_capacity:
                dropped += 1
                continue
            queue.append((scheduled, chunk, len(queue)))
            received += 1
            max_depth = max(max_depth, len(queue))

    _log(
        f"starting exact-rate capacity {profile['name']} target={load_rps}/s duration={duration_seconds:g}s",
        verbose=verbose,
    )
    with _contention_context(config, profile, device_name):
        decider = PersistentViroCatchChunkDecider(run_config, minimap2_config, ml_config, checkpoint, verbose=verbose)
        if decider.torch is not None and decider.device is not None and decider.device.type == "cuda":
            decider.torch.cuda.reset_peak_memory_stats(decider.device)
        wall_start = time.perf_counter()
        event_context = (
            gzip.open(event_path, "wt", encoding="utf-8", newline="") if retain_events else nullcontext(None)
        )
        with event_context as event_handle:
            writer = (
                csv.DictWriter(event_handle, fieldnames=EVENT_FIELDS, delimiter="\t", extrasaction="ignore")
                if event_handle is not None
                else None
            )
            if writer is not None:
                writer.writeheader()
            while True:
                now = time.perf_counter()
                elapsed = now - wall_start
                enqueue_due(exact_rate_due_count(load_rps, elapsed, duration_seconds), wall_start)
                if elapsed >= duration_seconds:
                    break
                ready = bool(queue) and (len(queue) >= max_batch or now - queue[0][0] >= batch_wait_seconds)
                if ready:
                    items = [queue.popleft() for _ in range(min(max_batch, len(queue)))]
                    batch_start = time.perf_counter()
                    try:
                        decisions, timings = decider.decide_with_timings([item[1] for item in items])
                    except RuntimeError as exc:
                        if "out of memory" not in str(exc).lower():
                            raise
                        cuda_oom = 1
                        break
                    submit_done = time.perf_counter()
                    for key in stage_totals:
                        stage_totals[key] += float(timings[key])
                    for (arrival, _chunk, depth), decision in zip(items, decisions):
                        processed += 1
                        latency_ms = (submit_done - arrival) * 1000.0
                        latencies.append(latency_ms)
                        minimap2_decisions += int(decision.decision_stage == "minimap2")
                        cnn_fallback_decisions += int(decision.decision_stage == "cnn")
                        if writer is not None:
                            writer.writerow(
                                {
                                    "run_kind": "controller_capacity",
                                    "gpu_profile": profile["name"],
                                    "read_id": decision.read_id,
                                    "channel": decision.channel,
                                    "source": decision.source,
                                    "arrival_wall_seconds": f"{arrival - wall_start:.6f}",
                                    "batch_start_wall_seconds": f"{batch_start - wall_start:.6f}",
                                    "decision_submit_wall_seconds": f"{submit_done - wall_start:.6f}",
                                    "decision_latency_ms": f"{latency_ms:.6f}",
                                    "estimated_additional_bases": f"{latency_ms / 1000.0 * float(config['simreaduntil']['bp_per_second']):.6f}",
                                    "queue_depth_at_arrival": depth,
                                    "batch_size": len(items),
                                    "mapping_ms": f"{float(timings['mapping_ms']):.6f}",
                                    "cnn_ms": f"{float(timings['cnn_ms']):.6f}",
                                    "decision_ms": f"{float(timings['decision_ms']):.6f}",
                                    "decision_stage": decision.decision_stage,
                                    "final_decision": decision.final_decision,
                                    "action": decision.action,
                                }
                            )
                elif queue:
                    time.sleep(min(poll_seconds, max(0.0, batch_wait_seconds - (now - queue[0][0]))))
                else:
                    time.sleep(poll_seconds)
                if elapsed >= next_queue_sample:
                    queue_rows.append(
                        {
                            "wall_seconds": f"{elapsed:.6f}",
                            "queue_depth": len(queue),
                            "received_chunks": received,
                            "submitted_decisions": processed,
                            "dropped_chunks": dropped,
                        }
                    )
                    next_queue_sample += 1.0
        enqueue_due(target_decisions, wall_start)
        peak_memory = _peak_memory_gb(decider)

    queue_rows.append(
        {
            "wall_seconds": f"{duration_seconds:.6f}",
            "queue_depth": len(queue),
            "received_chunks": received,
            "submitted_decisions": processed,
            "dropped_chunks": dropped,
        }
    )
    _write_csv(queue_path, queue_rows, QUEUE_FIELDS)
    p99_latency = percentile(latencies, 99)
    summary: dict[str, Any] = {
        "git_commit": get_git_commit(),
        "run_kind": "controller_capacity",
        "gpu_profile": profile["name"],
        "profile_label": profile.get("label", profile["name"]),
        "result_type": profile.get("result_type", ""),
        "measured_gpu_name": measured_gpu_name,
        "case_label": case["label"],
        "target_load_rps": load_rps,
        "target_decisions": target_decisions,
        "offered_chunks": offered,
        "offered_fraction": offered / max(1, target_decisions),
        "processed_decisions": processed,
        "processed_fraction": processed / max(1, target_decisions),
        "achieved_arrival_rps": offered / max(float(duration_seconds), 1e-9),
        "achieved_decision_rps": processed / max(float(duration_seconds), 1e-9),
        "replicate": replicate,
        "duration_seconds": duration_seconds,
        "dropped_chunks": dropped,
        "p99_decision_latency_ms": p99_latency,
        "p99_additional_bases": p99_latency / 1000.0 * float(config["simreaduntil"]["bp_per_second"]),
        "max_queue_depth": max_depth,
        "net_queue_growth": len(queue),
        "queue_slope_reads_per_second": queue_depth_slope(queue_rows),
        "minimap2_decisions": minimap2_decisions,
        "cnn_fallback_decisions": cnn_fallback_decisions,
        "cnn_fallback_fraction": cnn_fallback_decisions / max(1, processed),
        "mapping_ms_total": stage_totals["mapping_ms"],
        "cnn_ms_total": stage_totals["cnn_ms"],
        "decision_ms_total": stage_totals["decision_ms"],
        "peak_gpu_memory_gb": peak_memory,
        "cuda_oom": cuda_oom,
        "run_root": str(root),
    }
    flags = controller_capacity_flags(summary, controller_cfg)
    summary.update(flags)
    summary["capacity_pass"] = int(all(flags.values()))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def run_biological_suite(
    config: dict[str, Any],
    gpu_profile: str,
    *,
    device: str | None,
    duration_seconds: float | None,
    force: bool,
    skip_complete: bool,
    verbose: bool,
) -> dict[str, str]:
    validate_live_proxy_cases(config)
    profile = _profile(config, gpu_profile)
    _require_calibration(config, profile)
    outputs: dict[str, str] = {}
    for case in live_proxy_cases(config):
        root = _biological_run_root(config, gpu_profile, case)
        summary = _run_realtime_case(
            config,
            case,
            profile,
            root,
            run_kind="biological",
            load_rps=576,
            duration_seconds=duration_seconds or float(config["simreaduntil"]["biological_duration_seconds"]),
            replicate=1,
            ads_fraction=float(config["simreaduntil"]["biological_ads_fraction"]),
            device=device,
            force=force,
            skip_complete=skip_complete,
            verbose=verbose,
            action_processing_mode=str(config["simreaduntil"].get("action_processing_mode", "immediate")),
        )
        outputs[case["label"]] = str(summary)
        run_config = _case_config(config, case, root, device)
        try:
            plot_simreaduntil_virocatch_outputs(run_config, force=force, verbose=verbose)
        except RuntimeError as exc:
            _log(f"biological plotting deferred for {case['label']}: {exc}", verbose=verbose)
    return outputs


def _run_realtime_case(
    config: dict[str, Any],
    case: dict[str, Any],
    profile: dict[str, Any],
    root: Path,
    *,
    run_kind: str,
    load_rps: int,
    duration_seconds: float,
    replicate: int,
    ads_fraction: float,
    device: str | None,
    force: bool,
    skip_complete: bool,
    verbose: bool,
    action_processing_mode: str = "deferred",
) -> Path:
    summary_path = root / "realtime_run_summary.json"
    if summary_path.exists() and skip_complete and not force:
        _log(f"skipping complete run: {root}", verbose=verbose)
        return summary_path
    if root.exists() and any(root.iterdir()) and not force:
        raise RuntimeError(f"Realtime run output already exists: {root}. Use --force or --skip-complete.")
    if force and root.exists():
        shutil.rmtree(root)
    ensure_dir(root)
    run_config = _case_config(config, case, root, device)
    run_config.setdefault("project", {})["seed"] = int(case.get("seed", 42)) + int(replicate) - 1
    run_config["simreaduntil"]["read_pool_shuffle_seed"] = run_config["project"]["seed"]
    paths = simreaduntil_paths(run_config)
    _ensure_simreaduntil_importable(run_config)
    _apply_memory_limit(run_config, profile)
    event_path = root / "closed_loop_events.tsv.gz"
    queue_path = root / "queue_depth_over_time.csv"
    action_log_path = paths["action_log"]
    result_path = paths["action_results"]
    controller_cfg = config["controller"]
    total_channels = int(config["simreaduntil"]["total_channels"])
    base_rate = total_channels * float(config["simreaduntil"]["bp_per_second"]) / int(config["simreaduntil"]["chunk_bases"])
    acceleration = float(load_rps) / max(base_rate, 1e-9)
    device_name = device or str(controller_cfg.get("device", "cuda"))
    measured_gpu_name = str(_query_gpu_stats(device_name).get("gpu_name", ""))

    from simreaduntil.simulator.gap_sampling.constant_gaps_until_blocked import ConstantGapsUntilBlocked
    from simreaduntil.simulator.readpool import ReadPoolFromIterable, ThreadedReadPoolWrapper
    from simreaduntil.simulator.simfasta_to_seqsum import SequencingSummaryWriter
    from simreaduntil.simulator.simulator import ONTSimulator
    from simreaduntil.simulator.simulator_client import DeviceGRPCClient
    from simreaduntil.simulator.simulator_params import SimParams
    from simreaduntil.simulator.simulator_server import launchable_device_grpc_server, manage_grpc_server

    metadata = _read_json_path(paths["metadata"])
    wastewater_fasta = Path(str(metadata.get("wastewater_fasta") or run_config["inputs"]["wastewater_fasta"]))
    records = virtual_mixed_read_records(
        wastewater_fasta,
        paths["spike_reads"],
        int(metadata.get("wastewater_reads", 0) or 0),
        int(run_config["simreaduntil"]["read_pool_shuffle_seed"]),
    )
    read_pool = ThreadedReadPoolWrapper(ReadPoolFromIterable(iter(records)), queue_size=2 * total_channels)
    seqsum_writer = SequencingSummaryWriter(open(paths["live_seqsum"], "w", encoding="utf-8"))
    gap_samplers = {
        f"chan{channel}": ConstantGapsUntilBlocked(
            short_gap_length=float(run_config["simreaduntil"].get("short_gap_seconds", 0.4)),
            long_gap_length=float(run_config["simreaduntil"].get("long_gap_seconds", 10.0)),
            prob_long_gap=float(run_config["simreaduntil"].get("long_gap_probability", 0.05)),
            time_until_blocked=np.inf,
            read_delay=float(run_config["simreaduntil"].get("read_delay_seconds", 0.05)),
        )
        for channel in range(1, total_channels + 1)
    }
    sim_params = SimParams(
        gap_samplers=gap_samplers,
        bp_per_second=float(config["simreaduntil"]["bp_per_second"]),
        default_unblock_duration=float(run_config["simreaduntil"].get("unblock_duration", 0.1)),
        min_chunk_size=int(config["simreaduntil"]["chunk_bases"]),
        seed=int(run_config["project"]["seed"]),
    )
    if ads_fraction >= 1.0:
        control_channels: list[int] = []
        ads_channels = list(range(1, total_channels + 1))
    else:
        control_channels, ads_channels = split_control_ads_channels(total_channels, ads_fraction, int(run_config["project"]["seed"]))
    channel_condition = {channel: "control" for channel in control_channels}
    channel_condition.update({channel: "ViroCatch" for channel in ads_channels})
    _write_channel_status(paths["channel_status"], channel_condition)

    minimap2_config = _load_minimap2_config_with_tool_overrides(run_config)
    ml_config = load_config(run_config["inputs"]["ml_config"])
    checkpoint = Path(run_config["inputs"]["checkpoint"])
    latencies: list[float] = []
    additional_bases: list[float] = []
    queue_rows: list[dict[str, Any]] = []
    action_results_count = 0
    successful_actions = 0
    dropped = 0
    received = 0
    submitted = 0
    stage_totals = {"mapping_ms": 0.0, "cnn_ms": 0.0, "decision_ms": 0.0, "action_submit_ms": 0.0}
    cuda_oom = 0
    queue: deque[tuple[float, tuple[int, str, str, str, int], int]] = deque()
    last_seen_by_channel: dict[int, str] = {}
    max_depth = 0
    poll_seconds = float(controller_cfg["poll_interval_ms"]) / 1000.0
    batch_wait_seconds = float(controller_cfg["max_batch_wait_ms"]) / 1000.0
    max_batch = int(controller_cfg["max_batch_size"])
    queue_capacity = int(controller_cfg["queue_capacity"])

    _log(
        f"starting {run_kind} {profile['name']} load={load_rps}/s acceleration={acceleration:.3f} "
        f"duration={duration_seconds:g}s actions={action_processing_mode}",
        verbose=verbose,
    )
    with _contention_context(config, profile, device_name):
        decider = PersistentViroCatchChunkDecider(run_config, minimap2_config, ml_config, checkpoint, verbose=verbose)
        if decider.torch is not None and decider.device is not None and decider.device.type == "cuda":
            decider.torch.cuda.reset_peak_memory_stats(decider.device)
        with read_pool, seqsum_writer:
            simulator = ONTSimulator(read_pool=read_pool, reads_writer=seqsum_writer, sim_params=sim_params, output_dir=root)
            port, server, _unique_id = launchable_device_grpc_server(simulator)
            with manage_grpc_server(server), DeviceGRPCClient(port) as client, gzip.open(event_path, "wt", encoding="utf-8", newline="") as event_handle, open(action_log_path, "w", encoding="utf-8", newline="") as action_handle, open(result_path, "w", encoding="utf-8", newline="") as result_handle:
                event_writer = csv.DictWriter(event_handle, fieldnames=EVENT_FIELDS, delimiter="\t", extrasaction="ignore")
                action_writer = csv.DictWriter(action_handle, fieldnames=ACTION_LOG_FIELDS, delimiter="\t", extrasaction="ignore")
                result_writer = csv.DictWriter(result_handle, fieldnames=ACTION_RESULT_FIELDS, delimiter="\t", extrasaction="ignore")
                event_writer.writeheader()
                action_writer.writeheader()
                result_writer.writeheader()
                simulator.start(acceleration_factor=acceleration, update_method="realtime", log_interval=-1, stop_if_no_reads=False)
                wall_start = time.perf_counter()
                next_queue_sample = 0.0
                try:
                    while client.is_running and time.perf_counter() - wall_start < duration_seconds:
                        now = time.perf_counter()
                        elapsed = now - wall_start
                        for chunk in client.get_basecalled_read_chunks(batch_size=total_channels, channel_subset=ads_channels):
                            read_id = str(chunk[1])
                            channel = int(chunk[0])
                            if not read_id or last_seen_by_channel.get(channel) == read_id:
                                continue
                            last_seen_by_channel[channel] = read_id
                            received += 1
                            if len(queue) >= queue_capacity:
                                dropped += 1
                                continue
                            queue.append((time.perf_counter(), chunk, len(queue)))
                            max_depth = max(max_depth, len(queue))
                        ready = bool(queue) and (len(queue) >= max_batch or time.perf_counter() - queue[0][0] >= batch_wait_seconds)
                        if ready:
                            items = [queue.popleft() for _ in range(min(max_batch, len(queue)))]
                            batch_start = time.perf_counter()
                            try:
                                decisions, timings = decider.decide_with_timings([item[1] for item in items])
                            except RuntimeError as exc:
                                if "out of memory" not in str(exc).lower():
                                    raise
                                cuda_oom = 1
                                raise RuntimeError(f"CUDA OOM in realtime controller profile {profile['name']}") from exc
                            for key in ("mapping_ms", "cnn_ms", "decision_ms"):
                                stage_totals[key] += float(timings[key])
                            action_start = time.perf_counter()
                            stop_reads = [(decision.channel, decision.read_id) for decision in decisions if decision.action == "stop_receiving"]
                            unblock_reads = [(decision.channel, decision.read_id) for decision in decisions if decision.action == "unblock"]
                            if stop_reads:
                                client.stop_receiving_read_batch(stop_reads)
                            if unblock_reads:
                                client.unblock_read_batch(unblock_reads)
                            action_submitted = time.perf_counter()
                            process_pending_simreaduntil_actions(simulator, action_processing_mode)
                            submit_done = time.perf_counter()
                            action_ms = (submit_done - action_start) * 1000.0
                            stage_totals["action_submit_ms"] += action_ms
                            per_action_ms = action_ms / max(1, len(decisions))
                            for (arrival, _chunk, depth), decision in zip(items, decisions):
                                submitted += 1
                                latency_ms = (submit_done - arrival) * 1000.0
                                estimated_bases = latency_ms / 1000.0 * float(config["simreaduntil"]["bp_per_second"])
                                latencies.append(latency_ms)
                                additional_bases.append(estimated_bases)
                                row = {
                                    "run_kind": run_kind,
                                    "gpu_profile": profile["name"],
                                    "read_id": decision.read_id,
                                    "channel": decision.channel,
                                    "source": decision.source,
                                    "arrival_wall_seconds": f"{arrival - wall_start:.6f}",
                                    "batch_start_wall_seconds": f"{batch_start - wall_start:.6f}",
                                    "decision_submit_wall_seconds": f"{submit_done - wall_start:.6f}",
                                    "decision_latency_ms": f"{latency_ms:.6f}",
                                    "estimated_additional_bases": f"{estimated_bases:.6f}",
                                    "queue_depth_at_arrival": depth,
                                    "batch_size": len(items),
                                    "mapping_ms": f"{float(timings['mapping_ms']):.6f}",
                                    "cnn_ms": f"{float(timings['cnn_ms']):.6f}",
                                    "decision_ms": f"{float(timings['decision_ms']):.6f}",
                                    "action_submit_ms": f"{per_action_ms:.6f}",
                                    "decision_stage": decision.decision_stage,
                                    "final_decision": decision.final_decision,
                                    "action": decision.action,
                                }
                                event_writer.writerow(row)
                                action_writer.writerow(
                                    _decision_log_row(
                                        decision,
                                        (action_submitted - wall_start) * acceleration,
                                        channel_condition,
                                    )
                                )
                        for read_id, action_time, channel, action_type, result in simulator.get_action_results(clear=True):
                            success = int(bool(result))
                            row = {
                                "read_id": read_id,
                                "time": f"{float(action_time):.6f}",
                                "channel": channel,
                                "action_type": action_type.to_str() if hasattr(action_type, "to_str") else str(action_type),
                                "success": success,
                            }
                            result_writer.writerow(row)
                            action_results_count += 1
                            successful_actions += success
                        if elapsed >= next_queue_sample:
                            queue_rows.append(
                                {
                                    "wall_seconds": f"{elapsed:.6f}",
                                    "queue_depth": len(queue),
                                    "received_chunks": received,
                                    "submitted_decisions": submitted,
                                    "dropped_chunks": dropped,
                                }
                            )
                            next_queue_sample += 1.0
                        if not ready:
                            time.sleep(poll_seconds)
                finally:
                    if simulator.is_running:
                        simulator.stop()
                for read_id, action_time, channel, action_type, result in simulator.get_action_results(clear=True):
                    success = int(bool(result))
                    row = {
                        "read_id": read_id,
                        "time": f"{float(action_time):.6f}",
                        "channel": channel,
                        "action_type": action_type.to_str() if hasattr(action_type, "to_str") else str(action_type),
                        "success": success,
                    }
                    result_writer.writerow(row)
                    action_results_count += 1
                    successful_actions += success
        peak_memory = _peak_memory_gb(decider)

    shutil.copyfile(paths["live_seqsum"], paths["seqsum"])
    _gzip_file(paths["seqsum"])
    _gzip_file(paths["action_log"])
    _gzip_file(paths["action_results"])
    _write_csv(queue_path, queue_rows, QUEUE_FIELDS)
    slope = queue_depth_slope(queue_rows)
    summary: dict[str, Any] = {
        "git_commit": get_git_commit(),
        "run_kind": run_kind,
        "gpu_profile": profile["name"],
        "profile_label": profile.get("label", profile["name"]),
        "result_type": profile.get("result_type", ""),
        "measured_gpu_name": measured_gpu_name,
        "case_label": case["label"],
        "load_rps": load_rps,
        "acceleration_factor": acceleration,
        "replicate": replicate,
        "duration_seconds": duration_seconds,
        "received_chunks": received,
        "submitted_decisions": submitted,
        "dropped_chunks": dropped,
        "action_results": action_results_count,
        "successful_actions": successful_actions,
        "action_success_fraction": successful_actions / max(1, action_results_count),
        "p99_decision_latency_ms": percentile(latencies, 99),
        "p99_additional_bases": percentile(additional_bases, 99),
        "max_queue_depth": max_depth,
        "net_queue_growth": len(queue),
        "queue_slope_reads_per_second": slope,
        "mapping_ms_total": stage_totals["mapping_ms"],
        "cnn_ms_total": stage_totals["cnn_ms"],
        "decision_ms_total": stage_totals["decision_ms"],
        "action_submit_ms_total": stage_totals["action_submit_ms"],
        "peak_gpu_memory_gb": peak_memory,
        "cuda_oom": cuda_oom,
        "simulator_keepup_warnings": "not_captured",
        "action_processing_mode": action_processing_mode,
        "run_root": str(root),
    }
    flags = readiness_flags(summary, controller_cfg)
    summary.update(flags)
    summary["capacity_pass"] = int(all(flags.values()))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def process_pending_simreaduntil_actions(simulator: Any, mode: str) -> None:
    normalized = str(mode or "deferred").lower()
    if normalized == "deferred":
        return
    if normalized != "immediate":
        raise RuntimeError(f"Unknown SimReadUntil action processing mode: {mode}")
    process = getattr(simulator, "_process_actions", None)
    lock = getattr(simulator, "lock_sim_state", None)
    if process is None or lock is None:
        raise RuntimeError("Installed SimReadUntil does not expose the compatibility hooks needed for immediate actions.")
    with lock:
        process()


def _iter_tsv(path: Path) -> Iterator[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def _required_run_file(root: Path, name: str) -> Path:
    path = _existing_plain_or_gzip(root / name)
    if path is None:
        raise RuntimeError(f"Missing action-audit input under {root}: {name}[.gz]")
    return path


def audit_action_run(config: dict[str, Any], root: Path, *, force: bool = False) -> Path:
    summary_path = root / "action_eligibility_audit_summary.json"
    details_path = root / "action_eligibility_audit_details.tsv.gz"
    if summary_path.exists() and details_path.exists() and not force:
        return summary_path
    run_summary_path = root / "realtime_run_summary.json"
    if not run_summary_path.exists():
        raise RuntimeError(f"Missing realtime run summary for action audit: {run_summary_path}")
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    action_log = _required_run_file(root, "classifier_action_log.tsv")
    action_results = _required_run_file(root, "simreaduntil_action_results.tsv")
    seqsum = _required_run_file(root, "sequencing_summary.txt")
    actions_by_read = {row["read_id"]: row for row in _iter_tsv(action_log)}
    read_end_by_id = {
        row["read_id"]: float(row["start_time"]) + float(row["duration"])
        for row in _iter_tsv(seqsum)
        if row.get("read_id") and row.get("start_time") not in {"", None} and row.get("duration") not in {"", None}
    }
    counts = {
        "successful": 0,
        "already_ineligible_at_submit": 0,
        "eligible_at_submit_but_missed": 0,
        "unknown": 0,
    }
    with gzip.open(details_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ACTION_AUDIT_DETAIL_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for result in _iter_tsv(action_results):
            read_id = str(result.get("read_id", ""))
            action = actions_by_read.pop(read_id, None)
            submit = _finite_float(action.get("time")) if action is not None else None
            read_end = read_end_by_id.get(read_id)
            success = str(result.get("success", "0")) == "1"
            outcome = classify_action_outcome(success, submit, read_end)
            counts[outcome] += 1
            writer.writerow(
                {
                    "run_kind": run_summary.get("run_kind", ""),
                    "action_processing_mode": run_summary.get("action_processing_mode", "deferred"),
                    "gpu_profile": run_summary.get("gpu_profile", ""),
                    "case_label": run_summary.get("case_label", ""),
                    "read_id": read_id,
                    "channel": result.get("channel", action.get("channel", "") if action else ""),
                    "action_type": result.get("action_type", action.get("action", "") if action else ""),
                    "submit_time": "" if submit is None else submit,
                    "action_result_time": result.get("time", ""),
                    "read_end_time": "" if read_end is None else read_end,
                    "success": int(success),
                    "outcome": outcome,
                    "run_root": str(root),
                }
            )
        for read_id, action in actions_by_read.items():
            submit = _finite_float(action.get("time"))
            read_end = read_end_by_id.get(read_id)
            counts["unknown"] += 1
            writer.writerow(
                {
                    "run_kind": run_summary.get("run_kind", ""),
                    "action_processing_mode": run_summary.get("action_processing_mode", "deferred"),
                    "gpu_profile": run_summary.get("gpu_profile", ""),
                    "case_label": run_summary.get("case_label", ""),
                    "read_id": read_id,
                    "channel": action.get("channel", ""),
                    "action_type": action.get("action", ""),
                    "submit_time": "" if submit is None else submit,
                    "read_end_time": "" if read_end is None else read_end,
                    "success": 0,
                    "outcome": "unknown",
                    "run_root": str(root),
                }
            )
    total = sum(counts.values())
    eligible = counts["successful"] + counts["eligible_at_submit_but_missed"]
    summary: dict[str, Any] = {
        "git_commit": get_git_commit(),
        "run_kind": run_summary.get("run_kind", ""),
        "action_processing_mode": run_summary.get("action_processing_mode", "deferred"),
        "gpu_profile": run_summary.get("gpu_profile", ""),
        "profile_label": run_summary.get("profile_label", ""),
        "result_type": run_summary.get("result_type", ""),
        "measured_gpu_name": run_summary.get("measured_gpu_name", ""),
        "case_label": run_summary.get("case_label", ""),
        "load_rps": run_summary.get("load_rps", ""),
        "replicate": run_summary.get("replicate", ""),
        "total_actions": total,
        "successful_actions": counts["successful"],
        "already_ineligible_at_submit": counts["already_ineligible_at_submit"],
        "eligible_at_submit_but_missed": counts["eligible_at_submit_but_missed"],
        "unknown_actions": counts["unknown"],
        "raw_action_success_fraction": counts["successful"] / max(1, total),
        "eligible_action_count": eligible,
        "eligible_action_success_fraction": counts["successful"] / max(1, eligible),
        "run_root": str(root),
    }
    flags = action_audit_flags(summary, config["controller"])
    summary.update(flags)
    summary["audit_pass"] = int(all(flags.values()))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def audit_actions(config: dict[str, Any], *, force: bool = False) -> dict[str, str]:
    root = ensure_dir(realtime_root(config))
    summaries: list[dict[str, Any]] = []
    detail_paths: list[Path] = []
    run_roots = sorted(root.glob("capacity/*/load_*/replicate_*")) + sorted(
        root.glob("action_audit/*/load_*/replicate_*")
    )
    for run_root in run_roots:
        if not (run_root / "realtime_run_summary.json").exists():
            continue
        summary_path = audit_action_run(config, run_root, force=force)
        summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
        detail_paths.append(run_root / "action_eligibility_audit_details.tsv.gz")
    summary_csv = root / "action_eligibility_audit_summary.csv"
    details_tsv = root / "action_eligibility_audit_details.tsv.gz"
    _write_csv(summary_csv, summaries, ACTION_AUDIT_FIELDS)
    with gzip.open(details_tsv, "wt", encoding="utf-8", newline="") as output:
        wrote_header = False
        for path in detail_paths:
            with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
                header = source.readline()
                if not wrote_header:
                    output.write(header)
                    wrote_header = True
                shutil.copyfileobj(source, output)
        if not wrote_header:
            output.write("\t".join(ACTION_AUDIT_DETAIL_FIELDS) + "\n")
    return {"action_audit_summary": str(summary_csv), "action_audit_details": str(details_tsv)}


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def queue_depth_slope(rows: list[dict[str, Any]]) -> float:
    if len(rows) < 2:
        return 0.0
    x = np.asarray([float(row["wall_seconds"]) for row in rows], dtype=float)
    y = np.asarray([float(row["queue_depth"]) for row in rows], dtype=float)
    if float(np.ptp(x)) <= 0:
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def _aef_auc(path: Path, duration: float) -> float:
    rows = _read_csv(path)
    points = [
        (float(row["time_bin"]), float(row["absolute_enrichment_vs_control"]))
        for row in rows
        if row.get("condition") == "ViroCatch" and row.get("absolute_enrichment_vs_control") not in {"", None}
    ]
    if not points:
        return float("nan")
    points = sorted((min(duration, t), value) for t, value in points if t <= duration)
    if points[0][0] > 0:
        points.insert(0, (0.0, points[0][1]))
    if points[-1][0] < duration:
        points.append((duration, points[-1][1]))
    return float(np.trapz([value for _time, value in points], [time_value for time_value, _value in points]) / duration)


def _coverage(path: Path) -> float:
    for row in _read_csv(path):
        if row.get("condition") == "ViroCatch":
            return float(row.get("mean_coverage", 0) or 0)
    return 0.0


def _biological_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    duration = float(config["simreaduntil"]["biological_duration_seconds"])
    sync_root = Path(config["biological"]["synchronous_grid_root"])
    synchronous_rows = _read_csv(sync_root / "aef_replicate_summary.csv")
    synchronous_by_case = {
        (
            str(row.get("ani_bin", "")),
            str(row.get("spike_accession", "")),
            float(row.get("prevalence", 0) or 0),
            int(float(row.get("seed", 0) or 0)),
        ): row
        for row in synchronous_rows
        if row.get("method") == "virocatch"
    }
    for profile_dir in sorted((realtime_root(config) / "biological").glob("*")) if (realtime_root(config) / "biological").exists() else []:
        for case in live_proxy_cases(config):
            realtime = profile_dir / case["label"]
            key = (
                str(case["ani_bin"]),
                str(case["spike_accession"]),
                float(case["prevalence"]),
                int(case["seed"]),
            )
            synchronous = synchronous_by_case.get(key)
            if not (realtime / "enrichment_over_time.csv").exists() or synchronous is None:
                continue
            realtime_auc = _aef_auc(realtime / "enrichment_over_time.csv", duration)
            sync_auc = float(synchronous.get("common_control_aef_auc_1h", "nan") or "nan")
            realtime_cov = _coverage(realtime / "coverage_summary.csv")
            sync_cov = float(synchronous.get("final_spike_coverage", 0) or 0)
            rows.append(
                {
                    "gpu_profile": profile_dir.name,
                    "case_label": case["label"],
                    "ani_bin": case["ani_bin"],
                    "spike_accession": case["spike_accession"],
                    "realtime_aef_auc": realtime_auc,
                    "synchronous_aef_auc": sync_auc,
                    "aef_auc_ratio": realtime_auc / sync_auc if sync_auc > 0 else float("nan"),
                    "realtime_spike_coverage": realtime_cov,
                    "synchronous_spike_coverage": sync_cov,
                    "coverage_ratio": realtime_cov / sync_cov if sync_cov > 0 else float("nan"),
                    "run_root": str(realtime),
                    "synchronous_run_root": str(synchronous.get("run_root", "")),
                }
            )
    return rows


def bootstrap_median_lower_ci(values: list[float], iterations: int, seed: int) -> float:
    finite = np.asarray([float(value) for value in values if math.isfinite(float(value))], dtype=float)
    if not len(finite):
        return float("nan")
    rng = np.random.default_rng(int(seed))
    estimates = [float(np.median(rng.choice(finite, size=len(finite), replace=True))) for _ in range(int(iterations))]
    return float(np.percentile(estimates, 2.5))


def upstream_budget_sensitivity_rows(
    config: dict[str, Any],
    capacity_rows: list[dict[str, Any]],
    closed_loop_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    budget_cfg = config.get("upstream_budget", {}) or {}
    if not bool(budget_cfg.get("enabled", True)):
        return []
    cadences = budget_cfg.get("chunk_cadences_ms", {}) or {}
    assumed_upstream = [float(value) for value in budget_cfg.get("assumed_upstream_ms", [])]
    safety_fraction = float(budget_cfg.get("safety_margin_fraction", 0.2))
    required_load = int(config["simreaduntil"]["required_load_rps"])
    rows: list[dict[str, Any]] = []
    for profile_name, raw_profile in gpu_profiles(config).items():
        profile = {"name": profile_name, **raw_profile}
        closed_loop = [
            row
            for row in closed_loop_rows
            if row.get("gpu_profile") == profile_name
            and int(float(row.get("load_rps", 0) or 0)) == required_load
            and row.get("action_processing_mode") == "immediate"
            and _finite_float(row.get("p99_decision_latency_ms")) is not None
        ]
        exact_rate = [
            row
            for row in capacity_rows
            if row.get("gpu_profile") == profile_name
            and int(float(row.get("target_load_rps", 0) or 0)) == required_load
            and _finite_float(row.get("p99_decision_latency_ms")) is not None
        ]
        selected = closed_loop or exact_rate
        if not selected:
            continue
        source = "closed_loop_immediate_action_p99" if closed_loop else "exact_rate_controller_p99"
        virocatch_p99 = max(float(row["p99_decision_latency_ms"]) for row in selected)
        measured_gpu_name = next((str(row.get("measured_gpu_name", "")) for row in selected if row.get("measured_gpu_name")), "")
        for cadence_label, cadence_value in cadences.items():
            cadence_ms = float(cadence_value)
            safety_margin_ms = cadence_ms * safety_fraction
            max_upstream_budget_ms = cadence_ms - safety_margin_ms - virocatch_p99
            for assumed_ms in assumed_upstream:
                projected_total = virocatch_p99 + assumed_ms
                projected_remaining = cadence_ms - safety_margin_ms - projected_total
                rows.append(
                    {
                        "gpu_profile": profile_name,
                        "profile_label": profile.get("label", profile_name),
                        "result_type": profile.get("result_type", ""),
                        "measured_gpu_name": measured_gpu_name,
                        "required_load_rps": required_load,
                        "latency_source": source,
                        "virocatch_p99_ms": virocatch_p99,
                        "chunk_cadence_label": cadence_label,
                        "chunk_cadence_ms": cadence_ms,
                        "safety_margin_fraction": safety_fraction,
                        "safety_margin_ms": safety_margin_ms,
                        "max_upstream_budget_ms": max_upstream_budget_ms,
                        "assumed_upstream_ms": assumed_ms,
                        "projected_total_pipeline_ms": projected_total,
                        "projected_remaining_margin_ms": projected_remaining,
                        "scenario_pass": int(projected_remaining >= 0),
                    }
                )
    return rows


def summarize_realtime_readiness(config: dict[str, Any]) -> dict[str, str]:
    root = ensure_dir(realtime_root(config))
    legacy_capacity_rows: list[dict[str, Any]] = []
    for path in root.glob("capacity/*/load_*/replicate_*/realtime_run_summary.json"):
        legacy_capacity_rows.append(json.loads(path.read_text(encoding="utf-8")))
    capacity_rows: list[dict[str, Any]] = []
    for path in root.glob("controller_capacity/*/load_*/replicate_*/controller_capacity_summary.json"):
        capacity_rows.append(json.loads(path.read_text(encoding="utf-8")))
    closed_loop_rows: list[dict[str, Any]] = []
    for path in root.glob("action_audit/*/load_*/replicate_*/realtime_run_summary.json"):
        closed_loop_rows.append(json.loads(path.read_text(encoding="utf-8")))
    audit_outputs = audit_actions(config)
    action_audit_rows = _read_csv(Path(audit_outputs["action_audit_summary"]))
    biological_rows = _biological_rows(config)
    upstream_budget_rows = upstream_budget_sensitivity_rows(config, capacity_rows, closed_loop_rows)
    legacy_capacity_path = root / "capacity_run_summary.csv"
    capacity_path = root / "controller_capacity_summary.csv"
    biological_path = root / "biological_noninferiority.csv"
    upstream_budget_path = root / "upstream_budget_analysis.csv"
    readiness_path = root / "realtime_readiness_summary.csv"
    report_path = root / "realtime_readiness_report.md"
    _write_csv(legacy_capacity_path, legacy_capacity_rows, CAPACITY_FIELDS)
    _write_csv(capacity_path, capacity_rows, CONTROLLER_CAPACITY_FIELDS)
    _write_csv(biological_path, biological_rows, BIOLOGICAL_FIELDS)
    _write_csv(upstream_budget_path, upstream_budget_rows, UPSTREAM_BUDGET_FIELDS)
    required_load = int(config["simreaduntil"]["required_load_rps"])
    required_replicates = int(config["simreaduntil"]["capacity_replicates"])
    readiness: list[dict[str, Any]] = []
    for profile_name, raw_profile in gpu_profiles(config).items():
        profile = {"name": profile_name, **raw_profile}
        required = [
            row
            for row in capacity_rows
            if row["gpu_profile"] == profile_name and int(row["target_load_rps"]) == required_load
        ]
        headroom = [
            row for row in capacity_rows if row["gpu_profile"] == profile_name and int(row["target_load_rps"]) == 1400
        ]
        audits = [
            row
            for row in action_audit_rows
            if row["gpu_profile"] == profile_name
            and int(float(row.get("load_rps", 0) or 0)) == required_load
            and row.get("action_processing_mode") == "immediate"
        ]
        bio = [row for row in biological_rows if row["gpu_profile"] == profile_name]
        capacity_pass = int(len(required) == required_replicates and all(int(row["capacity_pass"]) for row in required))
        action_audit_pass = int(len(audits) == required_replicates and all(int(row["audit_pass"]) for row in audits))
        aef_ratios = [float(row["aef_auc_ratio"]) for row in bio if math.isfinite(float(row["aef_auc_ratio"]))]
        coverage_ratios = [float(row["coverage_ratio"]) for row in bio if math.isfinite(float(row["coverage_ratio"]))]
        lower = bootstrap_median_lower_ci(
            aef_ratios,
            int(config["biological"]["bootstrap_iterations"]),
            int(config["biological"]["bootstrap_seed"]),
        )
        median_aef = median(aef_ratios) if aef_ratios else float("nan")
        median_cov = median(coverage_ratios) if coverage_ratios else float("nan")
        biological_required = profile_name == str(config["biological"]["profile"])
        biological_pass = int(
            bool(bio)
            and median_aef >= float(config["biological"]["min_median_aef_auc_ratio"])
            and lower >= float(config["biological"]["min_bootstrap_lower_ci"])
            and median_cov >= float(config["biological"]["min_median_coverage_ratio"])
        )
        live_ready = int(bool(capacity_pass and action_audit_pass and (biological_pass if biological_required else True)))
        interpretation = (
            "Direct measured readiness result."
            if str(profile.get("result_type", "")).startswith("direct")
            else "Constrained GPU stress proxy; not a direct target-hardware throughput measurement."
        )
        readiness.append(
            {
                "gpu_profile": profile_name,
                "profile_label": profile.get("label", profile_name),
                "result_type": profile.get("result_type", ""),
                "required_load_rps": required_load,
                "required_replicates": required_replicates,
                "completed_required_replicates": len(required),
                "capacity_pass": capacity_pass,
                "action_audit_runs": len(audits),
                "action_audit_pass": action_audit_pass,
                "min_eligible_action_success_fraction": min(
                    [float(row["eligible_action_success_fraction"]) for row in audits] or [float("nan")]
                ),
                "max_unknown_actions": max([int(row["unknown_actions"]) for row in audits] or [0]),
                "worst_p99_decision_latency_ms": max([float(row["p99_decision_latency_ms"]) for row in required] or [float("nan")]),
                "worst_net_queue_growth": max([int(row["net_queue_growth"]) for row in required] or [0]),
                "worst_queue_slope_reads_per_second": max([float(row["queue_slope_reads_per_second"]) for row in required] or [float("nan")]),
                "min_action_success_fraction": min(
                    [float(row["eligible_action_success_fraction"]) for row in audits] or [float("nan")]
                ),
                "worst_p99_additional_bases": max([float(row["p99_additional_bases"]) for row in required] or [float("nan")]),
                "max_peak_gpu_memory_gb": max([float(row["peak_gpu_memory_gb"]) for row in required] or [float("nan")]),
                "headroom_1400_pass": int(bool(headroom) and all(int(row["capacity_pass"]) for row in headroom)),
                "biological_cases": len(bio),
                "median_aef_auc_ratio": median_aef,
                "aef_auc_ratio_bootstrap_lower_ci": lower,
                "median_coverage_ratio": median_cov,
                "biological_pass": biological_pass if biological_required else "",
                "live_ready": live_ready,
                "interpretation": interpretation,
            }
        )
    _write_csv(readiness_path, readiness, READINESS_FIELDS)
    report_path.write_text(
        _readiness_report(readiness, capacity_rows, action_audit_rows, biological_rows, upstream_budget_rows),
        encoding="utf-8",
    )
    return {
        "legacy_capacity_summary": str(legacy_capacity_path),
        "capacity_summary": str(capacity_path),
        **audit_outputs,
        "biological_noninferiority": str(biological_path),
        "upstream_budget_analysis": str(upstream_budget_path),
        "readiness_summary": str(readiness_path),
        "readiness_report": str(report_path),
    }


def _readiness_report(
    readiness: list[dict[str, Any]],
    capacity: list[dict[str, Any]],
    action_audits: list[dict[str, Any]],
    biological: list[dict[str, Any]],
    upstream_budget: list[dict[str, Any]],
) -> str:
    lines = [
        "# ViroCatch Real-Time Readiness Report",
        "",
        "This report separates exact-rate controller capacity from asynchronous closed-loop SimReadUntil action auditing.",
        "Constrained GPU profiles are stress proxies and are not labeled as measured target-hardware throughput.",
        "",
        "## Summary",
        "",
    ]
    for row in readiness:
        status = "READY" if int(row["live_ready"]) else "NOT READY / INCOMPLETE"
        lines.append(
            f"- {row['profile_label']}: **{status}**; required replicates "
            f"{row['completed_required_replicates']}/{row['required_replicates']}; "
            f"worst p99={_fmt(row['worst_p99_decision_latency_ms'])} ms; "
            f"queue growth={row['worst_net_queue_growth']}; "
            f"eligible-action success={_fmt(row['min_eligible_action_success_fraction'])}."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- A direct profile supports a hardware-specific readiness conclusion.",
            "- A constrained profile supports memory-risk and contention robustness only.",
            "- A live MinKNOW/Dorado experiment remains the final validation.",
            "",
            f"Exact-rate capacity runs summarized: {len(capacity)}.",
            f"Closed-loop action audits summarized: {len(action_audits)}.",
            f"Biological paired units summarized: {len(biological)}.",
        ]
    )
    lines.extend(_upstream_budget_report_lines(upstream_budget))
    return "\n".join(lines) + "\n"


def _upstream_budget_report_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "",
        "## Upstream/Basecalling Budget Sensitivity Analysis",
        "",
        "**This is an assumed-budget sensitivity analysis, not a basecalling measurement and not a readiness gate.**",
        "It estimates how much of each chunk cadence remains for raw-signal basecalling and other upstream "
        "readfish/Dorado processing after measured ViroCatch latency and a configured safety margin.",
        "The measured ViroCatch p99 already includes downstream queueing, mappy/minimap2, CNN fallback, "
        "and action submission/application after a basecalled chunk arrives.",
        "",
        "`maximum upstream budget = chunk cadence - safety margin - measured ViroCatch p99`",
        "",
        "The additive calculation is conservative because pipeline stages may overlap. A direct MinKNOW/Dorado "
        "coexecution experiment is still required to measure the actual integrated pipeline.",
        "",
    ]
    if not rows:
        lines.append("No upstream-budget rows were available.")
        return lines
    lines.extend(
        [
            "| profile | measured GPU | ViroCatch p99 source | ViroCatch p99 ms | chunk cadence | safety margin ms | maximum upstream budget ms | passing assumed upstream scenarios ms |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["gpu_profile"]), str(row["chunk_cadence_label"])), []).append(row)
    for selected in grouped.values():
        first = selected[0]
        passing = ", ".join(
            _fmt(row["assumed_upstream_ms"]) for row in selected if int(row["scenario_pass"])
        ) or "none"
        lines.append(
            f"| {first['profile_label']} | {first['measured_gpu_name']} | {first['latency_source']} | "
            f"{_fmt(first['virocatch_p99_ms'])} | {first['chunk_cadence_label']} "
            f"({_fmt(first['chunk_cadence_ms'])} ms) | {_fmt(first['safety_margin_ms'])} | "
            f"{_fmt(first['max_upstream_budget_ms'])} | {passing} |"
        )
    return lines


def plot_realtime_readiness(config: dict[str, Any]) -> dict[str, str]:
    root = realtime_root(config)
    legacy_capacity = _read_csv(root / "capacity_run_summary.csv")
    capacity = _read_csv(root / "controller_capacity_summary.csv")
    action_audits = _read_csv(root / "action_eligibility_audit_summary.csv")
    biological = _read_csv(root / "biological_noninferiority.csv")
    readiness = _read_csv(root / "realtime_readiness_summary.csv")
    if not capacity and not readiness:
        raise RuntimeError("No realtime-readiness summaries found. Run summarize first.")
    fig_dir = ensure_dir(root / "figures")
    plt = _import_matplotlib()
    outputs = {
        "fig1_latency_queue": str(_plot_latency_queue(capacity, fig_dir / "fig1_p99_latency_and_queue.png", plt, config)),
        "fig2_throughput_actions": str(
            _plot_throughput_actions(legacy_capacity, fig_dir / "fig2_legacy_closed_loop_throughput_and_actions.png", plt)
        ),
        "fig3_stage_decomposition": str(_plot_stage_decomposition(capacity, fig_dir / "fig3_latency_decomposition.png", plt)),
        "fig4_late_actions": str(_plot_late_actions(capacity, fig_dir / "fig4_late_actions_and_additional_bases.png", plt, config)),
        "fig5_biological_noninferiority": str(_plot_biological(biological, fig_dir / "fig5_biological_noninferiority.png", plt)),
        "fig6_readiness_matrix": str(_plot_readiness(readiness, fig_dir / "fig6_realtime_readiness_matrix.png", plt)),
        "fig7_target_achieved_rate": str(
            _plot_target_achieved_rate(capacity, fig_dir / "fig7_target_vs_achieved_decision_rate.png", plt)
        ),
        "fig8_action_outcomes": str(
            _plot_action_outcomes(action_audits, fig_dir / "fig8_action_outcome_decomposition.png", plt)
        ),
    }
    return outputs


def _plot_latency_queue(rows: list[dict[str, str]], path: Path, plt: Any, config: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    profiles = sorted({row["gpu_profile"] for row in rows})
    for profile in profiles:
        selected = sorted(
            [row for row in rows if row["gpu_profile"] == profile], key=lambda row: float(row["target_load_rps"])
        )
        axes[0].plot([float(row["target_load_rps"]) for row in selected], [float(row["p99_decision_latency_ms"]) for row in selected], marker="o", label=profile)
        axes[1].plot([float(row["target_load_rps"]) for row in selected], [float(row["net_queue_growth"]) for row in selected], marker="o", label=profile)
    axes[0].axhline(float(config["controller"]["p99_latency_threshold_ms"]), color="black", linestyle="--")
    axes[1].axhline(float(config["controller"]["max_queue_growth_reads"]), color="black", linestyle="--")
    axes[0].set(xlabel="input rate (chunks/s)", ylabel="p99 decision latency (ms)")
    axes[1].set(xlabel="input rate (chunks/s)", ylabel="net queue growth (chunks)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_throughput_actions(rows: list[dict[str, str]], path: Path, plt: Any) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    profiles = sorted({row["gpu_profile"] for row in rows})
    for profile in profiles:
        selected = sorted([row for row in rows if row["gpu_profile"] == profile], key=lambda row: float(row["load_rps"]))
        axes[0].plot([float(row["load_rps"]) for row in selected], [float(row["submitted_decisions"]) / max(float(row["duration_seconds"]), 1) for row in selected], marker="o", label=profile)
        axes[1].plot([float(row["load_rps"]) for row in selected], [float(row["action_success_fraction"]) for row in selected], marker="o", label=profile)
    axes[0].set(xlabel="input rate (chunks/s)", ylabel="submitted decisions/s")
    axes[1].set(xlabel="input rate (chunks/s)", ylabel="successful action fraction", ylim=(0, 1.02))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_stage_decomposition(rows: list[dict[str, str]], path: Path, plt: Any) -> Path:
    profiles = sorted({row["gpu_profile"] for row in rows})
    values = []
    for profile in profiles:
        selected = [row for row in rows if row["gpu_profile"] == profile]
        decisions = sum(float(row["processed_decisions"]) for row in selected)
        values.append(
            [
                sum(float(row["mapping_ms_total"]) for row in selected) / max(decisions, 1),
                sum(float(row["cnn_ms_total"]) for row in selected) / max(decisions, 1),
            ]
        )
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(profiles))
    for idx, label in enumerate(["persistent minimap2", "CNN fallback"]):
        heights = [row[idx] for row in values]
        ax.bar(profiles, heights, bottom=bottom, label=label)
        bottom += np.asarray(heights)
    ax.set_ylabel("mean time per decision (ms)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_late_actions(rows: list[dict[str, str]], path: Path, plt: Any, config: dict[str, Any]) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    selected = sorted(rows, key=lambda row: (row["gpu_profile"], float(row["target_load_rps"])))
    labels = [f"{row['gpu_profile']}\n{row['target_load_rps']}/s" for row in selected]
    values = [float(row["p99_additional_bases"]) for row in selected]
    ax.bar(labels, values)
    ax.axhline(float(config["controller"]["max_p99_additional_bases"]), color="black", linestyle="--")
    ax.set_ylabel("p99 estimated additional bases")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_biological(rows: list[dict[str, str]], path: Path, plt: Any) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if rows:
        labels = [row["ani_bin"] for row in rows]
        axes[0].bar(labels, [float(row["aef_auc_ratio"]) for row in rows])
        axes[1].bar(labels, [float(row["coverage_ratio"]) for row in rows])
    axes[0].axhline(0.95, color="black", linestyle="--")
    axes[1].axhline(0.95, color="black", linestyle="--")
    axes[0].set(ylabel="real-time / synchronous AEF AUC")
    axes[1].set(ylabel="real-time / synchronous spike coverage")
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_readiness(rows: list[dict[str, str]], path: Path, plt: Any) -> Path:
    fields = ["capacity_pass", "action_audit_pass", "headroom_1400_pass", "biological_pass", "live_ready"]
    matrix = np.asarray([[float(row.get(field, 0) or 0) for field in fields] for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(8, max(3, len(rows) * 0.65)))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(fields)), [field.replace("_", " ") for field in fields], rotation=25, ha="right")
    ax.set_yticks(range(len(rows)), [row["profile_label"] for row in rows])
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            ax.text(col_idx, row_idx, int(matrix[row_idx, col_idx]), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="pass")
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_target_achieved_rate(rows: list[dict[str, str]], path: Path, plt: Any) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    profiles = sorted({row["gpu_profile"] for row in rows})
    for profile in profiles:
        selected = sorted(
            [row for row in rows if row["gpu_profile"] == profile], key=lambda row: float(row["target_load_rps"])
        )
        ax.plot(
            [float(row["target_load_rps"]) for row in selected],
            [float(row["achieved_decision_rps"]) for row in selected],
            marker="o",
            label=profile,
        )
    targets = [float(row["target_load_rps"]) for row in rows]
    if targets:
        lower, upper = min(targets), max(targets)
        ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", label="target")
    ax.set(xlabel="target decision rate (chunks/s)", ylabel="achieved decision rate (chunks/s)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _plot_action_outcomes(rows: list[dict[str, str]], path: Path, plt: Any) -> Path:
    selected = sorted(rows, key=lambda row: (row.get("gpu_profile", ""), row.get("action_processing_mode", "")))
    labels = [f"{row['gpu_profile']}\n{row['action_processing_mode']}" for row in selected]
    fields = [
        ("successful_actions", "successful"),
        ("already_ineligible_at_submit", "already ineligible"),
        ("eligible_at_submit_but_missed", "eligible but missed"),
        ("unknown_actions", "unknown"),
    ]
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.2), 5))
    bottom = np.zeros(len(selected))
    for field, label in fields:
        values = np.asarray(
            [float(row.get(field, 0) or 0) / max(1.0, float(row.get("total_actions", 0) or 0)) for row in selected]
        )
        ax.bar(labels, values, bottom=bottom, label=label)
        bottom += values
    ax.set_ylabel("fraction of submitted actions")
    ax.set_ylim(0, 1.02)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save_fast_paper_figure(fig, path)


def _import_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _fmt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.3f}" if math.isfinite(number) else "NA"
