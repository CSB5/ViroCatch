from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Iterable

from .ani_fast_benchmark import _save_fast_paper_figure
from .simreaduntil_virocatch import (
    CLASSIFIER_MODE_LABELS,
    ViroCatchChunkDecider,
    _existing_plain_or_gzip,
    _load_minimap2_config_with_tool_overrides,
    _read_json_path,
    _read_tsv_path,
    apply_simreaduntil_cli_overrides,
    plot_simreaduntil_virocatch_outputs,
    run_simreaduntil_virocatch,
    simreaduntil_paths,
    virtual_mixed_read_records,
)
from .utils import ensure_dir, load_config


CASE_FIELDS = [
    "gpu_label",
    "case_label",
    "ani_bin",
    "spike_accession",
    "spike_species",
    "prevalence",
    "seed",
    "run_root",
    "final_aef",
    "control_spike_coverage",
    "virocatch_spike_coverage",
    "coverage_ratio_vs_control",
    "biological_pass",
]

TIMING_FIELDS = [
    "gpu_label",
    "case_label",
    "ani_bin",
    "spike_accession",
    "batch_size",
    "batch_index",
    "num_reads",
    "elapsed_ms",
    "ms_per_read",
    "reads_per_second",
    "fallback_fraction",
    "minimap2_positive_fraction",
    "peak_gpu_memory_gb",
    "cuda_oom",
]

QUEUE_FIELDS = [
    "gpu_label",
    "case_label",
    "streaming_load_rps",
    "max_batch_wait_ms",
    "streaming_seconds",
    "max_batch_size",
    "decisions",
    "batches",
    "p99_decision_latency_ms",
    "reads_per_second",
    "max_queue_depth_reads",
    "queue_growth_reads",
    "p99_latency_pass",
    "queue_pass",
]

QUEUE_TIME_FIELDS = [
    "gpu_label",
    "case_label",
    "streaming_load_rps",
    "max_batch_wait_ms",
    "time_seconds",
    "queue_depth_reads",
]

SUMMARY_FIELDS = [
    "gpu_label",
    "required_load_rps",
    "preferred_load_rps",
    "p99_decision_latency_ms",
    "p99_latency_pass",
    "max_queue_growth_reads",
    "queue_pass",
    "throughput_pass_288",
    "throughput_pass_576",
    "throughput_pass_1400",
    "throughput_pass",
    "preferred_throughput_pass",
    "peak_gpu_memory_gb",
    "memory_pass",
    "median_fallback_fraction",
    "biological_cases",
    "biological_cases_passed",
    "biological_pass",
    "live_ready",
]


def expected_live_decision_rates(
    *,
    ads_channels: int,
    total_channels: int,
    bp_per_second: float,
    chunk_bases: int,
) -> dict[str, float]:
    per_channel = float(bp_per_second) / max(1, int(chunk_bases))
    return {
        "half_flowcell": int(ads_channels) * per_channel,
        "full_flowcell": int(total_channels) * per_channel,
    }


def percentile(values: Iterable[float], q: float) -> float:
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not finite:
        return float("nan")
    if len(finite) == 1:
        return finite[0]
    rank = (len(finite) - 1) * q / 100.0
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return finite[low]
    weight = rank - low
    return finite[low] * (1.0 - weight) + finite[high] * weight


def live_proxy_root(config: dict[str, Any]) -> Path:
    return Path(config["outputs"]["root"])


def live_proxy_cases(config: dict[str, Any]) -> list[dict[str, Any]]:
    cases = list(config.get("cases", []) or [])
    if not cases:
        raise RuntimeError("Live-proxy config has no cases.")
    return cases


def _live_cfg(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("live_proxy", {}) or {})


def _csv_path(config: dict[str, Any], name: str) -> Path:
    return live_proxy_root(config) / name


def _gpu_csv_dir(config: dict[str, Any], gpu_label: str) -> Path:
    return live_proxy_root(config) / "gpu_outputs" / str(gpu_label)


def _case_run_root(config: dict[str, Any], case: dict[str, Any], gpu_label: str) -> Path:
    return live_proxy_root(config) / "runs" / str(gpu_label) / str(case["label"])


def _case_benchmark_root(config: dict[str, Any], case: dict[str, Any], gpu_label: str) -> Path:
    return live_proxy_root(config) / "benchmark" / str(gpu_label) / str(case["label"])


def _prepared_root(case: dict[str, Any]) -> Path:
    return Path(str(case["prepared_root"]))


def validate_live_proxy_cases(config: dict[str, Any]) -> None:
    for case in live_proxy_cases(config):
        prepared = _prepared_root(case)
        missing = [
            path
            for path in [
                prepared / "run_metadata.json",
                prepared / "spike_reads.fasta",
                prepared / "spike_reference.fasta",
            ]
            if not path.exists()
        ]
        if missing:
            raise RuntimeError(f"Missing prepared inputs for {case['label']}: {', '.join(map(str, missing))}")


def _base_case_config(
    config: dict[str, Any],
    case: dict[str, Any],
    *,
    output_root: Path,
    device: str | None,
) -> dict[str, Any]:
    base = load_config(config["base_config"])
    storage = dict(config.get("storage", {}) or {})
    if storage:
        base.setdefault("storage", {}).update(storage)
    base.setdefault("project", {})["seed"] = int(case.get("seed", base.get("project", {}).get("seed", 42)))
    base.setdefault("simreaduntil", {})["read_pool_shuffle_seed"] = int(case.get("seed", base.get("project", {}).get("seed", 42)))
    live_cfg = _live_cfg(config)
    if live_cfg.get("chunk_bases"):
        base["simreaduntil"]["chunk_bases"] = int(live_cfg["chunk_bases"])
    if live_cfg.get("bp_per_second"):
        base["simreaduntil"]["bp_per_second"] = float(live_cfg["bp_per_second"])
    base["simreaduntil"]["quiet_minimap2"] = True
    if device:
        base.setdefault("virocatch", {})["device"] = device
    return apply_simreaduntil_cli_overrides(
        base,
        classifier_mode="virocatch",
        output_root=str(output_root),
        prepared_root=str(_prepared_root(case)),
    )


def stage_live_proxy_bundle(config: dict[str, Any], bundle_dir: Path) -> dict[str, str]:
    ensure_dir(bundle_dir)
    validate_live_proxy_cases(config)
    paths = [
        "scripts/",
        "src/",
        "configs/simreaduntil_virocatch_ads_live_proxy_width896.yaml",
        "configs/simreaduntil_virocatch_hk_spikein_width896.yaml",
        "configs/minimap2_ani_checkv_fast_shortprefix_benchmark.yaml",
        "configs/train_ani_dna_cnn_oe_checkv_fast_stress_longrf_evalprefix_fastnoise_batch512_width896_100k.yaml",
        "outputs/ml_ani_checkv_fast/dna_oe_stress_longrf_evalprefix_fastnoise_batch512_width896_100k/",
        "results/minimap2_ani_checkv_fast_shortprefix_benchmark/minimap2_selected_params.csv",
        "data/minimap2_ani_checkv_fast_benchmark/indexes/sr_train_matched_k13_w5.mmi",
    ]
    paths.extend(str(case["prepared_root"]) + "/" for case in live_proxy_cases(config))
    paths.append(str(load_config(config["base_config"])["inputs"]["wastewater_fasta"]))

    manifest = bundle_dir / "transfer_manifest.txt"
    rsync_file = bundle_dir / "rsync_files.txt"
    readme = bundle_dir / "README_transfer.md"
    manifest.write_text("\n".join(paths) + "\n", encoding="utf-8")
    rsync_file.write_text("\n".join(paths) + "\n", encoding="utf-8")
    readme.write_text(
        "# ViroCatch ADS Live-Proxy Transfer Bundle\n\n"
        "Copy the files in `transfer_manifest.txt` to the same relative locations on the RTX host.\n"
        "The target environment must provide Python, Torch/CUDA, SimReadUntil, and minimap2.\n\n"
        "Example:\n\n"
        "```bash\n"
        "rsync -a --files-from=rsync_files.txt ./ user@target:/path/to/viral_classifier_v2/\n"
        "```\n",
        encoding="utf-8",
    )
    return {
        "bundle_manifest": str(manifest),
        "bundle_rsync_files": str(rsync_file),
        "bundle_readme": str(readme),
    }


def run_live_proxy_cases(
    config: dict[str, Any],
    *,
    device: str | None,
    gpu_label: str,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    validate_live_proxy_cases(config)
    outputs: dict[str, str] = {}
    for case in live_proxy_cases(config):
        run_root = _case_run_root(config, case, gpu_label)
        run_config = _base_case_config(config, case, output_root=run_root, device=device)
        run_outputs = run_simreaduntil_virocatch(
            run_config,
            force=force,
            skip_complete=not force,
            verbose=verbose,
        )
        outputs[f"{case['label']}_run_root"] = str(run_root)
        outputs.update({f"{case['label']}_{key}": value for key, value in run_outputs.items()})
        try:
            plot_simreaduntil_virocatch_outputs(run_config, force=force, verbose=verbose)
        except RuntimeError:
            if force:
                raise
    return outputs


def _sample_chunks(config: dict[str, Any], case: dict[str, Any], max_reads: int) -> list[tuple[int, str, str, str, int]]:
    base = load_config(config["base_config"])
    prepared = _prepared_root(case)
    metadata = _read_json_path(prepared / "run_metadata.json")
    wastewater_fasta = Path(str(metadata.get("wastewater_fasta") or base["inputs"]["wastewater_fasta"]))
    wastewater_reads = int(metadata.get("wastewater_reads", 0) or 0)
    chunk_bases = int(_live_cfg(config).get("chunk_bases", base.get("simreaduntil", {}).get("chunk_bases", 400)))
    seed = int(case.get("seed", metadata.get("seed", 42) or 42))
    out: list[tuple[int, str, str, str, int]] = []
    stream = virtual_mixed_read_records(wastewater_fasta, prepared / "spike_reads.fasta", wastewater_reads, seed)
    for idx, (read_id, sequence) in enumerate(stream):
        prefix = str(sequence or "")[:chunk_bases]
        if not prefix:
            continue
        out.append(((idx % 256) + 1, read_id, prefix, "", len(prefix)))
        if len(out) >= max_reads:
            break
    if not out:
        raise RuntimeError(f"No benchmark chunks sampled for {case['label']}")
    return out


def _cuda_peak_gb(decider: ViroCatchChunkDecider) -> float:
    torch = decider.torch
    device = decider.device
    if torch is None or device is None or getattr(device, "type", "") != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)


def _reset_cuda_peak(decider: ViroCatchChunkDecider) -> None:
    torch = decider.torch
    device = decider.device
    if torch is not None and device is not None and getattr(device, "type", "") == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)


def benchmark_live_proxy_decisions(
    config: dict[str, Any],
    *,
    device: str | None,
    gpu_label: str,
    streaming_loads: list[float] | None = None,
    max_batch_wait_ms: list[float] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    validate_live_proxy_cases(config)
    root = _gpu_csv_dir(config, gpu_label)
    ensure_dir(root)
    timing_path = root / "ads_live_proxy_timing.csv"
    queue_path = root / "ads_live_proxy_queue.csv"
    queue_time_path = root / "ads_live_proxy_queue_timeseries.csv"
    if any(path.exists() for path in [timing_path, queue_path, queue_time_path]) and not force:
        raise RuntimeError("Benchmark outputs already exist. Use --force to overwrite.")

    live_cfg = _live_cfg(config)
    batch_sizes = [int(value) for value in live_cfg.get("benchmark_batch_sizes", [1, 4, 8, 16, 32, 64, 128, 256])]
    batches_per_size = int(live_cfg.get("benchmark_batches_per_size", 3))
    max_reads = int(live_cfg.get("benchmark_max_reads_per_case", 8192))
    loads = streaming_loads or [float(value) for value in live_cfg.get("streaming_loads", [288, 576, 700, 1400])]
    waits = max_batch_wait_ms or [float(value) for value in live_cfg.get("max_batch_wait_ms", [5, 10])]
    seconds = float(live_cfg.get("streaming_simulation_seconds", 60))
    max_batch = int(live_cfg.get("streaming_max_batch_size", max(batch_sizes)))
    p99_threshold = float(live_cfg.get("p99_latency_threshold_ms", 200))
    queue_limit = int(live_cfg.get("max_queue_growth_reads", 50))

    timing_rows: list[dict[str, Any]] = []
    queue_rows: list[dict[str, Any]] = []
    queue_time_rows: list[dict[str, Any]] = []

    for case in live_proxy_cases(config):
        bench_root = _case_benchmark_root(config, case, gpu_label)
        bench_config = _base_case_config(config, case, output_root=bench_root, device=device)
        minimap2_config = _load_minimap2_config_with_tool_overrides(bench_config)
        ml_config = load_config(bench_config["inputs"]["ml_config"])
        checkpoint = Path(bench_config["inputs"]["checkpoint"])
        decider = ViroCatchChunkDecider(bench_config, minimap2_config, ml_config, checkpoint, verbose=verbose)
        chunks = _sample_chunks(config, case, max_reads)
        service_ms: dict[int, list[float]] = defaultdict(list)
        offset = 0
        for batch_size in batch_sizes:
            for batch_index in range(batches_per_size):
                batch = [chunks[(offset + item) % len(chunks)] for item in range(batch_size)]
                offset += batch_size
                cuda_oom = 0
                _reset_cuda_peak(decider)
                start = time.perf_counter()
                try:
                    decisions = decider.decide(batch)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    decisions = []
                    cuda_oom = 1
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                peak_gb = _cuda_peak_gb(decider)
                service_ms[batch_size].append(elapsed_ms)
                fallback = sum(1 for decision in decisions if decision.decision_stage == "cnn")
                mm_pos = sum(1 for decision in decisions if decision.minimap2_decision)
                timing_rows.append(
                    {
                        "gpu_label": gpu_label,
                        "case_label": case["label"],
                        "ani_bin": case["ani_bin"],
                        "spike_accession": case["spike_accession"],
                        "batch_size": batch_size,
                        "batch_index": batch_index,
                        "num_reads": len(batch),
                        "elapsed_ms": f"{elapsed_ms:.6f}",
                        "ms_per_read": f"{elapsed_ms / max(1, len(batch)):.6f}",
                        "reads_per_second": f"{1000.0 * len(batch) / max(elapsed_ms, 1e-9):.6f}",
                        "fallback_fraction": f"{fallback / max(1, len(decisions)):.8f}" if decisions else "",
                        "minimap2_positive_fraction": f"{mm_pos / max(1, len(decisions)):.8f}" if decisions else "",
                        "peak_gpu_memory_gb": f"{peak_gb:.6f}",
                        "cuda_oom": cuda_oom,
                    }
                )
        median_service = {size: median(values) for size, values in service_ms.items() if values}
        for load in loads:
            for wait in waits:
                summary, timepoints = simulate_streaming_queue(
                    median_service,
                    load_rps=float(load),
                    max_batch_wait_ms=float(wait),
                    seconds=seconds,
                    max_batch_size=max_batch,
                    p99_latency_threshold_ms=p99_threshold,
                    max_queue_growth_reads=queue_limit,
                )
                queue_rows.append(
                    {
                        "gpu_label": gpu_label,
                        "case_label": case["label"],
                        **summary,
                    }
                )
                for point in timepoints:
                    queue_time_rows.append(
                        {
                            "gpu_label": gpu_label,
                            "case_label": case["label"],
                            "streaming_load_rps": f"{float(load):.3f}",
                            "max_batch_wait_ms": f"{float(wait):.3f}",
                            **point,
                        }
                    )

    _write_csv(timing_path, timing_rows, TIMING_FIELDS)
    _write_csv(queue_path, queue_rows, QUEUE_FIELDS)
    _write_csv(queue_time_path, queue_time_rows, QUEUE_TIME_FIELDS)
    return {
        "timing_csv": str(timing_path),
        "queue_csv": str(queue_path),
        "queue_timeseries_csv": str(queue_time_path),
    }


def _service_time_for_batch(service_ms_by_size: dict[int, float], batch_size: int) -> float:
    if not service_ms_by_size:
        raise RuntimeError("No measured service times available for queue simulation.")
    for size in sorted(service_ms_by_size):
        if size >= batch_size:
            return float(service_ms_by_size[size])
    largest = max(service_ms_by_size)
    return float(service_ms_by_size[largest]) * batch_size / max(1, largest)


def simulate_streaming_queue(
    service_ms_by_size: dict[int, float],
    *,
    load_rps: float,
    max_batch_wait_ms: float,
    seconds: float,
    max_batch_size: int,
    p99_latency_threshold_ms: float,
    max_queue_growth_reads: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    decisions = max(1, int(round(float(load_rps) * float(seconds))))
    arrival_interval = 1.0 / max(float(load_rps), 1e-9)
    wait_s = float(max_batch_wait_ms) / 1000.0
    arrivals = [idx * arrival_interval for idx in range(decisions)]
    available_at = 0.0
    latencies_ms: list[float] = []
    timepoints: list[dict[str, Any]] = []
    idx = 0
    batches = 0
    max_depth = 0
    while idx < decisions:
        first_arrival = arrivals[idx]
        release_time = first_arrival + wait_s
        end = idx
        while end < decisions and end - idx < max_batch_size and arrivals[end] <= release_time:
            end += 1
        batch_size = max(1, end - idx)
        service_s = _service_time_for_batch(service_ms_by_size, batch_size) / 1000.0
        start = max(available_at, release_time)
        finish = start + service_s
        for arrival in arrivals[idx:end]:
            latencies_ms.append((finish - arrival) * 1000.0)
        available_at = finish
        batches += 1
        arrived_by_finish = min(decisions, int(math.floor(finish * float(load_rps))) + 1)
        queue_depth = max(0, arrived_by_finish - end)
        max_depth = max(max_depth, queue_depth)
        timepoints.append(
            {
                "time_seconds": f"{finish:.6f}",
                "queue_depth_reads": queue_depth,
            }
        )
        idx = end
    queue_growth = max(0, int(round(max(0.0, available_at - float(seconds)) * float(load_rps))))
    p99 = percentile(latencies_ms, 99)
    total_runtime = max(float(seconds), available_at)
    reads_per_second = decisions / max(total_runtime, 1e-9)
    return (
        {
            "streaming_load_rps": f"{float(load_rps):.3f}",
            "max_batch_wait_ms": f"{float(max_batch_wait_ms):.3f}",
            "streaming_seconds": f"{float(seconds):.3f}",
            "max_batch_size": int(max_batch_size),
            "decisions": decisions,
            "batches": batches,
            "p99_decision_latency_ms": f"{p99:.6f}",
            "reads_per_second": f"{reads_per_second:.6f}",
            "max_queue_depth_reads": max_depth,
            "queue_growth_reads": queue_growth,
            "p99_latency_pass": int(p99 <= float(p99_latency_threshold_ms)),
            "queue_pass": int(queue_growth <= int(max_queue_growth_reads)),
        },
        timepoints,
    )


def summarize_live_proxy(config: dict[str, Any]) -> dict[str, str]:
    root = live_proxy_root(config)
    ensure_dir(root)
    cases_path = _csv_path(config, "ads_live_proxy_cases.csv")
    summary_path = _csv_path(config, "ads_live_proxy_summary.csv")
    report_path = _csv_path(config, "ads_live_proxy_report.md")
    timing_path = _csv_path(config, "ads_live_proxy_timing.csv")
    queue_path = _csv_path(config, "ads_live_proxy_queue.csv")
    queue_time_path = _csv_path(config, "ads_live_proxy_queue_timeseries.csv")
    case_rows = _case_summary_rows(config)
    _write_csv(cases_path, case_rows, CASE_FIELDS)
    timing_rows = _collect_gpu_csv(config, "ads_live_proxy_timing.csv")
    queue_rows = _collect_gpu_csv(config, "ads_live_proxy_queue.csv")
    queue_time_rows = _collect_gpu_csv(config, "ads_live_proxy_queue_timeseries.csv")
    _write_csv(timing_path, timing_rows, TIMING_FIELDS)
    _write_csv(queue_path, queue_rows, QUEUE_FIELDS)
    _write_csv(queue_time_path, queue_time_rows, QUEUE_TIME_FIELDS)
    summary_rows = _summary_rows(config, timing_rows, queue_rows, case_rows)
    _write_csv(summary_path, summary_rows, SUMMARY_FIELDS)
    _write_report(report_path, summary_rows, case_rows)
    return {
        "cases_csv": str(cases_path),
        "timing_csv": str(timing_path),
        "queue_csv": str(queue_path),
        "queue_timeseries_csv": str(queue_time_path),
        "summary_csv": str(summary_path),
        "report_md": str(report_path),
    }


def _case_summary_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    live_cfg = _live_cfg(config)
    min_aef = float(live_cfg.get("biological_min_aef", 1.0))
    min_coverage_ratio = float(live_cfg.get("biological_min_coverage_ratio", 1.0))
    for gpu_dir in sorted((live_proxy_root(config) / "runs").glob("*")) if (live_proxy_root(config) / "runs").exists() else []:
        gpu_label = gpu_dir.name
        for case in live_proxy_cases(config):
            run_root = _case_run_root(config, case, gpu_label)
            enrichment_path = run_root / "enrichment_over_time.csv"
            coverage_path = run_root / "coverage_summary.csv"
            if not enrichment_path.exists() or not coverage_path.exists():
                continue
            enrichment = _read_csv(enrichment_path)
            coverage = _read_csv(coverage_path)
            treatment_rows = [row for row in enrichment if row.get("condition") == "ViroCatch" and row.get("absolute_enrichment_vs_control") not in {"", None}]
            final_aef = float(treatment_rows[-1]["absolute_enrichment_vs_control"]) if treatment_rows else float("nan")
            cov_by_condition = {row["condition"]: float(row.get("mean_coverage", 0) or 0) for row in coverage}
            control_cov = cov_by_condition.get("control", 0.0)
            viro_cov = cov_by_condition.get("ViroCatch", 0.0)
            ratio = float("inf") if control_cov == 0 and viro_cov > 0 else viro_cov / control_cov if control_cov > 0 else 0.0
            biological_pass = int(final_aef > min_aef and ratio > min_coverage_ratio)
            rows.append(
                {
                    "gpu_label": gpu_label,
                    "case_label": case["label"],
                    "ani_bin": case["ani_bin"],
                    "spike_accession": case["spike_accession"],
                    "spike_species": case["spike_species"],
                    "prevalence": case["prevalence"],
                    "seed": case["seed"],
                    "run_root": str(run_root),
                    "final_aef": _fmt_float(final_aef),
                    "control_spike_coverage": f"{control_cov:.6f}",
                    "virocatch_spike_coverage": f"{viro_cov:.6f}",
                    "coverage_ratio_vs_control": "inf" if math.isinf(ratio) else f"{ratio:.6f}",
                    "biological_pass": biological_pass,
                }
            )
    return rows


def _summary_rows(
    config: dict[str, Any],
    timing_rows: list[dict[str, str]],
    queue_rows: list[dict[str, str]],
    case_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    live_cfg = _live_cfg(config)
    required = float(live_cfg.get("required_load_rps", 576))
    preferred = float(live_cfg.get("preferred_load_rps", 1400))
    memory_limit = float(live_cfg.get("memory_limit_gb", 16))
    gpu_labels = sorted({row.get("gpu_label", "") for row in timing_rows + queue_rows + case_rows if row.get("gpu_label")})
    out: list[dict[str, Any]] = []
    for gpu in gpu_labels:
        gpu_timing = [row for row in timing_rows if row.get("gpu_label") == gpu]
        gpu_queue = [row for row in queue_rows if row.get("gpu_label") == gpu]
        gpu_cases = [row for row in case_rows if row.get("gpu_label") == gpu]
        peak_mem = max([float(row.get("peak_gpu_memory_gb", 0) or 0) for row in gpu_timing] or [0.0])
        cuda_oom = any(int(float(row.get("cuda_oom", 0) or 0)) for row in gpu_timing)
        fallback_values = [float(row["fallback_fraction"]) for row in gpu_timing if row.get("fallback_fraction") not in {"", None}]
        load_pass: dict[int, bool] = {}
        for load in [288, 576, 1400]:
            load_rows = [row for row in gpu_queue if round(float(row.get("streaming_load_rps", 0) or 0)) == load]
            load_pass[load] = any(_queue_row_passes(row) for row in load_rows)
        required_rows = [row for row in gpu_queue if round(float(row.get("streaming_load_rps", 0) or 0)) == round(required)]
        best_required = min(required_rows, key=lambda row: float(row.get("p99_decision_latency_ms", "inf") or "inf"), default={})
        p99 = float(best_required.get("p99_decision_latency_ms", "nan") or "nan")
        max_growth = max([int(float(row.get("queue_growth_reads", 0) or 0)) for row in required_rows] or [0])
        p99_pass = int(bool(best_required) and int(float(best_required.get("p99_latency_pass", 0) or 0)) == 1)
        queue_pass = int(bool(required_rows) and any(int(float(row.get("queue_pass", 0) or 0)) == 1 for row in required_rows))
        memory_pass = int((peak_mem <= memory_limit) and not cuda_oom)
        bio_cases = len(gpu_cases)
        bio_passed = sum(int(float(row.get("biological_pass", 0) or 0)) for row in gpu_cases)
        biological_pass = int(bio_cases > 0 and bio_passed >= max(1, math.ceil(0.6 * bio_cases)))
        throughput_pass = int(load_pass.get(576, False))
        preferred_pass = int(load_pass.get(1400, False))
        live_ready = int(bool(p99_pass and queue_pass and throughput_pass and memory_pass and biological_pass))
        out.append(
            {
                "gpu_label": gpu,
                "required_load_rps": f"{required:.3f}",
                "preferred_load_rps": f"{preferred:.3f}",
                "p99_decision_latency_ms": _fmt_float(p99),
                "p99_latency_pass": p99_pass,
                "max_queue_growth_reads": max_growth,
                "queue_pass": queue_pass,
                "throughput_pass_288": int(load_pass.get(288, False)),
                "throughput_pass_576": int(load_pass.get(576, False)),
                "throughput_pass_1400": int(load_pass.get(1400, False)),
                "throughput_pass": throughput_pass,
                "preferred_throughput_pass": preferred_pass,
                "peak_gpu_memory_gb": f"{peak_mem:.6f}",
                "memory_pass": memory_pass,
                "median_fallback_fraction": f"{median(fallback_values):.8f}" if fallback_values else "",
                "biological_cases": bio_cases,
                "biological_cases_passed": bio_passed,
                "biological_pass": biological_pass,
                "live_ready": live_ready,
            }
        )
    return out


def _queue_row_passes(row: dict[str, str]) -> bool:
    return int(float(row.get("p99_latency_pass", 0) or 0)) == 1 and int(float(row.get("queue_pass", 0) or 0)) == 1


def _write_report(path: Path, summary_rows: list[dict[str, Any]], case_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# ViroCatch Live-ADS Proxy Report",
        "",
        "This report treats SimReadUntil as a live nanopore adaptive-sampling proxy.",
        "Readiness uses p99 decision latency only; p95 is not used as a pass/fail threshold.",
        "",
        "## Summary",
        "",
    ]
    if not summary_rows:
        lines.append("No GPU benchmark rows were available yet.")
    for row in summary_rows:
        status = "PASS" if int(row.get("live_ready", 0)) else "NEEDS REVIEW"
        lines.extend(
            [
                f"- {row['gpu_label']}: {status}; p99={row['p99_decision_latency_ms']} ms; "
                f"queue growth={row['max_queue_growth_reads']} reads; peak memory={row['peak_gpu_memory_gb']} GB; "
                f"biological cases passed={row['biological_cases_passed']}/{row['biological_cases']}.",
            ]
        )
    lines.extend(
        [
            "",
            "## Criteria",
            "",
            "- p99 decision latency <= 200 ms.",
            "- Queue growth <= 50 reads at the required 576 decisions/s load.",
            "- Sustains 288 and 576 decisions/s; 1400 decisions/s is preferred headroom.",
            "- Peak GPU memory <= 16 GB and no CUDA OOM.",
            "- SimReadUntil biological sanity: AEF > 1 and spike coverage above control in most cases.",
            "",
            "## Case Count",
            "",
            f"- Case rows summarized: {len(case_rows)}",
        ]
    )
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_live_proxy(config: dict[str, Any]) -> dict[str, str]:
    summarize_live_proxy(config)
    fig_dir = ensure_dir(live_proxy_root(config) / "figures")
    plt = _import_matplotlib()
    outputs = {
        "fig1_live_proxy_enrichment_five_cases": str(_plot_enrichment_five_cases(config, fig_dir / "fig1_live_proxy_enrichment_five_cases.png", plt)),
        "fig2_p99_decision_latency_by_gpu": str(_plot_p99_latency(config, fig_dir / "fig2_p99_decision_latency_by_gpu.png", plt)),
        "fig3_throughput_margin_by_gpu": str(_plot_throughput_margin(config, fig_dir / "fig3_throughput_margin_by_gpu.png", plt)),
        "fig4_queue_depth_over_time": str(_plot_queue_depth(config, fig_dir / "fig4_queue_depth_over_time.png", plt)),
        "fig5_gpu_memory_and_fallback_fraction": str(_plot_memory_fallback(config, fig_dir / "fig5_gpu_memory_and_fallback_fraction.png", plt)),
        "fig6_live_ads_readiness_matrix": str(_plot_readiness_matrix(config, fig_dir / "fig6_live_ads_readiness_matrix.png", plt)),
    }
    return outputs


def _plot_enrichment_five_cases(config: dict[str, Any], output: Path, plt: Any) -> Path:
    fig, axes = plt.subplots(1, len(live_proxy_cases(config)), figsize=(16.0, 3.6), sharey=True)
    if len(live_proxy_cases(config)) == 1:
        axes = [axes]
    for ax, case in zip(axes, live_proxy_cases(config)):
        plotted = False
        for gpu_dir in sorted((live_proxy_root(config) / "runs").glob("*")) if (live_proxy_root(config) / "runs").exists() else []:
            path = _case_run_root(config, case, gpu_dir.name) / "enrichment_over_time.csv"
            if not path.exists():
                continue
            rows = [row for row in _read_csv(path) if row.get("condition") == "ViroCatch" and row.get("absolute_enrichment_vs_control")]
            if not rows:
                continue
            ax.plot([float(row["time_bin"]) / 60.0 for row in rows], [float(row["absolute_enrichment_vs_control"]) for row in rows], label=gpu_dir.name)
            plotted = True
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{case['ani_bin']}\n{case['spike_accession']}", fontsize=11)
        ax.set_xlabel("time (min)")
        ax.grid(True, alpha=0.25)
        if not plotted:
            ax.text(0.5, 0.5, "not run", ha="center", va="center", transform=ax.transAxes)
    axes[0].set_ylabel("AEF vs control")
    axes[-1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_p99_latency(config: dict[str, Any], output: Path, plt: Any) -> Path:
    rows = _read_csv_if_exists(_csv_path(config, "ads_live_proxy_queue.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    by_gpu: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_gpu[row["gpu_label"]][float(row["streaming_load_rps"])].append(float(row["p99_decision_latency_ms"]))
    for gpu, by_load in sorted(by_gpu.items()):
        loads = sorted(by_load)
        values = [median(by_load[load]) for load in loads]
        ax.plot(loads, values, marker="o", label=gpu)
    ax.axhline(float(_live_cfg(config).get("p99_latency_threshold_ms", 200)), color="red", linestyle="--", linewidth=1.4, label="p99 threshold")
    ax.set_xlabel("streaming load (decisions/s)")
    ax.set_ylabel("p99 decision latency (ms)")
    ax.set_title("Live-proxy p99 decision latency")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_throughput_margin(config: dict[str, Any], output: Path, plt: Any) -> Path:
    rows = _read_csv_if_exists(_csv_path(config, "ads_live_proxy_summary.csv"))
    labels = [row["gpu_label"] for row in rows]
    required = [int(row.get("throughput_pass_576", 0) or 0) for row in rows]
    preferred = [int(row.get("throughput_pass_1400", 0) or 0) for row in rows]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    x = list(range(len(labels)))
    ax.bar([idx - 0.18 for idx in x], required, width=0.36, label="576 decisions/s")
    ax.bar([idx + 0.18 for idx in x], preferred, width=0.36, label="1400 decisions/s")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("pass")
    ax.set_title("Throughput readiness")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_queue_depth(config: dict[str, Any], output: Path, plt: Any) -> Path:
    rows = _read_csv_if_exists(_csv_path(config, "ads_live_proxy_queue_timeseries.csv"))
    required = float(_live_cfg(config).get("required_load_rps", 576))
    rows = [row for row in rows if round(float(row.get("streaming_load_rps", 0) or 0)) == round(required)]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    by_gpu_wait: dict[tuple[str, str], dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["gpu_label"], row["max_batch_wait_ms"])
        by_gpu_wait[key][float(row["time_seconds"])].append(float(row["queue_depth_reads"]))
    for (gpu, wait), by_time in sorted(by_gpu_wait.items()):
        times = sorted(by_time)
        ax.plot(times, [median(by_time[t]) for t in times], label=f"{gpu}, wait={float(wait):g} ms")
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("queue depth (reads)")
    ax.set_title(f"Queue depth at {required:g} decisions/s")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_memory_fallback(config: dict[str, Any], output: Path, plt: Any) -> Path:
    rows = _read_csv_if_exists(_csv_path(config, "ads_live_proxy_summary.csv"))
    labels = [row["gpu_label"] for row in rows]
    memory = [float(row.get("peak_gpu_memory_gb", 0) or 0) for row in rows]
    fallback = [float(row.get("median_fallback_fraction", 0) or 0) for row in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.2))
    ax1.bar(labels, memory, color="#0072B2")
    ax1.axhline(float(_live_cfg(config).get("memory_limit_gb", 16)), color="red", linestyle="--", linewidth=1.2)
    ax1.set_ylabel("peak GPU memory (GB)")
    ax1.set_title("GPU memory")
    ax1.grid(True, axis="y", alpha=0.25)
    ax2.bar(labels, fallback, color="#009E73")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("CNN fallback fraction")
    ax2.set_title("Hybrid fallback workload")
    ax2.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_readiness_matrix(config: dict[str, Any], output: Path, plt: Any) -> Path:
    rows = _read_csv_if_exists(_csv_path(config, "ads_live_proxy_summary.csv"))
    cols = [
        ("p99_latency_pass", "p99"),
        ("queue_pass", "queue"),
        ("throughput_pass_288", "288/s"),
        ("throughput_pass_576", "576/s"),
        ("throughput_pass_1400", "1400/s"),
        ("memory_pass", "memory"),
        ("biological_pass", "AEF"),
        ("live_ready", "ready"),
    ]
    data = [[int(float(row.get(key, 0) or 0)) for key, _label in cols] for row in rows]
    fig, ax = plt.subplots(figsize=(8.4, max(2.8, 0.55 * len(rows) + 1.8)))
    if data:
        ax.imshow(data, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([label for _key, label in cols], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["gpu_label"] for row in rows])
    for y, row_values in enumerate(data):
        for x, value in enumerate(row_values):
            ax.text(x, y, "pass" if value else "fail", ha="center", va="center", fontsize=10)
    ax.set_title("Live-ADS readiness matrix")
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _import_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for live-proxy plotting.") from exc
    return plt


def _read_csv_if_exists(path: Path) -> list[dict[str, str]]:
    return _read_csv(path) if path.exists() else []


def _collect_gpu_csv(config: dict[str, Any], filename: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    gpu_root = live_proxy_root(config) / "gpu_outputs"
    if gpu_root.exists():
        for path in sorted(gpu_root.glob(f"*/{filename}")):
            rows.extend(_read_csv(path))
    root_path = _csv_path(config, filename)
    if not rows and root_path.exists():
        rows.extend(_read_csv(root_path))
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _fmt_float(value: float) -> str:
    if math.isnan(value):
        return ""
    if math.isinf(value):
        return "inf"
    return f"{value:.6f}"
