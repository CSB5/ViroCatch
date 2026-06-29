from __future__ import annotations

import bisect
import csv
import math
import re
import time
from contextlib import nullcontext as _nullcontext
from pathlib import Path
from typing import Any, Iterable

from .ml_ani_benchmark import AniBinaryLightningModule, _dataset_rows
from .ml_features import tensorize_batch
from .utils import ensure_dir, load_config


BRANCH_TIMING_BATCH_SIZES = {1, 128}


LATENCY_BENCHMARK_FIELDS = [
    "mode",
    "model",
    "config",
    "checkpoint",
    "dataset",
    "prefix_length",
    "batch_size",
    "streaming_load_rps",
    "expected_live_rate_rps",
    "load_multiplier",
    "max_batch_wait_ms",
    "streaming_max_batch_size",
    "simulation_seconds",
    "num_reads",
    "num_batches",
    "num_bases",
    "device",
    "measured_gpu_name",
    "gpu_memory_total_gb",
    "torch_dtype_used",
    "dtype_was_downcast",
    "feature_extraction_seconds",
    "model_forward_seconds",
    "total_seconds",
    "feature_extraction_ms_per_read",
    "model_forward_ms_per_read",
    "gpu_inference_ms",
    "dna_branch_forward_ms_per_read",
    "protein_branch_forward_ms_per_read",
    "fusion_head_forward_ms_per_read",
    "end_to_end_ms_incl_preprocessing",
    "batch_wait_ms_per_read",
    "total_decision_ms_per_read",
    "batch_processing_ms",
    "reads_per_second",
    "bases_per_second",
    "p50_decision_latency_ms",
    "p95_decision_latency_ms",
    "p99_decision_latency_ms",
    "max_queue_depth",
    "queue_growth_reads",
    "gpu_memory_gb",
    "cuda_oom",
    "max_feasible_batch_size",
    "effective_streaming_max_batch_size",
    "effective_model_input_length",
    "passes_latency_100_200",
    "passes_stable_queue",
    "passes_2x_expected_throughput",
    "adaptive_ready_at_2x",
    "validation_recall_mean",
]


def benchmark_adaptive_sampling_latency(
    config_paths: list[str | Path],
    checkpoint_paths: list[str | Path],
    dataset: str,
    prefix_lengths: list[int],
    batch_sizes: list[int],
    streaming_loads: list[float],
    max_batch_wait_ms_values: list[float],
    output: str | Path,
    *,
    device: str | None = None,
    max_reads_per_prefix: int = 2048,
    warmup_batches: int = 2,
    expected_live_rate_rps: float = 1000.0,
    streaming_simulation_seconds: float = 10.0,
    streaming_max_batch_size: int = 32,
    minimap2_speed_csv: str | Path | None = "results/minimap2_ani_checkv_fast_shortprefix_benchmark/minimap2_operational_speed.csv",
    plot: bool = False,
) -> dict[str, str]:
    if len(config_paths) != len(checkpoint_paths):
        raise ValueError("--configs and --checkpoints must contain the same number of entries")
    all_rows: list[dict[str, Any]] = []
    for config_path, checkpoint_path in zip(config_paths, checkpoint_paths):
        config = load_config(config_path)
        label = _model_label(config, config_path)
        print(f"[adaptive-latency] Benchmarking {label}", flush=True)
        micro_rows = _microbenchmark_model(
            config,
            checkpoint_path,
            label,
            str(config_path),
            dataset,
            prefix_lengths,
            batch_sizes,
            device=device,
            max_reads_per_prefix=max_reads_per_prefix,
            warmup_batches=warmup_batches,
        )
        all_rows.extend(micro_rows)
        all_rows.extend(
            _streaming_rows_from_microbenchmarks(
                micro_rows,
                streaming_loads=streaming_loads,
                max_batch_wait_ms_values=max_batch_wait_ms_values,
                expected_live_rate_rps=expected_live_rate_rps,
                simulation_seconds=streaming_simulation_seconds,
                streaming_max_batch_size=streaming_max_batch_size,
                validation_recall_mean=_best_validation_recall_mean(config),
            )
        )
    all_rows.extend(_minimap2_reference_rows(minimap2_speed_csv, dataset, expected_live_rate_rps))
    output_path = Path(output)
    _write_csv(output_path, all_rows, LATENCY_BENCHMARK_FIELDS)
    outputs = {"latency_benchmark": str(output_path)}
    if plot:
        outputs.update(_plot_latency_outputs(output_path))
    return outputs


def simulate_streaming_latency(
    *,
    model: str,
    config: str,
    checkpoint: str,
    dataset: str,
    prefix_length: int,
    load_rps: float,
    expected_live_rate_rps: float,
    max_batch_wait_ms: float,
    streaming_max_batch_size: int,
    simulation_seconds: float,
    timing_by_batch_size: dict[int, dict[str, float]],
    num_bases_per_read: float,
    device: str,
    gpu_memory_gb: float,
    measured_gpu_name: str = "",
    gpu_memory_total_gb: float = 0.0,
    torch_dtype_used: str = "",
    dtype_was_downcast: bool = False,
    max_feasible_batch_size: int = 0,
    effective_streaming_max_batch_size: int | None = None,
    effective_model_input_length: int | None = None,
    validation_recall_mean: float | None = None,
) -> dict[str, Any]:
    if load_rps <= 0:
        raise ValueError("load_rps must be positive")
    if streaming_max_batch_size <= 0:
        raise ValueError("streaming_max_batch_size must be positive")
    effective_streaming_max_batch_size = effective_streaming_max_batch_size or streaming_max_batch_size
    num_reads = max(1, int(round(load_rps * simulation_seconds)))
    arrivals = [index / load_rps for index in range(num_reads)]
    read_index = 0
    available_at = 0.0
    latencies_ms: list[float] = []
    wait_ms_values: list[float] = []
    feature_ms_total = 0.0
    forward_ms_total = 0.0
    processing_ms_total = 0.0
    max_queue_depth = 0
    batch_count = 0
    wait_s = max_batch_wait_ms / 1000.0

    while read_index < num_reads:
        first_arrival = arrivals[read_index]
        deadline = first_arrival + wait_s
        end_index = read_index + 1
        while end_index < num_reads and end_index - read_index < effective_streaming_max_batch_size and arrivals[end_index] <= deadline:
            end_index += 1
        full_batch = end_index - read_index >= effective_streaming_max_batch_size
        batch_release = arrivals[end_index - 1] if full_batch else deadline
        start_time = max(available_at, batch_release)
        batch_size = end_index - read_index
        timing = _timing_for_batch_size(timing_by_batch_size, batch_size)
        processing_seconds = timing["batch_processing_ms"] / 1000.0
        end_time = start_time + processing_seconds
        arrived_by_start = bisect.bisect_right(arrivals, start_time)
        max_queue_depth = max(max_queue_depth, max(0, arrived_by_start - read_index))
        processing_ms = processing_seconds * 1000.0
        for arrival in arrivals[read_index:end_index]:
            latencies_ms.append(processing_ms)
            wait_ms_values.append(max(0.0, (start_time - arrival) * 1000.0))
        feature_ms_total += timing["feature_batch_ms"]
        forward_ms_total += timing["forward_batch_ms"]
        processing_ms_total += timing["batch_processing_ms"]
        batch_count += 1
        read_index = end_index
        available_at = end_time

    finish_time = available_at
    sustained_rps = num_reads / finish_time if finish_time > 0 else 0.0
    backlog_finish_time = max(0.0, finish_time - wait_s)
    queue_growth_reads = max(0, int(math.ceil(max(0.0, backlog_finish_time - simulation_seconds) * load_rps)))
    passes_latency = percentile(latencies_ms, 95) <= 100.0 and percentile(latencies_ms, 99) <= 200.0
    passes_stable = queue_growth_reads == 0
    passes_throughput_2x = sustained_rps >= expected_live_rate_rps * 2.0
    load_multiplier = load_rps / expected_live_rate_rps if expected_live_rate_rps else 0.0
    return {
        "mode": "streaming",
        "model": model,
        "config": config,
        "checkpoint": checkpoint,
        "dataset": dataset,
        "prefix_length": prefix_length,
        "batch_size": "",
        "streaming_load_rps": f"{load_rps:.3f}",
        "expected_live_rate_rps": f"{expected_live_rate_rps:.3f}",
        "load_multiplier": f"{load_multiplier:.3f}",
        "max_batch_wait_ms": f"{max_batch_wait_ms:.3f}",
        "streaming_max_batch_size": streaming_max_batch_size,
        "simulation_seconds": f"{simulation_seconds:.3f}",
        "num_reads": num_reads,
        "num_batches": batch_count,
        "num_bases": int(round(num_bases_per_read * num_reads)),
        "device": device,
        "measured_gpu_name": measured_gpu_name,
        "gpu_memory_total_gb": f"{gpu_memory_total_gb:.6f}" if gpu_memory_total_gb else "",
        "torch_dtype_used": torch_dtype_used,
        "dtype_was_downcast": int(dtype_was_downcast),
        "feature_extraction_seconds": f"{feature_ms_total / 1000.0:.6f}",
        "model_forward_seconds": f"{forward_ms_total / 1000.0:.6f}",
        "total_seconds": f"{finish_time:.6f}",
        "feature_extraction_ms_per_read": f"{feature_ms_total / num_reads:.6f}",
        "model_forward_ms_per_read": f"{forward_ms_total / num_reads:.6f}",
        "gpu_inference_ms": f"{forward_ms_total / num_reads:.6f}",
        "dna_branch_forward_ms_per_read": "",
        "protein_branch_forward_ms_per_read": "",
        "fusion_head_forward_ms_per_read": "",
        "end_to_end_ms_incl_preprocessing": f"{processing_ms_total / num_reads:.6f}",
        "batch_wait_ms_per_read": f"{sum(wait_ms_values) / len(wait_ms_values):.6f}",
        "total_decision_ms_per_read": f"{sum(latencies_ms) / len(latencies_ms):.6f}",
        "batch_processing_ms": f"{processing_ms_total / batch_count:.6f}",
        "reads_per_second": f"{sustained_rps:.3f}",
        "bases_per_second": f"{(num_bases_per_read * num_reads / finish_time) if finish_time > 0 else 0.0:.3f}",
        "p50_decision_latency_ms": f"{percentile(latencies_ms, 50):.6f}",
        "p95_decision_latency_ms": f"{percentile(latencies_ms, 95):.6f}",
        "p99_decision_latency_ms": f"{percentile(latencies_ms, 99):.6f}",
        "max_queue_depth": max_queue_depth,
        "queue_growth_reads": queue_growth_reads,
        "gpu_memory_gb": f"{gpu_memory_gb:.6f}",
        "cuda_oom": 0,
        "max_feasible_batch_size": max_feasible_batch_size,
        "effective_streaming_max_batch_size": effective_streaming_max_batch_size,
        "effective_model_input_length": "" if effective_model_input_length is None else effective_model_input_length,
        "passes_latency_100_200": int(passes_latency),
        "passes_stable_queue": int(passes_stable),
        "passes_2x_expected_throughput": int(passes_throughput_2x),
        "adaptive_ready_at_2x": int(load_multiplier >= 2.0 and passes_latency and passes_stable and passes_throughput_2x),
        "validation_recall_mean": "" if validation_recall_mean is None else f"{validation_recall_mean:.6f}",
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _microbenchmark_model(
    config: dict[str, Any],
    checkpoint: str | Path,
    label: str,
    config_path: str,
    dataset: str,
    prefix_lengths: list[int],
    batch_sizes: list[int],
    *,
    device: str | None,
    max_reads_per_prefix: int,
    warmup_batches: int,
    rows_override: list[dict[str, Any]] | None = None,
    cycle_to_max_reads: bool = True,
) -> list[dict[str, Any]]:
    torch = _require_torch()
    chosen_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    measured_gpu_name = ""
    gpu_memory_total_gb = 0.0
    if chosen_device.type == "cuda":
        measured_gpu_name = torch.cuda.get_device_name(chosen_device)
        gpu_memory_total_gb = float(torch.cuda.get_device_properties(chosen_device).total_memory) / 1e9
    inference_dtype, dtype_name, dtype_was_downcast = _resolve_inference_dtype(torch, config, chosen_device)
    module = AniBinaryLightningModule.load_from_checkpoint(str(checkpoint), config=config, map_location=chosen_device)
    module.to(chosen_device)
    module.eval()
    rows = rows_override if rows_override is not None else _dataset_rows(config, dataset)
    out: list[dict[str, Any]] = []
    if chosen_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(chosen_device)
    with torch.no_grad():
        for prefix in prefix_lengths:
            prefix_rows = _rows_for_requested_prefix(rows, int(prefix))
            if not prefix_rows:
                print(f"[adaptive-latency] WARNING: no rows for prefix {prefix} in {dataset}", flush=True)
                continue
            selected = _cycle_rows(prefix_rows, max_reads_per_prefix) if cycle_to_max_reads else prefix_rows[:max_reads_per_prefix]
            max_feasible_batch_size = 0
            effective_model_input_length = min(int(prefix), int(config.get("model", {}).get("max_len", prefix)))
            for batch_size in batch_sizes:
                try:
                    warmup_rows = _cycle_rows(prefix_rows, max(1, batch_size * max(0, warmup_batches)))
                    for start in range(0, len(warmup_rows), batch_size):
                        _run_batch(module, config, warmup_rows[start : start + batch_size], chosen_device, inference_dtype)
                    if chosen_device.type == "cuda":
                        torch.cuda.synchronize(chosen_device)
                        torch.cuda.reset_peak_memory_stats(chosen_device)
                    feature_seconds = 0.0
                    forward_seconds = 0.0
                    total_start = time.perf_counter()
                    num_batches = 0
                    for start in range(0, len(selected), batch_size):
                        chunk = selected[start : start + batch_size]
                        timing = _run_batch(module, config, chunk, chosen_device, inference_dtype)
                        feature_seconds += timing["feature_seconds"]
                        forward_seconds += timing["forward_seconds"]
                        num_batches += 1
                    if chosen_device.type == "cuda":
                        torch.cuda.synchronize(chosen_device)
                    total_seconds = time.perf_counter() - total_start
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    if chosen_device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(chosen_device)
                    out.append(
                        _microbenchmark_oom_row(
                            label,
                            config_path,
                            str(checkpoint),
                            dataset,
                            int(prefix),
                            batch_size,
                            str(chosen_device),
                            measured_gpu_name,
                            gpu_memory_total_gb,
                            dtype_name,
                            dtype_was_downcast,
                            max_feasible_batch_size,
                            effective_model_input_length,
                        )
                    )
                    print(
                        f"  {label} prefix={prefix} batch={batch_size}: CUDA OOM "
                        f"(max feasible batch={max_feasible_batch_size})",
                        flush=True,
                    )
                    break
                gpu_memory_gb = torch.cuda.max_memory_allocated(chosen_device) / 1e9 if chosen_device.type == "cuda" else 0.0
                max_feasible_batch_size = max(max_feasible_batch_size, int(batch_size))
                num_reads = len(selected)
                num_bases = sum(len(str(row.get("sequence", ""))) for row in selected)
                reads_per_second = num_reads / total_seconds if total_seconds else 0.0
                feature_ms_per_read = (feature_seconds * 1000.0 / num_reads) if num_reads else 0.0
                forward_ms_per_read = (forward_seconds * 1000.0 / num_reads) if num_reads else 0.0
                end_to_end_ms = (total_seconds * 1000.0 / num_reads) if num_reads else 0.0
                branch_timing = _branch_timing_for_batch_size(
                    module,
                    config,
                    selected,
                    int(batch_size),
                    chosen_device,
                    inference_dtype,
                )
                out.append(
                    {
                        "mode": "micro",
                        "model": label,
                        "config": config_path,
                        "checkpoint": str(checkpoint),
                        "dataset": dataset,
                        "prefix_length": prefix,
                        "batch_size": batch_size,
                        "streaming_load_rps": "",
                        "expected_live_rate_rps": "",
                        "load_multiplier": "",
                        "max_batch_wait_ms": "",
                        "streaming_max_batch_size": "",
                        "simulation_seconds": "",
                        "num_reads": num_reads,
                        "num_batches": num_batches,
                        "num_bases": num_bases,
                        "device": str(chosen_device),
                        "measured_gpu_name": measured_gpu_name,
                        "gpu_memory_total_gb": f"{gpu_memory_total_gb:.6f}" if gpu_memory_total_gb else "",
                        "torch_dtype_used": dtype_name,
                        "dtype_was_downcast": int(dtype_was_downcast),
                        "feature_extraction_seconds": f"{feature_seconds:.6f}",
                        "model_forward_seconds": f"{forward_seconds:.6f}",
                        "total_seconds": f"{total_seconds:.6f}",
                        "feature_extraction_ms_per_read": f"{feature_ms_per_read:.6f}",
                        "model_forward_ms_per_read": f"{forward_ms_per_read:.6f}",
                        "gpu_inference_ms": f"{forward_ms_per_read:.6f}",
                        "dna_branch_forward_ms_per_read": _format_optional_float(branch_timing.get("dna_branch_forward_ms_per_read")),
                        "protein_branch_forward_ms_per_read": _format_optional_float(branch_timing.get("protein_branch_forward_ms_per_read")),
                        "fusion_head_forward_ms_per_read": _format_optional_float(branch_timing.get("fusion_head_forward_ms_per_read")),
                        "end_to_end_ms_incl_preprocessing": f"{end_to_end_ms:.6f}",
                        "batch_wait_ms_per_read": "",
                        "total_decision_ms_per_read": f"{end_to_end_ms:.6f}",
                        "batch_processing_ms": f"{(total_seconds * 1000.0 / num_batches) if num_batches else 0.0:.6f}",
                        "reads_per_second": f"{reads_per_second:.3f}",
                        "bases_per_second": f"{(num_bases / total_seconds) if total_seconds else 0.0:.3f}",
                        "p50_decision_latency_ms": "",
                        "p95_decision_latency_ms": "",
                        "p99_decision_latency_ms": "",
                        "max_queue_depth": "",
                        "queue_growth_reads": "",
                        "gpu_memory_gb": f"{gpu_memory_gb:.6f}",
                        "cuda_oom": 0,
                        "max_feasible_batch_size": max_feasible_batch_size,
                        "effective_streaming_max_batch_size": "",
                        "effective_model_input_length": effective_model_input_length,
                        "passes_latency_100_200": "",
                        "passes_stable_queue": "",
                        "passes_2x_expected_throughput": "",
                        "adaptive_ready_at_2x": "",
                        "validation_recall_mean": "",
                    }
                )
                print(
                    f"  {label} prefix={prefix} batch={batch_size}: "
                    f"{end_to_end_ms:.3f} ms/read",
                    flush=True,
                )
    return out


def _run_batch(module: Any, config: dict[str, Any], rows: list[dict[str, Any]], device: Any, inference_dtype: Any | None = None) -> dict[str, float]:
    torch = _require_torch()
    t0 = time.perf_counter()
    batch = tensorize_batch(rows, config["model"]["type"], config["model"])
    batch["prefix_lengths"] = [int(item["prefix_length"]) for item in rows]
    batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    feature_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    if device.type == "cuda" and inference_dtype is not None:
        with torch.autocast(device_type="cuda", dtype=inference_dtype):
            logits = module(batch)
            _ = torch.sigmoid(logits)
    else:
        logits = module(batch)
        _ = torch.sigmoid(logits)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - t1
    return {"feature_seconds": feature_seconds, "forward_seconds": forward_seconds}


def _branch_timing_for_batch_size(
    module: Any,
    config: dict[str, Any],
    selected_rows: list[dict[str, Any]],
    batch_size: int,
    device: Any,
    inference_dtype: Any | None,
) -> dict[str, float]:
    if batch_size not in BRANCH_TIMING_BATCH_SIZES:
        return {}
    if str(config["model"].get("type", "")) != "dna_protein_cnn_ani_oe":
        return {}
    if not all(hasattr(module.model, name) for name in ("dna_encoder", "protein_encoder", "fusion", "binary_head")):
        return {}
    rows = _cycle_rows(selected_rows, batch_size)
    if not rows:
        return {}
    torch = _require_torch()
    batch = tensorize_batch(rows, config["model"]["type"], config["model"])
    batch["prefix_lengths"] = [int(item["prefix_length"]) for item in rows]
    batch = {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    def timed(callable_obj):
        start = time.perf_counter()
        out = callable_obj()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return out, time.perf_counter() - start

    with torch.no_grad():
        context = torch.autocast(device_type="cuda", dtype=inference_dtype) if device.type == "cuda" and inference_dtype is not None else _nullcontext()
        with context:
            dna_embedding, dna_seconds = timed(lambda: module.model.dna_encoder.encode(batch["input_ids"], batch.get("mask")))
            protein_embedding, protein_seconds = timed(lambda: module.model.protein_encoder(batch["aa_ids"], batch.get("aa_mask")))

            def fusion_head():
                fused = module.model.fusion(torch.cat([dna_embedding, protein_embedding], dim=-1))
                return module.model.binary_head(fused).squeeze(-1)

            _logits, fusion_seconds = timed(fusion_head)
    denom = max(1, len(rows))
    return {
        "dna_branch_forward_ms_per_read": dna_seconds * 1000.0 / denom,
        "protein_branch_forward_ms_per_read": protein_seconds * 1000.0 / denom,
        "fusion_head_forward_ms_per_read": fusion_seconds * 1000.0 / denom,
    }


def _resolve_inference_dtype(torch: Any, config: dict[str, Any], device: Any) -> tuple[Any | None, str, bool]:
    precision = str(config.get("training", {}).get("precision", "32")).lower()
    if device.type != "cuda":
        return None, "float32", any(token in precision for token in ("bf16", "fp8", "fp4"))
    if "bf16" in precision or "bfloat16" in precision:
        major, _minor = torch.cuda.get_device_capability(device)
        if major < 8:
            return torch.float16, "float16", True
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)
        if bool(is_bf16_supported()):
            return torch.bfloat16, "bfloat16", False
        return torch.float16, "float16", True
    if "fp8" in precision or "fp4" in precision:
        return torch.float16, "float16", True
    if "16" in precision or "fp16" in precision:
        return torch.float16, "float16", False
    return None, "float32", False


def _rows_for_requested_prefix(rows: list[dict[str, Any]], prefix: int) -> list[dict[str, Any]]:
    exact = [row for row in rows if int(row.get("prefix_length", 0) or 0) == prefix and len(str(row.get("sequence", ""))) >= prefix]
    source = exact or [row for row in rows if len(str(row.get("sequence", ""))) >= prefix]
    return [
        {
            **row,
            "prefix_length": prefix,
            "sequence": str(row.get("sequence", ""))[:prefix],
        }
        for row in source
    ]


def _is_cuda_oom(exc: RuntimeError) -> bool:
    text = str(exc).lower()
    return "cuda" in text and "out of memory" in text


def _microbenchmark_oom_row(
    model: str,
    config: str,
    checkpoint: str,
    dataset: str,
    prefix_length: int,
    batch_size: int,
    device: str,
    measured_gpu_name: str,
    gpu_memory_total_gb: float,
    torch_dtype_used: str,
    dtype_was_downcast: bool,
    max_feasible_batch_size: int,
    effective_model_input_length: int,
) -> dict[str, Any]:
    return {
        "mode": "micro",
        "model": model,
        "config": config,
        "checkpoint": checkpoint,
        "dataset": dataset,
        "prefix_length": prefix_length,
        "batch_size": batch_size,
        "streaming_load_rps": "",
        "expected_live_rate_rps": "",
        "load_multiplier": "",
        "max_batch_wait_ms": "",
        "streaming_max_batch_size": "",
        "simulation_seconds": "",
        "num_reads": 0,
        "num_batches": 0,
        "num_bases": 0,
        "device": device,
        "measured_gpu_name": measured_gpu_name,
        "gpu_memory_total_gb": f"{gpu_memory_total_gb:.6f}" if gpu_memory_total_gb else "",
        "torch_dtype_used": torch_dtype_used,
        "dtype_was_downcast": int(dtype_was_downcast),
        "feature_extraction_seconds": "",
        "model_forward_seconds": "",
        "total_seconds": "",
        "feature_extraction_ms_per_read": "",
        "model_forward_ms_per_read": "",
        "gpu_inference_ms": "",
        "dna_branch_forward_ms_per_read": "",
        "protein_branch_forward_ms_per_read": "",
        "fusion_head_forward_ms_per_read": "",
        "end_to_end_ms_incl_preprocessing": "",
        "batch_wait_ms_per_read": "",
        "total_decision_ms_per_read": "",
        "batch_processing_ms": "",
        "reads_per_second": "0.000",
        "bases_per_second": "0.000",
        "p50_decision_latency_ms": "",
        "p95_decision_latency_ms": "",
        "p99_decision_latency_ms": "",
        "max_queue_depth": "",
        "queue_growth_reads": "",
        "gpu_memory_gb": "",
        "cuda_oom": 1,
        "max_feasible_batch_size": max_feasible_batch_size,
        "effective_streaming_max_batch_size": "",
        "effective_model_input_length": effective_model_input_length,
        "passes_latency_100_200": "",
        "passes_stable_queue": "",
        "passes_2x_expected_throughput": "",
        "adaptive_ready_at_2x": "",
        "validation_recall_mean": "",
    }


def _streaming_rows_from_microbenchmarks(
    micro_rows: list[dict[str, Any]],
    *,
    streaming_loads: list[float],
    max_batch_wait_ms_values: list[float],
    expected_live_rate_rps: float,
    simulation_seconds: float,
    streaming_max_batch_size: int,
    validation_recall_mean: float | None,
) -> list[dict[str, Any]]:
    by_prefix: dict[int, list[dict[str, Any]]] = {}
    for row in micro_rows:
        by_prefix.setdefault(int(row["prefix_length"]), []).append(row)
    out: list[dict[str, Any]] = []
    for prefix, rows in sorted(by_prefix.items()):
        successful_rows = [row for row in rows if int(_float(row.get("cuda_oom"))) == 0 and _float(row.get("reads_per_second")) > 0.0 and row.get("batch_size") != ""]
        max_feasible_batch_size = max((int(_float(row.get("batch_size"))) for row in successful_rows), default=0)
        effective_streaming_max_batch_size = min(streaming_max_batch_size, max_feasible_batch_size) if max_feasible_batch_size > 0 else 0
        representative = rows[0]
        if not successful_rows:
            num_bases_per_read = float(prefix)
            for load in streaming_loads:
                for wait_ms in max_batch_wait_ms_values:
                    out.append(
                        _streaming_oom_row(
                            representative,
                            load,
                            expected_live_rate_rps,
                            wait_ms,
                            streaming_max_batch_size,
                            simulation_seconds,
                            num_bases_per_read,
                            validation_recall_mean,
                        )
                    )
            continue
        timing_by_batch_size = {
            int(row["batch_size"]): {
                "feature_batch_ms": _float(row["feature_extraction_seconds"]) * 1000.0 / max(1, int(row["num_batches"])),
                "forward_batch_ms": _float(row["model_forward_seconds"]) * 1000.0 / max(1, int(row["num_batches"])),
                "batch_processing_ms": _float(row["batch_processing_ms"]),
            }
            for row in successful_rows
        }
        representative = successful_rows[0]
        num_bases_per_read = _float(representative["num_bases"]) / max(1.0, _float(representative["num_reads"]))
        for load in streaming_loads:
            for wait_ms in max_batch_wait_ms_values:
                out.append(
                    simulate_streaming_latency(
                        model=str(representative["model"]),
                        config=str(representative["config"]),
                        checkpoint=str(representative["checkpoint"]),
                        dataset=str(representative["dataset"]),
                        prefix_length=prefix,
                        load_rps=float(load),
                        expected_live_rate_rps=expected_live_rate_rps,
                        max_batch_wait_ms=float(wait_ms),
                        streaming_max_batch_size=streaming_max_batch_size,
                        simulation_seconds=simulation_seconds,
                        timing_by_batch_size=timing_by_batch_size,
                        num_bases_per_read=num_bases_per_read,
                        device=str(representative["device"]),
                        gpu_memory_gb=max(_float(row.get("gpu_memory_gb")) for row in rows),
                        measured_gpu_name=str(representative.get("measured_gpu_name", "")),
                        gpu_memory_total_gb=max(_float(row.get("gpu_memory_total_gb")) for row in rows),
                        torch_dtype_used=str(representative.get("torch_dtype_used", "")),
                        dtype_was_downcast=bool(int(_float(representative.get("dtype_was_downcast")))),
                        max_feasible_batch_size=max_feasible_batch_size,
                        effective_streaming_max_batch_size=effective_streaming_max_batch_size,
                        effective_model_input_length=int(_float(representative.get("effective_model_input_length"), prefix)),
                        validation_recall_mean=validation_recall_mean,
                    )
                )
    return out


def _streaming_oom_row(
    representative: dict[str, Any],
    load_rps: float,
    expected_live_rate_rps: float,
    max_batch_wait_ms: float,
    streaming_max_batch_size: int,
    simulation_seconds: float,
    num_bases_per_read: float,
    validation_recall_mean: float | None,
) -> dict[str, Any]:
    num_reads = max(1, int(round(load_rps * simulation_seconds)))
    load_multiplier = load_rps / expected_live_rate_rps if expected_live_rate_rps else 0.0
    return {
        "mode": "streaming",
        "model": representative.get("model", ""),
        "config": representative.get("config", ""),
        "checkpoint": representative.get("checkpoint", ""),
        "dataset": representative.get("dataset", ""),
        "prefix_length": representative.get("prefix_length", ""),
        "batch_size": "",
        "streaming_load_rps": f"{load_rps:.3f}",
        "expected_live_rate_rps": f"{expected_live_rate_rps:.3f}",
        "load_multiplier": f"{load_multiplier:.3f}",
        "max_batch_wait_ms": f"{max_batch_wait_ms:.3f}",
        "streaming_max_batch_size": streaming_max_batch_size,
        "simulation_seconds": f"{simulation_seconds:.3f}",
        "num_reads": num_reads,
        "num_batches": 0,
        "num_bases": int(round(num_bases_per_read * num_reads)),
        "device": representative.get("device", ""),
        "measured_gpu_name": representative.get("measured_gpu_name", ""),
        "gpu_memory_total_gb": representative.get("gpu_memory_total_gb", ""),
        "torch_dtype_used": representative.get("torch_dtype_used", ""),
        "dtype_was_downcast": representative.get("dtype_was_downcast", ""),
        "feature_extraction_seconds": "",
        "model_forward_seconds": "",
        "total_seconds": "",
        "feature_extraction_ms_per_read": "",
        "model_forward_ms_per_read": "",
        "gpu_inference_ms": "",
        "dna_branch_forward_ms_per_read": "",
        "protein_branch_forward_ms_per_read": "",
        "fusion_head_forward_ms_per_read": "",
        "end_to_end_ms_incl_preprocessing": "",
        "batch_wait_ms_per_read": "",
        "total_decision_ms_per_read": "999999.000000",
        "batch_processing_ms": "",
        "reads_per_second": "0.000",
        "bases_per_second": "0.000",
        "p50_decision_latency_ms": "999999.000000",
        "p95_decision_latency_ms": "999999.000000",
        "p99_decision_latency_ms": "999999.000000",
        "max_queue_depth": num_reads,
        "queue_growth_reads": num_reads,
        "gpu_memory_gb": representative.get("gpu_memory_gb", ""),
        "cuda_oom": 1,
        "max_feasible_batch_size": representative.get("max_feasible_batch_size", 0),
        "effective_streaming_max_batch_size": 0,
        "effective_model_input_length": representative.get("effective_model_input_length", ""),
        "passes_latency_100_200": 0,
        "passes_stable_queue": 0,
        "passes_2x_expected_throughput": 0,
        "adaptive_ready_at_2x": 0,
        "validation_recall_mean": "" if validation_recall_mean is None else f"{validation_recall_mean:.6f}",
    }


def _timing_for_batch_size(timing_by_batch_size: dict[int, dict[str, float]], batch_size: int) -> dict[str, float]:
    if batch_size in timing_by_batch_size:
        return timing_by_batch_size[batch_size]
    larger = sorted(size for size in timing_by_batch_size if size >= batch_size)
    if larger:
        return timing_by_batch_size[larger[0]]
    largest = max(timing_by_batch_size)
    base = timing_by_batch_size[largest]
    scale = batch_size / largest
    return {key: value * scale for key, value in base.items()}


def _cycle_rows(rows: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
    if target_count <= 0:
        return []
    if not rows:
        return []
    out: list[dict[str, Any]] = []
    while len(out) < target_count:
        out.extend(rows[: target_count - len(out)])
    return out


def _model_label(config: dict[str, Any], config_path: str | Path) -> str:
    text = str(config_path)
    match = re.search(r"trial[_-](\d+)", text)
    if match:
        return f"trial_{int(match.group(1)):03d}"
    wandb_name = config.get("wandb", {}).get("name")
    if wandb_name:
        return str(wandb_name)
    return str(config.get("model", {}).get("name", Path(text).stem))


def _best_validation_recall_mean(config: dict[str, Any]) -> float | None:
    root = Path(config.get("outputs", {}).get("root", ""))
    candidates = sorted((root / "metrics").glob("*val_by_epoch.tsv")) if root else []
    if not candidates:
        return None
    best_score = -float("inf")
    best_recall: float | None = None
    with candidates[0].open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            score = _float(row.get("val_br99_paper_score"), default=-float("inf"))
            recall = _float(row.get("val_br99_recall_mean"), default=float("nan"))
            if score > best_score and not math.isnan(recall):
                best_score = score
                best_recall = recall
    return best_recall


def _minimap2_reference_rows(path: str | Path | None, dataset: str, expected_live_rate_rps: float) -> list[dict[str, Any]]:
    if not path:
        return []
    speed_path = Path(path)
    if not speed_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with speed_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("dataset") != dataset:
                continue
            reads_per_second = _float(row.get("reads_per_second"))
            ms_per_read = _float(row.get("estimated_ms_per_read"))
            rows.append(
                {
                    "mode": "minimap2_offline_reference",
                    "model": f"minimap2_{row.get('index_variant', '')}",
                    "config": str(speed_path),
                    "checkpoint": "",
                    "dataset": dataset,
                    "prefix_length": "mixed",
                    "batch_size": "offline",
                    "streaming_load_rps": "",
                    "expected_live_rate_rps": f"{expected_live_rate_rps:.3f}",
                    "load_multiplier": "",
                    "max_batch_wait_ms": "",
                    "streaming_max_batch_size": "",
                    "simulation_seconds": "",
                    "num_reads": row.get("num_reads", ""),
                    "num_batches": "",
                    "num_bases": row.get("num_bases", ""),
                    "device": "cpu",
                    "measured_gpu_name": "",
                    "gpu_memory_total_gb": "",
                    "torch_dtype_used": "",
                    "dtype_was_downcast": "",
                    "feature_extraction_seconds": "",
                    "model_forward_seconds": "",
                    "total_seconds": row.get("mapping_seconds", ""),
                    "feature_extraction_ms_per_read": "",
                    "model_forward_ms_per_read": "",
                    "gpu_inference_ms": "",
                    "dna_branch_forward_ms_per_read": "",
                    "protein_branch_forward_ms_per_read": "",
                    "fusion_head_forward_ms_per_read": "",
                    "end_to_end_ms_incl_preprocessing": f"{ms_per_read:.6f}",
                    "batch_wait_ms_per_read": "",
                    "total_decision_ms_per_read": f"{ms_per_read:.6f}",
                    "batch_processing_ms": "",
                    "reads_per_second": f"{reads_per_second:.3f}",
                    "bases_per_second": row.get("bases_per_second", ""),
                    "p50_decision_latency_ms": "",
                    "p95_decision_latency_ms": "",
                    "p99_decision_latency_ms": "",
                    "max_queue_depth": "",
                    "queue_growth_reads": "",
                    "gpu_memory_gb": "",
                    "cuda_oom": "",
                    "max_feasible_batch_size": "",
                    "effective_streaming_max_batch_size": "",
                    "effective_model_input_length": "",
                    "passes_latency_100_200": "",
                    "passes_stable_queue": "",
                    "passes_2x_expected_throughput": int(reads_per_second >= expected_live_rate_rps * 2.0),
                    "adaptive_ready_at_2x": "",
                    "validation_recall_mean": "",
                }
            )
    return rows


def _plot_latency_outputs(csv_path: Path) -> dict[str, str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[adaptive-latency] matplotlib is not available; skipping plots.", flush=True)
        return {}
    rows = _read_csv(csv_path)
    fig_dir = ensure_dir(csv_path.parent / "figures")
    streaming_rows = [row for row in rows if row.get("mode") == "streaming" and row.get("max_batch_wait_ms")]
    waits = sorted({_float(row.get("max_batch_wait_ms")) for row in streaming_rows})
    preferred_wait = 25.0 if any(abs(wait - 25.0) < 1e-6 for wait in waits) else (waits[0] if waits else 25.0)
    wait_rows = [row for row in streaming_rows if abs(_float(row.get("max_batch_wait_ms")) - preferred_wait) < 1e-6]
    outputs: dict[str, str] = {}
    if wait_rows:
        grouped: dict[tuple[str, float], list[float]] = {}
        for row in wait_rows:
            grouped.setdefault((row["model"], _float(row["streaming_load_rps"])), []).append(_float(row["p95_decision_latency_ms"]))
        fig, ax = plt.subplots(figsize=(8, 5))
        for model in sorted({key[0] for key in grouped}):
            xs = sorted(load for m, load in grouped if m == model)
            ys = [sum(grouped[(model, load)]) / len(grouped[(model, load)]) for load in xs]
            ax.plot(xs, ys, marker="o", label=model)
        ax.axhline(100, color="black", linestyle="--", linewidth=1, label="p95 100 ms")
        ax.set_xlabel("Simulated read arrivals / second")
        ax.set_ylabel("Mean p95 decision latency across prefixes (ms)")
        ax.set_title(f"Adaptive-sampling streaming latency, max batch wait {preferred_wait:g} ms")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = fig_dir / "fig_latency_ms_per_read.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        outputs["latency_plot"] = str(path)

    recall_rows = [row for row in wait_rows if _float(row.get("load_multiplier")) >= 2.0 and row.get("validation_recall_mean")]
    if recall_rows:
        grouped_latency: dict[str, list[float]] = {}
        recall_by_model: dict[str, float] = {}
        for row in recall_rows:
            grouped_latency.setdefault(row["model"], []).append(_float(row["p95_decision_latency_ms"]))
            recall_by_model[row["model"]] = _float(row["validation_recall_mean"])
        fig, ax = plt.subplots(figsize=(6, 5))
        for model, values in sorted(grouped_latency.items()):
            x = sum(values) / len(values)
            y = recall_by_model.get(model, 0.0)
            ax.scatter([x], [y], label=model)
            ax.annotate(model, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.axvline(100, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Mean p95 decision latency at >=2x load (ms)")
        ax.set_ylabel("Best validation BR99 recall mean")
        ax.set_title("Recall vs adaptive-sampling latency")
        fig.tight_layout()
        path = fig_dir / "fig_recall_vs_latency.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        outputs["recall_vs_latency_plot"] = str(path)
    return outputs


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_optional_float(value: Any) -> str:
    if value is None:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(number):
        return ""
    return f"{number:.6f}"


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required. Activate the genomic-transformer conda environment.") from exc
    return torch
