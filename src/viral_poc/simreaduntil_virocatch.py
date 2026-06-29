from __future__ import annotations

import csv
import gzip
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .ani_checkv_fast_benchmark import load_checkv_fast_config
from .ani_fast_benchmark import (
    _custom_fasta_cnn_thresholds,
    _load_selected_params_by_policy,
    _save_fast_paper_figure,
    build_fast_badread_command,
    minimap2_fast_index_specs,
    resolve_fast_hybrid_index_variants,
)
from .ani_benchmark import _select_fasta_index_record
from .characterization import require_tools, tool_env
from .fasta import fetch_fasta_subsequence, iter_fasta, load_or_build_fasta_index, write_fasta
from .minimap2 import build_index, parse_paf_best, run_mapping
from .ml_ani_benchmark import AniBinaryLightningModule, _default_checkpoint_path
from .ml_features import tensorize_batch
from .ml_models import require_torch
from .utils import ensure_dir, get_git_commit, load_config


SPIKE_MANIFEST_FIELDS = [
    "read_id",
    "source",
    "source_accession",
    "original_read_id",
    "sequence_length",
]

ACTION_LOG_FIELDS = [
    "time",
    "classifier_mode",
    "channel",
    "condition",
    "read_id",
    "source",
    "source_accession",
    "chunk_bases",
    "decision_stage",
    "minimap2_mapped",
    "minimap2_mapq",
    "minimap2_decision",
    "cnn_probability",
    "cnn_threshold",
    "cnn_decision",
    "final_decision",
    "action",
]

ACTION_RESULT_FIELDS = ["read_id", "time", "channel", "action_type", "success"]
CLASSIFIER_METRIC_FIELDS = [
    "time_bin",
    "condition",
    "evaluated_reads",
    "tp",
    "fp",
    "tn",
    "fn",
    "accuracy",
    "precision",
    "recall",
    "f1",
]
ENRICHMENT_FIELDS = [
    "time_bin",
    "condition",
    "total_bases",
    "spike_bases",
    "spike_fraction",
    "absolute_enrichment_vs_control",
]
COVERAGE_FIELDS = ["condition", "spike_reads", "spike_bases", "spike_reference_bases", "mean_coverage"]
PORE_FIELDS = ["time_bin", "condition", "active_pores", "unblock_actions", "stop_receiving_actions"]
CLASSIFIER_MODE_LABELS = {"virocatch": "ViroCatch", "cnn": "CNN", "minimap2": "minimap2"}


def _log(message: str, *, verbose: bool = True) -> None:
    if verbose:
        print(f"[simreaduntil-virocatch] {message}", flush=True)


def apply_simreaduntil_cli_overrides(
    config: dict[str, Any],
    *,
    classifier_mode: str | None = None,
    output_root: str | None = None,
    prepared_root: str | None = None,
    plot_run_roots: str | None = None,
) -> dict[str, Any]:
    updated = json.loads(json.dumps(config))
    if classifier_mode:
        updated.setdefault("classifier", {})["mode"] = classifier_mode
    if output_root:
        updated.setdefault("outputs", {})["root"] = output_root
    if prepared_root:
        updated.setdefault("inputs", {})["prepared_root"] = prepared_root
    if plot_run_roots:
        updated.setdefault("plotting", {})["run_roots"] = [item.strip() for item in plot_run_roots.split(",") if item.strip()]
    return updated


def classifier_mode(config: dict[str, Any]) -> str:
    mode = str(config.get("classifier", {}).get("mode") or config.get("virocatch", {}).get("mode") or "virocatch").lower()
    if mode not in CLASSIFIER_MODE_LABELS:
        raise RuntimeError(f"Unknown classifier mode: {mode}. Expected one of {', '.join(CLASSIFIER_MODE_LABELS)}")
    return mode


def simreaduntil_paths(config: dict[str, Any]) -> dict[str, Path]:
    root = Path(config["outputs"]["root"])
    prepared_root = Path(config.get("inputs", {}).get("prepared_root") or root)
    return {
        "root": root,
        "prepared_root": prepared_root,
        "mixed_fasta": prepared_root / "mixed_reads.fasta",
        "manifest": prepared_root / "mixed_reads_manifest.tsv",
        "spike_reference": prepared_root / "spike_reference.fasta",
        "spike_reads": prepared_root / "spike_reads.fasta",
        "metadata": prepared_root / "run_metadata.json",
        "reads_dir": root / "simulated_reads",
        "chunk_decisions_dir": root / "chunk_decisions",
        "live_seqsum": root / "live_sequencing_summary.txt",
        "seqsum": root / "sequencing_summary.txt",
        "action_log": root / "classifier_action_log.tsv",
        "legacy_action_log": root / "virocatch_action_log.tsv",
        "action_results": root / "simreaduntil_action_results.tsv",
        "channel_status": root / "channel_status.tsv",
        "enrichment": root / "enrichment_over_time.csv",
        "coverage": root / "coverage_summary.csv",
        "pores": root / "pore_state_over_time.csv",
        "classifier_metrics": root / "classifier_metrics_over_time.csv",
    }


def uses_virtual_mixed_read_pool(config: dict[str, Any]) -> bool:
    return bool(config.get("storage", {}).get("virtual_mixed_read_pool", False))


def writes_simulated_reads(config: dict[str, Any]) -> bool:
    return bool(config.get("storage", {}).get("write_simulated_reads", True))


def compresses_run_logs(config: dict[str, Any]) -> bool:
    return bool(config.get("storage", {}).get("compress_run_logs", False))


def prepared_output_paths(config: dict[str, Any]) -> list[Path]:
    paths = simreaduntil_paths(config)
    outputs = [paths["spike_reference"], paths["spike_reads"], paths["metadata"]]
    if not uses_virtual_mixed_read_pool(config):
        outputs.extend([paths["mixed_fasta"], paths["manifest"]])
    return outputs


def prepared_stage_status(config: dict[str, Any]) -> tuple[str, list[str]]:
    paths = simreaduntil_paths(config)
    required = prepared_output_paths(config)
    present = [path for path in required if path.exists()]
    if not present:
        return "missing", []
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return "partial", [f"missing required prepared output: {path}" for path in missing]
    try:
        metadata = _read_json_path(paths["metadata"])
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return "partial", [f"invalid prepared metadata: {exc}"]
    expected_target_bases = spike_base_budget(
        int(metadata.get("wastewater_bases", 0) or 0),
        float(config["spike_in"]["target_fraction_bases"]),
    )
    expected = {
        "spike_accession": str(config["spike_in"].get("accession", "")),
        "spike_ani_bin": str(config["spike_in"].get("ani_bin", "")),
        "spike_target_bases": expected_target_bases,
        "wastewater_fasta": str(config["inputs"]["wastewater_fasta"]),
        "read_pool_seed": int(config.get("simreaduntil", {}).get("read_pool_shuffle_seed", config["project"].get("seed", 42))),
    }
    mismatches = [
        f"prepared metadata mismatch for {key}: expected {value!r}, found {metadata.get(key)!r}"
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    return ("partial", mismatches) if mismatches else ("complete", [])


def run_stage_status(config: dict[str, Any]) -> tuple[str, list[str]]:
    paths = simreaduntil_paths(config)
    required = {
        "sequencing summary": _existing_plain_or_gzip(paths["seqsum"]),
        "channel status": paths["channel_status"] if paths["channel_status"].exists() else None,
        "classifier action log": _existing_plain_or_gzip(paths["action_log"]) or _existing_plain_or_gzip(paths["legacy_action_log"]),
    }
    present = {name: path for name, path in required.items() if path is not None}
    if not present:
        partial_artifacts = [
            path
            for path in [paths["live_seqsum"], paths["action_results"]]
            if _existing_plain_or_gzip(path) is not None
        ]
        if partial_artifacts:
            return "partial", [f"incomplete run artifact exists: {path}" for path in partial_artifacts]
        return "missing", []
    missing = [name for name, path in required.items() if path is None]
    if missing:
        return "partial", [f"missing required run output: {name}" for name in missing]
    return "complete", []


def spike_base_budget(total_bases: int, fraction: float) -> int:
    return max(1, int(math.ceil(int(total_bases) * float(fraction))))


def split_control_ads_channels(n_channels: int, ads_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    n_channels = int(n_channels)
    if n_channels <= 0:
        raise ValueError("n_channels must be positive")
    ads_count = int(round(n_channels * float(ads_fraction)))
    ads_count = max(1, min(n_channels - 1, ads_count)) if n_channels > 1 else 1
    channels = list(range(1, n_channels + 1))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(channels)
    ads = sorted(channels[:ads_count])
    control = sorted(channels[ads_count:])
    return control, ads


def virocatch_action_for_decision(decision: int) -> str:
    return "stop_receiving" if int(decision) == 1 else "unblock"


def select_spike_in_row(rows: Iterable[dict[str, str]], accession: str | None, ani_bin: str, role_priority: list[str]) -> dict[str, str]:
    row_list = list(rows)
    if accession:
        for row in row_list:
            if row.get("accession") == accession:
                if ani_bin and row.get("ani_index_bin") != ani_bin:
                    raise RuntimeError(
                        f"Requested spike-in accession {accession} is in ANI bin {row.get('ani_index_bin', '')}, not {ani_bin}"
                    )
                if role_priority and row.get("role") not in set(role_priority):
                    raise RuntimeError(
                        f"Requested spike-in accession {accession} has role {row.get('role', '')}, not one of {role_priority}"
                    )
                return row
        raise RuntimeError(f"Requested spike-in accession not found in selected genomes: {accession}")
    candidates = [row for row in row_list if row.get("ani_index_bin") == ani_bin and row.get("role") in set(role_priority)]
    if not candidates:
        raise RuntimeError(f"No spike-in candidates found for ANI bin {ani_bin} and roles {role_priority}")
    role_rank = {role: idx for idx, role in enumerate(role_priority)}
    return max(candidates, key=lambda row: (-role_rank.get(row.get("role", ""), 99), int(float(row.get("length", 0) or 0))))


def prepare_simreaduntil_virocatch_inputs(
    config: dict[str, Any],
    *,
    force: bool = False,
    skip_complete: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    paths = simreaduntil_paths(config)
    virtual_pool = uses_virtual_mixed_read_pool(config)
    if skip_complete and not force:
        status, details = prepared_stage_status(config)
        if status == "complete":
            _log(f"prepared inputs already complete; skipping: {paths['prepared_root']}", verbose=verbose)
            return {"prepared_root": str(paths["prepared_root"]), "status": "skipped_complete"}
        if status == "partial":
            raise RuntimeError(
                "Prepared outputs are partial or do not match the requested experiment; "
                f"repair them or rerun explicitly with --force. Details: {'; '.join(details)}"
            )
    outputs_to_check = prepared_output_paths(config)
    existing = [path for path in outputs_to_check if path.exists()]
    if existing and not force:
        raise RuntimeError(f"Prepare outputs already exist. Use --force to overwrite. Existing: {', '.join(map(str, existing[:5]))}")
    if force and virtual_pool:
        _remove_legacy_prepared_outputs(paths)
    ensure_dir(paths["root"])

    minimap2_config = _load_minimap2_config_with_tool_overrides(config)
    require_tools(minimap2_config, ["badread"])
    wastewater_fasta = Path(config["inputs"]["wastewater_fasta"])
    if not wastewater_fasta.exists():
        raise RuntimeError(f"Wastewater FASTA does not exist: {wastewater_fasta}")

    _log(f"streaming wastewater FASTA stats: {wastewater_fasta}", verbose=verbose)
    ww_reads, ww_bases = _fasta_stats(wastewater_fasta)
    target_bases = spike_base_budget(ww_bases, float(config["spike_in"]["target_fraction_bases"]))
    spike_row = select_spike_in_row(
        _read_delimited_rows(Path(minimap2_config["paths"]["selected_genomes_csv"])),
        config["spike_in"].get("accession"),
        str(config["spike_in"].get("ani_bin", "99-99.9")),
        list(config["spike_in"].get("role_priority", ["test", "validation"])),
    )
    spike_id = str(spike_row["accession"])
    spike_sequence = _load_spike_sequence(spike_row, minimap2_config)
    if not spike_sequence:
        raise RuntimeError(f"Could not load spike-in sequence for {spike_id}")
    write_fasta(paths["spike_reference"], [(spike_id, spike_sequence)])
    _log(f"selected spike-in {spike_id} ({len(spike_sequence):,} bp); target spike bases={target_bases:,}", verbose=verbose)

    spike_records = _generate_spike_reads(config, minimap2_config, paths["spike_reference"], len(spike_sequence), target_bases, verbose=verbose)
    write_fasta(paths["spike_reads"], spike_records)
    spike_bases = sum(len(seq) for _, seq in spike_records)
    _log(f"generated {len(spike_records):,} spike reads ({spike_bases:,} bases)", verbose=verbose)

    if virtual_pool:
        _log(
            "using storage-efficient virtual mixed read pool; wastewater reads will be streamed during simulation",
            verbose=verbose,
        )
    else:
        _write_mixed_fasta_and_manifest(wastewater_fasta, spike_id, spike_records, paths["mixed_fasta"], paths["manifest"], verbose=verbose)
        _index_mixed_fasta(paths["mixed_fasta"], verbose=verbose)
    metadata = {
        "git_commit": get_git_commit(),
        "wastewater_fasta": str(wastewater_fasta),
        "wastewater_reads": ww_reads,
        "wastewater_bases": ww_bases,
        "spike_accession": spike_id,
        "spike_species": spike_row.get("species", ""),
        "spike_role": spike_row.get("role", ""),
        "spike_ani_bin": spike_row.get("ani_index_bin", ""),
        "spike_reference_bases": len(spike_sequence),
        "spike_target_bases": target_bases,
        "spike_generated_reads": len(spike_records),
        "spike_generated_bases": spike_bases,
        "virtual_mixed_read_pool": virtual_pool,
        "read_pool_strategy": "streaming_uniform_spike_insertion" if virtual_pool else "materialized_shuffled_fasta",
        "read_pool_seed": int(config.get("simreaduntil", {}).get("read_pool_shuffle_seed", config["project"].get("seed", 42))),
        "mixed_fasta": "" if virtual_pool else str(paths["mixed_fasta"]),
    }
    with open(paths["metadata"], "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    output_keys = {"spike_reference", "spike_reads", "metadata"}
    if not virtual_pool:
        output_keys.update({"mixed_fasta", "manifest"})
    return {key: str(value) for key, value in paths.items() if key in output_keys}


def _remove_legacy_prepared_outputs(paths: dict[str, Path]) -> None:
    for path in [paths["mixed_fasta"], paths["manifest"], Path(f"{paths['mixed_fasta']}.fai"), Path(f"{paths['mixed_fasta']}.gzi")]:
        if path.exists():
            path.unlink()


def _load_minimap2_config_with_tool_overrides(config: dict[str, Any]) -> dict[str, Any]:
    minimap2_config = load_checkv_fast_config(config["inputs"]["minimap2_config"])
    minimap2_config.setdefault("tools", {})
    for tool_name in ("minimap2", "badread"):
        if config.get("tools", {}).get(tool_name):
            minimap2_config["tools"][tool_name] = config["tools"][tool_name]
    return minimap2_config


def _fasta_stats(path: Path) -> tuple[int, int]:
    reads = 0
    bases = 0
    for record in iter_fasta(path):
        reads += 1
        bases += len(record.sequence)
    return reads, bases


def _read_delimited_rows(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def _load_spike_sequence(row: dict[str, str], config: dict[str, Any]) -> str:
    fasta_path = Path(row["fasta_path"])
    cache_dir = config.get("badread", {}).get("index_cache_dir")
    fasta_index = load_or_build_fasta_index(fasta_path, cache_dir)
    record = _select_fasta_index_record(row, fasta_index)
    if record is None:
        return ""
    return fetch_fasta_subsequence(fasta_path, record, 0, record.length)


def _generate_spike_reads(
    sim_config: dict[str, Any],
    minimap2_config: dict[str, Any],
    spike_reference: Path,
    spike_reference_bases: int,
    target_bases: int,
    *,
    verbose: bool,
) -> list[tuple[str, str]]:
    seed = int(sim_config["project"].get("seed", 42))
    max_attempts = int(sim_config["spike_in"].get("max_badread_attempts", 5))
    safety = float(sim_config["spike_in"].get("badread_coverage_safety_factor", 1.25))
    badread_dir = ensure_dir(simreaduntil_paths(sim_config)["root"] / "badread")
    records: list[tuple[str, str]] = []
    bases = 0
    for attempt in range(max_attempts):
        remaining = max(1, target_bases - bases)
        coverage = max(0.1, remaining / max(1, spike_reference_bases) * safety)
        cmd = build_fast_badread_command(minimap2_config, spike_reference, seed + attempt)
        _replace_command_arg(cmd, "--quantity", f"{coverage:.6f}x")
        fastq_path = badread_dir / f"spike_attempt{attempt + 1}.fastq"
        log_path = badread_dir / f"spike_attempt{attempt + 1}.stderr.log"
        _log(f"running Badread spike-in attempt {attempt + 1}: coverage={coverage:.3f}x", verbose=verbose)
        with open(fastq_path, "w", encoding="utf-8") as out_handle, open(log_path, "w", encoding="utf-8") as err_handle:
            subprocess.run(cmd, stdout=out_handle, stderr=err_handle, text=True, check=True, env=tool_env(minimap2_config))
        for seq in _iter_fastq_sequences(fastq_path):
            read_id = f"spike|{sim_config['spike_in'].get('accession', 'spike')}|read{len(records) + 1}"
            records.append((read_id, seq))
            bases += len(seq)
            if bases >= target_bases:
                return records
    if bases < target_bases:
        raise RuntimeError(f"Badread generated {bases:,} spike bases, below target {target_bases:,}")
    return records


def _replace_command_arg(cmd: list[str], name: str, value: str) -> None:
    idx = cmd.index(name)
    cmd[idx + 1] = value


def _iter_fastq_sequences(path: Path) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            seq = handle.readline().strip().upper()
            handle.readline()
            handle.readline()
            if seq:
                yield seq


def _write_mixed_fasta_and_manifest(
    wastewater_fasta: Path,
    spike_accession: str,
    spike_records: list[tuple[str, str]],
    mixed_fasta: Path,
    manifest_path: Path,
    *,
    verbose: bool,
) -> None:
    tmp_fasta = mixed_fasta.with_suffix(mixed_fasta.suffix + ".tmp")
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with open(tmp_fasta, "w", encoding="utf-8") as fasta_handle, open(tmp_manifest, "w", encoding="utf-8", newline="") as manifest_handle:
        writer = csv.DictWriter(manifest_handle, fieldnames=SPIKE_MANIFEST_FIELDS, delimiter="\t")
        writer.writeheader()
        count = 0
        for record in iter_fasta(wastewater_fasta):
            read_id = f"ww|{record.record_id}"
            _write_fasta_record(fasta_handle, read_id, record.sequence)
            writer.writerow({"read_id": read_id, "source": "ww", "source_accession": "", "original_read_id": record.record_id, "sequence_length": len(record.sequence)})
            count += 1
            if count % 250000 == 0:
                _log(f"mixed {count:,} wastewater reads", verbose=verbose)
        for read_id, seq in spike_records:
            _write_fasta_record(fasta_handle, read_id, seq)
            writer.writerow({"read_id": read_id, "source": "spike", "source_accession": spike_accession, "original_read_id": read_id, "sequence_length": len(seq)})
    tmp_fasta.replace(mixed_fasta)
    tmp_manifest.replace(manifest_path)


def virtual_mixed_read_records(
    wastewater_fasta: Path,
    spike_reads_fasta: Path,
    wastewater_reads: int,
    seed: int,
) -> Iterable[tuple[str, str]]:
    """Stream wastewater reads while inserting all spike reads at seeded uniform positions."""
    spike_records = [(record.record_id, record.sequence) for record in iter_fasta(spike_reads_fasta)]
    rng = np.random.default_rng(int(seed))
    if spike_records:
        order = rng.permutation(len(spike_records)).tolist()
        spike_records = [spike_records[index] for index in order]
        insertion_positions = sorted(
            int(position)
            for position in rng.integers(0, max(0, int(wastewater_reads)) + 1, size=len(spike_records))
        )
    else:
        insertion_positions = []

    spike_index = 0
    for wastewater_index, record in enumerate(iter_fasta(wastewater_fasta)):
        while spike_index < len(spike_records) and insertion_positions[spike_index] <= wastewater_index:
            yield spike_records[spike_index]
            spike_index += 1
        yield f"ww|{record.record_id}", record.sequence
    while spike_index < len(spike_records):
        yield spike_records[spike_index]
        spike_index += 1


def _write_fasta_record(handle: Any, read_id: str, sequence: str) -> None:
    handle.write(f">{read_id}\n")
    for start in range(0, len(sequence), 80):
        handle.write(sequence[start : start + 80] + "\n")


def _index_mixed_fasta(path: Path, *, verbose: bool) -> None:
    try:
        import pysam
    except ImportError:
        _log("pysam not importable; skipping FASTA index creation", verbose=verbose)
        return
    _log(f"indexing mixed FASTA for SimReadUntil: {path}", verbose=verbose)
    pysam.faidx(str(path))


@dataclass
class ViroCatchDecision:
    classifier_mode: str
    channel: int
    read_id: str
    chunk_bases: int
    source: str
    source_accession: str
    decision_stage: str
    minimap2_mapped: int
    minimap2_mapq: int
    minimap2_decision: int
    cnn_probability: str
    cnn_threshold: str
    cnn_decision: str
    final_decision: int

    @property
    def action(self) -> str:
        return virocatch_action_for_decision(self.final_decision)


class ViroCatchChunkDecider:
    def __init__(
        self,
        sim_config: dict[str, Any],
        minimap2_config: dict[str, Any],
        ml_config: dict[str, Any],
        checkpoint: Path,
        *,
        verbose: bool,
    ) -> None:
        self.sim_config = sim_config
        self.minimap2_config = minimap2_config
        self.ml_config = ml_config
        self.checkpoint = checkpoint
        self.verbose = verbose
        self.mode = classifier_mode(sim_config)
        self.chunk_bases = int(sim_config["simreaduntil"]["chunk_bases"])
        self.tmp_dir = ensure_dir(simreaduntil_paths(sim_config)["chunk_decisions_dir"])
        self.retain_chunk_decisions = bool(sim_config.get("storage", {}).get("retain_chunk_decisions", True))
        self.index_variant = ""
        self.preset = ""
        self.k = 0
        self.w = 0
        self.mapq = 0
        self.index_path = Path()
        if self.mode in {"virocatch", "minimap2"}:
            self.index_variant, self.preset, self.k, self.w, self.mapq, self.index_path = self._resolve_minimap2()
        self.thresholds: dict[int, float] = {}
        self.torch = None
        self.device = None
        self.module = None
        if self.mode in {"virocatch", "cnn"}:
            self.thresholds = _custom_fasta_cnn_thresholds(
                ml_config,
                checkpoint,
                device=sim_config.get("virocatch", {}).get("device"),
                batch_size=sim_config.get("virocatch", {}).get("cnn_batch_size"),
                verbose=verbose,
            )
            self.torch = require_torch()
            self.device = self.torch.device(sim_config.get("virocatch", {}).get("device") or ("cuda" if self.torch.cuda.is_available() else "cpu"))
            cnn_label = "CNN-only model" if self.mode == "cnn" else "ViroCatch CNN fallback"
            _log(f"loading {cnn_label} on {self.device}: {checkpoint}", verbose=verbose)
            self.module = AniBinaryLightningModule.load_from_checkpoint(str(checkpoint), config=ml_config, map_location=self.device)
            self.module.to(self.device)
            self.module.eval()
        elif self.mode == "minimap2":
            _log(f"using minimap2-only classifier: {self.index_variant} k={self.k} w={self.w} mapq>={self.mapq}", verbose=verbose)
        else:
            _log("using CNN-only classifier", verbose=verbose)
        self.batch_counter = 0

    def _resolve_minimap2(self) -> tuple[str, str, int, int, int, Path]:
        require_tools(self.minimap2_config, ["minimap2"])
        resolved = resolve_fast_hybrid_index_variants(self.minimap2_config, self.sim_config.get("virocatch", {}).get("hybrid_index_variants", "best_fair"), "")
        if len(resolved) != 1:
            raise RuntimeError("SimReadUntil ViroCatch supports exactly one minimap2 hybrid index variant.")
        index_variant = resolved[0]
        spec = next((item for item in minimap2_fast_index_specs(self.minimap2_config, validation=False) if item["index_variant"] == index_variant), None)
        if spec is None:
            raise RuntimeError(f"Could not resolve minimap2 index variant: {index_variant}")
        selected = _load_selected_params_by_policy(self.minimap2_config, Path(self.minimap2_config["paths"]["results_dir"])).get("", {})
        if index_variant not in selected:
            raise RuntimeError(f"Selected minimap2 params are missing {index_variant} in {self.minimap2_config['paths']['results_dir']}")
        params = selected[index_variant]
        k, w, mapq = int(params["k"]), int(params["w"]), int(params["mapq_threshold"])
        index_path = Path(self.minimap2_config["paths"]["index_dir"]) / f"{index_variant}_k{k}_w{w}.mmi"
        source_fasta = Path(self.minimap2_config["paths"]["index_fasta_dir"]) / spec["fasta_name"]
        if not index_path.exists():
            build_index(self.minimap2_config["tools"].get("minimap2", "minimap2"), source_fasta, index_path, preset=spec["preset"], k=k, w=w)
        return index_variant, spec["preset"], k, w, mapq, index_path

    def decide(self, chunks: list[tuple[int, str, str, str, int]]) -> list[ViroCatchDecision]:
        if not chunks:
            return []
        self.batch_counter += 1
        batch_id = self.batch_counter
        fasta_path = self.tmp_dir / f"chunks_{batch_id:08d}.fasta"
        paf_path = self.tmp_dir / f"chunks_{batch_id:08d}.paf"
        records = [(read_id, seq[: self.chunk_bases].upper()) for _channel, read_id, seq, _quality, _estimated in chunks]
        alignments: dict[str, dict[str, Any]] = {}
        if self.mode in {"virocatch", "minimap2"}:
            write_fasta(fasta_path, records)
            run_mapping(
                self.minimap2_config["tools"].get("minimap2", "minimap2"),
                self.preset,
                int(self.minimap2_config["minimap2"].get("threads", 1)),
                self.index_path,
                fasta_path,
                paf_path,
                quiet_stderr=bool(self.sim_config.get("simreaduntil", {}).get("quiet_minimap2", True)),
            )
            alignments = parse_paf_best(paf_path)
            if not self.retain_chunk_decisions:
                for path in [fasta_path, paf_path]:
                    if path.exists():
                        path.unlink()
        cnn_rows: list[dict[str, Any]] = []
        base_decisions: dict[str, ViroCatchDecision] = {}
        for channel, read_id, seq, _quality, _estimated in chunks:
            aln = alignments.get(read_id, {})
            mapped = int(bool(aln))
            mapq = int(aln.get("mapq", 0) or 0)
            mm_decision = int(mapped and mapq >= self.mapq)
            source, source_accession = _source_from_read_id(read_id)
            decision_stage = "minimap2"
            final_decision = mm_decision
            if self.mode == "cnn":
                decision_stage = "cnn"
                final_decision = 0
            elif self.mode == "virocatch" and not mm_decision:
                decision_stage = "cnn"
            decision = ViroCatchDecision(
                classifier_mode=self.mode,
                channel=int(channel),
                read_id=read_id,
                chunk_bases=len(seq[: self.chunk_bases]),
                source=source,
                source_accession=source_accession,
                decision_stage=decision_stage,
                minimap2_mapped=mapped,
                minimap2_mapq=mapq,
                minimap2_decision=mm_decision,
                cnn_probability="",
                cnn_threshold="",
                cnn_decision="",
                final_decision=final_decision,
            )
            base_decisions[read_id] = decision
            if self.mode == "cnn" or (self.mode == "virocatch" and not mm_decision):
                cnn_rows.append(_chunk_tensor_row(read_id, seq[: self.chunk_bases], self.chunk_bases, source, source_accession))
        cnn_updates = self._predict_cnn(cnn_rows)
        for read_id, probability, threshold, cnn_decision in cnn_updates:
            decision = base_decisions[read_id]
            decision.cnn_probability = f"{probability:.8f}"
            decision.cnn_threshold = f"{threshold:.8f}"
            decision.cnn_decision = str(cnn_decision)
            decision.final_decision = int(cnn_decision)
        return [base_decisions[read_id] for _channel, read_id, _seq, _quality, _estimated in chunks]

    def _predict_cnn(self, rows: list[dict[str, Any]]) -> list[tuple[str, float, float, int]]:
        if not rows:
            return []
        if self.module is None or self.torch is None or self.device is None:
            raise RuntimeError(f"CNN predictions requested in {self.mode} mode, but CNN was not loaded.")
        out: list[tuple[str, float, float, int]] = []
        batch_size = int(self.sim_config.get("virocatch", {}).get("cnn_batch_size") or self.ml_config.get("evaluation", {}).get("batch_size", 1024))
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            tensor_batch = tensorize_batch(chunk, self.ml_config["model"]["type"], self.ml_config["model"])
            tensor_batch["prefix_lengths"] = [int(item["prefix_length"]) for item in chunk]
            tensor_batch = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in tensor_batch.items()}
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            with self.torch.no_grad():
                logits = self.module(tensor_batch)
                probs = self.torch.sigmoid(logits)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            for row, prob in zip(chunk, probs.detach().cpu().tolist()):
                prefix_length = int(row["prefix_length"])
                threshold = float(self.thresholds.get(prefix_length, 0.5))
                out.append((str(row["read_id"]), float(prob), threshold, int(float(prob) >= threshold)))
        return out


def _chunk_tensor_row(read_id: str, sequence: str, prefix_length: int, source: str, source_accession: str) -> dict[str, Any]:
    return {
        "read_id": read_id,
        "dataset": "simreaduntil",
        "source_accession": source_accession,
        "source_class": source,
        "negative_group": "" if source == "spike" else "wastewater",
        "species": "unknown",
        "genus": "unknown",
        "family": "unknown",
        "label": int(source == "spike"),
        "prefix_length": int(prefix_length),
        "sequence": sequence,
    }


def _source_from_read_id(read_id: str) -> tuple[str, str]:
    if read_id.startswith("spike|"):
        parts = read_id.split("|", 3)
        return "spike", parts[1] if len(parts) > 1 else "spike"
    if read_id.startswith("ww|"):
        return "ww", ""
    return "unknown", ""


def run_simreaduntil_virocatch(
    config: dict[str, Any],
    *,
    force: bool = False,
    skip_complete: bool = False,
    verbose: bool = True,
) -> dict[str, str]:
    paths = simreaduntil_paths(config)
    mode = classifier_mode(config)
    virtual_pool = uses_virtual_mixed_read_pool(config)
    if skip_complete and not force:
        status, details = run_stage_status(config)
        if status == "complete":
            _log(f"run outputs already complete; skipping: {paths['root']}", verbose=verbose)
            return {"run_root": str(paths["root"]), "status": "skipped_complete"}
        if status == "partial":
            raise RuntimeError(
                "Run outputs are partial; repair them or rerun explicitly with --force. "
                f"Details: {'; '.join(details)}"
            )
    existing = [paths["live_seqsum"], paths["action_log"], paths["legacy_action_log"], paths["action_results"]]
    present = [path for path in existing if _existing_plain_or_gzip(path) is not None]
    if present and not force:
        raise RuntimeError(f"Run outputs already exist. Use --force to overwrite. Existing: {', '.join(map(str, present))}")
    if virtual_pool:
        missing_prepared = [path for path in [paths["metadata"], paths["spike_reads"]] if not path.exists()]
        if missing_prepared:
            raise RuntimeError(f"Missing virtual prepared inputs: {', '.join(map(str, missing_prepared))}")
    elif not paths["mixed_fasta"].exists():
        raise RuntimeError(f"Missing prepared mixed FASTA: {paths['mixed_fasta']}")
    _validate_runtime(config)
    _clear_run_outputs(paths)

    from simreaduntil.simulator.gap_sampling.constant_gaps_until_blocked import ConstantGapsUntilBlocked
    from simreaduntil.simulator.readpool import ReadPoolFromFile, ReadPoolFromIterable, ThreadedReadPoolWrapper
    from simreaduntil.simulator.readswriter import CompoundReadsWriter, RotatingFileReadsWriter
    from simreaduntil.simulator.simfasta_to_seqsum import SequencingSummaryWriter
    from simreaduntil.simulator.simulator import ONTSimulator
    from simreaduntil.simulator.simulator_params import SimParams

    minimap2_config = _load_minimap2_config_with_tool_overrides(config)
    ml_config: dict[str, Any] = {}
    checkpoint = Path(config["inputs"].get("checkpoint") or "")
    if mode in {"virocatch", "cnn"}:
        ml_config = load_config(config["inputs"]["ml_config"])
        checkpoint = Path(config["inputs"].get("checkpoint") or _default_checkpoint_path(ml_config))
        if not checkpoint.exists():
            raise RuntimeError(f"CNN checkpoint does not exist: {checkpoint}")
    decider = ViroCatchChunkDecider(config, minimap2_config, ml_config, checkpoint, verbose=verbose)

    n_channels = int(config["simreaduntil"]["channels"])
    control_channels, ads_channels = split_control_ads_channels(n_channels, float(config["simreaduntil"]["ads_fraction"]), int(config["project"].get("seed", 42)))
    treatment_label = CLASSIFIER_MODE_LABELS[mode]
    channel_condition = {channel: "control" for channel in control_channels}
    channel_condition.update({channel: treatment_label for channel in ads_channels})
    _write_channel_status(paths["channel_status"], channel_condition)

    sim_cfg = config["simreaduntil"]
    shuffle_seed = int(sim_cfg.get("read_pool_shuffle_seed", config["project"].get("seed", 42)))
    if virtual_pool:
        metadata = _read_json_path(paths["metadata"])
        wastewater_fasta = Path(str(metadata.get("wastewater_fasta") or config["inputs"]["wastewater_fasta"]))
        if not wastewater_fasta.exists():
            raise RuntimeError(f"Missing wastewater FASTA for virtual read pool: {wastewater_fasta}")
        virtual_records = virtual_mixed_read_records(
            wastewater_fasta,
            paths["spike_reads"],
            int(metadata.get("wastewater_reads", 0) or 0),
            shuffle_seed,
        )
        _log(f"streaming virtual mixed read pool with seeded spike insertion ({shuffle_seed})", verbose=verbose)
        base_read_pool = ReadPoolFromIterable(iter(virtual_records))
    else:
        shuffle_reads = bool(sim_cfg.get("shuffle_reads", True))
        shuffle_state = np.random.default_rng(shuffle_seed) if shuffle_reads else None
        if shuffle_reads:
            _log(f"shuffling mixed read pool deterministically with seed {shuffle_seed}", verbose=verbose)
        base_read_pool = ReadPoolFromFile(paths["mixed_fasta"], shuffle_rand_state=shuffle_state)
    read_pool = ThreadedReadPoolWrapper(base_read_pool, queue_size=2 * n_channels)

    seqsum_writer = SequencingSummaryWriter(open(paths["live_seqsum"], "w", encoding="utf-8"))
    if writes_simulated_reads(config):
        reads_writer = CompoundReadsWriter(
            [
                RotatingFileReadsWriter(paths["reads_dir"], "reads_", max_reads_per_file=4000),
                seqsum_writer,
            ]
        )
    else:
        _log("simulated read FASTA writing disabled; retaining sequencing summary and action logs", verbose=verbose)
        reads_writer = seqsum_writer
    gap_samplers = {
        f"chan{channel}": ConstantGapsUntilBlocked(
            short_gap_length=float(sim_cfg.get("short_gap_seconds", 0.4)),
            long_gap_length=float(sim_cfg.get("long_gap_seconds", 10.0)),
            prob_long_gap=float(sim_cfg.get("long_gap_probability", 0.05)),
            time_until_blocked=np.inf,
            read_delay=float(sim_cfg.get("read_delay_seconds", 0.05)),
        )
        for channel in range(1, n_channels + 1)
    }
    sim_params = SimParams(
        gap_samplers=gap_samplers,
        bp_per_second=float(sim_cfg.get("bp_per_second", 450)),
        default_unblock_duration=float(sim_cfg.get("unblock_duration", 0.1)),
        min_chunk_size=int(sim_cfg.get("chunk_bases", 400)),
        seed=int(config["project"].get("seed", 42)),
    )
    duration = sim_cfg.get("duration_seconds")
    duration = None if duration is None else float(duration)
    progress_every = int(sim_cfg.get("progress_every_steps", 250) or 0)
    batch_size = int(sim_cfg.get("batch_size", len(ads_channels)) or len(ads_channels))
    decided_reads: set[str] = set()
    total_decisions = 0
    start = time.perf_counter()
    _log(f"running SimReadUntil classifier mode: {treatment_label}", verbose=verbose)
    with read_pool, reads_writer:
        simulator = ONTSimulator(read_pool=read_pool, reads_writer=reads_writer, sim_params=sim_params, output_dir=paths["root"])
        simulator.sync_start(0)
        t = 0.0
        step = int(sim_cfg.get("chunk_bases", 400)) / float(sim_cfg.get("bp_per_second", 450))
        with open(paths["action_log"], "w", encoding="utf-8", newline="") as action_handle, open(paths["action_results"], "w", encoding="utf-8", newline="") as result_handle:
            action_writer = csv.DictWriter(action_handle, fieldnames=ACTION_LOG_FIELDS, delimiter="\t", extrasaction="ignore")
            result_writer = csv.DictWriter(result_handle, fieldnames=ACTION_RESULT_FIELDS, delimiter="\t", extrasaction="ignore")
            action_writer.writeheader()
            result_writer.writeheader()
            step_idx = 0
            while True:
                if duration is not None and t >= duration:
                    break
                if getattr(simulator, "_all_channels_finished")():
                    break
                t += step
                step_idx += 1
                simulator.sync_forward(t)
                raw_chunks = list(simulator.get_basecalled_read_chunks(batch_size=batch_size, channel_subset=ads_channels))
                chunks = [chunk for chunk in raw_chunks if chunk[1] and chunk[1] not in decided_reads]
                decisions = decider.decide(chunks)
                stop_reads = [(decision.channel, decision.read_id) for decision in decisions if decision.action == "stop_receiving"]
                unblock_reads = [(decision.channel, decision.read_id) for decision in decisions if decision.action == "unblock"]
                if stop_reads:
                    simulator.stop_receiving_batch(stop_reads)
                if unblock_reads:
                    simulator.unblock_read_batch(unblock_reads)
                simulator.sync_forward(0, delta=True)
                for decision in decisions:
                    decided_reads.add(decision.read_id)
                    total_decisions += 1
                    action_writer.writerow(_decision_log_row(decision, t, channel_condition))
                for read_id, action_time, channel, action_type, result in simulator.get_action_results(clear=True):
                    result_writer.writerow(
                        {
                            "read_id": read_id,
                            "time": f"{float(action_time):.6f}",
                            "channel": channel,
                            "action_type": action_type.to_str() if hasattr(action_type, "to_str") else str(action_type),
                            "success": int(bool(result)),
                        }
                    )
                if progress_every and step_idx % progress_every == 0:
                    _log(f"sim t={t:.1f}s steps={step_idx:,} decisions={total_decisions:,}", verbose=verbose)
            simulator.sync_stop()
    if compresses_run_logs(config):
        shutil.move(paths["live_seqsum"], paths["seqsum"])
        compressed_paths = {
            "seqsum": _gzip_file(paths["seqsum"]),
            "action_log": _gzip_file(paths["action_log"]),
            "action_results": _gzip_file(paths["action_results"]),
        }
        _log("compressed sequencing summary and action logs", verbose=verbose)
    else:
        shutil.copyfile(paths["live_seqsum"], paths["seqsum"])
        compressed_paths = {
            "seqsum": paths["seqsum"],
            "action_log": paths["action_log"],
            "action_results": paths["action_results"],
        }
    _log(f"simulation finished in {time.perf_counter() - start:.1f}s with {total_decisions:,} {treatment_label} decisions", verbose=verbose)
    outputs = {
        "seqsum": str(compressed_paths["seqsum"]),
        "action_log": str(compressed_paths["action_log"]),
        "action_results": str(compressed_paths["action_results"]),
    }
    if paths["live_seqsum"].exists():
        outputs["live_seqsum"] = str(paths["live_seqsum"])
    return outputs


def _gzip_file(path: Path) -> Path:
    compressed = Path(f"{path}.gz")
    with open(path, "rb") as source, gzip.open(compressed, "wb") as destination:
        shutil.copyfileobj(source, destination)
    path.unlink()
    return compressed


def _validate_runtime(config: dict[str, Any]) -> None:
    mode = classifier_mode(config)
    if mode in {"virocatch", "cnn"}:
        require_torch()
    _ensure_simreaduntil_importable(config)
    if mode in {"virocatch", "minimap2"}:
        minimap2_config = _load_minimap2_config_with_tool_overrides(config)
        require_tools(minimap2_config, ["minimap2"])


def _ensure_simreaduntil_importable(config: dict[str, Any]) -> None:
    try:
        import simreaduntil  # noqa: F401
    except ImportError as exc:
        source = config.get("runtime", {}).get("simreaduntil_source", "")
        if source:
            src_path = Path(source) / "src"
            if src_path.exists():
                sys.path.insert(0, str(src_path))
                try:
                    import simreaduntil  # noqa: F401

                    return
                except ImportError:
                    pass
        raise RuntimeError(f"simreaduntil is not importable. Install or expose local checkout: {source}") from exc
    _validate_simreaduntil_dependencies()


def _validate_simreaduntil_dependencies() -> None:
    required_modules = [
        "dill",
        "googleapiclient",
        "grpc",
        "intervaltree",
        "more_itertools",
        "pyfastx",
        "toml",
        "simreaduntil.simulator.gap_sampling.constant_gaps_until_blocked",
        "simreaduntil.simulator.readpool",
        "simreaduntil.simulator.readswriter",
        "simreaduntil.simulator.simfasta_to_seqsum",
        "simreaduntil.simulator.simulator",
        "simreaduntil.simulator.simulator_params",
    ]
    for module_name in required_modules:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            missing = exc.name or module_name
            raise RuntimeError(
                f"SimReadUntil dependency '{missing}' is not importable. "
                "Install the missing package in the active genomic-transformer environment "
                f"(for example: python -m pip install {missing})."
            ) from exc


def _clear_run_outputs(paths: dict[str, Path]) -> None:
    for path in [paths["reads_dir"], paths["chunk_decisions_dir"]]:
        if path.exists():
            shutil.rmtree(path)
    for path in [paths["live_seqsum"], paths["seqsum"], paths["action_log"], paths["legacy_action_log"], paths["action_results"], paths["channel_status"]]:
        if path.exists():
            path.unlink()
        compressed = Path(f"{path}.gz")
        if compressed.exists():
            compressed.unlink()
    ensure_dir(paths["root"])


def _write_channel_status(path: Path, channel_condition: dict[int, str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["channel", "condition"], delimiter="\t")
        writer.writeheader()
        for channel in sorted(channel_condition):
            writer.writerow({"channel": channel, "condition": channel_condition[channel]})


def _decision_log_row(decision: ViroCatchDecision, sim_time: float, channel_condition: dict[int, str]) -> dict[str, Any]:
    return {
        "time": f"{sim_time:.6f}",
        "classifier_mode": decision.classifier_mode,
        "channel": decision.channel,
        "condition": channel_condition.get(decision.channel, "unknown"),
        "read_id": decision.read_id,
        "source": decision.source,
        "source_accession": decision.source_accession,
        "chunk_bases": decision.chunk_bases,
        "decision_stage": decision.decision_stage,
        "minimap2_mapped": decision.minimap2_mapped,
        "minimap2_mapq": decision.minimap2_mapq,
        "minimap2_decision": decision.minimap2_decision,
        "cnn_probability": decision.cnn_probability,
        "cnn_threshold": decision.cnn_threshold,
        "cnn_decision": decision.cnn_decision,
        "final_decision": decision.final_decision,
        "action": decision.action,
    }


def plot_simreaduntil_virocatch_outputs(config: dict[str, Any], *, force: bool = False, verbose: bool = True) -> dict[str, str]:
    run_roots = list(config.get("plotting", {}).get("run_roots", []) or [])
    if run_roots:
        return plot_simreaduntil_multi_run_outputs(config, run_roots, verbose=verbose)
    paths = simreaduntil_paths(config)
    seqsum_path = _existing_plain_or_gzip(paths["seqsum"])
    if seqsum_path is None:
        raise RuntimeError(f"Missing sequencing summary: {paths['seqsum']}")
    ensure_dir(paths["root"] / "figures")
    seqsum_rows = _read_tsv_path(seqsum_path)
    channel_condition = _channel_condition_map(_read_tsv_path(paths["channel_status"]), seqsum_rows)
    action_rows = _read_action_rows(paths)
    metadata = _read_json_path(paths["metadata"])
    time_bin = float(config.get("plotting", {}).get("time_bin_seconds", 60))
    enrichment_rows = enrichment_over_time_rows(seqsum_rows, channel_condition, time_bin)
    coverage_rows = final_coverage_rows(seqsum_rows, channel_condition, int(metadata.get("spike_reference_bases", 1) or 1))
    pore_rows = pore_state_over_time_rows(seqsum_rows, action_rows, channel_condition, time_bin)
    classifier_metric_rows = classifier_metric_over_time_rows(action_rows, time_bin)
    _write_csv(paths["enrichment"], enrichment_rows, ENRICHMENT_FIELDS)
    _write_csv(paths["coverage"], coverage_rows, COVERAGE_FIELDS)
    _write_csv(paths["pores"], pore_rows, PORE_FIELDS)
    _write_csv(paths["classifier_metrics"], classifier_metric_rows, CLASSIFIER_METRIC_FIELDS)
    outputs = {
        "enrichment": str(paths["enrichment"]),
        "coverage": str(paths["coverage"]),
        "pores": str(paths["pores"]),
        "classifier_metrics": str(paths["classifier_metrics"]),
    }
    outputs.update(_plot_simreaduntil_figures(paths, enrichment_rows, coverage_rows, pore_rows, classifier_metric_rows, verbose=verbose))
    return outputs


def plot_simreaduntil_multi_run_outputs(config: dict[str, Any], run_roots: list[str], *, verbose: bool = True) -> dict[str, str]:
    base_paths = simreaduntil_paths(config)
    fig_dir = ensure_dir(base_paths["root"] / "figures")
    time_bin = float(config.get("plotting", {}).get("time_bin_seconds", 60))
    all_enrichment: list[dict[str, Any]] = []
    all_coverage: list[dict[str, Any]] = []
    all_pores: list[dict[str, Any]] = []
    all_classifier_metrics: list[dict[str, Any]] = []
    for run_root in run_roots:
        run_config = json.loads(json.dumps(config))
        run_config.setdefault("outputs", {})["root"] = run_root
        paths = simreaduntil_paths(run_config)
        seqsum_path = _existing_plain_or_gzip(paths["seqsum"])
        if seqsum_path is None:
            raise RuntimeError(f"Missing sequencing summary for run root {run_root}: {paths['seqsum']}")
        seqsum_rows = _read_tsv_path(seqsum_path)
        channel_condition = _channel_condition_map(_read_tsv_path(paths["channel_status"]), seqsum_rows)
        action_rows = _read_action_rows(paths)
        metadata = _read_json_path(paths["metadata"])
        run_label = _run_label_from_rows(action_rows, channel_condition, run_root)
        for row in enrichment_over_time_rows(seqsum_rows, channel_condition, time_bin):
            all_enrichment.append({**row, "run_label": run_label, "run_root": run_root})
        for row in final_coverage_rows(seqsum_rows, channel_condition, int(metadata.get("spike_reference_bases", 1) or 1)):
            all_coverage.append({**row, "run_label": run_label, "run_root": run_root})
        for row in pore_state_over_time_rows(seqsum_rows, action_rows, channel_condition, time_bin):
            all_pores.append({**row, "run_label": run_label, "run_root": run_root})
        for row in classifier_metric_over_time_rows(action_rows, time_bin):
            all_classifier_metrics.append({**row, "run_label": run_label, "run_root": run_root})
    multi_enrichment = base_paths["root"] / "enrichment_over_time_multi.csv"
    multi_coverage = base_paths["root"] / "coverage_summary_multi.csv"
    multi_pores = base_paths["root"] / "pore_state_over_time_multi.csv"
    multi_classifier_metrics = base_paths["root"] / "classifier_metrics_over_time_multi.csv"
    _write_csv(multi_enrichment, all_enrichment, ["run_label", "run_root", *ENRICHMENT_FIELDS])
    _write_csv(multi_coverage, all_coverage, ["run_label", "run_root", *COVERAGE_FIELDS])
    _write_csv(multi_pores, all_pores, ["run_label", "run_root", *PORE_FIELDS])
    _write_csv(multi_classifier_metrics, all_classifier_metrics, ["run_label", "run_root", *CLASSIFIER_METRIC_FIELDS])
    plt = _import_matplotlib_pyplot()
    outputs = {
        "multi_enrichment": str(multi_enrichment),
        "multi_coverage": str(multi_coverage),
        "multi_pores": str(multi_pores),
        "multi_classifier_metrics": str(multi_classifier_metrics),
        "multi_absolute_enrichment_over_time": str(_plot_enrichment(all_enrichment, fig_dir / "absolute_enrichment_over_time_multi.png", plt)),
        "multi_final_absolute_coverage": str(_plot_coverage(all_coverage, fig_dir / "final_absolute_coverage_multi.png", plt)),
        "multi_pores_over_time": str(_plot_pores(all_pores, fig_dir / "pores_over_time_multi.png", plt)),
        "multi_classifier_metrics_over_time": str(_plot_classifier_metrics(all_classifier_metrics, fig_dir / "classifier_metrics_over_time_multi.png", plt)),
    }
    _log(f"wrote combined figures under {fig_dir}", verbose=verbose)
    return outputs


def _run_label_from_rows(action_rows: list[dict[str, str]], channel_condition: dict[Any, str], run_root: str) -> str:
    for row in action_rows:
        mode = str(row.get("classifier_mode", "")).strip().lower()
        if mode:
            return CLASSIFIER_MODE_LABELS.get(mode, mode)
    treatments = sorted({str(condition) for condition in channel_condition.values() if str(condition) != "control"})
    if len(treatments) == 1:
        treatment = treatments[0]
        return CLASSIFIER_MODE_LABELS.get(treatment.lower(), treatment)
    if len(treatments) > 1:
        return "+".join(CLASSIFIER_MODE_LABELS.get(treatment.lower(), treatment) for treatment in treatments)
    return Path(run_root).name


def _read_tsv_path(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _read_action_rows(paths: dict[str, Path]) -> list[dict[str, str]]:
    path = _existing_plain_or_gzip(paths["action_log"]) or _existing_plain_or_gzip(paths["legacy_action_log"])
    return _read_tsv_path(path) if path is not None else []


def _existing_plain_or_gzip(path: Path) -> Path | None:
    if path.exists():
        return path
    compressed = Path(f"{path}.gz")
    return compressed if compressed.exists() else None


def _read_json_path(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _channel_condition_map(status_rows: list[dict[str, str]], seqsum_rows: list[dict[str, str]] | None = None) -> dict[str, str]:
    seqsum_channels = {str(row.get("channel", "")).strip() for row in (seqsum_rows or [])}
    zero_based_simreaduntil_names = "chan0" in seqsum_channels
    out: dict[str, str] = {}
    for row in status_rows:
        raw = str(row.get("channel", "")).strip()
        condition = str(row.get("condition", "unknown"))
        if not raw:
            continue
        out[raw] = condition
        channel_num = _channel_number(raw)
        if channel_num is None:
            continue
        out[str(channel_num)] = condition
        out[f"chan{channel_num - 1 if zero_based_simreaduntil_names else channel_num}"] = condition
    return out


def _channel_number(value: Any) -> int | None:
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("chan"):
        raw = raw[4:]
    try:
        return int(float(raw))
    except ValueError:
        return None


def _condition_for_channel(value: Any, channel_condition: dict[Any, str]) -> str:
    raw = str(value).strip()
    if raw in channel_condition:
        return channel_condition[raw]
    channel_num = _channel_number(raw)
    if channel_num is not None:
        if channel_num in channel_condition:
            return channel_condition[channel_num]
        if str(channel_num) in channel_condition:
            return channel_condition[str(channel_num)]
    return "unknown"


def enrichment_over_time_rows(seqsum_rows: list[dict[str, str]], channel_condition: dict[Any, str], time_bin_seconds: float) -> list[dict[str, Any]]:
    cumulative: dict[str, dict[str, float]] = defaultdict(lambda: {"total_bases": 0.0, "spike_bases": 0.0})
    events: dict[int, list[dict[str, str]]] = defaultdict(list)
    max_bin = 0
    for row in seqsum_rows:
        condition = _condition_for_channel(row.get("channel", ""), channel_condition)
        start = float(row.get("start_time", 0) or 0)
        bin_idx = int(start // time_bin_seconds)
        events[bin_idx].append({**row, "condition": condition})
        max_bin = max(max_bin, bin_idx)
    out: list[dict[str, Any]] = []
    for bin_idx in range(max_bin + 1):
        for row in events.get(bin_idx, []):
            condition = row["condition"]
            bases = float(row.get("sequence_length_template", 0) or 0)
            source, _accession = _source_from_read_id(row.get("read_id", ""))
            cumulative[condition]["total_bases"] += bases
            if source == "spike":
                cumulative[condition]["spike_bases"] += bases
        control_fraction = _fraction(cumulative["control"]["spike_bases"], cumulative["control"]["total_bases"])
        for condition in _ordered_conditions(cumulative):
            total = cumulative[condition]["total_bases"]
            spike = cumulative[condition]["spike_bases"]
            fraction = _fraction(spike, total)
            enrichment = fraction / control_fraction if control_fraction > 0 else ""
            out.append(
                {
                    "time_bin": int((bin_idx + 1) * time_bin_seconds),
                    "condition": condition,
                    "total_bases": int(total),
                    "spike_bases": int(spike),
                    "spike_fraction": f"{fraction:.8f}",
                    "absolute_enrichment_vs_control": f"{enrichment:.6f}" if enrichment != "" else "",
                }
            )
    return out


def final_coverage_rows(seqsum_rows: list[dict[str, str]], channel_condition: dict[Any, str], spike_reference_bases: int) -> list[dict[str, Any]]:
    accum: dict[str, dict[str, int]] = defaultdict(lambda: {"spike_reads": 0, "spike_bases": 0})
    for row in seqsum_rows:
        condition = _condition_for_channel(row.get("channel", ""), channel_condition)
        source, _accession = _source_from_read_id(row.get("read_id", ""))
        if source != "spike":
            continue
        accum[condition]["spike_reads"] += 1
        accum[condition]["spike_bases"] += int(float(row.get("sequence_length_template", 0) or 0))
    out = []
    for condition in _ordered_conditions(accum):
        values = accum[condition]
        coverage = values["spike_bases"] / max(1, spike_reference_bases)
        out.append(
            {
                "condition": condition,
                "spike_reads": values["spike_reads"],
                "spike_bases": values["spike_bases"],
                "spike_reference_bases": spike_reference_bases,
                "mean_coverage": f"{coverage:.6f}",
            }
        )
    return out


def pore_state_over_time_rows(
    seqsum_rows: list[dict[str, str]],
    action_rows: list[dict[str, str]],
    channel_condition: dict[Any, str],
    time_bin_seconds: float,
) -> list[dict[str, Any]]:
    max_time = 0.0
    intervals: list[tuple[float, float, str]] = []
    for row in seqsum_rows:
        condition = _condition_for_channel(row.get("channel", ""), channel_condition)
        start = float(row.get("start_time", 0) or 0)
        duration = float(row.get("duration", 0) or 0)
        intervals.append((start, start + duration, condition))
        max_time = max(max_time, start + duration)
    action_bins: dict[tuple[int, str, str], int] = defaultdict(int)
    for row in action_rows:
        bin_idx = int(float(row.get("time", 0) or 0) // time_bin_seconds)
        action_bins[(bin_idx, row.get("condition", "unknown"), row.get("action", ""))] += 1
        max_time = max(max_time, float(row.get("time", 0) or 0))
    out = []
    max_bin = int(max_time // time_bin_seconds) if max_time else 0
    for bin_idx in range(max_bin + 1):
        t = (bin_idx + 1) * time_bin_seconds
        for condition in _ordered_conditions({condition: {} for condition in set(channel_condition.values())}):
            active = sum(1 for start, end, item_condition in intervals if item_condition == condition and start <= t < end)
            out.append(
                {
                    "time_bin": int(t),
                    "condition": condition,
                    "active_pores": active,
                    "unblock_actions": action_bins[(bin_idx, condition, "unblock")],
                    "stop_receiving_actions": action_bins[(bin_idx, condition, "stop_receiving")],
                }
            )
    return out


def classifier_metric_over_time_rows(action_rows: list[dict[str, str]], time_bin_seconds: float) -> list[dict[str, Any]]:
    events: dict[int, list[dict[str, str]]] = defaultdict(list)
    max_bin = 0
    for row in action_rows:
        condition = str(row.get("condition", "unknown") or "unknown")
        if condition == "control":
            continue
        bin_idx = int(float(row.get("time", 0) or 0) // time_bin_seconds)
        events[bin_idx].append(row)
        max_bin = max(max_bin, bin_idx)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    out: list[dict[str, Any]] = []
    conditions = sorted({str(row.get("condition", "unknown") or "unknown") for row in action_rows if str(row.get("condition", "unknown") or "unknown") != "control"})
    for bin_idx in range(max_bin + 1):
        for row in events.get(bin_idx, []):
            condition = str(row.get("condition", "unknown") or "unknown")
            truth = 1 if str(row.get("source", "")) == "spike" else 0
            pred = int(float(row.get("final_decision", 0) or 0))
            if truth and pred:
                counts[condition]["tp"] += 1
            elif not truth and pred:
                counts[condition]["fp"] += 1
            elif not truth and not pred:
                counts[condition]["tn"] += 1
            else:
                counts[condition]["fn"] += 1
        for condition in conditions:
            values = counts[condition]
            tp = values["tp"]
            fp = values["fp"]
            tn = values["tn"]
            fn = values["fn"]
            evaluated = tp + fp + tn + fn
            accuracy = _fraction(tp + tn, evaluated)
            precision = _fraction(tp, tp + fp)
            recall = _fraction(tp, tp + fn)
            f1 = _fraction(2 * precision * recall, precision + recall)
            out.append(
                {
                    "time_bin": int((bin_idx + 1) * time_bin_seconds),
                    "condition": condition,
                    "evaluated_reads": evaluated,
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "accuracy": f"{accuracy:.8f}",
                    "precision": f"{precision:.8f}",
                    "recall": f"{recall:.8f}",
                    "f1": f"{f1:.8f}",
                }
            )
    return out


def _fraction(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _ordered_conditions(values: dict[Any, Any]) -> list[str]:
    conditions = {str(condition) for condition in values.keys()}
    conditions.update({"control"})
    ordered = ["control"]
    ordered.extend(sorted(condition for condition in conditions if condition != "control"))
    return ordered


def _plot_simreaduntil_figures(
    paths: dict[str, Path],
    enrichment_rows: list[dict[str, Any]],
    coverage_rows: list[dict[str, Any]],
    pore_rows: list[dict[str, Any]],
    classifier_metric_rows: list[dict[str, Any]],
    *,
    verbose: bool,
) -> dict[str, str]:
    plt = _import_matplotlib_pyplot()
    fig_dir = ensure_dir(paths["root"] / "figures")
    outputs: dict[str, str] = {}
    outputs["absolute_enrichment_over_time"] = str(_plot_enrichment(enrichment_rows, fig_dir / "absolute_enrichment_over_time.png", plt))
    outputs["final_absolute_coverage"] = str(_plot_coverage(coverage_rows, fig_dir / "final_absolute_coverage.png", plt))
    outputs["pores_over_time"] = str(_plot_pores(pore_rows, fig_dir / "pores_over_time.png", plt))
    outputs["classifier_metrics_over_time"] = str(_plot_classifier_metrics(classifier_metric_rows, fig_dir / "classifier_metrics_over_time.png", plt))
    _log(f"wrote figures under {fig_dir}", verbose=verbose)
    return outputs


def _import_matplotlib_pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting SimReadUntil outputs.") from exc
    return plt


def _row_plot_label(row: dict[str, Any]) -> str:
    condition = str(row.get("condition", ""))
    run_label = str(row.get("run_label", ""))
    if condition == "control":
        return "control" if not run_label else f"control ({run_label})"
    return run_label or CLASSIFIER_MODE_LABELS.get(condition.lower(), condition)


def _plot_enrichment(rows: list[dict[str, Any]], output: Path, plt: Any) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[_row_plot_label(row)].append(row)
    for label, items in by_condition.items():
        if label.startswith("control"):
            continue
        ax.plot([float(row["time_bin"]) for row in items], [float(row["absolute_enrichment_vs_control"] or 0) for row in items], marker="o", label=label)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("absolute enrichment vs control")
    ax.set_title("Spike-in enrichment over time")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_coverage(rows: list[dict[str, Any]], output: Path, plt: Any) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    labels = [_row_plot_label(row) for row in rows]
    values = [float(row["mean_coverage"]) for row in rows]
    colors = ["#8c8c8c" if label.startswith("control") else "#0072B2" for label in labels]
    ax.bar(labels, values, color=colors)
    for x, value in enumerate(values):
        ax.text(x, value, f"{value:.3f}x", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("mean spike-in coverage (x)")
    ax.set_title("Final absolute spike-in coverage")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_pores(rows: list[dict[str, Any]], output: Path, plt: Any) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.2), sharex=True)
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition[_row_plot_label(row)].append(row)
    for label, items in by_condition.items():
        times = [float(row["time_bin"]) for row in items]
        ax1.plot(times, [int(row["active_pores"]) for row in items], marker="o", label=label)
        ax2.plot(times, [int(row["unblock_actions"]) for row in items], marker="o", label=f"{label} unblock")
        ax2.plot(times, [int(row["stop_receiving_actions"]) for row in items], marker="s", linestyle="--", label=f"{label} keep")
    ax1.set_ylabel("active pores")
    ax1.set_title("Pores over time")
    ax1.grid(True, alpha=0.25)
    ax1.legend(frameon=False)
    ax2.set_xlabel("simulation time (s)")
    ax2.set_ylabel("actions per bin")
    ax2.grid(True, alpha=0.25)
    ax2.legend(frameon=False)
    fig.tight_layout()
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output


def _plot_classifier_metrics(rows: list[dict[str, Any]], output: Path, plt: Any) -> Path:
    metric_specs = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), sharex=True, sharey=True)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[_row_plot_label(row)].append(row)
    for ax, (metric, title) in zip(axes.ravel(), metric_specs):
        for label, items in by_label.items():
            ordered = sorted(items, key=lambda row: float(row["time_bin"]))
            ax.plot([float(row["time_bin"]) for row in ordered], [float(row.get(metric, 0) or 0) for row in ordered], marker="o", label=label)
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel("simulation time (s)")
    axes[1, 1].set_xlabel("simulation time (s)")
    axes[0, 0].set_ylabel("score")
    axes[1, 0].set_ylabel("score")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False)
    fig.suptitle("Classifier decision metrics over time")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    _save_fast_paper_figure(fig, output)
    plt.close(fig)
    return output
