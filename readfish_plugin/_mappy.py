# Based on ReadFish v2024.3.0, upstream commit
# 2c63712af7cd7741ed280410e77e1741300f742a,
# src/readfish/plugins/_mappy.py. Modified for ViroCatch beginning 2026-06-29;
# repository history records further modification through 2026-09-03.
# See ../LICENSE, LICENSE, and ../THIRD_PARTY_NOTICES.md.

"""Mapping interface for readfish, using Minimap2 mappy, or mappy-rs as dictated by the experiment TOML
`mapper_settings.<PLUGIN>` section. See {ref}`plugin configuration <plugins-config>` section.
"""

from __future__ import annotations
from enum import Enum
from itertools import chain, repeat
from pathlib import Path
from typing import Optional, Iterable
import logging

from readfish._loggers import setup_logger
from readfish._config import Barcode, Region
from readfish.plugins.abc import AlignerABC
from readfish.plugins.utils import (
    Result,
    Strand,
    count_dict_elements,
    get_contig_lengths,
    _summary_percent_reference_covered,
)
from readfish._utils import nice_join

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import json
from torch.utils.data import Dataset, DataLoader
import numpy as np

import time

UNMAPPED_PAF = "0\t0\t*\t*\t0\t0\t0\t0\t0\t0"


class Aligners(Enum):
    C_MAPPY = "mappy"
    MAPPY_RS = "mappy_rs"
    VIROCATCH = "virocatch"
class _Aligner(AlignerABC):
    """
    A wrapper class for mappy.Aligner providing an interface to either `mappy` or `mappy-rs` aligner implementations.

    :param Aligners mappy_impl: Specifies which mappy implementation to use, represented by an `Aligners` enum instance.
    :param Optional[str] debug_log: Specifies the file to log debug information to. If `None`, no logging is performed.
    :param kwargs: Additional keyword arguments to be passed to the mappy aligner constructor.

    :raises ValueError: When an invalid `mappy_impl` value is provided.

    Example:
        .. code-block:: python

            aligner = _Aligner(mappy_impl=Aligners.C_MAPPY, debug_log="debug.log", preset="map-ont")

    .. note::
        The actual aligner instance is created during initialization based on the provided `mappy_impl`, and is accessible via the `aligner` attribute of the instance.

    .. seealso::
        {ref}`plugin configuration <plugins-config>` for details on how `mappy_impl` is determined from the experiment TOML configuration.
    """

    def __init__(self, mappy_impl: Aligners, debug_log: Optional[str] = None, **kwargs):
        # Variant of the mappy aligner to use - `mappy` or `mappy_rs`
        self.mappy_impl = mappy_impl
        # Setup logger with the provided debug_log file, or a null logger if no file is provided.
        self.logger = setup_logger(__name__, log_file=debug_log)
        self.debug_log = debug_log
        self.performance_logger = logging.getLogger("readfish.plugins.virocatch")
        self.aligner_params = kwargs
        
        # Validate the provided arguments will create a valid Aligner.
        if self.mappy_impl is Aligners.VIROCATCH:
            import yaml
            import mappy_rs

            from viral_poc.ml_ani_benchmark import AniBinaryLightningModule
            from viral_poc.ml_features import tensorize_batch
            from viral_poc.runtime_config import ensure_runtime_taxonomy_counts

            self.virocatch_fn_idx_in = self.aligner_params["fn_idx_in"]
            self.virocatch_preset = self.aligner_params.get("preset", "sr")
            self.virocatch_best_n = int(self.aligner_params.get("best_n", 5))
            self.virocatch_n_threads = int(self.aligner_params.get("n_threads", 8))
            self.virocatch_mapq_threshold = int(self.aligner_params.get("mapq_threshold", 0))
            self.virocatch_min_cnn_bases = int(self.aligner_params.get("min_cnn_bases", 200))
            self.virocatch_max_cnn_bases = int(self.aligner_params.get("max_cnn_bases", 1000))
            self.virocatch_checkpoint = self.aligner_params["checkpoint"]
            self.virocatch_ml_config = self.aligner_params["ml_config"]
            configured_ml_config_root = self.aligner_params.get("ml_config_root")
            if configured_ml_config_root:
                self.virocatch_ml_config_root = Path(configured_ml_config_root).expanduser().resolve()
            else:
                ml_config_path = Path(self.virocatch_ml_config).expanduser().resolve()
                self.virocatch_ml_config_root = (
                    ml_config_path.parent.parent
                    if ml_config_path.parent.name == "configs"
                    else ml_config_path.parent
                )
            self.virocatch_cnn_thresholds = {
                200: float(self.aligner_params.get("cnn_threshold_200bp", 0.48)),
                400: float(self.aligner_params.get("cnn_threshold_400bp", 0.03)),
                600: float(self.aligner_params.get("cnn_threshold_600bp", 0.01)),
                800: float(self.aligner_params.get("cnn_threshold_800bp", 0.01)),
                1000: float(self.aligner_params.get("cnn_threshold_1000bp", 0.01)),
            }
            self.virocatch_cnn_batch_size = int(self.aligner_params.get("cnn_batch_size", 1))
            self.virocatch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            self.virocatch_inference_precision = str(
                self.aligner_params.get("inference_precision", "auto")).lower()
            self.virocatch_autocast_dtype = None

            self.validate()
            self.validate_virocatch()

            with open(self.virocatch_ml_config, "r", encoding="utf-8") as handle:
                self.virocatch_config = yaml.safe_load(handle)
            self.virocatch_config = self._resolve_virocatch_config_paths(self.virocatch_config)
            (
                self.virocatch_config,
                runtime_taxonomy_counts,
                inferred_taxonomy_counts,
            ) = ensure_runtime_taxonomy_counts(
                self.virocatch_config,
                self.virocatch_checkpoint,
            )
            if inferred_taxonomy_counts:
                self.logger.info(
                    "Inferred runtime taxonomy counts from checkpoint: %s",
                    runtime_taxonomy_counts,
                )
            self.virocatch_autocast_dtype = self._resolve_virocatch_autocast_dtype()

            self.virocatch_tensorize_batch = tensorize_batch
            self.aligner = mappy_rs.Aligner(
                self.virocatch_fn_idx_in,
                preset=self.virocatch_preset,
                best_n=self.virocatch_best_n,
            )
            self.aligner.enable_threading(self.virocatch_n_threads)
            self.virocatch_model = AniBinaryLightningModule.load_from_checkpoint(
                self.virocatch_checkpoint,
                config=self.virocatch_config,
                map_location=self.virocatch_device,
            )
            self.virocatch_model.to(self.virocatch_device)
            self.virocatch_model.eval()
            self._warm_up_virocatch()
        elif self.mappy_impl is Aligners.MAPPY_RS:
            import mappy_rs
    
            self.aligner = mappy_rs.Aligner(**self.aligner_params)
            threads = self.aligner_params.get("n_threads", 1)
            self.aligner.enable_threading(threads)
            self.validate()

        elif self.mappy_impl is Aligners.C_MAPPY:
            import mappy

            self.aligner = mappy.Aligner(**self.aligner_params)
            
        else:
            raise ValueError(f"Unsupported Readfish aligner implementation: {self.mappy_impl!r}")
    def validate_virocatch(self) -> None:
        checkpoint_extensions = [".pt", ".pth", ".ckpt"]
        checkpoint = str(self.virocatch_checkpoint)
        ml_config = str(self.virocatch_ml_config)

        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"{checkpoint} does not exist")
        if not any(checkpoint.lower().endswith(suffix) for suffix in checkpoint_extensions):
            raise RuntimeError(
                f"Provided ViroCatch checkpoint appears to be of an incorrect type - should be one of {checkpoint_extensions}"
            )
        if not Path(ml_config).is_file():
            raise FileNotFoundError(f"{ml_config} does not exist")
        if not ml_config.lower().endswith((".yaml", ".yml")):
            raise RuntimeError("Provided ViroCatch ml_config should be a .yaml or .yml file")
    def _resolve_virocatch_config_paths(self, config: dict) -> dict:
        """Make ViroCatch YAML paths independent of the current working directory."""
        root = self.virocatch_ml_config_root
        path_like_data_keys = {
            "minimap2_config",
            "metadata_dir",
            "reads_dir",
            "manifest_dir",
            "human_viruses_csv",
            "selected_genomes_csv",
            "split_assignments",
            "viral_validation_truth",
            "negative_validation_truth",
            "negative_test_truth",
            "index_cache_dir",
        }

        def resolve_path(value: str) -> str:
            path = Path(value).expanduser()
            if path.is_absolute():
                return str(path)
            return str((root / path).resolve())

        for key in path_like_data_keys:
            value = config.get("data", {}).get(key)
            if isinstance(value, str) and value:
                config["data"][key] = resolve_path(value)

        outputs_root = config.get("outputs", {}).get("root")
        if isinstance(outputs_root, str) and outputs_root:
            config["outputs"]["root"] = resolve_path(outputs_root)

        return config
    def validate(self) -> None:
        """
        Check that this aligner can be initialised without any issues. Catches any problems and raises helpful errors.
        Currently checks:
         1. that the Reference (fn_idx_in) exists, IF one is provided
         2. That the reference is an .mmi file, or a FASTA or FASTQ, either uncompressed or Gzipped, IF a fn_idx_in is provided.

        :return: None, if the Aligner is setup with valid paths and permissions
        """
        index: str = self.aligner_params["fn_idx_in"]
        file_extensions = [".fasta", ".fna", ".fsa", ".fa", ".fastq", ".fq"]
        file_extensions.extend([f"{f}.gz" for f in file_extensions])
        file_extensions.append(".mmi")
        if all((not Path(index).is_file(), index)):
            raise FileNotFoundError(f"{index} does not exist")
        if not any(index.lower().endswith(suffix) for suffix in file_extensions):
            raise RuntimeError(
                f"Provided index file appears to be of an incorrect type - should be one of {file_extensions}"
            )
    
    def disconnect(self) -> None:
        return

    @property
    def initialised(self) -> bool:
        """Is the mappy Aligner initialised?

        If ``False`` the ``Aligner`` is unlikely to work for mapping.
        """
        return bool(self.aligner)

    def map_reads(self, basecall_results: Iterable[Result]) -> Iterable[Result]:
        """
        Maps an iterable of base-called data using either the C `mappy` or `mappy-rs` Rust implementation,
        based on the `mappy_impl` provided during the instantiation of the class.

        :param Iterable[Result] basecall_results: An iterable of basecalled read results to be mapped.
        :return: An iterable of mapped read results.

        :raises NotImplementedError: If the aligner is not configured (i.e., if `mappy_impl` is neither `Aligners.MAPPY_RS` nor `Aligners.C_MAPPY`).

        Example:
            .. code-block:: python

                mapped_results = aligner.map_reads(basecall_results)

        .. note::
            This method logs the mapping results or `UNMAPPED_PAF` for unmapped reads,
            and the actual mapping is performed by `_c_mappy_wrapper` or `_rust_mappy_wrapper` methods based on the `mappy_impl`.
        """
        # Map with MAPPY_RS
        if self.mappy_impl is Aligners.MAPPY_RS:
            iter_ = self._rust_mappy_wrapper(basecall_results)
        # Map with MAPPY
        elif self.mappy_impl is Aligners.C_MAPPY:
            iter_ = self._c_mappy_wrapper(basecall_results)
        elif self.mappy_impl is Aligners.VIROCATCH:
            iter_ = self._virocatch_wrapper(basecall_results)
        else:
            raise NotImplementedError("Aligner not configured")
        # Iterate over the results and log them, then yield, now with Alignment data
        # If there were alignments
        for result in iter_:
            #result.aligner_type = self.mappy_impl.value 
            paf_info = f"{result.read_id}\t{len(result.seq)}"
            if not result.alignment_data:
                self.logger.debug(f"{paf_info}\t{UNMAPPED_PAF}")
            else:
                for al in result.alignment_data:
                    self.logger.debug(f"{paf_info}\t{al}")
            yield result
    def _virocatch_prefix_and_threshold(self, seq_len: int) -> tuple[int, float]:
        if seq_len < 300:
            prefix_length = 200
        elif seq_len < 500:
            prefix_length = 400
        elif seq_len < 700:
            prefix_length = 600
        elif seq_len < 900:
            prefix_length = 800
        else:
            prefix_length = 1000

        return prefix_length, self.virocatch_cnn_thresholds[prefix_length]
    def _set_virocatch_cnn_error(
        self,
        result: Result,
        t00: float,
        best_alignment,
        best_mapq: Optional[int],
        cnn_input_length: int,
        cnn_threshold_prefix_length: int,
        cnn_threshold: float,
    ) -> None:
        result.decision_stage = "cnn_error"
        result.minimap2_mapped = 1 if best_alignment is not None else 0
        result.minimap2_mapq = best_mapq
        result.minimap2_mapq_threshold = self.virocatch_mapq_threshold
        result.minimap2_decision = 0
        result.cnn_input_length = cnn_input_length
        result.cnn_threshold_prefix_length = cnn_threshold_prefix_length
        result.cnn_threshold = cnn_threshold
        result.cnn_score = None
        result.cnn_decision = None
        result.aligner_type = "virocatch_mappy"
        result.alignment_data = []
        result.decision_time = time.time() - t00
    def _resolve_virocatch_autocast_dtype(self):
        if self.virocatch_device.type != "cuda":
            return None

        precision = self.virocatch_inference_precision
        if precision == "auto":
            precision = str(
                self.virocatch_config.get("training", {}).get("precision", "32")
            ).lower()

        if precision in {"off", "false", "none", "32", "fp32", "float32", "32-true"}:
            return None

        if "bf16" in precision or "bfloat16" in precision:
            is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)
            if bool(is_bf16_supported()):
                return torch.bfloat16
            return torch.float16

        if "fp16" in precision or "float16" in precision or "16" in precision or "mixed" in precision:
            return torch.float16

        return None
    def _run_virocatch_cnn_batch(self, cnn_items: list[dict]) -> dict[str, float]:
        t_batch_start = time.perf_counter()
        tensor_rows = [item["tensor_row"] for item in cnn_items]
        cnn_input_lengths = [item["cnn_input_length"] for item in cnn_items]

        t_tensorize_start = time.perf_counter()
        tensor_batch = self.virocatch_tensorize_batch(
            tensor_rows,
            self.virocatch_config["model"]["type"],
            self.virocatch_config["model"],
        )
        t_tensorize_done = time.perf_counter()
        tensor_batch["prefix_lengths"] = cnn_input_lengths
        t_transfer_start = time.perf_counter()
        tensor_batch = {
            key: value.to(self.virocatch_device) if hasattr(value, "to") else value
            for key, value in tensor_batch.items()
        }
        t_transfer_done = time.perf_counter()

        t_inference_start = time.perf_counter()
        with torch.inference_mode():
            if self.virocatch_autocast_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=self.virocatch_autocast_dtype):
                    logits = self.virocatch_model(tensor_batch)
                    probabilities = torch.sigmoid(logits).detach().cpu().flatten().tolist()
            else:
                logits = self.virocatch_model(tensor_batch)
                probabilities = torch.sigmoid(logits).detach().cpu().flatten().tolist()
        t_inference_done = time.perf_counter()

        if len(probabilities) != len(cnn_items):
            raise RuntimeError(
                f"ViroCatch CNN returned {len(probabilities)} probabilities for {len(cnn_items)} reads"
            )

        t_assign_start = time.perf_counter()
        for item, probability in zip(cnn_items, probabilities):
            result = item["result"]
            cnn_threshold = item["cnn_threshold"]
            cnn_decision = 1 if probability >= cnn_threshold else 0

            result.decision_stage = "cnn"
            result.minimap2_mapped = 1 if item["best_alignment"] is not None else 0
            result.minimap2_mapq = item["best_mapq"]
            result.minimap2_mapq_threshold = self.virocatch_mapq_threshold
            result.minimap2_decision = 0
            result.cnn_input_length = item["cnn_input_length"]
            result.cnn_threshold_prefix_length = item["cnn_threshold_prefix_length"]
            result.cnn_threshold = cnn_threshold
            result.cnn_score = probability
            result.cnn_decision = cnn_decision
            result.aligner_type = "virocatch_model"
            result.alignment_data = [torch.tensor(probability)]
            result.decision_time = time.time() - item["t00"]
        t_assign_done = time.perf_counter()

        return {
            "batches": 1,
            "tensorize": t_tensorize_done - t_tensorize_start,
            "transfer": t_transfer_done - t_transfer_start,
            "inference": t_inference_done - t_inference_start,
            "assign": t_assign_done - t_assign_start,
            "total": t_assign_done - t_batch_start,
        }
    def _run_virocatch_binary_cnn_batch(self, cnn_items: list[dict]) -> dict[str, float]:
        """
        Faster ViroCatch CNN inference path that only computes binary logits.

        This intentionally mirrors _run_virocatch_cnn_batch() but bypasses the
        LightningModule forward method and the unused taxonomy heads. It is kept
        separate so the original CNN path can remain available as a fallback.
        """
        t_batch_start = time.perf_counter()
        tensor_rows = [item["tensor_row"] for item in cnn_items]
        cnn_input_lengths = [item["cnn_input_length"] for item in cnn_items]

        t_tensorize_start = time.perf_counter()
        tensor_batch = self.virocatch_tensorize_batch(
            tensor_rows,
            self.virocatch_config["model"]["type"],
            self.virocatch_config["model"],
        )
        t_tensorize_done = time.perf_counter()
        tensor_batch["prefix_lengths"] = cnn_input_lengths

        t_transfer_start = time.perf_counter()
        tensor_batch = {
            key: value.to(self.virocatch_device) if hasattr(value, "to") else value
            for key, value in tensor_batch.items()
        }
        t_transfer_done = time.perf_counter()

        t_inference_start = time.perf_counter()
        with torch.inference_mode():
            model = self.virocatch_model.model
            if not hasattr(model, "dna_encoder") or not hasattr(model, "binary_head"):
                raise RuntimeError(
                    "Direct ViroCatch binary forward requires a model with dna_encoder and binary_head"
                )

            if self.virocatch_autocast_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=self.virocatch_autocast_dtype):
                    embedding = model.dna_encoder.encode(
                        tensor_batch["input_ids"],
                        tensor_batch.get("mask"),
                    )
                    logits = model.binary_head(embedding).squeeze(-1)
                    probabilities = torch.sigmoid(logits).detach().cpu().flatten().tolist()
            else:
                embedding = model.dna_encoder.encode(
                    tensor_batch["input_ids"],
                    tensor_batch.get("mask"),
                )
                logits = model.binary_head(embedding).squeeze(-1)
                probabilities = torch.sigmoid(logits).detach().cpu().flatten().tolist()
        t_inference_done = time.perf_counter()

        if len(probabilities) != len(cnn_items):
            raise RuntimeError(
                f"ViroCatch binary CNN returned {len(probabilities)} probabilities for {len(cnn_items)} reads"
            )

        t_assign_start = time.perf_counter()
        for item, probability in zip(cnn_items, probabilities):
            result = item["result"]
            cnn_threshold = item["cnn_threshold"]
            cnn_decision = 1 if probability >= cnn_threshold else 0

            result.decision_stage = "cnn"
            result.minimap2_mapped = 1 if item["best_alignment"] is not None else 0
            result.minimap2_mapq = item["best_mapq"]
            result.minimap2_mapq_threshold = self.virocatch_mapq_threshold
            result.minimap2_decision = 0
            result.cnn_input_length = item["cnn_input_length"]
            result.cnn_threshold_prefix_length = item["cnn_threshold_prefix_length"]
            result.cnn_threshold = cnn_threshold
            result.cnn_score = probability
            result.cnn_decision = cnn_decision
            result.aligner_type = "virocatch_model"
            result.alignment_data = [torch.tensor(probability)]
            result.decision_time = time.time() - item["t00"]
        t_assign_done = time.perf_counter()

        return {
            "batches": 1,
            "tensorize": t_tensorize_done - t_tensorize_start,
            "transfer": t_transfer_done - t_transfer_start,
            "inference": t_inference_done - t_inference_start,
            "assign": t_assign_done - t_assign_start,
            "total": t_assign_done - t_batch_start,
        }
    def _warm_up_virocatch(self):
        """
        Run one small minimap2 and CNN pass during initialisation so first real
        playback batches do not pay CUDA/autocast/kernel setup cost.
        """
        try:
            warmup_seq = ("ACGT" * 250)[: self.virocatch_max_cnn_bases]

            # Warm up minimap2/mappy.
            _ = list(self.aligner.map(warmup_seq))

            # Warm up CNN tensorisation, transfer, autocast, and inference.
            prefix_length = min(max(len(warmup_seq), self.virocatch_min_cnn_bases), self.virocatch_max_cnn_bases)
            tensor_rows = [
                {
                    "read_id": "virocatch_warmup",
                    "dataset": "readfish",
                    "source_accession": "",
                    "source_class": "",
                    "negative_group": "",
                    "species": "unknown",
                    "genus": "unknown",
                    "family": "unknown",
                    "label": 0,
                    "prefix_length": prefix_length,
                    "sequence": warmup_seq[:prefix_length],
                }
            ]

            tensor_batch = self.virocatch_tensorize_batch(
                tensor_rows,
                self.virocatch_config["model"]["type"],
                self.virocatch_config["model"],
            )
            tensor_batch["prefix_lengths"] = [prefix_length]
            tensor_batch = {
                key: value.to(self.virocatch_device) if hasattr(value, "to") else value
                for key, value in tensor_batch.items()
            }

            with torch.inference_mode():
                if self.virocatch_autocast_dtype is not None:
                    with torch.autocast(device_type="cuda", dtype=self.virocatch_autocast_dtype):
                        _ = self.virocatch_model(tensor_batch)
                else:
                    _ = self.virocatch_model(tensor_batch)

            if self.virocatch_device.type == "cuda":
                torch.cuda.synchronize()

        except Exception:
            self.performance_logger.exception("ViroCatch warm-up failed; continuing without warm-up")
    def _virocatch_wrapper(self, basecalls: Iterable[Result]) -> Result:
        """
        Hybrid ViroCatch decision path:
        1. map the chunk with ViroCatch-tuned minimap2 settings
        2. if minimap2 maps with MAPQ >= threshold, use the mapping result
        3. otherwise use the ViroCatch CNN fallback
        """
        wrapper_start = time.perf_counter()
        basecalls = list(basecalls)
        results = []
        cnn_items = []
        minimap_map_total = 0.0
        minimap_rank_total = 0.0
        minimap_alignment_count = 0
        minimap_fallback_reads = 0
        cnn_total = 0.0
        no_seq_count = 0
        minimap2_count = 0
        below_min_bases_count = 0
        cnn_batches = 0
        cnn_tensorize_total = 0.0
        cnn_transfer_total = 0.0
        cnn_inference_total = 0.0
        cnn_assign_total = 0.0

        # Submit every non-empty sequence to mappy-rs together. The returned
        # metadata lets us restore the original Readfish result ordering below.
        mapping_inputs = []
        mapping_started_at = {}
        alignments_by_result = {}
        for result in basecalls:
            seq = (result.seq or "").upper()
            if seq:
                result_key = id(result)
                mapping_started_at[result_key] = time.time()
                mapping_inputs.append(
                    {"seq": seq, "meta": {"result_key": result_key}}
                )

        t_minimap_batch_start = time.perf_counter()
        try:
            for alignments, sent_data in self.aligner.map_batch(iter(mapping_inputs)):
                result_key = sent_data["meta"]["result_key"]
                alignments_by_result[result_key] = alignments
        except Exception:
            self.logger.exception(
                "ViroCatch mappy-rs batch mapping failed; retrying unfinished reads one by one"
            )
            for item in mapping_inputs:
                result_key = item["meta"]["result_key"]
                if result_key in alignments_by_result:
                    continue
                minimap_fallback_reads += 1
                try:
                    alignments_by_result[result_key] = list(
                        self.aligner.map(item["seq"])
                    )
                except Exception:
                    self.logger.exception(
                        "ViroCatch mappy-rs fallback failed for one read"
                    )
                    alignments_by_result[result_key] = []
        minimap_map_total = time.perf_counter() - t_minimap_batch_start

        for result in basecalls:
            results.append(result)
            seq = (result.seq or "").upper()
            seq_len = len(seq)
            t00 = mapping_started_at.get(id(result))
            if t00 is None:
                t00 = time.time()

            # if no sequence

            if not seq:
                result.decision_stage = "no_seq"
                result.minimap2_mapped = 0
                result.minimap2_mapq = None
                result.minimap2_mapq_threshold = self.virocatch_mapq_threshold
                result.minimap2_decision = 0
                result.cnn_input_length = None
                result.cnn_threshold_prefix_length = None
                result.cnn_threshold = None
                result.cnn_score = None
                result.cnn_decision = None
                result.aligner_type = "virocatch_mappy"
                result.alignment_data = []
                result.decision_time = time.time() - t00
                no_seq_count += 1
                continue

            # run minimap2 first by default

            t_minimap_rank_start = time.perf_counter()
            best_alignment = None
            best_score = None
            best_mapq = None
            minimap2_decision = 0
            try:
                alignments = alignments_by_result.get(id(result), [])
                minimap_alignment_count += len(alignments)
                for alignment in alignments:
                    block_len = max(1, int(getattr(alignment, "blen", 0) or 0))
                    matches = int(getattr(alignment, "mlen", 0) or 0)
                    aligned = max(
                        0,
                        int(getattr(alignment, "q_en", 0) or 0)
                        - int(getattr(alignment, "q_st", 0) or 0),
                    )
                    score = (matches / block_len) * (aligned / max(1, len(seq)))
                    mapq = int(getattr(alignment, "mapq", 0) or 0)

                    if best_score is None or score > best_score:
                        best_alignment = alignment
                        best_score = score
                        best_mapq = mapq

                minimap2_decision = int(
                    best_alignment is not None
                    and best_mapq is not None
                    and best_mapq >= self.virocatch_mapq_threshold
                )
            except Exception:
                best_alignment = None
                best_score = None
                best_mapq = None
                minimap2_decision = 0
            minimap_rank_total += time.perf_counter() - t_minimap_rank_start

            if minimap2_decision:
                result.decision_stage = "minimap2"
                result.minimap2_mapped = 1
                result.minimap2_mapq = best_mapq
                result.minimap2_mapq_threshold = self.virocatch_mapq_threshold
                result.minimap2_decision = 1
                result.cnn_input_length = None
                result.cnn_threshold_prefix_length = None
                result.cnn_threshold = None
                result.cnn_score = None
                result.cnn_decision = None
                result.aligner_type = "virocatch_mappy"
                result.alignment_data = [best_alignment]
                result.decision_time = time.time() - t00
                minimap2_count += 1
                continue

            # if minimap does not map, fallback to CNN model (but first check if sequence length is below minimum length)

            if seq_len < self.virocatch_min_cnn_bases:
                result.decision_stage = "below_min_bases"
                result.minimap2_mapped = 1 if best_alignment is not None else 0
                result.minimap2_mapq = best_mapq
                result.minimap2_mapq_threshold = self.virocatch_mapq_threshold
                result.minimap2_decision = 0
                result.cnn_input_length = None
                result.cnn_threshold_prefix_length = None
                result.cnn_threshold = None
                result.cnn_score = None
                result.cnn_decision = None
                result.aligner_type = "virocatch_mappy"
                result.alignment_data = []
                result.decision_time = time.time() - t00
                below_min_bases_count += 1
                continue

            # if minimap does not map, fallback to CNN model (if sequence length is above minimum length)

            cnn_threshold_prefix_length, cnn_threshold = self._virocatch_prefix_and_threshold(seq_len)
            cnn_seq = seq[: self.virocatch_max_cnn_bases]
            cnn_input_length = len(cnn_seq)

            cnn_items.append(
                {
                    "result": result,
                    "t00": t00,
                    "best_alignment": best_alignment,
                    "best_mapq": best_mapq,
                    "cnn_input_length": cnn_input_length,
                    "cnn_threshold_prefix_length": cnn_threshold_prefix_length,
                    "cnn_threshold": cnn_threshold,
                    "tensor_row": {
                        "read_id": result.read_id,
                        "dataset": "readfish",
                        "source_accession": "",
                        "source_class": "",
                        "negative_group": "",
                        "species": "unknown",
                        "genus": "unknown",
                        "family": "unknown",
                        "label": 0,
                        "prefix_length": cnn_input_length,
                        "sequence": cnn_seq,
                    },
                }
            )

        cnn_batch_size = max(1, int(getattr(self, "virocatch_cnn_batch_size", 1)))
        t_cnn_all_start = time.perf_counter()
        for batch_start in range(0, len(cnn_items), cnn_batch_size):
            cnn_batch_items = cnn_items[batch_start : batch_start + cnn_batch_size]
            try:
                cnn_timing = self._run_virocatch_cnn_batch(cnn_batch_items)
                #cnn_timing = self._run_virocatch_binary_cnn_batch(cnn_batch_items)
                cnn_batches += int(cnn_timing["batches"])
                cnn_tensorize_total += cnn_timing["tensorize"]
                cnn_transfer_total += cnn_timing["transfer"]
                cnn_inference_total += cnn_timing["inference"]
                cnn_assign_total += cnn_timing["assign"]
            except Exception:
                self.logger.exception(
                    "ViroCatch CNN batch fallback failed for %s reads; retrying reads one by one",
                    len(cnn_batch_items),
                )
                for item in cnn_batch_items:
                    try:
                        cnn_timing = self._run_virocatch_cnn_batch([item])
                        #cnn_timing = self._run_virocatch_binary_cnn_batch([item])
                        cnn_batches += int(cnn_timing["batches"])
                        cnn_tensorize_total += cnn_timing["tensorize"]
                        cnn_transfer_total += cnn_timing["transfer"]
                        cnn_inference_total += cnn_timing["inference"]
                        cnn_assign_total += cnn_timing["assign"]
                    except Exception:
                        self.logger.exception(
                            "ViroCatch CNN fallback failed for read %s",
                            item["result"].read_id,
                        )
                        self._set_virocatch_cnn_error(
                            item["result"],
                            item["t00"],
                            item["best_alignment"],
                            item["best_mapq"],
                            item["cnn_input_length"],
                            item["cnn_threshold_prefix_length"],
                            item["cnn_threshold"],
                        )
        cnn_total = time.perf_counter() - t_cnn_all_start
        minimap_total = minimap_map_total + minimap_rank_total

        self.performance_logger.info(
            "ViroCatch wrapper timing: reads=%s no_seq=%s minimap2=%s below_min_bases=%s cnn=%s cnn_batch_size=%s cnn_batches=%s minimap=%.4fs minimap_map=%.4fs minimap_rank=%.4fs minimap_alignments=%s minimap_fallback_reads=%s cnn_tensorize=%.4fs cnn_transfer=%.4fs cnn_inference=%.4fs cnn_assign=%.4fs cnn_total=%.4fs total=%.4fs",
            len(results),
            no_seq_count,
            minimap2_count,
            below_min_bases_count,
            len(cnn_items),
            cnn_batch_size,
            cnn_batches,
            minimap_total,
            minimap_map_total,
            minimap_rank_total,
            minimap_alignment_count,
            minimap_fallback_reads,
            cnn_tensorize_total,
            cnn_transfer_total,
            cnn_inference_total,
            cnn_assign_total,
            cnn_total,
            time.perf_counter() - wrapper_start,
        )

        for result in results:
            yield result
    def _c_mappy_wrapper(self, basecalls: Iterable[Result]) -> Result:
        """
        A private method to map an iterable of base-called data using the C minimap2 `mappy` implementation.

        :param Iterable[Result] basecalls: An iterable of basecalled read results to be mapped.
        :return: A generator yielding mapped read results.
        """
        for result in basecalls:
            result.alignment_data = list(self.aligner.map(result.seq))
            yield result
            
    def _rust_mappy_wrapper(self, basecalls: Iterable[Result]) -> Result:
        """
        A private method to map an iterable of base-called data using the `mappy-rs`
        multithreaded Rust implementation of mappy.

        :param Iterable[Result] basecalls: An iterable of basecalled read results to be mapped.
        :return: A generator yielding mapped read results, including those skipped due to the absence of sequences.

        Example:
            .. code-block:: python

                mapped_results = list(aligner._rust_mappy_wrapper(basecall_results))

        .. note::
            Skipped reads, ones with no sequences, are yielded last with empty alignment data.
        """
        skipped = []

        def _gen(_basecalls):
            """Create dictionaries of sequences and metadata for the Rust mappy aligner."""
            for result in _basecalls:
                fa = result.seq
                if not fa:
                    skipped.append(result)
                    continue
                yield {"seq": fa, "meta": result}

        recv = self.aligner.map_batch(_gen(basecalls))
        for mappings, sent_data in recv:
            result = sent_data["meta"]
            result.alignment_data = mappings
            yield result
        for result in skipped:
            result.alignment_data = []
            yield result

    def describe(self, regions: list[Region], barcodes: list[Barcode]) -> str:
        """
        Provides a human-readable description of the mappy Aligner plugin instance. This description
        includes details about the plugin, the reference used, target regions, and barcodes, making it useful
        for logging and debugging purposes.

        :param list[Region] regions: A list of regions to be described.
        :param list[Barcode] barcodes: A list of barcodes to be described.
        :return: A formatted string containing detailed, human-readable information about the regions, barcodes,
                and the state of the Aligner instance.
        :raises SystemExit: If there are contigs listed as targets but not found in the target reference.

        Example:
            .. code-block:: python

                description = aligner.describe(regions, barcodes)
                print(description)

        .. note::
            The description generated by this method is intended for logging to readfish and MinKNOW and provides
            insights into the configuration and status of the aligner instance, reference used, and target specifics.
            If the Aligner is not initialised yet, it will return a message indicating that no reference has been
            provided, and the Aligner needs initialisation before proceeding.
        """
        # List to store strings, that will be concatenated at the end and returned.
        description = []
        # Check we have a reference.
        if self.mappy_impl == Aligners.VIROCATCH:
            return (
                "Using the virocatch plugin.\n"
                f"Minimap2 index: {self.virocatch_fn_idx_in}.\n"
                "Minimap2 implementation: mappy-rs (batched).\n"
                f"Preset: {self.virocatch_preset}.\n"
                f"Best N: {self.virocatch_best_n}.\n"
                f"Mapping threads: {self.virocatch_n_threads}.\n"
                f"MAPQ threshold: {self.virocatch_mapq_threshold}.\n"
                f"Min CNN bases: {self.virocatch_min_cnn_bases}.\n"
                f"Max CNN bases: {self.virocatch_max_cnn_bases}.\n"
                f"CNN checkpoint: {self.virocatch_checkpoint}.\n"
                f"CNN config: {self.virocatch_ml_config}.\n"
                f"CNN config root: {self.virocatch_ml_config_root}.\n"
                f"CNN prefix thresholds: {self.virocatch_cnn_thresholds}.\n"
                f"CNN batch size: {self.virocatch_cnn_batch_size}.\n"
                f"Inference precision: {self.virocatch_inference_precision}.\n"
                f"Autocast dtype: {self.virocatch_autocast_dtype}.\n"
                f"Debug log: {self.debug_log}.\n"
                f"Device: {self.virocatch_device}."
            )
        if self.initialised:
            description.append(
                f"Using the {self.mappy_impl.value} plugin. Using reference: {(self.aligner_params['fn_idx_in'])}.\n"
            )
            # All the contig names that are in the reference.
            seq_names = set(self.aligner.seq_names)
            # Get total seq length of the reference.
            genome = get_contig_lengths(self.aligner)
            # Ref len for tow strands
            ref_len = sum(genome.values()) * 2
            # Print out for each region and barcode. Zip an identifying string in with the class containing the Condition data.
            for condition, region_or_barcode_str in chain(
                zip(regions, repeat("Region", len(regions))),
                zip(barcodes.values(), repeat("Barcode", len(barcodes))),
            ):
                # Create a set of all contigs listed as targets so contigs are unique
                unique_contigs = set(condition.targets._targets[Strand.forward].keys())
                unique_contigs.update(
                    set(condition.targets._targets[Strand.reverse].keys())
                )
                num_unique_contigs = len(unique_contigs)
                # More than one contig should be plural!
                pluralise = {1: ""}.get(num_unique_contigs, "s")
                num_in_ref_contigs = len(unique_contigs & seq_names)
                # Check all targets are in the reference.
                num_not_in_ref_contigs = len(unique_contigs - seq_names)
                # NOTE - we raise an error if we have a contig in the targets that is not in the reference.
                warn_not_found = (
                    f"NOTE - The following {num_not_in_ref_contigs} {'contigs are listed as targets but have' if num_not_in_ref_contigs > 1 else 'contig is listed as a target but has'} not been found on the target reference:\n {nice_join(sorted(unique_contigs - seq_names), conjunction='and')}"
                    if num_not_in_ref_contigs
                    else ""
                )
                if warn_not_found:
                    raise SystemExit(warn_not_found)
                # Calculate some fun stats - this could just count from the `iter_targets` method, but this is more fun.
                num_targets = count_dict_elements(condition.targets._targets)
                ref_covered = _summary_percent_reference_covered(
                    ref_len, condition.targets, genome
                )
                # Append a nicely formatted summation for each region or barcode
                description.append(
                    f"""{region_or_barcode_str} {condition.name} has targets on {num_unique_contigs} contig{pluralise}, with {num_in_ref_contigs} found in the provided reference.
This {region_or_barcode_str.lower()} has {num_targets} total targets (+ve and -ve strands), covering approximately {ref_covered:.2%} of the genome.\n"""
                )
            # Join the list of strings together with newlines and return.
            return "\n".join(description)
        return "Aligner is not initialised yet. No reference has been provided, readfish will not proceed until the Aligner is initialised."
