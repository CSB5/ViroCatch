from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from .fasta import add_errors, fetch_fasta_subsequence, iter_fasta, load_or_build_fasta_index, reverse_complement
from .utils import read_tsv


class OnlineReadSampler:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.seed = int(config["training"].get("seed", config["project"]["seed"]))
        self.rng = random.Random(self.seed)
        self.data_cfg = config["data"]
        self.split_mode = config["project"]["split_mode"]
        split_path = Path(self.data_cfg["processed_dir"]) / "splits" / self.split_mode / "train_genomes.tsv"
        rows = read_tsv(split_path)
        self.by_label: dict[int, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            self.by_label[int(row["label"])].append(row)
        if not self.by_label.get(0) or not self.by_label.get(1):
            raise RuntimeError(f"Training split must contain both labels: {split_path}")
        self.sequence_cache: dict[tuple[str, str], str] = {}
        self.fasta_indexes = {}
        self.sequence_cache_mode = str(self.data_cfg.get("sequence_cache_mode", "lazy_indexed"))
        self.preload_max_bases_per_file = int(self.data_cfg.get("preload_max_bases_per_file", 50_000_000))
        self.index_cache_dir = self.data_cfg.get("index_cache_dir")
        self.eager_index_min_records = int(self.data_cfg.get("eager_index_min_records", 512))
        self._prepare_sequence_sources()

    def sample(self, label: int | None = None) -> dict[str, Any]:
        if label is None:
            label = self.rng.choice([0, 1])
        row = self.rng.choice(self.by_label[int(label)])
        prefix_lengths = [int(x) for x in self.data_cfg["prefix_lengths"]]
        min_len = int(self.data_cfg["min_read_length"])
        seq_len = self._sequence_length(row)
        max_len = min(int(self.data_cfg["max_read_length"]), seq_len)
        if max_len < min_len:
            return self.sample(label=label)
        full_len = self.rng.randint(min_len, max_len)
        start = self.rng.randint(0, seq_len - full_len)
        read = self._subsequence_for_row(row, start, start + full_len)
        if len(read) < min_len:
            return self.sample(label=label)
        if self.data_cfg.get("random_reverse_complement", True) and self.rng.random() < 0.5:
            read = reverse_complement(read)
        errors = self.data_cfg.get("error_rates", {})
        read = add_errors(
            read,
            float(errors.get("substitution", 0.0)),
            float(errors.get("insertion", 0.0)),
            float(errors.get("deletion", 0.0)),
            self.rng,
        )
        available = [prefix for prefix in prefix_lengths if len(read) >= prefix]
        if not available:
            return self.sample(label=label)
        prefix = self.rng.choice(available)
        return {
            "sequence": read[:prefix],
            "label": int(label),
            "prefix_length": prefix,
            "genome_id": row["genome_id"],
            "accession": row["accession"],
        }

    def _sequence_length(self, row: dict[str, str]) -> int:
        try:
            value = int(float(row.get("length", 0)))
            if value > 0:
                return value
        except ValueError:
            pass
        key = (row["fasta_path"], row["sequence_id"])
        if key in self.sequence_cache:
            return len(self.sequence_cache[key])
        index = self.fasta_indexes.get(row["fasta_path"])
        if index and row["sequence_id"] in index:
            return index[row["sequence_id"]].length
        return len(self._sequence_for_row(row))

    def _subsequence_for_row(self, row: dict[str, str], start: int, end: int) -> str:
        path = row["fasta_path"]
        record_id = row["sequence_id"]
        key = (path, record_id)
        if key in self.sequence_cache:
            return self.sequence_cache[key][start:end]
        try:
            index = self._index_for_fasta(path)
            record = index[record_id]
            return fetch_fasta_subsequence(path, record, start, end)
        except Exception:
            seq = self._sequence_for_row(row)
            return seq[start:end]

    def _index_for_fasta(self, path: str):
        if path not in self.fasta_indexes:
            self.fasta_indexes[path] = load_or_build_fasta_index(path, self.index_cache_dir)
        return self.fasta_indexes[path]

    def _prepare_sequence_sources(self) -> None:
        if self.sequence_cache_mode in {"lazy", "lazy_indexed"}:
            if self.sequence_cache_mode == "lazy_indexed":
                for path, wanted_ids in self._wanted_ids_by_path().items():
                    if len(wanted_ids) >= self.eager_index_min_records:
                        try:
                            self.fasta_indexes[path] = load_or_build_fasta_index(path, self.index_cache_dir)
                        except Exception:
                            pass
            return
        by_path = self._wanted_ids_by_path()
        for path, wanted_ids in by_path.items():
            total_bases = self._total_bases_for_path(path, wanted_ids)
            should_preload = self.sequence_cache_mode == "preload" or (
                self.sequence_cache_mode == "auto" and total_bases <= self.preload_max_bases_per_file
            )
            if should_preload:
                self._preload_sequences_for_path(path, wanted_ids)
                continue
            try:
                self.fasta_indexes[path] = load_or_build_fasta_index(path, self.index_cache_dir)
            except Exception:
                self._preload_sequences_for_path(path, wanted_ids)

    def _wanted_ids_by_path(self) -> dict[str, set[str]]:
        by_path: dict[str, set[str]] = defaultdict(set)
        for rows in self.by_label.values():
            for row in rows:
                by_path[row["fasta_path"]].add(row["sequence_id"])
        return by_path

    def _total_bases_for_path(self, path: str, wanted_ids: set[str]) -> int:
        total = 0
        for rows in self.by_label.values():
            for row in rows:
                if row["fasta_path"] != path or row["sequence_id"] not in wanted_ids:
                    continue
                try:
                    total += int(float(row.get("length", 0)))
                except ValueError:
                    pass
        return total

    def _preload_sequences_for_path(self, path: str, wanted_ids: set[str]) -> None:
        missing = set(wanted_ids)
        for record in iter_fasta(path):
            if record.record_id not in missing:
                continue
            self.sequence_cache[(path, record.record_id)] = record.sequence
            missing.remove(record.record_id)
            if not missing:
                break
        if missing:
            missing_preview = ", ".join(sorted(missing)[:5])
            raise RuntimeError(f"Could not preload {len(missing)} records from {path}: {missing_preview}")

    def _sequence_for_row(self, row: dict[str, str]) -> str:
        key = (row["fasta_path"], row["sequence_id"])
        if key in self.sequence_cache:
            return self.sequence_cache[key]
        for record in iter_fasta(row["fasta_path"]):
            if record.record_id == row["sequence_id"]:
                self.sequence_cache[key] = record.sequence
                return record.sequence
        raise RuntimeError(f"Could not find sequence {row['sequence_id']} in {row['fasta_path']}")


class OnlineReadDataset:
    def __init__(self, config: dict[str, Any]):
        self.sampler = OnlineReadSampler(config)
        self.num_reads = int(config["data"]["num_reads_per_epoch"])

    def __len__(self) -> int:
        return self.num_reads

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.sampler.sample(label=index % 2)


class PrefixTsvDataset:
    def __init__(self, path: str | Path, max_records: int | None = None, seed: int = 42):
        self.path = Path(path)
        self.rows = read_tsv(self.path)
        if max_records is not None and max_records > 0 and len(self.rows) > max_records:
            self.rows = _stratified_sample_prefix_rows(self.rows, max_records, seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            **row,
            "label": int(row["label"]),
            "prefix_length": int(row["prefix_length"]),
            "sequence": row["sequence"],
        }


def dataset_path(config: dict[str, Any], dataset: str) -> Path:
    processed = Path(config["data"]["processed_dir"])
    split_mode = config["project"]["split_mode"]
    if dataset in {"val", "test"}:
        return processed / "prefixes" / split_mode / f"{dataset}_prefixes.tsv"
    return processed / "prefixes" / "external" / f"{dataset}_prefixes.tsv"


def _stratified_sample_prefix_rows(rows: list[dict[str, str]], max_records: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        buckets[(row.get("prefix_length", ""), row.get("label", ""))].append(row)

    selected: list[dict[str, str]] = []
    per_bucket = max(1, max_records // max(1, len(buckets)))
    leftovers: list[dict[str, str]] = []
    for bucket_rows in buckets.values():
        shuffled = list(bucket_rows)
        rng.shuffle(shuffled)
        selected.extend(shuffled[:per_bucket])
        leftovers.extend(shuffled[per_bucket:])

    if len(selected) < max_records and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_records - len(selected)])
    if len(selected) > max_records:
        rng.shuffle(selected)
        selected = selected[:max_records]
    rng.shuffle(selected)
    return selected


def iter_batches(dataset: PrefixTsvDataset, batch_size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for i in range(len(dataset)):
        batch.append(dataset[i])
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
