from __future__ import annotations

import hashlib
import math
from typing import Any

DNA_TO_ID = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
DNA_2BIT = {"A": 0, "C": 1, "G": 2, "T": 3}
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")
DNA_BYTE_TABLE = bytes(
    [
        0 if byte in {ord("A"), ord("a")} else
        1 if byte in {ord("C"), ord("c")} else
        2 if byte in {ord("G"), ord("g")} else
        3 if byte in {ord("T"), ord("t")} else
        4
        for byte in range(256)
    ]
)
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY*X"
AA_TO_ID = {aa: index for index, aa in enumerate(AA_ALPHABET)}
AA_PAD_ID = AA_TO_ID["X"]
CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def encode_dna_ids(sequence: str, max_len: int) -> tuple[list[int], list[int]]:
    seq = sequence.upper()[:max_len]
    ids = [DNA_TO_ID.get(base, DNA_TO_ID["N"]) for base in seq]
    mask = [1] * len(ids)
    if len(ids) < max_len:
        pad = max_len - len(ids)
        ids.extend([DNA_TO_ID["N"]] * pad)
        mask.extend([0] * pad)
    return ids, mask


def encode_dna_batch_tensors(sequences: list[str], max_len: int, torch: Any):
    if not sequences:
        return (
            torch.empty((0, max_len), dtype=torch.long),
            torch.empty((0, max_len), dtype=torch.float32),
        )
    total = len(sequences) * max_len
    ids_buffer = bytearray([DNA_TO_ID["N"]]) * total
    mask_buffer = bytearray(total)
    for row, sequence in enumerate(sequences):
        encoded = sequence[:max_len].encode("ascii", errors="ignore").translate(DNA_BYTE_TABLE)
        length = min(len(encoded), max_len)
        if length == 0:
            continue
        start = row * max_len
        ids_buffer[start : start + length] = encoded[:length]
        mask_buffer[start : start + length] = b"\x01" * length
    ids = torch.frombuffer(ids_buffer, dtype=torch.uint8).reshape(len(sequences), max_len).to(dtype=torch.long)
    mask = torch.frombuffer(mask_buffer, dtype=torch.uint8).reshape(len(sequences), max_len).to(dtype=torch.float32)
    return ids, mask


def reverse_complement_text(sequence: str) -> str:
    return sequence.translate(COMPLEMENT)[::-1].upper()


def translate_frame(sequence: str, frame: int = 0) -> str:
    seq = sequence.upper()
    amino_acids = []
    for index in range(frame, len(seq) - 2, 3):
        codon = seq[index : index + 3]
        amino_acids.append(CODON_TABLE.get(codon, "X"))
    return "".join(amino_acids)


def six_frame_translate(sequence: str) -> list[str]:
    seq = sequence.upper()
    rc = reverse_complement_text(seq)
    return [translate_frame(seq, frame) for frame in range(3)] + [translate_frame(rc, frame) for frame in range(3)]


def encode_aa_batch_tensors(sequences: list[str], max_aa_len: int, torch: Any):
    frame_count = 6
    ids = torch.full((len(sequences), frame_count, max_aa_len), AA_PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(sequences), frame_count, max_aa_len), dtype=torch.float32)
    for row, sequence in enumerate(sequences):
        for frame_index, aa_sequence in enumerate(six_frame_translate(sequence)):
            clipped = aa_sequence[:max_aa_len]
            if not clipped:
                continue
            values = [AA_TO_ID.get(aa, AA_PAD_ID) for aa in clipped]
            ids[row, frame_index, : len(values)] = torch.tensor(values, dtype=torch.long)
            mask[row, frame_index, : len(values)] = 1.0
    return ids, mask


def canonical_kmer(kmer: str) -> str:
    rc = reverse_complement_text(kmer)
    return min(kmer.upper(), rc)


def hash_dna_kmers(sequence: str, k: int, hash_dim: int, canonical: bool = True) -> list[float]:
    values = [0.0] * hash_dim
    seq = sequence.upper()
    if len(seq) < k:
        return values
    for i in range(0, len(seq) - k + 1):
        kmer = seq[i : i + k]
        if any(base not in DNA_TO_ID or base == "N" for base in kmer):
            continue
        key = canonical_kmer(kmer) if canonical else kmer
        bucket = _stable_hash(key) % hash_dim
        values[bucket] += 1.0
    total = 0.0
    for i, value in enumerate(values):
        if value:
            values[i] = math.log1p(value)
            total += values[i]
    if total:
        values = [value / total for value in values]
    return values


def sequence_scalar_features(sequence: str, prefix_length: int) -> dict[str, float]:
    values = _sequence_scalar_values(sequence)
    return {
        "gc_fraction": values[0],
        "n_fraction": values[1],
        "normalized_entropy": values[2],
        "max_homopolymer_fraction": values[3],
    }


def _sequence_scalar_values(sequence: str) -> list[float]:
    seq = sequence.upper()
    length = max(1, len(seq))
    gc = (seq.count("G") + seq.count("C")) / length
    n_frac = seq.count("N") / length
    entropy = 0.0
    for base in "ACGTN":
        p = seq.count(base) / length
        if p:
            entropy -= p * math.log2(p)
    homopolymer_max = 0
    current = 0
    previous = ""
    for base in seq:
        if base == previous:
            current += 1
        else:
            current = 1
            previous = base
        homopolymer_max = max(homopolymer_max, current)
    return [gc, n_frac, entropy / math.log2(5), homopolymer_max / length]


def _stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("ascii"), digest_size=8).digest(), "little")


def tensorize_batch(batch: list[dict[str, Any]], model_type: str, model_cfg: dict[str, Any], task: str = "binary"):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for ML tensorization. Activate genomic-transformer.") from exc

    if task == "multiclass":
        labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
    else:
        labels = torch.tensor([float(item["label"]) for item in batch], dtype=torch.float32)
    if model_type in {"dna_cnn", "dna_cnn_ani_oe"}:
        max_len = int(model_cfg["max_len"])
        ids, mask = encode_dna_batch_tensors([item["sequence"] for item in batch], max_len, torch)
        return {"input_ids": ids, "mask": mask, "labels": labels}
    if model_type == "dna_cnn_light_ani_oe":
        max_len = int(model_cfg["max_len"])
        ids, mask = encode_dna_batch_tensors([item["sequence"] for item in batch], max_len, torch)
        kmer_k = int(model_cfg.get("kmer_k", 5))
        profile_dim = int(model_cfg.get("kmer_profile_dim", 4**kmer_k))
        kmer_norm = str(model_cfg.get("kmer_normalization", "log1p_l1"))
        kmer_features = torch.zeros((len(batch), profile_dim), dtype=torch.float32)
        scalar_features = torch.zeros((len(batch), int(model_cfg.get("scalar_dim", 4))), dtype=torch.float32)
        for row_index, item in enumerate(batch):
            sequence = item["sequence"]
            _fill_kmer_profile_tensor(kmer_features[row_index], sequence, kmer_k, profile_dim, kmer_norm)
            _fill_scalar_tensor(scalar_features[row_index], sequence, int(item.get("prefix_length", len(sequence))))
        return {
            "input_ids": ids,
            "mask": mask,
            "kmer_features": kmer_features,
            "scalar_features": scalar_features,
            "labels": labels,
        }
    if model_type in {"dna_cnn_kmer_multiclass", "dna_cnn_kmer_ani_oe"}:
        max_len = int(model_cfg["max_len"])
        ids, mask = encode_dna_batch_tensors([item["sequence"] for item in batch], max_len, torch)
        kmer_k = int(model_cfg.get("kmer_k", 5))
        profile_dim = int(model_cfg.get("kmer_profile_dim", 4**kmer_k))
        kmer_norm = str(model_cfg.get("kmer_normalization", "log1p_l1"))
        minimizer_k = int(model_cfg.get("minimizer_k", 11))
        minimizer_window = int(model_cfg.get("minimizer_window", 20))
        minimizer_dim = int(model_cfg.get("minimizer_hash_dim", 4096))
        minimizer_mode = str(model_cfg.get("minimizer_feature_mode", "binary_presence"))
        kmer_features = torch.zeros((len(batch), profile_dim), dtype=torch.float32)
        minimizer_features = torch.zeros((len(batch), minimizer_dim), dtype=torch.float32)
        scalar_features = torch.zeros((len(batch), int(model_cfg.get("scalar_dim", 4))), dtype=torch.float32)
        for row_index, item in enumerate(batch):
            sequence = item["sequence"]
            _fill_kmer_profile_tensor(kmer_features[row_index], sequence, kmer_k, profile_dim, kmer_norm)
            _fill_minimizer_sketch_tensor(minimizer_features[row_index], sequence, minimizer_k, minimizer_window, minimizer_dim, minimizer_mode)
            _fill_scalar_tensor(scalar_features[row_index], sequence, int(item.get("prefix_length", len(sequence))))
        return {
            "input_ids": ids,
            "mask": mask,
            "kmer_features": kmer_features,
            "minimizer_features": minimizer_features,
            "scalar_features": scalar_features,
            "labels": labels,
        }
    if model_type in {"protein_cnn", "protein_cnn_ani_oe"}:
        max_aa_len = int(model_cfg.get("max_aa_len", math.ceil(int(model_cfg["max_len"]) / 3)))
        aa_ids, aa_mask = encode_aa_batch_tensors([item["sequence"] for item in batch], max_aa_len, torch)
        return {"aa_ids": aa_ids, "aa_mask": aa_mask, "labels": labels}
    if model_type in {"dna_protein_cnn", "dna_protein_cnn_ani_oe"}:
        max_len = int(model_cfg["max_len"])
        ids, mask = encode_dna_batch_tensors([item["sequence"] for item in batch], max_len, torch)
        max_aa_len = int(model_cfg.get("max_aa_len", math.ceil(max_len / 3)))
        aa_ids, aa_mask = encode_aa_batch_tensors([item["sequence"] for item in batch], max_aa_len, torch)
        return {"input_ids": ids, "mask": mask, "aa_ids": aa_ids, "aa_mask": aa_mask, "labels": labels}
    if model_type == "dna_hash_mlp":
        k = int(model_cfg["k_dna"])
        hash_dim = int(model_cfg["hash_dim"])
        canonical = bool(model_cfg.get("canonical", True))
        features = torch.zeros((len(batch), hash_dim), dtype=torch.float32)
        for row_index, item in enumerate(batch):
            _fill_hash_tensor(features[row_index], item["sequence"], k, hash_dim, canonical)
        return {"features": features, "labels": labels}
    if model_type == "dna_minimizer_sketch_mlp":
        k = int(model_cfg["k_dna"])
        window = int(model_cfg["window"])
        hash_dim = int(model_cfg["hash_dim"])
        feature_mode = str(model_cfg.get("feature_mode", "binary_presence"))
        features = torch.zeros((len(batch), hash_dim), dtype=torch.float32)
        for row_index, item in enumerate(batch):
            _fill_minimizer_sketch_tensor(features[row_index], item["sequence"], k, window, hash_dim, feature_mode)
        return {"features": features, "labels": labels}
    if model_type == "dna_kmer_profile_mlp":
        k = int(model_cfg["k_dna"])
        profile_dim = int(model_cfg.get("profile_dim", 4**k))
        normalization = str(model_cfg.get("normalization", "log1p_l1"))
        features = torch.zeros((len(batch), profile_dim), dtype=torch.float32)
        for row_index, item in enumerate(batch):
            _fill_kmer_profile_tensor(features[row_index], item["sequence"], k, profile_dim, normalization)
        return {"features": features, "labels": labels}
    raise ValueError(f"Unsupported model type: {model_type}")


def _fill_hash_tensor(vector: Any, sequence: str, k: int, hash_dim: int, canonical: bool = True) -> None:
    seq = sequence.upper()
    if len(seq) < k:
        return
    counts: dict[int, float] = {}
    for i in range(0, len(seq) - k + 1):
        kmer = seq[i : i + k]
        if any(base not in DNA_TO_ID or base == "N" for base in kmer):
            continue
        key = canonical_kmer(kmer) if canonical else kmer
        bucket = _stable_hash(key) % hash_dim
        counts[bucket] = counts.get(bucket, 0.0) + 1.0
    if not counts:
        return
    total = 0.0
    for value in counts.values():
        total += math.log1p(value)
    if not total:
        return
    for bucket, value in counts.items():
        vector[bucket] = math.log1p(value) / total


def canonical_kmer_ints(sequence: str, k: int) -> list[int | None]:
    seq = sequence.upper()
    if k <= 0 or len(seq) < k:
        return []
    mask = (1 << (2 * k)) - 1
    reverse_shift = 2 * (k - 1)
    forward = 0
    reverse = 0
    valid = 0
    out: list[int | None] = []
    for base in seq:
        code = DNA_2BIT.get(base)
        if code is None:
            forward = 0
            reverse = 0
            valid = 0
            if len(out) < max(0, len(seq) - k + 1):
                out.append(None)
            continue
        forward = ((forward << 2) | code) & mask
        reverse = (reverse >> 2) | ((3 - code) << reverse_shift)
        valid += 1
        if valid >= k:
            out.append(min(forward, reverse))
        elif len(out) < max(0, len(seq) - k + 1):
            out.append(None)
    return out[-max(0, len(seq) - k + 1) :]


def minimizer_sketch_vector(
    sequence: str,
    k: int,
    window: int,
    hash_dim: int,
    feature_mode: str = "binary_presence",
) -> list[float]:
    values = [0.0] * hash_dim
    kmers = canonical_kmer_ints(sequence, k)
    if not kmers:
        return values
    effective_window = max(1, min(window, len(kmers)))
    for start in range(0, len(kmers) - effective_window + 1):
        candidates = [_mix64(value) for value in kmers[start : start + effective_window] if value is not None]
        if not candidates:
            continue
        bucket = min(candidates) % hash_dim
        if feature_mode == "binary_presence":
            values[bucket] = 1.0
        else:
            values[bucket] += 1.0
    if feature_mode != "binary_presence":
        _log1p_l1_normalize(values)
    return values


def kmer_profile_vector(sequence: str, k: int, profile_dim: int | None = None, normalization: str = "log1p_l1") -> list[float]:
    dim = int(profile_dim or 4**k)
    values = [0.0] * dim
    for value in canonical_kmer_ints(sequence, k):
        if value is not None and value < dim:
            values[value] += 1.0
    if normalization == "l1":
        total = sum(values)
        if total:
            values = [value / total for value in values]
    elif normalization == "log1p_l1":
        _log1p_l1_normalize(values)
    return values


def _fill_minimizer_sketch_tensor(
    vector: Any,
    sequence: str,
    k: int,
    window: int,
    hash_dim: int,
    feature_mode: str = "binary_presence",
) -> None:
    kmers = canonical_kmer_ints(sequence, k)
    if not kmers:
        return
    counts: dict[int, float] = {}
    effective_window = max(1, min(window, len(kmers)))
    for start in range(0, len(kmers) - effective_window + 1):
        best = None
        for value in kmers[start : start + effective_window]:
            if value is None:
                continue
            hashed = _mix64(value)
            if best is None or hashed < best:
                best = hashed
        if best is None:
            continue
        bucket = best % hash_dim
        if feature_mode == "binary_presence":
            vector[bucket] = 1.0
        else:
            counts[bucket] = counts.get(bucket, 0.0) + 1.0
    if feature_mode != "binary_presence" and counts:
        total = sum(math.log1p(value) for value in counts.values())
        if total:
            for bucket, value in counts.items():
                vector[bucket] = math.log1p(value) / total


def _fill_kmer_profile_tensor(vector: Any, sequence: str, k: int, profile_dim: int, normalization: str) -> None:
    counts: dict[int, float] = {}
    for value in canonical_kmer_ints(sequence, k):
        if value is not None and value < profile_dim:
            counts[value] = counts.get(value, 0.0) + 1.0
    if not counts:
        return
    if normalization == "raw":
        for bucket, value in counts.items():
            vector[bucket] = value
        return
    if normalization == "l1":
        total = sum(counts.values())
        for bucket, value in counts.items():
            vector[bucket] = value / total
        return
    total = sum(math.log1p(value) for value in counts.values())
    if total:
        for bucket, value in counts.items():
            vector[bucket] = math.log1p(value) / total


def _fill_scalar_tensor(vector: Any, sequence: str, prefix_length: int) -> None:
    values = _sequence_scalar_values(sequence)
    for index, value in enumerate(values[: len(vector)]):
        vector[index] = float(value)


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


def _log1p_l1_normalize(values: list[float]) -> None:
    total = 0.0
    for index, value in enumerate(values):
        if value:
            values[index] = math.log1p(value)
            total += values[index]
    if total:
        for index, value in enumerate(values):
            if value:
                values[index] = value / total
