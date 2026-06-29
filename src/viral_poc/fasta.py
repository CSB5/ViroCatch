from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator
import hashlib
import os

from .utils import open_text


@dataclass
class FastaRecord:
    record_id: str
    description: str
    sequence: str


@dataclass
class FastaIndexRecord:
    record_id: str
    length: int
    sequence_offset: int
    line_bases: int
    line_width: int


def normalize_accession(record_id: str) -> str:
    token = record_id.split()[0].split("|")[0]
    if "." in token:
        return token.split(".", 1)[0]
    return token


def iter_fasta(path: str | Path) -> Iterator[FastaRecord]:
    record_id: str | None = None
    description = ""
    chunks: list[str] = []
    with open_text(path, "rt") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if record_id is not None:
                    yield FastaRecord(record_id, description, "".join(chunks).upper())
                description = line[1:].strip()
                record_id = description.split()[0]
                chunks = []
            else:
                chunks.append(line)
    if record_id is not None:
        yield FastaRecord(record_id, description, "".join(chunks).upper())


def build_fasta_index(path: str | Path) -> dict[str, FastaIndexRecord]:
    """Build a small in-memory FASTA index for uncompressed FASTA files."""
    path = Path(path)
    if path.suffix == ".gz":
        raise ValueError(f"Random-access FASTA indexing does not support gzip input: {path}")

    index: dict[str, FastaIndexRecord] = {}
    record_id: str | None = None
    length = 0
    sequence_offset = 0
    line_bases = 0
    line_width = 0

    with open(path, "rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                break
            if line.startswith(b">"):
                if record_id is not None:
                    index[record_id] = FastaIndexRecord(record_id, length, sequence_offset, line_bases, line_width)
                description = line[1:].strip().decode("utf-8", errors="ignore")
                record_id = description.split()[0]
                length = 0
                sequence_offset = handle.tell()
                line_bases = 0
                line_width = 0
                continue
            stripped = line.rstrip(b"\r\n")
            if not stripped:
                continue
            if line_bases == 0:
                line_bases = len(stripped)
                line_width = len(line)
            length += len(stripped)

    if record_id is not None:
        index[record_id] = FastaIndexRecord(record_id, length, sequence_offset, line_bases, line_width)
    return index


def load_or_build_fasta_index(path: str | Path, cache_dir: str | Path | None = None) -> dict[str, FastaIndexRecord]:
    path = Path(path)
    if cache_dir is None:
        return build_fasta_index(path)
    cache_path = _fasta_index_cache_path(path, cache_dir)
    if cache_path.exists():
        cached = _read_fasta_index_cache(cache_path, path)
        if cached is not None:
            return cached
    index = build_fasta_index(path)
    _write_fasta_index_cache(cache_path, path, index)
    return index


def _fasta_index_cache_path(path: Path, cache_dir: str | Path) -> Path:
    resolved = str(path.resolve())
    stat = path.stat()
    key = f"{resolved}|{stat.st_size}|{int(stat.st_mtime)}"
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).hexdigest()
    return Path(cache_dir) / f"{digest}.fai.tsv"


def _read_fasta_index_cache(cache_path: Path, fasta_path: Path) -> dict[str, FastaIndexRecord] | None:
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            header = handle.readline().rstrip("\n").split("\t")
            if header != ["fasta_path", str(fasta_path.resolve())]:
                return None
            index: dict[str, FastaIndexRecord] = {}
            for line in handle:
                record_id, length, sequence_offset, line_bases, line_width = line.rstrip("\n").split("\t")
                index[record_id] = FastaIndexRecord(
                    record_id=record_id,
                    length=int(length),
                    sequence_offset=int(sequence_offset),
                    line_bases=int(line_bases),
                    line_width=int(line_width),
                )
            return index
    except Exception:
        return None


def _write_fasta_index_cache(cache_path: Path, fasta_path: Path, index: dict[str, FastaIndexRecord]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{id(index)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(f"fasta_path\t{fasta_path.resolve()}\n")
            for record in index.values():
                handle.write(
                    "\t".join(
                        [
                            record.record_id,
                            str(record.length),
                            str(record.sequence_offset),
                            str(record.line_bases),
                            str(record.line_width),
                        ]
                    )
                    + "\n"
                )
        tmp.replace(cache_path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def fetch_fasta_subsequence(path: str | Path, record: FastaIndexRecord, start: int, end: int) -> str:
    if record.line_bases <= 0:
        return ""
    start = max(0, int(start))
    end = min(int(end), record.length)
    if end <= start:
        return ""

    chunks: list[bytes] = []
    position = start
    with open(path, "rb") as handle:
        while position < end:
            line_number, in_line = divmod(position, record.line_bases)
            take = min(end - position, record.line_bases - in_line)
            offset = record.sequence_offset + (line_number * record.line_width) + in_line
            handle.seek(offset)
            chunks.append(handle.read(take))
            position += take
    return b"".join(chunks).decode("ascii", errors="ignore").upper()


def write_fasta(path: str | Path, records: Iterable[tuple[str, str]]) -> int:
    count = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record_id, sequence in records:
            handle.write(f">{record_id}\n")
            for i in range(0, len(sequence), 80):
                handle.write(sequence[i : i + 80] + "\n")
            count += 1
    return count


def n_fraction(sequence: str) -> float:
    if not sequence:
        return 1.0
    return sequence.upper().count("N") / len(sequence)


def reverse_complement(sequence: str) -> str:
    table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return sequence.translate(table)[::-1].upper()


def add_errors(sequence: str, substitution: float, insertion: float, deletion: float, rng: random.Random) -> str:
    bases = ["A", "C", "G", "T"]
    seq = list(sequence.upper())

    kept = [base for base in seq if rng.random() >= deletion]
    with_insertions: list[str] = []
    for base in kept:
        if rng.random() < insertion:
            with_insertions.append(rng.choice(bases))
        if rng.random() < substitution and base in bases:
            with_insertions.append(rng.choice([b for b in bases if b != base]))
        else:
            with_insertions.append(base)
    if rng.random() < insertion:
        with_insertions.append(rng.choice(bases))
    return "".join(with_insertions)
