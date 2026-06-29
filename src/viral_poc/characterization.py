from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable
from urllib.request import urlretrieve

from .fasta import iter_fasta, normalize_accession, write_fasta
from .minimap2 import parse_paf_best
from .utils import ensure_dir, format_missing_tool, load_config, read_tsv, write_tsv

TAXONOMY_COLUMNS = [
    "accession",
    "kingdom_class",
    "source_class",
    "species",
    "genus",
    "family",
    "phylum",
    "source",
    "selection_reason",
    "fasta_path",
    "sequence_id",
]

SPLIT_COLUMNS = TAXONOMY_COLUMNS + ["split"]

ANI_COLUMNS = [
    "accession",
    "source_class",
    "split",
    "nearest_train_accession",
    "ani_to_nearest_train",
    "ani_bin",
    "ani_status",
]

PREDICTION_COLUMNS = [
    "method",
    "mode",
    "threshold",
    "read_id",
    "source_accession",
    "source_class",
    "split",
    "ani_to_nearest_train",
    "ani_bin",
    "mapped",
    "mapq",
    "decision",
]

TRUTH_COLUMNS = [
    "read_id",
    "source_accession",
    "source_class",
    "split",
    "ani_to_nearest_train",
    "ani_bin",
    "sequence",
]

PREFIX_FASTA_SUFFIX = "_prefixes.fasta"
TRUTH_TSV_SUFFIX = "_truth.tsv"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_characterization_config(path: str | Path) -> dict[str, Any]:
    config = load_config(path)
    config["_config_path"] = str(path)
    return config


def ensure_project_local_caches(config: dict[str, Any], root: str | Path | None = None) -> dict[str, str]:
    root_path = Path(root or project_root()).resolve()
    cache_env: dict[str, str] = {}
    cache_cfg = config.get("tool_cache", {})
    env_names = {
        "ete3": "ETE3_DATA",
        "taxonkit": "TAXONKIT_DB",
        "ncbi_datasets": "NCBI_DATASETS_CACHE",
        "skani": "SKANI_CACHE",
    }
    for key, raw_path in cache_cfg.items():
        path = Path(raw_path)
        resolved = (root_path / path).resolve() if not path.is_absolute() else path.resolve()
        if not _is_relative_to(resolved, root_path):
            raise RuntimeError(f"Tool cache for {key} must stay inside the repo: {resolved}")
        ensure_dir(resolved)
        env_name = env_names.get(str(key))
        if env_name:
            cache_env[env_name] = str(resolved)
    return cache_env


def tool_env(config: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    env.update(ensure_project_local_caches(config))
    return env


def require_tools(config: dict[str, Any], tools: Iterable[str]) -> None:
    tool_cfg = config.get("tools", {})
    missing = []
    for name in tools:
        executable = tool_cfg.get(name, name)
        if shutil.which(str(executable)) is None:
            missing.append(str(executable))
    if missing:
        raise RuntimeError("; ".join(format_missing_tool(tool) for tool in missing))


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def prepare_metadata(config: dict[str, Any]) -> dict[str, Path]:
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    outputs: dict[str, Path] = {}
    if config.get("genome_pool_resolution", {}).get("download_virus_host_db", False):
        print("Downloading/checking Virus-Host DB metadata...")
        outputs["virus_host_db"] = download_virus_host_db(config)
        print(f"Virus-Host DB ready: {outputs['virus_host_db']}")
    print("Resolving genome-pool manifest...")
    manifest_path = resolve_genome_pool_manifest(config)
    outputs["genome_pool_manifest"] = manifest_path
    print(f"Genome-pool manifest written: {manifest_path}")
    print("Building taxonomy table...")
    taxonomy_rows = build_taxonomy_rows(config)
    taxonomy_path = metadata_dir / "taxonomy.tsv"
    write_tsv(taxonomy_path, taxonomy_rows, TAXONOMY_COLUMNS, lineterminator="\n")

    summary_path = metadata_dir / "taxonomy_summary.tsv"
    summary_rows = _summary_rows(taxonomy_rows, ["source_class"])
    write_tsv(summary_path, summary_rows, ["source_class", "n"])
    print(f"Taxonomy rows: {len(taxonomy_rows)}")
    outputs.update({"taxonomy": taxonomy_path, "summary": summary_path})
    return outputs


def download_virus_host_db(config: dict[str, Any], force: bool = False) -> Path:
    url = config.get("inputs", {}).get("virus_host_db_url")
    if not url:
        raise RuntimeError("inputs.virus_host_db_url is not configured.")
    out = Path(config["inputs"]["virus_host_db"])
    if out.exists() and not force:
        print(f"Using existing Virus-Host DB: {out}")
        return out
    ensure_dir(out.parent)
    cache_dir = ensure_dir(Path(config["paths"]["cache_dir"]) / "virushostdb")
    tmp = cache_dir / (out.name + ".download")
    urlretrieve(str(url), tmp)
    tmp.replace(out)
    return out


def resolve_genome_pool_manifest(config: dict[str, Any]) -> Path:
    """Create a reviewable manifest. Downloading occurs only with explicit config.

    The first implementation is conservative: it records configured seed taxa
    and any already-resolved accessions/FASTA paths, then optionally resolves
    missing accessions with NCBI Datasets when
    genome_pool_resolution.resolve_with_ncbi_datasets is true.
    """
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    out = metadata_dir / "genome_pool_manifest.tsv"
    resolution_cfg = config.get("genome_pool_resolution", {})
    if out.exists() and not resolution_cfg.get("resolve_with_ncbi_datasets", False) and not resolution_cfg.get("download_resolved_accessions", False):
        existing_rows = read_tsv(out)
        with_fasta = sum(1 for row in existing_rows if row.get("fasta_path"))
        if with_fasta:
            print(f"Using existing resolved genome-pool manifest: {out} ({with_fasta} rows with FASTA)")
            return out
    pool_config = load_config(config["configs"]["genome_pools"])
    rows = _manifest_seed_rows(pool_config)
    print(f"Manifest seed rows: {len(rows)}")
    if resolution_cfg.get("resolve_with_ncbi_datasets", False):
        require_tools(config, ["ncbi_datasets"])
        rows = _resolve_manifest_rows_with_datasets(config, rows)
    if resolution_cfg.get("download_resolved_accessions", False):
        require_tools(config, ["ncbi_datasets"])
        rows = _download_manifest_rows_with_datasets(config, rows)
    columns = TAXONOMY_COLUMNS
    write_tsv(out, rows, columns)
    unresolved = sum(1 for row in rows if not row.get("accession"))
    with_fasta = sum(1 for row in rows if row.get("fasta_path"))
    print(f"Manifest status: total={len(rows)} resolved={len(rows)-unresolved} unresolved={unresolved} with_fasta={with_fasta}")
    return out


def _resolve_manifest_rows_with_datasets(config: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    total = sum(1 for row in rows if not row.get("accession"))
    done = 0
    unresolved = 0
    for row in rows:
        if row.get("accession"):
            out.append(row)
            continue
        done += 1
        species = row.get("species", "")
        print(f"[resolve {done}/{total}] {species}")
        resolved = _resolve_manifest_row_with_datasets(config, row)
        if resolved.get("accession"):
            print(f"  resolved -> {resolved['accession']}")
        else:
            unresolved += 1
            print(f"  unresolved: {resolved.get('selection_reason', '')}")
        out.append(resolved)
    print(f"Resolution complete: attempted={total} unresolved={unresolved}")
    return out


def _download_manifest_rows_with_datasets(config: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    total = sum(1 for row in rows if row.get("accession") and not row.get("fasta_path"))
    done = 0
    downloaded = 0
    for row in rows:
        if not row.get("accession") or row.get("fasta_path"):
            out.append(row)
            continue
        done += 1
        print(f"[download {done}/{total}] {row.get('accession')} {row.get('species', '')}")
        updated = _download_manifest_row_with_datasets(config, row)
        if updated.get("fasta_path"):
            downloaded += 1
            print(f"  fasta -> {updated['fasta_path']}")
        else:
            print("  no FASTA found after download")
        out.append(updated)
    print(f"Download complete: attempted={total} with_fasta={downloaded}")
    return out


def _manifest_seed_rows(pool_config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = _seed_taxonomy_rows(pool_config)
    for row in pool_config.get("resolved_genomes", []) or []:
        rows.append({name: row.get(name, "") for name in TAXONOMY_COLUMNS})
    return rows


def _resolve_manifest_row_with_datasets(config: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    if str(row.get("resolve_with_ncbi_datasets", "")).lower() == "false":
        updated = dict(row)
        updated["selection_reason"] = row.get("selection_reason", "resolution_disabled")
        return updated
    species = str(row.get("species", "")).strip()
    if not species:
        return row
    cache_dir = ensure_dir(Path(config["paths"]["cache_dir"]) / "ncbi_datasets" / "summaries")
    key = hashlib.blake2b(species.encode("utf-8"), digest_size=12).hexdigest()
    summary_path = cache_dir / f"{key}.jsonl"
    if not summary_path.exists():
        cmd = [
            config["tools"].get("ncbi_datasets", "datasets"),
            "summary",
            "genome",
            "taxon",
            species,
            "--assembly-source",
            "RefSeq",
            "--as-json-lines",
        ]
        with open(summary_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.PIPE, text=True, env=tool_env(config))
        if proc.returncode != 0:
            updated = dict(row)
            message = " ".join(proc.stderr.strip().split())
            updated["selection_reason"] = f"{row.get('selection_reason', '')};unresolved_by_ncbi_datasets:{message[:180]}"
            return updated
    accession = _select_accession_from_datasets_summary(summary_path)
    if accession:
        updated = dict(row)
        updated["accession"] = accession
        updated["selection_reason"] = f"{row.get('selection_reason', '')};resolved_by_ncbi_datasets"
        return updated
    updated = dict(row)
    updated["selection_reason"] = f"{row.get('selection_reason', '')};unresolved_by_ncbi_datasets:no_refseq_genome"
    return updated


def _select_accession_from_datasets_summary(path: Path) -> str:
    candidates: list[tuple[int, str]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            accession = _find_first_key(data, {"assembly_accession", "accession", "current_accession"})
            if not accession:
                continue
            text = json.dumps(data).lower()
            score = 0
            if "reference genome" in text or "representative genome" in text:
                score += 100
            if "complete genome" in text:
                score += 20
            if str(accession).startswith("GCF_"):
                score += 10
            candidates.append((score, str(accession)))
    if not candidates:
        return ""
    return sorted(candidates, key=lambda item: (-item[0], item[1]))[0][1]


def _find_first_key(data: Any, keys: set[str]) -> Any:
    if isinstance(data, dict):
        for key, value in data.items():
            if key in keys and value:
                return value
            found = _find_first_key(value, keys)
            if found:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _find_first_key(item, keys)
            if found:
                return found
    return None


def _download_manifest_row_with_datasets(config: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    accession = str(row.get("accession", "")).strip()
    if not accession:
        return row
    download_dir = ensure_dir(Path(config["paths"]["work_dir"]) / "genomes" / accession)
    fasta = _find_first_fasta(download_dir)
    if fasta is None:
        zip_path = download_dir / f"{accession}.zip"
        retries = int(config.get("genome_pool_resolution", {}).get("download_retries", 2))
        last_error = ""
        for attempt in range(1, retries + 2):
            proc = subprocess.run(
                [
                    config["tools"].get("ncbi_datasets", "datasets"),
                    "download",
                    "genome",
                    "accession",
                    accession,
                    "--include",
                    "genome",
                    "--filename",
                    str(zip_path),
                ],
                env=tool_env(config),
                stderr=subprocess.PIPE,
                text=True,
            )
            if proc.returncode == 0:
                break
            last_error = " ".join((proc.stderr or "").strip().split())
            print(f"  download attempt {attempt} failed for {accession}: {last_error[:180]}")
            if zip_path.exists():
                zip_path.unlink()
        else:
            updated = dict(row)
            updated["selection_reason"] = f"{row.get('selection_reason', '')};download_failed:{last_error[:180]}"
            return updated
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(download_dir)
        except zipfile.BadZipFile as exc:
            updated = dict(row)
            updated["selection_reason"] = f"{row.get('selection_reason', '')};download_failed:bad_zip:{exc}"
            return updated
        fasta = _find_first_fasta(download_dir)
    updated = dict(row)
    if fasta:
        updated["fasta_path"] = str(fasta)
        first_record = next(iter_fasta(fasta), None)
        if first_record:
            updated["sequence_id"] = first_record.record_id
    return updated


def _find_first_fasta(root: Path) -> Path | None:
    for path in sorted(root.rglob("*")):
        if path.suffix in {".fa", ".fna", ".fasta"}:
            return path
    return None


def build_taxonomy_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    existing = Path(config["inputs"].get("existing_metadata", ""))
    human_host_accessions = load_human_host_accessions(config)
    if existing.exists():
        for row in read_tsv(existing):
            label = str(row.get("label", ""))
            if label == "1":
                source_class = "phage" if is_phage_row(row) else "target_viral"
                accession = row.get("accession") or row.get("genome_id", "")
                if source_class == "target_viral" and human_host_accessions and accession not in human_host_accessions:
                    continue
                kingdom_class = "viral"
            elif label == "0":
                source_class = "bacteria" if _looks_bacterial(row) else "background_negative"
                kingdom_class = "bacteria" if source_class == "bacteria" else "background"
            else:
                continue
            rows.append(_taxonomy_from_existing(row, kingdom_class, source_class))

    manifest_path = Path(config["paths"]["metadata_dir"]) / "genome_pool_manifest.tsv"
    if manifest_path.exists():
        for row in read_tsv(manifest_path):
            rows.append({name: row.get(name, "") for name in TAXONOMY_COLUMNS})
    else:
        pool_config = load_config(config["configs"]["genome_pools"])
        for row in _seed_taxonomy_rows(pool_config):
            rows.append(row)

    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("source_class", "")), str(row.get("accession", "")), str(row.get("species", "")))
        deduped.setdefault(key, row)
    return list(deduped.values())


def load_human_host_accessions(config: dict[str, Any]) -> set[str]:
    host_path = Path(config.get("inputs", {}).get("virus_host_db", ""))
    require_host = bool(config.get("genome_pool_resolution", {}).get("require_virus_host_db", False))
    if not host_path.exists():
        if require_host:
            raise RuntimeError(f"Virus-Host DB metadata is required but missing: {host_path}")
        return set()
    accessions: set[str] = set()
    with open(host_path, "r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = "\t" if sample.count("\t") >= sample.count(",") else ","
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            joined = " ".join(str(value) for value in row.values()).lower()
            if "homo sapiens" not in joined and "human" not in joined:
                continue
            for accession in _row_accessions(row):
                accessions.add(normalize_accession(accession))
    return accessions


def _row_accessions(row: dict[str, Any]) -> list[str]:
    value = _row_first(
        row,
        [
            "accession",
            "virus_accession",
            "refseq_accession",
            "genome_accession",
            "nuccore_acc",
            "refseq id",
            "refseq ids",
        ],
    )
    if not value:
        return []
    tokens = []
    for token in str(value).replace(",", " ").replace(";", " ").split():
        token = token.strip()
        if token and token.lower() not in {"-", "na", "n/a", "none"}:
            tokens.append(token)
    return tokens


def _row_first(row: dict[str, Any], names: list[str]) -> str:
    lowered = {key.lower(): value for key, value in row.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value:
            return str(value)
    for key, value in row.items():
        if "accession" in key.lower() and value:
            return str(value)
    return ""


def is_phage_row(row: dict[str, Any]) -> bool:
    text = " ".join(str(row.get(key, "")) for key in ["species", "genus", "family", "order", "source_database", "sequence_id"])
    lowered = text.lower()
    return "phage" in lowered or "caudoviricetes" in lowered or "duplodnaviria" in lowered


def _looks_bacterial(row: dict[str, Any]) -> bool:
    text = " ".join(str(row.get(key, "")) for key in ["source_database", "fasta_path", "species", "genus"]).lower()
    return "bacteria" in text or "gcf_" in text or "gca_" in text


def _taxonomy_from_existing(row: dict[str, Any], kingdom_class: str, source_class: str) -> dict[str, Any]:
    return {
        "accession": row.get("accession") or row.get("genome_id", ""),
        "kingdom_class": kingdom_class,
        "source_class": source_class,
        "species": row.get("species", "unknown") or "unknown",
        "genus": row.get("genus", "unknown") or "unknown",
        "family": row.get("family", "unknown") or "unknown",
        "phylum": row.get("phylum", "unknown") or "unknown",
        "source": row.get("source_database", "existing_metadata") or "existing_metadata",
        "selection_reason": "existing_metadata",
        "fasta_path": row.get("fasta_path", ""),
        "sequence_id": row.get("sequence_id", ""),
    }


def _seed_taxonomy_rows(pool_config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group, species_list in pool_config.get("bacteria_seed_species", {}).items():
        for species in species_list:
            genus = str(species).split()[0] if str(species).split() else "unknown"
            phylum = _seed_phylum(species, group)
            rows.append(
                {
                    "accession": "",
                    "kingdom_class": "bacteria",
                    "source_class": "bacteria",
                    "species": species,
                    "genus": genus,
                    "family": "unknown",
                    "phylum": phylum,
                    "source": group,
                    "selection_reason": "seed_taxon_requires_resolution",
                    "fasta_path": "",
                    "sequence_id": "",
                }
            )
    for item in pool_config.get("host", []):
        rows.append(
            {
                "accession": item.get("accession", ""),
                "kingdom_class": "host",
                "source_class": "human",
                "species": item.get("species", "Homo sapiens"),
                "genus": "Homo",
                "family": "Hominidae",
                "phylum": "Chordata",
                "source": item.get("source", "configured"),
                "selection_reason": item.get("assembly", "configured_host"),
                "fasta_path": item.get("fasta_path", ""),
                "sequence_id": item.get("sequence_id", ""),
            }
        )
    for species in pool_config.get("fungi", []):
        rows.append(_configured_background_row(species, "fungi", "fungi"))
    for item in pool_config.get("plant_organelles", []):
        row = _configured_background_row(item.get("species", ""), "plant_organelle", item.get("common_name", "plant_organelle"))
        row["selection_reason"] = item.get("selection_reason", row["selection_reason"])
        row["resolve_with_ncbi_datasets"] = item.get("resolve_with_ncbi_datasets", False)
        rows.append(row)
    for item in pool_config.get("plant_viruses", []):
        rows.append(_configured_background_row(item.get("name", ""), "plant_virus", item.get("group", "plant_virus"), kingdom_class="viral"))
    return rows


def _seed_phylum(species: str, group: str) -> str:
    genus = species.split()[0]
    if group == "heldout_bacterial_phyla":
        if genus in {"Treponema", "Brachyspira", "Leptospira", "Borrelia"}:
            return "Spirochaetota"
        if genus in {"Akkermansia", "Verrucomicrobium", "Opitutus"}:
            return "Verrucomicrobiota"
    return "unknown"


def _configured_background_row(species: str, source_class: str, source: str, kingdom_class: str = "background") -> dict[str, Any]:
    genus = str(species).split()[0] if str(species).split() else "unknown"
    return {
        "accession": "",
        "kingdom_class": kingdom_class,
        "source_class": source_class,
        "species": species,
        "genus": genus,
        "family": "unknown",
        "phylum": "unknown",
        "source": source,
        "selection_reason": "configured_taxon_requires_resolution",
        "fasta_path": "",
        "sequence_id": "",
    }


def assign_splits(config: dict[str, Any]) -> dict[str, Path]:
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    taxonomy_path = metadata_dir / "taxonomy.tsv"
    if not taxonomy_path.exists():
        raise RuntimeError(f"Missing taxonomy table: {taxonomy_path}")
    split_config = load_config(config["configs"]["splits"])
    rows = assign_split_rows(read_tsv(taxonomy_path), split_config)
    out = metadata_dir / "split_assignments.tsv"
    write_tsv(out, rows, SPLIT_COLUMNS, lineterminator="\n")
    summary = metadata_dir / "split_summary.tsv"
    write_tsv(summary, _summary_rows(rows, ["source_class", "split"]), ["source_class", "split", "n"])
    assert_split_disjointness(rows)
    return {"splits": out, "summary": summary}


def assign_split_rows(rows: list[dict[str, str]], split_config: dict[str, Any]) -> list[dict[str, Any]]:
    seed = int(split_config.get("seed", 42))
    held_families = set(split_config.get("held_out_viral_families", []))
    held_genera = set(split_config.get("held_out_viral_genera", []))
    held_phyla = set(split_config.get("held_out_bacterial_phyla", []))
    species_fraction = float(split_config.get("held_out_species_fraction", 0.2))
    held_species = _sample_viral_species(rows, held_families, held_genera, species_fraction, seed)

    assigned = []
    for row in rows:
        updated = dict(row)
        source_class = row.get("source_class", "")
        if source_class == "target_viral":
            family = row.get("family", "")
            genus = row.get("genus", "")
            species = row.get("species", "")
            if family in held_families:
                split = "test_heldout_family"
            elif genus in held_genera:
                split = "test_heldout_genus"
            elif species in held_species:
                split = "test_heldout_species"
            else:
                split = "train"
        elif source_class == "bacteria":
            split = "test_heldout_phylum" if row.get("phylum", "") in held_phyla else "train"
        elif source_class == "human":
            split = "human"
        elif source_class == "plant_organelle":
            split = "plant_chloroplast"
        elif source_class == "fungi":
            split = "fungi"
        elif source_class == "phage":
            split = "phages"
        elif source_class == "plant_virus":
            split = "plant_viruses"
        else:
            split = "background"
        updated["split"] = split
        assigned.append(updated)
    return assigned


def _sample_viral_species(rows: list[dict[str, str]], held_families: set[str], held_genera: set[str], fraction: float, seed: int) -> set[str]:
    species = sorted(
        {
            row.get("species", "")
            for row in rows
            if row.get("source_class") == "target_viral"
            and row.get("family", "") not in held_families
            and row.get("genus", "") not in held_genera
            and row.get("species", "")
            and row.get("species", "unknown").lower() != "unknown"
        }
    )
    rng = random.Random(seed)
    rng.shuffle(species)
    n = int(round(len(species) * fraction))
    return set(species[:n])


def assert_split_disjointness(rows: list[dict[str, Any]]) -> None:
    splits_by_accession: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        accession = str(row.get("accession", "")).strip()
        if not accession:
            continue
        splits_by_accession[accession].add(str(row.get("split", "")))
    leaked = {acc: splits for acc, splits in splits_by_accession.items() if len(splits) > 1}
    if leaked:
        examples = list(leaked.items())[:10]
        raise RuntimeError(f"Accession split leakage detected: {examples}")


def ani_bin(ani: float | int | str, sentinel: float = 60.0) -> str:
    value = float(ani)
    if value < sentinel:
        return "<60"
    if value < 70:
        return "60-70"
    if value < 80:
        return "70-80"
    if value < 90:
        return "80-90"
    if value < 95:
        return "90-95"
    return "95-100"


def write_empty_ani_table(config: dict[str, Any]) -> Path:
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    split_path = metadata_dir / "split_assignments.tsv"
    if not split_path.exists():
        raise RuntimeError(f"Missing split assignments: {split_path}")
    sentinel = float(config.get("ani", {}).get("sentinel_below_floor", 60))
    rows = []
    for row in read_tsv(split_path):
        split = row.get("split", "")
        if split == "train" or split in {"human", "plant_chloroplast", "fungi", "phages", "plant_viruses", "background"}:
            continue
        rows.append(
            {
                "accession": row.get("accession", ""),
                "source_class": row.get("source_class", ""),
                "split": split,
                "nearest_train_accession": "",
                "ani_to_nearest_train": sentinel,
                "ani_bin": ani_bin(sentinel),
                "ani_status": "pending_skani",
            }
        )
    out = metadata_dir / "ani_to_train.tsv"
    write_tsv(out, rows, ANI_COLUMNS)
    return out


def compute_ani_to_train(config: dict[str, Any]) -> Path:
    require_tools(config, ["skani"])
    metadata_dir = ensure_dir(config["paths"]["metadata_dir"])
    split_path = metadata_dir / "split_assignments.tsv"
    if not split_path.exists():
        raise RuntimeError(f"Missing split assignments: {split_path}")
    rows = read_tsv(split_path)
    out_rows = []
    sentinel = float(config.get("ani", {}).get("sentinel_below_floor", 60))
    train_by_class = {
        "target_viral": [row for row in rows if row.get("source_class") == "target_viral" and row.get("split") == "train" and row.get("fasta_path")],
        "bacteria": [row for row in rows if row.get("source_class") == "bacteria" and row.get("split") == "train" and row.get("fasta_path")],
    }
    test_rows = [
        row
        for row in rows
        if row.get("split", "").startswith("test_")
        and row.get("source_class") in train_by_class
        and row.get("fasta_path")
    ]
    if str(config.get("ani", {}).get("method", "search")) == "search":
        out_rows = _compute_ani_to_train_search(config, test_rows, train_by_class, sentinel)
        out = metadata_dir / "ani_to_train.tsv"
        write_tsv(out, out_rows, ANI_COLUMNS)
        return out
    out_rows = []
    total_comparisons = sum(len(train_by_class[test["source_class"]]) for test in test_rows)
    print(
        "ANI computation: "
        f"test_genomes={len(test_rows)} "
        f"train_target_viral={len(train_by_class['target_viral'])} "
        f"train_bacteria={len(train_by_class['bacteria'])} "
        f"pairwise_comparisons={total_comparisons}",
        flush=True,
    )
    comparison_idx = 0
    cache_hits = 0
    cache_misses = 0
    progress = _progress_bar(test_rows, desc="ANI test genomes", unit="genome")
    for test_idx, test in enumerate(progress, start=1):
        best_accession = ""
        best_ani = sentinel
        status = "below_skani_floor"
        test_fasta = _skani_row_fasta(config, test)
        if test_fasta is None:
            out_rows.append(
                {
                    "accession": test.get("accession", ""),
                    "source_class": test.get("source_class", ""),
                    "split": test.get("split", ""),
                    "nearest_train_accession": "",
                    "ani_to_nearest_train": sentinel,
                    "ani_bin": ani_bin(sentinel, sentinel=sentinel),
                    "ani_status": "missing_query_sequence",
                }
            )
            continue
        train_pool = train_by_class[test["source_class"]]
        _progress_write(
            progress,
            f"[ANI {test_idx}/{len(test_rows)}] {test.get('accession', '')} "
            f"({test.get('split', '')}/{test.get('source_class', '')}) vs {len(train_pool)} train genomes",
        )
        for train in train_pool:
            train_fasta = _skani_row_fasta(config, train)
            if train_fasta is None:
                continue
            ani, cached = _run_skani_pair(config, test_fasta, train_fasta)
            comparison_idx += 1
            cache_hits += int(cached)
            cache_misses += int(not cached)
            if ani is not None and ani > best_ani:
                best_ani = ani
                best_accession = train.get("accession", "")
                status = "ok"
            if comparison_idx % 100 == 0:
                _set_progress_postfix(
                    progress,
                    pairs=f"{comparison_idx}/{total_comparisons}",
                    cached=cache_hits,
                    run=cache_misses,
                    best=f"{best_ani:.2f}",
                )
        _set_progress_postfix(progress, pairs=f"{comparison_idx}/{total_comparisons}", cached=cache_hits, run=cache_misses, best=f"{best_ani:.2f}")
        out_rows.append(
            {
                "accession": test.get("accession", ""),
                "source_class": test.get("source_class", ""),
                "split": test.get("split", ""),
                "nearest_train_accession": best_accession,
                "ani_to_nearest_train": f"{best_ani:.4f}",
                "ani_bin": ani_bin(best_ani, sentinel=sentinel),
                "ani_status": status,
            }
        )
    _close_progress(progress)
    print(f"ANI complete: pairs={comparison_idx} cache_hits={cache_hits} skani_runs={cache_misses}", flush=True)
    out = metadata_dir / "ani_to_train.tsv"
    write_tsv(out, out_rows, ANI_COLUMNS)
    return out


def _compute_ani_to_train_search(
    config: dict[str, Any],
    test_rows: list[dict[str, str]],
    train_by_class: dict[str, list[dict[str, str]]],
    sentinel: float,
) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    print(
        "ANI computation using skani sketch/search: "
        f"test_genomes={len(test_rows)} "
        f"train_target_viral={len(train_by_class.get('target_viral', []))} "
        f"train_bacteria={len(train_by_class.get('bacteria', []))}",
        flush=True,
    )
    for source_class, class_test_rows in _group_rows(test_rows, ["source_class"]).items():
        class_name = source_class[0]
        train_rows = train_by_class.get(class_name, [])
        if not class_test_rows or not train_rows:
            continue
        print(f"[ANI search] {class_name}: queries={len(class_test_rows)} references={len(train_rows)}", flush=True)
        search_rows = _run_skani_search_for_class(config, class_name, class_test_rows, train_rows)
        by_query = {row["query_accession"]: row for row in search_rows}
        for test in class_test_rows:
            hit = by_query.get(test.get("accession", ""))
            best_ani = float(hit["ani"]) if hit else sentinel
            status = "ok" if hit else "below_skani_floor"
            out_rows.append(
                {
                    "accession": test.get("accession", ""),
                    "source_class": test.get("source_class", ""),
                    "split": test.get("split", ""),
                    "nearest_train_accession": hit.get("reference_accession", "") if hit else "",
                    "ani_to_nearest_train": f"{best_ani:.4f}",
                    "ani_bin": ani_bin(best_ani, sentinel=sentinel),
                    "ani_status": status,
                }
            )
    return out_rows


def _run_skani_search_for_class(
    config: dict[str, Any],
    source_class: str,
    test_rows: list[dict[str, str]],
    train_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    cache = ensure_dir(Path(config["paths"]["cache_dir"]) / "skani" / "search" / source_class)
    train_fastas, train_map = _row_fastas_and_map(config, train_rows)
    query_fastas, query_map = _row_fastas_and_map(config, test_rows)
    if not train_fastas or not query_fastas:
        return []
    train_key = _paths_digest(train_fastas)
    query_key = _paths_digest(query_fastas)
    db_dir = cache / f"train_db_{train_key}"
    train_list = cache / f"train_{train_key}.txt"
    query_list = cache / f"query_{query_key}.txt"
    search_out = cache / f"query_{query_key}_vs_train_{train_key}.tsv"
    _write_path_list(train_list, train_fastas)
    _write_path_list(query_list, query_fastas)
    threads = str(int(config.get("ani", {}).get("threads", 3)))
    skani = config["tools"].get("skani", "skani")
    if not db_dir.exists():
        print(f"[ANI search] sketching {source_class} training DB: {len(train_fastas)} references", flush=True)
        subprocess.run([skani, "sketch", "-l", str(train_list), "-o", str(db_dir), "-t", threads], check=True, env=tool_env(config))
    else:
        print(f"[ANI search] using cached {source_class} DB: {db_dir}", flush=True)
    if not search_out.exists():
        print(f"[ANI search] searching {source_class}: {len(query_fastas)} queries", flush=True)
        cmd = [
            skani,
            "search",
            "-d",
            str(db_dir),
            "--ql",
            str(query_list),
            "-n",
            str(int(config.get("ani", {}).get("search_top_n", 1))),
            "-s",
            str(config.get("ani", {}).get("search_screen_identity", 60)),
            "--min-af",
            str(config.get("ani", {}).get("search_min_af", 0)),
            "-t",
            threads,
            "-o",
            str(search_out),
        ]
        subprocess.run(cmd, check=True, env=tool_env(config))
    else:
        print(f"[ANI search] using cached search output: {search_out}", flush=True)
    return _parse_skani_search_output(search_out, query_map, train_map)


def _row_fastas_and_map(config: dict[str, Any], rows: list[dict[str, str]]) -> tuple[list[Path], dict[str, str]]:
    paths: list[Path] = []
    path_to_accession: dict[str, str] = {}
    progress = _progress_bar(rows, desc="prepare skani FASTAs", unit="genome")
    for row in progress:
        path = _skani_row_fasta(config, row)
        if path is None:
            continue
        paths.append(path)
        accession = row.get("accession", "")
        path_to_accession[_canonical_path_key(path)] = accession
        path_to_accession[path.name] = accession
        path_to_accession[path.stem] = accession
    _close_progress(progress)
    return paths, path_to_accession


def _write_path_list(path: Path, paths: list[Path]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        for item in paths:
            handle.write(f"{item}\n")


def _paths_digest(paths: list[Path]) -> str:
    text = "\n".join(str(path.resolve()) for path in sorted(paths))
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()


def _parse_skani_search_output(path: Path, query_map: dict[str, str], train_map: dict[str, str]) -> list[dict[str, Any]]:
    hits: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            query_key = _lookup_path_key(row, ["Query_file", "Query", "query_file", "query"])
            ref_key = _lookup_path_key(row, ["Ref_file", "Reference_file", "Ref", "ref_file", "reference"])
            query_accession = _lookup_accession_for_output_path(query_key, query_map)
            ref_accession = _lookup_accession_for_output_path(ref_key, train_map)
            try:
                ani_value = float(row.get("ANI", row.get("ani", "")))
            except ValueError:
                continue
            old = hits.get(query_accession)
            if old is None or ani_value > float(old["ani"]):
                hits[query_accession] = {
                    "query_accession": query_accession,
                    "reference_accession": ref_accession,
                    "ani": ani_value,
                }
    return list(hits.values())


def _lookup_path_key(row: dict[str, str], names: list[str]) -> str:
    lowered = {key.lower(): value for key, value in row.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value:
            return _canonical_path_key(Path(value))
    return ""


def _lookup_accession_for_output_path(value: str, mapping: dict[str, str]) -> str:
    if value in mapping:
        return mapping[value]
    path = Path(value)
    for key in [_canonical_path_key(path), path.name, path.stem]:
        if key in mapping:
            return mapping[key]
    return normalize_accession(path.stem)


def _canonical_path_key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def _skani_row_fasta(config: dict[str, Any], row: dict[str, str]) -> Path | None:
    sequence = _load_sequence_for_row(row)
    if not sequence:
        return None
    cache = ensure_dir(Path(config["paths"]["cache_dir"]) / "skani" / "row_fastas")
    key_text = "|".join(
        [
            row.get("accession", ""),
            row.get("sequence_id", ""),
            str(Path(row.get("fasta_path", "")).resolve()) if row.get("fasta_path") else "",
            str(len(sequence)),
        ]
    )
    key = hashlib.blake2b(key_text.encode("utf-8"), digest_size=16).hexdigest()
    accession = row.get("accession") or normalize_accession(row.get("sequence_id", "")) or key
    out = cache / f"{accession}_{key}.fa"
    if not out.exists():
        write_fasta(out, [(accession, sequence)])
    return out


def _run_skani_pair(config: dict[str, Any], query: Path, reference: Path) -> tuple[float | None, bool]:
    cache = ensure_dir(Path(config["paths"]["cache_dir"]) / "skani" / "pairs")
    key = hashlib.blake2b(f"{query.resolve()}|{reference.resolve()}".encode("utf-8"), digest_size=16).hexdigest()
    out = cache / f"{key}.tsv"
    cached = out.exists()
    if not out.exists():
        cmd = [config["tools"].get("skani", "skani"), "dist", str(query), str(reference)]
        with open(out, "w", encoding="utf-8") as handle:
            subprocess.run(cmd, check=True, stdout=handle, stderr=subprocess.PIPE, text=True, env=tool_env(config))
    return _parse_skani_ani(out), cached


def _parse_skani_ani(path: Path) -> float | None:
    best: float | None = None
    with open(path, "r", encoding="utf-8") as handle:
        header: list[str] | None = None
        for line in handle:
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            first = parts[0].strip().lower() if parts else ""
            if first in {"ref_file", "query_file", "reference", "query"}:
                header = parts
                continue
            if header and "ANI" in header:
                try:
                    value = float(parts[header.index("ANI")])
                except (ValueError, IndexError):
                    value = None
                if value is not None and 0 <= value <= 100:
                    best = max(best or value, value)
                    continue
            for part in parts:
                try:
                    value = float(part)
                except ValueError:
                    continue
                if 0 <= value <= 100:
                    best = max(best or value, value)
                    break
    return best


def parse_truth_header(header: str) -> dict[str, str]:
    token = header[1:] if header.startswith(("@", ">")) else header
    parts = token.split("|")
    out = {"read_id": parts[0]}
    for part in parts[1:]:
        if "=" in part:
            key, value = part.split("=", 1)
            out[key] = value
    return out


def stripped_read_id(header: str) -> str:
    return parse_truth_header(header)["read_id"]


def minimap2_decision(mode: str, mapped: bool, mapq: int, threshold: int) -> int:
    passes = bool(mapped) and int(mapq) >= int(threshold)
    if mode == "positive":
        return int(passes)
    if mode == "negative":
        return int(not passes)
    raise ValueError(f"Unknown minimap2 mode: {mode}")


def merge_characterization_predictions(
    truth_rows: list[dict[str, Any]],
    paf_path: str | Path,
    mode: str,
    threshold: int,
    method: str = "minimap2",
) -> list[dict[str, Any]]:
    alignments = parse_paf_best(Path(paf_path))
    rows = []
    for truth in truth_rows:
        read_id = str(truth["read_id"])
        aln = alignments.get(read_id, {})
        mapped = bool(aln)
        mapq = int(aln.get("mapq", 0))
        rows.append(
            {
                "method": method,
                "mode": mode,
                "threshold": threshold,
                "read_id": read_id,
                "source_accession": truth.get("source_accession", truth.get("accession", "")),
                "source_class": truth.get("source_class", ""),
                "split": truth.get("split", ""),
                "ani_to_nearest_train": truth.get("ani_to_nearest_train", ""),
                "ani_bin": truth.get("ani_bin", ""),
                "mapped": int(mapped),
                "mapq": mapq,
                "decision": minimap2_decision(mode, mapped, mapq, threshold),
            }
        )
    return rows


def build_indexes(config: dict[str, Any]) -> dict[str, Path]:
    require_tools(config, ["minimap2"])
    index_cfg = config["indices"]
    minimap2 = config["tools"].get("minimap2", "minimap2")
    outputs: dict[str, Path] = {}
    for name, cfg in index_cfg.items():
        fasta = Path(cfg["fasta"])
        index = Path(cfg["index"])
        if not fasta.exists():
            raise RuntimeError(f"Missing FASTA for {name} index: {fasta}")
        ensure_dir(index.parent)
        start = time.perf_counter()
        subprocess.run([minimap2, "-x", config["minimap2"]["preset"], "-d", str(index), str(fasta)], check=True, env=tool_env(config))
        seconds = time.perf_counter() - start
        outputs[name] = index
        print(f"Built {name} index: {index} ({index.stat().st_size} bytes, {seconds:.2f}s)")
    return outputs


def write_index_fastas(config: dict[str, Any]) -> dict[str, Path]:
    split_path = Path(config["paths"]["metadata_dir"]) / "split_assignments.tsv"
    if not split_path.exists():
        raise RuntimeError(f"Missing split assignments: {split_path}")
    rows = read_tsv(split_path)
    viral_rows = [row for row in rows if row.get("source_class") == "target_viral" and row.get("split") == "train" and row.get("fasta_path")]
    negative_rows = [
        row
        for row in rows
        if row.get("source_class") in {"bacteria", "human", "plant_organelle", "fungi"}
        and row.get("split") in {"train", "human", "plant_chloroplast", "fungi"}
        and row.get("fasta_path")
    ]
    paths = {
        "viral_train": Path(config["indices"]["viral_train"]["fasta"]),
        "negative_train": Path(config["indices"]["negative_train"]["fasta"]),
    }
    _write_selected_fasta(paths["viral_train"], viral_rows)
    _write_selected_fasta(paths["negative_train"], negative_rows)
    return paths


def _write_selected_fasta(path: Path, rows: list[dict[str, str]]) -> None:
    by_path: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_path[row["fasta_path"]].append(row)

    def records() -> Iterable[tuple[str, str]]:
        for fasta_path, wanted_rows in by_path.items():
            wanted = {row["sequence_id"]: row for row in wanted_rows if row.get("sequence_id")}
            for record in iter_fasta(fasta_path):
                if wanted and record.record_id not in wanted:
                    continue
                accession = wanted.get(record.record_id, {}).get("accession") or normalize_accession(record.record_id)
                yield accession, record.sequence

    write_fasta(path, records())


def generate_characterization_reads(config: dict[str, Any], workers: int | None = None, splits: list[str] | None = None) -> dict[str, Path]:
    require_tools(config, ["badread"])
    metadata_dir = Path(config["paths"]["metadata_dir"])
    split_path = metadata_dir / "split_assignments.tsv"
    ani_path = metadata_dir / "ani_to_train.tsv"
    if not split_path.exists():
        raise RuntimeError(f"Missing split assignments: {split_path}")
    rows = read_tsv(split_path)
    ani_by_accession = {row["accession"]: row for row in read_tsv(ani_path)} if ani_path.exists() else {}
    out_dir = ensure_dir(Path(config["paths"]["work_dir"]) / "reads")
    outputs: dict[str, Path] = {}
    datasets = _dataset_rows(rows)
    if splits:
        wanted_splits = set(splits)
        special_splits = {"wastewater_mixture"}
        unknown = sorted(wanted_splits - set(datasets) - special_splits)
        if unknown:
            print(f"Requested splits have no rows with FASTA and will be skipped: {', '.join(unknown)}", flush=True)
        datasets = {name: split_rows for name, split_rows in datasets.items() if name in wanted_splits}
    datasets = {name: _apply_badread_row_limits(config, name, split_rows) for name, split_rows in datasets.items()}
    total_datasets = len(datasets)
    for dataset_idx, (split, split_rows) in enumerate(datasets.items(), start=1):
        if not split_rows:
            continue
        print(f"[reads {dataset_idx}/{total_datasets}] {split}: {len(split_rows)} genomes/accessions", flush=True)
        fasta_path = out_dir / f"{split}{PREFIX_FASTA_SUFFIX}"
        truth_path = out_dir / f"{split}{TRUTH_TSV_SUFFIX}"
        truth_rows = _simulate_split_with_badread(config, split, split_rows, ani_by_accession, fasta_path, truth_path, workers=workers)
        write_tsv(truth_path, truth_rows, TRUTH_COLUMNS)
        outputs[f"{split}_prefixes"] = fasta_path
        outputs[f"{split}_truth"] = truth_path
    if not splits or "wastewater_mixture" in set(splits):
        mix_outputs = _write_mixture(config, out_dir)
        outputs.update(mix_outputs)
    return outputs


def _dataset_rows(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    wanted = {
        "test_heldout_family",
        "test_heldout_genus",
        "test_heldout_species",
        "test_heldout_phylum",
        "train",
        "human",
        "plant_chloroplast",
        "fungi",
        "phages",
        "plant_viruses",
    }
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("split") in wanted and row.get("fasta_path"):
            grouped[row["split"]].append(row)
    return grouped


def _apply_badread_row_limits(config: dict[str, Any], split: str, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    cfg = config.get("badread", {}) or {}
    source_limits = (cfg.get("max_genomes_by_split_source_class", {}) or {}).get(split, {}) or {}
    if source_limits:
        selected: list[dict[str, str]] = []
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[row.get("source_class", "")].append(row)
        for source_class, limit in source_limits.items():
            group_rows = grouped.get(source_class, [])
            selected.extend(_deterministic_sample_rows(group_rows, int(limit), int(config["project"]["seed"]), f"{split}|{source_class}"))
        print(
            f"  row limit for {split}: {len(rows)} -> {len(selected)} "
            f"using source-class caps {dict(source_limits)}",
            flush=True,
        )
        return selected
    split_limits = cfg.get("max_genomes_by_split", {}) or {}
    if split in split_limits:
        limit = int(split_limits[split])
        selected = _deterministic_sample_rows(rows, limit, int(config["project"]["seed"]), split)
        print(f"  row limit for {split}: {len(rows)} -> {len(selected)}", flush=True)
        return selected
    return rows


def _deterministic_sample_rows(rows: list[dict[str, str]], limit: int, seed: int, salt: str) -> list[dict[str, str]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    rng_seed = int.from_bytes(hashlib.blake2b(f"{seed}|{salt}".encode("utf-8"), digest_size=8).digest(), "big")
    rng = random.Random(rng_seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    return sorted(shuffled[:limit], key=lambda row: (row.get("accession", ""), row.get("sequence_id", ""), row.get("species", "")))


def _simulate_split_with_badread(
    config: dict[str, Any],
    split: str,
    rows: list[dict[str, str]],
    ani_by_accession: dict[str, dict[str, str]],
    output_fasta: Path,
    truth_path: Path,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    seed = int(config["project"]["seed"])
    truth_rows: list[dict[str, Any]] = _load_existing_truth_rows(truth_path)
    completed_keys = {_row_resume_key(row) for row in truth_rows if _row_resume_key(row)}
    ensure_dir(output_fasta.parent)
    shard_dir = ensure_dir(output_fasta.parent / "shards" / split)
    total = len(rows)
    skipped = 0
    generated = 0
    missing_sequence = 0
    tasks: list[tuple[int, dict[str, str]]] = []
    for idx, row in enumerate(rows):
        accession = row.get("accession", "")
        label = accession or row.get("sequence_id") or row.get("species", f"row_{idx}")
        resume_key = _row_resume_key(row)
        if _truth_shard_path(shard_dir, row, idx).exists():
            skipped += 1
            continue
        if resume_key and resume_key in completed_keys:
            skipped += 1
            continue
        tasks.append((idx, row))
    worker_count = max(1, int(workers or config.get("badread", {}).get("workers", 1)))
    print(f"  resume: skipped_existing={skipped}; pending={len(tasks)}; workers={worker_count}", flush=True)
    progress = _progress_bar(tasks, desc=f"{split} genomes", unit="genome")
    if worker_count == 1:
        for idx, row in progress:
            result = _simulate_one_badread_row(config, split, row, idx, ani_by_accession, seed)
            if result["status"] == "missing_sequence":
                missing_sequence += 1
                _progress_write(progress, f"    no sequence/FASTA available for {result['label']}; skipping")
            else:
                _write_truth_shard(shard_dir, row, idx, result["rows"])
                generated += 1
                completed_keys.add(_row_resume_key(row))
            _set_progress_postfix(progress, generated=generated, skipped=skipped, missing=missing_sequence, prefixes=result.get("prefixes", 0))
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(_simulate_one_badread_row, config, split, row, idx, ani_by_accession, seed): (idx, row)
                for idx, row in tasks
            }
            for future in as_completed(futures):
                result = future.result()
                progress.update(1)
                if result["status"] == "missing_sequence":
                    missing_sequence += 1
                    _progress_write(progress, f"    no sequence/FASTA available for {result['label']}; skipping")
                else:
                    idx, row = futures[future]
                    _write_truth_shard(shard_dir, row, idx, result["rows"])
                    generated += 1
                    completed_keys.add(_row_resume_key(row))
                _set_progress_postfix(progress, generated=generated, skipped=skipped, missing=missing_sequence, prefixes=result.get("prefixes", 0))
    _close_progress(progress)
    truth_rows = _collect_split_truth_rows(truth_rows, shard_dir)
    _checkpoint_truth_outputs(truth_path, output_fasta, truth_rows)
    print(
        f"[reads done] {split}: total={total} generated={generated} skipped_existing={skipped} "
        f"missing_sequence={missing_sequence} prefixes={len(truth_rows)}",
        flush=True,
    )
    return truth_rows


def _simulate_one_badread_row(
    config: dict[str, Any],
    split: str,
    row: dict[str, str],
    idx: int,
    ani_by_accession: dict[str, dict[str, str]],
    seed: int,
) -> dict[str, Any]:
    prefix_length = int(config["badread"]["prefix_length"])
    max_prefixes = _max_prefixes_for_split(config, split)
    label = row.get("accession") or row.get("sequence_id") or row.get("species") or f"row_{idx}"
    sequence = _load_sequence_for_row(row)
    if not sequence:
        return {"status": "missing_sequence", "label": label, "rows": [], "prefixes": 0}
    tmp_parent = ensure_dir(Path(config["paths"]["cache_dir"]) / "badread_tmp")
    truth_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        ref = Path(tmp) / "reference.fa"
        write_fasta(ref, [(row["accession"] or row["sequence_id"] or f"record_{idx}", sequence)])
        log_path = _badread_log_path(config, split, row, idx)
        fastq = _run_badread(config, ref, seed + idx, log_path=log_path, split=split)
        for read_idx, read_seq in enumerate(_iter_fastq_sequences(fastq)):
            if len(read_seq) < prefix_length:
                continue
            read_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{split}|{row.get('accession')}|{idx}|{read_idx}"))
            prefix = read_seq[:prefix_length].upper()
            ani_row = ani_by_accession.get(row.get("accession", ""), {})
            truth_rows.append(
                {
                    "read_id": read_id,
                    "source_accession": row.get("accession", ""),
                    "source_class": row.get("source_class", ""),
                    "split": split,
                    "ani_to_nearest_train": ani_row.get("ani_to_nearest_train", ""),
                    "ani_bin": ani_row.get("ani_bin", ""),
                    "sequence": prefix,
                }
            )
            if max_prefixes and len(truth_rows) >= max_prefixes:
                break
    return {"status": "ok", "label": label, "rows": truth_rows, "prefixes": len(truth_rows)}


def _max_prefixes_for_split(config: dict[str, Any], split: str) -> int:
    cfg = config.get("badread", {}) or {}
    limits = cfg.get("max_prefixes_per_genome_by_split", {}) or {}
    if split in limits:
        return int(limits[split])
    return int(cfg.get("max_prefixes_per_genome", 0) or 0)


def _row_resume_key(row: dict[str, Any]) -> str:
    return str(row.get("source_accession") or row.get("accession") or row.get("sequence_id") or row.get("species") or "").strip()


def _progress_bar(items: list[dict[str, str]], desc: str, unit: str):
    try:
        from tqdm import tqdm

        return tqdm(items, desc=desc, unit=unit, dynamic_ncols=True)
    except ImportError:
        return _SimpleProgress(items, desc=desc, unit=unit)


def _set_progress_postfix(progress: Any, **values: Any) -> None:
    if hasattr(progress, "set_postfix"):
        progress.set_postfix(values)


def _progress_write(progress: Any, message: str) -> None:
    if hasattr(progress, "write"):
        progress.write(message)
    else:
        print(message, flush=True)


def _close_progress(progress: Any) -> None:
    if hasattr(progress, "close"):
        progress.close()


class _SimpleProgress:
    def __init__(self, items: list[dict[str, str]], desc: str, unit: str) -> None:
        self.items = items
        self.desc = desc
        self.unit = unit
        self.total = len(items)
        self.count = 0

    def __iter__(self):
        for idx, item in enumerate(self.items, start=1):
            self.count = idx
            pct = 100.0 * idx / max(self.total, 1)
            print(f"{self.desc}: {idx}/{self.total} {self.unit} ({pct:5.1f}%)", flush=True)
            yield item

    def update(self, n: int = 1) -> None:
        self.count += n
        pct = 100.0 * self.count / max(self.total, 1)
        print(f"{self.desc}: {self.count}/{self.total} {self.unit} ({pct:5.1f}%)", flush=True)

    def close(self) -> None:
        return None


def _load_existing_truth_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [row for row in read_tsv(path) if row.get("read_id") and row.get("sequence")]
    if rows:
        accessions = len({row.get("source_accession", "") for row in rows if row.get("source_accession")})
        print(f"  resuming from {path}: {len(rows)} prefixes across {accessions} accessions", flush=True)
    return rows


def _write_truth_fasta(path: Path, truth_rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    ensure_dir(path.parent)
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in truth_rows:
            read_id = row.get("read_id", "")
            sequence = row.get("sequence", "")
            if read_id and sequence:
                handle.write(f">{read_id}\n{sequence}\n")
    tmp.replace(path)


def _checkpoint_truth_outputs(truth_path: Path, fasta_path: Path, truth_rows: list[dict[str, Any]]) -> None:
    write_tsv(truth_path, truth_rows, TRUTH_COLUMNS)
    _write_truth_fasta(fasta_path, truth_rows)


def _truth_shard_path(shard_dir: Path, row: dict[str, str], idx: int) -> Path:
    return shard_dir / f"{idx:06d}_{_safe_row_label(row, idx)}.truth.tsv"


def _fasta_shard_path(shard_dir: Path, row: dict[str, str], idx: int) -> Path:
    return shard_dir / f"{idx:06d}_{_safe_row_label(row, idx)}.prefixes.fasta"


def _safe_row_label(row: dict[str, str], idx: int) -> str:
    label = row.get("accession") or row.get("sequence_id") or row.get("species") or f"row_{idx}"
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in label)


def _write_truth_shard(shard_dir: Path, row: dict[str, str], idx: int, truth_rows: list[dict[str, Any]]) -> None:
    truth_path = _truth_shard_path(shard_dir, row, idx)
    fasta_path = _fasta_shard_path(shard_dir, row, idx)
    write_tsv(truth_path, truth_rows, TRUTH_COLUMNS)
    _write_truth_fasta(fasta_path, truth_rows)


def _collect_split_truth_rows(existing_rows: list[dict[str, Any]], shard_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = list(existing_rows)
    seen = {row.get("read_id", "") for row in rows if row.get("read_id")}
    for path in sorted(shard_dir.glob("*.truth.tsv")):
        for row in read_tsv(path):
            read_id = row.get("read_id", "")
            if read_id and read_id not in seen:
                rows.append(row)
                seen.add(read_id)
    return rows


def _badread_log_path(config: dict[str, Any], split: str, row: dict[str, str], idx: int) -> Path:
    log_dir = ensure_dir(Path(config["paths"]["work_dir"]) / "logs" / "badread" / split)
    label = row.get("accession") or row.get("sequence_id") or row.get("species") or f"row_{idx}"
    safe_label = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in label)
    return log_dir / f"{idx:06d}_{safe_label}.log"


def _load_sequence_for_row(row: dict[str, str]) -> str:
    fasta_path = row.get("fasta_path", "")
    if not fasta_path or not Path(fasta_path).exists():
        return ""
    wanted = row.get("sequence_id", "")
    for record in iter_fasta(fasta_path):
        if not wanted or record.record_id == wanted:
            return record.sequence
    return ""


def _run_badread(config: dict[str, Any], reference: Path, seed: int, log_path: Path | None = None, split: str = "") -> Path:
    out = reference.parent / "reads.fastq"
    cfg = config["badread"]
    coverage_by_split = cfg.get("coverage_by_split", {}) or {}
    coverage = coverage_by_split.get(split, cfg.get("coverage", 30))
    quantity = f"{coverage}x"
    cmd = [
        config["tools"].get("badread", "badread"),
        "simulate",
        "--reference",
        str(reference),
        "--quantity",
        quantity,
        "--length",
        f"{cfg['length_mean']},{cfg['length_stdev']}",
        "--identity",
        f"{cfg['identity_mean']},{cfg['identity_max']},{cfg['identity_stdev']}",
        "--seed",
        str(seed),
    ]
    if cfg.get("error_model"):
        cmd.extend(["--error_model", str(cfg["error_model"])])
    stderr_target = subprocess.PIPE
    stderr_handle = None
    if log_path is not None:
        ensure_dir(log_path.parent)
        stderr_handle = open(log_path, "w", encoding="utf-8")
        stderr_target = stderr_handle
    try:
        with open(out, "w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, stdout=handle, stderr=stderr_target, text=True, env=tool_env(config))
        if proc.returncode != 0:
            message = ""
            if proc.stderr:
                message = " ".join(proc.stderr.strip().split())
            elif log_path is not None:
                message = f"see {log_path}"
            raise RuntimeError(f"badread failed for {reference}: {message}")
    finally:
        if stderr_handle is not None:
            stderr_handle.close()
    return out


def _iter_fastq_sequences(path: Path) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            seq = handle.readline().strip()
            handle.readline()
            handle.readline()
            if seq:
                yield seq


def _write_mixture(config: dict[str, Any], read_dir: Path) -> dict[str, Path]:
    proportions = config["mixture"]["proportions"]
    total_reads = int(config["mixture"]["total_reads"])
    mapping = {
        "viral_test_heldout_family": ("test_heldout_family", "target_viral"),
        "viral_test_heldout_genus": ("test_heldout_genus", "target_viral"),
        "viral_test_heldout_species": ("test_heldout_species", "target_viral"),
        "viral_train_indist": ("train", "target_viral"),
        "bacteria_test_heldout_phylum": ("test_heldout_phylum", "bacteria"),
        "bacteria_train_indist": ("train", "bacteria"),
        "human": ("human", "human"),
        "plant_chloroplast": ("plant_chloroplast", "plant_organelle"),
        "fungi": ("fungi", "fungi"),
        "phages": ("phages", "phage"),
        "plant_viruses": ("plant_viruses", "plant_virus"),
    }
    rng = random.Random(int(config["project"]["seed"]))
    mix_fasta = read_dir / f"wastewater_mixture{PREFIX_FASTA_SUFFIX}"
    mix_truth = read_dir / f"wastewater_mixture{TRUTH_TSV_SUFFIX}"
    out_truth: list[dict[str, Any]] = []
    with open(mix_fasta, "w", encoding="utf-8") as fasta_handle:
        for category, proportion in proportions.items():
            source_split, source_class = mapping[category]
            truth_path = read_dir / f"{source_split}{TRUTH_TSV_SUFFIX}"
            if not truth_path.exists():
                continue
            rows = [row for row in read_tsv(truth_path) if row.get("source_class") == source_class]
            if not rows:
                print(f"Mixture category {category} has no available reads from {source_split}/{source_class}; skipping", flush=True)
                continue
            n = int(round(total_reads * float(proportion)))
            for pick in (rng.choice(rows) for _ in range(n)):
                read_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"mixture|{category}|{pick['read_id']}|{len(out_truth)}"))
                fasta_handle.write(f">{read_id}\n{pick['sequence']}\n")
                out_truth.append({**pick, "read_id": read_id, "split": category})
    write_tsv(mix_truth, out_truth, TRUTH_COLUMNS)
    return {"wastewater_mixture_prefixes": mix_fasta, "wastewater_mixture_truth": mix_truth}


def run_mapping_for_mode(config: dict[str, Any], query_fasta: Path, mode: str, output_paf: Path) -> None:
    require_tools(config, ["minimap2"])
    index = Path(config["indices"]["viral_train" if mode == "positive" else "negative_train"]["index"])
    if not index.exists():
        raise RuntimeError(f"Missing minimap2 index for {mode} mode: {index}")
    ensure_dir(output_paf.parent)
    with open(output_paf, "w", encoding="utf-8") as handle:
        subprocess.run(
            [config["tools"].get("minimap2", "minimap2"), "-x", config["minimap2"]["preset"], "-t", "1", str(index), str(query_fasta)],
            check=True,
            stdout=handle,
            env=tool_env(config),
        )


def run_minimap2_characterization(config: dict[str, Any]) -> dict[str, Path]:
    require_tools(config, ["minimap2"])
    read_dir = Path(config["paths"]["work_dir"]) / "reads"
    results_dir = ensure_dir(Path(config["paths"]["results_dir"]) / "predictions")
    paf_dir = ensure_dir(Path(config["paths"]["results_dir"]) / "paf")
    ani_by_accession = _load_ani_by_accession(config)
    outputs: dict[str, Path] = {}
    datasets = sorted(path.name[: -len(PREFIX_FASTA_SUFFIX)] for path in read_dir.glob(f"*{PREFIX_FASTA_SUFFIX}"))
    if not datasets:
        raise RuntimeError(f"No prefix FASTA files found under {read_dir}")
    for dataset in datasets:
        query_fasta = read_dir / f"{dataset}{PREFIX_FASTA_SUFFIX}"
        truth_path = read_dir / f"{dataset}{TRUTH_TSV_SUFFIX}"
        if not truth_path.exists():
            raise RuntimeError(f"Missing truth sidecar for {dataset}: {truth_path}")
        truth_rows = _refresh_truth_ani(read_tsv(truth_path), ani_by_accession)
        for mode in config["minimap2"]["modes"]:
            paf_path = paf_dir / f"{mode}_{dataset}.paf"
            run_mapping_for_mode(config, query_fasta, mode, paf_path)
            for threshold in config["minimap2"]["mapq_thresholds"]:
                prediction_rows = merge_characterization_predictions(truth_rows, paf_path, mode, int(threshold))
                out = results_dir / f"{mode}_mapq{threshold}_{dataset}.tsv"
                write_tsv(out, prediction_rows, PREDICTION_COLUMNS)
                outputs[f"{mode}_mapq{threshold}_{dataset}"] = out
    return outputs


def _load_ani_by_accession(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    ani_path = Path(config["paths"]["metadata_dir"]) / "ani_to_train.tsv"
    if not ani_path.exists():
        return {}
    return {row.get("accession", ""): row for row in read_tsv(ani_path) if row.get("accession")}


def _refresh_truth_ani(truth_rows: list[dict[str, str]], ani_by_accession: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    if not ani_by_accession:
        return truth_rows
    refreshed = []
    updated = 0
    for row in truth_rows:
        new_row = dict(row)
        ani_row = ani_by_accession.get(row.get("source_accession", ""))
        if ani_row:
            new_row["ani_to_nearest_train"] = ani_row.get("ani_to_nearest_train", "")
            new_row["ani_bin"] = ani_row.get("ani_bin", "")
            updated += 1
        refreshed.append(new_row)
    if updated:
        print(f"  refreshed ANI for {updated}/{len(truth_rows)} truth rows from current ani_to_train.tsv", flush=True)
    return refreshed


def evaluate_characterization(config: dict[str, Any], plot: bool = False) -> dict[str, Path]:
    prediction_dir = Path(config["paths"]["results_dir"]) / "predictions"
    if not prediction_dir.exists():
        raise RuntimeError(f"Missing prediction directory: {prediction_dir}")
    prediction_files = sorted(prediction_dir.glob("*.tsv"))
    if not prediction_files:
        raise RuntimeError(f"No prediction TSVs found under {prediction_dir}")
    rows = []
    for path in prediction_files:
        rows.extend(read_tsv(path))
    results = ensure_dir(config["paths"]["results_dir"])
    outputs = {
        "viral_novelty": results / "minimap2_viral_novelty.tsv",
        "viral_taxon_novelty": results / "minimap2_viral_taxon_novelty.tsv",
        "viral_split_controls": results / "minimap2_viral_split_controls.tsv",
        "bacteria_rejection": results / "minimap2_bacteria_rejection.tsv",
        "enrichment": results / "minimap2_enrichment.tsv",
    }
    viral_rows = _novelty_rows(rows, config)
    viral_taxon_rows = _viral_taxon_novelty_rows(rows, config)
    viral_split_rows = _viral_split_control_rows(rows, config)
    bacterial_rows = _bacterial_rejection_rows(rows, config)
    enrichment_rows = _enrichment_rows(rows)
    write_tsv(outputs["viral_novelty"], viral_rows, ["method", "mode", "threshold", "ani_bin", "n", "recall", "ci_low", "ci_high", "low_n"])
    write_tsv(
        outputs["viral_taxon_novelty"],
        viral_taxon_rows,
        ["method", "mode", "threshold", "split", "taxon_level", "taxon_name", "n_accessions", "n_reads", "mean_ani", "recall"],
    )
    write_tsv(outputs["viral_split_controls"], viral_split_rows, ["method", "mode", "threshold", "split", "control_class", "n", "recall", "ci_low", "ci_high", "low_n"])
    write_tsv(outputs["bacteria_rejection"], bacterial_rows, ["method", "mode", "threshold", "ani_bin", "n", "rejection_rate", "ci_low", "ci_high", "low_n"])
    write_tsv(outputs["enrichment"], enrichment_rows, ["method", "mode", "threshold", "viral_category", "viral_kept", "total_kept", "viral_input", "total_input", "aef", "precision", "recall"])
    outputs.update(_failure_mode_outputs(config, rows))
    outputs.update(_latency_output(config, rows))
    if plot:
        outputs.update(_plot_characterization(config, outputs, rows))
    return outputs


def _novelty_rows(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, Any]]:
    viral = [row for row in rows if row.get("source_class") in {"target_viral", "phage", "plant_virus"} and row.get("split", "").startswith("test_")]
    out = []
    for key, group in _group_rows(viral, ["method", "mode", "threshold", "ani_bin"]).items():
        decisions = [int(row["decision"]) for row in group]
        mean, lo, hi = _bootstrap_mean(decisions, config)
        out.append(_metric_row(key, ["method", "mode", "threshold", "ani_bin"], len(group), "recall", mean, lo, hi, config))
    return out


def _viral_taxon_novelty_rows(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, Any]]:
    taxonomy = _taxonomy_by_accession(config)
    wanted_splits = {"test_heldout_species", "test_heldout_genus", "test_heldout_family"}
    viral = [row for row in rows if row.get("source_class") == "target_viral" and row.get("split") in wanted_splits]
    expanded = []
    for row in viral:
        taxon_level, taxon_name = _removed_taxon_for_row(row, taxonomy)
        updated = dict(row)
        updated["taxon_level"] = taxon_level
        updated["taxon_name"] = taxon_name
        expanded.append(updated)
    out = []
    for key, group in _group_rows(expanded, ["method", "mode", "threshold", "split", "taxon_level", "taxon_name"]).items():
        anis = []
        for row in group:
            try:
                anis.append(float(row.get("ani_to_nearest_train", "")))
            except ValueError:
                continue
        decisions = [int(row.get("decision", 0)) for row in group]
        out.append(
            {
                "method": key[0],
                "mode": key[1],
                "threshold": key[2],
                "split": key[3],
                "taxon_level": key[4],
                "taxon_name": key[5],
                "n_accessions": len({row.get("source_accession", "") for row in group if row.get("source_accession")}),
                "n_reads": len(group),
                "mean_ani": f"{sum(anis) / len(anis):.4f}" if anis else "",
                "recall": f"{sum(decisions) / len(decisions):.6f}" if decisions else "0.000000",
            }
        )
    return sorted(out, key=lambda row: (row["split"], row["taxon_name"], row["mode"], int(float(row["threshold"]))))


def _taxonomy_by_accession(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    split_path = Path(config["paths"]["metadata_dir"]) / "split_assignments.tsv"
    if not split_path.exists():
        return {}
    return {row.get("accession", ""): row for row in read_tsv(split_path) if row.get("accession")}


def _removed_taxon_for_row(row: dict[str, str], taxonomy: dict[str, dict[str, str]]) -> tuple[str, str]:
    split = row.get("split", "")
    tax_row = taxonomy.get(row.get("source_accession", ""), {})
    if split == "test_heldout_species":
        return "species", tax_row.get("species") or row.get("source_accession", "unknown")
    if split == "test_heldout_genus":
        return "genus", tax_row.get("genus") or row.get("source_accession", "unknown")
    if split == "test_heldout_family":
        return "family", tax_row.get("family") or row.get("source_accession", "unknown")
    return "unknown", row.get("source_accession", "unknown")


def _bacterial_rejection_rows(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, Any]]:
    bacteria = [row for row in rows if row.get("source_class") == "bacteria" and row.get("split") == "test_heldout_phylum"]
    out = []
    for key, group in _group_rows(bacteria, ["method", "mode", "threshold", "ani_bin"]).items():
        rejections = [1 - int(row["decision"]) for row in group]
        mean, lo, hi = _bootstrap_mean(rejections, config)
        out.append(_metric_row(key, ["method", "mode", "threshold", "ani_bin"], len(group), "rejection_rate", mean, lo, hi, config))
    return out


def _viral_split_control_rows(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, Any]]:
    wanted_splits = {"train", "test_heldout_species", "test_heldout_genus", "test_heldout_family"}
    viral = [row for row in rows if row.get("source_class") == "target_viral" and row.get("split") in wanted_splits]
    out = []
    for key, group in _group_rows(viral, ["method", "mode", "threshold", "split"]).items():
        decisions = [int(row["decision"]) for row in group]
        mean, lo, hi = _bootstrap_mean(decisions, config)
        row = _metric_row(key, ["method", "mode", "threshold", "split"], len(group), "recall", mean, lo, hi, config)
        row["control_class"] = _split_control_class(row["split"])
        out.append(row)
    return out


def _split_control_class(split: str) -> str:
    if split == "train":
        return "in_index_train_control"
    if split == "test_heldout_species":
        return "removed_species"
    if split == "test_heldout_genus":
        return "removed_genus"
    if split == "test_heldout_family":
        return "removed_family"
    return "other"


def _metric_row(
    key: tuple[str, ...],
    fields: list[str],
    n: int,
    value_name: str,
    mean: float,
    lo: float,
    hi: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    row = {field: key[idx] for idx, field in enumerate(fields)}
    row.update(
        {
            "n": n,
            value_name: f"{mean:.6f}",
            "ci_low": f"{lo:.6f}",
            "ci_high": f"{hi:.6f}",
            "low_n": int(n < int(config["evaluation"]["low_n_threshold"])),
        }
    )
    return row


def _enrichment_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    mixture = [row for row in rows if row.get("split", "").startswith("viral_") or row.get("split", "") in {"human", "fungi", "phages", "plant_viruses", "plant_chloroplast", "bacteria_train_indist", "bacteria_test_heldout_phylum"}]
    out = []
    for key, group in _group_rows(mixture, ["method", "mode", "threshold"]).items():
        total_input = len(group)
        total_kept = sum(int(row["decision"]) for row in group)
        for category in sorted({row.get("split", "") for row in group if row.get("split", "").startswith("viral_")}):
            cat_rows = [row for row in group if row.get("split") == category]
            viral_input = len(cat_rows)
            viral_kept = sum(int(row["decision"]) for row in cat_rows)
            input_fraction = viral_input / total_input if total_input else 0.0
            kept_fraction = viral_kept / total_kept if total_kept else 0.0
            aef = kept_fraction / input_fraction if input_fraction else 0.0
            row = {field: key[idx] for idx, field in enumerate(["method", "mode", "threshold"])}
            row.update(
                {
                    "viral_category": category,
                    "viral_kept": viral_kept,
                    "total_kept": total_kept,
                    "viral_input": viral_input,
                    "total_input": total_input,
                    "aef": f"{aef:.6f}",
                    "precision": f"{kept_fraction:.6f}",
                    "recall": f"{viral_kept / viral_input if viral_input else 0.0:.6f}",
                }
            )
            out.append(row)
    return out


def _failure_mode_outputs(config: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Path]:
    results = ensure_dir(Path(config["paths"]["results_dir"]) / "failure_modes")
    default = config["evaluation"]["default_failure_mode"]
    mode = str(default["mode"])
    threshold = str(default["mapq"])
    selected = [row for row in rows if row.get("mode") == mode and str(row.get("threshold")) == threshold]
    fp = [
        row
        for row in selected
        if row.get("source_class") == "bacteria" and int(row.get("decision", 0)) == 1
    ]
    fp_counts = Counter(row.get("source_accession", "") for row in fp)
    fp_rows = [{"taxon": taxon, "false_positive_reads": count} for taxon, count in fp_counts.most_common(20)]
    fp_path = results / "fp_by_taxon.tsv"
    write_tsv(fp_path, fp_rows, ["taxon", "false_positive_reads"])

    viral = [row for row in selected if row.get("source_class") in {"target_viral", "phage", "plant_virus"}]
    fn_rows = []
    for key, group in _group_rows(viral, ["source_accession", "ani_bin"]).items():
        recall = sum(int(row.get("decision", 0)) for row in group) / len(group) if group else 0.0
        fn_rows.append({"viral_family": key[0], "ani_bin": key[1], "n": len(group), "recall": f"{recall:.6f}"})
    fn_path = results / "fn_by_family.tsv"
    write_tsv(fn_path, fn_rows, ["viral_family", "ani_bin", "n", "recall"])
    return {"fp_by_taxon": fp_path, "fn_by_family": fn_path}


def _latency_output(config: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Path]:
    path = ensure_dir(Path(config["paths"]["results_dir"]) / "latency") / "minimap2_latency.txt"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Latency measurement requires running scripts/21 on a timed 10K-read FASTA/FASTQ.\n")
        handle.write(f"prediction_rows_available\t{len(rows)}\n")
    return {"latency": path}


def _plot_characterization(config: dict[str, Any], outputs: dict[str, Path], prediction_rows: list[dict[str, str]]) -> dict[str, Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping characterization plots.")
        return {}
    fig_dir = ensure_dir(Path(config["paths"]["results_dir"]) / "figures")
    viral_path = fig_dir / "fig1_viral_novelty.png"
    viral_scatter_path = fig_dir / "fig1b_viral_novelty_recall_scatter.png"
    viral_taxon_facets_path = fig_dir / "fig1c_viral_genus_family_facets.png"
    rejection_path = fig_dir / "fig2_bacteria_rejection.png"
    controls_path = fig_dir / "fig3_viral_index_removal_controls.png"
    _viral_taxon_name_spectrum_plot(config, outputs["viral_taxon_novelty"], viral_path, plt)
    _viral_taxon_novelty_plot(config, outputs["viral_taxon_novelty"], viral_scatter_path, plt)
    _viral_genus_family_facet_plot(config, outputs["viral_taxon_novelty"], viral_taxon_facets_path, plt)
    _continuous_ani_plot(
        _continuous_bacterial_rows(prediction_rows),
        rejection_path,
        "rejection_rate",
        "Bacterial rejection vs ANI to nearest bacterial training reference",
        plt,
        facets=[("test_heldout_phylum", "phylum removed")],
    )
    _viral_control_plot(outputs["viral_split_controls"], controls_path, plt)
    return {
        "fig1_viral_novelty": viral_path,
        "fig1b_viral_novelty_recall_scatter": viral_scatter_path,
        "fig1c_viral_genus_family_facets": viral_taxon_facets_path,
        "fig2_bacteria_rejection": rejection_path,
        "fig3_viral_index_removal_controls": controls_path,
    }


def _continuous_viral_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    viral = [
        row
        for row in rows
        if row.get("source_class") in {"target_viral", "phage", "plant_virus"}
        and row.get("split", "").startswith("test_")
    ]
    out = []
    for key, group in _group_rows(viral, ["method", "mode", "threshold", "split", "source_accession"]).items():
        ani = _group_ani(group)
        if ani is None:
            continue
        decisions = [int(row.get("decision", 0)) for row in group]
        out.append(
            {
                "method": key[0],
                "mode": key[1],
                "threshold": key[2],
                "split": key[3],
                "source_accession": key[4],
                "ani": ani,
                "n": len(group),
                "recall": sum(decisions) / len(decisions) if decisions else 0.0,
            }
        )
    return out


def _continuous_bacterial_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    bacteria = [row for row in rows if row.get("source_class") == "bacteria" and row.get("split") == "test_heldout_phylum"]
    out = []
    for key, group in _group_rows(bacteria, ["method", "mode", "threshold", "split", "source_accession"]).items():
        ani = _group_ani(group)
        if ani is None:
            continue
        rejections = [1 - int(row.get("decision", 0)) for row in group]
        out.append(
            {
                "method": key[0],
                "mode": key[1],
                "threshold": key[2],
                "split": key[3],
                "source_accession": key[4],
                "ani": ani,
                "n": len(group),
                "rejection_rate": sum(rejections) / len(rejections) if rejections else 0.0,
            }
        )
    return out


def _group_ani(group: list[dict[str, str]]) -> float | None:
    values = []
    for row in group:
        raw = row.get("ani_to_nearest_train", "")
        if raw in {"", "NA", "nan", "None"}:
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    if not values:
        return None
    return sum(values) / len(values)


def _continuous_ani_plot(
    rows: list[dict[str, Any]],
    output: Path,
    value_col: str,
    title: str,
    plt: Any,
    facets: list[tuple[str, str]] | None = None,
) -> None:
    modes = ["positive", "negative"]
    facets = facets or [("", "all")]
    nrows = len(modes)
    ncols = len(facets)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.0 * nrows), sharex=True, sharey=True, squeeze=False)
    any_rows = False
    thresholds = sorted({str(row["threshold"]) for row in rows}, key=lambda x: int(float(x)) if x else -1)
    colors = plt.cm.viridis([idx / max(len(thresholds) - 1, 1) for idx in range(len(thresholds))])
    color_by_threshold = dict(zip(thresholds, colors))
    for row_idx, mode in enumerate(modes):
        for col_idx, (split, split_label) in enumerate(facets):
            ax = axes[row_idx][col_idx]
            mode_rows = [row for row in rows if row.get("mode") == mode and (not split or row.get("split") == split)]
            ax.set_title(f"{split_label}\n{mode} mode")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(True, alpha=0.25)
            if row_idx == nrows - 1:
                ax.set_xlabel("ANI to nearest training reference (%)")
            if col_idx == 0:
                ax.set_ylabel(value_col.replace("_", " "))
            if not mode_rows:
                ax.text(0.5, 0.5, "No rows with ANI", transform=ax.transAxes, ha="center", va="center")
                continue
            any_rows = True
            for threshold in thresholds:
                group = sorted([row for row in mode_rows if str(row.get("threshold")) == threshold], key=lambda row: row["ani"])
                if not group:
                    continue
                x = [float(row["ani"]) for row in group]
                y = [float(row[value_col]) for row in group]
                sizes = [max(16, min(110, math.sqrt(float(row.get("n", 1))) * 4)) for row in group]
                color = color_by_threshold[threshold]
                ax.scatter(x, y, s=sizes, alpha=0.42, color=color, edgecolor="none")
                if len(group) > 1:
                    ax.plot(x, y, alpha=0.72, linewidth=1.1, color=color, label=f"mapq {threshold}")
                else:
                    ax.scatter([], [], color=color, label=f"mapq {threshold}")
    handles, labels = _collect_legend_handles(axes)
    if handles:
        fig.legend(handles, labels, loc="center right", fontsize=8, title="threshold", title_fontsize=9)
    fig.suptitle(title)
    if not any_rows:
        fig.text(0.5, 0.02, "No numeric ANI values were available. Re-run ANI computation before interpreting this figure.", ha="center")
    fig.tight_layout(rect=(0, 0, 0.9, 0.95))
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _viral_taxon_novelty_plot(config: dict[str, Any], tsv: Path, output: Path, plt: Any) -> None:
    rows = read_tsv(tsv)
    default_threshold = str(config.get("evaluation", {}).get("default_failure_mode", {}).get("mapq", 20))
    available_thresholds = sorted({str(row.get("threshold", "")) for row in rows}, key=lambda x: int(float(x)) if x else -1)
    threshold = default_threshold if default_threshold in available_thresholds else (available_thresholds[0] if available_thresholds else "")
    split_facets = [
        ("test_heldout_species", "species removed", "species"),
        ("test_heldout_genus", "genus removed", "genus"),
        ("test_heldout_family", "family removed", "family"),
    ]
    modes = ["positive", "negative"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey=True, squeeze=False)
    cmap = plt.cm.get_cmap("coolwarm")
    any_rows = False
    for row_idx, mode in enumerate(modes):
        for col_idx, (split, split_label, taxon_level) in enumerate(split_facets):
            ax = axes[row_idx][col_idx]
            facet_rows = [
                row
                for row in rows
                if row.get("mode") == mode
                and row.get("split") == split
                and row.get("taxon_level") == taxon_level
                and str(row.get("threshold")) == threshold
                and row.get("mean_ani")
            ]
            ax.set_title(f"{split_label}\n{mode} mode, mapq {threshold}")
            ax.set_xlim(58, 101)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(True, alpha=0.25)
            ax.axvline(60, color="0.35", linestyle="--", linewidth=0.9, alpha=0.7)
            if row_idx == len(modes) - 1:
                ax.set_xlabel("Mean ANI to nearest training reference (%)")
            if col_idx == 0:
                ax.set_ylabel("viral recall")
            if not facet_rows:
                ax.text(0.5, 0.5, "No taxon rows", transform=ax.transAxes, ha="center", va="center")
                continue
            any_rows = True
            x = [float(row["mean_ani"]) for row in facet_rows]
            y = [float(row["recall"]) for row in facet_rows]
            sizes = [max(24, min(180, math.sqrt(float(row.get("n_reads", 1))) * 2.2)) for row in facet_rows]
            scatter = ax.scatter(x, y, s=sizes, c=y, cmap=cmap, vmin=0, vmax=1, alpha=0.78, edgecolor="black", linewidth=0.25)
            _annotate_low_ani_taxa(ax, facet_rows)
    if any_rows:
        cbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), shrink=0.82, pad=0.01)
        cbar.set_label("viral recall")
    fig.suptitle("Viral novelty by removed taxon name and ANI")
    if not any_rows:
        fig.text(0.5, 0.02, "No viral taxon novelty rows were available. Re-run scripts/21 and scripts/22.", ha="center")
    fig.subplots_adjust(left=0.06, right=0.91, bottom=0.08, top=0.88, wspace=0.28, hspace=0.36)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _viral_taxon_name_spectrum_plot(config: dict[str, Any], tsv: Path, output: Path, plt: Any) -> None:
    rows = read_tsv(tsv)
    default_threshold = str(config.get("evaluation", {}).get("default_failure_mode", {}).get("mapq", 20))
    available_thresholds = sorted({str(row.get("threshold", "")) for row in rows}, key=lambda x: int(float(x)) if x else -1)
    threshold = default_threshold if default_threshold in available_thresholds else (available_thresholds[0] if available_thresholds else "")
    levels = [
        ("species", "Species removed"),
        ("genus", "Genus removed"),
        ("family", "Family removed"),
    ]
    level_rows = {
        level: [
            row
            for row in rows
            if row.get("taxon_level") == level
            and str(row.get("threshold")) == threshold
            and row.get("mean_ani")
            and row.get("taxon_name")
        ]
        for level, _ in levels
    }
    max_taxa = max((len({row["taxon_name"] for row in level_rows[level]}) for level, _ in levels), default=1)
    height = max(7.5, min(36.0, 1.8 + 0.24 * max_taxa))
    fig, axes = plt.subplots(1, 3, figsize=(20, height), sharex=True, squeeze=False)
    axes_list = axes[0]
    cmap = plt.cm.get_cmap("coolwarm")
    mode_markers = {"positive": "o", "negative": "s"}
    mode_offsets = {"positive": -0.16, "negative": 0.16}
    any_rows = False
    for ax, (level, title) in zip(axes_list, levels):
        grouped = _best_taxon_rows_for_level(level_rows[level])
        taxon_names = sorted(
            grouped,
            key=lambda name: (
                _taxon_sort_ani(grouped[name]),
                name.lower(),
            ),
        )
        y_by_taxon = {name: idx for idx, name in enumerate(taxon_names)}
        ax.set_title(f"{title}\nmapq {threshold}")
        ax.set_xlim(58, 101)
        ax.axvline(60, color="0.35", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlabel("Mean ANI to nearest training reference (%)")
        if not taxon_names:
            ax.text(0.5, 0.5, "No taxon rows", transform=ax.transAxes, ha="center", va="center")
            continue
        any_rows = True
        ax.set_ylim(-0.7, len(taxon_names) - 0.3)
        ax.set_yticks(range(len(taxon_names)))
        ax.set_yticklabels([_short_taxon_label(name, max_len=42) for name in taxon_names], fontsize=_taxon_label_fontsize(len(taxon_names)))
        for mode, marker in mode_markers.items():
            mode_rows = [row for name in taxon_names for row in grouped[name] if row.get("mode") == mode]
            if not mode_rows:
                continue
            x = [float(row["mean_ani"]) for row in mode_rows]
            y = [y_by_taxon[row["taxon_name"]] + mode_offsets[mode] for row in mode_rows]
            recalls = [float(row["recall"]) for row in mode_rows]
            sizes = [max(18, min(130, math.sqrt(float(row.get("n_reads", 1))) * 2.0)) for row in mode_rows]
            ax.scatter(
                x,
                y,
                s=sizes,
                c=recalls,
                cmap=cmap,
                vmin=0,
                vmax=1,
                marker=marker,
                alpha=0.82,
                edgecolor="black",
                linewidth=0.25,
                label=mode,
            )
        ax.invert_yaxis()
    handles, labels = axes_list[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", title="mode", fontsize=8, title_fontsize=9)
    if any_rows:
        scalar = plt.cm.ScalarMappable(cmap=cmap)
        scalar.set_clim(0, 1)
        cbar = fig.colorbar(scalar, ax=axes_list.tolist(), shrink=0.82, pad=0.01)
        cbar.set_label("viral recall")
    fig.suptitle("Viral novelty ANI spectrum by removed taxon name", y=0.995)
    if not any_rows:
        fig.text(0.5, 0.02, "No viral taxon novelty rows were available. Re-run scripts/21 and scripts/22.", ha="center")
    fig.subplots_adjust(left=0.18, right=0.91, bottom=0.06, top=0.94, wspace=0.48)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _viral_genus_family_facet_plot(config: dict[str, Any], tsv: Path, output: Path, plt: Any) -> None:
    rows = read_tsv(tsv)
    default_threshold = str(config.get("evaluation", {}).get("default_failure_mode", {}).get("mapq", 20))
    available_thresholds = sorted({str(row.get("threshold", "")) for row in rows}, key=lambda x: int(float(x)) if x else -1)
    threshold = default_threshold if default_threshold in available_thresholds else (available_thresholds[0] if available_thresholds else "")
    wanted = [
        ("genus", "Genus removed"),
        ("family", "Family removed"),
    ]
    filtered = [
        row
        for row in rows
        if row.get("taxon_level") in {"genus", "family"}
        and str(row.get("threshold")) == threshold
        and row.get("mean_ani")
        and row.get("taxon_name")
    ]
    taxa_by_level: dict[str, list[str]] = {}
    for level, _ in wanted:
        taxa_by_level[level] = sorted({row["taxon_name"] for row in filtered if row.get("taxon_level") == level}, key=str.lower)
    ncols = max(max((len(taxa_by_level[level]) for level, _ in wanted), default=1), 1)
    fig_width = max(12, min(34, 3.1 * ncols))
    fig, axes = plt.subplots(2, ncols, figsize=(fig_width, 7.8), sharex=True, sharey=True, squeeze=False)
    mode_markers = {"positive": "o", "negative": "s"}
    mode_colors = {"positive": "#2468a2", "negative": "#c44e52"}
    for row_idx, (level, row_title) in enumerate(wanted):
        taxa = taxa_by_level[level]
        for col_idx in range(ncols):
            ax = axes[row_idx][col_idx]
            if col_idx >= len(taxa):
                ax.axis("off")
                continue
            taxon = taxa[col_idx]
            facet_rows = [
                row
                for row in filtered
                if row.get("taxon_level") == level and row.get("taxon_name") == taxon
            ]
            ax.set_title(_short_taxon_label(taxon, max_len=34), fontsize=8)
            ax.set_xlim(58, 101)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(True, alpha=0.25)
            ax.axvline(60, color="0.35", linestyle="--", linewidth=0.8, alpha=0.65)
            if col_idx == 0:
                ax.set_ylabel(f"{row_title}\nviral recall")
            if row_idx == len(wanted) - 1:
                ax.set_xlabel("ANI (%)")
            for mode, marker in mode_markers.items():
                mode_rows = sorted([row for row in facet_rows if row.get("mode") == mode], key=lambda row: float(row["mean_ani"]))
                if not mode_rows:
                    continue
                x = [float(row["mean_ani"]) for row in mode_rows]
                y = [float(row["recall"]) for row in mode_rows]
                sizes = [max(28, min(140, math.sqrt(float(row.get("n_reads", 1))) * 2.0)) for row in mode_rows]
                ax.scatter(
                    x,
                    y,
                    s=sizes,
                    marker=marker,
                    color=mode_colors[mode],
                    alpha=0.78,
                    edgecolor="black",
                    linewidth=0.25,
                    label=mode,
                )
                if len(x) > 1:
                    ax.plot(x, y, color=mode_colors[mode], linewidth=1.0, alpha=0.65)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", title="mode", fontsize=8, title_fontsize=9)
    fig.suptitle(f"Viral recall vs ANI by removed genus/family, mapq {threshold}", y=0.995)
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.11, top=0.88, wspace=0.34, hspace=0.42)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _best_taxon_rows_for_level(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        name = row.get("taxon_name", "")
        mode = row.get("mode", "")
        if not name or not mode:
            continue
        old = grouped[name].get(mode)
        if old is None or int(row.get("n_reads", 0) or 0) > int(old.get("n_reads", 0) or 0):
            grouped[name][mode] = row
    return {name: list(by_mode.values()) for name, by_mode in grouped.items()}


def _taxon_sort_ani(rows: list[dict[str, str]]) -> float:
    anis = []
    for row in rows:
        try:
            anis.append(float(row["mean_ani"]))
        except ValueError:
            continue
    return sum(anis) / len(anis) if anis else 999.0


def _taxon_label_fontsize(n: int) -> float:
    if n > 100:
        return 4.2
    if n > 60:
        return 5.0
    if n > 35:
        return 6.0
    return 7.0


def _annotate_low_ani_taxa(ax: Any, rows: list[dict[str, str]], max_labels: int = 12) -> None:
    candidates = []
    for row in rows:
        try:
            ani = float(row["mean_ani"])
            recall = float(row["recall"])
        except ValueError:
            continue
        if ani <= 70 or recall <= 0.25:
            candidates.append((ani, recall, row.get("taxon_name", "")))
    candidates = sorted(candidates, key=lambda item: (item[0], item[1], item[2]))[:max_labels]
    for idx, (ani, recall, label) in enumerate(candidates):
        if not label:
            continue
        ax.annotate(
            _short_taxon_label(label),
            (ani, recall),
            xytext=(4, 4 + (idx % 3) * 4),
            textcoords="offset points",
            fontsize=6,
            alpha=0.85,
        )


def _short_taxon_label(label: str, max_len: int = 28) -> str:
    return label if len(label) <= max_len else label[: max_len - 1] + "."


def _collect_legend_handles(axes: Any) -> tuple[list[Any], list[str]]:
    handles_by_label: dict[str, Any] = {}
    for row in axes:
        for ax in row:
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                handles_by_label.setdefault(label, handle)
    labels = sorted(handles_by_label, key=lambda label: int(label.split()[-1]) if label.split()[-1].isdigit() else label)
    return [handles_by_label[label] for label in labels], labels


def _viral_control_plot(tsv: Path, output: Path, plt: Any) -> None:
    rows = [row for row in read_tsv(tsv) if str(row.get("low_n", "0")) != "1"]
    split_order = ["train", "test_heldout_species", "test_heldout_genus", "test_heldout_family"]
    split_labels = ["train\nin index", "species\nremoved", "genus\nremoved", "family\nremoved"]
    modes = ["positive", "negative"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    thresholds = sorted({str(row["threshold"]) for row in rows}, key=lambda x: int(float(x)) if x else -1)
    offsets = _point_offsets(len(thresholds), width=0.62)
    colors = plt.cm.plasma([idx / max(len(thresholds) - 1, 1) for idx in range(len(thresholds))])
    color_by_threshold = dict(zip(thresholds, colors))
    for ax, mode in zip(axes, modes):
        ax.set_title(f"{mode} mode")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks(range(len(split_order)))
        ax.set_xticklabels(split_labels)
        mode_rows = [row for row in rows if row.get("mode") == mode]
        if not mode_rows:
            ax.text(0.5, 0.5, "No viral control rows", transform=ax.transAxes, ha="center", va="center")
            continue
        for idx, threshold in enumerate(thresholds):
            threshold_rows = {row.get("split"): row for row in mode_rows if str(row.get("threshold")) == threshold}
            x_values = []
            y_values = []
            for split_idx, split in enumerate(split_order):
                row = threshold_rows.get(split)
                if not row:
                    continue
                x_values.append(split_idx + offsets[idx])
                y_values.append(float(row["recall"]))
            if x_values:
                ax.plot(
                    x_values,
                    y_values,
                    marker="o",
                    linewidth=1.2,
                    markersize=4,
                    color=color_by_threshold[threshold],
                    label=f"mapq {threshold}",
                )
        ax.legend(fontsize=7, title="threshold", title_fontsize=8)
    axes[0].set_ylabel("viral recall")
    fig.suptitle("Minimap2 viral-index removal control: in-index vs held-out viral splits")
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def _point_offsets(n: int, width: float = 0.5) -> list[float]:
    if n <= 1:
        return [0.0]
    step = width / (n - 1)
    start = -width / 2
    return [start + idx * step for idx in range(n)]


def _group_rows(rows: list[dict[str, Any]], fields: list[str]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(str(row.get(field, "")) for field in fields)].append(row)
    return grouped


def _bootstrap_mean(values: list[int], config: dict[str, Any]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    mean = sum(values) / len(values)
    reps = int(config["evaluation"].get("bootstrap_replicates", 1000))
    rng = random.Random(int(config["evaluation"].get("bootstrap_seed", 42)))
    boot = []
    for _ in range(reps):
        sample = [values[rng.randrange(len(values))] for _ in values]
        boot.append(sum(sample) / len(sample))
    boot.sort()
    lo = boot[int(0.025 * (len(boot) - 1))]
    hi = boot[int(0.975 * (len(boot) - 1))]
    return mean, lo, hi


def write_placeholder_evaluation_outputs(config: dict[str, Any]) -> dict[str, Path]:
    results = ensure_dir(config["paths"]["results_dir"])
    outputs = {
        "viral_novelty": results / "minimap2_viral_novelty.tsv",
        "viral_split_controls": results / "minimap2_viral_split_controls.tsv",
        "bacteria_rejection": results / "minimap2_bacteria_rejection.tsv",
        "enrichment": results / "minimap2_enrichment.tsv",
    }
    write_tsv(outputs["viral_novelty"], [], ["method", "mode", "threshold", "ani_bin", "n", "recall", "ci_low", "ci_high", "low_n"])
    write_tsv(outputs["viral_split_controls"], [], ["method", "mode", "threshold", "split", "control_class", "n", "recall", "ci_low", "ci_high", "low_n"])
    write_tsv(outputs["bacteria_rejection"], [], ["method", "mode", "threshold", "ani_bin", "n", "rejection_rate", "ci_low", "ci_high", "low_n"])
    write_tsv(outputs["enrichment"], [], ["method", "mode", "threshold", "viral_category", "viral_kept", "total_kept", "viral_input", "total_input", "aef", "precision", "recall"])
    return outputs


def _summary_rows(rows: list[dict[str, Any]], fields: list[str]) -> list[dict[str, Any]]:
    counts = Counter(tuple(row.get(field, "") for field in fields) for row in rows)
    out = []
    for key, n in sorted(counts.items()):
        row = {field: key[idx] for idx, field in enumerate(fields)}
        row["n"] = n
        out.append(row)
    return out


def print_outputs(outputs: dict[str, Path]) -> None:
    for name, path in outputs.items():
        size = path.stat().st_size if path.exists() else 0
        print(f"{name}: {path} ({size} bytes)")
        if path.suffix == ".tsv" and path.exists():
            with open(path, "r", encoding="utf-8") as handle:
                for idx, line in enumerate(handle):
                    if idx >= 4:
                        break
                    print(line.rstrip("\n"))
