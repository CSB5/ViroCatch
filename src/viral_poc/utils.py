from __future__ import annotations

import csv
import gzip
import os
import subprocess
from pathlib import Path
from typing import Any, Iterable


def load_config(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:
        with open(path, "r", encoding="utf-8") as handle:
            return _parse_simple_yaml(handle.readlines())

    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def _parse_simple_yaml(lines: list[str]) -> dict[str, Any]:
    cleaned = []
    for raw in lines:
        line = raw.split("#", 1)[0].rstrip("\n")
        if line.strip():
            cleaned.append((len(line) - len(line.lstrip(" ")), line.strip()))

    def parse_block(index: int, indent: int) -> tuple[Any, int]:
        if index >= len(cleaned):
            return {}, index
        if cleaned[index][0] == indent and _is_simple_yaml_list_item(cleaned[index][1]):
            out = []
            while index < len(cleaned) and cleaned[index][0] == indent and _is_simple_yaml_list_item(cleaned[index][1]):
                item = _simple_yaml_list_item_value(cleaned[index][1])
                index += 1
                if not item:
                    child, index = parse_block(index, indent + 2)
                    out.append(child)
                elif ":" in item and not item.startswith(("http://", "https://")):
                    key, value = item.split(":", 1)
                    row: dict[str, Any] = {}
                    value = value.strip()
                    if value:
                        row[key.strip()] = _parse_scalar(value)
                    else:
                        row[key.strip()], index = parse_block(index, indent + 2)
                    while index < len(cleaned) and cleaned[index][0] == indent + 2 and not _is_simple_yaml_list_item(cleaned[index][1]):
                        content = cleaned[index][1]
                        if ":" not in content:
                            break
                        sub_key, sub_value = content.split(":", 1)
                        index += 1
                        sub_value = sub_value.strip()
                        if sub_value:
                            row[sub_key.strip()] = _parse_scalar(sub_value)
                        else:
                            row[sub_key.strip()], index = parse_block(index, indent + 4)
                    out.append(row)
                else:
                    out.append(_parse_scalar(item))
            return out, index

        out_dict: dict[str, Any] = {}
        while index < len(cleaned):
            line_indent, content = cleaned[index]
            if line_indent < indent:
                break
            if line_indent > indent:
                break
            if ":" not in content:
                raise ValueError(f"Cannot parse YAML line: {content}")
            key, value = content.split(":", 1)
            key = key.strip()
            value = value.strip()
            index += 1
            if value:
                out_dict[key] = _parse_scalar(value)
            else:
                child_indent = indent + 2
                if index < len(cleaned) and cleaned[index][0] == indent and _is_simple_yaml_list_item(cleaned[index][1]):
                    # PyYAML may emit block lists at the same indentation as
                    # their parent key, e.g. "key:\n- value".
                    child_indent = indent
                if (
                    index < len(cleaned)
                    and cleaned[index][0] >= child_indent
                    and not _is_simple_yaml_list_item(cleaned[index][1])
                    and ":" not in cleaned[index][1]
                ):
                    out_dict[key] = _parse_scalar(cleaned[index][1])
                    index += 1
                    continue
                out_dict[key], index = parse_block(index, child_indent)
        return out_dict, index

    parsed, next_index = parse_block(0, 0)
    if next_index != len(cleaned):
        raise ValueError(f"Could not parse entire YAML config near: {cleaned[next_index][1]}")
    return parsed


def _is_simple_yaml_list_item(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def _simple_yaml_list_item_value(content: str) -> str:
    return "" if content == "-" else content[2:].strip()


def _parse_scalar(value: str) -> Any:
    if value in {"null", "None", "~"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value.strip('"').strip("'")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def open_text(path: str | Path, mode: str = "rt"):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8", newline="")
    return open(path, mode, encoding="utf-8", newline="")


def write_tsv(path: str | Path, rows: Iterable[dict[str, Any]], fieldnames: list[str], lineterminator: str = "\r\n") -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open_text(path, "wt") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
            lineterminator=lineterminator,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    with open_text(path, "rt") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def get_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "not_a_git_repo"
    return proc.stdout.strip()


def resolve_path(path: str | Path, root: str | Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(root or os.getcwd()) / p


def format_missing_tool(tool: str) -> str:
    return (
        f"{tool} was not found on PATH. Activate the assembly conda environment with:\n"
        "conda activate assembly"
    )
