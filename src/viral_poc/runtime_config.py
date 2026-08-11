"""Build self-contained inference configuration from a training checkpoint."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


TAXONOMY_RANKS = ("species", "genus", "family")


def infer_taxonomy_counts_from_checkpoint(checkpoint_path: str | Path) -> dict[str, int]:
    """Infer taxonomy-head output dimensions from a Lightning state dictionary."""
    import torch

    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    load_kwargs = {"map_location": "cpu"}
    try:
        checkpoint = torch.load(path, weights_only=False, mmap=True, **load_kwargs)
    except TypeError:
        checkpoint = torch.load(path, **load_kwargs)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint is not a mapping: {path}")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint has no state dictionary: {path}")

    counts: dict[str, int] = {}
    for rank in TAXONOMY_RANKS:
        suffix = f"{rank}_head.weight"
        matches = [
            (name, tensor)
            for name, tensor in state_dict.items()
            if str(name).endswith(suffix)
        ]
        if len(matches) != 1:
            names = [str(name) for name, _tensor in matches]
            raise ValueError(
                f"Expected one checkpoint tensor ending in {suffix!r}, "
                f"found {len(matches)}: {names}"
            )
        name, tensor = matches[0]
        if not hasattr(tensor, "shape") or len(tensor.shape) < 1:
            raise ValueError(f"Checkpoint tensor has no output dimension: {name}")
        count = int(tensor.shape[0])
        if count < 1:
            raise ValueError(f"Checkpoint taxonomy head is empty: {name}")
        counts[f"num_{rank}"] = count
    return counts


def ensure_runtime_taxonomy_counts(
    config: dict[str, Any], checkpoint_path: str | Path
) -> tuple[dict[str, Any], dict[str, int], bool]:
    """Return a config with runtime counts, inferring them only when absent."""
    result = deepcopy(config)
    data = result.setdefault("data", {})
    configured = data.get("runtime_taxonomy_counts") or result.get(
        "runtime_taxonomy_counts"
    )
    if configured:
        counts = {
            f"num_{rank}": int(configured[f"num_{rank}"])
            for rank in TAXONOMY_RANKS
        }
        data["runtime_taxonomy_counts"] = counts
        return result, counts, False

    counts = infer_taxonomy_counts_from_checkpoint(checkpoint_path)
    data["runtime_taxonomy_counts"] = counts
    return result, counts, True


def build_runtime_model_config(
    training_config: dict[str, Any], checkpoint_path: str | Path
) -> dict[str, Any]:
    """Strip training paths and retain only model architecture plus head sizes."""
    if "model" not in training_config:
        raise ValueError("Training configuration has no 'model' section")
    runtime = {"model": deepcopy(training_config["model"]), "data": {}}
    runtime, _counts, _inferred = ensure_runtime_taxonomy_counts(
        runtime, checkpoint_path
    )
    return runtime
