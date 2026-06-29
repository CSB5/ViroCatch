from __future__ import annotations

from pathlib import Path
from typing import Any

from .metrics import compute_metrics
from .ml_features import tensorize_batch
from .ml_models import build_model, require_torch
from .utils import write_tsv

try:
    import pytorch_lightning as _pl

    _LIGHTNING_BASE = _pl.LightningModule
except ImportError:
    _pl = None
    _LIGHTNING_BASE = object


class ViralLightningModule(_LIGHTNING_BASE):
    def __init__(self, config: dict[str, Any]):
        if _pl is None:
            raise RuntimeError("pytorch_lightning is required. Activate the genomic-transformer conda environment.")
        torch = require_torch()
        super().__init__()
        self.save_hyperparameters(config)
        self.config = config
        self.model = build_model(config)
        self.loss_fn = torch.nn.BCEWithLogitsLoss()
        self.val_rows: list[dict[str, Any]] = []
        self.val_history: list[dict[str, Any]] = []

    def forward(self, batch: dict[str, Any]):
        if self.config["model"]["type"] == "dna_cnn":
            return self.model(batch["input_ids"], batch.get("mask"))
        if self.config["model"]["type"] == "protein_cnn":
            return self.model(batch["aa_ids"], batch.get("aa_mask"))
        if self.config["model"]["type"] == "dna_protein_cnn":
            return self.model(batch["input_ids"], batch.get("mask"), batch["aa_ids"], batch.get("aa_mask"))
        return self.model(batch["features"])

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        logits = self(batch)
        loss = self.loss_fn(logits, batch["labels"])
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int):
        torch = require_torch()
        logits = self(batch)
        loss = self.loss_fn(logits, batch["labels"])
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        labels = batch["labels"].detach().cpu().tolist()
        prefix_lengths = batch["prefix_lengths"]
        for prob, label, prefix in zip(probs, labels, prefix_lengths):
            self.val_rows.append(
                {
                    "label": int(label),
                    "prefix_length": int(prefix),
                    "score": float(prob),
                    "mapq": 0,
                    "aligned_fraction": 1.0,
                    "identity": float(prob),
                }
            )
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)

    def on_validation_epoch_end(self):
        if not self.val_rows:
            return
        metrics = compute_metrics(self.val_rows, {"mapq": 0, "min_aligned_fraction": 0.0, "min_identity": 0.5})
        mean_auprc = sum(float(row["auprc"]) for row in metrics) / len(metrics)
        mean_auroc = sum(float(row["auroc"]) for row in metrics) / len(metrics)
        mean_f1 = sum(float(row["f1"]) for row in metrics) / len(metrics)
        self.log("val_auprc_mean", mean_auprc, prog_bar=True, sync_dist=True)
        self.log("val_auroc_mean", mean_auroc, sync_dist=True)
        self.log("val_f1_mean", mean_f1, prog_bar=True, sync_dist=True)
        self.val_history.append(
            {
                "epoch": int(self.current_epoch),
                "val_auprc_mean": mean_auprc,
                "val_auroc_mean": mean_auroc,
                "val_f1_mean": mean_f1,
            }
        )
        self.val_rows.clear()

    def configure_optimizers(self):
        torch = require_torch()
        cfg = self.config["training"]
        return torch.optim.AdamW(
            self.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg.get("weight_decay", 0.0)),
        )

    def write_history(self) -> Path:
        out = Path(self.config["outputs"]["root"]) / "metrics" / f"{self.config['model']['name']}_seed{self.config['training']['seed']}_val_by_epoch.tsv"
        write_tsv(out, self.val_history, ["epoch", "val_auprc_mean", "val_auroc_mean", "val_f1_mean"])
        return out


def collate_ml_batch(items: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    batch = tensorize_batch(items, config["model"]["type"], config["model"])
    batch["prefix_lengths"] = [int(item["prefix_length"]) for item in items]
    return batch
