from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .ml_data import OnlineReadDataset, PrefixTsvDataset, dataset_path
from .ml_lightning import ViralLightningModule, collate_ml_batch
from .ml_models import require_lightning, require_torch
from .utils import ensure_dir


def train_ml_model(config: dict[str, Any]) -> dict[str, str]:
    torch = require_torch()
    pl = require_lightning()
    from torch.utils.data import DataLoader
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

    seed = int(config["training"].get("seed", config["project"]["seed"]))
    pl.seed_everything(seed, workers=True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision(str(config["training"].get("matmul_precision", "medium")))

    train_data = OnlineReadDataset(config)
    val_data = PrefixTsvDataset(
        dataset_path(config, str(config["data"].get("val_dataset", "val"))),
        max_records=config["data"].get("val_max_records_training"),
        seed=seed,
    )

    batch_size = int(config["training"]["batch_size"])
    num_workers = int(config["training"].get("num_workers", 0))
    persistent_workers = bool(config["training"].get("persistent_workers", num_workers > 0))
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda items: collate_ml_batch(items, config),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda items: collate_ml_batch(items, config),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers,
    )

    root = Path(config["outputs"]["root"])
    model_dir = ensure_dir(root / "models")
    log_dir = ensure_dir(root / "logs")
    metrics_dir = ensure_dir(root / "metrics")
    model_name = str(config["model"]["name"])

    monitor = str(config["training"].get("monitor", "val_auprc_mean"))
    mode = str(config["training"].get("monitor_mode", "max"))
    checkpoint = ModelCheckpoint(
        dirpath=model_dir,
        filename=f"{model_name}_seed{seed}_best",
        monitor=monitor,
        mode=mode,
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [checkpoint]
    patience = int(config["training"].get("early_stopping_patience", 5))
    if patience > 0:
        callbacks.append(EarlyStopping(monitor=monitor, mode=mode, patience=patience))

    logger = _build_logger(config, log_dir)
    module = ViralLightningModule(config)
    trainer = pl.Trainer(
        max_epochs=int(config["training"]["epochs"]),
        accelerator=config["training"].get("accelerator", "auto"),
        devices=config["training"].get("devices", "auto"),
        strategy=config["training"].get("strategy", "auto"),
        precision=config["training"].get("precision", "32-true"),
        logger=logger,
        callbacks=callbacks,
        default_root_dir=str(root),
        log_every_n_steps=int(config["training"].get("log_every_n_steps", 50)),
        num_sanity_val_steps=int(config["training"].get("num_sanity_val_steps", 0)),
        gradient_clip_val=float(config["training"].get("gradient_clip_val", 0.0)),
    )
    try:
        trainer.fit(module, train_loader, val_loader)
        history_path = module.write_history()
        final_path = model_dir / f"{model_name}_seed{seed}_final.ckpt"
        trainer.save_checkpoint(final_path)
        return {
            "best_checkpoint": str(checkpoint.best_model_path),
            "final_checkpoint": str(final_path),
            "history": str(history_path),
            "metrics_dir": str(metrics_dir),
        }
    finally:
        _finish_logger(logger)


def _build_logger(config: dict[str, Any], log_dir: Path):
    from pytorch_lightning.loggers import CSVLogger

    wandb_cfg = config.get("wandb", {})
    if wandb_cfg.get("enabled", False):
        try:
            from pytorch_lightning.loggers import WandbLogger

            kwargs = {
                "project": wandb_cfg.get("project"),
                "entity": wandb_cfg.get("entity"),
                "name": wandb_cfg.get("name", config["model"]["name"]),
                "save_dir": str(log_dir),
                "config": config,
            }
            if wandb_cfg.get("group"):
                kwargs["group"] = wandb_cfg.get("group")
            if wandb_cfg.get("tags"):
                kwargs["tags"] = wandb_cfg.get("tags")
            return WandbLogger(**kwargs)
        except ImportError:
            pass
    return CSVLogger(save_dir=str(log_dir), name=str(config["model"]["name"]))


def _is_global_zero_process() -> bool:
    for name in ["RANK", "SLURM_PROCID"]:
        value = os.environ.get(name)
        if value not in {None, ""}:
            try:
                return int(value) == 0
            except ValueError:
                continue
    return True


def _finish_logger(logger: Any, *, enabled: bool | None = None) -> None:
    if enabled is None:
        enabled = _is_global_zero_process()
    if not enabled:
        return

    try:
        experiment = getattr(logger, "experiment", None)
        finish = getattr(experiment, "finish", None)
        if callable(finish):
            finish()
    except Exception:
        pass

    try:
        import wandb

        if wandb.run is not None:
            wandb.finish()
    except Exception:
        pass
