from __future__ import annotations

from typing import Any

try:
    import torch as _torch

    _BASE_MODULE = _torch.nn.Module
except ImportError:
    _torch = None
    _BASE_MODULE = object


def require_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required. Activate the genomic-transformer conda environment.") from exc
    return torch


def require_lightning():
    try:
        import pytorch_lightning as pl
    except ImportError as exc:
        raise RuntimeError("pytorch_lightning is required. Activate the genomic-transformer conda environment.") from exc
    return pl


def build_model(config: dict[str, Any]):
    torch = require_torch()
    model_type = config["model"]["type"]
    if model_type == "dna_cnn":
        return DnaTinyCnn(config)
    if model_type == "protein_cnn":
        return ProteinTinyCnn(config)
    if model_type == "dna_protein_cnn":
        return DnaProteinTinyCnn(config)
    if model_type == "dna_hash_mlp":
        return DnaHashMlp(config)
    if model_type == "dna_minimizer_sketch_mlp":
        return DnaMinimizerSketchMlp(config)
    if model_type == "dna_kmer_profile_mlp":
        return DnaKmerProfileMlp(config)
    if model_type == "dna_cnn_kmer_multiclass":
        return DnaCnnKmerMulticlass(config)
    raise ValueError(f"Unsupported model type: {model_type}")


class DnaTinyCnn(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        channels = int(cfg["channels"])
        emb = int(cfg["embedding_dim"])
        kernel = int(cfg["kernel_size"])
        padding = kernel // 2
        self.embedding = nn.Embedding(int(cfg.get("vocab_size", 5)), emb, padding_idx=4)
        self.stem = nn.Sequential(nn.Conv1d(emb, channels, kernel, padding=padding), nn.GELU())
        blocks = []
        for _ in range(int(cfg.get("num_blocks", 3))):
            blocks.extend(
                [
                    nn.Conv1d(channels, channels, kernel, padding=padding, groups=channels),
                    nn.Conv1d(channels, channels, 1),
                    nn.GELU(),
                    nn.BatchNorm1d(channels),
                ]
            )
        self.blocks = nn.Sequential(*blocks)
        self.embedding_dim = channels * 2
        hidden = int(cfg.get("hidden_dim", 64))
        self.num_classes = int(cfg.get("num_classes", 1))
        self.head = nn.Sequential(
            nn.Linear(self.embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("dropout", 0.1))),
            nn.Linear(hidden, self.num_classes),
        )

    def encode(self, input_ids, mask=None):
        torch = require_torch()
        x = self.embedding(input_ids).transpose(1, 2)
        x = self.blocks(self.stem(x))
        if mask is None:
            max_pool = torch.amax(x, dim=-1)
            mean_pool = torch.mean(x, dim=-1)
        else:
            expanded = mask.unsqueeze(1)
            max_pool = torch.amax(x.masked_fill(expanded == 0, -1e4), dim=-1)
            denom = expanded.sum(dim=-1).clamp_min(1.0)
            mean_pool = (x * expanded).sum(dim=-1) / denom
        return torch.cat([max_pool, mean_pool], dim=-1)

    def forward(self, input_ids, mask=None):
        logits = self.head(self.encode(input_ids, mask))
        if self.num_classes == 1:
            return logits.squeeze(-1)
        return logits


class ProteinCnnEncoder(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        channels = int(cfg.get("protein_channels", cfg.get("channels", 128)))
        emb = int(cfg.get("aa_embedding_dim", cfg.get("embedding_dim", 32)))
        kernel = int(cfg.get("protein_kernel_size", cfg.get("kernel_size", 7)))
        padding = kernel // 2
        vocab_size = int(cfg.get("aa_vocab_size", 22))
        pad_id = int(cfg.get("aa_pad_id", vocab_size - 1))
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=pad_id)
        self.stem = nn.Sequential(nn.Conv1d(emb, channels, kernel, padding=padding), nn.GELU())
        blocks = []
        for _ in range(int(cfg.get("protein_num_blocks", cfg.get("num_blocks", 2)))):
            blocks.extend(
                [
                    nn.Conv1d(channels, channels, kernel, padding=padding, groups=channels),
                    nn.Conv1d(channels, channels, 1),
                    nn.GELU(),
                    nn.BatchNorm1d(channels),
                ]
            )
        self.blocks = nn.Sequential(*blocks)
        self.frame_embedding_dim = channels * 2
        self.embedding_dim = self.frame_embedding_dim * 2

    def forward(self, aa_ids, aa_mask=None):
        torch = require_torch()
        batch, frames, length = aa_ids.shape
        flat_ids = aa_ids.reshape(batch * frames, length)
        flat_mask = aa_mask.reshape(batch * frames, length) if aa_mask is not None else None
        x = self.embedding(flat_ids).transpose(1, 2)
        x = self.blocks(self.stem(x))
        if flat_mask is None:
            frame_max = torch.amax(x, dim=-1)
            frame_mean = torch.mean(x, dim=-1)
            valid_frames = torch.ones((batch, frames), dtype=x.dtype, device=x.device)
        else:
            expanded = flat_mask.unsqueeze(1)
            frame_max = torch.amax(x.masked_fill(expanded == 0, -1e4), dim=-1)
            denom = expanded.sum(dim=-1).clamp_min(1.0)
            frame_mean = (x * expanded).sum(dim=-1) / denom
            valid_frames = (aa_mask.sum(dim=-1) > 0).to(dtype=x.dtype)
        frame_embeddings = torch.cat([frame_max, frame_mean], dim=-1).reshape(batch, frames, self.frame_embedding_dim)
        expanded_frames = valid_frames.unsqueeze(-1)
        across_max = torch.amax(frame_embeddings.masked_fill(expanded_frames == 0, -1e4), dim=1)
        across_mean = (frame_embeddings * expanded_frames).sum(dim=1) / expanded_frames.sum(dim=1).clamp_min(1.0)
        return torch.cat([across_max, across_mean], dim=-1)


class ProteinTinyCnn(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        self.encoder = ProteinCnnEncoder(config)
        hidden = int(cfg.get("hidden_dim", 64))
        self.head = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("dropout", 0.1))),
            nn.Linear(hidden, 1),
        )

    def forward(self, aa_ids, aa_mask=None):
        return self.head(self.encoder(aa_ids, aa_mask)).squeeze(-1)


class DnaProteinTinyCnn(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        self.dna_encoder = DnaTinyCnn({"model": {**cfg, "type": "dna_cnn"}})
        self.protein_encoder = ProteinCnnEncoder(config)
        hidden = int(cfg.get("fusion_hidden_dim", cfg.get("hidden_dim", 128)))
        self.head = nn.Sequential(
            nn.Linear(self.dna_encoder.embedding_dim + self.protein_encoder.embedding_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(cfg.get("dropout", 0.1))),
            nn.Linear(hidden, 1),
        )

    def forward(self, input_ids, mask, aa_ids, aa_mask=None):
        torch = require_torch()
        dna_embedding = self.dna_encoder.encode(input_ids, mask)
        protein_embedding = self.protein_encoder(aa_ids, aa_mask)
        return self.head(torch.cat([dna_embedding, protein_embedding], dim=-1)).squeeze(-1)


class DnaCnnKmerMulticlass(_BASE_MODULE):
    """DNA TinyCNN fused with cheap compositional/index-like features.

    The forward pass returns named logits so the characterization Lightning
    module can optimize multiclass, virus-vs-background, and broad-group heads.
    """

    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        dropout = float(cfg.get("dropout", 0.15))
        num_classes = int(cfg.get("num_classes", 6))
        kmer_k = int(cfg.get("kmer_k", 5))
        profile_dim = int(cfg.get("kmer_profile_dim", 4**kmer_k))
        minimizer_dim = int(cfg.get("minimizer_hash_dim", 4096))
        scalar_dim = int(cfg.get("scalar_dim", 4))

        self.dna_encoder = DnaTinyCnn({"model": {**cfg, "type": "dna_cnn", "num_classes": 1}})
        self.kmer_encoder = _projection_block(profile_dim, int(cfg.get("kmer_hidden_dim", 128)), dropout)
        self.minimizer_encoder = _projection_block(minimizer_dim, int(cfg.get("minimizer_hidden_dim", 128)), dropout)
        self.scalar_encoder = _projection_block(scalar_dim, int(cfg.get("scalar_hidden_dim", 16)), dropout)

        fusion_input = (
            self.dna_encoder.embedding_dim
            + int(cfg.get("kmer_hidden_dim", 128))
            + int(cfg.get("minimizer_hidden_dim", 128))
            + int(cfg.get("scalar_hidden_dim", 16))
        )
        fusion_hidden = int(cfg.get("fusion_hidden_dim", 256))
        self.fusion = _projection_block(fusion_input, fusion_hidden, dropout)
        self.class_head = nn.Linear(fusion_hidden, num_classes)
        self.binary_head = nn.Linear(fusion_hidden, 2)
        self.broad_head = nn.Linear(fusion_hidden, 3)

    def forward(self, input_ids, mask, kmer_features, minimizer_features, scalar_features):
        torch = require_torch()
        embedding = torch.cat(
            [
                self.dna_encoder.encode(input_ids, mask),
                self.kmer_encoder(kmer_features),
                self.minimizer_encoder(minimizer_features),
                self.scalar_encoder(scalar_features),
            ],
            dim=-1,
        )
        fused = self.fusion(embedding)
        return {
            "class_logits": self.class_head(fused),
            "binary_logits": self.binary_head(fused),
            "broad_logits": self.broad_head(fused),
        }


class DnaHashMlp(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        torch = require_torch()
        nn = torch.nn
        super().__init__()
        cfg = config["model"]
        dims = [int(cfg["hash_dim"])] + [int(x) for x in cfg["hidden_dims"]]
        layers = []
        for left, right in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(left, right), nn.GELU(), nn.Dropout(float(cfg.get("dropout", 0.1)))])
        layers.append(nn.Linear(dims[-1], 1))
        self.model = nn.Sequential(*layers)

    def forward(self, features):
        return self.model(features).squeeze(-1)


class DnaMinimizerSketchMlp(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        cfg = config["model"]
        self.model = _build_feature_mlp(
            input_dim=int(cfg["hash_dim"]),
            hidden_dims=[int(x) for x in cfg.get("hidden_dims", [128, 32])],
            dropout=float(cfg.get("dropout", 0.05)),
        )

    def forward(self, features):
        return self.model(features).squeeze(-1)


class DnaKmerProfileMlp(_BASE_MODULE):
    def __init__(self, config: dict[str, Any]):
        cfg = config["model"]
        k = int(cfg["k_dna"])
        profile_dim = int(cfg.get("profile_dim", 4**k))
        super().__init__()
        self.model = _build_feature_mlp(
            input_dim=profile_dim,
            hidden_dims=[int(x) for x in cfg.get("hidden_dims", [128])],
            dropout=float(cfg.get("dropout", 0.05)),
        )

    def forward(self, features):
        return self.model(features).squeeze(-1)


def _build_feature_mlp(input_dim: int, hidden_dims: list[int], dropout: float):
    torch = require_torch()
    nn = torch.nn
    dims = [input_dim] + hidden_dims
    layers = []
    for left, right in zip(dims[:-1], dims[1:]):
        layers.extend([nn.Linear(left, right), nn.GELU(), nn.Dropout(dropout)])
    layers.append(nn.Linear(dims[-1], 1))
    return nn.Sequential(*layers)


def _projection_block(input_dim: int, output_dim: int, dropout: float):
    torch = require_torch()
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(input_dim, output_dim),
        nn.GELU(),
        nn.LayerNorm(output_dim),
        nn.Dropout(dropout),
    )
