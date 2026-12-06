"""Vision Transformer & ROI-Token Transformer architectures for CC200 connectomes."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import timm


class ROITokenTransformer(nn.Module):
    """Lightweight 200-token ROI Transformer trained from scratch."""

    def __init__(
        self,
        n_rois: int = 200,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.45,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(n_rois, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, n_rois, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 200, 200)
        h = self.proj(x) + self.pos_embed
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def build_timm_backbone(model_name: str, drop_rate: float = 0.3, drop_path_rate: float = 0.2) -> nn.Module:
    """Create pretrained timm classifier with 1 output logit."""
    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=1,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )
    return model


def set_head_only(model: nn.Module, head_only: bool) -> None:
    """Freeze or unfreeze backbone parameters; keep classifier head trainable."""
    head_keys = ("head.", "fc.", "classifier.")
    for name, param in model.named_parameters():
        if head_only:
            param.requires_grad = any(name.startswith(k) or f".{k}" in name for k in head_keys)
        else:
            param.requires_grad = True


def cosine_warmup_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, total_steps: int, warmup_steps: int) -> None:
    """Set AdamW learning rate using linear warmup followed by cosine decay."""
    if step < warmup_steps:
        factor = float(step + 1) / float(max(1, warmup_steps))
    else:
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        factor = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    lr = max(base_lr * 0.01, base_lr * factor)
    for pg in optimizer.param_groups:
        pg["lr"] = lr
