"""Log real per-epoch train/val BCE loss & val ROC-AUC on Study 1 (KKI LOIO fold, seed=42)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from data_utils import encode_signed_3ch_padded, fit_standardizer, load_study1_data, transform_standardizer, vec_to_symmetric_matrix
from models import ROITokenTransformer, build_timm_backbone, cosine_warmup_lr, set_head_only

OUT_DIR = Path(__file__).resolve().parent
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def augment_batch_3ch(xb: torch.Tensor) -> torch.Tensor:
    b = xb.shape[0]
    noise = torch.randn((b, 1, 200, 200), device=xb.device, dtype=xb.dtype) * 0.05
    noise = 0.5 * (noise + noise.transpose(-1, -2))
    xb_aug = xb.clone()
    xb_aug[:, 0, 12:212, 12:212] = xb_aug[:, 0, 12:212, 12:212] + noise[:, 0]
    xb_aug[:, 1, 12:212, 12:212] = torch.clamp(xb_aug[:, 0, 12:212, 12:212], min=0.0)
    xb_aug[:, 2, 12:212, 12:212] = torch.clamp(-xb_aug[:, 0, 12:212, 12:212], min=0.0)
    if random.random() < 0.5:
        k = random.randint(2, 6)
        idx = torch.randperm(200, device=xb.device)[:k] + 12
        xb_aug[:, :, idx, :] = 0.0
        xb_aug[:, :, :, idx] = 0.0
    return xb_aug


def augment_batch_tokens(xb: torch.Tensor) -> torch.Tensor:
    noise = torch.randn_like(xb) * 0.06
    noise = 0.5 * (noise + noise.transpose(-1, -2))
    mask = (torch.rand((xb.size(0), 200), device=xb.device) > 0.12).float()
    return (xb + noise) * (mask.unsqueeze(-1) * mask.unsqueeze(-2))


def main():
    dev_df, _, roi_cols = load_study1_data()
    X_all = dev_df[roi_cols].to_numpy(dtype=np.float32)
    y_all = dev_df["diagnosis"].to_numpy(dtype=int)
    sites = dev_df["site"].to_numpy()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    tr_idx = np.where(sites != "KKI")[0]
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    itr, iva = next(sss.split(X_tr, y_tr))
    mu, sd = fit_standardizer(X_tr[itr])
    Z_itr = transform_standardizer(X_tr[itr], mu, sd)
    Z_iva = transform_standardizer(X_tr[iva], mu, sd)

    n_pos = int(y_tr[itr].sum())
    n_neg = int(len(itr) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    out = {}

    # 1. ViT-S/16 (10 head-only + 22 fine-tune)
    set_seed(SEED)
    X_in_tr = torch.from_numpy(encode_signed_3ch_padded(Z_itr))
    X_in_va = torch.from_numpy(encode_signed_3ch_padded(Z_iva))
    y_va_t = torch.from_numpy(y_tr[iva].astype(np.float32)).to(device)
    loader = DataLoader(TensorDataset(X_in_tr, torch.from_numpy(y_tr[itr].astype(np.float32))), batch_size=16, shuffle=True)

    vit = build_timm_backbone("vit_small_patch16_224").to(device)
    vit_hist = []

    set_head_only(vit, True)
    opt_h = torch.optim.AdamW([p for p in vit.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    for ep in range(1, 11):
        vit.train()
        tr_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_3ch(xb)
            opt_h.zero_grad()
            loss = criterion(vit(xb).squeeze(-1), yb)
            loss.backward()
            opt_h.step()
            tr_losses.append(float(loss.item()))
        vit.eval()
        with torch.no_grad():
            logits_va = vit(X_in_va.to(device)).squeeze(-1)
            va_loss = float(criterion(logits_va, y_va_t).item())
            va_auc = float(roc_auc_score(y_tr[iva], torch.sigmoid(logits_va).cpu().numpy()))
        vit_hist.append({"epoch": ep, "phase": "head", "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_auc": va_auc})

    set_head_only(vit, False)
    opt_f = torch.optim.AdamW(vit.parameters(), lr=2e-5, weight_decay=5e-2)
    ft_epochs = 22
    total_steps = ft_epochs * len(loader)
    warmup_steps = 3 * len(loader)
    step = 0
    for ep in range(1, ft_epochs + 1):
        vit.train()
        tr_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_3ch(xb)
            cosine_warmup_lr(opt_f, 2e-5, step, total_steps, warmup_steps)
            opt_f.zero_grad()
            loss = criterion(vit(xb).squeeze(-1), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vit.parameters(), 1.0)
            opt_f.step()
            tr_losses.append(float(loss.item()))
            step += 1
        vit.eval()
        with torch.no_grad():
            logits_va = vit(X_in_va.to(device)).squeeze(-1)
            va_loss = float(criterion(logits_va, y_va_t).item())
            va_auc = float(roc_auc_score(y_tr[iva], torch.sigmoid(logits_va).cpu().numpy()))
        vit_hist.append({"epoch": 10 + ep, "phase": "finetune", "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_auc": va_auc})

    out["vit_s16"] = vit_hist

    # 2. ROI-Token Transformer (32 epochs)
    set_seed(SEED)
    X_tok_tr = torch.from_numpy(vec_to_symmetric_matrix(Z_itr))
    X_tok_va = torch.from_numpy(vec_to_symmetric_matrix(Z_iva))
    loader_tok = DataLoader(TensorDataset(X_tok_tr, torch.from_numpy(y_tr[itr].astype(np.float32))), batch_size=16, shuffle=True)
    tok = ROITokenTransformer(n_rois=200, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.45).to(device)
    opt_t = torch.optim.AdamW(tok.parameters(), lr=8e-4, weight_decay=3e-2)
    total_steps_t = 32 * len(loader_tok)
    warmup_steps_t = 4 * len(loader_tok)
    step = 0
    tok_hist = []
    for ep in range(1, 33):
        tok.train()
        tr_losses = []
        for xb, yb in loader_tok:
            xb, yb = xb.to(device), yb.to(device)
            xb = augment_batch_tokens(xb)
            cosine_warmup_lr(opt_t, 8e-4, step, total_steps_t, warmup_steps_t)
            opt_t.zero_grad()
            loss = criterion(tok(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
            opt_t.step()
            tr_losses.append(float(loss.item()))
            step += 1
        tok.eval()
        with torch.no_grad():
            logits_va = tok(X_tok_va.to(device))
            va_loss = float(criterion(logits_va, y_va_t).item())
            va_auc = float(roc_auc_score(y_tr[iva], torch.sigmoid(logits_va).cpu().numpy()))
        tok_hist.append({"epoch": ep, "phase": "scratch", "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_auc": va_auc})

    out["roi_token_transformer"] = tok_hist
    (OUT_DIR / "loss_curve_data.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved loss_curve_data.json")


if __name__ == "__main__":
    main()
