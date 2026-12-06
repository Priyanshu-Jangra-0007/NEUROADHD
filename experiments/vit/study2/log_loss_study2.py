"""Log real per-epoch train/val BCE loss & val ROC-AUC on Study 2 (KKI LOIO fold, seed=42)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

VIT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(VIT_ROOT))
from models import build_timm_backbone, cosine_warmup_lr, set_head_only  # noqa: E402
from run_study2_vit import augment_batch_3ch, encode_190_to_224_3ch, fit_standardizer, load_study2_primary564  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def main():
    X_all, y_all, sites, _ = load_study2_primary564()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    tr_idx = np.where(sites != "KKI")[0]
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    itr, iva = next(sss.split(X_tr, y_tr))
    mu, sd = fit_standardizer(X_tr[itr])
    Z_itr = (X_tr[itr] - mu) / sd
    Z_iva = (X_tr[iva] - mu) / sd

    n_pos = int(y_tr[itr].sum())
    n_neg = int(len(itr) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    set_seed(SEED)
    X_in_tr = torch.from_numpy(encode_190_to_224_3ch(Z_itr))
    X_in_va = torch.from_numpy(encode_190_to_224_3ch(Z_iva))
    y_va_t = torch.from_numpy(y_tr[iva].astype(np.float32)).to(device)
    loader = DataLoader(TensorDataset(X_in_tr, torch.from_numpy(y_tr[itr].astype(np.float32))), batch_size=16, shuffle=True)

    vit = build_timm_backbone("vit_small_patch16_224").to(device)
    hist = []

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
        hist.append({"epoch": ep, "phase": "head", "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_auc": va_auc})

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
        hist.append({"epoch": 10 + ep, "phase": "finetune", "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_auc": va_auc})

    (OUT_DIR / "loss_curve_data_study2.json").write_text(json.dumps({"vit_s16": hist}, indent=2), encoding="utf-8")
    print("Saved loss_curve_data_study2.json")


if __name__ == "__main__":
    main()
