"""Stage 04 — subpopulation discovery + MLP cell-type classifier (TRAINING #1).

(a) Refined clustering: high-resolution Leiden + sub-Leiden inside major lineages.
(b) Train an MLP head on the FM embedding to predict refined cluster labels —
    this is the first 'small training' deliverable.
(c) Extract per-cluster signatures (top markers via Wilcoxon).

Reads:   data/processed/scrna_with_fm.h5ad
Writes:  data/processed/scrna_subpops.h5ad
         results/tables/cluster_markers.csv
         models/checkpoints/subpop_classifier.pt
         results/subpop/training_log.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.models import SubpopClassifier
from src.utils import DATA, MODELS, RESULTS, is_done, mark_done, setup_logging

log = setup_logging("04_subpop_classify")


def refined_clustering(adata):
    sc.tl.leiden(adata, resolution=1.6, key_added="subpop")
    log.info("refined leiden -> %d clusters", adata.obs["subpop"].nunique())


def find_markers(adata) -> pd.DataFrame:
    sc.tl.rank_genes_groups(adata, "subpop", method="wilcoxon", n_genes=50)
    rec = []
    for g in adata.obs["subpop"].unique():
        names  = adata.uns["rank_genes_groups"]["names"][g]
        scores = adata.uns["rank_genes_groups"]["scores"][g]
        pvals  = adata.uns["rank_genes_groups"]["pvals_adj"][g]
        for i in range(min(50, len(names))):
            rec.append({"cluster": g, "rank": i+1, "gene": names[i],
                        "score": float(scores[i]), "pval_adj": float(pvals[i])})
    return pd.DataFrame(rec)


def train_classifier(X: np.ndarray, y: np.ndarray, device: str = "cuda:0",
                     epochs: int = 30, batch_size: int = 256) -> tuple[SubpopClassifier, dict]:
    n_classes = int(y.max()) + 1
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.15, stratify=y, random_state=0)
    ds_tr = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).long())
    ds_va = TensorDataset(torch.from_numpy(X_va).float(), torch.from_numpy(y_va).long())
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2)
    dl_va = DataLoader(ds_va, batch_size=512, shuffle=False, num_workers=2)

    model = SubpopClassifier(X.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    history = []
    for ep in range(epochs):
        model.train()
        tl = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward(); opt.step()
            tl += loss.item() * xb.size(0)
        tl /= len(ds_tr)

        model.eval()
        with torch.no_grad():
            correct = 0
            for xb, yb in dl_va:
                pred = model(xb.to(device)).argmax(-1).cpu()
                correct += (pred == yb).sum().item()
            acc = correct / len(ds_va)
        history.append({"epoch": ep+1, "train_loss": tl, "val_acc": acc})
        if (ep+1) % 5 == 0 or ep == 0:
            log.info("ep %d  loss %.4f  val_acc %.4f", ep+1, tl, acc)

    return model, {"n_classes": n_classes, "history": history,
                   "final_val_acc": history[-1]["val_acc"]}


def main() -> int:
    if is_done("04_subpop_classify"):
        log.info("skip — done"); return 0
    src = DATA / "processed" / "scrna_with_fm.h5ad"
    adata = sc.read_h5ad(src)
    log.info("loaded %s", adata.shape)

    refined_clustering(adata)
    markers = find_markers(adata)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    markers.to_csv(RESULTS / "tables" / "cluster_markers.csv", index=False)
    log.info("markers -> %s", RESULTS / "tables" / "cluster_markers.csv")

    # MLP classifier (TRAINING #1)
    X = adata.obsm["X_fm"].astype(np.float32)
    y = adata.obs["subpop"].astype("category").cat.codes.values.astype(np.int64)
    model, info = train_classifier(X, y)

    (MODELS / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "info": info},
               MODELS / "checkpoints" / "subpop_classifier.pt")
    (RESULTS / "subpop").mkdir(parents=True, exist_ok=True)
    (RESULTS / "subpop" / "training_log.json").write_text(json.dumps(info, indent=2))
    log.info("classifier saved.  val_acc=%.4f", info["final_val_acc"])

    out = DATA / "processed" / "scrna_subpops.h5ad"
    adata.write_h5ad(out)
    log.info("wrote %s", out)
    mark_done("04_subpop_classify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
