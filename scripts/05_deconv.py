"""Stage 05 — vectorized sparse pseudobulk + DeconvMLP + apply to bulk.

Vectorized pseudobulk: assemble an  (n_bulks, n_cells)  sparse weight matrix
W, then  X_pb = W @ counts.   This is ~100x faster than a Python loop and
keeps memory under control because counts stays sparse.
"""

from __future__ import annotations

import gzip
import os
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.models import DeconvMLP
from src.utils import DATA, MODELS, RESULTS, is_done, mark_done, setup_logging

log = setup_logging("05_deconv")


# ----------------------- vectorized sparse pseudobulks -----------------------
def make_pseudobulks_sparse(adata, n: int = 3000,
                            min_cells: int = 50, max_cells: int = 500, seed: int = 0):
    rng = np.random.default_rng(seed)
    counts = adata.layers["counts"]
    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    n_cells, n_genes = counts.shape
    subs = adata.obs["subpop"].astype(str).values
    classes = np.array(sorted(np.unique(subs)))
    cls_idx = {c: np.where(subs == c)[0] for c in classes}

    log.info("simulating %d pseudobulks (n_cells=%d, n_genes=%d, n_classes=%d)",
             n, n_cells, n_genes, len(classes))

    # Build weight matrix W (n x n_cells) as COO, then X_pb = W @ counts.
    rows, cols, w = [], [], []
    Y = np.zeros((n, len(classes)), dtype=np.float32)

    for i in range(n):
        k = int(rng.integers(min_cells, max_cells))
        alpha = rng.uniform(0.3, 1.5, size=len(classes))
        props = rng.dirichlet(alpha)
        per_cls = np.maximum((props * k).astype(int), 0)
        chosen = []
        for j, c in enumerate(classes):
            idx_pool = cls_idx[c]
            if len(idx_pool) == 0 or per_cls[j] == 0: continue
            chosen.append(rng.choice(idx_pool, size=per_cls[j], replace=True))
        if not chosen: continue
        chosen = np.concatenate(chosen)
        rows.extend([i] * len(chosen))
        cols.extend(chosen.tolist())
        w.extend([1.0] * len(chosen))
        # Re-derive actual proportions from selection.
        sel_subs = subs[chosen]
        for j, c in enumerate(classes):
            Y[i, j] = (sel_subs == c).sum() / len(chosen)

    W = sp.coo_matrix((w, (rows, cols)), shape=(n, n_cells)).tocsr()
    X_pb_sparse = W @ counts                # (n, n_genes), still sparse
    # cpm-like normalization + log1p
    X_pb = X_pb_sparse.toarray()
    row_sums = X_pb.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    X_pb = np.log1p(X_pb / row_sums * 1e6).astype(np.float32)
    log.info("pseudobulks ready: %s", X_pb.shape)
    return X_pb, Y, classes


# ----------------------- training -----------------------
def train_deconv(X, Y, device="cuda:1", epochs=80, batch_size=64):
    if not torch.cuda.is_available():
        device = "cpu"
    if device.startswith("cuda") and int(device.split(":")[1]) >= torch.cuda.device_count():
        device = "cuda:0"

    n_genes, n_sub = X.shape[1], Y.shape[1]
    perm = np.random.default_rng(0).permutation(len(X))
    cut = int(0.85 * len(X))
    tr, va = perm[:cut], perm[cut:]
    dl_tr = DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(Y[tr])),
                       batch_size=batch_size, shuffle=True)
    dl_va = DataLoader(TensorDataset(torch.from_numpy(X[va]), torch.from_numpy(Y[va])),
                       batch_size=256)
    model = DeconvMLP(n_genes, n_sub).to(device)
    # smaller LR + warmup; with the new HVG-only input this should converge
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3,
                                                 epochs=epochs, steps_per_epoch=len(dl_tr),
                                                 pct_start=0.1)

    history = []
    best_rmse = float("inf"); patience = 12; bad = 0; best_state = None
    for ep in range(epochs):
        model.train(); tl = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            # MSE on simplex + small KL term — MSE gives stronger gradient than
            # KL alone for sparse Dirichlet targets and avoids collapse.
            mse_loss = F.mse_loss(pred, yb)
            kl_loss = F.kl_div((pred + 1e-8).log(), yb + 1e-8, reduction="batchmean")
            loss = mse_loss + 0.1 * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item() * xb.size(0)
        tl /= len(tr)
        model.eval(); se = 0.0
        with torch.no_grad():
            for xb, yb in dl_va:
                pred = model(xb.to(device))
                se += ((pred.cpu() - yb) ** 2).sum().item()
        rmse = (se / (len(va) * n_sub)) ** 0.5
        history.append({"epoch": ep+1, "kl": tl, "rmse": rmse})
        log.info("ep %02d  KL %.4f  RMSE %.4f", ep+1, tl, rmse)
        if rmse < best_rmse - 1e-4:
            best_rmse = rmse; best_state = {k: v.detach().cpu().clone()
                                            for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                log.info("early stop @ ep %d (best RMSE %.4f)", ep+1, best_rmse); break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_rmse


# ----------------------- bulk loaders -----------------------
def _read_tsv_gz(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, sep="\t", index_col=0)


def load_tcga() -> pd.DataFrame | None:
    """TCGA HiSeqV2: log2(norm_count+1), HGNC symbols.  Returns samples x genes."""
    f = DATA / "bulk" / "tcga_lihc" / "expression.tsv.gz"
    if not f.exists(): return None
    df = _read_tsv_gz(f)
    return df.T


def load_icgc() -> pd.DataFrame | None:
    """ICGC LIRI-JP exp_seq.tsv.gz is long-format (donor, gene, raw_read_count)."""
    f = DATA / "bulk" / "icgc_liri" / "exp_seq.tsv.gz"
    if not f.exists(): return None
    log.info("parsing ICGC exp_seq (long format) ...")
    df = pd.read_csv(f, sep="\t", usecols=["icgc_donor_id", "gene_id", "normalized_read_count"])
    pivot = df.pivot_table(index="icgc_donor_id", columns="gene_id",
                           values="normalized_read_count", aggfunc="mean")
    return np.log1p(pivot.fillna(0))


def _read_series_matrix(f: Path) -> pd.DataFrame | None:
    """Parse a GEO series_matrix.txt.gz body → samples x probes DataFrame."""
    if not f.exists(): return None
    with gzip.open(f, "rt") as fh:
        lines = fh.readlines()
    try:
        i0 = lines.index("!series_matrix_table_begin\n")
        i1 = lines.index("!series_matrix_table_end\n")
    except ValueError:
        return None
    body = "".join(lines[i0+1:i1])
    df = pd.read_csv(StringIO(body), sep="\t", index_col=0)
    return df.T  # samples x probes


def load_gse14520() -> pd.DataFrame | None:
    """GSE14520 → samples x HGNC genes (probe IDs collapsed via GPL3921 annot)."""
    from src.probemap import load_probe_to_gene, probe_df_to_gene_df
    f = DATA / "bulk" / "gse14520" / "matrix_gpl3921.txt.gz"
    annot = DATA / "platform" / "GPL3921.annot.gz"
    probe_df = _read_series_matrix(f)
    if probe_df is None: return None
    if not annot.exists():
        log.warning("GPL3921 annotation missing — returning probe-level (deconv will skip)"); return probe_df
    p2g = load_probe_to_gene(annot)
    gene_df = probe_df_to_gene_df(probe_df, p2g, aggfunc="max")
    log.info("GSE14520: %d probes → %d genes (HGNC, via GPL3921)", probe_df.shape[1], gene_df.shape[1])
    return gene_df


def load_gse76427() -> pd.DataFrame | None:
    """GSE76427 → samples x HGNC genes (probe IDs collapsed via GPL10558 annot)."""
    from src.probemap import load_probe_to_gene, probe_df_to_gene_df
    f = DATA / "bulk" / "gse76427" / "matrix.txt.gz"
    annot = DATA / "platform" / "GPL10558.annot.gz"
    probe_df = _read_series_matrix(f)
    if probe_df is None: return None
    if not annot.exists():
        log.warning("GPL10558 annotation missing"); return probe_df
    p2g = load_probe_to_gene(annot)
    gene_df = probe_df_to_gene_df(probe_df, p2g, aggfunc="max")
    log.info("GSE76427: %d probes → %d genes (HGNC, via GPL10558)", probe_df.shape[1], gene_df.shape[1])
    return gene_df


def predict_compositions(model, classes, bulks: dict, gene_order: list[str]):
    n_genes = len(gene_order)
    gene_to_idx = {g: i for i, g in enumerate(gene_order)}
    device = next(model.parameters()).device
    rows = []
    for cohort, df in bulks.items():
        if df is None or df.empty:
            log.warning("%s: empty", cohort); continue
        # Determine gene columns intersection.
        col_names = [str(c) for c in df.columns]
        df.columns = col_names
        common = [g for g in gene_order if g in df.columns]
        coverage = len(common) / n_genes
        log.info("%s: gene coverage %.1f%% (%d/%d)", cohort, 100*coverage, len(common), n_genes)
        if coverage < 0.10:
            log.warning("%s: coverage too low — skipping", cohort); continue

        X = df[common].fillna(0).astype(np.float32).values
        # GSE14520 is already log-transformed Affy; TCGA HiSeqV2 is log2(x+1);
        # ICGC was log1p(normalized).  All roughly log-scale → safe to pass through.
        Xfull = np.zeros((X.shape[0], n_genes), dtype=np.float32)
        for j, g in enumerate(common):
            Xfull[:, gene_to_idx[g]] = X[:, j]

        with torch.no_grad():
            preds = model(torch.from_numpy(Xfull).to(device)).cpu().numpy()
        for sample, p in zip(df.index, preds):
            row = {"cohort": cohort, "sample": sample, "gene_coverage": coverage}
            row.update({f"prop__{c}": float(v) for c, v in zip(classes, p)})
            rows.append(row)
    return pd.DataFrame(rows)


def select_marker_genes(adata, top_per_cluster: int = 60, fallback_hvgs: int = 3000):
    """Use the union of top markers per subpopulation as the deconv input feature set.

    Falls back to top HVGs if marker info missing.
    """
    if "rank_genes_groups" in adata.uns:
        groups = adata.obs["subpop"].astype("category").cat.categories
        chosen = set()
        for g in groups:
            names = adata.uns["rank_genes_groups"]["names"][g]
            chosen.update(list(names[:top_per_cluster]))
        chosen = [g for g in chosen if g in adata.var_names]
        log.info("selected %d marker genes (union of top-%d per subpop)",
                 len(chosen), top_per_cluster)
        return chosen
    elif "highly_variable" in adata.var.columns:
        hvg = adata.var.index[adata.var.highly_variable].tolist()
        log.info("rank_genes_groups missing — using %d HVGs", len(hvg))
        return hvg
    else:
        # last resort: top by variance
        from scanpy.preprocessing import highly_variable_genes
        log.info("computing %d HVGs as last resort", fallback_hvgs)
        highly_variable_genes(adata, n_top_genes=fallback_hvgs, flavor="seurat")
        return adata.var.index[adata.var.highly_variable].tolist()


def main() -> int:
    if is_done("05_deconv"):
        log.info("skip"); return 0

    adata = sc.read_h5ad(DATA / "processed" / "scrna_subpops.h5ad")
    log.info("scRNA %s, n_subpops=%d", adata.shape, adata.obs["subpop"].nunique())

    # Restrict to marker genes (union across subpops) to make deconv tractable.
    feat_genes = select_marker_genes(adata, top_per_cluster=60)
    adata_feat = adata[:, feat_genes].copy()
    log.info("feature-subset adata: %s", adata_feat.shape)

    X, Y, classes = make_pseudobulks_sparse(adata_feat, n=3000)
    np.savez_compressed(DATA / "processed" / "pseudobulks.npz", X=X, Y=Y, classes=classes)

    model, hist, best_rmse = train_deconv(X, Y)
    (MODELS / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(classes),
                "gene_order": feat_genes, "history": hist,
                "best_rmse": best_rmse},
               MODELS / "checkpoints" / "deconv_mlp.pt")

    bulks = {"tcga_lihc": load_tcga(), "icgc_liri": load_icgc(),
             "gse14520": load_gse14520(), "gse76427": load_gse76427()}
    comp = predict_compositions(model, classes, bulks, feat_genes)
    out = DATA / "processed" / "bulk_compositions.parquet"
    comp.to_parquet(out, index=False)
    log.info("bulk_compositions -> %s (%d rows)", out, len(comp))
    mark_done("05_deconv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
