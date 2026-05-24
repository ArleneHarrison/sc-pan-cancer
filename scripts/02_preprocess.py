"""scRNA-seq preprocessing — robust single-pass loader.

Memory:  ~30 GB peak when loading 25k genes x 72k cells dense, drops back
         to ~3 GB after sparse conversion.  Server has 125 GB so fine.

Strategy: load with pandas once (no chunking — was buggy), transpose, sparsify.
"""

from __future__ import annotations

import gc
import gzip
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata import AnnData

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.utils import DATA, is_done, mark_done, setup_logging

log = setup_logging("02_preprocess")
sc.settings.verbosity = 1


def load_gse149614() -> AnnData:
    p = DATA / "scrna" / "GSE149614"
    counts_f = p / "counts.txt.gz"
    meta_f   = p / "metadata.txt.gz"

    # Inspect header to decide whether first column is gene-name header or empty.
    with gzip.open(counts_f, "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
    # Count fields in the first data row to see how many columns the data has.
    with gzip.open(counts_f, "rt") as fh:
        fh.readline()
        first_data = fh.readline().rstrip("\n").split("\t")
    log.info("header fields=%d, first-data fields=%d", len(header), len(first_data))
    # data_cols = first_data - 1 (subtract gene-name col).  Match against header.
    n_cells_data = len(first_data) - 1
    if len(header) == n_cells_data + 1 and header[0] == "":
        cell_ids = header[1:]
    elif len(header) == n_cells_data:
        cell_ids = header[:]
    else:
        # mismatch — trust data row count; use however many header tokens fit
        log.warning("header/data column mismatch — using min")
        cell_ids = header[-n_cells_data:]
    log.info("inferred cells: %d", len(cell_ids))

    # Single-pass load.  Genes (rows) x cells (cols), index = gene names.
    # NOTE: do NOT pass dtype= here — it would try to coerce the gene-name
    # index column to float and crash on symbols like 'RP11-34P13.7'.
    log.info("loading dense counts (will take ~3-5 min, ~15 GB peak) ...")
    df = pd.read_csv(counts_f, sep="\t", header=None, skiprows=1,
                     index_col=0, low_memory=False)
    log.info("  raw shape (genes x cells): %s, dtypes: %s",
             df.shape, df.dtypes.value_counts().to_dict())

    # Align cells: take min, drop extras.
    n_cells = min(df.shape[1], len(cell_ids))
    df = df.iloc[:, :n_cells]
    cell_ids = cell_ids[:n_cells]
    gene_names = df.index.tolist()

    # Convert to sparse CSR while transposing to cells x genes (float32).
    log.info("converting to sparse (cells x genes) ...")
    X = sp.csr_matrix(df.values.T.astype(np.float32))
    del df; gc.collect()
    log.info("  sparse: %s nnz=%d (%.2f%%)", X.shape, X.nnz,
             100*X.nnz/(X.shape[0]*X.shape[1]))

    # Metadata
    meta = pd.read_csv(meta_f, sep="\t", index_col=0)
    cell_to_meta = pd.Series(range(len(cell_ids)), index=cell_ids)
    have_meta = meta.index.intersection(cell_ids)
    log.info("metadata rows matching cells: %d / %d", len(have_meta), len(cell_ids))
    meta = meta.reindex(cell_ids).infer_objects()

    adata = AnnData(X=X, obs=meta, var=pd.DataFrame(index=gene_names))
    adata.obs["dataset"] = "GSE149614"
    # 'sample' is the column the GSE149614 authors used.
    if "sample" in adata.obs.columns:
        adata.obs["batch"] = adata.obs["sample"].astype(str)
    else:
        adata.obs["batch"] = pd.Series(adata.obs_names, index=adata.obs_names).str.split("_").str[0].values
    log.info("GSE149614 final: %s", adata.shape)
    return adata


def qc_filter(adata: AnnData) -> AnnData:
    adata.var["mt"] = adata.var_names.str.startswith(("MT-", "Mt-", "mt-"))
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True,
                               percent_top=None, log1p=False)
    n0 = adata.n_obs
    keep = ((adata.obs.n_genes_by_counts >= 200) &
            (adata.obs.n_genes_by_counts <= 6000) &
            (adata.obs.pct_counts_mt <= 20))
    adata = adata[keep.values].copy()
    log.info("QC: %d -> %d cells", n0, adata.n_obs)
    sc.pp.filter_genes(adata, min_cells=10)
    log.info("after gene filter: %s", adata.shape)
    return adata


def maybe_subsample(adata: AnnData, max_cells: int = 60000, seed: int = 0) -> AnnData:
    if adata.n_obs <= max_cells:
        return adata
    log.info("subsampling %d -> %d cells", adata.n_obs, max_cells)
    rng = np.random.default_rng(seed)
    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        keep = []
        per_batch = max_cells // adata.obs["batch"].nunique()
        for b, grp in adata.obs.groupby("batch", observed=True):
            idx_pool = np.where(adata.obs["batch"].values == b)[0]
            chosen = rng.choice(idx_pool, size=min(per_batch, len(idx_pool)), replace=False)
            keep.extend(chosen.tolist())
        return adata[keep].copy()
    idx = rng.choice(adata.n_obs, size=max_cells, replace=False)
    return adata[idx].copy()


def main() -> int:
    if is_done("02_preprocess"):
        log.info("skip"); return 0
    log.info("=" * 70 + "\nStage 02 — preprocess\n" + "=" * 70)

    adata = load_gse149614()
    adata = qc_filter(adata)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata = maybe_subsample(adata, max_cells=60000)

    out = DATA / "processed" / "scrna_integrated.h5ad"
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out, compression="gzip")
    log.info("wrote %s : %s", out, adata.shape)
    mark_done("02_preprocess")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
