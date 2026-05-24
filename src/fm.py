"""Foundation-model embedding for single-cell RNA-seq.

Primary path:   Geneformer v2 with DataParallel across all available GPUs.
Fallback path:  scanpy HVG + PCA + harmony (used when Geneformer fails to
                load or fails on gene-ID mapping).

Both write a dense (n_cells, D) matrix to AnnData.obsm['X_fm'].
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
from anndata import AnnData

log = logging.getLogger(__name__)

GENEFORMER_REPO = "ctheodoris/Geneformer"


def embed(adata: AnnData, batch_size: int = 32) -> AnnData:
    """Embed cells via Geneformer (multi-GPU); fall back to PCA+harmony on failure."""
    try:
        _embed_geneformer_multi_gpu(adata, batch_size=batch_size)
        adata.uns["fm_method"] = "geneformer-v2-multigpu"
    except Exception as e:
        log.warning("Geneformer path failed (%s) — falling back to PCA+harmony", e)
        _embed_pca_harmony(adata)
        adata.uns["fm_method"] = "pca-harmony-fallback"
    return adata


def _embed_geneformer_multi_gpu(adata: AnnData, batch_size: int) -> None:
    """Geneformer inference shared across all visible CUDA devices via DataParallel."""
    from transformers import AutoModel
    from huggingface_hub import snapshot_download

    repo_dir = Path(snapshot_download(repo_id=GENEFORMER_REPO))

    # ---- 1. Tokenize the AnnData via Geneformer's TranscriptomeTokenizer ----
    import sys as _sys
    _sys.path.insert(0, str(repo_dir))
    from geneformer import TranscriptomeTokenizer  # type: ignore

    # Geneformer expects var['ensembl_id'] — if our var_names look like HGNC
    # symbols we copy them as ensembl_id (the tokenizer simply matches against
    # its dictionary; symbols that don't match are dropped silently).
    if "ensembl_id" not in adata.var.columns:
        adata.var["ensembl_id"] = adata.var_names
    if "n_counts" not in adata.obs.columns:
        adata.obs["n_counts"] = (adata.layers["counts"] if "counts" in adata.layers
                                 else adata.X).sum(1)

    proj = Path(os.environ.get("SC_RNA_PROJ", "/media/z/data_Ext4/sc_RNA"))
    in_dir = proj / "data/interim/_for_token"
    out_dir = proj / "data/interim/_tokenized"
    in_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    h5ad_path = in_dir / "input.h5ad"
    adata_to_token = adata.copy()
    # Restore raw counts for tokenization (TranscriptomeTokenizer wants raw counts in .X).
    if "counts" in adata.layers:
        adata_to_token.X = adata.layers["counts"]
    adata_to_token.write_h5ad(h5ad_path)

    tokenizer = TranscriptomeTokenizer(custom_attr_name_dict={"cell_id": "cell_id"},
                                       nproc=4)
    tokenizer.tokenize_data(in_dir, out_dir, file_format="h5ad",
                            output_prefix="cells")

    from datasets import load_from_disk
    tok_ds_path = out_dir / "cells.dataset"
    tok_ds = load_from_disk(str(tok_ds_path))
    log.info("tokenized: %d cells", len(tok_ds))

    # ---- 2. Load model & wrap with DataParallel across all GPUs ----
    n_gpus = torch.cuda.device_count()
    base_device = torch.device("cuda:0")
    model = AutoModel.from_pretrained(
        str(repo_dir), torch_dtype=torch.float16,
        attn_implementation="sdpa",
    ).to(base_device).eval()
    if n_gpus > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(n_gpus)))
        log.info("DataParallel on %d GPUs", n_gpus)
    # DataParallel splits batch dim — so use a larger effective batch.
    eff_batch = batch_size * max(1, n_gpus)

    # ---- 3. Batched inference, mean-pool, append to obsm ----
    embeds = []
    with torch.no_grad():
        for i in range(0, len(tok_ds), eff_batch):
            batch = tok_ds[i : i + eff_batch]
            # batch["input_ids"] is a list of lists of varying length.  Pad to max.
            max_len = max(len(x) for x in batch["input_ids"])
            ids = torch.zeros(len(batch["input_ids"]), max_len, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, seq in enumerate(batch["input_ids"]):
                ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[r, :len(seq)] = 1
            ids = ids.to(base_device); mask = mask.to(base_device)
            out = model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (out * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            embeds.append(pooled.float().cpu().numpy())
            if (i // eff_batch) % 20 == 0:
                log.info("  geneformer  %d / %d", i + eff_batch, len(tok_ds))
    adata.obsm["X_fm"] = np.concatenate(embeds, axis=0)
    log.info("X_fm: %s", adata.obsm["X_fm"].shape)


def _embed_pca_harmony(adata: AnnData, n_pcs: int = 50) -> None:
    """Robust fallback: HVG -> PCA -> harmony on batch.

    Preserves log-normalized adata.X by doing scaling/PCA on a COPY.
    """
    if "log1p" not in adata.uns:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    # 'seurat' flavor expects log-normalized data (matches our pipeline).
    sc.pp.highly_variable_genes(
        adata, n_top_genes=3000, flavor="seurat",
        batch_key=("batch" if "batch" in adata.obs and adata.obs["batch"].nunique() > 1 else None),
    )
    # PCA on a scaled copy so we don't destroy log-normalized X.
    work = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(work, max_value=10)
    sc.tl.pca(work, n_comps=min(n_pcs, work.n_vars - 1))

    pca = work.obsm["X_pca"]   # always (n_cells, n_pcs)
    adata.obsm["X_pca"] = pca

    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        try:
            import harmonypy
            ho = harmonypy.run_harmony(pca, adata.obs, "batch", max_iter_harmony=20)
            Z = ho.Z_corr
            # Defensive: harmonypy versions disagree on orientation.
            if Z.ndim == 2 and Z.shape == (adata.n_obs, pca.shape[1]):
                Zout = Z
            elif Z.ndim == 2 and Z.shape == (pca.shape[1], adata.n_obs):
                Zout = Z.T
            else:
                raise ValueError(f"unexpected harmony Z_corr shape {Z.shape}")
            adata.obsm["X_fm"] = Zout
            log.info("harmony OK, X_fm shape %s", Zout.shape)
        except Exception as e:
            log.warning("harmony failed (%s) — using raw PCA", e)
            adata.obsm["X_fm"] = pca
    else:
        adata.obsm["X_fm"] = pca
    log.info("PCA+harmony fallback done.  X_fm shape %s", adata.obsm["X_fm"].shape)
