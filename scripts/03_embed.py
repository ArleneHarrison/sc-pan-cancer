"""Stage 03 — Foundation-model embedding.

Reads:   data/processed/scrna_integrated.h5ad
Writes:  data/processed/scrna_with_fm.h5ad  (with .obsm['X_fm'])
"""

from __future__ import annotations

import os
import sys

import scanpy as sc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.fm import embed
from src.utils import DATA, is_done, mark_done, setup_logging

log = setup_logging("03_embed")


def main() -> int:
    if is_done("03_embed"):
        log.info("skip — done"); return 0
    src = DATA / "processed" / "scrna_integrated.h5ad"
    adata = sc.read_h5ad(src)
    log.info("loaded %s", adata.shape)

    embed(adata)
    log.info("FM method: %s, embed shape: %s", adata.uns.get("fm_method"), adata.obsm["X_fm"].shape)

    # Standard neighbor graph + UMAP on the FM embedding.
    sc.pp.neighbors(adata, use_rep="X_fm", n_neighbors=30)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, resolution=1.0, key_added="leiden_base")

    out = DATA / "processed" / "scrna_with_fm.h5ad"
    adata.write_h5ad(out)
    log.info("wrote %s", out)
    mark_done("03_embed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
