"""Map microarray probe IDs to HGNC gene symbols using GEO platform annotations."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

# Module-level cache (built lazily) — keyed by GPL accession.
_PROBE2GENE_CACHE: dict[str, dict[str, str]] = {}


def load_probe_to_gene(annot_path: Path | str) -> dict[str, str]:
    """Parse a GEO GPL.annot.gz file → {probe_id: gene_symbol}.

    SOFT annotation format:
        ^Annotation = GPL3921
        ...header lines...
        #ID = ID
        #Gene symbol = Entrez Gene symbol
        ...
        !platform_table_begin
        ID	Gene title	Gene symbol	...
        1007_s_at	discoidin domain receptor tyrosine kinase 1	DDR1	...
        ...
        !platform_table_end
    """
    annot_path = Path(annot_path)
    if str(annot_path) in _PROBE2GENE_CACHE:
        return _PROBE2GENE_CACHE[str(annot_path)]

    op = gzip.open if str(annot_path).endswith(".gz") else open
    with op(annot_path, "rt", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    # locate table start/end
    try:
        i0 = next(i for i, ln in enumerate(lines) if ln.strip() == "!platform_table_begin")
        i1 = next(i for i, ln in enumerate(lines) if ln.strip() == "!platform_table_end")
    except StopIteration:
        raise RuntimeError(f"no platform_table markers in {annot_path}")

    header = lines[i0 + 1].rstrip("\n").split("\t")
    try:
        id_col = header.index("ID")
    except ValueError:
        id_col = 0
    # Prefer "Gene symbol"; fall back to "Symbol" or "GENE_SYMBOL"
    gene_col = None
    for cand in ("Gene symbol", "Gene Symbol", "Symbol", "GENE_SYMBOL", "ILMN_Gene"):
        if cand in header:
            gene_col = header.index(cand); break
    if gene_col is None:
        raise RuntimeError(f"no gene-symbol column in {annot_path}; header={header[:10]}")

    out: dict[str, str] = {}
    for ln in lines[i0 + 2 : i1]:
        parts = ln.rstrip("\n").split("\t")
        if len(parts) <= max(id_col, gene_col):
            continue
        pid = parts[id_col].strip()
        sym = parts[gene_col].strip()
        if pid and sym and sym != "-" and "///" not in sym:  # skip ambiguous multi-gene probes
            out[pid] = sym.upper()

    _PROBE2GENE_CACHE[str(annot_path)] = out
    return out


def probe_df_to_gene_df(probe_df: pd.DataFrame, probe2gene: dict[str, str],
                       aggfunc: str = "max") -> pd.DataFrame:
    """Collapse a (samples x probes) DataFrame to (samples x genes).

    aggfunc: how to combine multiple probes for the same gene ('max' / 'mean').
    """
    mapped_arr = np.array([probe2gene.get(str(p)) for p in probe_df.columns])
    keep = np.array([m is not None for m in mapped_arr])
    sub = probe_df.loc[:, keep]
    sub.columns = mapped_arr[keep]
    # collapse multiple probes per gene
    if aggfunc == "max":
        out = sub.T.groupby(level=0).max().T
    elif aggfunc == "mean":
        out = sub.T.groupby(level=0).mean().T
    else:
        raise ValueError(f"unknown aggfunc {aggfunc!r}")
    return out
