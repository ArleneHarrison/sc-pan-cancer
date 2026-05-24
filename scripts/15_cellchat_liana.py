"""Stage 15 — cell-cell communication analysis (CellChat-equivalent in Python via liana).

For each cancer, compute ligand-receptor interactions among the top 8 subpopulations
(based on meta-analysis prognostic strength), using liana's rank_aggregate method
(uses CellChatDB + CellPhoneDB + others).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans","Arial"],
    "font.size": 9, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

HCC = Path("/media/z/data_Ext4/sc_RNA")
LUAD = Path("/media/z/data_Ext4/sc_RNA_luad")
OUT = HCC / "results" / "publication"
OUT.mkdir(parents=True, exist_ok=True)
C_HCC = "#3b6ea5"; C_LUAD = "#d97757"


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


def run_liana_for_cancer(root: Path, name: str, top_k_subpops: int = 8):
    """Run liana-py rank_aggregate; subset to star subpops for tractability."""
    import liana
    from liana.method import rank_aggregate

    a = sc.read_h5ad(root / "data" / "processed" / "scrna_subpops.h5ad")
    # Identify star subpops by meta z-score
    meta = pd.read_csv(root / "results" / "survival" / "meta_analysis.csv")
    star = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(top_k_subpops)
    star_subpops = star["feature"].str.replace("prop__","").tolist()
    keep_mask = a.obs["subpop"].astype(str).isin(star_subpops)
    a_sub = a[keep_mask].copy()
    print(f"  {name}: subset to {a_sub.n_obs} cells ({a_sub.obs['subpop'].nunique()} subpops)")

    # Need .raw on adata for liana (log-normalized counts)
    if a_sub.raw is None:
        # Use X if it's already log-normalized
        a_sub.raw = a_sub
    a_sub.obs["subpop"] = a_sub.obs["subpop"].astype(str)

    # Run liana with consensus method
    try:
        rank_aggregate(a_sub, groupby="subpop", resource_name="consensus", verbose=False,
                        expr_prop=0.1, min_cells=10, return_all_lrs=False)
    except Exception as e:
        print(f"  rank_aggregate failed: {e}; trying with cellchat resource")
        try:
            rank_aggregate(a_sub, groupby="subpop", resource_name="cellchatdb", verbose=False)
        except Exception as e2:
            print(f"  cellchatdb also failed: {e2}")
            return None
    return a_sub


def fig_liana_dotplot(a_sub, root: Path, name: str):
    import liana
    if "liana_res" not in a_sub.uns:
        print(f"  no liana_res in {name} — skipping")
        return
    lr = a_sub.uns["liana_res"]
    print(f"  {name}: liana_res shape {lr.shape}  cols={list(lr.columns)[:6]}")

    # Pick top 30 ligand-receptor pairs by magnitude (specificity_rank low = more specific)
    rank_col = next((c for c in ["magnitude_rank","specificity_rank","interaction_score"]
                      if c in lr.columns), lr.columns[-1])
    sort_asc = "rank" in rank_col.lower()  # ranks are sorted ascending
    top = lr.sort_values(rank_col, ascending=sort_asc).head(40)

    # Make a dotplot: x=source, y=ligand_receptor pair, color=magnitude, size=expr_prop
    fig, ax = plt.subplots(figsize=(11, 9))
    src_col = next((c for c in ["source","source_celltype","ligand_complex"] if c in lr.columns), None)
    tgt_col = next((c for c in ["target","target_celltype","receptor_complex"] if c in lr.columns), None)
    lig_col = next((c for c in ["ligand_complex","ligand","ligand_symbol"] if c in lr.columns), None)
    rec_col = next((c for c in ["receptor_complex","receptor","receptor_symbol"] if c in lr.columns), None)

    if src_col is None or tgt_col is None or lig_col is None or rec_col is None:
        # Fallback: a simple heatmap if columns differ
        ax.text(0.5, 0.5, f"liana columns unexpected:\n{list(lr.columns)}",
                ha="center", transform=ax.transAxes, fontsize=8)
        ax.axis("off")
    else:
        top["LR_pair"] = top[lig_col].astype(str) + " → " + top[rec_col].astype(str)
        top["src_tgt"] = top[src_col].astype(str) + " → " + top[tgt_col].astype(str)
        # Plot
        magnitude_col = next((c for c in ["magnitude","lr_means","interaction_score","expr_prod"] if c in top.columns), None)
        if magnitude_col is None:
            magnitude_col = top.select_dtypes("number").columns[0]
        from scipy.stats import rankdata
        size = (rankdata(top[magnitude_col].abs()) / len(top)) * 200 + 20
        sc_plot = ax.scatter(top["src_tgt"], top["LR_pair"], c=top[magnitude_col],
                              s=size, cmap="viridis", edgecolor="black", linewidth=0.3)
        plt.colorbar(sc_plot, ax=ax, label=magnitude_col, fraction=0.03)
        ax.tick_params(axis="x", rotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
        ax.set_title(f"{name} — top 40 ligand-receptor interactions among 8 prognostic subpops",
                     fontsize=10)
    plt.tight_layout()
    color = C_HCC if name=="HCC" else C_LUAD
    save(fig, f"figS16_liana_{name.lower()}")


def main():
    print("==Stage 15: liana cell-cell communication==")
    for root, name in [(HCC, "HCC"), (LUAD, "LUAD")]:
        print(f"-- {name} --")
        try:
            a_sub = run_liana_for_cancer(root, name)
            if a_sub is not None:
                fig_liana_dotplot(a_sub, root, name)
        except Exception as e:
            import traceback
            print(f"FAIL {name}: {e}\n{traceback.format_exc()}")
    print("==done==")


if __name__ == "__main__":
    main()
