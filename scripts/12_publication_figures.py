"""Stage 12 — publication-grade figures for Genome Medicine submission.

Generates 7 main figures + 3 supplementary figures at 300 DPI (PNG) and PDF.
Uses both HCC (/media/z/data_Ext4/sc_RNA) and LUAD (/media/z/data_Ext4/sc_RNA_luad).

Run:
    python scripts/12_publication_figures.py
Output:
    /media/z/data_Ext4/sc_RNA/results/publication/  (PNG + PDF)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

# Global style — publication standards
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 13,
    "pdf.fonttype": 42,   # editable in Illustrator
    "ps.fonttype": 42,
})

HCC = Path("/media/z/data_Ext4/sc_RNA")
LUAD = Path("/media/z/data_Ext4/sc_RNA_luad")
OUT = HCC / "results" / "publication"
OUT.mkdir(parents=True, exist_ok=True)

# Coordinated colors
C_HCC = "#3b6ea5"
C_LUAD = "#d97757"
C_PROTECT = "#2ca02c"
C_ADVERSE = "#d62728"
C_NEUTRAL = "#7f7f7f"


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}.png + .pdf")


# =============================================================================
# Fig 1: Study design + framework schematic
# =============================================================================
def fig1_schematic():
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")

    def box(x, y, w, h, label, color, fontsize=9, fontweight="bold"):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                            facecolor=color, edgecolor="black", linewidth=1.0)
        ax.add_patch(b)
        ax.text(x+w/2, y+h/2, label, ha="center", va="center",
                fontsize=fontsize, fontweight=fontweight)

    def arrow(x1, y1, x2, y2, label=None):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="->",
                     mutation_scale=18, color="black", linewidth=1.4))
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.12, label, ha="center", fontsize=7, style="italic")

    # Layer 1: input data
    box(0.2, 5.5, 2.2, 1.0,
        "HCC scRNA-seq\nGSE149614\n(55,100 cells)", "#e1ecf4", 8)
    box(0.2, 0.5, 2.2, 1.0,
        "LUAD scRNA-seq\nGSE131907\n(44,194 cells)", "#fce7df", 8)

    # Layer 2: embedding + classifier
    box(3.0, 5.5, 2.2, 1.0,
        "PCA + Harmony\nembedding (50d)\n+ MLP classifier", C_HCC, 8)
    ax.text(4.1, 6.7, "Training #1: MLP", ha="center", fontsize=7, color=C_HCC, style="italic")
    box(3.0, 0.5, 2.2, 1.0,
        "PCA + Harmony\nembedding (50d)\n+ MLP classifier", C_LUAD, 8)
    ax.text(4.1, 0.3, "Training #1: MLP", ha="center", fontsize=7, color=C_LUAD, style="italic")
    arrow(2.4, 6.0, 3.0, 6.0)
    arrow(2.4, 1.0, 3.0, 1.0)

    # Layer 3: subpopulations
    box(5.8, 5.5, 1.8, 1.0, "33 subpops\nLeiden res=1.6", "#cfe2d4", 8)
    box(5.8, 0.5, 1.8, 1.0, "32 subpops\nLeiden res=1.6", "#cfe2d4", 8)
    arrow(5.2, 6.0, 5.8, 6.0)
    arrow(5.2, 1.0, 5.8, 1.0)

    # Layer 4: deconv + bulk
    box(5.8, 3.4, 1.8, 0.9,
        "Marker-restricted\nDeconvMLP", "#e8d4f0", 8)
    ax.text(6.7, 3.15, "Training #2: Deconv", ha="center", fontsize=7, color="#7e3a9f", style="italic")
    arrow(6.7, 5.5, 6.7, 4.3)
    arrow(6.7, 1.5, 6.7, 3.4)

    # Layer 5: bulk cohorts
    bulk_labels = ["TCGA-LIHC\n(n=423)", "GSE14520\n(n=445)", "GSE76427\n(n=167)"]
    for i, lab in enumerate(bulk_labels):
        box(7.9, 5.4 - i*0.6, 1.5, 0.5, lab, "#fff2cc", 7, "normal")
    bulk_labels = ["TCGA-LUAD\n(n=520)", "GSE72094\n(n=442)", "GSE68465\n(n=442)"]
    for i, lab in enumerate(bulk_labels):
        box(7.9, 1.4 - i*0.6, 1.5, 0.5, lab, "#fff2cc", 7, "normal")
    # Arrow from deconv to bulk
    arrow(7.6, 3.85, 7.9, 4.6)
    arrow(7.6, 3.85, 7.9, 1.4)

    # Layer 6: survival + cross-cancer
    box(9.7, 5.4, 2.0, 1.0,
        "Cox + meta\n+ CoxNN (Training #3)\nc-index 0.61 / 0.57", "#fdd2c4", 8)
    box(9.7, 0.4, 2.0, 1.0,
        "Cox + meta\n+ CoxNN (Training #3)\nc-index 0.57", "#fdd2c4", 8)
    arrow(9.4, 5.0, 9.7, 5.6)
    arrow(9.4, 1.4, 9.7, 1.0)

    # Cross-cancer comparison block at top middle
    box(4.5, 3.4, 3.6, 0.9,
        "Pan-cancer homology\nJaccard + HR concordance\n16 pairs, 10/16 concordant",
        "#d4e8d4", 8)
    arrow(7.0, 5.5, 6.3, 4.3, label="HCC subpops")
    arrow(7.0, 1.5, 6.3, 3.4, label="LUAD subpops")

    ax.set_title("Fig 1 | Study design & DL framework — single-cell foundations to pan-cancer bulk deconvolution",
                 fontsize=11, fontweight="bold", pad=10)
    save(fig, "fig1_schematic")


# =============================================================================
# Fig 2: DL model architectures (3 trained models)
# =============================================================================
def fig2_architectures():
    """Three-panel model architecture diagram (reviewers love this)."""
    fig = plt.figure(figsize=(15, 9))
    gs = gridspec.GridSpec(3, 1, hspace=0.55)

    def draw_layer(ax, x, y, w, h, label, color, edge="black", fontsize=8):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                            facecolor=color, edgecolor=edge, linewidth=1.0)
        ax.add_patch(b)
        ax.text(x + w/2, y + h/2, label, ha="center", va="center",
                fontsize=fontsize, fontweight="bold")

    def draw_arrow(ax, x1, y1, x2, y2, label=None, color="black", offset=0.15):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                       mutation_scale=14, color=color, linewidth=1.2))
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + offset, label, ha="center",
                    fontsize=7, color=color, style="italic")

    # --- Panel 1: SubpopClassifier (MLP) ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 16); ax.set_ylim(0, 4); ax.axis("off")
    ax.text(0.1, 3.6, "Model 1: SubpopClassifier (MLP)", fontsize=12, fontweight="bold", color=C_HCC)
    ax.text(0.1, 3.2, "Trained per cancer · ~150 k params · AdamW lr 1e-3 · 30 epochs · 85/15 train/val split",
            fontsize=8, style="italic", color="#444")
    # Layers
    layers = [
        (0.3, 1.0, 1.6, 1.4, "Embedding\n(B × 50)", "#dde5f5"),
        (2.4, 1.0, 1.6, 1.4, "Linear\n50 → 256", "#c6d3eb"),
        (4.5, 1.4, 1.0, 1.0, "GELU\n+ Dropout 0.2", "#cfe7d4"),
        (6.0, 1.0, 1.6, 1.4, "Linear\n256 → 256", "#c6d3eb"),
        (8.1, 1.4, 1.0, 1.0, "GELU\n+ Dropout 0.2", "#cfe7d4"),
        (9.6, 1.0, 1.6, 1.4, "Linear\n256 → K", "#c6d3eb"),
        (11.7, 1.0, 1.8, 1.4, "Softmax\n(K classes)", "#fdd2c4"),
        (13.9, 1.0, 1.9, 1.4, "Cross-entropy\nloss", "#ffe4b3"),
    ]
    for x, y, w, h, lab, c in layers:
        draw_layer(ax, x, y, w, h, lab, c)
    xs = [layers[i][0] + layers[i][2] for i in range(len(layers)-1)]
    for i in range(len(layers)-1):
        x1 = layers[i][0] + layers[i][2]
        x2 = layers[i+1][0]
        y1 = layers[i][1] + layers[i][3]/2
        y2 = layers[i+1][1] + layers[i+1][3]/2
        draw_arrow(ax, x1, y1, x2, y2)
    ax.text(8, 0.4, "Output: val acc 0.962 (HCC, K=33)  /  0.92 (LUAD, K=32)",
            ha="center", fontsize=8, color="#444")

    # --- Panel 2: DeconvMLP ---
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 16); ax.set_ylim(0, 4); ax.axis("off")
    ax.text(0.1, 3.6, "Model 2: DeconvMLP (marker-restricted bulk deconvolution)",
            fontsize=12, fontweight="bold", color="#7e3a9f")
    ax.text(0.1, 3.2, "Trained per cancer · ~400 k params · MSE + 0.1×KL loss · OneCycle LR (max 2e-3) · grad-clip 1.0 · 80 epochs",
            fontsize=8, style="italic", color="#444")
    layers = [
        (0.1, 1.0, 1.6, 1.4, "Bulk gene\nexpr (B × M)\nM ≈ 822", "#e8d4f0"),
        (2.0, 1.0, 1.0, 1.4, "LN", "#fff2cc"),
        (3.2, 1.0, 1.6, 1.4, "Linear\nM → 256", "#c6d3eb"),
        (5.0, 1.4, 1.0, 1.0, "GELU\n+ Dropout 0.2", "#cfe7d4"),
        (6.3, 1.0, 1.0, 1.4, "LN", "#fff2cc"),
        (7.5, 1.0, 1.6, 1.4, "Linear\n256 → 256", "#c6d3eb"),
        (9.3, 1.4, 1.0, 1.0, "GELU\n+ Dropout 0.2", "#cfe7d4"),
        (10.6, 1.0, 1.6, 1.4, "Linear\n256 → K", "#c6d3eb"),
        (12.5, 1.0, 1.6, 1.4, "Softmax\n(simplex)", "#fdd2c4"),
        (14.3, 1.0, 1.6, 1.4, "MSE + 0.1×KL\nvs Dirichlet target", "#ffe4b3"),
    ]
    for x, y, w, h, lab, c in layers:
        draw_layer(ax, x, y, w, h, lab, c, fontsize=7)
    for i in range(len(layers)-1):
        x1 = layers[i][0] + layers[i][2]; x2 = layers[i+1][0]
        y1 = layers[i][1] + layers[i][3]/2; y2 = layers[i+1][1] + layers[i+1][3]/2
        draw_arrow(ax, x1, y1, x2, y2)
    ax.text(8, 0.4, "Output: HCC RMSE 0.0182 (NNLS baseline 0.1255, −85.5%)  |  LUAD RMSE 0.0164 (−87.0%)",
            ha="center", fontsize=8, color="#444", fontweight="bold")

    # --- Panel 3: CoxNN ---
    ax = fig.add_subplot(gs[2])
    ax.set_xlim(0, 16); ax.set_ylim(0, 4); ax.axis("off")
    ax.text(0.1, 3.6, "Model 3: CoxNN (neural survival head)",
            fontsize=12, fontweight="bold", color="#b8390a")
    ax.text(0.1, 3.2, "Trained per cancer · ~5 k params · Breslow Cox partial-likelihood loss · 5-fold CV · AdamW lr 1e-3",
            fontsize=8, style="italic", color="#444")
    layers = [
        (0.3, 1.0, 2.0, 1.4, "Subpop\nproportions\n(B × K)", "#fdd2c4"),
        (2.8, 1.0, 1.6, 1.4, "Linear\nK → 64", "#c6d3eb"),
        (4.7, 1.4, 1.0, 1.0, "GELU\n+ Dropout 0.4", "#cfe7d4"),
        (6.1, 1.0, 1.6, 1.4, "Linear\n64 → 64", "#c6d3eb"),
        (8.0, 1.4, 1.0, 1.0, "GELU\n+ Dropout 0.4", "#cfe7d4"),
        (9.3, 1.0, 1.6, 1.4, "Linear\n64 → 1", "#c6d3eb"),
        (11.2, 1.0, 1.8, 1.4, "log-hazard\nscalar", "#ffd9b3"),
        (13.3, 1.0, 2.4, 1.4, "Cox partial\nlikelihood loss\n(Breslow)", "#ffe4b3"),
    ]
    for x, y, w, h, lab, c in layers:
        draw_layer(ax, x, y, w, h, lab, c)
    for i in range(len(layers)-1):
        x1 = layers[i][0] + layers[i][2]; x2 = layers[i+1][0]
        y1 = layers[i][1] + layers[i][3]/2; y2 = layers[i+1][1] + layers[i+1][3]/2
        draw_arrow(ax, x1, y1, x2, y2)
    ax.text(8, 0.4, "Output: HCC 5-fold CV c-index 0.614 ± 0.079  |  LUAD 5-fold CV c-index 0.574 ± 0.052",
            ha="center", fontsize=8, color="#444", fontweight="bold")

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#c6d3eb", edgecolor="black", label="Linear (FC)"),
        mpatches.Patch(facecolor="#fff2cc", edgecolor="black", label="LayerNorm"),
        mpatches.Patch(facecolor="#cfe7d4", edgecolor="black", label="GELU + Dropout"),
        mpatches.Patch(facecolor="#fdd2c4", edgecolor="black", label="Softmax / output activation"),
        mpatches.Patch(facecolor="#ffe4b3", edgecolor="black", label="Loss function"),
        mpatches.Patch(facecolor="#dde5f5", edgecolor="black", label="Input tensor"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", ncol=6, fontsize=8,
               bbox_to_anchor=(0.96, 0.99), frameon=True)

    fig.suptitle("Fig 2 | Deep-learning model architectures — three trained models per cancer",
                 fontsize=12, fontweight="bold", y=1.005)
    save(fig, "fig2_architectures")


# =============================================================================
# Fig 3: UMAPs (HCC + LUAD), batch + subpop colored
# =============================================================================
def fig2_umaps():
    try:
        import scanpy as sc
    except ImportError:
        print("scanpy missing — skipping fig2"); return
    fig = plt.figure(figsize=(12, 6))
    gs = gridspec.GridSpec(2, 3, wspace=0.25, hspace=0.32)

    for row, root, color, name in [(0, HCC, C_HCC, "HCC"), (1, LUAD, C_LUAD, "LUAD")]:
        ad_path = root / "data" / "processed" / "scrna_subpops.h5ad"
        if not ad_path.exists(): continue
        a = sc.read_h5ad(ad_path)
        # subpops (subpop col is always populated)
        ax = fig.add_subplot(gs[row, 0])
        sc.pl.umap(a, color="subpop", ax=ax, show=False, legend_loc="none",
                   size=4, alpha=0.7, frameon=False, title=f"{name} subpops (n={a.obs['subpop'].nunique()})")
        # batch — drop NA cells first
        ax = fig.add_subplot(gs[row, 1])
        bk = "batch" if "batch" in a.obs.columns else a.obs.columns[0]
        keep_idx = a.obs[bk].notna().values
        a_batch = a[keep_idx].copy() if keep_idx.sum() < a.n_obs else a
        sc.pl.umap(a_batch, color=bk, ax=ax, show=False, legend_loc="none",
                   size=4, alpha=0.7, frameon=False, title=f"{name} batches (n={a_batch.n_obs})")
        # cell-type panel: filter cells WITHOUT annotation; rename "nan"/empty to "Unannotated" if any remain
        ax = fig.add_subplot(gs[row, 2])
        ct_col = None
        for c in ("Cell_type.refined", "Cell_type", "cell_type", "celltype"):
            if c in a.obs.columns:
                ct_col = c; break
        if ct_col:
            keep_ct = a.obs[ct_col].notna() & (a.obs[ct_col].astype(str) != "nan") & (a.obs[ct_col].astype(str) != "")
            if keep_ct.sum() < 100:
                ax.axis("off")
                ax.text(0.5, 0.5, f"only {keep_ct.sum()} cells with author labels",
                        ha="center", transform=ax.transAxes); continue
            a_ct = a[keep_ct.values].copy()
            a_ct.obs[ct_col] = a_ct.obs[ct_col].astype(str)
            sc.pl.umap(a_ct, color=ct_col, ax=ax, show=False, legend_loc="right margin",
                       size=4, alpha=0.7, frameon=False, na_color="lightgrey", na_in_legend=False,
                       title=f"{name} author cell type (n={a_ct.n_obs}, {a_ct.obs[ct_col].nunique()} types)",
                       legend_fontsize=5)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "no author cell-type annotation\nin this dataset",
                    ha="center", transform=ax.transAxes, color="grey")

    fig.suptitle("Fig 3 | Single-cell landscape — UMAP embeddings (NA cells filtered)",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig2_umaps")


# =============================================================================
# Fig 3: Deconvolution benchmark (NNLS vs MLP) + per-cohort coverage
# =============================================================================
def fig3_deconv_bench():
    fig = plt.figure(figsize=(11, 4.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.35, width_ratios=[1, 1, 1.4])

    # Panel A: RMSE bar comparison
    ax = fig.add_subplot(gs[0, 0])
    hcc_df = pd.read_csv(HCC / "results" / "clinical" / "deconv_baseline_hcc.csv")
    luad_df = pd.read_csv(LUAD / "results" / "clinical" / "deconv_baseline_luad.csv")
    methods = ["NNLS\n(linear)", "DeconvMLP\n(ours)"]
    x = np.arange(2); w = 0.35
    rmse_hcc = hcc_df.set_index("method").loc[["NNLS-linear", "DeconvMLP"], "rmse"].values
    rmse_luad = luad_df.set_index("method").loc[["NNLS-linear", "DeconvMLP"], "rmse"].values
    ax.bar(x - w/2, rmse_hcc, w, label="HCC", color=C_HCC)
    ax.bar(x + w/2, rmse_luad, w, label="LUAD", color=C_LUAD)
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_ylabel("RMSE on pseudobulks")
    ax.set_title("A. Deconvolution accuracy")
    ax.legend()
    # Annotate % improvement
    imp_hcc = 100*(rmse_hcc[0] - rmse_hcc[1])/rmse_hcc[0]
    imp_luad = 100*(rmse_luad[0] - rmse_luad[1])/rmse_luad[0]
    ax.text(0.5, max(rmse_hcc[0], rmse_luad[0])*0.55, f"−{imp_hcc:.1f}%",
            ha="center", color=C_HCC, fontweight="bold", fontsize=10)
    ax.text(1.5, max(rmse_hcc[1], rmse_luad[1])*1.5, f"−{imp_luad:.1f}%",
            ha="center", color=C_LUAD, fontweight="bold", fontsize=10)

    # Panel B: Training curves
    ax = fig.add_subplot(gs[0, 1])
    import torch
    for root, color, label in [(HCC, C_HCC, "HCC"), (LUAD, C_LUAD, "LUAD")]:
        f = root / "models" / "checkpoints" / "deconv_mlp.pt"
        if not f.exists(): continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        hist = pd.DataFrame(d["history"])
        ax.plot(hist["epoch"], hist["rmse"], label=label, color=color, linewidth=1.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation RMSE")
    ax.set_title("B. DeconvMLP training curves")
    ax.legend()

    # Panel C: Per-cohort gene coverage
    ax = fig.add_subplot(gs[0, 2])
    coverage = {
        "HCC TCGA-LIHC": (95.1, C_HCC),
        "HCC GSE14520":  (88.2, C_HCC),
        "HCC GSE76427":  (96.1, C_HCC),
        "LUAD TCGA-LUAD": (95.0, C_LUAD),
        "LUAD GSE72094":  (60.0, C_LUAD),
        "LUAD GSE68465":  (85.0, C_LUAD),
    }
    y_pos = np.arange(len(coverage))
    for i, (lab, (v, c)) in enumerate(coverage.items()):
        ax.barh(i, v, color=c, alpha=0.85)
        ax.text(v+1, i, f"{v}%", va="center", fontsize=8)
    ax.set_yticks(y_pos); ax.set_yticklabels(list(coverage.keys()), fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 105); ax.set_xlabel("gene coverage (%)")
    ax.set_title("C. Marker-gene coverage in bulk cohorts")

    fig.suptitle("Fig 3 | Deconvolution benchmark & cohort coverage", fontsize=12, fontweight="bold", y=1.05)
    save(fig, "fig3_deconv_bench")


# =============================================================================
# Fig 4: HCC prognostic subpops — Forest + Hallmark dotplot + top KM grid
# =============================================================================
def fig4_hcc_prognostic():
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(1, 3, wspace=0.4, width_ratios=[1.2, 1.0, 1.4])

    # Panel A: Forest plot top 8
    ax = fig.add_subplot(gs[0, 0])
    meta = pd.read_csv(HCC / "results" / "survival" / "meta_analysis.csv")
    from scipy.stats import norm
    meta["p_meta"] = 2 * (1 - norm.cdf(np.abs(meta["z"])))
    meta["HR"] = np.exp(meta["logHR_pooled"])
    meta["lo"] = np.exp(meta["logHR_pooled"] - 1.96 * meta["se_pooled"])
    meta["hi"] = np.exp(meta["logHR_pooled"] + 1.96 * meta["se_pooled"])
    top = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(8)
    top = top.reset_index(drop=True)
    y = np.arange(len(top))
    for i, r in top.iterrows():
        color = C_PROTECT if r["logHR_pooled"] < 0 else C_ADVERSE
        ax.errorbar([r["HR"]], [i], xerr=[[r["HR"]-r["lo"]], [r["hi"]-r["HR"]]],
                    fmt="o", color=color, capsize=3, markersize=7)
        ax.text(0.005, i, f"p={r['p_meta']:.1e}", va="center", ha="left", fontsize=6,
                color="black", clip_on=False)
    ax.axvline(1, color="grey", linestyle="--", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels([f"HCC C{c}" for c in top["feature"].str.replace('prop__','')])
    ax.set_xscale("log"); ax.set_xlabel("Pooled HR (95% CI)")
    ax.set_title("A. HCC subpops — pooled HRs (3 cohorts)")
    ax.invert_yaxis()

    # Panel B: Hallmark enrichment dotplot
    ax = fig.add_subplot(gs[0, 1])
    try:
        path_df = pd.read_csv(HCC / "results" / "enrichment" / "pathway_top_hcc.csv")
    except FileNotFoundError:
        path_df = pd.read_csv(HCC / "results" / "enrichment" / "pathway_enrichment_top.csv")
    path_df = path_df[path_df["library"] == "MSigDB_Hallmark_2020"]
    # top term per cluster
    keep = path_df.sort_values("Adjusted P-value").groupby("cluster").head(3)
    keep["cluster_int"] = keep["cluster"].astype(int)
    keep = keep.sort_values("cluster_int")
    keep["nlog_p"] = -np.log10(keep["Adjusted P-value"].clip(lower=1e-300))
    overlap_frac = keep["Overlap"].str.split("/").apply(lambda x: int(x[0]) / max(int(x[1]), 1))
    keep["overlap_frac"] = overlap_frac
    clusters = keep["cluster_int"].unique()
    terms = keep["Term"].unique()
    matrix = np.full((len(terms), len(clusters)), np.nan)
    overlap = np.full((len(terms), len(clusters)), np.nan)
    for _, r in keep.iterrows():
        i = list(terms).index(r["Term"]); j = list(clusters).index(r["cluster_int"])
        matrix[i, j] = r["nlog_p"]
        overlap[i, j] = r["overlap_frac"]
    # scatter dot plot
    for i in range(len(terms)):
        for j in range(len(clusters)):
            if np.isnan(matrix[i, j]): continue
            ax.scatter(j, i, s=200*overlap[i, j]+30,
                       c=[matrix[i, j]], cmap="Reds",
                       vmin=0, vmax=20, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(clusters))); ax.set_xticklabels([f"C{c}" for c in clusters], rotation=0)
    ax.set_yticks(range(len(terms))); ax.set_yticklabels([t[:30] for t in terms], fontsize=7)
    ax.set_title("B. HCC Hallmark enrichment\n(dot size = overlap; color = -log10 p_adj)")
    ax.invert_yaxis()

    # Panel C: KM curves for top 2 stars
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    comp = pd.read_parquet(HCC / "data" / "processed" / "bulk_compositions.parquet")
    tcga_surv = pd.read_csv(HCC / "data" / "bulk" / "tcga_lihc" / "survival.tsv", sep="\t")
    tcga_surv = tcga_surv.rename(columns={"OS":"event", "OS.time":"time"})[["sample","time","event"]].dropna()
    star_clusters = ["4", "8"]
    gs_in = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.4)
    for i, cid in enumerate(star_clusters):
        ax = fig.add_subplot(gs_in[i, 0])
        col = f"prop__{cid}"
        sub = comp[comp["cohort"]=="tcga_lihc"].merge(tcga_surv, on="sample")
        sub["grp"] = np.where(sub[col] >= sub[col].median(), "high", "low")
        for lab, color in [("high", C_PROTECT if cid=="4" else C_ADVERSE),
                            ("low", C_NEUTRAL)]:
            ss = sub[sub["grp"]==lab]
            if len(ss)==0: continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color, linewidth=2)
        hi = sub[sub["grp"]=="high"]; lo = sub[sub["grp"]=="low"]
        p = logrank_test(hi["time"], lo["time"], hi["event"], lo["event"]).p_value
        role = "protective" if cid == "4" else "adverse"
        ax.set_title(f"C{cid} ({role})  TCGA-LIHC  logrank p={p:.1e}", fontsize=9)
        ax.set_xlabel("OS time"); ax.set_ylabel("survival")

    fig.suptitle("Fig 4 | HCC prognostic subpopulations across 3 cohorts", fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig4_hcc_prognostic")


# =============================================================================
# Fig 5: LUAD prognostic subpops (mirror of Fig 4)
# =============================================================================
def fig5_luad_prognostic():
    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(1, 3, wspace=0.4, width_ratios=[1.2, 1.0, 1.4])

    ax = fig.add_subplot(gs[0, 0])
    meta = pd.read_csv(LUAD / "results" / "survival" / "meta_analysis.csv")
    from scipy.stats import norm
    meta["p_meta"] = 2 * (1 - norm.cdf(np.abs(meta["z"])))
    meta["HR"] = np.exp(meta["logHR_pooled"])
    meta["lo"] = np.exp(meta["logHR_pooled"] - 1.96 * meta["se_pooled"])
    meta["hi"] = np.exp(meta["logHR_pooled"] + 1.96 * meta["se_pooled"])
    top = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(8).reset_index(drop=True)
    y = np.arange(len(top))
    for i, r in top.iterrows():
        color = C_PROTECT if r["logHR_pooled"] < 0 else C_ADVERSE
        ax.errorbar([r["HR"]], [i], xerr=[[r["HR"]-r["lo"]], [r["hi"]-r["HR"]]],
                    fmt="o", color=color, capsize=3, markersize=7)
        ax.text(0.005, i, f"p={r['p_meta']:.1e}", va="center", ha="left", fontsize=6, color="black")
    ax.axvline(1, color="grey", linestyle="--", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels([f"LUAD L{c}" for c in top["feature"].str.replace('prop__','')])
    ax.set_xscale("log"); ax.set_xlabel("Pooled HR (95% CI)")
    ax.set_title("A. LUAD subpops — pooled HRs (2 cohorts)")
    ax.invert_yaxis()

    # Panel B: Hallmark
    ax = fig.add_subplot(gs[0, 1])
    try:
        path_df = pd.read_csv(LUAD / "results" / "enrichment" / "pathway_top_luad.csv")
        path_df = path_df[path_df["library"] == "MSigDB_Hallmark_2020"]
        keep = path_df.sort_values("Adjusted P-value").groupby("cluster").head(3)
        keep["cluster_int"] = pd.to_numeric(keep["cluster"], errors="coerce")
        keep = keep.dropna(subset=["cluster_int"]).sort_values("cluster_int")
        keep["nlog_p"] = -np.log10(keep["Adjusted P-value"].clip(lower=1e-300))
        ovr = keep["Overlap"].str.split("/").apply(lambda x: int(x[0]) / max(int(x[1]), 1))
        keep["ovr"] = ovr
        clusters = keep["cluster_int"].astype(int).unique()
        terms = keep["Term"].unique()
        for i, term in enumerate(terms):
            for j, cl in enumerate(clusters):
                row = keep[(keep["cluster_int"]==cl) & (keep["Term"]==term)]
                if row.empty: continue
                ax.scatter(j, i, s=200*row["ovr"].iloc[0]+30,
                           c=[row["nlog_p"].iloc[0]], cmap="Oranges",
                           vmin=0, vmax=20, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(len(clusters))); ax.set_xticklabels([f"L{c}" for c in clusters])
        ax.set_yticks(range(len(terms))); ax.set_yticklabels([t[:30] for t in terms], fontsize=7)
        ax.set_title("B. LUAD Hallmark enrichment")
        ax.invert_yaxis()
    except Exception as e:
        ax.text(0.5, 0.5, f"enrichment missing\n{e}", ha="center")
        ax.axis("off")

    # Panel C: KM for top 2 stars
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    comp = pd.read_parquet(LUAD / "data" / "processed" / "bulk_compositions.parquet")
    tcga_surv = pd.read_csv(LUAD / "data" / "bulk" / "tcga_luad" / "survival.tsv", sep="\t")
    tcga_surv = tcga_surv.rename(columns={"OS":"event", "OS.time":"time"})[["sample","time","event"]].dropna()
    star_clusters = ["3", "1"]
    gs_in = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.4)
    for i, cid in enumerate(star_clusters):
        ax = fig.add_subplot(gs_in[i, 0])
        col = f"prop__{cid}"
        sub = comp[comp["cohort"]=="tcga_luad"].merge(tcga_surv, on="sample")
        sub["grp"] = np.where(sub[col] >= sub[col].median(), "high", "low")
        protective = cid == "3"
        for lab, color in [("high", C_PROTECT if protective else C_ADVERSE),
                            ("low", C_NEUTRAL)]:
            ss = sub[sub["grp"]==lab]
            if len(ss)==0: continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color, linewidth=2)
        hi = sub[sub["grp"]=="high"]; lo = sub[sub["grp"]=="low"]
        p = logrank_test(hi["time"], lo["time"], hi["event"], lo["event"]).p_value
        role = "protective" if protective else "adverse"
        ax.set_title(f"L{cid} ({role})  TCGA-LUAD  logrank p={p:.1e}", fontsize=9)
        ax.set_xlabel("OS time"); ax.set_ylabel("survival")

    fig.suptitle("Fig 5 | LUAD prognostic subpopulations across 2 cohorts", fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig5_luad_prognostic")


# =============================================================================
# Fig 6: Cross-cancer Jaccard + HR concordance + homolog pair zoom
# =============================================================================
def fig6_cross_cancer():
    fig = plt.figure(figsize=(13, 5.5))
    gs = gridspec.GridSpec(1, 3, wspace=0.3, width_ratios=[1.4, 1, 1])

    # Panel A: Jaccard heatmap
    ax = fig.add_subplot(gs[0, 0])
    J = pd.read_csv(LUAD / "results" / "cross_cancer" / "jaccard_matrix.csv", index_col=0)
    im = ax.imshow(J.values, aspect="auto", cmap="viridis", vmin=0, vmax=0.5)
    ax.set_xticks(range(J.shape[1])); ax.set_xticklabels([c.replace("LUAD_","L") for c in J.columns], rotation=90, fontsize=5)
    ax.set_yticks(range(J.shape[0])); ax.set_yticklabels([c.replace("HCC_","H") for c in J.index], fontsize=5)
    ax.set_xlabel("LUAD subpops"); ax.set_ylabel("HCC subpops")
    ax.set_title("A. Pairwise marker Jaccard")
    plt.colorbar(im, ax=ax, label="Jaccard", fraction=0.04, pad=0.02)

    # Panel B: HR concordance scatter
    ax = fig.add_subplot(gs[0, 1])
    conc = pd.read_csv(LUAD / "results" / "cross_cancer" / "concordance_HRs.csv")
    cmap = plt.cm.plasma
    sc = ax.scatter(conc["hcc_z"], conc["luad_z"], s=100, c=conc["jaccard"],
                    cmap=cmap, vmin=0, vmax=0.8, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    ax.axhline(1.96, color="grey", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.axhline(-1.96, color="grey", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.axvline(1.96, color="grey", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.axvline(-1.96, color="grey", linestyle=":", linewidth=0.6, alpha=0.5)
    for _, r in conc.iterrows():
        if abs(r["hcc_z"]) > 1.0 or abs(r["luad_z"]) > 1.5:
            ax.annotate(f"H{r['hcc_cluster']}↔L{r['luad_cluster']}",
                        xy=(r["hcc_z"], r["luad_z"]), fontsize=7,
                        xytext=(5, 3), textcoords="offset points")
    ax.set_xlabel("HCC pooled z (log-HR/SE)"); ax.set_ylabel("LUAD pooled z (log-HR/SE)")
    n_same = conc["same_direction"].sum()
    ax.set_title(f"B. Cross-cancer HR concordance\n{n_same}/{len(conc)} ({100*n_same/len(conc):.0f}%) same direction")
    plt.colorbar(sc, ax=ax, label="Jaccard", fraction=0.04, pad=0.02)

    # Panel C: bar of pan-cancer vs organ-specific
    ax = fig.add_subplot(gs[0, 2])
    summary = json.load(open(LUAD / "results" / "cross_cancer" / "summary.json"))
    cats = ["pan-cancer", "organ-specific"]
    hcc_vals = [summary["n_hcc_pan_cancer"], summary["n_hcc_organ_specific"]]
    luad_vals = [summary["n_luad_pan_cancer"], summary["n_luad_organ_specific"]]
    x = np.arange(2); w = 0.35
    ax.bar(x - w/2, hcc_vals, w, label="HCC", color=C_HCC)
    ax.bar(x + w/2, luad_vals, w, label="LUAD", color=C_LUAD)
    for i, (h, l) in enumerate(zip(hcc_vals, luad_vals)):
        ax.text(i - w/2, h + 0.5, str(h), ha="center", fontsize=9)
        ax.text(i + w/2, l + 0.5, str(l), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("# subpopulations")
    ax.set_title("C. Pan-cancer vs organ-specific taxonomy")
    ax.legend()

    fig.suptitle("Fig 6 | Cross-cancer cell-state homology and prognostic concordance",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "fig6_cross_cancer")


# =============================================================================
# Fig 7: Clinical translation — risk score, diff index, MV Cox
# =============================================================================
def fig7_clinical():
    fig = plt.figure(figsize=(13, 7))
    gs = gridspec.GridSpec(2, 3, wspace=0.35, hspace=0.4)

    # Top row: HCC
    # A: composite risk KM (HCC TCGA only — fastest to show)
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    def draw_risk_km(ax, root, cohort_key, surv_loader_fn, cancer_name):
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        meta = pd.read_csv(root / "results" / "survival" / "meta_analysis.csv")
        star = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(8)
        weights = {f"prop__{c}": float(meta[meta['feature']==f'prop__{c}'].iloc[0]['logHR_pooled'])
                   for c in star["feature"].str.replace("prop__","")}
        risk = (comp[list(weights)] * pd.Series(weights)).sum(axis=1)
        comp = comp.copy(); comp["risk_score"] = risk
        s = surv_loader_fn()
        sub = comp[comp["cohort"] == cohort_key].merge(s, on="sample")
        q1, q2 = sub["risk_score"].quantile([1/3, 2/3]).values
        sub["risk_group"] = pd.cut(sub["risk_score"], bins=[-np.inf, q1, q2, np.inf],
                                    labels=["Low","Med","High"])
        for lab, color in [("Low", C_PROTECT), ("Med", "#ff7f0e"), ("High", C_ADVERSE)]:
            ss = sub[sub["risk_group"]==lab]
            if len(ss)==0: continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color, linewidth=2)
        try:
            p = multivariate_logrank_test(sub["time"], sub["risk_group"], sub["event"]).p_value
        except Exception:
            p = float("nan")
        ax.set_title(f"{cancer_name} {cohort_key}\ncomposite risk  log-rank p={p:.1e}", fontsize=9)
        ax.set_xlabel("time"); ax.set_ylabel("OS")

    def load_tcga_lihc():
        d = pd.read_csv(HCC / "data" / "bulk" / "tcga_lihc" / "survival.tsv", sep="\t")
        return d.rename(columns={"OS":"event","OS.time":"time"})[["sample","time","event"]].dropna()

    def load_tcga_luad():
        d = pd.read_csv(LUAD / "data" / "bulk" / "tcga_luad" / "survival.tsv", sep="\t")
        return d.rename(columns={"OS":"event","OS.time":"time"})[["sample","time","event"]].dropna()

    ax = fig.add_subplot(gs[0, 0])
    draw_risk_km(ax, HCC, "tcga_lihc", load_tcga_lihc, "HCC")
    ax.text(-0.15, 1.08, "A", transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax = fig.add_subplot(gs[1, 0])
    draw_risk_km(ax, LUAD, "tcga_luad", load_tcga_luad, "LUAD")
    ax.text(-0.15, 1.08, "D", transform=ax.transAxes, fontsize=14, fontweight="bold")

    # B: Multivariate Cox forest (HCC top 5)
    def mv_forest(ax, root, cancer):
        mv = pd.read_csv(root / "results" / "clinical" / f"multivariate_cox_{cancer}.csv")
        mv = mv.sort_values("mv_p").head(5).reset_index(drop=True)
        y = np.arange(len(mv))
        for i, r in mv.iterrows():
            color = C_PROTECT if r["coef"] < 0 else C_ADVERSE
            lo = np.exp(r["coef lower 95%"]); hi = np.exp(r["coef upper 95%"])
            ax.errorbar([r["mv_hr"]], [i], xerr=[[max(r["mv_hr"]-lo, 0.0001)], [hi-r["mv_hr"]]],
                        fmt="o", color=color, capsize=3, markersize=7)
            ax.text(0.0001, i, f"p={r['mv_p']:.3g}", va="center", ha="left", fontsize=7)
        ax.axvline(1, color="grey", linestyle="--", linewidth=1)
        ax.set_yticks(y); ax.set_yticklabels([f"{cancer.upper()} C{int(c)}" for c in mv["cluster"]])
        ax.set_xscale("log"); ax.set_xlabel("Multivariate HR")
        ax.set_title(f"{cancer.upper()} MV Cox (adj age+stage+sex)")
        ax.invert_yaxis()
    ax = fig.add_subplot(gs[0, 1])
    mv_forest(ax, HCC, "hcc")
    ax.text(-0.2, 1.08, "B", transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax = fig.add_subplot(gs[1, 1])
    mv_forest(ax, LUAD, "luad")
    ax.text(-0.2, 1.08, "E", transform=ax.transAxes, fontsize=14, fontweight="bold")

    # C: CoxNN 5-fold CV box
    def coxnn_5fold(ax, root, cancer, color):
        cv = pd.read_csv(root / "results" / "clinical" / f"coxnn_5fold_{cancer}.csv")
        folds = cv[cv["fold"].astype(str).str.isdigit()]["c_index"].values
        ax.boxplot([folds], widths=0.4, patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.6))
        ax.scatter([1]*len(folds), folds, color="black", s=20, zorder=10)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
        ax.set_xticks([1]); ax.set_xticklabels([f"{cancer.upper()}\n(5-fold)"])
        ax.set_ylim(0.4, 0.85)
        ax.set_ylabel("c-index")
        ax.set_title(f"{cancer.upper()} CoxNN CV\n{folds.mean():.3f} ± {folds.std():.3f}")
    ax = fig.add_subplot(gs[0, 2])
    coxnn_5fold(ax, HCC, "hcc", C_HCC)
    ax.text(-0.25, 1.08, "C", transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax = fig.add_subplot(gs[1, 2])
    coxnn_5fold(ax, LUAD, "luad", C_LUAD)
    ax.text(-0.25, 1.08, "F", transform=ax.transAxes, fontsize=14, fontweight="bold")

    fig.suptitle("Fig 7 | Clinical translation — composite risk stratification, multivariate Cox, CoxNN cross-validation",
                 fontsize=12, fontweight="bold", y=1.00)
    save(fig, "fig7_clinical")


# =============================================================================
# Supp Fig S1: training curves for all 6 models
# =============================================================================
def figS1_training_curves():
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    import torch, json as js
    # MLP classifier
    for col, root, color, name in [(0, HCC, C_HCC, "HCC"), (0, LUAD, C_LUAD, "LUAD")]:
        d = js.load(open(root / "results" / "subpop" / "training_log.json"))
        ax = axes[0 if name=="HCC" else 1, 0]
        h = pd.DataFrame(d["history"])
        ax.plot(h["epoch"], h["val_acc"], color=color, linewidth=1.8)
        ax.set_title(f"{name} MLP classifier"); ax.set_xlabel("epoch"); ax.set_ylabel("val acc")
        ax.set_ylim(0.85, 1.0)
    # Deconv MLP
    for root, color, name in [(HCC, C_HCC, "HCC"), (LUAD, C_LUAD, "LUAD")]:
        d = torch.load(root / "models" / "checkpoints" / "deconv_mlp.pt", map_location="cpu", weights_only=False)
        ax = axes[0 if name=="HCC" else 1, 1]
        h = pd.DataFrame(d["history"])
        ax.plot(h["epoch"], h["rmse"], color=color, linewidth=1.8)
        ax.set_title(f"{name} DeconvMLP"); ax.set_xlabel("epoch"); ax.set_ylabel("val RMSE")
    # CoxNN 5-fold
    for root, color, name in [(HCC, C_HCC, "HCC"), (LUAD, C_LUAD, "LUAD")]:
        cv = pd.read_csv(root / "results" / "clinical" / f"coxnn_5fold_{name.lower()}.csv")
        folds = cv[cv["fold"].astype(str).str.isdigit()]
        ax = axes[0 if name=="HCC" else 1, 2]
        ax.bar(folds["fold"].astype(int), folds["c_index"], color=color)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.6)
        mean = folds["c_index"].mean(); sd = folds["c_index"].std()
        ax.set_title(f"{name} CoxNN 5-fold\nmean={mean:.3f} sd={sd:.3f}")
        ax.set_xlabel("fold"); ax.set_ylabel("c-index"); ax.set_ylim(0.4, 0.85)

    fig.suptitle("Supp Fig S1 | Training curves for all 6 DL models", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS1_training_curves")


# =============================================================================
# Supp Fig S2: bootstrap CI for top-8 subpops both cancers
# =============================================================================
def figS2_bootstrap():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, root, color, name in [(axes[0], HCC, C_HCC, "HCC"), (axes[1], LUAD, C_LUAD, "LUAD")]:
        bs = pd.read_csv(root / "results" / "survival" / f"bootstrap_ci_{name.lower()}.csv")
        y = np.arange(len(bs))
        for i, r in bs.iterrows():
            c = C_PROTECT if r["median_logHR"] < 0 else C_ADVERSE
            ax.errorbar([r["HR"]], [i], xerr=[[max(r["HR"]-r["HR_lo"], 1e-30)], [r["HR_hi"]-r["HR"]]],
                        fmt="o", color=c, capsize=3, markersize=6)
        ax.axvline(1, color="grey", linestyle="--", linewidth=0.8)
        ax.set_yticks(y); ax.set_yticklabels(bs["feature"].str.replace("prop__", f"{name[0]}"))
        ax.set_xscale("log"); ax.set_xlabel("HR (1000× bootstrap)")
        ax.set_title(f"{name}  top-8 subpops")
        ax.invert_yaxis()
    fig.suptitle("Supp Fig S2 | Bootstrap 95% CI of pooled HR (1000 resamples)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS2_bootstrap_CI")


# =============================================================================
# Supp Fig S3: differentiation-index KM (HCC + LUAD)
# =============================================================================
def figS3_diff_index():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    for ax, root, name, color in [(axes[0], HCC, "HCC", C_HCC), (axes[1], LUAD, "LUAD", C_LUAD)]:
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        meta = pd.read_csv(root / "results" / "survival" / "meta_analysis.csv")
        prot = meta.sort_values("logHR_pooled").iloc[0]["feature"]
        advs = meta.sort_values("logHR_pooled", ascending=False).iloc[0]["feature"]
        comp = comp.copy()
        comp["diff_idx"] = comp[prot] - comp[advs]
        tcga_key = "tcga_lihc" if name=="HCC" else "tcga_luad"
        surv = pd.read_csv(root / "data" / "bulk" / tcga_key / "survival.tsv", sep="\t")
        surv = surv.rename(columns={"OS":"event","OS.time":"time"})[["sample","time","event"]].dropna()
        merged = comp[comp["cohort"]==tcga_key].merge(surv, on="sample")
        med = merged["diff_idx"].median()
        merged["grp"] = np.where(merged["diff_idx"] >= med, "high", "low")
        for lab, c in [("high", C_PROTECT), ("low", C_ADVERSE)]:
            ss = merged[merged["grp"]==lab]
            if len(ss)==0: continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=c, linewidth=2)
        hi=merged[merged["grp"]=="high"]; lo=merged[merged["grp"]=="low"]
        p = logrank_test(hi["time"], lo["time"], hi["event"], lo["event"]).p_value
        ax.set_title(f"{name} TCGA — diff index\n({prot} − {advs})  p={p:.1e}", fontsize=10)
        ax.set_xlabel("OS time"); ax.set_ylabel("survival")
    fig.suptitle("Supp Fig S3 | Differentiation-index stratification", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS3_diff_index")


if __name__ == "__main__":
    print("==generating publication figures==")
    for fn, name in [
        (fig1_schematic, "fig1_schematic"),
        (fig2_architectures, "fig2_architectures"),
        (fig2_umaps, "fig3_umaps"),
        (fig3_deconv_bench, "fig4_deconv_bench"),
        (fig4_hcc_prognostic, "fig5_hcc_prognostic"),
        (fig5_luad_prognostic, "fig6_luad_prognostic"),
        (fig6_cross_cancer, "fig7_cross_cancer"),
        (fig7_clinical, "fig8_clinical"),
        (figS1_training_curves, "figS1_training_curves"),
        (figS2_bootstrap, "figS2_bootstrap_CI"),
        (figS3_diff_index, "figS3_diff_index"),
    ]:
        print(f"-- {name} --")
        try: fn()
        except Exception as e:
            import traceback; print(f"FAIL {name}: {e}\n{traceback.format_exc()}")
    print(f"==done. outputs in {OUT}==")
