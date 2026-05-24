"""Stage 16 — 3D PAGA visualization of subpopulation connectivity + 3D UMAP.

For each cancer, compute 3-component UMAP, run PAGA, and plot a 3D scatter
with PAGA connectivity overlaid.  Saves as static PNG (matplotlib mplot3d)
and an interactive HTML (plotly).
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
from mpl_toolkits.mplot3d import Axes3D

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans","Arial"],
    "font.size": 9, "axes.titlesize": 11,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

HCC = Path("/media/z/data_Ext4/sc_RNA")
LUAD = Path("/media/z/data_Ext4/sc_RNA_luad")
OUT = HCC / "results" / "publication"
OUT.mkdir(parents=True, exist_ok=True)


def save_3d(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}.png + .pdf")


def make_3d_paga(root: Path, name: str):
    a = sc.read_h5ad(root / "data" / "processed" / "scrna_subpops.h5ad")
    print(f"  {name}: {a.n_obs} cells, {a.obs['subpop'].nunique()} subpops")
    # 3-component UMAP from existing X_fm
    sc.pp.neighbors(a, use_rep="X_fm", n_neighbors=30, key_added="nn3d")
    sc.tl.umap(a, n_components=3, neighbors_key="nn3d")
    # PAGA connectivity
    sc.tl.paga(a, groups="subpop", neighbors_key="nn3d")

    # 3D scatter colored by subpop, edges = PAGA connectivity strength
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    coords = a.obsm["X_umap"]
    cats = a.obs["subpop"].astype("category")
    n_cats = len(cats.cat.categories)
    cmap = plt.cm.tab20b if n_cats <= 20 else plt.cm.gist_ncar
    color_map = {c: cmap(i / n_cats) for i, c in enumerate(cats.cat.categories)}
    # Subsample cells for clarity (3D is dense)
    if a.n_obs > 8000:
        rng = np.random.default_rng(0)
        idx = rng.choice(a.n_obs, size=8000, replace=False)
    else:
        idx = np.arange(a.n_obs)
    colors_arr = [color_map[c] for c in cats.values[idx]]
    ax.scatter(coords[idx, 0], coords[idx, 1], coords[idx, 2],
               c=colors_arr, s=3, alpha=0.4, depthshade=False)

    # Compute centroids per subpop
    centroids = {}
    for c in cats.cat.categories:
        mask = cats.values == c
        if mask.sum() > 0:
            centroids[c] = coords[mask].mean(axis=0)

    # Draw PAGA edges (thicker = stronger connectivity)
    conn = a.uns["paga"]["connectivities"]  # sparse matrix
    import scipy.sparse as sp
    if sp.issparse(conn):
        rows, cols, vals = sp.find(conn)
    else:
        rows, cols = np.nonzero(conn)
        vals = conn[rows, cols]
    threshold = np.percentile(vals, 70) if len(vals) > 0 else 0
    cats_list = list(cats.cat.categories)
    for r, c, v in zip(rows, cols, vals):
        if r >= c or v < threshold: continue
        ca, cb = cats_list[r], cats_list[c]
        if ca not in centroids or cb not in centroids: continue
        x = [centroids[ca][0], centroids[cb][0]]
        y = [centroids[ca][1], centroids[cb][1]]
        z = [centroids[ca][2], centroids[cb][2]]
        ax.plot(x, y, z, color="black", alpha=0.4, linewidth=max(0.3, v*4))

    # Draw subpop labels at centroids
    for c, ctr in centroids.items():
        ax.text(ctr[0], ctr[1], ctr[2], f"{name[0]}{c}",
                fontsize=7, fontweight="bold", color="black",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))

    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2"); ax.set_zlabel("UMAP 3")
    ax.set_title(f"{name} — 3D UMAP + PAGA connectivity\n(subsampled to 8000 cells, edges threshold=top-30%)",
                 fontsize=10)
    save_3d(fig, f"figS17_3d_paga_{name.lower()}")

    # Also save interactive plotly HTML
    try:
        import plotly.express as px
        import plotly.graph_objects as go
        df = pd.DataFrame({
            "UMAP1": coords[:, 0], "UMAP2": coords[:, 1], "UMAP3": coords[:, 2],
            "subpop": cats.values
        })
        fig_html = px.scatter_3d(df, x="UMAP1", y="UMAP2", z="UMAP3", color="subpop",
                                  opacity=0.5, title=f"{name} — interactive 3D UMAP + subpops")
        fig_html.update_traces(marker=dict(size=2))
        fig_html.write_html(OUT / f"figS17_3d_paga_{name.lower()}_interactive.html")
        print(f"  saved interactive HTML: figS17_3d_paga_{name.lower()}_interactive.html")
    except Exception as e:
        print(f"  plotly interactive HTML failed: {e}")


def main():
    print("==Stage 16: 3D PAGA==")
    for root, name in [(HCC, "HCC"), (LUAD, "LUAD")]:
        print(f"-- {name} --")
        try:
            make_3d_paga(root, name)
        except Exception as e:
            import traceback
            print(f"FAIL {name}: {e}\n{traceback.format_exc()}")
    print("==done==")


if __name__ == "__main__":
    main()
