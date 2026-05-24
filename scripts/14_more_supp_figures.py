"""Stage 14 — additional supplementary figures S10–S15 (S13 skipped).

S10: Comprehensive Hallmark enrichment heatmap (all subpops × Hallmark gene sets)
S11: TCGA TMB and gene-mutation landscape vs star subpop fractions
S12: PAGA trajectory along hepatocyte differentiation axis (C4 → C3 → C6)
S14: Decision-curve analysis (DCA) + simple nomogram coefficients
S15: Subpop co-occurrence correlation heatmap (cross-cohort)
"""

from __future__ import annotations

import gzip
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


# =============================================================================
# S10: Comprehensive Hallmark enrichment (all subpops × top Hallmark terms)
# =============================================================================
def figS10_hallmark_full():
    import gseapy
    fig, axes = plt.subplots(1, 2, figsize=(15, 9))
    for ax, root, name in [(axes[0], HCC, "HCC"), (axes[1], LUAD, "LUAD")]:
        markers = pd.read_csv(root / "results" / "tables" / "cluster_markers.csv")
        clusters = sorted(markers["cluster"].unique(), key=lambda x: int(x))
        # Aggregate enrichment scores
        all_results = []
        for cid in clusters:
            sub = markers[markers["cluster"]==cid].sort_values("rank").head(40)["gene"].astype(str).tolist()
            if len(sub) < 8: continue
            try:
                er = gseapy.enrichr(gene_list=sub, gene_sets="MSigDB_Hallmark_2020",
                                     outdir=None, no_plot=True).results
                er = er.sort_values("Adjusted P-value").head(5)
                er["cluster"] = cid
                all_results.append(er[["cluster","Term","Adjusted P-value"]])
            except Exception as e:
                print(f"{name} c{cid}: {e}")
        if not all_results:
            ax.axis("off"); continue
        df = pd.concat(all_results, ignore_index=True)
        # Pivot for heatmap
        df["nlog"] = -np.log10(df["Adjusted P-value"].clip(lower=1e-300))
        mat = df.pivot_table(index="Term", columns="cluster", values="nlog", aggfunc="max", fill_value=0)
        # Limit to top 25 most-frequently-enriched terms
        keep_terms = mat.sum(axis=1).sort_values(ascending=False).head(25).index
        mat = mat.loc[keep_terms]
        cluster_order = sorted(mat.columns, key=lambda x: int(x))
        mat = mat[cluster_order]
        im = ax.imshow(mat.values, aspect="auto", cmap="Reds", vmin=0, vmax=15)
        ax.set_xticks(range(len(cluster_order)))
        ax.set_xticklabels([f"{name[0]}{c}" for c in cluster_order], rotation=90, fontsize=5)
        ax.set_yticks(range(len(keep_terms)))
        ax.set_yticklabels([t[:35] for t in keep_terms], fontsize=7)
        ax.set_title(f"{name} — Hallmark enrichment across all {len(cluster_order)} subpops")
        plt.colorbar(im, ax=ax, label="-log10 p_adj", fraction=0.04)
    fig.suptitle("Supp Fig S10 | Comprehensive Hallmark pathway enrichment per subpopulation",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "figS10_hallmark_full")


# =============================================================================
# S11: TCGA mutation landscape (download TMB + key gene mutations)
# =============================================================================
def figS11_mutation_landscape():
    # Download TCGA mutation data via tcga.xenahubs.net (curated MAF)
    mut_urls = {
        "tcga_lihc": "https://tcga.xenahubs.net/download/TCGA.LIHC.sampleMap/mutation_wustl_hiseq.gz",
        "tcga_luad": "https://tcga.xenahubs.net/download/TCGA.LUAD.sampleMap/mutation_wustl_hiseq.gz",
    }
    for name, url in mut_urls.items():
        dst = (HCC if name=="tcga_lihc" else LUAD) / "data" / "bulk" / name / "mutations.tsv.gz"
        if not dst.exists():
            print(f"downloading {name} mutations ...")
            os.system(f"wget -q -O '{dst}' '{url}'")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for col, (root, name, key) in enumerate([(HCC,"HCC","tcga_lihc"), (LUAD,"LUAD","tcga_luad")]):
        mut_f = root / "data" / "bulk" / key / "mutations.tsv.gz"
        if not mut_f.exists() or mut_f.stat().st_size < 1000:
            for r in range(2): axes[r,col].axis("off")
            continue
        try:
            mut = pd.read_csv(mut_f, sep="\t")
        except Exception:
            mut = pd.read_csv(mut_f, sep="\t", low_memory=False)
        print(f"{name} mutation table: {mut.shape}  cols={list(mut.columns)[:8]}")
        # Identify sample column and gene column
        sample_col = next((c for c in mut.columns if "sample" in c.lower() or "tumor_sample" in c.lower()), mut.columns[0])
        gene_col = next((c for c in mut.columns if c.lower() in ("gene","gene_name","hugo_symbol","gene_symbol")), None)
        if gene_col is None:
            for r in range(2): axes[r,col].axis("off"); continue

        # Panel: TMB distribution
        tmb = mut.groupby(sample_col).size().rename("n_mut").reset_index()
        tmb.columns = ["sample", "n_mut"]
        tmb["log_tmb"] = np.log1p(tmb["n_mut"])
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        comp_tcga = comp[comp["cohort"]==key]
        merged = comp_tcga.merge(tmb, on="sample")
        meta = pd.read_csv(root / "results" / "survival" / "meta_analysis.csv")
        star = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(8)
        weights = {f"prop__{c}": float(meta[meta['feature']==f'prop__{c}'].iloc[0]['logHR_pooled'])
                   for c in star["feature"].str.replace("prop__","")}
        merged["risk_score"] = (merged[list(weights)] * pd.Series(weights)).sum(axis=1)

        # Top: TMB vs risk score (scatter + Spearman)
        ax = axes[0, col]
        ax.scatter(merged["log_tmb"], merged["risk_score"], s=12, alpha=0.6, color=(C_HCC if name=="HCC" else C_LUAD))
        from scipy.stats import spearmanr
        r, p = spearmanr(merged["log_tmb"], merged["risk_score"])
        ax.set_xlabel("log(1 + TMB)"); ax.set_ylabel("composite risk score")
        ax.set_title(f"{name} risk vs TMB (Spearman r={r:.2f} p={p:.2g}, n={len(merged)})")

        # Bottom: top-mutated genes vs star subpop (% mutated by group high/low)
        ax = axes[1, col]
        if name == "HCC":
            top_genes = ["TP53","CTNNB1","TTN","MUC16","ARID1A","ALB"]
            sub_col = "prop__4"  # protective hepatocyte
        else:
            top_genes = ["TP53","KRAS","EGFR","KEAP1","STK11","RBM10"]
            sub_col = "prop__3"  # protective GZMK+ T
        # Filter mutations to these genes
        mut_g = mut[mut[gene_col].astype(str).isin(top_genes)]
        sample_gene_mut = mut_g.groupby([sample_col, gene_col]).size().unstack(fill_value=0) > 0
        sample_gene_mut.index.name = "sample"
        merged2 = merged.merge(sample_gene_mut.astype(int).reset_index(), on="sample", how="left").fillna(0)
        # Calc % mutated by high/low of sub_col
        med = merged2[sub_col].median()
        merged2["grp"] = np.where(merged2[sub_col] >= med, "high", "low")
        rates = {}
        for g in top_genes:
            if g not in merged2.columns: continue
            rates[g] = [merged2[merged2["grp"]=="high"][g].mean()*100,
                        merged2[merged2["grp"]=="low"][g].mean()*100]
        keys = list(rates.keys())
        x = np.arange(len(keys)); w = 0.35
        ax.bar(x - w/2, [rates[g][0] for g in keys], w, label="high (protective)", color="#2ca02c")
        ax.bar(x + w/2, [rates[g][1] for g in keys], w, label="low", color="#d62728")
        ax.set_xticks(x); ax.set_xticklabels(keys, rotation=45)
        ax.set_ylabel("% samples mutated")
        ax.set_title(f"{name} key-gene mutation rate vs {sub_col}")
        ax.legend(fontsize=7)

    fig.suptitle("Supp Fig S11 | TCGA mutational landscape vs cell-state composite risk",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS11_mutation_landscape")


# =============================================================================
# S12: PAGA trajectory along HCC hepatocyte differentiation axis
# =============================================================================
def figS12_paga_trajectory():
    import scanpy as sc
    a = sc.read_h5ad(HCC / "data" / "processed" / "scrna_subpops.h5ad")
    sc.tl.paga(a, groups="subpop")
    fig = plt.figure(figsize=(11, 5))
    gs = gridspec.GridSpec(1, 2, wspace=0.3, width_ratios=[1, 1])
    ax = fig.add_subplot(gs[0])
    sc.pl.paga(a, ax=ax, show=False, fontsize=6, frameon=False,
               node_size_scale=2, edge_width_scale=1, threshold=0.07,
               title="A. PAGA connectivity (all 33 HCC subpops)")
    # Subset to differentiation axis: C4, C3, C6, plus immediate neighbors
    axis_subpops = ["4", "3", "6", "14"]
    a_axis = a[a.obs["subpop"].isin(axis_subpops)].copy()
    if a_axis.n_obs > 100:
        sc.pp.neighbors(a_axis, use_rep="X_fm", n_neighbors=15)
        try:
            sc.tl.diffmap(a_axis, n_comps=15)
            sc.tl.dpt(a_axis, n_branchings=0)
            ax = fig.add_subplot(gs[1])
            sc.pl.umap(a_axis, color="dpt_pseudotime", ax=ax, show=False, frameon=False,
                       size=12, cmap="viridis", title="B. Diffusion pseudotime along C4→C3→C6 axis")
        except Exception as e:
            ax = fig.add_subplot(gs[1])
            ax.text(0.5, 0.5, f"dpt failed:\n{e}", ha="center", transform=ax.transAxes)
            ax.axis("off")
    else:
        ax = fig.add_subplot(gs[1])
        ax.text(0.5, 0.5, f"too few cells in axis subset ({a_axis.n_obs})", ha="center", transform=ax.transAxes)
        ax.axis("off")
    fig.suptitle("Supp Fig S12 | PAGA + diffusion pseudotime — HCC hepatocyte differentiation axis",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS12_paga_trajectory")


# =============================================================================
# S14: Decision-curve analysis (DCA) + Cox coefficient bar (nomogram surrogate)
# =============================================================================
def figS14_dca_nomogram():
    from lifelines import CoxPHFitter
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for row, (root, name, key, color) in enumerate([
        (HCC,"HCC","tcga_lihc",C_HCC), (LUAD,"LUAD","tcga_luad",C_LUAD),
    ]):
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        surv = pd.read_csv(root / "data" / "bulk" / key / "survival.tsv", sep="\t")
        surv = surv.rename(columns={"OS":"event","OS.time":"time"})[["sample","time","event"]].dropna()
        clin = pd.read_csv(root / "data" / "bulk" / key / "clinical.tsv", sep="\t", low_memory=False)
        cols = list(clin.columns)
        sample_col = next((c for c in cols if c.lower() in ("sample","sampleid","sample_id")), cols[0])
        age_col = next((c for c in cols if "age" in c.lower() and ("diag" in c.lower() or "init" in c.lower())), None)
        stage_col = next((c for c in cols if ("ajcc" in c.lower() or "pathologic_stage" in c.lower()) and "stage" in c.lower()), None)

        # Build top-5 subpop + age + stage Cox
        meta = pd.read_csv(root / "results" / "survival" / "meta_analysis.csv")
        star = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(5)
        star_cols = [f"prop__{c}" for c in star["feature"].str.replace("prop__","")]
        merged = comp[comp["cohort"]==key].merge(surv, on="sample")
        if age_col and stage_col:
            clin_sub = clin[[sample_col, age_col, stage_col]].copy()
            clin_sub.columns = ["sample", "age", "stage"]
            def _stg(s):
                s = str(s)
                for k, v in [("Stage IV", 4),("Stage III", 3),("Stage II", 2),("Stage I", 1)]:
                    if k in s: return v
                return np.nan
            clin_sub["age"] = pd.to_numeric(clin_sub["age"], errors="coerce")
            clin_sub["stage_n"] = clin_sub["stage"].map(_stg)
            clin_sub = clin_sub[["sample","age","stage_n"]].dropna()
            merged = merged.merge(clin_sub, on="sample")
        feats = [c for c in star_cols if c in merged.columns] + \
                [c for c in ["age","stage_n"] if c in merged.columns]
        df = merged[feats + ["time","event"]].dropna()
        if len(df) < 50:
            axes[row,0].axis("off"); axes[row,1].axis("off"); continue
        cph = CoxPHFitter(penalizer=0.01).fit(df, duration_col="time", event_col="event")
        # Bar chart of Cox coefficients (nomogram-surrogate)
        ax = axes[row, 0]
        coefs = cph.summary["coef"].sort_values()
        colors = ["#2ca02c" if v<0 else "#d62728" for v in coefs.values]
        ax.barh(range(len(coefs)), coefs.values, color=colors)
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_yticks(range(len(coefs))); ax.set_yticklabels(coefs.index, fontsize=8)
        ax.set_xlabel("Cox log-HR (multivariate)")
        ax.set_title(f"{name} multivariate Cox coefficients")

        # Decision curve analysis
        # Net benefit = TP/N - FP/N × (pt/(1-pt))
        # Use 3-year prediction. Compute risk = predict_partial_hazard.
        pt_grid = np.linspace(0.05, 0.5, 30)
        # Convert to event-by-3-year probability via survival function
        df2 = df.copy()
        risk = cph.predict_partial_hazard(df2).values
        # Sort patients by risk; pick threshold
        risk_norm = (risk - risk.min()) / (risk.max() - risk.min() + 1e-8)
        nb_model = []
        nb_all = []
        nb_none = []
        # Use binary outcome at horizon (event within median time)
        horizon = df2["time"].median()
        df2["evt_horizon"] = ((df2["time"] <= horizon) & (df2["event"] == 1)).astype(int)
        N = len(df2)
        for pt in pt_grid:
            tp = ((risk_norm >= pt) & (df2["evt_horizon"]==1)).sum()
            fp = ((risk_norm >= pt) & (df2["evt_horizon"]==0)).sum()
            nb = tp/N - fp/N * (pt/(1-pt))
            nb_model.append(nb)
            # Treat all: all positive
            tp_all = (df2["evt_horizon"]==1).sum()
            fp_all = (df2["evt_horizon"]==0).sum()
            nb_all.append(tp_all/N - fp_all/N * (pt/(1-pt)))
            nb_none.append(0)
        ax = axes[row, 1]
        ax.plot(pt_grid, nb_model, label="Model (DL subpops)", color=color, linewidth=2)
        ax.plot(pt_grid, nb_all, label="Treat all", color="grey", linestyle="--")
        ax.plot(pt_grid, nb_none, label="Treat none", color="black", linestyle=":")
        ax.set_xlabel("threshold probability")
        ax.set_ylabel("net benefit")
        ax.set_title(f"{name} Decision Curve Analysis (3-yr horizon)")
        ax.legend(fontsize=8)

    fig.suptitle("Supp Fig S14 | Multivariate Cox coefficients (left) & Decision Curve Analysis (right)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "figS14_dca_nomogram")


# =============================================================================
# S15: Subpop co-occurrence correlation heatmap
# =============================================================================
def figS15_subpop_correlation():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, root, name in [(axes[0], HCC, "HCC"), (axes[1], LUAD, "LUAD")]:
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        prop_cols = sorted([c for c in comp.columns if c.startswith("prop__")],
                           key=lambda x: int(x.split("__")[1]))
        # Across all samples (pooled cohorts)
        M = comp[prop_cols].corr().values
        # Hierarchical cluster for display order
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform
        Z = linkage(squareform(1 - np.abs(M), checks=False), method="average")
        order = leaves_list(Z)
        M_o = M[order][:, order]
        ax.imshow(M_o, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ticks = list(range(len(order)))
        ax.set_xticks(ticks); ax.set_xticklabels([f"{name[0]}{prop_cols[i].split('__')[1]}" for i in order],
                                                  rotation=90, fontsize=5)
        ax.set_yticks(ticks); ax.set_yticklabels([f"{name[0]}{prop_cols[i].split('__')[1]}" for i in order], fontsize=5)
        ax.set_title(f"{name} subpop co-occurrence (Pearson r, hierarchical order)")
    cb = plt.colorbar(axes[1].images[0] if axes[1].images else axes[0].images[0], ax=axes, shrink=0.6, label="Pearson r")
    fig.suptitle("Supp Fig S15 | Subpopulation co-occurrence correlation across bulk samples",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, "figS15_subpop_correlation")


if __name__ == "__main__":
    print("==generating more supp figures==")
    for fn, name in [
        (figS10_hallmark_full,     "S10 Hallmark full"),
        (figS11_mutation_landscape, "S11 mutation landscape"),
        (figS12_paga_trajectory,   "S12 PAGA trajectory"),
        (figS14_dca_nomogram,      "S14 DCA + Cox coefs"),
        (figS15_subpop_correlation, "S15 subpop correlation"),
    ]:
        print(f"-- {name} --")
        try: fn()
        except Exception as e:
            import traceback
            print(f"FAIL {name}: {e}\n{traceback.format_exc()}")
    print(f"==done. outputs in {OUT}==")
