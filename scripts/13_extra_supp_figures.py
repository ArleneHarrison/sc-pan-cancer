"""Stage 13 — extra supplementary figures (S4–S9) for Genome Medicine.

S4: hyperparameter sensitivity (deconv hidden_dim × lr × seed)
S5: TCGA AJCC stage stratification of star subpops
S6: LUAD tumor vs normal lung subpop composition (using GSE131907 Sample_Origin)
S7: comparison with classical immune signatures (Hallmark + simple ssGSEA-like)
S8: cross-cohort transfer (train TCGA, evaluate GSE)
S9: TCGA molecular subtype concordance (Hoshida HCC iClusters, LUAD TRU/PP/PI)
"""

from __future__ import annotations

import gzip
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

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

HCC = Path("/media/z/data_Ext4/sc_RNA")
LUAD = Path("/media/z/data_Ext4/sc_RNA_luad")
OUT = HCC / "results" / "publication"
OUT.mkdir(parents=True, exist_ok=True)

C_HCC = "#3b6ea5"; C_LUAD = "#d97757"
C_PROTECT = "#2ca02c"; C_ADVERSE = "#d62728"


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}.png + .pdf")


# =============================================================================
# S4: Hyperparameter sensitivity
# =============================================================================
def figS4_hyper_sensitivity(cancer: str = "hcc"):
    """Train deconv with grid of (hidden_dim, lr).  Records validation RMSE."""
    import torch
    import torch.nn.functional as F
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    root = HCC if cancer == "hcc" else LUAD
    npz = np.load(root / "data" / "processed" / "pseudobulks.npz", allow_pickle=True)
    X, Y = npz["X"], npz["Y"]
    n_genes, n_sub = X.shape[1], Y.shape[1]

    perm = np.random.default_rng(0).permutation(len(X))
    cut = int(0.85 * len(X))
    tr, va = perm[:cut], perm[cut:]
    dl_tr = lambda bs: DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(Y[tr])),
                                   batch_size=bs, shuffle=True)
    dl_va = DataLoader(TensorDataset(torch.from_numpy(X[va]), torch.from_numpy(Y[va])),
                       batch_size=256)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    hidden_dims = [64, 128, 256, 512]
    lrs = [1e-4, 5e-4, 2e-3, 5e-3]

    results = np.full((len(hidden_dims), len(lrs)), np.nan)

    def make_model(hidden):
        return nn.Sequential(
            nn.LayerNorm(n_genes),
            nn.Linear(n_genes, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_sub),
            nn.Softmax(dim=-1),
        ).to(device)

    for i, hd in enumerate(hidden_dims):
        for j, lr in enumerate(lrs):
            model = make_model(hd)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
            best = float("inf"); bad = 0
            for ep in range(40):
                model.train()
                for xb, yb in dl_tr(64):
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    pred = model(xb)
                    loss = F.mse_loss(pred, yb) + 0.1 * F.kl_div((pred + 1e-8).log(), yb + 1e-8, reduction="batchmean")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    se = 0.0
                    for xb, yb in dl_va:
                        pr = model(xb.to(device))
                        se += ((pr.cpu() - yb) ** 2).sum().item()
                rmse = (se / (len(va) * n_sub)) ** 0.5
                if rmse < best - 1e-4:
                    best = rmse; bad = 0
                else:
                    bad += 1
                    if bad >= 6: break
            results[i, j] = best
            print(f"  {cancer} hd={hd} lr={lr}: RMSE {best:.4f}")
    return results, hidden_dims, lrs


def figS4_make():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, cancer, color in [(axes[0], "hcc", C_HCC), (axes[1], "luad", C_LUAD)]:
        print(f"== {cancer.upper()} sensitivity grid ==")
        R, hidden_dims, lrs = figS4_hyper_sensitivity(cancer)
        im = ax.imshow(R, aspect="auto", cmap="viridis_r")
        ax.set_xticks(range(len(lrs))); ax.set_xticklabels([f"{lr:.0e}" for lr in lrs])
        ax.set_yticks(range(len(hidden_dims))); ax.set_yticklabels(hidden_dims)
        ax.set_xlabel("learning rate"); ax.set_ylabel("hidden_dim")
        ax.set_title(f"{cancer.upper()} DeconvMLP RMSE")
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                ax.text(j, i, f"{R[i,j]:.3f}", ha="center", va="center",
                        fontsize=7, color="white" if R[i,j] > R.mean() else "black")
        plt.colorbar(im, ax=ax, label="val RMSE", fraction=0.04)
    fig.suptitle("Supp Fig S4 | DeconvMLP hyperparameter sensitivity (hidden_dim × lr grid)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS4_hyper_sensitivity")


# =============================================================================
# S5: TCGA AJCC stage stratification
# =============================================================================
def figS5_stage_stratification():
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for row, (root, cancer, color, star_clusters) in enumerate([
        (HCC, "hcc", C_HCC, ["4", "8", "6"]),
        (LUAD, "luad", C_LUAD, ["3", "1", "20"]),
    ]):
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        tcga_key = "tcga_lihc" if cancer == "hcc" else "tcga_luad"
        clin = pd.read_csv(root / "data" / "bulk" / tcga_key / "clinical.tsv", sep="\t", low_memory=False)
        cols = list(clin.columns)
        sample_col = next((c for c in cols if c.lower() in ("sample","sampleid","sample_id")), cols[0])
        stage_col = next((c for c in cols if ("ajcc" in c.lower() or "pathologic_stage" in c.lower()) and "stage" in c.lower()), None)
        if stage_col is None:
            for ax_inner in axes[row]: ax_inner.axis("off")
            continue
        clin_sub = clin[[sample_col, stage_col]].copy()
        clin_sub.columns = ["sample", "stage"]
        def _stg(s):
            s = str(s)
            for k, v in [("Stage IV","IV"),("Stage III","III"),("Stage II","II"),("Stage I","I")]:
                if k in s: return v
            return None
        clin_sub["stage_g"] = clin_sub["stage"].map(_stg)
        clin_sub = clin_sub.dropna()
        merged = comp[comp["cohort"]==tcga_key].merge(clin_sub, on="sample")
        stage_order = ["I","II","III","IV"]
        for col_i, cid in enumerate(star_clusters):
            ax = axes[row, col_i]
            data = [merged[merged["stage_g"]==s][f"prop__{cid}"].dropna().values for s in stage_order]
            bp = ax.boxplot(data, labels=stage_order, patch_artist=True,
                            boxprops=dict(facecolor=color, alpha=0.4),
                            medianprops=dict(color="black"))
            from scipy.stats import kruskal
            try:
                vs = [d for d in data if len(d) > 0]
                if len(vs) >= 2: _, p = kruskal(*vs)
                else: p = float("nan")
            except Exception:
                p = float("nan")
            ax.set_title(f"{cancer.upper()} {cid}  (Kruskal p={p:.2g})", fontsize=9)
            ax.set_xlabel("AJCC stage"); ax.set_ylabel(f"prop_{cid}")
    fig.suptitle("Supp Fig S5 | Subpopulation fraction across AJCC tumor stage (TCGA cohorts)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    save(fig, "figS5_stage_stratification")


# =============================================================================
# S6: LUAD tLung vs nLung subpop composition (Sample_Origin labels in GSE131907)
# =============================================================================
def figS6_tumor_normal():
    import scanpy as sc
    a = sc.read_h5ad(LUAD / "data" / "processed" / "scrna_subpops.h5ad")
    if "Sample_Origin" not in a.obs.columns:
        print("Sample_Origin not in adata.obs; using subpop alone")
        # fallback
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "Sample_Origin annotation not available", ha="center")
        save(fig, "figS6_tumor_normal"); return
    # Compute fraction of each subpop per Sample_Origin
    df = a.obs.groupby(["Sample_Origin", "subpop"]).size().unstack(fill_value=0)
    df = df.div(df.sum(axis=1), axis=0) * 100
    # Pick our subset (tLung vs nLung; the dataset has these annotated)
    if "tLung" not in df.index or "nLung" not in df.index:
        print("tLung/nLung missing in Sample_Origin"); return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios":[1.4, 1]})

    # Panel A: stacked bar
    ax = axes[0]
    origins = ["nLung", "tLung", "mLN", "mBrain", "PE", "tL/B", "nLN"]
    present = [o for o in origins if o in df.index]
    use = df.loc[present]
    cmap = plt.cm.tab20
    bottom = np.zeros(len(present))
    for j, sub in enumerate(use.columns):
        ax.bar(present, use[sub].values, bottom=bottom, color=cmap(j % 20),
               label=f"L{sub}" if j < 32 else None, width=0.7, edgecolor="white", linewidth=0.5)
        bottom += use[sub].values
    ax.set_ylabel("% cells")
    ax.set_title("A. LUAD subpop composition across tissue origin")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), ncol=2, fontsize=6, title="subpop")
    ax.set_xticklabels(present, rotation=45)

    # Panel B: tumor-enriched delta (tLung - nLung)
    ax = axes[1]
    delta = (df.loc["tLung"] - df.loc["nLung"]).sort_values()
    colors = [C_PROTECT if v < 0 else C_ADVERSE for v in delta.values]
    ax.barh([f"L{s}" for s in delta.index], delta.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("% tLung − % nLung")
    ax.set_title("B. Tumor-enriched (right) vs normal-enriched (left) subpops")

    fig.suptitle("Supp Fig S6 | LUAD tumor vs normal lung subpopulation composition (GSE131907 Sample_Origin)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS6_tumor_vs_normal")


# =============================================================================
# S7: Classical signature comparison (Hallmark Immune, IFN, etc.)
# =============================================================================
def figS7_signature_comparison():
    """Compute simple Hallmark-immune-cell signature scores in bulk and compare
    correlation with our DeconvMLP subpop fractions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (root, cancer, tcga_key, color) in zip(
            axes, [(HCC, "hcc", "tcga_lihc", C_HCC), (LUAD, "luad", "tcga_luad", C_LUAD)]):
        # Load bulk expr
        expr_f = root / "data" / "bulk" / tcga_key / "expression.tsv.gz"
        try:
            expr = pd.read_csv(expr_f, sep="\t", index_col=0).T  # samples x genes
        except Exception as e:
            ax.text(0.5, 0.5, f"expr load failed:{e}", ha="center"); ax.axis("off"); continue
        # Compute three classical immune signatures (mean log-expression of curated gene sets)
        SIGS = {
            "CD8 T":        ["CD8A","CD8B","CD3D","CD3E","CD3G","GZMA","GZMB","PRF1","IFNG"],
            "NK":           ["NCAM1","FCGR3A","KLRD1","KLRF1","NKG7","GNLY"],
            "Plasma cell":  ["JCHAIN","IGHA1","IGHG1","IGHG2","IGHG3","MZB1","DERL3"],
            "TAM-M2":       ["CD163","MRC1","MSR1","CSF1R","ARG1","TGFB1"],
            "Proliferation":["MKI67","TOP2A","BIRC5","UBE2C","STMN1","CCNB1"],
        }
        sig_scores = pd.DataFrame(index=expr.index)
        for name, gs in SIGS.items():
            inter = [g for g in gs if g in expr.columns]
            if len(inter) >= 3:
                sig_scores[name] = expr[inter].mean(axis=1)
        # Load our subpop compositions
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        comp_tcga = comp[comp["cohort"]==tcga_key].set_index("sample")
        prop_cols = [c for c in comp_tcga.columns if c.startswith("prop__")]
        # Intersect samples
        common = sig_scores.index.intersection(comp_tcga.index)
        if len(common) < 30:
            ax.text(0.5, 0.5, f"too few samples: {len(common)}", ha="center"); ax.axis("off"); continue
        sig_scores = sig_scores.loc[common]
        props = comp_tcga.loc[common, prop_cols]
        # Compute Pearson correlation matrix subpop × signature
        from scipy.stats import pearsonr
        corr = np.zeros((len(prop_cols), len(SIGS)))
        for i, pc in enumerate(prop_cols):
            for j, sig in enumerate(sig_scores.columns):
                v_p = props[pc].values; v_s = sig_scores[sig].values
                m = ~(np.isnan(v_p) | np.isnan(v_s))
                if m.sum() < 10: corr[i,j]=np.nan; continue
                corr[i,j] = pearsonr(v_p[m], v_s[m])[0]
        # Show top 10 subpops by max |correlation|
        max_abs = np.nanmax(np.abs(corr), axis=1)
        top_idx = np.argsort(-max_abs)[:12]
        sub = corr[top_idx]
        im = ax.imshow(sub, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_yticks(range(len(top_idx)))
        ax.set_yticklabels([f"{cancer.upper()[0]}{prop_cols[i].split('__')[1]}" for i in top_idx], fontsize=8)
        ax.set_xticks(range(len(sig_scores.columns)))
        ax.set_xticklabels(sig_scores.columns, rotation=30, ha="right")
        ax.set_title(f"{cancer.upper()} — top 12 subpops × classical sigs")
        plt.colorbar(im, ax=ax, label="Pearson r", fraction=0.04)
    fig.suptitle("Supp Fig S7 | DeconvMLP subpopulation fractions vs classical immune signatures (TCGA)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS7_signature_concordance")


# =============================================================================
# S8: cross-cohort transfer (CoxNN trained on TCGA, evaluated on GSE)
# =============================================================================
def figS8_cross_cohort_transfer():
    import torch
    from lifelines.utils import concordance_index
    from src.models import CoxNN, cox_ph_loss

    def _tcga_surv(root, tcga_key):
        d = pd.read_csv(root / "data" / "bulk" / tcga_key / "survival.tsv", sep="\t")
        return d.rename(columns={"OS":"event","OS.time":"time"})[["sample","time","event"]].dropna()

    def _gse14520_surv():
        d = pd.read_csv(HCC / "data" / "bulk" / "gse14520" / "extra_supplement.txt.gz", sep="\t")
        gsm = next(c for c in d.columns if "Affy_GSM" in c)
        tc = next(c for c in d.columns if "Survival months" in c)
        ec = next(c for c in d.columns if c.strip() == "Survival status")
        s = d[[gsm,tc,ec]].rename(columns={gsm:"sample",tc:"time",ec:"event"})
        s["time"]=pd.to_numeric(s["time"],errors="coerce")
        s["event"]=pd.to_numeric(s["event"],errors="coerce").fillna(0).astype(int)
        return s[s["sample"].astype(str).str.startswith("GSM")].dropna()

    def _gse76427_surv():
        f = HCC / "data" / "bulk" / "gse76427" / "matrix.txt.gz"
        samples=[]; chars=[]
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if line.startswith("!Sample_geo_accession"):
                    samples=[s.strip('"') for s in line.strip().split("\t")[1:]]
                elif line.startswith("!Sample_characteristics"):
                    chars.append(line.strip().split("\t"))
        t=e=None
        for tok in chars:
            cells=[c.strip('"') for c in tok[1:]]
            s0=next((c for c in cells if c),"").lower()
            if t is None and "duryears_os" in s0:
                t=[float(c.split(":")[-1].strip()) if c else np.nan for c in cells]
            if e is None and "event_os" in s0:
                e=[int(c.split(":")[-1].strip()) if c else 0 for c in cells]
        if t is None or e is None: return pd.DataFrame()
        n=min(len(samples),len(t),len(e))
        return pd.DataFrame({"sample":samples[:n],"time":t[:n],"event":e[:n]}).dropna()

    def _geo_surv(root, cohort):
        import re
        f = root / "data" / "bulk" / cohort / "matrix.txt.gz"
        if not f.exists(): return pd.DataFrame()
        samples=[]; chars=[]
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if line.startswith("!Sample_geo_accession"):
                    samples=[s.strip('"') for s in line.strip().split("\t")[1:]]
                elif line.startswith("!Sample_characteristics"):
                    chars.append(line.strip().split("\t"))
        t=e=None
        for tok in chars:
            cells=[c.strip('"') for c in tok[1:]]
            s0=next((c for c in cells if c),"").lower()
            if t is None and any(k in s0 for k in ["months","follow","time","duration"]):
                t=[float(re.search(r"[-+]?\d*\.?\d+", c).group()) if re.search(r"[-+]?\d*\.?\d+", c) else np.nan for c in cells]
            if e is None and any(k in s0 for k in ["status","vital","event","death","deceased"]):
                def _st(c):
                    cl=str(c).lower()
                    if any(k in cl for k in ["dead","deceased","death","recur","yes","1"]): return 1
                    if any(k in cl for k in ["alive","no","censor","0"]): return 0
                    return 0
                e=[_st(c) for c in cells]
        if t is None or e is None: return pd.DataFrame()
        n=min(len(samples),len(t),len(e))
        return pd.DataFrame({"sample":samples[:n],"time":t[:n],"event":e[:n]}).dropna()

    results = []
    for root, cancer, tcga_key, extra in [
        (HCC, "hcc", "tcga_lihc", {"gse14520": _gse14520_surv, "gse76427": _gse76427_surv}),
        (LUAD, "luad", "tcga_luad", {"gse72094": lambda: _geo_surv(LUAD,"gse72094"),
                                     "gse68465": lambda: _geo_surv(LUAD,"gse68465")}),
    ]:
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        prop_cols = [c for c in comp.columns if c.startswith("prop__")]
        # Train on TCGA
        tcga = comp[comp["cohort"]==tcga_key].merge(_tcga_surv(root, tcga_key), on="sample")
        if len(tcga) < 50: continue
        X_tr = tcga[prop_cols].values.astype(np.float32)
        t_tr = tcga["time"].values.astype(np.float32)
        e_tr = tcga["event"].values.astype(np.float32)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = CoxNN(X_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        Xt = torch.from_numpy(X_tr).to(device); tt = torch.from_numpy(t_tr).to(device); et = torch.from_numpy(e_tr).to(device)
        for ep in range(200):
            model.train(); opt.zero_grad()
            loss = cox_ph_loss(model(Xt), tt, et)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            hz_tr = -model(Xt).cpu().numpy()
        c_tr = concordance_index(t_tr, hz_tr, e_tr)
        results.append({"cancer": cancer, "cohort": tcga_key, "split": "TCGA-train",
                        "n": len(tcga), "c_index": c_tr})

        # Evaluate on independent cohorts
        for name, fn in extra.items():
            s = fn()
            if s is None or len(s) == 0: continue
            test = comp[comp["cohort"]==name].merge(s, on="sample")
            if len(test) < 30: continue
            Xt2 = torch.from_numpy(test[prop_cols].values.astype(np.float32)).to(device)
            with torch.no_grad(): hz = -model(Xt2).cpu().numpy()
            ci = concordance_index(test["time"].values, hz, test["event"].values)
            results.append({"cancer": cancer, "cohort": name, "split": "external",
                            "n": len(test), "c_index": ci})

    df = pd.DataFrame(results)
    df.to_csv(OUT / "transfer_results.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"TCGA-train":"#1f77b4", "external":"#d62728"}
    for i, row in df.iterrows():
        ax.bar(i, row["c_index"], color=colors[row["split"]],
               label=row["split"] if i < 2 else "")
        ax.text(i, row["c_index"]+0.01, f"{row['c_index']:.2f}\nn={row['n']}",
                ha="center", fontsize=7)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.6)
    ax.set_xticks(range(len(df))); ax.set_xticklabels(df["cancer"].str.upper()+"\n"+df["cohort"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("c-index")
    ax.set_title("Supp Fig S8 | Cross-cohort transfer learning (CoxNN trained on TCGA, applied to external cohorts)")
    ax.set_ylim(0.3, 0.85)
    handles = [plt.Rectangle((0,0),1,1,color=c) for c in colors.values()]
    ax.legend(handles, list(colors.keys()))
    plt.tight_layout()
    save(fig, "figS8_cross_cohort_transfer")


# =============================================================================
# S9: TCGA molecular subtype concordance (HCC iClusters, LUAD TRU/PI/PP)
# =============================================================================
def figS9_molecular_subtype():
    """Cross-tabulate composite risk score / star subpop fractions with TCGA molecular subtypes."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (root, cancer, tcga_key) in zip(axes, [(HCC,"hcc","tcga_lihc"), (LUAD,"luad","tcga_luad")]):
        comp = pd.read_parquet(root / "data" / "processed" / "bulk_compositions.parquet")
        clin = pd.read_csv(root / "data" / "bulk" / tcga_key / "clinical.tsv", sep="\t", low_memory=False)
        cols = list(clin.columns)
        sample_col = next((c for c in cols if c.lower() in ("sample","sampleid","sample_id")), cols[0])
        # Find molecular subtype field
        subtype_col = None
        for cand in ["expression_subtype","mRNA_cluster","molecular_subtype","integrative_cluster",
                     "RNA_subtype","Hoshida","iCluster_assignment","TCGA_expression_subtype","SUBTYPE"]:
            for c in cols:
                if cand.lower() in c.lower():
                    subtype_col = c; break
            if subtype_col: break
        if subtype_col is None:
            ax.text(0.5, 0.5, f"no molecular subtype column found in TCGA-{cancer.upper()}",
                    ha="center", transform=ax.transAxes)
            ax.axis("off"); continue
        clin_sub = clin[[sample_col, subtype_col]].rename(columns={sample_col:"sample", subtype_col:"subtype"})
        clin_sub["subtype"] = clin_sub["subtype"].astype(str).str.strip()
        clin_sub = clin_sub[clin_sub["subtype"].notna() & (clin_sub["subtype"]!="nan") & (clin_sub["subtype"]!="")]
        if len(clin_sub) < 20:
            ax.text(0.5, 0.5, f"too few annotated samples ({len(clin_sub)})", ha="center", transform=ax.transAxes)
            ax.axis("off"); continue
        # Compute composite risk per sample
        meta = pd.read_csv(root / "results" / "survival" / "meta_analysis.csv")
        star = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(8)
        weights = {f"prop__{c}": float(meta[meta['feature']==f'prop__{c}'].iloc[0]['logHR_pooled'])
                   for c in star["feature"].str.replace("prop__","")}
        comp = comp.copy()
        comp["risk_score"] = (comp[list(weights)] * pd.Series(weights)).sum(axis=1)
        merged = comp[comp["cohort"]==tcga_key].merge(clin_sub, on="sample")
        subtypes = merged["subtype"].value_counts().head(8).index.tolist()
        merged = merged[merged["subtype"].isin(subtypes)]
        data = [merged[merged["subtype"]==s]["risk_score"].values for s in subtypes]
        ax.boxplot(data, labels=[f"{s}\nn={len(merged[merged['subtype']==s])}" for s in subtypes],
                   patch_artist=True,
                   boxprops=dict(facecolor=C_HCC if cancer=="hcc" else C_LUAD, alpha=0.4))
        from scipy.stats import kruskal
        try: _, p = kruskal(*[d for d in data if len(d)>0])
        except Exception: p = float("nan")
        ax.set_title(f"{cancer.upper()} composite risk by {subtype_col}\nKruskal p={p:.2g}", fontsize=9)
        ax.set_ylabel("composite risk score")
        ax.tick_params(axis="x", rotation=20, labelsize=7)

    fig.suptitle("Supp Fig S9 | Cell-state composite risk vs TCGA molecular subtypes",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "figS9_molecular_subtype")


if __name__ == "__main__":
    print("==generating extra supplementary figures==")
    for fn, name in [
        (figS4_make,               "S4 hyperparameter sensitivity"),
        (figS5_stage_stratification, "S5 stage stratification"),
        (figS6_tumor_normal,        "S6 tumor vs normal lung"),
        (figS7_signature_comparison,"S7 classical signature concordance"),
        (figS8_cross_cohort_transfer,"S8 cross-cohort transfer"),
        (figS9_molecular_subtype,   "S9 molecular subtype"),
    ]:
        print(f"-- {name} --")
        try: fn()
        except Exception as e:
            import traceback
            print(f"FAIL {name}: {e}\n{traceback.format_exc()}")
    print(f"==done. outputs in {OUT}==")
