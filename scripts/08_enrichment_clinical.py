"""Stage 08 — enrichment + clinical analyses to strengthen the paper.

Adds:
  A) Hallmark + KEGG pathway enrichment on top-5 prognostic subpops (gseapy)
  B) Multivariate Cox: subpop adjusted for clinical (age, stage, sex) in TCGA
  C) Composite risk score and tertile stratification across 3 cohorts
  D) Hepatocyte-differentiation index (C4 vs C3+C6)
  E) Linear (NNLS) deconvolution baseline -> compare to DeconvMLP
  F) Bootstrap CIs for the meta-analysis hazard ratios

Outputs all to results/enrichment/ and results/clinical/.
"""

from __future__ import annotations

import json
import os
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.utils import DATA, RESULTS, MODELS, setup_logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = setup_logging("08_enrichment_clinical")

OUT_E = RESULTS / "enrichment"; OUT_E.mkdir(parents=True, exist_ok=True)
OUT_C = RESULTS / "clinical"; OUT_C.mkdir(parents=True, exist_ok=True)

# Star subpops from v3.1 meta-analysis.
STAR_SUBPOPS = {
    "4":  "Differentiated hepatocyte (PROTECTIVE)",
    "8":  "Cytotoxic NK/T (adverse)",
    "6":  "Proliferative tumor (adverse)",
    "3":  "Dedifferentiated hepatocyte (adverse)",
    "28": "Plasma cell (adverse)",
}


# -------------------------------------------------------------------- (A)
def pathway_enrichment():
    """Hallmark + KEGG ORA on each star subpop's top markers."""
    try:
        import gseapy
    except ImportError:
        log.warning("gseapy missing — skipping"); return None

    markers = pd.read_csv(RESULTS / "tables" / "cluster_markers.csv")
    rows = []
    for cid, desc in STAR_SUBPOPS.items():
        m = markers[markers["cluster"].astype(str) == cid].sort_values("rank")
        gene_list = m.head(50)["gene"].dropna().astype(str).tolist()
        if len(gene_list) < 10:
            log.warning("cluster %s: too few markers (%d)", cid, len(gene_list)); continue

        for gs in ["MSigDB_Hallmark_2020", "KEGG_2021_Human"]:
            try:
                er = gseapy.enrichr(gene_list=gene_list, gene_sets=gs,
                                    outdir=None, no_plot=True).results
                er["cluster"] = cid; er["cluster_role"] = desc; er["library"] = gs
                # Keep top 10 by adjusted p
                er = er.sort_values("Adjusted P-value").head(10)
                rows.append(er[["cluster","cluster_role","library","Term",
                                "Overlap","P-value","Adjusted P-value",
                                "Combined Score","Genes"]])
                log.info("[%s | %s] top term: %s (p_adj=%.2e)", cid, gs,
                         er.iloc[0]["Term"], er.iloc[0]["Adjusted P-value"])
            except Exception as e:
                log.warning("enrichr failed for %s/%s: %s", cid, gs, e)

    if not rows:
        log.warning("no enrichment results"); return None
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT_E / "pathway_enrichment_top.csv", index=False)
    log.info("pathway enrichment -> %d rows", len(out))

    # Dotplot per cluster (top 5 terms from Hallmark)
    fig, axes = plt.subplots(1, len(STAR_SUBPOPS), figsize=(16, 4), sharey=False)
    for ax, (cid, desc) in zip(axes, STAR_SUBPOPS.items()):
        sub = out[(out["cluster"]==cid) & (out["library"]=="MSigDB_Hallmark_2020")].head(5)
        if sub.empty:
            ax.text(0.5, 0.5, "no hits", ha="center"); ax.axis("off"); continue
        y = np.arange(len(sub))
        ax.barh(y, -np.log10(sub["Adjusted P-value"].clip(lower=1e-300)),
                color=("#1f77b4" if cid=="4" else "#d62728"))
        ax.set_yticks(y); ax.set_yticklabels([t[:30] for t in sub["Term"]], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("-log10(p_adj)", fontsize=8)
        ax.set_title(f"C{cid}: {desc[:25]}", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS / "figures" / "fig7_hallmark_enrichment.png", dpi=180)
    plt.close()
    return out


# -------------------------------------------------------------------- (B)
def multivariate_cox_tcga():
    """Multivariate Cox: 5 star subpops + age + stage in TCGA-LIHC."""
    from lifelines import CoxPHFitter
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet")
    tcga = comp[comp["cohort"]=="tcga_lihc"].copy()

    # TCGA survival
    surv = pd.read_csv(DATA / "bulk" / "tcga_lihc" / "survival.tsv", sep="\t")
    surv = surv.rename(columns={"OS": "event", "OS.time": "time"})[["sample","time","event"]].dropna()

    # TCGA clinical
    clin = pd.read_csv(DATA / "bulk" / "tcga_lihc" / "clinical.tsv", sep="\t")
    # Find age + stage columns flexibly
    age_col = next((c for c in clin.columns if "age" in c.lower() and "diagnos" in c.lower()), None)
    stage_col = next((c for c in clin.columns if "ajcc" in c.lower() and "stage" in c.lower() and "patho" in c.lower()), None)
    if age_col is None or stage_col is None:
        log.warning("clinical columns missing (age=%s, stage=%s) — fallback to TCGA-only Cox", age_col, stage_col)
        clin_sub = pd.DataFrame()
    else:
        clin_sub = clin[["sampleID" if "sampleID" in clin.columns else clin.columns[0], age_col, stage_col]].copy()
        clin_sub.columns = ["sample", "age", "stage"]
        # encode stage as integer (I/II/III/IV)
        stage_map = {"Stage I":1,"Stage II":2,"Stage III":3,"Stage IIIA":3,"Stage IIIB":3,
                     "Stage IIIC":3,"Stage IV":4,"Stage IVA":4,"Stage IVB":4}
        clin_sub["stage_n"] = clin_sub["stage"].map(stage_map)
        clin_sub["age"] = pd.to_numeric(clin_sub["age"], errors="coerce")
        clin_sub = clin_sub[["sample","age","stage_n"]].dropna()

    df = tcga.merge(surv, on="sample").merge(clin_sub, on="sample", how="left")
    log.info("TCGA multivariate dataset: %d patients", len(df))

    rows = []
    for cid in STAR_SUBPOPS.keys():
        col = f"prop__{cid}"
        if col not in df.columns: continue
        # Univariate first
        try:
            uni = CoxPHFitter(penalizer=0.01).fit(df[[col,"time","event"]].dropna(),
                                                   duration_col="time", event_col="event")
            uni_p = uni.summary.iloc[0]["p"]; uni_hr = uni.summary.iloc[0]["exp(coef)"]
        except Exception:
            uni_p, uni_hr = float("nan"), float("nan")

        # Multivariate (adjust age + stage if available)
        feats = [col]
        if "age" in df.columns and "stage_n" in df.columns:
            feats += ["age", "stage_n"]
        sub = df[feats + ["time", "event"]].dropna()
        if len(sub) < 30: continue
        try:
            mv = CoxPHFitter(penalizer=0.01).fit(sub, duration_col="time", event_col="event")
            r = mv.summary.loc[col].to_dict()
            r.update({"cluster": cid, "uni_p": uni_p, "uni_hr": uni_hr,
                      "covariates": ",".join(feats[1:]), "n": len(sub)})
            rows.append(r)
        except Exception as e:
            log.warning("MV cox failed for %s: %s", cid, e)

    if rows:
        out = pd.DataFrame(rows).rename(columns={"p":"mv_p","exp(coef)":"mv_hr"})
        out.to_csv(OUT_C / "multivariate_cox_tcga.csv", index=False)
        log.info("multivariate Cox written, %d clusters", len(out))
        return out
    return None


# -------------------------------------------------------------------- (C)
def composite_risk_score():
    """Linear combo of top adverse - top protective; tertile stratification, 3-cohort KM."""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test

    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet")

    # Use the meta-analysis pooled log-HRs as the weights for star subpops.
    meta = pd.read_csv(RESULTS / "survival" / "meta_analysis.csv")
    weights = {}
    for cid in STAR_SUBPOPS.keys():
        sub = meta[meta["feature"] == f"prop__{cid}"]
        if not sub.empty:
            weights[f"prop__{cid}"] = float(sub.iloc[0]["logHR_pooled"])
    log.info("composite weights: %s", weights)
    if not weights:
        return None

    risk = (comp[list(weights)] * pd.Series(weights)).sum(axis=1)
    comp = comp.copy()
    comp["risk_score"] = risk

    # Survival per cohort
    surv_lookup = {
        "tcga_lihc": _load_tcga_surv,
        "gse14520":  _load_gse14520_surv,
        "gse76427":  _load_gse76427_surv,
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    summary = []
    for ax, (cohort, fn) in zip(axes, surv_lookup.items()):
        s = fn()
        sub = comp[comp["cohort"] == cohort].merge(s, on="sample")
        if len(sub) < 30:
            ax.text(0.5, 0.5, f"{cohort}: n={len(sub)}", ha="center"); ax.axis("off"); continue
        # Tertile split
        q1, q2 = sub["risk_score"].quantile([1/3, 2/3]).values
        sub["risk_group"] = pd.cut(sub["risk_score"], bins=[-np.inf, q1, q2, np.inf],
                                    labels=["Low", "Med", "High"])
        for lab, color in [("Low","#2ca02c"),("Med","#ff7f0e"),("High","#d62728")]:
            ss = sub[sub["risk_group"]==lab]
            if len(ss)==0: continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color)
        try:
            mlr = multivariate_logrank_test(sub["time"], sub["risk_group"], sub["event"])
            p = mlr.p_value
        except Exception:
            p = float("nan")
        ax.set_title(f"{cohort}\n3-group logrank p={p:.2e}")
        ax.set_xlabel("time"); ax.set_ylabel("OS")
        summary.append({"cohort": cohort, "n": len(sub), "logrank_p": p, "q1":q1, "q2":q2})

    plt.tight_layout()
    plt.savefig(RESULTS / "figures" / "fig8_composite_risk_KM.png", dpi=180)
    plt.close()
    pd.DataFrame(summary).to_csv(OUT_C / "composite_risk_summary.csv", index=False)
    log.info("composite risk -> %s", summary)
    return summary


def _load_tcga_surv():
    d = pd.read_csv(DATA / "bulk" / "tcga_lihc" / "survival.tsv", sep="\t")
    return d.rename(columns={"OS":"event","OS.time":"time"})[["sample","time","event"]].dropna()


def _load_gse14520_surv():
    d = pd.read_csv(DATA / "bulk" / "gse14520" / "extra_supplement.txt.gz", sep="\t")
    gsm = next(c for c in d.columns if "Affy_GSM" in c)
    tcol = next(c for c in d.columns if "Survival months" in c)
    ecol = next(c for c in d.columns if c.strip()=="Survival status")
    s = d[[gsm,tcol,ecol]].rename(columns={gsm:"sample",tcol:"time",ecol:"event"})
    s["time"] = pd.to_numeric(s["time"], errors="coerce")
    s["event"] = pd.to_numeric(s["event"], errors="coerce").fillna(0).astype(int)
    return s[s["sample"].astype(str).str.startswith("GSM")].dropna()


def _load_gse76427_surv():
    import gzip
    f = DATA / "bulk" / "gse76427" / "matrix.txt.gz"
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
        if t is None and ("duryears_os" in s0):
            t=[float(c.split(":")[-1].strip()) if c else np.nan for c in cells]
        if e is None and ("event_os" in s0):
            e=[int(c.split(":")[-1].strip()) if c else 0 for c in cells]
    if t is None or e is None: return pd.DataFrame()
    n = min(len(samples),len(t),len(e))
    return pd.DataFrame({"sample":samples[:n],"time":t[:n],"event":e[:n]}).dropna()


# -------------------------------------------------------------------- (D)
def hepatocyte_diff_index():
    """C4 - mean(C3, C6): protective minus adverse — the differentiation axis."""
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet").copy()
    comp["diff_index"] = comp["prop__4"] - 0.5 * (comp["prop__3"] + comp["prop__6"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    summary = []
    for ax, cohort in zip(axes, ["tcga_lihc","gse14520","gse76427"]):
        surv_fn = {"tcga_lihc":_load_tcga_surv,"gse14520":_load_gse14520_surv,"gse76427":_load_gse76427_surv}[cohort]
        s = surv_fn()
        sub = comp[comp["cohort"]==cohort].merge(s, on="sample")
        if len(sub) < 30:
            ax.axis("off"); continue
        med = sub["diff_index"].median()
        sub["grp"] = np.where(sub["diff_index"]>=med, "high(differentiated)", "low")
        for lab, color in [("high(differentiated)","#2ca02c"),("low","#d62728")]:
            ss = sub[sub["grp"]==lab]
            if not len(ss): continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color)
        hi=sub[sub["grp"]=="high(differentiated)"]; lo=sub[sub["grp"]=="low"]
        p = logrank_test(hi["time"], lo["time"], hi["event"], lo["event"]).p_value
        try:
            cph = CoxPHFitter(penalizer=0.01).fit(sub[["diff_index","time","event"]].dropna(),
                                                  duration_col="time", event_col="event")
            di_hr = cph.summary.iloc[0]["exp(coef)"]; di_p = cph.summary.iloc[0]["p"]
        except Exception:
            di_hr=di_p=float("nan")
        ax.set_title(f"{cohort}\nHR={di_hr:.3g}  p={di_p:.2e}  logrank p={p:.2e}")
        ax.set_xlabel("time"); ax.set_ylabel("OS")
        summary.append({"cohort":cohort,"n":len(sub),"HR":di_hr,"cox_p":di_p,"logrank_p":p})
    plt.tight_layout()
    plt.savefig(RESULTS / "figures" / "fig9_differentiation_index.png", dpi=180)
    plt.close()
    pd.DataFrame(summary).to_csv(OUT_C / "differentiation_index_summary.csv", index=False)
    log.info("diff_index -> %s", summary)
    return summary


# -------------------------------------------------------------------- (E)
def nnls_baseline():
    """Linear NNLS deconv on the same pseudobulks for comparison."""
    from scipy.optimize import nnls
    npz = np.load(DATA / "processed" / "pseudobulks.npz", allow_pickle=True)
    X, Y = npz["X"], npz["Y"]
    # signature matrix S: mean log1p-cpm per subpop on the training pseudobulks
    n_sub = Y.shape[1]
    S = np.stack([X[Y[:, k] > Y[:, k].mean()].mean(axis=0) for k in range(n_sub)], axis=1)  # (n_genes, n_sub)

    preds = np.zeros_like(Y)
    for i in range(len(X)):
        try:
            w, _ = nnls(S, X[i])
            preds[i] = w / max(w.sum(), 1e-8)
        except Exception:
            preds[i] = 1.0 / n_sub

    rmse = ((preds - Y) ** 2).mean() ** 0.5
    log.info("NNLS baseline RMSE: %.4f", rmse)

    import torch
    d = torch.load(MODELS / "checkpoints" / "deconv_mlp.pt", map_location="cpu", weights_only=False)
    mlp_rmse = d["best_rmse"]
    pd.DataFrame([{"method":"NNLS(linear)", "rmse":rmse}, {"method":"DeconvMLP", "rmse":mlp_rmse}]).to_csv(
        OUT_C / "deconv_baseline_comparison.csv", index=False)
    log.info("DL %.4f vs NNLS %.4f -> improvement %.1f%%", mlp_rmse, rmse, 100*(rmse - mlp_rmse)/rmse)
    return rmse, mlp_rmse


# -------------------------------------------------------------------- (F)
def bootstrap_meta_HR(n_boot: int = 1000):
    u = pd.read_csv(RESULTS / "survival" / "cox_univariate.csv")
    rng = np.random.default_rng(0)
    results = []
    for feat in [f"prop__{c}" for c in STAR_SUBPOPS.keys()]:
        sub = u[u["feature"] == feat]
        if len(sub) < 2: continue
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(sub), size=len(sub))
            log_hr = sub["coef"].values[idx]
            se = sub["se(coef)"].values[idx]
            w = 1 / (se ** 2 + 1e-12)
            boots.append((log_hr * w).sum() / w.sum())
        boots = np.array(boots)
        results.append({"feature": feat, "median_logHR": float(np.median(boots)),
                        "ci_lo": float(np.percentile(boots, 2.5)),
                        "ci_hi": float(np.percentile(boots, 97.5)),
                        "median_HR": float(np.exp(np.median(boots))),
                        "HR_lo": float(np.exp(np.percentile(boots, 2.5))),
                        "HR_hi": float(np.exp(np.percentile(boots, 97.5))),
                        })
    pd.DataFrame(results).to_csv(RESULTS / "survival" / "meta_bootstrap_ci.csv", index=False)
    log.info("bootstrap CI for %d stars written", len(results))
    return results


def main() -> int:
    log.info("=" * 70)
    log.info("Stage 08 — enrichment + clinical")
    log.info("=" * 70)
    log.info("[A] pathway enrichment ..."); pathway_enrichment()
    log.info("[B] multivariate Cox ...");  multivariate_cox_tcga()
    log.info("[C] composite risk ...");    composite_risk_score()
    log.info("[D] differentiation idx ..."); hepatocyte_diff_index()
    log.info("[E] NNLS baseline ...");      nnls_baseline()
    log.info("[F] bootstrap CIs ...");      bootstrap_meta_HR()
    log.info("Stage 08 done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
