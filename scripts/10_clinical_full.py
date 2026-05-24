"""Stage 10 — comprehensive clinical analyses (cancer-agnostic).

Robust replacement for the stalled stage 08.  All sub-analyses wrapped in
try/except so one failure cannot kill the rest.

Usage:
    SC_RNA_PROJ=/media/z/data_Ext4/sc_RNA      python scripts/10_clinical_full.py hcc
    SC_RNA_PROJ=/media/z/data_Ext4/sc_RNA_luad python scripts/10_clinical_full.py luad

Analyses produced:
  A) Pathway enrichment (Hallmark + KEGG) on top prognostic subpops    -> results/enrichment/
  B) Multivariate Cox: top subpops adjusted for age/stage in TCGA      -> results/clinical/
  C) Composite weighted risk score (from meta logHRs) + tertile KM     -> fig + csv
  D) Differentiation index (cancer-specific protective vs adverse)     -> fig + csv
  E) NNLS linear-deconv baseline (RMSE) vs DeconvMLP                    -> csv
  F) Bootstrap 1000x CI for star subpop pooled HRs                     -> csv
  G) 5-fold CV for CoxNN                                                -> csv
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import traceback
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.utils import setup_logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Args
CANCER = (sys.argv[1] if len(sys.argv) > 1 else "hcc").lower()
PROJ = Path(os.environ.get("SC_RNA_PROJ", "/media/z/data_Ext4/sc_RNA"))
DATA = PROJ / "data"
RESULTS = PROJ / "results"
MODELS = PROJ / "models"

log = setup_logging(f"10_clinical_{CANCER}")
OUT_E = RESULTS / "enrichment"; OUT_E.mkdir(parents=True, exist_ok=True)
OUT_C = RESULTS / "clinical"; OUT_C.mkdir(parents=True, exist_ok=True)
(RESULTS / "figures").mkdir(parents=True, exist_ok=True)

log.info("=" * 78)
log.info("Stage 10 clinical full  cancer=%s  proj=%s", CANCER, PROJ)
log.info("=" * 78)


# --- helpers --------------------------------------------------------------
def _safe(stage_name: str, fn, *args, **kwargs):
    log.info("== %s ==", stage_name)
    try:
        result = fn(*args, **kwargs)
        log.info("[%s] OK", stage_name)
        return result
    except Exception as e:
        log.error("[%s] FAILED: %s", stage_name, e)
        log.error("traceback:\n%s", traceback.format_exc())
        return None


def _read_meta():
    f = RESULTS / "survival" / "meta_analysis.csv"
    if not f.exists(): raise FileNotFoundError(f)
    m = pd.read_csv(f)
    from scipy.stats import norm
    m["p_meta"] = 2 * (1 - norm.cdf(np.abs(m["z"])))
    return m


def _top_subpops(k: int = 5) -> list[str]:
    m = _read_meta()
    return m.reindex(m["z"].abs().sort_values(ascending=False).index).head(k)["feature"].str.replace("prop__", "").tolist()


def _load_clinical_tcga():
    """Robust TCGA clinical loader.  Returns DataFrame with sample, age, stage_n."""
    f = DATA / "bulk" / f"tcga_{'lihc' if CANCER=='hcc' else 'luad'}" / "clinical.tsv"
    if not f.exists():
        log.warning("clinical not found: %s", f); return pd.DataFrame()
    clin = pd.read_csv(f, sep="\t", low_memory=False)
    log.info("clinical loaded: %s columns=%d", clin.shape, len(clin.columns))

    cols = list(clin.columns)
    sample_col = next((c for c in cols if c.lower() in ("sample","sampleid","sample_id")), cols[0])
    age_col   = next((c for c in cols if "age" in c.lower() and ("diag" in c.lower() or "init" in c.lower() or "year" in c.lower())), None)
    stage_col = next((c for c in cols if ("ajcc" in c.lower() or "pathologic_stage" in c.lower()) and "stage" in c.lower()), None)
    sex_col   = next((c for c in cols if c.lower() in ("gender", "sex")), None)

    log.info("detected: sample=%s age=%s stage=%s sex=%s", sample_col, age_col, stage_col, sex_col)
    keep = [sample_col] + [c for c in (age_col, stage_col, sex_col) if c]
    out = clin[keep].copy()
    rename_map = {sample_col: "sample"}
    if age_col:   rename_map[age_col] = "age"
    if stage_col: rename_map[stage_col] = "stage"
    if sex_col:   rename_map[sex_col] = "sex"
    out = out.rename(columns=rename_map)
    if "age" in out.columns:
        out["age"] = pd.to_numeric(out["age"], errors="coerce")
    if "stage" in out.columns:
        stage_map = {f"Stage {r}": i for i, r in enumerate(
            ["I","IA","IB","II","IIA","IIB","III","IIIA","IIIB","IIIC","IV","IVA","IVB"], start=1)}
        # Coarser: I=1, II=2, III=3, IV=4
        def _to_int(s):
            s = str(s)
            for k, v in [("Stage IV", 4), ("Stage III", 3), ("Stage II", 2), ("Stage I", 1)]:
                if k in s: return v
            return np.nan
        out["stage_n"] = out["stage"].map(_to_int)
    if "sex" in out.columns:
        out["sex_n"] = (out["sex"].astype(str).str.upper().str.startswith("F")).astype(int)
    return out


def _load_tcga_surv():
    f = DATA / "bulk" / f"tcga_{'lihc' if CANCER=='hcc' else 'luad'}" / "survival.tsv"
    d = pd.read_csv(f, sep="\t")
    cols = {c.lower(): c for c in d.columns}
    sample_col = cols.get("sample") or list(d.columns)[0]
    out = d.rename(columns={sample_col: "sample",
                            cols.get("os.time") or cols.get("os_time"): "time",
                            cols.get("os"): "event"})[["sample","time","event"]].dropna()
    return out


# --- A: pathway enrichment ----------------------------------------------
def pathway_enrichment(top_k_subpops: int = 6) -> pd.DataFrame:
    import gseapy
    markers = pd.read_csv(RESULTS / "tables" / "cluster_markers.csv")
    star = _top_subpops(top_k_subpops)
    rows = []
    for cid in star:
        m = markers[markers["cluster"].astype(str) == cid].sort_values("rank")
        gene_list = m.head(50)["gene"].dropna().astype(str).tolist()
        if len(gene_list) < 10:
            log.warning("cluster %s: %d markers (too few)", cid, len(gene_list)); continue
        for gs in ["MSigDB_Hallmark_2020", "KEGG_2021_Human"]:
            try:
                er = gseapy.enrichr(gene_list=gene_list, gene_sets=gs, outdir=None, no_plot=True).results
                er["cluster"] = cid; er["library"] = gs
                er = er.sort_values("Adjusted P-value").head(10)
                rows.append(er[["cluster","library","Term","Overlap","P-value",
                                "Adjusted P-value","Combined Score","Genes"]])
                log.info("[%s | %s] top: %s (p_adj=%.2e)", cid, gs, er.iloc[0]["Term"], er.iloc[0]["Adjusted P-value"])
            except Exception as e:
                log.warning("enrichr fail %s/%s: %s", cid, gs, e)
    if not rows: return None
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT_E / f"pathway_top_{CANCER}.csv", index=False)
    return out


# --- B: multivariate Cox -------------------------------------------------
def multivariate_cox(top_k: int = 5) -> pd.DataFrame:
    from lifelines import CoxPHFitter
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet")
    tcga_key = "tcga_lihc" if CANCER == "hcc" else "tcga_luad"
    tcga = comp[comp["cohort"] == tcga_key].copy()
    surv = _load_tcga_surv()
    clin = _load_clinical_tcga()
    df = tcga.merge(surv, on="sample")
    if not clin.empty:
        df = df.merge(clin, on="sample", how="left")
    log.info("multivariate dataset (TCGA): %s", df.shape)

    rows = []
    star = _top_subpops(top_k)
    for cid in star:
        col = f"prop__{cid}"
        if col not in df.columns: continue
        # Build candidate covariate set
        feats = [col]
        for cov in ["age", "stage_n", "sex_n"]:
            if cov in df.columns and df[cov].notna().sum() > 100:
                feats.append(cov)
        sub = df[feats + ["time", "event"]].dropna()
        if len(sub) < 30: continue
        try:
            uni = CoxPHFitter(penalizer=0.01).fit(df[[col,"time","event"]].dropna(),
                                                   duration_col="time", event_col="event")
            uni_p = float(uni.summary.iloc[0]["p"]); uni_hr = float(uni.summary.iloc[0]["exp(coef)"])
        except Exception:
            uni_p, uni_hr = float("nan"), float("nan")
        try:
            mv = CoxPHFitter(penalizer=0.01).fit(sub, duration_col="time", event_col="event")
            r = mv.summary.loc[col].to_dict()
            r.update({"cluster": cid, "uni_p": uni_p, "uni_hr": uni_hr,
                      "covariates": ",".join(feats[1:]) or "none", "n": len(sub)})
            rows.append(r)
            log.info("  C%s: uni HR=%.3g p=%.3g | MV HR=%.3g p=%.3g adj=%s",
                     cid, uni_hr, uni_p, r["exp(coef)"], r["p"], ",".join(feats[1:]))
        except Exception as e:
            log.warning("MV cox failed for C%s: %s", cid, e)
    if not rows: return None
    out = pd.DataFrame(rows).rename(columns={"p":"mv_p","exp(coef)":"mv_hr"})
    out.to_csv(OUT_C / f"multivariate_cox_{CANCER}.csv", index=False)
    return out


# --- C: composite risk score + tertile KM --------------------------------
def composite_risk():
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import multivariate_logrank_test
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet")
    meta = _read_meta()
    # Use top 8 subpops by |z| as predictors
    star = meta.reindex(meta["z"].abs().sort_values(ascending=False).index).head(8)
    weights = {f"prop__{c}": float(meta[meta['feature']==f'prop__{c}'].iloc[0]['logHR_pooled'])
               for c in star["feature"].str.replace("prop__","")}
    log.info("composite weights: %s", weights)
    risk = (comp[list(weights)] * pd.Series(weights)).sum(axis=1)
    comp = comp.copy(); comp["risk_score"] = risk

    cohorts = sorted(comp["cohort"].unique().tolist())
    surv_loaders = {
        "tcga_lihc": _load_tcga_surv if CANCER=="hcc" else lambda: pd.DataFrame(),
        "tcga_luad": _load_tcga_surv if CANCER=="luad" else lambda: pd.DataFrame(),
        "gse14520":  lambda: _load_gse14520_surv(),
        "gse76427":  lambda: _load_gse76427_surv(),
        "gse72094":  lambda: _load_geo_surv("gse72094"),
        "gse68465":  lambda: _load_gse68465_surv(),
    }

    fig, axes = plt.subplots(1, len(cohorts), figsize=(5*len(cohorts), 4), sharey=True)
    if len(cohorts) == 1: axes = [axes]
    summary = []
    for ax, cohort in zip(axes, cohorts):
        fn = surv_loaders.get(cohort, lambda: pd.DataFrame())
        s = fn()
        if s is None or len(s) == 0:
            ax.text(0.5, 0.5, f"{cohort}\nno survival", ha="center"); ax.axis("off"); continue
        merged = comp[comp["cohort"]==cohort].merge(s, on="sample")
        if len(merged) < 30:
            ax.text(0.5, 0.5, f"{cohort}\nn={len(merged)}", ha="center"); ax.axis("off"); continue
        q1, q2 = merged["risk_score"].quantile([1/3, 2/3]).values
        merged["risk_group"] = pd.cut(merged["risk_score"], bins=[-np.inf, q1, q2, np.inf],
                                       labels=["Low","Med","High"])
        for lab, color in [("Low","#2ca02c"),("Med","#ff7f0e"),("High","#d62728")]:
            ss = merged[merged["risk_group"]==lab]
            if len(ss)==0: continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color)
        try:
            p = multivariate_logrank_test(merged["time"], merged["risk_group"], merged["event"]).p_value
        except Exception:
            p = float("nan")
        ax.set_title(f"{cohort}\n3-grp logrank p={p:.2e}\n(n={len(merged)})")
        ax.set_xlabel("time"); ax.set_ylabel("OS")
        summary.append({"cohort":cohort, "n":len(merged), "logrank_p":p, "q1":q1, "q2":q2})
    plt.tight_layout()
    plt.savefig(RESULTS / "figures" / f"fig_risk_KM_{CANCER}.png", dpi=180); plt.close()
    pd.DataFrame(summary).to_csv(OUT_C / f"composite_risk_{CANCER}.csv", index=False)
    return summary


# Survival loaders for non-TCGA cohorts (re-imported here to avoid stage 06 cross-import)
def _load_gse14520_surv():
    f = DATA / "bulk" / "gse14520" / "extra_supplement.txt.gz"
    if not f.exists(): return pd.DataFrame()
    d = pd.read_csv(f, sep="\t")
    gsm = next(c for c in d.columns if "Affy_GSM" in c)
    tc = next(c for c in d.columns if "Survival months" in c)
    ec = next(c for c in d.columns if c.strip()=="Survival status")
    s = d[[gsm,tc,ec]].rename(columns={gsm:"sample",tc:"time",ec:"event"})
    s["time"]  = pd.to_numeric(s["time"], errors="coerce")
    s["event"] = pd.to_numeric(s["event"], errors="coerce").fillna(0).astype(int)
    return s[s["sample"].astype(str).str.startswith("GSM")].dropna()


def _load_gse76427_surv():
    f = DATA / "bulk" / "gse76427" / "matrix.txt.gz"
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
        if t is None and "duryears_os" in s0:
            t=[float(c.split(":")[-1].strip()) if c else np.nan for c in cells]
        if e is None and "event_os" in s0:
            e=[int(c.split(":")[-1].strip()) if c else 0 for c in cells]
    if t is None or e is None: return pd.DataFrame()
    n=min(len(samples),len(t),len(e))
    return pd.DataFrame({"sample":samples[:n],"time":t[:n],"event":e[:n]}).dropna()


def _load_geo_surv(cohort: str):
    """Generic GEO survival loader for LUAD cohorts (e.g., gse72094)."""
    f = DATA / "bulk" / cohort / "matrix.txt.gz"
    if not f.exists(): return pd.DataFrame()
    samples=[]; chars=[]
    with gzip.open(f, "rt") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                samples=[s.strip('"') for s in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics"):
                chars.append(line.strip().split("\t"))
    import re
    t=e=None
    for tok in chars:
        cells=[c.strip('"') for c in tok[1:]]
        s0=next((c for c in cells if c),"").lower()
        if t is None and any(k in s0 for k in ["survival_months","months","follow","time","os_time","duration"]):
            t=[float(re.search(r"[-+]?\d*\.?\d+", c).group()) if re.search(r"[-+]?\d*\.?\d+", c) else np.nan for c in cells]
        if e is None and any(k in s0 for k in ["vital","status","event","death","deceased","recur"]):
            def _stat(c):
                cl=str(c).lower()
                if any(k in cl for k in ["death","deceased","dead","recur","yes","1"]): return 1
                if any(k in cl for k in ["alive","no","censor","0"]): return 0
                return 0
            e=[_stat(c) for c in cells]
    if t is None or e is None: return pd.DataFrame()
    n=min(len(samples),len(t),len(e))
    out = pd.DataFrame({"sample":samples[:n],"time":t[:n],"event":e[:n]}).dropna()
    return out[out["time"] > 0]


def _load_gse68465_surv():
    return _load_geo_surv("gse68465")


# --- D: differentiation index --------------------------------------------
def differentiation_index():
    """For HCC: C4 - 0.5(C3+C6).  For LUAD: top protective - top adverse from meta."""
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet").copy()
    meta = _read_meta()
    # protective = lowest log-HR; adverse = highest log-HR (significant)
    sig = meta[meta["p_meta"] < 0.01]
    if sig.empty: sig = meta.copy()
    prot = sig.sort_values("logHR_pooled").iloc[0]["feature"]
    advs = sig.sort_values("logHR_pooled", ascending=False).iloc[0]["feature"]
    log.info("diff_index = %s - %s (most protective minus most adverse)", prot, advs)
    comp["diff_index"] = comp[prot] - comp[advs]

    cohorts = sorted(comp["cohort"].unique().tolist())
    fig, axes = plt.subplots(1, len(cohorts), figsize=(5*len(cohorts), 4), sharey=True)
    if len(cohorts) == 1: axes = [axes]
    summary = []
    surv_map = {
        "tcga_lihc": _load_tcga_surv if CANCER=="hcc" else lambda: pd.DataFrame(),
        "tcga_luad": _load_tcga_surv if CANCER=="luad" else lambda: pd.DataFrame(),
        "gse14520":  _load_gse14520_surv,
        "gse76427":  _load_gse76427_surv,
        "gse72094":  lambda: _load_geo_surv("gse72094"),
        "gse68465":  _load_gse68465_surv,
    }
    for ax, cohort in zip(axes, cohorts):
        fn = surv_map.get(cohort, lambda: pd.DataFrame())
        s = fn()
        merged = comp[comp["cohort"]==cohort].merge(s, on="sample") if len(s) else pd.DataFrame()
        if len(merged) < 30: ax.axis("off"); continue
        med = merged["diff_index"].median()
        merged["grp"] = np.where(merged["diff_index"]>=med, "high", "low")
        for lab, color in [("high","#2ca02c"),("low","#d62728")]:
            ss = merged[merged["grp"]==lab]
            if not len(ss): continue
            kmf = KaplanMeierFitter().fit(ss["time"], ss["event"], label=f"{lab} (n={len(ss)})")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=color)
        try:
            hi=merged[merged["grp"]=="high"]; lo=merged[merged["grp"]=="low"]
            p = logrank_test(hi["time"], lo["time"], hi["event"], lo["event"]).p_value
            cph = CoxPHFitter(penalizer=0.01).fit(merged[["diff_index","time","event"]].dropna(),
                                                  duration_col="time", event_col="event")
            hr = cph.summary.iloc[0]["exp(coef)"]; cp = cph.summary.iloc[0]["p"]
        except Exception:
            p=hr=cp=float("nan")
        ax.set_title(f"{cohort}\nHR={hr:.3g} p={cp:.2e}")
        summary.append({"cohort":cohort,"n":len(merged),"HR":hr,"cox_p":cp,"logrank_p":p,
                        "protective":prot,"adverse":advs})
    plt.tight_layout()
    plt.savefig(RESULTS / "figures" / f"fig_diff_index_{CANCER}.png", dpi=180); plt.close()
    pd.DataFrame(summary).to_csv(OUT_C / f"diff_index_{CANCER}.csv", index=False)
    return summary


# --- E: NNLS baseline ----------------------------------------------------
def nnls_baseline():
    from scipy.optimize import nnls
    import torch
    npz = np.load(DATA / "processed" / "pseudobulks.npz", allow_pickle=True)
    X, Y = npz["X"], npz["Y"]
    n_sub = Y.shape[1]
    # Build signature matrix (mean expression of cells where prop > mean prop)
    S = np.stack([X[Y[:,k] > Y[:,k].mean()].mean(0) for k in range(n_sub)], axis=1)
    preds = np.zeros_like(Y)
    for i in range(len(X)):
        try:
            w,_ = nnls(S, X[i])
            preds[i] = w / max(w.sum(), 1e-8)
        except Exception:
            preds[i] = 1.0/n_sub
    rmse_nnls = float(((preds - Y) ** 2).mean() ** 0.5)
    d = torch.load(MODELS / "checkpoints" / "deconv_mlp.pt", map_location="cpu", weights_only=False)
    rmse_dl = float(d["best_rmse"])
    log.info("DL %.4f  vs  NNLS %.4f  (improvement %.1f%%)",
             rmse_dl, rmse_nnls, 100*(rmse_nnls - rmse_dl)/rmse_nnls)
    pd.DataFrame([{"method":"NNLS-linear", "rmse":rmse_nnls},
                  {"method":"DeconvMLP", "rmse":rmse_dl}]).to_csv(OUT_C / f"deconv_baseline_{CANCER}.csv", index=False)
    return {"nnls": rmse_nnls, "dl": rmse_dl}


# --- F: bootstrap CI -----------------------------------------------------
def bootstrap_ci(n_boot: int = 1000, top_k: int = 8):
    u = pd.read_csv(RESULTS / "survival" / "cox_univariate.csv")
    star = _top_subpops(top_k)
    rng = np.random.default_rng(0)
    out = []
    for cid in star:
        sub = u[u["feature"] == f"prop__{cid}"]
        if len(sub) < 2: continue
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(sub), size=len(sub))
            logHR = sub["coef"].values[idx]
            se = sub["se(coef)"].values[idx]
            w = 1 / (se**2 + 1e-12)
            boots.append((logHR * w).sum() / w.sum())
        boots = np.array(boots)
        out.append({"feature": f"prop__{cid}",
                    "median_logHR": float(np.median(boots)),
                    "HR": float(np.exp(np.median(boots))),
                    "HR_lo": float(np.exp(np.percentile(boots, 2.5))),
                    "HR_hi": float(np.exp(np.percentile(boots, 97.5)))})
    pd.DataFrame(out).to_csv(RESULTS / "survival" / f"bootstrap_ci_{CANCER}.csv", index=False)
    return out


# --- G: 5-fold CV for CoxNN ---------------------------------------------
def coxnn_5fold():
    import torch
    from sklearn.model_selection import KFold
    from lifelines.utils import concordance_index
    from src.models import CoxNN, cox_ph_loss
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet")
    tcga_key = "tcga_lihc" if CANCER=="hcc" else "tcga_luad"
    tcga = comp[comp["cohort"]==tcga_key].merge(_load_tcga_surv(), on="sample")
    if len(tcga) < 100:
        log.warning("too few TCGA patients for 5-fold (%d)", len(tcga)); return None

    prop_cols = [c for c in comp.columns if c.startswith("prop__")]
    X = tcga[prop_cols].values.astype(np.float32)
    t = tcga["time"].values.astype(np.float32)
    e = tcga["event"].values.astype(np.float32)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cis = []
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    for fold, (tr, va) in enumerate(kf.split(X)):
        model = CoxNN(X.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        Xt = torch.from_numpy(X[tr]).to(device); tt = torch.from_numpy(t[tr]).to(device); et = torch.from_numpy(e[tr]).to(device)
        Xv = torch.from_numpy(X[va]).to(device)
        for ep in range(150):
            model.train(); opt.zero_grad()
            loss = cox_ph_loss(model(Xt), tt, et)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            hz_va = -model(Xv).cpu().numpy()
        ci = concordance_index(t[va], hz_va, e[va])
        cis.append(ci)
        log.info("  fold %d  c-index %.3f  (val n=%d)", fold+1, ci, len(va))
    mean, sd = float(np.mean(cis)), float(np.std(cis))
    log.info("CoxNN 5-fold c-index: %.3f ± %.3f", mean, sd)
    pd.DataFrame([{"fold": i+1, "c_index": c} for i, c in enumerate(cis)] +
                 [{"fold":"mean","c_index":mean},{"fold":"sd","c_index":sd}]).to_csv(
        OUT_C / f"coxnn_5fold_{CANCER}.csv", index=False)
    return {"mean":mean, "sd":sd, "folds":cis}


# --- main ----------------------------------------------------------------
if __name__ == "__main__":
    _safe("[A] pathway enrichment", pathway_enrichment, top_k_subpops=6)
    _safe("[B] multivariate Cox",   multivariate_cox,   top_k=5)
    _safe("[C] composite risk KM",  composite_risk)
    _safe("[D] differentiation idx", differentiation_index)
    _safe("[E] NNLS baseline",      nnls_baseline)
    _safe("[F] bootstrap CI",       bootstrap_ci, n_boot=1000, top_k=8)
    _safe("[G] CoxNN 5-fold CV",    coxnn_5fold)
    log.info("Stage 10 done.")
