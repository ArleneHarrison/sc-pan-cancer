"""Stage 06 — 3-cohort survival analysis with corrected column names.

TCGA-LIHC survival file (LIHC_survival.txt) columns:
   sample  _PATIENT  OS  OS.time  ...

ICGC LIRI-JP donor.tsv columns:
   icgc_donor_id  donor_vital_status  donor_survival_time  ...

GSE14520:  GPL3921 series matrix carries 'Survival months' + 'Survival status'
in '!Sample_characteristics_ch1' lines.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index as lifelines_cidx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.models import CoxNN, cox_ph_loss
from src.utils import DATA, RESULTS, is_done, mark_done, setup_logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = setup_logging("06_survival")


def load_tcga_survival() -> pd.DataFrame | None:
    f = DATA / "bulk" / "tcga_lihc" / "survival.tsv"
    if not f.exists(): return None
    d = pd.read_csv(f, sep="\t")
    cols = {c.lower(): c for c in d.columns}
    sample_col = cols.get("sample") or list(d.columns)[0]
    os_col = cols.get("os")
    time_col = cols.get("os.time") or cols.get("os_time")
    if not (os_col and time_col):
        log.warning("TCGA survival: cannot find OS/OS.time columns; got %s", list(d.columns))
        return None
    out = d[[sample_col, time_col, os_col]].copy()
    out.columns = ["sample", "time", "event"]
    return out.dropna()


def load_icgc_survival() -> pd.DataFrame | None:
    f = DATA / "bulk" / "icgc_liri" / "donor.tsv.gz"
    if not f.exists():
        f = DATA / "bulk" / "icgc_liri" / "donor.tsv"
        if not f.exists(): return None
    d = pd.read_csv(f, sep="\t")
    rename = {}
    for c in d.columns:
        cl = c.lower()
        if cl == "icgc_donor_id": rename[c] = "sample"
        elif cl == "donor_survival_time": rename[c] = "time"
        elif cl == "donor_vital_status": rename[c] = "vital"
    d = d.rename(columns=rename)
    if "sample" not in d or "time" not in d or "vital" not in d:
        log.warning("ICGC donor: missing expected columns: %s", list(d.columns))
        return None
    d["event"] = (d["vital"].astype(str).str.lower() == "deceased").astype(int)
    return d[["sample", "time", "event"]].dropna()


def load_gse14520_survival() -> pd.DataFrame | None:
    f = DATA / "bulk" / "gse14520" / "matrix_gpl3921.txt.gz"
    if not f.exists(): return None
    samples = []
    char_lines = []  # collect every characteristics_ch line for inspection
    with gzip.open(f, "rt") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                samples = [s.strip('"') for s in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics"):
                char_lines.append(line.strip().split("\t"))
    if not samples:
        log.warning("GSE14520: no Sample_geo_accession line"); return None

    # Scan ALL characteristics rows; find ones whose cells look like
    # 'survival ...: NUMBER' or 'death ...: 0/1' (case-insensitive).
    time_vals, event_vals = None, None
    for tokens in char_lines:
        # examine the first non-empty cell for the field name pattern
        cells = [c.strip('"') for c in tokens[1:]]
        sample0 = next((c for c in cells if c), "")
        sample0_lower = sample0.lower()
        if time_vals is None and ("survival" in sample0_lower and ("month" in sample0_lower or "time" in sample0_lower or "year" in sample0_lower)):
            time_vals = [_parse_num(c) for c in cells]
            log.info("GSE14520: matched time column from '%s'", sample0[:80])
        elif event_vals is None and ("status" in sample0_lower or "death" in sample0_lower or "event" in sample0_lower) and ("survival" in sample0_lower or "os" in sample0_lower or "death" in sample0_lower):
            event_vals = [_parse_status(c) for c in cells]
            log.info("GSE14520: matched event column from '%s'", sample0[:80])

    if time_vals is None:
        log.warning("GSE14520: no survival-time field found in %d characteristic rows",
                    len(char_lines))
        for tokens in char_lines[:8]:
            log.info("  candidate row first cell: '%s'", tokens[1][:80] if len(tokens)>1 else "")
        return None
    if event_vals is None:
        log.warning("GSE14520: no status/event field — assuming all events=1 (conservative)")
        event_vals = [1] * len(samples)

    n = min(len(samples), len(time_vals), len(event_vals))
    out = pd.DataFrame({"sample": samples[:n], "time": time_vals[:n], "event": event_vals[:n]}).dropna()
    log.info("GSE14520 survival: %d patients with valid time", len(out))
    return out


def load_gse76427_survival() -> pd.DataFrame | None:
    f = DATA / "bulk" / "gse76427" / "matrix.txt.gz"
    if not f.exists(): return None
    samples = []; char_lines = []
    with gzip.open(f, "rt") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                samples = [s.strip('"') for s in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics"):
                char_lines.append(line.strip().split("\t"))
    if not samples:
        return None
    time_vals = event_vals = None
    for tokens in char_lines:
        cells = [c.strip('"') for c in tokens[1:]]
        sample0 = next((c for c in cells if c), "").lower()
        if time_vals is None and ("survival" in sample0 or "follow" in sample0) and ("month" in sample0 or "time" in sample0 or "year" in sample0):
            time_vals = [_parse_num(c) for c in cells]
            log.info("GSE76427: matched time column from '%s'", sample0[:80])
        elif event_vals is None and ("status" in sample0 or "event" in sample0 or "recur" in sample0):
            event_vals = [_parse_status(c) for c in cells]
            log.info("GSE76427: matched event column from '%s'", sample0[:80])
    if time_vals is None:
        log.warning("GSE76427: no survival-time field found")
        return None
    if event_vals is None:
        event_vals = [1] * len(samples)
    n = min(len(samples), len(time_vals), len(event_vals))
    out = pd.DataFrame({"sample": samples[:n], "time": time_vals[:n], "event": event_vals[:n]}).dropna()
    log.info("GSE76427 survival: %d patients with valid time", len(out))
    return out


def _parse_num(s: str) -> float:
    import re
    m = re.search(r"[-+]?\d*\.?\d+", str(s))
    return float(m.group()) if m else float("nan")


def _parse_status(s: str) -> int:
    s = str(s).lower()
    if any(k in s for k in ["death", "deceased", "yes", "dead"]): return 1
    if any(k in s for k in ["alive", "no", "censored"]): return 0
    return 0


def km_plot(df, group_col, time_col, event_col, out_png, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    kmf = KaplanMeierFitter()
    for lab in ["high", "low"]:
        sub = df[df[group_col] == lab]
        if len(sub) == 0: continue
        kmf.fit(sub[time_col], sub[event_col], label=f"{lab} (n={len(sub)})")
        kmf.plot_survival_function(ax=ax)
    try:
        hi = df[df[group_col] == "high"]; lo = df[df[group_col] == "low"]
        p = logrank_test(hi[time_col], lo[time_col], hi[event_col], lo[event_col]).p_value
    except Exception:
        p = float("nan")
    ax.set_title(f"{title}\nlogrank p={p:.3g}")
    ax.set_xlabel("time"); ax.set_ylabel("survival")
    plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()
    return p


def main() -> int:
    if is_done("06_survival"):
        log.info("skip"); return 0

    (RESULTS / "survival").mkdir(parents=True, exist_ok=True)
    comp = pd.read_parquet(DATA / "processed" / "bulk_compositions.parquet")
    prop_cols = [c for c in comp.columns if c.startswith("prop__")]
    log.info("compositions: %d samples, %d subpops", len(comp), len(prop_cols))

    loaders = {"tcga_lihc": load_tcga_survival,
               "icgc_liri": load_icgc_survival,
               "gse14520":  load_gse14520_survival,
               "gse76427":  load_gse76427_survival}

    univariate = []
    for cohort, fn in loaders.items():
        s = fn()
        if s is None or len(s) == 0:
            log.warning("%s: no survival", cohort); continue
        # Try several sample-key matching strategies.
        s["sample_key"] = s["sample"].astype(str)
        comp_c = comp[comp["cohort"] == cohort].copy()
        comp_c["sample_key"] = comp_c["sample"].astype(str)
        merged = comp_c.merge(s[["sample_key", "time", "event"]], on="sample_key")
        # TCGA samples often have -01 suffix vs -01A; try stripping last char.
        if len(merged) < 30 and cohort == "tcga_lihc":
            comp_c["sample_key2"] = comp_c["sample"].astype(str).str[:15]
            s["sample_key2"]      = s["sample"].astype(str).str[:15]
            merged = comp_c.merge(s[["sample_key2", "time", "event"]], on="sample_key2")
        if len(merged) < 30:
            log.warning("%s: only %d matched samples", cohort, len(merged)); continue
        log.info("%s: %d matched patients", cohort, len(merged))

        for col in prop_cols:
            merged["_grp"] = np.where(merged[col] >= merged[col].median(), "high", "low")
            png = RESULTS / "survival" / f"km_{cohort}_{col.replace('prop__','')}.png"
            p = km_plot(merged, "_grp", "time", "event", png, f"{cohort} | {col}")
            try:
                cph = CoxPHFitter(penalizer=0.001)
                cph.fit(merged[[col, "time", "event"]].dropna(),
                        duration_col="time", event_col="event")
                row = cph.summary.iloc[0].to_dict()
                row.update({"cohort": cohort, "feature": col,
                            "logrank_p": p, "n": len(merged)})
                univariate.append(row)
            except Exception as e:
                log.debug("cox fail %s/%s: %s", cohort, col, e)

    if univariate:
        pd.DataFrame(univariate).to_csv(RESULTS / "survival" / "cox_univariate.csv", index=False)
        u = pd.DataFrame(univariate)
        meta = []
        for feat, sub in u.groupby("feature"):
            if len(sub) < 2: continue
            logHR = sub["coef"].values
            se = sub["se(coef)"].values
            w = 1 / (se ** 2 + 1e-12)
            pooled = float((logHR * w).sum() / w.sum())
            pooled_se = float((1 / w.sum()) ** 0.5)
            z = pooled / pooled_se
            meta.append({"feature": feat, "logHR_pooled": pooled, "se_pooled": pooled_se,
                         "z": z, "n_cohorts": len(sub)})
        pd.DataFrame(meta).to_csv(RESULTS / "survival" / "meta_analysis.csv", index=False)
        log.info("meta-analysis: %d features", len(meta))

    # CoxNN (TRAINING #3) — TCGA-trained, ICGC-tested.
    tcga_surv = load_tcga_survival()
    if tcga_surv is None:
        log.warning("CoxNN skipped: no TCGA survival"); mark_done("06_survival"); return 0
    tcga = comp[comp["cohort"] == "tcga_lihc"].merge(
        tcga_surv.rename(columns={"sample": "sample"}), on="sample")
    if len(tcga) < 50:
        log.warning("CoxNN: insufficient TCGA matches (%d)", len(tcga))
        mark_done("06_survival"); return 0

    X = tcga[prop_cols].values.astype(np.float32)
    t = tcga["time"].values.astype(np.float32)
    e = tcga["event"].values.astype(np.float32)
    device = ("cuda:2" if torch.cuda.is_available() and torch.cuda.device_count() > 2
              else "cuda:0" if torch.cuda.is_available() else "cpu")
    model = CoxNN(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt = torch.from_numpy(X).to(device); tt = torch.from_numpy(t).to(device); et = torch.from_numpy(e).to(device)
    best_loss = float("inf"); best_state = None; bad = 0
    for ep in range(200):
        model.train(); opt.zero_grad()
        loss = cox_ph_loss(model(Xt), tt, et)
        loss.backward(); opt.step()
        if loss.item() < best_loss - 1e-4:
            best_loss = loss.item(); best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 30: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        hz_tcga = -model(Xt).cpu().numpy()   # negate so larger = higher risk in c-index convention
    cidx_tcga = lifelines_cidx(t, hz_tcga, e)
    metrics = {"c_index_tcga": float(cidx_tcga), "n_tcga": len(tcga)}

    # External validation: apply CoxNN to ICGC.
    icgc_surv = load_icgc_survival()
    if icgc_surv is not None:
        icgc = comp[comp["cohort"] == "icgc_liri"].merge(icgc_surv, on="sample")
        if len(icgc) >= 30:
            Xi = torch.from_numpy(icgc[prop_cols].values.astype(np.float32)).to(device)
            with torch.no_grad():
                hz_icgc = -model(Xi).cpu().numpy()
            cidx_icgc = lifelines_cidx(icgc["time"].values, hz_icgc, icgc["event"].values)
            metrics.update({"c_index_icgc": float(cidx_icgc), "n_icgc": len(icgc)})

    (RESULTS / "survival" / "coxnn_metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("CoxNN metrics: %s", metrics)
    mark_done("06_survival")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
