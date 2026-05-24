"""v3.1 final summary — 3-cohort findings."""
import json, os, torch, pandas as pd, numpy as np
os.chdir("/media/z/data_Ext4/sc_RNA")
pd.set_option("display.float_format", lambda v: f"{v:.4g}")

print("=" * 78)
print("3-COHORT SURVIVAL META-ANALYSIS (HCC)")
print("=" * 78)

u = pd.read_csv("results/survival/cox_univariate.csv")
print(f"\n  Per-cohort univariate Cox fits: {len(u)} rows")
print(f"  Cohort counts: {u['cohort'].value_counts().to_dict()}")

m = pd.read_csv("results/survival/meta_analysis.csv")
print(f"\n  Meta-analysis features: {len(m)}")
m["HR"] = np.exp(m["logHR_pooled"])
m["HR_lo"] = np.exp(m["logHR_pooled"] - 1.96 * m["se_pooled"])
m["HR_hi"] = np.exp(m["logHR_pooled"] + 1.96 * m["se_pooled"])
from scipy.stats import norm
m["p_meta"] = 2 * (1 - norm.cdf(np.abs(m["z"])))
m_sorted = m.reindex(m["z"].abs().sort_values(ascending=False).index)

print("\n  TOP 12 pooled features by |z| score:")
cols_show = ["feature","logHR_pooled","HR","HR_lo","HR_hi","z","p_meta","n_cohorts"]
print(m_sorted[cols_show].head(12).to_string(index=False))

n_sig = (m["p_meta"] < 0.05).sum()
n_bonf = (m["p_meta"] < 0.05/33).sum()
print(f"\n  Pooled p<0.05: {n_sig} / 33")
print(f"  Bonferroni p<{0.05/33:.5f}: {n_bonf} / 33")

print()
print("=" * 78)
print("STAR PROTOTYPES — per-cohort breakdown of top 4 pooled subpops")
print("=" * 78)
for feat in m_sorted["feature"].head(4):
    sub = u[u["feature"]==feat]
    print(f"\n  {feat}:")
    for _, row in sub.iterrows():
        hr = np.exp(row["coef"])
        p = row["p"]
        n = row["n"]
        cohort = row["cohort"]
        logrank = row["logrank_p"]
        print(f"    {cohort:>10s}: HR={hr:.3g}  p={p:.4g}  logrank_p={logrank:.4g}  n={n}")

print()
print("=" * 78)
print("MODELS — final indicators")
print("=" * 78)
d = json.load(open("results/subpop/training_log.json"))
print(f"  MLP cell-type classifier: val_acc {d['final_val_acc']:.4f} on {d['n_classes']} classes")
d = torch.load("models/checkpoints/deconv_mlp.pt", map_location="cpu", weights_only=False)
print(f"  Deconv MLP: best_rmse {d['best_rmse']:.4f}, trained on {len(d['gene_order'])} marker genes")
print(f"  CoxNN: {open('results/survival/coxnn_metrics.json').read().strip()}")

print()
print("=" * 78)
print("PAPER-READY KEY NUMBERS")
print("=" * 78)
b = pd.read_parquet("data/processed/bulk_compositions.parquet")
print(f"  scRNA-seq cells:       {55100}")
print(f"  scRNA subpopulations:  33")
print(f"  Bulk patients (3 cohorts): {b['cohort'].value_counts().to_dict()}")
print(f"  Total bulk patients:   {len(b)}")
print(f"  Total matched survival:  TCGA {(u['cohort']=='tcga_lihc').sum()//33 if (u['cohort']=='tcga_lihc').sum()>0 else 0}  +  ...")
