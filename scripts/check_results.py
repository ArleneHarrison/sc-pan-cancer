"""Quick summary of pipeline outputs."""
import json, torch, pandas as pd, os, numpy as np

os.chdir("/media/z/data_Ext4/sc_RNA")

print("=" * 70)
print("Deconv MLP — v2")
print("=" * 70)
d = torch.load("models/checkpoints/deconv_mlp.pt", map_location="cpu", weights_only=False)
print(f"  best_rmse={d['best_rmse']:.4f}  classes={len(d['classes'])}  genes={len(d['gene_order'])}")
print(f"  training: {d['history'][0]['rmse']:.4f} -> {d['history'][-1]['rmse']:.4f} ({len(d['history'])} epochs)")

print()
print("=" * 70)
print("CoxNN — v2")
print("=" * 70)
print(open("results/survival/coxnn_metrics.json").read())

print()
print("=" * 70)
print("Cox univariate — top 15 by |z|  (TCGA only)")
print("=" * 70)
try:
    d = pd.read_csv("results/survival/cox_univariate.csv")
    print(f"  total Cox fits: {len(d)}")
    if len(d) > 0:
        top = d.reindex(d["z"].abs().sort_values(ascending=False).index).head(15)
        cols = [c for c in ["cohort","feature","coef","exp(coef)","p","logrank_p","n"] if c in top.columns]
        print(top[cols].to_string(index=False))
        print()
        n_sig = int((d["p"] < 0.05).sum())
        n_sig_bonf = int((d["p"] < 0.05/33).sum())
        print(f"  Subpops with p<0.05: {n_sig} / {len(d)}")
        print(f"  Subpops with Bonferroni p<0.05/33={0.05/33:.5f}: {n_sig_bonf}")
except FileNotFoundError:
    print("  cox_univariate.csv not found — survival analysis did not run")

print()
print("=" * 70)
print("Bulk compositions (per-cohort sample counts)")
print("=" * 70)
b = pd.read_parquet("data/processed/bulk_compositions.parquet")
print(f"  rows: {len(b)},  cohorts: {b['cohort'].value_counts().to_dict()}")
prop_cols = sorted([c for c in b.columns if c.startswith("prop__")], key=lambda s: int(s.split('__')[1]))

# Subpop sizes (TCGA mean proportion = abundance ranking)
tcga = b[b["cohort"]=="tcga_lihc"]
mean_props = tcga[prop_cols].mean().sort_values(ascending=False)
print(f"\n  TCGA mean subpop proportions (top 10):")
for k, v in mean_props.head(10).items():
    print(f"    {k}: {v:.4f}")
print(f"\n  TCGA per-patient prop variability (std across patients):")
print(f"    min std: {tcga[prop_cols].std().min():.4f}")
print(f"    max std: {tcga[prop_cols].std().max():.4f}")
print(f"    median std: {tcga[prop_cols].std().median():.4f}")
