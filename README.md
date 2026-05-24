# Pan-Cancer Cell-State Deconvolution Framework

> **Foundation-model-style integrated framework for cross-cancer prognostic cell-state subpopulation discovery using single-cell embeddings, neural deconvolution, and 6-cohort survival meta-analysis.**

Applied to hepatocellular carcinoma (HCC) and lung adenocarcinoma (LUAD), this framework identifies **conserved and divergent cell-state prognostic programs** across two cancers of distinct embryonic origin.

---

## Highlights

- **99,294 single cells** integrated from 2 published atlases (GSE149614 HCC + GSE131907 LUAD)
- **65 cell-state subpopulations** discovered (33 HCC + 32 LUAD)
- **6 trained deep-learning models** (3 per cancer): MLP classifier, marker-restricted DeconvMLP, neural Cox-PH (CoxNN)
- **1,793 bulk patients across 6 independent cohorts** (TCGA-LIHC, TCGA-LUAD, GSE14520, GSE76427, GSE72094, GSE68465)
- **16 mutual-best homologous cell-state programs** between HCC and LUAD; **10/16 (62.5%)** show concordant pooled-HR direction
- **GZMK+ T cells**: protective in both cancers (HCC pooled p<0.001; LUAD pooled p=6e-7)
- **Plasma-cell paradox**: same cell type (Jaccard=0.75) is adverse in LUAD but protective in HCC — tissue-context-dependent immunobiology

---

## Repository layout

```
.
├── src/
│   ├── fm.py           # foundation-model embedding wrapper (Geneformer + PCA+harmony fallback)
│   ├── models.py       # SubpopClassifier, DeconvMLP, CoxNN + cox_ph_loss
│   ├── probemap.py     # GEO platform-annotation probe→gene mapping
│   └── utils.py        # project paths and logging helpers
├── scripts/
│   ├── 01_download.py            # bulk + scRNA-seq + platform annotation downloads
│   ├── 02_preprocess.py          # HCC scRNA QC + sparse loading
│   ├── 02_preprocess_luad.py     # LUAD streaming loader (handles 208k cells / 3 GB matrix)
│   ├── 03_embed.py               # FM embedding -> kNN -> UMAP -> Leiden base
│   ├── 04_subpop_classify.py     # refined Leiden + MLP cell-type classifier
│   ├── 05_deconv.py / 05_deconv_luad.py     # marker-restricted DeconvMLP + bulk projection
│   ├── 06_survival.py / 06_survival_luad.py # KM + Cox + meta + CoxNN
│   ├── 07_report.py              # figures + draft assembly
│   ├── 09_cross_cancer.py        # Jaccard, homologous pairs, HR concordance
│   ├── 10_clinical_full.py       # pathway / multivariate Cox / risk / diff-index / bootstrap / 5-fold
│   ├── 11_icb_validation.py      # ICB cohort response prediction
│   ├── pipeline.sh / pipeline_luad.sh   # master orchestration
│   └── backup.sh + install_cron.sh      # auto-commit and snapshot
├── data/                         # untracked; downloads + processed h5ad live here
├── models/checkpoints/           # 6 trained .pt files
├── results/
│   ├── figures/                  # main paper figures
│   ├── tables/                   # summary CSVs
│   ├── survival/                 # KM + Cox + meta + bootstrap CIs
│   ├── enrichment/               # Hallmark + KEGG pathway tables
│   ├── clinical/                 # multivariate / risk / diff-index / NNLS baseline
│   ├── cross_cancer/             # Jaccard, concordance, homologous pairs
│   └── icb/                      # immunotherapy response predictions
└── docs/draft.md                 # paper draft
```

## Reproducibility

```bash
# Environment
conda create -n genocell python=3.11 -y
conda activate genocell
pip install -r requirements.txt   # see requirements.txt for pinned versions

# Set project root
export SC_RNA_PROJ=/path/to/project
export HF_ENDPOINT=https://hf-mirror.com  # if behind GFW

# Full HCC pipeline
bash scripts/pipeline.sh

# Full LUAD pipeline (separate project root)
SC_RNA_PROJ=/path/to/luad bash scripts/pipeline_luad.sh

# Clinical analyses
python scripts/10_clinical_full.py hcc
SC_RNA_PROJ=/path/to/luad python scripts/10_clinical_full.py luad

# Cross-cancer comparison
SC_RNA_PROJ=/path/to/luad python scripts/09_cross_cancer.py

# ICB validation
SC_RNA_PROJ=/path/to/luad python scripts/11_icb_validation.py
```

## Data sources

| Dataset | Type | n | Cancer | Source |
|---|---|---|---|---|
| GSE149614 | scRNA-seq | 71,914 cells | HCC | Sun 2022 Nat Cancer |
| GSE131907 | scRNA-seq | 208,506 cells | LUAD/NSCLC | Kim 2020 Nat Commun |
| TCGA-LIHC | RNA-seq | 423 patients | HCC | UCSC Xena |
| GSE14520  | Microarray (GPL3921) | 445 patients | HCC (HBV) | NCBI GEO |
| GSE76427  | Microarray (GPL10558) | 167 patients | HCC | NCBI GEO |
| TCGA-LUAD | RNA-seq | ~520 patients | LUAD | UCSC Xena |
| GSE72094  | Microarray (GPL15048) | 442 patients | LUAD | NCBI GEO |
| GSE68465  | Microarray (GPL96) | 442 patients | LUAD | NCBI GEO |
| GSE126044 | RNA-seq + ICB | 16 patients | NSCLC anti-PD-1 | NCBI GEO |
| GSE135222 | RNA-seq + ICB | 27 patients | NSCLC anti-PD-1 | NCBI GEO |

## Citation

If you use this code or build on these findings, please cite:

> [Author names]. *Pan-cancer foundation-model deconvolution reveals conserved and tissue-divergent prognostic cell-state programs in hepatocellular and lung adenocarcinoma.* (manuscript in preparation, 2026).

## License

MIT (see LICENSE).
