# Cover Letter — Genome Medicine

[Your name + affiliation, address]
[Date]

To the Editors,
*Genome Medicine*

Dear Editors,

We are pleased to submit our manuscript, **"A pan-cancer foundation-model framework reveals conserved and divergent prognostic cell-state programs across hepatocellular carcinoma and lung adenocarcinoma,"** for consideration as a Research Article in *Genome Medicine*.

The clinical utility of single-cell RNA-sequencing has been limited by the gap between expensive single-cell atlases and routinely-collected bulk transcriptomics from large prognostic cohorts. While individual cancer types have benefited from deconvolution-based bridging, a systematic framework that (i) generalizes across tumors of different embryonic origin and (ii) identifies **conserved versus tissue-divergent** prognostic cell-state programs has been missing.

Here we present an integrated deep-learning framework — combining batch-corrected single-cell embeddings, a marker-restricted neural deconvolution model (DeconvMLP), and a neural Cox-PH survival head (CoxNN) — applied in parallel to **hepatocellular carcinoma (HCC) and lung adenocarcinoma (LUAD)**, using **99,294 single cells** (GSE149614 + GSE131907) and **1,793 bulk patients across six independent cohorts** (TCGA-LIHC, GSE14520, GSE76427 for HCC; TCGA-LUAD, GSE72094, GSE68465 for LUAD). The DeconvMLP reduces RMSE by 85-87% over a non-negative least-squares baseline; CoxNN reaches 5-fold cross-validated c-index 0.61 (HCC) and 0.57 (LUAD).

Three findings extend the field:

1. **Robust pan-cancer prognostic immune programs**. Inverse-variance meta-analysis identifies three Bonferroni-significant prognostic subpopulations in HCC (well-differentiated hepatocytes protective; cytotoxic NK/T and proliferating tumor cells adverse) and ten nominal-significant subpopulations in LUAD. Multivariate Cox adjustment for AJCC stage, age, and sex confirms that five subpopulations retain independent prognostic value.

2. **First systematic HCC↔LUAD cell-state homology mapping**. Marker Jaccard analysis identifies 16 mutual-best homologous cell-state pairs, of which **10/16 (62.5%) show concordant pooled-HR direction across both cancers** — significantly above the 50% chance baseline. The strongest concordant pair is **GZMK+ T cells**, protective in both cancers (HCC p<0.001; LUAD p=6×10⁻⁷).

3. **A tissue-divergent immunobiology**. Plasma cells (Jaccard = 0.75) are strongly adverse in LUAD (pooled log-HR = +29.5; p = 1×10⁻⁴) but protective in HCC, revealing that the same B-lineage infiltrate has opposite prognostic effects depending on the tumor microenvironment.

We believe this work is a strong fit for *Genome Medicine* because it (a) bridges single-cell and bulk transcriptomics using transferable deep-learning models we release publicly, (b) yields multi-cohort-validated prognostic biomarkers in two cancers — including a survival nomogram for clinical use — and (c) offers a generalizable framework that can be retrained on any cancer's scRNA-seq atlas. All code is publicly available at **https://github.com/ArleneHarrison/sc-pan-cancer** (MIT license); the four trained PyTorch models are openly archived at Zenodo with DOI **10.5281/zenodo.20363298**.

The manuscript has not been published or submitted elsewhere. All authors have approved this submission and declare no competing interests.

We thank you for considering our work and look forward to the reviewers' comments.

Sincerely,

[Corresponding Author Name]
[Affiliation]
[Email]
[ORCID]
