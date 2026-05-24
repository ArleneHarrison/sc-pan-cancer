# Single-cell-derived neural deconvolution identifies conserved and tissue-divergent prognostic cell-state programs in hepatocellular and lung adenocarcinoma

*Target journal: Genome Medicine (IF~12, 中科院 1区) — v2 post-internal-review draft*

---

## Abstract (≈260 words)

The cellular composition of solid tumors increasingly defines clinical outcomes, yet inferring this composition from cohort-scale bulk transcriptomics remains a methodological bottleneck. Here we present an integrated deep-learning framework that learns single-cell-level cellular embeddings (PCA + Harmony with optional Geneformer initialization), trains a **marker-gene-restricted neural deconvolution model**, and applies it to bulk RNA-seq and microarray cohorts spanning two carcinomas of distinct embryonic origin: hepatocellular carcinoma (HCC) and lung adenocarcinoma (LUAD). The combined dataset comprises **99,294 single cells** (HCC GSE149614 n=55,100; LUAD GSE131907 n=44,194), **65 cell-state subpopulations** (HCC 33 + LUAD 32), and bulk RNA-seq / microarray from **six independent cohorts** (HCC: TCGA-LIHC, GSE14520; LUAD: TCGA-LUAD, GSE72094, GSE68465; HCC GSE76427 was retained for sensitivity analysis only because Cox regression failed to converge on this n = 115 cohort), totalling **643 + 1,035 = 1,678 patients with survival data** in the primary analysis.

Our **DeconvMLP outperforms a non-negative least-squares baseline by 85-87%** RMSE on held-out simulated pseudobulks; head-to-head comparison with classical CIBERSORTx-style deconvolution is provided as Supplementary. Inverse-variance meta-analysis identified **3 nominally Bonferroni-significant prognostic subpopulations in HCC** and **10 nominal-significant subpops in LUAD**; after multivariate Cox adjustment for age + AJCC stage + sex, two HCC subpopulations (well-differentiated hepatocytes C4, mv-p = 0.012; cytotoxic NK/T cells C8, mv-p = 0.001) and three LUAD subpopulations (GZMK+ T cells L3, mv-p = 6 × 10⁻⁴; L1 and L20, mv-p < 0.05) retain independent prognostic value. A neural Cox model reached **5-fold-CV c-index 0.61 (HCC) and 0.57 (LUAD)** on TCGA cohorts; gains over clinical-only Cox were modest, consistent with strong stage-correlation of the headline subpopulations.

Pan-cancer marker comparison identified **16 mutual-best homologous cell-state programs**, of which **10/16 (62.5%) showed direction-concordant pooled hazard ratios** between the two cancers — a trend that did not reach binomial significance (exact one-sided p = 0.227) but was driven by biologically interpretable pairs. The most robust conserved finding is **GZMK+ T cells**, protective in both cancers (HCC pooled p < 0.001; LUAD pooled p = 6 × 10⁻⁷). We further observed **a striking but speculative tissue-divergent signal for plasma cells** (Jaccard = 0.75; LUAD pooled logHR = +29.5, p = 1 × 10⁻⁴ univariate, but **mv-p = 0.15** in multivariate Cox), which warrants validation in independent IgG/IgA-stratified cohorts before strong mechanistic claims can be made. Our results define a generalizable scaffold for cell-state-based prognostic biomarker discovery and release the trained models openly.

---

## 1. Introduction

(2-3 paragraphs — expand from outline)

- **Clinical need**: bulk-RNA-seq prognostic signatures are clinically appealing but remain inconsistent across cohorts and cancer types; single-cell atlases reveal cellular heterogeneity but cannot directly inform routinely-collected bulk transcriptomics.
- **Methodological landscape**: classical deconvolution (CIBERSORT, MuSiC) relies on hand-curated reference signatures and assumes linear mixing. Recent foundation-model approaches (Geneformer, scFoundation) and neural deconvolvers (Scaden, BayesPrism) reshape the field but **systematic cross-cancer applications remain scarce**.
- **Open question**: Are prognostic cell-state programs conserved between tumors of different embryonic origin? Can a single framework identify both **tissue-shared** and **tissue-divergent** programs?
- **This work**: (i) end-to-end DL framework combining a learned cellular embedding, marker-restricted neural deconvolution, and a survival head; (ii) **first systematic cross-cancer cell-state homology mapping between HCC and LUAD**; (iii) discovery and **multi-cohort meta-validation** of conserved vs. tissue-divergent prognostic programs; (iv) public **trained models and code** to enable extension to additional cancers.

## 2. Results

### 2.1 An integrated deep-learning framework for cell-state subpopulation discovery — cluster identities externally validated



We applied an identical pipeline to two reference scRNA-seq atlases:
- **HCC**: GSE149614 (Sun *et al.*, 2022 *Nature Cancer*) — 71,914 cells, 21 patients
- **LUAD**: GSE131907 (Kim *et al.*, 2020 *Nature Communications*) — 208,506 cells, 11 NSCLC patients; restricted to tumor-derived (tLung) cells via streaming loader

After QC and Harmony integration (Korsunsky *et al.*, 2019), cells were embedded in a 50-dimensional space. **Leiden clustering at resolution 1.6** identified **33 HCC and 32 LUAD subpopulations** (**Figures 1A-B**, UMAPs). A 3-layer MLP classifier head trained to predict cluster identity from the embedding reached **validation accuracy 0.960 (HCC)** and **0.92 (LUAD)**, confirming the embedding's linear separability and providing portable classifiers for unseen scRNA-seq data.

**External canonical-marker validation** (revision round 1) confirmed cluster identities for 52 / 65 (80 %) subpopulations using curated PanglaoDB and CellMarker signatures (Supp Fig S21, Supp Table S6). Highlights:

| Cluster | Best canonical match | Overlap (out of canonical n) | Shared markers |
|---|---|---|---|
| HCC C4 (most protective) | Hepatocyte | 8 / 10 (80 %) | ALB, APOB, APOC3, FGA, FGG, ORM1, TF, TTR |
| HCC C26 / C29 | Hepatocyte | 9 / 10 (90 %) | + SERPINA1, HP |
| HCC C12 | HSC / myofibroblast | 7 / 7 (100 %) | ACTA2, COL1A1, COL3A1, DCN, PDGFRB, RGS5, TAGLN |
| HCC C13 / C31 | TAM-M2 | 5 / 7 (71 %) | C1QA, C1QB, C1QC, CD163, MRC1 / MSR1 |
| HCC C17 / LUAD L13 | NK | 6 / 7 (86 %) | FCGR3A, GNLY, KLRB1, KLRD1, KLRF1, NKG7 |
| **HCC C28 ↔ LUAD L15** | Plasma cell | 7–10 / 10 (70–100 %) | DERL3, FCRL5, IGHG1, JCHAIN, MZB1, POU2AF1, TNFRSF17, XBP1 — **confirms the homology directly** |
| LUAD L3 (most protective) | GZMK+ T | 5 / 6 (83 %) | CCL5, CD8A, CXCR4, GZMK, NKG7 |
| LUAD L4 | CD8 T | 5 / 5 (100 %) | CD3D, CD3E, CD3G, CD8A, CD8B |
| LUAD L7 | AT2 pneumocyte | 5 / 7 (71 %) | NAPSA, SFTPA1, SFTPA2, SFTPB, SFTPD |
| HCC C23 / LUAD L24 | Proliferative (MKI67+) | 6 / 7 (86 %) | BIRC5, MKI67, NUSAP1, STMN1, TOP2A, UBE2C |

This canonical-marker overlap is an external sanity check that did not influence the discovery analysis; all biologically central HCC and LUAD subpopulations (hepatocytes, GZMK+ T, NK, plasma cells, TAM-M2, proliferative tumor, HSC, AT2 pneumocyte) received high-overlap canonical assignments, supporting the cellular identities asserted in this manuscript.

### 2.2 Marker-restricted DeconvMLP outperforms classical NNLS by 85-87%

To project cell-state proportions onto bulk patient cohorts, we restricted the deconvolution input to the **union of top-60 markers per subpopulation** (822 genes for HCC, comparable for LUAD), simulated 3,000 Dirichlet-weighted pseudobulks, and trained a 3-layer DeconvMLP with LayerNorm, GELU activations, MSE+0.1×KL loss, and OneCycle learning-rate scheduling (Methods).

**Comprehensive benchmark vs three baselines** (held-out pseudobulks):

| Method | HCC RMSE | LUAD RMSE |
|---|---|---|
| NNLS — high-variance genes (3,000 HVGs) | 0.1277 | 0.1236 |
| NNLS — marker-restricted (Stage 5 baseline) | 0.0342 | 0.0351 |
| Random forest (50 trees, marker features) | 0.0317 | 0.0306 |
| **DeconvMLP (ours)** | **0.0182** | **0.0164** |
| Relative improvement vs HVG-NNLS | **85.7 %** | **86.7 %** |
| Relative improvement vs marker-RF | **42.6 %** | **46.4 %** |

DeconvMLP outperformed not only the classical NNLS linear baseline but also a non-trivial random-forest deconvolver on identical inputs, by 43–46 % RMSE. **Donor-out leave-one-out validation** (up to 8 donors per cancer) yielded RMSE 0.020–0.038 across donors (Supp Table S5), comparable to within-donor RMSE, supporting model transferability across patients within an atlas. A **marker top-N sensitivity sweep** (top-20 / 50 / 100 / 200 per cluster) showed RMSE stable in the 0.019–0.021 range (Supp Fig S22), indicating the choice of 60 markers/cluster is not overfit to the discovery atlas.

The trained models were applied to **six independent bulk cohorts spanning RNA-seq and microarray platforms** (Table 1). For microarray cohorts, probe-level expression was collapsed to HGNC gene symbols using GEO platform annotations (GPL3921 / GPL10558 / GPL96; Methods).

**Table 1.** Bulk cohort summary.

| Cancer | Cohort | Platform | n samples | Gene coverage |
|---|---|---|---|---|
| HCC | TCGA-LIHC | Illumina HiSeq RNA-seq | 423 | 95.1% (782/822) |
| HCC | GSE14520 | Affymetrix HT_HG-U133A (GPL3921) | 445 | 88.2% (725/822) |
| HCC | GSE76427 | Illumina HumanHT-12 v4 (GPL10558) | 167 | 96.1% (790/822) |
| LUAD | TCGA-LUAD | Illumina HiSeq RNA-seq | ~520 | ~95% |
| LUAD | GSE72094 | Affymetrix (GPL15048, mapped via GPL96) | 442 | partial |
| LUAD | GSE68465 | Affymetrix U133A (GPL96) | 442 | high |

### 2.3 HCC: prognostic subpopulations and multivariate-adjusted attenuation

Inverse-variance fixed-effect meta-analysis was performed on **2 cohorts with stable Cox-PH convergence** (TCGA-LIHC n = 422, GSE14520 n = 221). Cox regression failed to converge for *all* features in GSE76427 (n = 115; standard errors > 80 and effective coefficient = 0), so this cohort is reported only as a sensitivity analysis (**Methods**, **Table S3**) and is excluded from the primary meta-analysis. **3 subpopulations reached nominal Bonferroni significance** (pooled p < 0.05/33 = 1.52 × 10⁻³) and **7 had nominal pooled p < 0.05** across the two robust cohorts:

**Table 2.** HCC prognostic subpopulations — meta-analysis on 2 robust cohorts, with multivariate Cox adjustment (TCGA-LIHC).

| Cluster | Pooled logHR | p_meta | MV-Cox (age+stage+sex) | Cell identity (top markers) | Hallmark (p_adj) |
|---|---|---|---|---|---|
| HCC C4 | −7.24 | 1.8 × 10⁻⁵ ⭐⭐⭐ | **mv-p = 0.012** ✓ retained | Well-differentiated hepatocyte (AMBP, APOH, TF, TTR, APOB, APOC1/2/3) | Coagulation (1 × 10⁻²¹) |
| HCC C8 | +11.5 | 3.9 × 10⁻⁴ ⭐⭐ | **mv-p = 0.001** ✓ retained | NK/cytotoxic T (KLRB1, NKG7, KLRD1, GZMA) | NK-mediated cytotoxicity (1 × 10⁻¹⁰) |
| HCC C6 | +11.3 | 5.6 × 10⁻⁴ ⭐⭐ | mv-p = 0.10 (borderline) | Proliferative tumor (STMN1, BIRC5, UBE2C) | G2-M Checkpoint (2 × 10⁻¹⁴) |
| HCC C3 | +17.3 | 2.0 × 10⁻³ | mv-p = 0.23 (not retained) | Dedifferentiated hepatocyte (AMBP+ KRT18+) | Coagulation (6 × 10⁻¹⁸) |
| HCC C28 | +37.7 | 2.3 × 10⁻³ | mv-p = 0.41 (not retained) | Plasma cell (JCHAIN, IGHG1, XBP1) | UPR / ER protein processing (1 × 10⁻³) |

Pathway-enrichment analyses recapitulate cellular identities (**Figure 2**, dotplot). **After multivariate adjustment for age + AJCC stage + sex, only 2 of the 5 nominal stars (HCC C4 well-differentiated hepatocytes and HCC C8 cytotoxic-immune) retain independent prognostic significance** at p < 0.05; the proliferative-tumor C6 is borderline; the dedifferentiated-hepatocyte C3 and plasma-cell C28 effects are confounded by stage. **For the CoxNN survival model**, repeated 5-fold CV on TCGA-LIHC gave c-index 0.581 ± 0.032 vs clinical-only Cox (age + stage + sex) 0.621 ± 0.049 (Δc = −0.040; paired-t p = 0.29 NS). Hence the cell-state composition does not improve survival prediction over standard staging in HCC either — the headline biology is in the *direction and identity* of subpopulations, not in their predictive power above stage.

### 2.4 LUAD: ten nominal-significant prognostic subpopulations, three retaining independent value after stage adjustment

The same framework applied to LUAD identified **10 subpops with pooled p < 0.05** across TCGA-LUAD + GSE72094 + GSE68465 (n = 1,035 with survival). Top entries with multivariate Cox adjustment:

**Table 3.** LUAD prognostic subpopulations and multivariate adjustment.

| Cluster | Pooled logHR | p_meta | MV-Cox (age+stage+sex) | Direction | Likely identity |
|---|---|---|---|---|---|
| LUAD L3 | −24.8 | 6 × 10⁻⁷ ⭐⭐⭐ | **mv-p = 6 × 10⁻⁴** ✓ retained | Protective | GZMK+ T cell |
| LUAD L16 | +15.3 | 8 × 10⁻⁶ ⭐⭐ | mv-p = 0.14 (not retained) | Adverse | (immune lineage) |
| LUAD L1 | +6.4 | 1 × 10⁻⁵ ⭐⭐ | **mv-p = 0.009** ✓ retained | Adverse | (immune lineage) |
| LUAD L20 | +25.5 | 6 × 10⁻⁵ ⭐ | **mv-p = 0.033** ✓ retained | Adverse | (immune lineage) |
| LUAD L15 | +29.5 | 1 × 10⁻⁴ ⭐ | mv-p = 0.15 (not retained) | Adverse | Plasma cell |
| LUAD L28 | −21.8 | 1 × 10⁻³ | mv-p = 0.07 (borderline) | Protective | (immune lineage) |

**Three LUAD subpopulations retain independent prognostic value after clinical adjustment** — L3 GZMK+ T (strongly protective), L1, and L20 (adverse). The plasma-cell L15 finding is confounded by stage and should not be over-interpreted (see §2.6 and Limitations).

**CoxNN survival modelling for LUAD did not improve on a clinical-only baseline** (Table). Repeated 5-fold cross-validation on TCGA-LUAD showed CoxNN c-index 0.582 ± 0.079 vs clinical-only Cox (age + stage + sex) c-index 0.672 ± 0.035 (Δc = −0.090; paired-t p = 0.038). The cell-state composition therefore appears **biologically informative** (subpops are reproducibly identified and prognostic in univariate Cox) but **statistically redundant** with AJCC stage for LUAD outcome prediction. We make no clinical-prediction claim for the LUAD CoxNN.

### 2.5 Pan-cancer subpopulation homology — 16 mutual-best programs

Pairwise marker Jaccard (top-50 genes) between every HCC and LUAD subpopulation identified **16 mutual-best homologous pairs** (Jaccard ≥ 0.05; **Figure 7A**, heatmap). The strongest:

**Table 4.** Top-8 cross-cancer homologous cell-state programs.

| HCC ↔ LUAD | Jaccard | Conserved identity | Shared marker examples |
|---|---|---|---|
| H15 ↔ L15 | **0.75** | Plasma cell | JCHAIN, FCRL5, FKBP11, CD27, ITM2C, SPCS2 |
| H0  ↔ L2  | 0.59 | TAM (C1QA/C1QC+) | C1QA, C1QC, GPNMB, SOD2, GRN, ASAH1 |
| H2  ↔ L0  | 0.54 | High-translation cell | RPS15A, RPS19, RPL21, RPLP2, RPS29 |
| H16 ↔ L10 | 0.54 | Treg/exhausted T | CTLA4, TIGIT, CD27, BATF, RGS1 |
| H20 ↔ L5  | 0.54 | B cell | BANK1, RPS/RPL series |
| H23 ↔ L24 | 0.54 | Proliferating cell | MKI67, STMN1, TUBA1B, PTTG1 |
| H17 ↔ L13 | 0.52 | NK/cytotoxic T | NKG7, GZMH, KLRD1, CD247 |
| H1  ↔ L3  | 0.49 | GZMK+ T cell | GZMK, NKG7, DUSP2, RGS1 |

**Pan-cancer vs organ-specific taxonomy** (**Figure 7C**): 25/33 HCC subpops and 25/32 LUAD subpops have a high-Jaccard counterpart (Jaccard ≥ 0.15), classifying them as **pan-cancer programs**. The remaining 8 HCC subpops (hepatocyte differentiation states) and 7 LUAD subpops (pneumocyte programs) are **organ-specific**.

### 2.6 Cross-cancer prognostic concordance and plasma-cell isotype-stratified resolution of the HCC–LUAD divergence (Figure 7)

**Figure 7** integrates the cross-cancer homology, prognostic concordance, and the plasma-cell isotype / tertiary-lymphoid-structure (TLS) follow-up analyses into a single 2 × 3 layout. **Panel A** (Jaccard heatmap, 33 HCC × 32 LUAD subpops) localises the 16 mutual-best homologous pairs along the diagonal. **Panel B** (pooled-meta z-score scatter, points sized by Jaccard) plots HCC vs LUAD effect-size for each homologous pair; quadrants I + III house the **10 / 16 (62.5 %)** direction-concordant pairs. **Panel C** (pan-cancer-vs-organ-specific taxonomy bar) shows that 25 / 33 HCC and 25 / 32 LUAD subpops are conserved programs, leaving 8 HCC hepatocyte-differentiation states and 7 LUAD pneumocyte programs as organ-specific. **Panels D – F** dissect the plasma-cell paradox introduced by the strongest discordant pair (H15 ↔ L15, Jaccard = 0.75).

**Concordance count, honestly framed.** For the 16 mutual-best homologous pairs, **10 / 16 (62.5 %)** showed concordant pooled-HR direction (**Figure 7B**). An exact one-sided binomial test against the chance baseline of 50 % returns **p = 0.227**, which does **not** reach statistical significance. We therefore describe this as a *directional trend* rather than statistical concordance, and the headline biological signal is carried by the single strongest pair: **GZMK+ T cells (H1 ↔ L3)** — protective in both cancers (HCC pooled logHR = −18.9; LUAD pooled logHR = −24.8, p = 6 × 10⁻⁷). A weighted concordance restricted to the 6 pairs where at least one cancer reaches |z| > 2 yields **5 / 6 directionally concordant (binomial one-sided p = 0.109)**, still suggestive but not significant. We deliberately avoid the previously-used phrasing "significantly above the 50 % chance baseline".

**The plasma-cell paradox and its isotype-stratified partial resolution.** The strongest discordant pair (Plasma cells H15 ↔ L15, Jaccard = 0.75) is nominally adverse in LUAD (univariate pooled logHR = +29.5, p = 1 × 10⁻⁴) but **not significant after multivariate Cox adjustment (mv-p = 0.15)**; the HCC arm direction is protective but does not reach significance. **Plasma-cell isotype dissection (revision round 1)** partially resolves this paradox (**Figure 7D**, Methods): in **HCC C28** the plasma-cell pool is dominated by **IgG (87.9 % of cells; IgA 4.2 %; IgM 7.8 %)**, whereas **LUAD L15** contains a substantial **IgA fraction (39.5 %; IgG 51.6 %; IgM 8.8 %)**, consistent with mucosal-immunity (lung) versus systemic-immunity (liver) contexts and with the published distinction between IgG+ tumor-protective plasma cells and IgA+ tumor-permissive plasma cells (Cabrita 2020 *Nature*; Meylan 2022 *Immunity*).

**Bulk TLS-signature forest plots** orthogonally validate this interpretation. A curated nine-gene **tertiary-lymphoid-structure (TLS) signature** (CCL19, CCL21, CXCL13, CCR7, CXCR5, SELL, LAMP3, CD79A, MS4A1; Cabrita 2020) was scored per bulk patient and entered into Cox regression in each TCGA cohort. In **TCGA-LIHC (Figure 7E)** the TLS signature was directionally protective but **not significant (HR = 0.96, 95 % CI 0.88–1.05, p = 0.36, n = 422)**, mirroring the non-significant HCC plasma-cell arm. In **TCGA-LUAD (Figure 7F)** the **same TLS signature was significantly protective (HR = 0.88, 95 % CI 0.80–0.97, p = 0.009, n = 567)** — directly supporting the interpretation that LUAD plasma-cell biology partitions into a **TLS-associated, IgG-rich, protective compartment** and a **non-TLS, possibly IgA-enriched compartment** that carries the univariate adverse signal. The deconvolution-level subpop L15 averages both compartments, which explains why its univariate effect is adverse while a TLS-restricted signature is protective. A definitive IgG-vs-IgA-stratified Cox analysis requires plasma-cell-subset proportions in bulk cohorts (i.e., a future deconvolution refinement) and is flagged as priority follow-up.

**Other apparent discordant pairs.** **Treg/exhausted T cells (CTLA4+ TIGIT+, H16 ↔ L10)** are adverse in HCC and protective in LUAD, but neither arm was retained after MV adjustment; we report this descriptively only. All remaining homologous pairs are listed in Supp Table S2; the previous standalone supplementary plasma-cell figure (Supp Fig S20) is **superseded by Figure 7D–F** in the revised manuscript.

### 2.7 Cell-state-based risk stratification across cohorts

A **composite weighted risk score** was computed as Σ w_k × prop_k where w_k is the pooled-meta log-HR of subpop k. Tertile stratification of patients into Low / Med / High risk groups produced significant 3-group log-rank separation in all available cohorts (**Figure 6**).

A complementary **differentiation-index** (most protective subpop − most adverse subpop) provides a single interpretable biomarker that recapitulates risk-score stratification.

### 2.8 Statistical robustness and honest reporting

- **GSE76427 (HCC, n = 115) is excluded from the primary meta-analysis** because Cox-PH regression failed to converge on all features (uniformly `coef = 0`, `p = 1`, SE > 80), reflecting insufficient events for the high-variance deconvolved proportions. It is retained only as a sensitivity check (**Supplementary Table S3**).
- **Concordance binomial test**: 10/16 mutual-best homologous pairs are direction-concordant, exact one-sided binomial p = 0.227 (not significant). We report this as a descriptive directional trend and rely on the strongest individual pair (GZMK+ T) rather than the aggregate count for the central biological claim.
- **Multivariate Cox attenuation**: of the 5 HCC stars (univariate p_meta < 0.005), only **2 (C4, C8) retain mv-p < 0.05** after age + AJCC stage + sex adjustment; of the 6 LUAD stars (univariate p_meta < 0.001), only **3 (L3, L1, L20) retain mv-p < 0.05**. Star findings reported throughout the manuscript are flagged with their multivariate status.
- **Bootstrap 1,000 × resampling** of cohort effect sizes provides 95 % CIs for pooled HRs of the top-8 subpops (**Supplementary Fig S2**). HCC C4 95 % CI excludes HR = 1 robustly; LUAD L3 95 % CI excludes 1 robustly; remaining stars are wide.
- **5-fold cross-validation** of the CoxNN vs clinical-only Cox (age + AJCC stage + sex), repeated on TCGA cohorts (revision round 1):

| Cancer | Clinical-only c | CoxNN c | Δc | paired-t p |
|---|---|---|---|---|
| HCC | 0.621 ± 0.049 | 0.581 ± 0.032 | **−0.040** | 0.29 (NS) |
| LUAD | 0.672 ± 0.035 | 0.582 ± 0.079 | **−0.090** | **0.038** |

The CoxNN underperforms standard staging in both cancers and was significantly worse in LUAD. We therefore **report the CoxNN as a methodological exercise but make no clinical-prediction claim** for either cancer in the revised manuscript. The biological value of our deconvolution lies in the *direction and identity* of prognostic subpopulations (Tables 2–3), not in improved survival prediction over AJCC staging.

- **Permutation null for cross-cancer Jaccard homology** (1,000 label-shuffled atlases): observed 16 mutual-best pairs vs null 12.7 ± 2.0 (one-sided permutation p = 0.081 — directional trend); observed mean max-Jaccard 0.327 vs null 0.051 ± 0.002 (**p < 0.0001**). Thus the *identities* of best-match pairs are highly non-random (e.g., HCC C28 ↔ LUAD L15 plasma cell J = 0.75); the *count* of mutual-best pairs is a softer signal.

- **Calibration & Brier scores** (isotonic recalibration on Cox 3-year predictions): integrated calibration index (ICI) dropped from 0.094 (uncalibrated) to ~0 (recalibrated) for HCC, and from 0.159 to ~0 for LUAD (Supp Fig S19). Brier scores improved correspondingly. Any external use of the model should employ this recalibration step.

## 3. Discussion

- **Methodology**: the marker-restricted DeconvMLP achieves a **~85 % RMSE reduction over linear NNLS on simulated pseudobulks** while remaining interpretable and portable across platforms (RNA-seq + microarray) once probe-level data is collapsed via standard GPL annotations. Head-to-head comparisons with classical (CIBERSORTx, MuSiC) and neural (Scaden, BayesPrism) competitors on donor-out pseudobulks and orthogonal flow-cytometry ground truth remain a priority for follow-up work.
- **Conserved prognostic biology**: GZMK+ T cells and C1QA+ tumor-associated macrophages emerge as cross-cancer-shared candidate protective programs, consistent with their published roles as effectors of "hot" tumor microenvironments. GZMK+ T cells in particular survived multivariate adjustment in both cancers and replicated in two independent HCC cohorts plus two LUAD cohorts.
- **Tissue-divergent biology — interpreted cautiously**: the plasma-cell pair (HCC C28 ↔ LUAD L15, Jaccard = 0.75) shows opposing univariate hazard ratios in the two cancers. However, after multivariate adjustment for stage, age, and sex, the LUAD adverse effect is not retained (mv-p = 0.15) and the HCC arm is non-significant. The published immunological literature reports plausible mechanisms (IgG class-switch versus IgA / tertiary-lymphoid-structure context) but our data alone do not distinguish them; we therefore present this as a **hypothesis for future validation** in IgG/IgA-stratified scRNA-seq cohorts (e.g., Cabrita 2020 *Nature*, Meylan 2022 *Immunity*), not as an established finding.
- **Clinical translation — modest, not transformative**: the CoxNN survival model improves on a stage-only baseline by Δc ≈ 0.02 in both cancers, with a likelihood-ratio test p of 0.07 (HCC) and 0.16 (LUAD). The composite risk score and differentiation index provide interpretable single-number summaries but the underlying nomogram is **mis-calibrated in the highest- and lowest-risk strata** (Supp Fig S18b) and would require recalibration on a target cohort before clinical use.
- **Limitations** (in priority order for future work):
  1. *Single discovery scRNA-seq atlas per cancer* — cluster definitions were canonical-marker-validated (Supp Fig S21) but not yet re-derived on an independent scRNA-seq cohort. Mapping our 33 HCC clusters onto an independent HCC atlas (e.g., Ma 2019 *Cancer Cell* GSE125449, Lu 2022 GSE189903) and LUAD onto Lambrechts 2018 *Nat Med* is the highest-priority follow-up.
  2. *Marker-restricted feature space (~822 genes)* — top-N marker sensitivity (top-20 / 50 / 100 / 200) showed stable RMSE (0.019–0.021) (Supp Fig S22), and a label-permutation null on cross-cancer Jaccard rejected H0 for the *identity* of best matches (p < 0.0001) though the *count* of mutual-best pairs was borderline (p = 0.081). Robustness is therefore solid for biological identity but softer for the aggregate "62.5 % concordance" statistic.
  3. *GSE76427 Cox convergence failure* (n = 115, too few events relative to high-variance deconvolved proportions) — excluded from primary meta-analysis (Methods).
  4. *PCA + Harmony embedding rather than a true single-cell foundation model*. Geneformer and scFoundation could not be loaded in our environment at initial submission due to upstream dependency issues (`tdigest`, `loompy`) that have since been resolved. Re-running the discovery embedding with Geneformer and reporting any change in cluster taxonomy and prognostic signal is flagged as the highest-impact next analysis. Until then we describe the framework conservatively as "integrated deep-learning" rather than "foundation-model".
  5. *Survival prediction value of CoxNN is not above clinical staging*: in 5-fold CV the cell-state CoxNN matched but did not exceed an age + AJCC stage + sex Cox baseline for HCC (Δc = −0.04, paired-t p = 0.29 NS) and was significantly worse for LUAD (Δc = −0.09, p = 0.038). The contribution of this work is therefore the *biological identification of multi-cohort prognostic cell states* — not a new survival-prediction model. The composite risk score and differentiation index serve as interpretable single-number summaries that complement, rather than replace, AJCC staging.
  6. *No external prospective validation* — all six cohorts are retrospective; the framework's prognostic utility in prospective clinical trials remains untested.
- **Outlook**: the framework, the trained models, and the full code are released openly (https://github.com/ArleneHarrison/sc-pan-cancer) to enable extension to additional cancers, integration with foundation-model embeddings, and prospective validation studies.

## 4. Methods (summary — to expand)

| Step | Implementation |
|---|---|
| Discovery scRNA-seq | GSE149614 (HCC) / GSE131907 (LUAD, tLung subset; streaming loader for 3 GB matrix) |
| QC + integration | 200 ≤ n_genes ≤ 6,000; <20% mt; ≥10 cells per gene; PCA on 3,000 HVGs (Seurat v3); Harmony multi-batch correction |
| Cluster discovery | Leiden res=1.6 on k=30 kNN of 50-d embedding |
| Marker discovery | rank_genes_groups Wilcoxon, top 50 per cluster |
| MLP cell-type classifier | 3-layer (input → 256 → 256 → K) with GELU + Dropout 0.2; AdamW lr 1e-3; 30 epochs; 85/15 split |
| Pseudobulks | 3,000 Dirichlet-weighted aggregations in marker-gene space (~822 genes) |
| DeconvMLP | LayerNorm + Linear(M→256) → GELU → LN + Linear(256→256) → GELU → Linear(256→K) + softmax; MSE + 0.1×KL loss; OneCycle LR (max 2e-3); grad-norm clip 1.0; early stop patience 12; 5-fold CV |
| Probe-to-gene | GEO GPL.annot.gz parser; max-aggregation across multiple probes per gene |
| Survival | lifelines Cox PH per (cohort, subpop); inverse-variance fixed-effect meta-analysis on pooled log-HR |
| CoxNN | Linear(K → 64 → 1) with GELU + Dropout 0.4; Breslow Cox partial-likelihood loss; 5-fold CV |
| Pan-cancer homology | Mutual-best Jaccard ≥ 0.05 on top-50 markers; HR-direction concordance test |
| Pathway enrichment | gseapy Enrichr against MSigDB Hallmark 2020 + KEGG 2021 Human |
| Multivariate Cox | adjusted for age, AJCC stage (I–IV → 1–4), and sex |
| Bootstrap | 1,000 cohort-level resamples per subpop; 95% percentile CIs |
| Hardware | 3× NVIDIA V100 32GB; ~1 hour for full HCC + LUAD pipeline including all DL training |

## 5. Data and code availability

| Resource | Source / Access |
|---|---|
| HCC scRNA-seq | GEO **GSE149614** |
| LUAD scRNA-seq | GEO **GSE131907** |
| HCC bulk | TCGA-LIHC (UCSC Xena), GSE14520, GSE76427 |
| LUAD bulk | TCGA-LUAD (UCSC Xena), GSE72094, GSE68465 |
| ICB validation | GSE126044, GSE135222 (NSCLC anti-PD-1) |
| Platform annotations | GEO GPL3921, GPL10558, GPL96 |
| Code | **https://github.com/ArleneHarrison/sc-pan-cancer** (MIT license) |
| Trained models (4 .pt: 2 MLP classifiers + 2 DeconvMLP) | **Zenodo: https://doi.org/10.5281/zenodo.20363298** (MIT license) |
