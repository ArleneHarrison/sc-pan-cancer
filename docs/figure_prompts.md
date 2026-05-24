# 图表补充指南 — BioRender 机制图 + Mermaid 流程图

## 1. BioRender 提示词(免费试用 1 周可做完)

[biorender.com](https://www.biorender.com) → 注册免费账户(.edu 邮箱可申请教育版)

### Fig X: 假想"细胞-亚群-预后"机制图(Discussion 用)

**Prompt for BioRender canvas**:

```
Three-panel mechanism figure:
PANEL A "HCC tumor microenvironment":
  - liver tissue background (use liver template)
  - well-differentiated hepatocytes (C4) labeled "protective"  → green halo
  - dedifferentiated hepatocytes (C3) labeled "adverse" → red halo
  - proliferative tumor cells (C6, BIRC5+) → red halo
  - NK/T cell (C8) → red halo with exhaustion markers (PD-1, TIM-3)
  - plasma cell (C28) → orange (paradoxical)
PANEL B "LUAD tumor microenvironment":
  - lung tissue background (alveolar template)
  - GZMK+ T cell (L3) infiltrating → green halo (protective)
  - tumor cell mass → grey
  - plasma cell (L15) → red halo (adverse — opposite of HCC!)
  - Treg (L10) → green halo
PANEL C "Cross-cancer concordance":
  - center diagram: arrows from HCC programs ↔ LUAD programs
  - GZMK+ T arrow: solid green (both protective)
  - Plasma cell arrow: split red/green (tissue-divergent)
  - TAM arrow: solid green (both protective)
```

BioRender's template library has all the cell icons (hepatocyte, T cell, plasma cell, NK, macrophage, etc.) — drag-and-drop.

---

### Fig 1: Pipeline mechanism (alternative to matplotlib schematic)

If you want a polished workflow figure:

**Prompt**:
```
Horizontal pipeline diagram with 5 stages:
1. INPUT: single-cell atlas icon (HCC 55k cells + LUAD 44k cells)
2. EMBEDDING: neural network icon → 50-d vector
3. CLUSTERING: UMAP cloud + Leiden segments
4. DECONVOLUTION: bulk RNA-seq icon → cell-state proportions bar chart
5. SURVIVAL: KM curve + forest plot
Arrows between stages, label each stage with the method (PCA+Harmony, Leiden, DeconvMLP, Cox + meta).
Bottom row: cross-cancer arrows connecting HCC and LUAD branches.
```

---

## 2. Mermaid 流程图(自动嵌入 GitHub README/草稿)

复制到 GitHub Markdown 或 mermaid.live 渲染:

```mermaid
flowchart LR
    subgraph HCC[HCC pipeline]
        H1[GSE149614<br/>55,100 cells] --> H2[PCA + Harmony<br/>50-d embedding]
        H2 --> H3[Leiden res=1.6<br/>33 subpopulations]
        H3 --> H4[MLP classifier<br/>val acc 0.96]
        H3 --> H5[Top-60 markers<br/>~822 genes]
        H5 --> H6[Pseudobulks ×3000]
        H6 --> H7[DeconvMLP<br/>RMSE 0.018]
        H7 --> H8[TCGA-LIHC 423<br/>GSE14520 445<br/>GSE76427 167]
        H8 --> H9[Cox + meta<br/>+ CoxNN c=0.61]
    end

    subgraph LUAD[LUAD pipeline]
        L1[GSE131907<br/>44,194 cells] --> L2[PCA + Harmony]
        L2 --> L3[Leiden<br/>32 subpopulations]
        L3 --> L4[MLP classifier<br/>val acc 0.92]
        L3 --> L5[Top-60 markers]
        L5 --> L6[Pseudobulks]
        L6 --> L7[DeconvMLP<br/>RMSE 0.016]
        L7 --> L8[TCGA-LUAD 520<br/>GSE72094 442<br/>GSE68465 442]
        L8 --> L9[Cox + meta<br/>+ CoxNN c=0.57]
    end

    H3 --> X[Cross-cancer<br/>Jaccard + concordance]
    L3 --> X
    X --> RESULT[16 homologous pairs<br/>10/16 concordant<br/>GZMK+ T conserved,<br/>plasma-cell paradox]
```

---

### Mermaid 模型架构(Mermaid 不擅长架构图,以下仅参考):

```mermaid
flowchart TD
    INPUT[Input: cell embedding<br/>B × 50] --> L1[Linear 50→256]
    L1 --> A1[GELU + Dropout 0.2]
    A1 --> L2[Linear 256→256]
    L2 --> A2[GELU + Dropout 0.2]
    A2 --> L3[Linear 256→K]
    L3 --> OUT[Softmax K classes]
    OUT --> LOSS[Cross-entropy loss]
```

**架构图我已经用 matplotlib 画了**(fig2_architectures.png),效果更好,直接用那张。

---

## 3. 其他类似论文常用的图(供你扩展参考)

Genome Medicine + 单细胞 + 生存类论文,主图一般 5-7 张:

| 图 | 内容 | 我们已有? |
|---|---|---|
| **Fig 1** | 流程图 / 研究设计 | ✅ fig1_schematic.png |
| **Fig 2** | 模型架构(DL 论文必备) | ✅ fig2_architectures.png |
| **Fig 3** | UMAP + cell type 注释 | ✅ fig3_umaps.png |
| **Fig 4** | 方法性能(我们的 NNLS 对比) | ✅ fig4_deconv_bench.png |
| **Fig 5** | 主疾病(HCC)预后亚群 | ✅ fig5_hcc_prognostic.png |
| **Fig 6** | 第二疾病(LUAD)预后亚群 | ✅ fig6_luad_prognostic.png |
| **Fig 7** | 跨癌种 / 跨队列(我们的核心创新) | ✅ fig7_cross_cancer.png |
| **Fig 8** | 临床转化(风险分层、MV Cox) | ✅ fig8_clinical.png |

**Supp Fig**:
| | | |
|---|---|---|
| S1 | 训练曲线全集 | ✅ figS1_training_curves.png |
| S2 | Bootstrap CI 森林 | ✅ figS2_bootstrap_CI.png |
| S3 | 差异化指数 KM | ✅ figS3_diff_index.png |
| S4 | Hyperparameter sensitivity(可加) | ⏳ TODO |
| S5 | Drug response(可加,需 GDSC) | ⏳ TODO |
| S6 | 机制图(BioRender)| ⏳ 你做 |

---

## 总结

我能给你的 8 张主图 + 3 张 supp 图,**全部 300+ DPI PNG + PDF**,可直接放投稿包。

机制图(BioRender)是唯一需要你手工做的部分(40 分钟在 BioRender 拖拽就能完成)。

如果你想再加 Fig S4/S5(超参数敏感性 + 药物响应),我可以再写脚本跑。
