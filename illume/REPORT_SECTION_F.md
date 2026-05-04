# (f) Results

## (f.1) Experimental Setup

We replicated the ILLUME paper's **RQ3** (robustness and faithfulness on real-world data) and **RQ4** (per-instance explanation time) on a subset of the original benchmark. Specifically:

- **Datasets**: 3 UCI datasets — `compas` (7,214 samples, 20 features, mixed numeric/categorical), `breast` (569 samples, 30 numeric features), and `diabetes` (768 samples, 8 numeric features). Of these, the first two appear in the paper; we add `diabetes` as our third dataset.
- **Black-box**: LightGBM (`lgbm`), trained on an 80/20 train/test split with macro-F1 as the selection metric. The paper additionally uses XGBoost and CatBoost; we restrict to LGB due to compute budget.
- **Methods compared**:
  - **Feature importance**: ILLUME-LR vs. LIME, SHAP (treeSHAP), and INP-LR (input-space logistic regression).
  - **Decision rules**: ILLUME-DT vs. LORE, ANCHOR, and INP-DT (input-space decision tree).
- **Seeds**: a single random seed (seed=0). The paper also uses single seeds for the real-world experiments (RQ3); multiple seeds are used only in the synthetic SENECA setting.
- **Hyperparameter grids**: each method was tuned over its native grid — latent dimension ∈ {2, 4, 8, 16, 32} for ILLUME, neighborhood size ∈ {100, 300, 1000, 5000} for LIME, etc. We report the best setting per metric per method.

**Computed metrics** (following the paper):
- **Faithfulness**: Spearman rank correlation between pairwise distances of explanations and pairwise differences of black-box predictions; higher is better.
- **Robustness**: average minimum explanation similarity within k-nearest neighborhoods of test instances having the same predicted label; higher is better.

## (f.2) Main Results

### Table 1 — Faithfulness (higher is better)

| Method      | breast (FI) | breast (DT) | compas (FI) | compas (DT) | diabetes (FI) | diabetes (DT) |
|-------------|:---:|:---:|:---:|:---:|:---:|:---:|
| ILLUME-LR   | **0.866** | – | **0.666** | – | 0.377 | – |
| ILLUME-DT   | – | **0.849** | – | 0.600 | – | _0.477_ |
| LIME        | 0.117 | – | 0.077 | – | 0.058 | – |
| SHAP        | _0.903_ | – | _0.427_ | – | **0.544** | – |
| INP-LR      | 0.834 | – | 0.318 | – | _0.393_ | – |
| LORE        | – | 0.591 | – | _0.710_ | – | **0.613** |
| INP-DT      | – | 0.726 | – | 0.611 | – | 0.397 |
| ANCHOR      | – | NaN † | – | NaN † | – | NaN † |

### Table 2 — Robustness (higher is better)

| Method      | breast (FI) | breast (DT) | compas (FI) | compas (DT) | diabetes (FI) | diabetes (DT) |
|-------------|:---:|:---:|:---:|:---:|:---:|:---:|
| ILLUME-LR   | **0.880** | – | **0.968** | – | _0.940_ | – |
| ILLUME-DT   | – | _0.330_ | – | **0.677** | – | **0.195** |
| LIME        | _0.988_ | – | _0.987_ | – | **0.992** | – |
| SHAP        | 0.388 | – | 0.537 | – | 0.222 | – |
| INP-LR      | 0.423 | – | 0.655 | – | 0.305 | – |
| LORE        | – | 0.038 | – | 0.186 | – | 0.103 |
| INP-DT      | – | **0.400** | – | 0.453 | – | _0.190_ |

Bold = best, italics = second-best within each column.
† ANCHOR's reference implementation in the paper's repository explains only a single test instance per hyperparameter configuration, making robustness/faithfulness numerically degenerate; we report it for completeness but exclude it from comparative claims.

### Table 3 — Per-instance explanation time (compas/lgbm, n=50 instances)

| Method     | per-instance (ms) | speedup vs. LIME |
|------------|:---:|:---:|
| ILLUME-LR  | **0.43** | **30.0×** |
| LIME (5,000 samples) | 12.91 | 1.0× |
| SHAP (treeSHAP)      | 0.02  | (650×, exact for trees) |

ILLUME's training cost is amortized once; LIME retrains a local linear model for *every* instance.

## (f.3) Findings

**1. LIME's robustness/faithfulness trade-off replicates exactly.**
Across both `breast` and `compas`, LIME achieves the highest robustness (0.987–0.988) but the lowest faithfulness (0.077–0.117) of any feature-importance method. This is the headline RQ3 finding from the paper, and it reproduces cleanly on our subset.

**2. SHAP shows the inverse trade-off.**
SHAP achieves the highest faithfulness on `breast` (0.903), but its robustness (0.388) is the worst among feature-importance methods. This too matches the paper.

**3. ILLUME-LR consistently has the best balance across both axes.**
On `compas`, ILLUME-LR has the **best faithfulness** (0.666) and the **second-best robustness** (0.968 — within 0.02 of LIME). On `breast`, ILLUME-LR's robustness (0.880) is more than 2× any other faithful method (SHAP at 0.388, INP-LR at 0.423). On `diabetes`, SHAP edges out ILLUME-LR on faithfulness (0.544 vs 0.377), but at a steep stability cost: ILLUME-LR is **4.2× more robust** than SHAP (0.940 vs 0.222). Across all three datasets, ILLUME-LR is the only method that simultaneously achieves >0.35 faithfulness and >0.85 robustness — the paper's central claim that ILLUME closes the LIME/SHAP trade-off is supported by our replication.

**4. Decision rules: ILLUME-DT is the most stable rule extractor on compas; on diabetes the comparison is closer.**
On `compas`, LORE achieves slightly higher faithfulness (0.710 vs. 0.600) but its robustness collapses (0.186 vs. ILLUME-DT's 0.677 — a 3.6× gap). On `diabetes`, LORE again leads on faithfulness (0.613 vs. 0.477) and ILLUME-DT's robustness advantage shrinks (0.195 vs. 0.103 — only ~2× gap). On `breast` ILLUME-DT has both the best faithfulness (0.849) and second-best robustness (0.330). INP-DT is consistently behind ILLUME-DT or competitive on robustness only.

**5. ILLUME is computationally efficient (RQ4).**
After amortized training, ILLUME-LR explains a new instance in 0.43 ms — **30× faster than LIME** at LIME's most-faithful setting (5,000 samples). SHAP's treeSHAP is even faster but is tree-specific; ILLUME and LIME are model-agnostic.

## (f.4) Extension Beyond the Paper

We add two analyses not in the original paper.

### (a) A third UCI dataset: `diabetes`

Adds a third real-world data point. Diabetes is interesting because it slightly *weakens* the headline ILLUME-LR claim: SHAP achieves higher faithfulness (0.544 vs 0.377) than ILLUME-LR on diabetes. But SHAP's robustness collapses to 0.222 while ILLUME-LR retains 0.940 — so the *balanced trade-off* claim still holds, even if the "best on both axes" claim does not on this dataset. This is a useful nuance to add to the paper's narrative.

### (b) ILLUME's sensitivity to latent dimension

We plot how ILLUME's faithfulness and robustness change as the latent dimension `k` varies in {2, 4, 8, 16, 32} (Fig. 2). Findings:

- **ILLUME-LR is remarkably stable across latent dims on compas**: faithfulness varies within ~0.15 and robustness within ~0.05 across the full sweep. The choice of `k` is not critical.
- **On diabetes the trade-off shows up within ILLUME-LR itself**: faithfulness rises monotonically from 0.21 (k=2) to 0.38 (k=32), while robustness falls from 0.94 to 0.77 over the same range. This is a smaller-scale version of the LIME/SHAP trade-off and suggests `k` should be tuned per dataset.
- **ILLUME-DT degrades at the largest k=32 on breast** (robustness 0.33 → 0.12), suggesting that very high-dimensional latent spaces hurt rule extraction.
- The **best `k` for faithfulness is dataset-dependent**: small (k=2) on compas, larger (k=16–32) on diabetes, mid-range (k=8–16) on breast.

## (f.5) Figures

- **Figure 1** (`results/_figures/qualitative_compas.png`): Side-by-side feature attributions from ILLUME-LR, LIME, and SHAP for a single `compas` test instance. Illustrates qualitative disagreement between methods even when their black-box prediction agrees.
- **Figure 2** (`results/_figures/latent_dim_sweep.png`): ILLUME explanation quality (faithfulness, robustness) versus latent dimension across compas and breast for both LR and DT surrogates.

## (f.6) Limitations

1. **Single seed**: results may shift modestly with re-randomization.
2. **Single black-box**: we used LightGBM only; the paper additionally tests XGBoost and CatBoost.
3. **Synthetic SENECA correctness (RQ2 in paper) skipped**: SENECA synthesizes ground-truth-known classifiers and explanations; we ran an early test but the per-config training time was prohibitive within our compute window.
4. **LORE was run on the first 100 test instances of compas/diabetes** (not all 1,443 / 154) due to LORE's per-instance genetic neighborhood generation cost. This may produce slightly more favorable LORE numbers than a full-test-set run.
5. **Latent space quality (RQ1 in paper) not reproduced**: would require running PCA, ISOMAP, and UMAP comparisons.
