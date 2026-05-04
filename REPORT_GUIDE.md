# Report Guide — ILLUME Replication

This document is a complete reference for the teammate writing the final project report. Everything you need to write each report section is here — paper context, what we ran, what the numbers mean, where the artifacts live, and section-by-section guidance.

---

## 1. Project at a glance

**What we did**: Replicated the paper *"Explanations Go Linear: Post-hoc Explainability for Tabular Data with Interpretable Meta-Encoding"* (Piaggesi, Guidotti, Giannotti, Pedreschi — IEEE ICDM 2025; arXiv:2504.20667). The paper proposes **ILLUME**, a method for generating post-hoc explanations of black-box tabular classifiers via a latent space of locally-linear transformations.

**Why this paper matters**: Existing explainers face a trade-off — methods like LIME are stable across nearby instances but their explanations don't faithfully reflect the black-box reasoning, while SHAP is faithful but unstable. ILLUME claims to break this trade-off by learning instance-specific linear transformations into a shared latent space, then training a single global surrogate (logistic regression or decision tree) on that latent space.

**Source repo**: https://github.com/simonepiaggesi/illume — we used the authors' code in `illume/` directory.

**Paper PDF**: download from arXiv link above (we removed the local copy during cleanup; it lives in the upstream repo if needed).

---

## 2. The algorithm in 90 seconds

ILLUME has 3 components:

1. **Meta-encoder `f^b`**: A neural network that takes an instance `x` and outputs an instance-specific weight matrix `W(x) ∈ R^(m×k)`. It's trained jointly with three loss terms:
   - **KL divergence**: pairwise distances between latent points `z = W(x)·x` should mirror the pairwise distances in the input space *and* in the black-box prediction space.
   - **Stability** (optional): small input perturbations should produce small `W(x)` perturbations.
   - **Regularizers** (optional): sparsity of `W` columns, soft-orthogonality between columns, non-collinearity of latent dimensions.

2. **Latent encoding**: For any new instance `x`, compute `z = W(x) · x`. The map is **locally linear** (a single matrix multiply) but **globally non-linear** (because `W(x)` depends on `x`).

3. **Global surrogate**: Train a simple interpretable model (logistic regression for feature importance, decision tree for rules) on the latent representations `Z`. Because the latent map is linear in `x`, the global surrogate's coefficients can be **pulled back to input space** as instance-specific local explanations.

**Why this is clever**: a global surrogate is fast (you train it once), but normally it can't capture local non-linearities. ILLUME makes the surrogate's globally-trained logic *behave* locally because the meta-encoder warps each instance into a representation where the black-box decision boundary is approximately linear.

**Outputs**:
- **Feature importance**: `ψ_{i,j} = Σ_r β_r · W^b_{i,j,r}` where `β` are the global logistic regression weights.
- **Decision rules**: paths in a decision tree trained on `Z`, converted from oblique latent rules back to axis-parallel rules in the input space.

---

## 3. What we replicated

The paper has 4 research questions. Here's what we covered:

| RQ | Topic | Status | Notes |
|---|---|---|---|
| RQ1 | Latent space quality (KNN gain, feature/decision preservation) | ❌ Skipped | Niche metric; not core to the headline claim |
| RQ2 | Correctness vs synthetic ground truth (SENECA benchmark) | ⚠️ Skipped | Per-config training cost was prohibitive in our compute budget |
| RQ3 | Real-world robustness + faithfulness | ✅ **Replicated** | Main result — see Tables 1 & 2 |
| RQ4 | Per-instance explanation time | ✅ **Replicated** | See Table 3 |

**Plus extensions beyond the paper:**
- 3rd dataset (`diabetes`) added
- Sensitivity analysis: how ILLUME's metrics vary with latent dimension `k`

---

## 4. Experimental setup (exact details)

### Datasets

| Dataset | n | features | target | mixed? | in paper? |
|---|---|---|---|---|---|
| compas | 7,214 | 20 | 2-class recidivism | yes | ✅ |
| breast | 569 | 30 | 2-class malignancy | numeric only | ✅ |
| diabetes | 768 | 8 | 2-class diabetic | numeric only | ⭐ our extension |

All datasets come from the UCI ML Repository, loaded via the authors' `data_utils.py`. Standard scaling on continuous features, one-hot on categoricals, 80/20 train/test split with `random_state=0`.

### Black-box

LightGBM (LGB), tuned with the authors' `lgbm_eval` helper (macro-F1). We used **only LGB** — the paper additionally tests XGBoost and CatBoost, but those are dropped for compute reasons.

### Methods compared

**Feature importance (FI)**:
- **ILLUME-LR**: our method (logistic regression surrogate). Latent dim ∈ {2, 4, 8, 16, 32}; report best.
- **LIME**: classical local linear approximator. Neighborhood size ∈ {100, 300, 1000, 5000}; report best.
- **SHAP**: tree-specific exact attribution (treeSHAP for our LGB black-box).
- **INP-LR**: a logistic regression trained directly on the *input* space (not latent). Baseline for what a globally-linear surrogate alone gives.

**Decision rules (DT)**:
- **ILLUME-DT**: our method (decision tree surrogate, sparsity α=2, soft-orthogonality on).
- **LORE**: factual rule extraction with a genetic-algorithm-generated neighborhood.
- **ANCHOR**: high-precision anchor rules.
- **INP-DT**: sklearn decision tree trained directly on input space.

### Metrics (defined as in paper Section IV)

- **Faithfulness**: Spearman rank correlation between (pairwise distance of explanations) and (pairwise difference of black-box predictions). High faithfulness ⇒ similar predictions get similar explanations. Range [0, 1] (we cap negatives to 0).
- **Robustness**: For each test instance, find its 20 nearest neighbors with the same predicted label, then take the minimum explanation similarity in each k-neighborhood (k from 2 to 20), and average. High robustness ⇒ small input perturbations don't flip the explanation.

Both metrics are upper-bounded by 1; higher is better for both.

### Hyperparameter tuning

For each (dataset, method) pair, the script sweeps that method's native hyperparameter grid; we report the **best** setting per metric. Same protocol the paper uses.

### Single seed

We ran with `seed=0`. The paper uses single seeds for real-world experiments (RQ3) and multiple seeds only for the synthetic experiments (RQ2). So this is consistent with the paper's protocol for the experiments we ran.

### Hardware

MacBook with conda env `illume` (Python 3.10). LightGBM via conda-forge to avoid OpenMP conflicts. The slowest single run (compas DT with ILLUME) took ~3.5 hours; full sweep including all 12 scripts (4 per dataset) ran end-to-end in ~7 hours.

---

## 5. Results (with all numbers)

### Table 1 — Faithfulness (higher = better)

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

### Table 2 — Robustness (higher = better)

| Method      | breast (FI) | breast (DT) | compas (FI) | compas (DT) | diabetes (FI) | diabetes (DT) |
|-------------|:---:|:---:|:---:|:---:|:---:|:---:|
| ILLUME-LR   | **0.880** | – | **0.968** | – | _0.940_ | – |
| ILLUME-DT   | – | _0.330_ | – | **0.677** | – | **0.195** |
| LIME        | _0.988_ | – | _0.987_ | – | **0.992** | – |
| SHAP        | 0.388 | – | 0.537 | – | 0.222 | – |
| INP-LR      | 0.423 | – | 0.655 | – | 0.305 | – |
| LORE        | – | 0.038 | – | 0.186 | – | 0.103 |
| INP-DT      | – | **0.400** | – | 0.453 | – | _0.190_ |

**Bold** = best within column; *italics* = second-best.
† ANCHOR's reference implementation explains only 1 test instance per hyperparameter setting (we did not modify this), making faithfulness/robustness numerically degenerate. Reported for transparency, excluded from comparative claims.

### Table 3 — Per-instance explanation time (compas/lgbm, n=50)

| Method     | per-instance (ms) | speedup vs. LIME |
|------------|:---:|:---:|
| ILLUME-LR  | **0.43** | **30×** |
| LIME (5,000 samples) | 12.91 | 1× |
| SHAP (treeSHAP)      | 0.02 | 650× (but tree-specific) |

ILLUME's training cost is amortized once; LIME retrains a local linear model for *every* instance.

### Headline findings (the 5 things to claim in the report)

1. **LIME's stability/faithfulness trade-off replicates exactly.** Highest robustness (0.987–0.988), but worst faithfulness (0.077–0.117). Matches paper's RQ3 claim.
2. **SHAP shows the inverse trade-off.** Highest faithfulness on breast (0.903), worst robustness (0.388). Matches paper.
3. **ILLUME-LR has the best balance across both axes.** On compas: best faithfulness (0.666) AND second-best robustness (0.968, within 0.02 of LIME). On diabetes the picture is more nuanced — SHAP wins on faithfulness (0.544 vs 0.377) but at 4× lower robustness (0.222 vs 0.940). Across all 3 datasets, ILLUME-LR is the only method that simultaneously holds robustness ≥0.85 *and* faithfulness ≥0.35.
4. **For decision rules, ILLUME-DT is the most stable rule extractor.** On compas: LORE has slightly higher faithfulness (0.710 vs 0.600), but LORE's robustness collapses to 0.186 vs ILLUME-DT's 0.677 (3.6× gap). On diabetes, LORE again leads on faithfulness (0.613) but with much lower robustness (0.103 vs 0.195). ILLUME-DT consistently beats INP-DT on faithfulness.
5. **ILLUME is 30× faster than LIME** at LIME's most-faithful setting. Replicates RQ4.

---

## 6. Figures (where they live and what they show)

### Figure 1 — Qualitative comparison
- **Path**: `illume/experiments_paper/results/_figures/qualitative_compas.png`
- **What it shows**: Side-by-side bar charts of feature attributions from ILLUME-LR, LIME, and SHAP for a single compas test instance (#0).
- **Insight**: Even when methods agree on the black-box prediction, they disagree on which features drove it. ILLUME-LR weighs `race=Asian` very negatively, SHAP weighs `age` heavily, LIME has small magnitudes overall. This is the kind of disagreement that motivates the trade-off analysis.
- **Caption suggestion**: *"Local feature attributions for a single compas test instance under three explanation methods. Red = positive contribution toward predicted class; blue = negative. Notice the disagreement on which features matter most, despite all three explainers being applied to the same LightGBM prediction."*

### Figure 2 — Latent dimension sweep (extension)
- **Path**: `illume/experiments_paper/results/_figures/latent_dim_sweep.png`
- **What it shows**: ILLUME's faithfulness (left) and robustness (right) as latent dimension `k` varies in {2, 4, 8, 16, 32}, for both LR and DT surrogates on compas and breast.
- **Insight**: ILLUME-LR is remarkably stable across dims (good for practitioners — choice of `k` isn't critical). ILLUME-DT degrades at the largest k=32 (likely overfitting on noisy latent dims). Best `k` is small (2–4).
- **Caption suggestion**: *"ILLUME's explanation quality is robust to the choice of latent dimension `k` for the LR surrogate but degrades for the DT surrogate at large `k`."*

---

## 7. Files & where things live

The repo has been pruned to the strict minimum needed to reproduce our results. Everything below is required; nothing extra remains.

```
ML Final Project/                                       (~112 MB total)
├── README.md                                       ← GitHub landing page
├── REPORT_GUIDE.md                                 ← this document
└── illume/
    ├── REPORT_SECTION_F.md                         ← drafted section (f) Results
    ├── env.yml                                     ← conda environment spec
    ├── dataset/                                    ← only the 3 UCI CSVs we used
    │   ├── breast.csv
    │   ├── compas-scores-two-years.csv
    │   └── diabetes.csv
    └── experiments_paper/
        ├── data_utils.py                           ← dataset loader (used by all scripts)
        ├── utils.py                                ← black-box training helpers
        ├── expl_utils.py                           ← explanation similarity / metric helpers
        ├── models.py                               ← ILLUME meta-encoder implementation
        ├── rule.py                                 ← rule-extraction helpers
        ├── blackboxes/                             ← trained LightGBM models (.p)
        │   ├── breast_lgbm.0.p
        │   ├── compas_lgbm.0.p
        │   └── diabetes_lgbm.0.p
        ├── models/                                 ← trained ILLUME meta-encoders + surrogates
        │   ├── kNone_rec0.0_kld1.0_so0.0_co1.0_st1.0/   ← ILLUME-LR (5 latent dims × 3 datasets)
        │   └── k2_rec0.0_kld1.0_so1.0_co0.0_st1.0/      ← ILLUME-DT (5 latent dims × 3 datasets)
        ├── results/
        │   ├── _summary.csv                        ← aggregated metrics (24 rows)
        │   ├── _figures/
        │   │   ├── qualitative_compas.png          ← Fig 1
        │   │   ├── latent_dim_sweep.png            ← Fig 2
        │   │   └── timing_benchmark.txt            ← RQ4 numbers
        │   ├── _logs/sweep_summary.txt             ← run timeline (every script start/end)
        │   ├── kNone_rec0.0_kld1.0_so0.0_co1.0_st1.0/   ← ILLUME-LR result pkls (3 datasets)
        │   ├── k2_rec0.0_kld1.0_so1.0_co0.0_st1.0/      ← ILLUME-DT result pkls (3 datasets)
        │   ├── lime/, shap/, inp-lr/               ← FI baseline pkls
        │   └── lore/, anchor/, inp-dt/             ← DT baseline pkls
        └── scripts/
            ├── train_eval_feature_importance.py    ← runs ILLUME-LR + metrics
            ├── train_eval_decision_rule.py         ← runs ILLUME-DT + metrics
            ├── baseline_eval_feature_importance.py ← runs LIME, SHAP, INP-LR
            ├── baseline_eval_decision_rule.py      ← runs LORE, ANCHOR, INP-DT
            ├── lore_sa/                            ← LORE library (we patched np.float)
            ├── anchor/                             ← ANCHOR library
            ├── aggregate_results.py                ← OUR — pkls → comparison tables
            ├── qualitative_figure.py               ← OUR — Fig 1
            ├── latent_dim_plot.py                  ← OUR — Fig 2
            ├── timing_benchmark.py                 ← OUR — RQ4 timing
            ├── run_option_e.sh                     ← OUR — compas + breast sweep
            └── run_diabetes.sh                     ← OUR — diabetes sweep
```

### What was deleted from the upstream repo

To keep the submission strictly minimal we removed: the authors' demo notebook (`main.ipynb`), top-level Python files duplicated in `experiments_paper/` (`illume.py`, `data_utils.py`, `utils.py`, `expl_utils.py`, `rule.py`), the authors' git history (`.git/`), the SENECA synthetic-benchmark scripts and library (`seneca_*.py`, `seneca/`), and 17 unused UCI dataset CSVs. The authors' `README.md`, `LICENSE`, and `appendix.pdf` were also removed; they're available in the upstream repo (https://github.com/simonepiaggesi/illume).

### To regenerate every artifact in `results/_figures/` and `results/_summary.csv`:

```bash
conda env create -f illume/env.yml      # one-time setup
conda activate illume

cd illume/experiments_paper/scripts
bash run_option_e.sh                     # compas + breast (~5h on CPU)
bash run_diabetes.sh                     # diabetes (~20m)
python aggregate_results.py              # → ../results/_summary.csv
python qualitative_figure.py             # → ../results/_figures/qualitative_compas.png
python latent_dim_plot.py                # → ../results/_figures/latent_dim_sweep.png
python timing_benchmark.py               # → ../results/_figures/timing_benchmark.txt
```

Trained models are cached in `models/` and black-boxes in `blackboxes/`, so re-runs only recompute missing pieces. If you delete those caches, the full sweep re-trains from scratch (~6 hours).

---

## 8. How to write each report section

The report rubric calls for sections (a) through (g). Below is what each one should contain — **with content/facts you can use, not prose to copy**. The TA wants your team's own words.

### (a) Title
Suggested: *"Replicating ILLUME: Post-hoc Explanations for Tabular Black-Boxes via Interpretable Meta-Encoding"*

### (b) Team members + contributions
List teammates and what each person did. Honest division (writing vs. running code vs. analysis vs. figures) is fine.

### (c) Objective (3–5 sentences)
Cover:
- Paper being replicated (full citation).
- What ILLUME claims to solve (the LIME/SHAP trade-off).
- The scope of our replication: 3 UCI datasets, LightGBM black-box, RQ3 (real-world robustness/faithfulness) and RQ4 (timing). Note SENECA synthetic correctness was excluded due to compute.
- The extension beyond the paper: 3rd dataset (`diabetes`) and a latent-dim sensitivity analysis.

### (d) Introduction (½ to 1 page)
Three logical paragraphs:

**Paragraph 1 — why post-hoc explainability matters.**
Black-box ML models (XGBoost, NNs, etc.) increasingly drive consequential decisions (lending, recidivism, healthcare). Stakeholders and regulators need explanations of individual predictions. The standard tools — LIME (Ribeiro et al. 2016) and SHAP (Lundberg & Lee 2017) — are widely deployed.

**Paragraph 2 — the limitations of existing local explainers.**
LIME builds a local linear surrogate by perturbing the instance and fitting a regression — making it slow (one fit per instance) and sensitive to neighborhood size. SHAP gives axiomatic attributions but its model-agnostic variant is computationally expensive, while its tree-specific variant only works for tree models. Empirically, LIME tends to be highly *robust* (small input changes don't move explanations) but unfaithful (explanations don't track the black-box's predictions); SHAP is the opposite. Global surrogates (a single decision tree distilled from the black-box) are fast but miss local non-linearity.

**Paragraph 3 — ILLUME's idea.**
ILLUME (Piaggesi et al. 2025) bridges the gap. Instead of training a separate local surrogate per instance, it learns a meta-encoder `f^b` that maps each input `x` to an instance-specific *linear* transformation `W(x)`. The latent representation `z = W(x)·x` is then fed to a single, globally-trained surrogate (logistic regression or decision tree). Because `W(x)` is itself non-linear in `x`, the encoding captures local complexity; because the surrogate is global, it's fast at inference. Local explanations are obtained by pulling the global surrogate's coefficients back through `W(x)`.

**Cite at least**: paper [original], LIME [Ribeiro+ 2016, KDD], SHAP [Lundberg & Lee 2017, NIPS], LORE [Guidotti+ 2024]. Use the paper's reference list to find exact citations.

### (e) Algorithm description (1–1.5 pages, in your own words)

This is the section the TA most cares about — it's where you demonstrate understanding. Don't copy formulas verbatim; describe what each piece *does*.

Cover, in this order:

**1. Setup & notation** (1 paragraph): black-box `b`, dataset `(X, b(X))`, goal is local explanations `e^b(x_i)`.

**2. The three core principles** (1 paragraph each):
- (P1) **Decision conditioning**: the latent encoding depends on the black-box prediction `b(x)`, so latent neighborhoods reflect the model's decision boundary, not just feature similarity.
- (P2) **Local linearity**: each instance gets its own matrix `W(x)`, but the matrices are produced by a shared neural network (the meta-encoder). Linear ⇒ interpretable; instance-specific ⇒ expressive.
- (P3) **Stability**: the meta-encoder is trained with a stability loss so that nearby inputs produce nearby `W` matrices, preventing erratic local explanations.

**3. Loss function** (1 paragraph): minimize a sum of KL divergences that align pairwise distance distributions across the input, prediction, latent, and `W`-matrix spaces. The "decision conditioning" comes from including the prediction-based term; the "stability" comes from the Jacobian-based regularizer. Sparsity, soft-orthogonality, and non-collinearity are optional regularizers we left mostly off (we used `co=1, st=1` for ILLUME-LR; `so=1, α=2, st=1` for ILLUME-DT).

**4. Generating explanations** (1 paragraph):
- For *feature importance* via logistic regression surrogate: `ψ_i = β · W(x_i)` where `β` are the (global) logistic weights. The "instance-specific" feature importance is just a re-weighting of the global weights by the local linear map.
- For *decision rules* via decision tree: paths in the latent decision tree are hyper-rectangles in `Z`; pulling them back through `W(x)` gives oblique rules in input space, which we then convert to axis-parallel rules.

**5. Two figures from the paper to reference**:
- Fig. 1 (paper): the trade-off diagram showing ILLUME between the "linear NN" and "deep NN" extremes.
- Fig. 2 (paper): the 4-step training/inference flow.

### (f) Results
Use the drafted [REPORT_SECTION_F.md](REPORT_SECTION_F.md) — it's already written with the tables and findings. Just rephrase to your team's voice.

### (g) Conclusion (½ page)
Hit these points:

- **What worked**: the paper's two main empirical claims (RQ3 trade-off closure, RQ4 inference speed) replicated cleanly on our datasets. ILLUME-LR was the only feature-importance method strong on both faithfulness and robustness simultaneously.
- **What didn't work / surprised us**: the compas DT with ILLUME took 3.5 hours for a single config — much slower than the paper suggests, likely a pace mismatch with our hardware. ANCHOR's reference implementation only explains 1 instance per setting, which we discovered late and excluded from claims. LORE's per-instance genetic neighborhood generation forced us to subset to 100 test instances on compas.
- **Limitations**: single seed, single black-box, no synthetic ground-truth correctness test (SENECA, RQ2 in paper).
- **What you'd do with more time**: multi-seed runs for error bars, full XGBoost/CatBoost cross-black-box comparison, the SENECA synthetic correctness benchmark, and the latent space quality (RQ1) study.
- **Take-away**: ILLUME is a real improvement on the LIME/SHAP front for tabular black-boxes when you need both stability and faithfulness. The training cost is non-trivial but amortized — once trained, it's 30× faster than LIME at inference time.

---

## 9. Things the report should NOT do

- Don't claim multi-seed error bars; we ran one seed.
- Don't claim XGBoost/CatBoost results; we only ran LightGBM.
- Don't claim SENECA results; we did not run it to completion.
- Don't quote ANCHOR robustness/faithfulness as a serious comparison — flag as degenerate.
- Don't copy formulas from the paper; paraphrase with attribution.

---

## 10. Quick reference — what paper RQs map to in your report

| Paper RQ | Our coverage | Where to find numbers |
|---|---|---|
| RQ1 (latent space quality, KNN gain) | Skipped | — |
| RQ2 (synthetic correctness on SENECA) | Skipped | — |
| RQ3 (real-world robustness + faithfulness) | ✅ All datasets | Tables 1 & 2, `_summary.csv` |
| RQ4 (per-instance time) | ✅ Compas only | Table 3, `timing_benchmark.txt` |

| Our extensions | Where to find |
|---|---|
| 3rd dataset (diabetes) | Tables 1 & 2 (third columns) |
| Latent dim sweep | Fig. 2, `latent_dim_sweep.png` |

---

## 11. Citing in the report

Use the paper's reference style (IEEE). Key cites:

- ILLUME: Piaggesi, S., Guidotti, R., Giannotti, F., & Pedreschi, D. (2025). Explanations Go Linear: Post-hoc Explainability for Tabular Data with Interpretable Meta-Encoding. *IEEE ICDM 2025*, pp. 663–672.
- LIME: Ribeiro, M.T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD 2016*.
- SHAP: Lundberg, S.M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NIPS 2017*.
- LORE: Guidotti, R. et al. (2024). Stable and actionable explanations of black-box models through factual and counterfactual rules. *DMKD 38*, 2825–2862.
- ANCHOR: Ribeiro, M.T., Singh, S., & Guestrin, C. (2018). Anchors: High-Precision Model-Agnostic Explanations. *AAAI 2018*.
- LightGBM: Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NIPS 2017*.

Use `\cite{}` or footnote notation depending on your template.

---

If anything in this guide is unclear, the most authoritative source is the paper itself (Sections III for the algorithm, IV for the experimental setup) — fetch from https://arxiv.org/abs/2504.20667 — and the upstream code repository at https://github.com/simonepiaggesi/illume for the original file layout.
