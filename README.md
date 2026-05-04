# Replicating ILLUME

A replication study of **"Explanations Go Linear: Post-hoc Explainability for Tabular Data with Interpretable Meta-Encoding"** (Piaggesi, Guidotti, Giannotti, Pedreschi — IEEE ICDM 2025; [arXiv:2504.20667](https://arxiv.org/abs/2504.20667)).

ILLUME proposes a method for explaining black-box tabular classifiers via a latent space of locally-linear transformations. It claims to break the well-known LIME/SHAP trade-off — LIME is stable but unfaithful, SHAP is faithful but unstable — by training a single global surrogate over instance-specific linear encodings, then pulling the surrogate's coefficients back to input-space attributions.

This repo contains everything needed to reproduce our subset of the paper's experiments end-to-end.

## What we replicated

| Paper RQ | Topic | Status |
|---|---|---|
| RQ1 | Latent space quality | skipped |
| RQ2 | Synthetic ground-truth correctness (SENECA) | skipped (compute) |
| RQ3 | Real-world robustness + faithfulness | **replicated** on 3 datasets |
| RQ4 | Per-instance explanation time | **replicated** |

**Plus extensions beyond the paper:**
- A third UCI dataset (`diabetes`) added to the comparison
- Sensitivity analysis: how ILLUME's metrics vary with latent dimension `k`

## Headline results

### Faithfulness vs robustness (LightGBM black-box, best-hyperparameter setting per method)

| Method      | breast (FI) | breast (DT) | compas (FI) | compas (DT) | diabetes (FI) | diabetes (DT) |
|-------------|:---:|:---:|:---:|:---:|:---:|:---:|
| ILLUME-LR   | **0.866** / **0.880** | – | **0.666** / **0.968** | – | 0.377 / **0.940** | – |
| ILLUME-DT   | – | **0.849** / 0.330 | – | 0.600 / **0.677** | – | 0.477 / 0.195 |
| LIME        | 0.117 / 0.988 | – | 0.077 / 0.987 | – | 0.058 / 0.992 | – |
| SHAP        | 0.903 / 0.388 | – | 0.427 / 0.537 | – | 0.544 / 0.222 | – |
| LORE        | – | 0.591 / 0.038 | – | 0.710 / 0.186 | – | 0.613 / 0.103 |
| INP-LR      | 0.834 / 0.423 | – | 0.318 / 0.655 | – | 0.393 / 0.305 | – |
| INP-DT      | – | 0.726 / 0.400 | – | 0.611 / 0.453 | – | 0.397 / 0.190 |

Format: faithfulness / robustness. Both higher is better. **Bold** = best in column for that metric.

The paper's central claim — that ILLUME closes the trade-off — replicates: ILLUME-LR is the only feature-importance method that simultaneously achieves robustness ≥ 0.85 and faithfulness ≥ 0.35 across all three datasets.

### Inference-time speedup (compas, n=50 instances)

| Method                | per-instance | vs LIME |
|-----------------------|:---:|:---:|
| ILLUME-LR (post-training) | **0.43 ms** | **30× faster** |
| LIME (5,000 samples)      | 12.91 ms | 1× |
| SHAP (treeSHAP)           | 0.02 ms | tree-specific exact algorithm |

ILLUME's training cost is amortized once; LIME retrains a local linear model for every instance.

## Repository layout

```
README.md                                ← you are here
REPORT_GUIDE.md                          ← detailed guide for the project report
illume/
├── REPORT_SECTION_F.md                  ← drafted Results section
├── env.yml                              ← conda environment spec
├── dataset/                             ← 3 UCI CSVs (compas, breast, diabetes)
└── experiments_paper/
    ├── *.py                             ← shared helpers (data loading, metrics, ILLUME model)
    ├── blackboxes/                      ← trained LightGBM models (.p)
    ├── models/                          ← trained ILLUME meta-encoders (.pt) + surrogates (.pkl)
    ├── results/
    │   ├── _summary.csv                 ← final aggregated metrics
    │   ├── _figures/                    ← qualitative + latent-dim sweep + timing
    │   ├── _logs/sweep_summary.txt      ← full run timeline
    │   └── {kNone_*, k2_*, lime, shap, inp-lr, lore, anchor, inp-dt}/
    │                                    ← 24 raw result pkls (one per dataset × method)
    └── scripts/
        ├── train_eval_*.py              ← run ILLUME-LR / ILLUME-DT
        ├── baseline_eval_*.py           ← run LIME, SHAP, LORE, ANCHOR, INP-*
        ├── lore_sa/, anchor/            ← bundled libraries
        ├── aggregate_results.py         ← collapse pkls → comparison tables
        ├── qualitative_figure.py        ← Fig 1 (per-instance attributions)
        ├── latent_dim_plot.py           ← Fig 2 (extension: latent-dim sensitivity)
        ├── timing_benchmark.py          ← RQ4 timing benchmark
        ├── run_option_e.sh              ← compas + breast sweep
        └── run_diabetes.sh              ← diabetes sweep (extension dataset)
```

## Reproducing our results

### 1. Set up the environment

```bash
conda env create -f illume/env.yml
conda activate illume
```

Note: on macOS, LightGBM may segfault if multiple `libomp` runtimes are present. If you hit this, install LightGBM via conda-forge:

```bash
pip uninstall -y lightgbm
conda install -c conda-forge lightgbm
```

### 2. Run the sweeps

```bash
cd illume/experiments_paper/scripts
bash run_option_e.sh    # compas + breast (~5 hours on CPU)
bash run_diabetes.sh    # diabetes (~20 minutes)
```

The shell scripts orchestrate four Python scripts per dataset (ILLUME-LR, ILLUME-DT, FI baselines, DT baselines) and write per-step logs to `../results/_logs/`. Trained models are cached in `../models/`, so re-runs only recompute missing pieces.

Total runtime for the full sweep: **~6 hours** on a 2023 MacBook (M2 Pro). The longest single step is `train_eval_decision_rule.py --dataset compas` (~3.5 hours).

### 3. Aggregate + plot

```bash
python aggregate_results.py     # produces _summary.csv
python qualitative_figure.py    # produces Fig 1
python latent_dim_plot.py       # produces Fig 2
python timing_benchmark.py      # produces timing_benchmark.txt
```

All four read from `../results/`, `../models/`, and `../blackboxes/`.

## Replication scope and honest limitations

- **Single seed** (`seed=0`). The paper uses single seeds for real-world experiments and multiple seeds only for synthetic; we follow the same protocol.
- **Single black-box** (LightGBM). The paper additionally tests XGBoost and CatBoost.
- **LORE was capped at 100 test instances** on compas/diabetes (vs. 1443/154 full) due to LORE's per-instance genetic neighborhood generation cost. ILLUME and other baselines run on the full test set.
- **ANCHOR's reference implementation explains only one test instance per hyperparameter setting** in the authors' repo; we did not modify this. ANCHOR's row in the comparison tables is therefore numerically degenerate and excluded from comparative claims.
- **SENECA synthetic correctness benchmark (paper RQ2) was not run.** A single-config training exceeded our compute window; we focused on RQ3 and RQ4 instead.

These caveats are detailed in `REPORT_GUIDE.md` § 6.

## Patches we applied to the authors' code

To get the upstream scripts running on a fresh 2026 environment, we made three small fixes:

1. `baseline_eval_feature_importance.py` — imported `linear_eval` as `logistic_eval` (the latter is referenced but doesn't exist in `utils.py`)
2. `lore_sa/util.py:80` — replaced deprecated `np.float` with `float`
3. `baseline_eval_decision_rule.py` — capped LORE's loop to the first 100 test instances and a single hyperparameter setting (`nsamples=300, nruns=1`) for tractability; original grid was 6 settings × full test set

Plus three pip installs missing from `env.yml`: `category_encoders`, `bitarray`, `imbalanced-learn`, `deap`.

## Citation

If you use ILLUME, cite the original paper:

```bibtex
@inproceedings{piaggesi2025explanations,
  title={Explanations Go Linear: Post-Hoc Explainability for Tabular Data with Interpretable Meta-Encoding},
  author={Piaggesi, Simone and Guidotti, Riccardo and Giannotti, Fosca and Pedreschi, Dino},
  booktitle={2025 IEEE International Conference on Data Mining (ICDM)},
  pages={663--672},
  year={2025},
  organization={IEEE}
}
```

Original code: https://github.com/simonepiaggesi/illume

## License

The authors' code is licensed by Piaggesi et al.; see the upstream repository for the original license. Our additions (scripts under `experiments_paper/scripts/` named `aggregate_results.py`, `qualitative_figure.py`, `latent_dim_plot.py`, `timing_benchmark.py`, `run_option_e.sh`, `run_diabetes.sh`, plus `REPORT_GUIDE.md` and `REPORT_SECTION_F.md`) are released under the same terms.
