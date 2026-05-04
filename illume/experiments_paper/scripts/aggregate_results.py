"""Aggregate result pkls into comparison tables for the report.

Run from experiments_paper/scripts/:
    /opt/anaconda3/envs/illume/bin/python aggregate_results.py
"""
import pickle
import os
import glob
import pandas as pd

RESULTS = "../results"

# Map directory name → (method label, explanation type)
METHOD_DIRS = {
    "kNone_rec0.0_kld1.0_so0.0_co1.0_st1.0": ("ILLUME-LR", "FI"),
    "k2_rec0.0_kld1.0_so1.0_co0.0_st1.0":    ("ILLUME-DT", "DT"),
    "lime":   ("LIME",   "FI"),
    "shap":   ("SHAP",   "FI"),
    "inp-lr": ("INP-LR", "FI"),
    "lore":   ("LORE",   "DT"),
    "anchor": ("ANCHOR", "DT"),
    "inp-dt": ("INP-DT", "DT"),
}

def best_metric(d, key):
    """Take max over hyperparameter settings."""
    vals = [d[k][key] for k in d if key in d[k]]
    return max(vals) if vals else float("nan")

def best_setting(d, key):
    settings = [(k, d[k][key]) for k in d if key in d[k]]
    if not settings: return None
    return max(settings, key=lambda x: x[1])[0]

rows = []
for sub in os.listdir(RESULTS):
    full = os.path.join(RESULTS, sub)
    if not os.path.isdir(full) or sub == "_logs":
        continue
    if sub not in METHOD_DIRS:
        continue
    method, expl_type = METHOD_DIRS[sub]
    for pkl in glob.glob(os.path.join(full, "*.pkl")):
        fname = os.path.basename(pkl)
        # parse: <dataset>_<bb>_<METHOD-TAG>_..._expl.<seed>.pkl
        parts = fname.split("_")
        dataset = parts[0]
        bb = parts[1]
        try:
            d = pickle.load(open(pkl, "rb"))
        except Exception as e:
            print(f"skip {fname}: {e}")
            continue
        rows.append({
            "dataset": dataset,
            "bb": bb,
            "method": method,
            "type": expl_type,
            "faithfulness": best_metric(d, "faithfulness"),
            "robustness":   best_metric(d, "robustness"),
            "best_setting": str(best_setting(d, "faithfulness")),
        })

df = pd.DataFrame(rows).sort_values(["dataset", "type", "method"]).reset_index(drop=True)
print(df.to_string(index=False))
print()

# Pivoted per metric
print("=== FAITHFULNESS (higher is better) ===")
print(df.pivot_table(index="method", columns=["dataset","type"], values="faithfulness").round(3).to_string())
print()
print("=== ROBUSTNESS (higher is better) ===")
print(df.pivot_table(index="method", columns=["dataset","type"], values="robustness").round(3).to_string())

# Save CSV for the report
out_csv = os.path.join(RESULTS, "_summary.csv")
df.to_csv(out_csv, index=False)
print(f"\nSaved: {out_csv}")
