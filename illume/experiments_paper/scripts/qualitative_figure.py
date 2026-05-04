"""Qualitative figure: side-by-side feature importance for ILLUME, LIME, SHAP
on a single compas test instance — Fig. A2-style.

Saves: ../results/_figures/qualitative_compas.png
"""
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

RESULTS = "../results"
OUT_DIR = os.path.join(RESULTS, "_figures")
os.makedirs(OUT_DIR, exist_ok=True)

DATASET = "compas"
BB = "lgbm"

# Load the pre-computed explanations
ill = pickle.load(open(f"{RESULTS}/kNone_rec0.0_kld1.0_so0.0_co1.0_st1.0/{DATASET}_{BB}_ILL-LR_{BB}_expl.0.pkl", "rb"))
lime = pickle.load(open(f"{RESULTS}/lime/{DATASET}_{BB}_LIME_expl.0.pkl", "rb"))
shap_d = pickle.load(open(f"{RESULTS}/shap/{DATASET}_{BB}_SHAP_expl.0.pkl", "rb"))

# Pick best-faithfulness setting per method
ill_key = max(ill, key=lambda k: ill[k]["faithfulness"])
lime_key = max(lime, key=lambda k: lime[k]["faithfulness"])
shap_key = list(shap_d.keys())[0]

print(f"ILLUME-LR: latent_dim={ill_key} (faith={ill[ill_key]['faithfulness']:.3f})")
print(f"LIME: nbr_size={lime_key}     (faith={lime[lime_key]['faithfulness']:.3f})")
print(f"SHAP:                         (faith={shap_d[shap_key]['faithfulness']:.3f})")

# Per-instance explanations: 'expl' is a list of length n_test_instances
# Each entry is either an array of feature importances or None
ill_expls  = ill[ill_key]["expl"]
lime_expls = lime[lime_key]["expl"]
shap_expls = shap_d[shap_key]["expl"]

# Pick an instance where all 3 methods produced a valid explanation
def is_valid(ex):
    if ex is None: return False
    arr = np.asarray(ex, dtype=object)
    if np.any(arr == None): return False
    return True

n = len(ill_expls)
print(f"n_test = {n}")
candidates = [i for i in range(n)
              if is_valid(ill_expls[i])
              and is_valid(lime_expls[i] if i < len(lime_expls) else None)
              and i < len(shap_expls)]
print(f"valid candidates: {len(candidates)}")
inst_idx = candidates[0]
print(f"Picked instance idx = {inst_idx}")

# Load the dataset to get feature names
import sys; sys.path.append("..")
import data_utils
ddict = data_utils.get_tabular_dataset(DATASET, path="../../dataset/", random_state=0)
feature_names = ddict["feature_names"]

# Convert each explanation to a feature -> importance dict
def to_array(ex):
    arr = np.asarray(ex, dtype=float)
    return arr

ill_imp  = to_array(ill_expls[inst_idx])
lime_imp = to_array(lime_expls[inst_idx])
shap_imp = to_array(shap_expls[inst_idx])

# Sort features by absolute average importance across methods, take top-K
K = min(15, len(feature_names))
avg_abs = np.mean(np.abs(np.stack([ill_imp, lime_imp, shap_imp])), axis=0)
top_idx = np.argsort(avg_abs)[::-1][:K]
top_idx = top_idx[::-1]  # for nicer plot ordering (least to most important from bottom)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(13, 6), sharey=True)
methods = [("ILLUME-LR", ill_imp, "tab:blue"),
           ("LIME",      lime_imp, "tab:orange"),
           ("SHAP",      shap_imp, "tab:green")]

for ax, (name, imp, color) in zip(axes, methods):
    vals = imp[top_idx]
    colors = ["tab:red" if v > 0 else "tab:blue" for v in vals]
    ax.barh(range(K), vals, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_yticks(range(K))
    ax.set_yticklabels([feature_names[i] for i in top_idx], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.set_xlabel("importance")
    ax.grid(axis="x", alpha=0.3)

fig.suptitle(f"Feature importance for compas test instance #{inst_idx} (LightGBM black-box)",
             fontsize=12, y=1.02)
fig.tight_layout()
out_path = os.path.join(OUT_DIR, "qualitative_compas.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
