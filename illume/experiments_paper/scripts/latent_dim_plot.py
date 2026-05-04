"""Plot how ILLUME's faithfulness/robustness/surrogate accuracy vary with latent_dim,
across compas + breast (and diabetes if available).

Saves: ../results/_figures/latent_dim_sweep.png
"""
import os
import pickle
import glob
import numpy as np
import matplotlib.pyplot as plt

RESULTS = "../results"
OUT_DIR = os.path.join(RESULTS, "_figures")
os.makedirs(OUT_DIR, exist_ok=True)

LR_DIR = "kNone_rec0.0_kld1.0_so0.0_co1.0_st1.0"  # ILLUME-LR
DT_DIR = "k2_rec0.0_kld1.0_so1.0_co0.0_st1.0"     # ILLUME-DT

datasets_present = []
for ds in ["compas", "breast", "diabetes"]:
    p = os.path.join(RESULTS, LR_DIR, f"{ds}_lgbm_ILL-LR_lgbm_expl.0.pkl")
    if os.path.isfile(p):
        datasets_present.append(ds)

print(f"Found ILL-LR results for: {datasets_present}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ds in datasets_present:
    ill_lr = pickle.load(open(os.path.join(RESULTS, LR_DIR, f"{ds}_lgbm_ILL-LR_lgbm_expl.0.pkl"), "rb"))
    dims_lr = sorted(ill_lr.keys(), key=lambda k: k[0])
    faith_lr = [ill_lr[k]["faithfulness"] for k in dims_lr]
    robust_lr = [ill_lr[k]["robustness"] for k in dims_lr]
    x = [k[0] for k in dims_lr]
    axes[0].plot(x, faith_lr, "o-", label=f"{ds} (LR)", linewidth=2)
    axes[1].plot(x, robust_lr, "o-", label=f"{ds} (LR)", linewidth=2)

    dt_path = os.path.join(RESULTS, DT_DIR, f"{ds}_lgbm_ILL-DT_lgbm_expl.0.pkl")
    if os.path.isfile(dt_path):
        ill_dt = pickle.load(open(dt_path, "rb"))
        dims_dt = sorted(ill_dt.keys(), key=lambda k: k[0])
        faith_dt = [ill_dt[k]["faithfulness"] for k in dims_dt]
        robust_dt = [ill_dt[k]["robustness"] for k in dims_dt]
        xd = [k[0] for k in dims_dt]
        axes[0].plot(xd, faith_dt, "s--", label=f"{ds} (DT)", linewidth=2, alpha=0.7)
        axes[1].plot(xd, robust_dt, "s--", label=f"{ds} (DT)", linewidth=2, alpha=0.7)

for ax, title, ylabel in zip(axes, ["Faithfulness", "Robustness"], ["faithfulness ↑", "robustness ↑"]):
    ax.set_title(title, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("ILLUME latent dim")
    ax.set_ylabel(ylabel)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.set_xticklabels([2, 4, 8, 16, 32])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle("ILLUME explanation quality vs. latent dimension", fontweight="bold", y=1.01)
fig.tight_layout()
out_path = os.path.join(OUT_DIR, "latent_dim_sweep.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")

# Also print a summary table
print("\nLatent-dim sweep summary:")
print(f"{'dataset':<10} {'method':<8} {'dim':<5} {'faith':<8} {'robust':<8}")
for ds in datasets_present:
    for label, dirname, suffix in [("LR", LR_DIR, "ILL-LR"), ("DT", DT_DIR, "ILL-DT")]:
        path = os.path.join(RESULTS, dirname, f"{ds}_lgbm_{suffix}_lgbm_expl.0.pkl")
        if not os.path.isfile(path): continue
        d = pickle.load(open(path, "rb"))
        for k in sorted(d.keys(), key=lambda x: x[0]):
            print(f"{ds:<10} {label:<8} {k[0]:<5} {d[k]['faithfulness']:<8.3f} {d[k]['robustness']:<8.3f}")
