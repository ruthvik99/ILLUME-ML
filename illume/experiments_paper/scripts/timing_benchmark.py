"""Timing benchmark: per-instance explanation time for ILLUME vs LIME vs SHAP
on compas/lgbm. The paper's RQ4 claims ILLUME is orders of magnitude faster.

Saves: ../results/_figures/timing_benchmark.txt
"""
import os
import time
import pickle
import warnings
warnings.filterwarnings("ignore")
import sys; sys.path.append("..")

import numpy as np
import data_utils
import models

DATASET = "compas"
BB = "lgbm"
N_TEST = 50  # number of test instances to time
LATENT_DIM = 4
RESULTS = "../results"

print(f"Loading {DATASET} dataset...")
ddict = data_utils.get_tabular_dataset(DATASET, path="../../dataset/", random_state=0)
X_train = ddict["X_train"]; X_test = ddict["X_test"]
y_train = ddict["y_train"]; y_test = ddict["y_test"]
features_map = ddict["features_map"]
idx_num_cat = [list(d.values()) for i, d in features_map.items()]

# Load black-box
clf = pickle.load(open(f"../blackboxes/{DATASET}_lgbm.0.p", "rb"))
y_train_pred = clf.predict_proba(X_train)
y_test_pred  = clf.predict_proba(X_test)
y_train_bb   = np.argmax(y_train_pred, axis=1)
y_test_bb    = np.argmax(y_test_pred, axis=1)
print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")

X_test_subset = X_test[:N_TEST]

# === ILLUME ===
print(f"\nLoading pre-trained ILLUME (latent_dim={LATENT_DIM})...")
illume = models.ILLUME(latent_dim=LATENT_DIM, max_epochs=1000, early_stopping=30,
                       learning_rate=0.001, batch_size=1024)
model_path = f"../models/kNone_rec0.0_kld1.0_so0.0_co1.0_st1.0/{DATASET}_{BB}_ILL_{LATENT_DIM}.0.pt"
illume.load((X_train, X_test), (y_train_pred, y_test_pred), idx_num_cat, model_path)
illume.explain_linear(class_label=1, num_k=None)

print(f"Timing ILLUME on {N_TEST} instances...")
t0 = time.time()
illume.get_feature_importance(X_test_subset, y_test_bb[:N_TEST], class_label=1, num_k=None)
illume_total = time.time() - t0
illume_per = illume_total / N_TEST
print(f"  total = {illume_total:.3f}s,  per-instance = {illume_per*1000:.2f} ms")

# === LIME ===
print(f"\nTiming LIME on {N_TEST} instances...")
from lime.lime_tabular import LimeTabularExplainer
lime_expl = LimeTabularExplainer(X_train, feature_names=ddict["feature_names"],
                                 class_names=["0", "1"], discretize_continuous=False)
t0 = time.time()
for x in X_test_subset:
    lime_expl.explain_instance(x, clf.predict_proba, num_features=X_train.shape[1],
                               num_samples=5000)
lime_total = time.time() - t0
lime_per = lime_total / N_TEST
print(f"  total = {lime_total:.3f}s,  per-instance = {lime_per*1000:.2f} ms")

# === SHAP ===
print(f"\nTiming SHAP (treeSHAP) on {N_TEST} instances...")
import shap
explainer = shap.TreeExplainer(clf)
t0 = time.time()
explainer.shap_values(X_test_subset)
shap_total = time.time() - t0
shap_per = shap_total / N_TEST
print(f"  total = {shap_total:.3f}s,  per-instance = {shap_per*1000:.2f} ms")

# === Output ===
out_dir = os.path.join(RESULTS, "_figures")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "timing_benchmark.txt")
with open(out_path, "w") as f:
    f.write(f"Per-instance explanation time on {DATASET}/{BB} (n={N_TEST})\n")
    f.write(f"{'method':<12} {'per-instance (ms)':<20} {'speedup vs LIME':<18}\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'ILLUME-LR':<12} {illume_per*1000:<20.2f} {lime_per/illume_per:<18.1f}x\n")
    f.write(f"{'LIME':<12} {lime_per*1000:<20.2f} {1.0:<18.1f}x\n")
    f.write(f"{'SHAP':<12} {shap_per*1000:<20.2f} {lime_per/shap_per:<18.1f}x\n")
print(f"\nSaved: {out_path}")

print("\n=== Summary ===")
print(f"ILLUME-LR : {illume_per*1000:7.2f} ms / instance")
print(f"LIME      : {lime_per*1000:7.2f} ms / instance  ({lime_per/illume_per:.1f}x slower)")
print(f"SHAP      : {shap_per*1000:7.2f} ms / instance  ({shap_per/illume_per:.1f}x vs ILLUME)")
