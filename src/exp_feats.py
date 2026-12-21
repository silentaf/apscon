"""Quick check: which frozen features give the best linear probes (no retraining of the encoder)."""
import numpy as np, torch, pickle, sys
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed
from common import PROC
from embed import load_model, embed_windows
from probe import lr
m = load_model(sys.argv[1] if len(sys.argv) > 1 else "tiny")
P = np.load(PROC / "ptbxl.npz"); y, f = P["y"], P["fold"]
rec, H = embed_windows(m, P["X"], P["lm"], P["rpk"])
v = (P["rpk"] >= 0)[..., None]
hmean = (H * v).sum(1) / v.sum(1).clip(1); hmax = np.where(v, H, -1e9).max(1)
feats = {"rec": rec, "hmean": hmean, "rec+hmean": np.hstack([rec, hmean]), "rec+hmean+hmax": np.hstack([rec, hmean, hmax])}
tr, va, te = f <= 8, f == 9, f == 10
def run(name, E, C):
    ms = [lr(C).fit(E[tr], y[tr, k]) for k in range(5)]
    return name, C, np.mean([roc_auc_score(y[va, k], ms[k].predict_proba(E[va])[:, 1]) for k in range(5)]), np.mean([roc_auc_score(y[te, k], ms[k].predict_proba(E[te])[:, 1]) for k in range(5)])
out = Parallel(n_jobs=16)(delayed(run)(n, E, C) for n, E in feats.items() for C in [0.003, 0.03, 0.3, 3])
for o in out: print("%-16s C=%-6g val %.4f test %.4f" % o)
