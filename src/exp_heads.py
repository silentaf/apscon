import numpy as np, pickle
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
from common import PROC, RUNS
from probe import lr, beats, beat_report, DS1, DS2
emb = pickle.load(open(RUNS / "emb_tiny.pkl", "rb"))
P = np.load(PROC / "ptbxl.npz"); y, f = P["y"], P["fold"]; E = emb["ptbxl"]
tr, va, te = f <= 8, f == 9, f == 10
def mlp(h, a):
    m = make_pipeline(StandardScaler(), MLPClassifier((h,), alpha=a, max_iter=400, early_stopping=True, random_state=0)).fit(E[tr], y[tr])
    p = m.predict_proba(E[te]); pv = m.predict_proba(E[va])
    return h, a, np.mean([roc_auc_score(y[va, k], pv[:, k]) for k in range(5)]), np.mean([roc_auc_score(y[te, k], p[:, k]) for k in range(5)])
for o in Parallel(n_jobs=8)(delayed(mlp)(h, a) for h in [32, 64] for a in [1e-3, 1e-2, 1e-1, 1.0]):
    print("MLP h=%d a=%g val %.4f test %.4f" % o)
# MIT-BIH: add patient-normalised RR features from the tokenizer
recs = {r["rec"]: r for r in pickle.load(open(PROC / "mitdb.pkl", "rb"))}
def rrfeat(r):
    raw = recs[r["rec"]]; rp = raw["rpk"]; idx = np.searchsorted(rp, r["t"])
    pre = np.diff(rp, prepend=rp[0] - 80)[idx].astype(float); post = np.diff(rp, append=rp[-1] + 80)[np.minimum(idx, len(rp) - 1)].astype(float)
    loc = np.convolve(np.diff(rp, prepend=rp[0] - 80), np.ones(10) / 10, "same")[idx]
    avg = np.median(np.diff(rp))
    return np.stack([pre / avg, post / avg, pre / loc, post / pre, pre / 100, post / 100], 1)
cls = ["N", "S", "V", "F"]
def bset(names, rr):
    Es, Ys = [], []
    for r in emb["mitdb"]:
        if r["rec"] in names:
            e = np.hstack([r["emb"], rrfeat(r)]) if rr else r["emb"]; Es.append(e); Ys.append(r["label"])
    E_, Y_ = np.concatenate(Es), np.concatenate(Ys); k = np.isin(Y_, cls); return E_[k], Y_[k]
for rr in [False, True]:
    Xtr, ytr = bset(DS1, rr); Xte, yte = bset(DS2, rr)
    for C in [0.01, 0.1, 1]:
        m = lr(C, bal=True).fit(Xtr, ytr); rep = beat_report(yte, m.predict(Xte), cls)
        print("MIT rr=%s C=%g macroF1 %.3f Se %s PPV %s" % (rr, C, rep["macro_f1"], rep["Se"], rep["PPV"]))
