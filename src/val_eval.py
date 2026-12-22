"""Validation-only model selection. Never touches a test set.

PTB-XL: heads trained on folds 1-7, C chosen on fold 8, AUROC reported on fold 9 (fold 10 = test, untouched).
MIT-BIH: 5-fold patient-grouped cross-validation inside DS1 (DS2 = test, untouched), macro-F1 over N/S/V/F.
Usage: python3 val_eval.py RUN            -> evaluates every runs/RUN/ckpt_ep*.pt (and ckpt.pt)
       python3 val_eval.py RUN --ckpt X   -> one checkpoint file
"""
import argparse, json, pickle, glob, numpy as np, torch
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import GroupKFold
from common import PROC, RUNS
from model import PulseLex
from embed import embed_windows, holter_beats, dev
from probe import lr, DS1

P = np.load(PROC / "ptbxl.npz"); Y, F = P["y"], P["fold"]
TR, VA, TE = np.where(F <= 7)[0], np.where(F == 8)[0], np.where(F == 9)[0]
SUB = np.where(F <= 9)[0]                                   # fold 10 is never embedded here
MIT = [r for r in pickle.load(open(PROC / "mitdb.pkl", "rb")) if r["rec"] in DS1]


def load(path):
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = PulseLex(ck["size"], ck.get("args", {}).get("lead_heads", 1)).to(dev)
    m.load_state_dict(ck["model"]); m.eval(); return m, ck.get("ep", -1)


def ptb_val(E):
    best = None
    for C in (0.1, 1.0, 10.0, 100.0):
        ms = [lr(C).fit(E[TR], Y[TR, k]) for k in range(5)]
        v = np.mean([roc_auc_score(Y[VA, k], m.predict_proba(E[VA])[:, 1]) for k, m in enumerate(ms)])
        if best is None or v > best[0]:
            best = (v, ms)
    return float(np.mean([roc_auc_score(Y[TE, k], m.predict_proba(E[TE])[:, 1]) for k, m in enumerate(best[1])]))


def mit_val(recs):
    cls = ["N", "S", "V", "F"]
    X, y, g = [], [], []
    for r in recs:
        k = np.isin(r["label"], cls); X.append(r["emb"][k]); y.append(r["label"][k]); g += [r["rec"]] * int(k.sum())
    X, y, g = np.concatenate(X), np.concatenate(y), np.array(g)
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(5).split(X, y, g):
        pred[te] = lr(0.1, bal=True).fit(X[tr], y[tr]).predict(X[te])
    return float(f1_score(y, pred, labels=cls, average="macro"))


def evaluate(path):
    m, ep = load(path)
    E = np.zeros((len(Y), 128), np.float32)
    E[SUB], _ = embed_windows(m, P["X"][SUB], P["lm"][SUB], P["rpk"][SUB], bs=256)
    r = dict(ep=ep + 1, ptb_val=ptb_val(E), mit_val=mit_val(holter_beats(m, MIT)))
    r["score"] = r["ptb_val"] + r["mit_val"]; return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    paths = [a.ckpt] if a.ckpt else sorted(glob.glob(str(RUNS / a.run / "ckpt_ep*.pt")))
    out = RUNS / a.run / "val.json"
    res = json.load(open(out)) if out.exists() else {}
    for p in paths:
        key = p.split("/")[-1]
        if key in res:
            continue
        res[key] = evaluate(p); print(key, res[key], flush=True)
        json.dump(res, open(out, "w"), indent=1)
    best = max(res.items(), key=lambda kv: kv[1]["score"]) if res else None
    print("best", best)
