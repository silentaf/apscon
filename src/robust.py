"""Robustness of frozen embeddings on PTB-XL test fold (fold 10):
real NSTDB noise at decreasing SNR (R-peaks re-detected on the noisy signal), lead subsets,
gain drift. Compares PulseLex(frozen)+linear head vs the supervised-from-scratch model."""
import argparse, json, numpy as np, torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from common import PROC, RUNS, RESULTS
from model import PulseLex
from tokenizer import detect_rpeaks
from embed import embed_windows
from probe import lr, fit_heads

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--sup", default=None)
a = ap.parse_args(); dev = "cuda"
P = np.load(PROC / "ptbxl.npz"); f = P["fold"]; y = P["y"]
tr = np.where(f <= 8)[0]; va = np.where(f == 9)[0]; te = np.where(f == 10)[0]
nz = np.load(PROC / "nstdb.npz"); rng = np.random.default_rng(0)
ck = torch.load(RUNS / a.run / "ckpt.pt", map_location=dev, weights_only=False)
m = PulseLex(ck["size"], ck.get("args", {}).get("lead_heads", 1)).to(dev); m.load_state_dict(ck["model"]); m.eval()
sup = None
if a.sup:
    s = torch.load(RUNS / a.sup / "ckpt.pt", map_location=dev, weights_only=False)
    sup = PulseLex(s["size"], s.get("args", {}).get("lead_heads", 1)).to(dev); sup.load_state_dict(s["model"]); sup.eval()
    sh = torch.nn.Linear(128, 5).to(dev); sh.load_state_dict(s["head"])


def pad(p):
    o = np.full(32, -1, np.int64); p = p[:32]; o[:len(p)] = p; return o


def add_noise(X, snr):
    Xn = X.astype(np.float32).copy()
    for i in range(len(Xn)):
        for k in ("em", "ma"):
            src = nz[k]; st = rng.integers(0, src.shape[1] - 1000, 12); ch = rng.integers(0, 2, 12)
            n = np.stack([src[c, s:s + 1000] for c, s in zip(ch, st)])
            ps = (Xn[i] ** 2).mean(-1, keepdims=True) + 1e-6; pn = (n ** 2).mean(-1, keepdims=True) + 1e-8
            Xn[i] += n * np.sqrt(ps / pn / 10 ** (snr / 10) / 2)
    return Xn


def rdetect(X, LM):
    return np.stack(Parallel(n_jobs=22, batch_size=64)(delayed(lambda x, l: pad(detect_rpeaks(x, l)))(x, l) for x, l in zip(X, LM)))


def heads(E):
    H, C = fit_heads(E, y, tr, va); print('head C', C, flush=True); return H


def auc_lin(H, E):
    return float(np.mean([roc_auc_score(y[te, k], h.predict_proba(E)[:, 1]) for k, h in enumerate(H)]))


@torch.no_grad()
def auc_sup(X, LM, R):
    out = []
    for i in range(0, len(X), 1024):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, r, _ = sup(torch.tensor(X[i:i + 1024], device=dev).float(), torch.tensor(LM[i:i + 1024], device=dev),
                          torch.tensor(R[i:i + 1024], device=dev))
        out.append(torch.sigmoid(sh(r.float())).cpu().numpy())
    p = np.concatenate(out); return float(np.mean([roc_auc_score(y[te, k], p[:, k]) for k in range(5)]))


res = {"noise": {}, "leads": {}, "gain": {}}
E_all, _ = embed_windows(m, P["X"], P["lm"], P["rpk"]); H = heads(E_all)
Xte, LMte, Rte = P["X"][te], P["lm"][te], P["rpk"][te].astype(np.int64)
E_clean = E_all[te]
for snr in [None, 24, 18, 12, 6, 0]:
    if snr is None:
        Xn, Rn = Xte.astype(np.float32), Rte
    else:
        Xn = add_noise(Xte, snr); Rn = rdetect(Xn, LMte)
    En, _ = embed_windows(m, Xn, LMte, Rn)
    cos = float(np.mean(np.sum(En * E_clean, 1) / (np.linalg.norm(En, axis=1) * np.linalg.norm(E_clean, axis=1))))
    r = dict(pulselex=auc_lin(H, En), cosine_to_clean=cos)
    if sup is not None:
        r["supervised"] = auc_sup(Xn, LMte, Rn)
    res["noise"]["clean" if snr is None else str(snr)] = r; print("snr", snr, r, flush=True)

subsets = {"12": list(range(12)), "6_limb": [0, 1, 2, 3, 4, 5], "3_I_II_V2": [0, 1, 7], "1_I": [0], "1_II": [1]}
for nm, ls in subsets.items():
    lm = np.zeros_like(P["lm"]); lm[:, ls] = P["lm"][:, ls]
    Es, _ = embed_windows(m, P["X"], lm, P["rpk"])
    r = dict(pulselex_same_head=auc_lin(H, Es[te]), pulselex_refit_head=auc_lin(heads(Es), Es[te]))
    if sup is not None:
        r["supervised"] = auc_sup(Xte, lm[te], Rte)
    res["leads"][nm] = r; print("leads", nm, r, flush=True)

for g in [0.7, 0.85, 1.15, 1.3]:
    Eg, _ = embed_windows(m, Xte.astype(np.float32) * g, LMte, Rte)
    r = dict(pulselex=auc_lin(H, Eg))
    if sup is not None:
        r["supervised"] = auc_sup(Xte.astype(np.float32) * g, LMte, Rte)
    res["gain"][str(g)] = r; print("gain", g, r, flush=True)
json.dump(res, open(RESULTS / f"robust_{a.run}.json", "w"), indent=1)
