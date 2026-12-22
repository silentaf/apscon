"""Accuracy cost of int8 per-row weight quantization (same scheme as the C/ESP32 export)."""
import json, numpy as np, torch, pickle
from sklearn.metrics import roc_auc_score
from common import PROC, RESULTS
from embed import load_model, embed_windows, cinc_embed
from probe import lr, fit_heads
import sys; RUN = sys.argv[1] if len(sys.argv) > 1 else "tiny"
m = load_model(RUN)
P = np.load(PROC / "ptbxl.npz"); y, f = P["y"], P["fold"]; tr, va, te = f <= 8, f == 9, f == 10
def evals(model):
    E, _ = embed_windows(model, P["X"], P["lm"], P["rpk"])
    ms, _ = fit_heads(E, y, tr, va)
    return float(np.mean([roc_auc_score(y[te, k], ms[k].predict_proba(E[te])[:, 1]) for k in range(5)])), E
a32, E32 = evals(m)
with torch.no_grad():
    for n, p in m.named_parameters():
        if n.startswith("dec"): continue
        w = p.data.reshape(p.shape[0], -1)
        if w.shape[1] > 1 and p.numel() > 256 and ("weight" in n) and "norm" not in n and "emb" not in n and "rr" not in n and "lead_att.2" not in n and "pool" not in n:
            s = w.abs().max(1, keepdim=True)[0] / 127 + 1e-12
            p.data.copy_((torch.round(w / s).clamp(-127, 127) * s).reshape(p.shape))
a8, E8 = evals(m)
cos = float(np.mean(np.sum(E32 * E8, 1) / np.linalg.norm(E32, axis=1) / np.linalg.norm(E8, axis=1)))
# int8 embedding (what is transmitted): quantize the 128-D vector itself
s = np.abs(E8).max(1, keepdims=True) / 127; E8q = np.round(E8 / s) * s
ms, _ = fit_heads(E8q, y, tr, va)
a8e = float(np.mean([roc_auc_score(y[te, k], ms[k].predict_proba(E8q[te])[:, 1]) for k in range(5)]))
r = dict(fp32_auc=a32, int8_weights_auc=a8, int8_weights_and_embedding_auc=a8e, embedding_cosine=cos)
json.dump(r, open(RESULTS / f"quant_{RUN}.json", "w"), indent=1); print(r)
