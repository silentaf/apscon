"""The learned ECG vocabulary: k-means over frozen beat embeddings of unseen MIT-BIH Holter data."""
import json, pickle, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score
from common import RUNS, PROC, RESULTS, FIGS, ROOT
from tokenizer import match, PRE, POST

tag = sys.argv[1] if len(sys.argv) > 1 else "tiny"; K = 64
emb = pickle.load(open(RUNS / f"emb_{tag}.pkl", "rb"))["mitdb"]
recs = {r["rec"]: r for r in pickle.load(open(PROC / "mitdb.pkl", "rb"))}
E, Y, W = [], [], []
for r in emb:
    raw = recs[r["rec"]]; x = raw["x"][0].astype(np.float32)
    for e, y, t in zip(r["emb"], r["label"], r["t"]):
        if PRE <= t < len(x) - POST:
            E.append(e); Y.append(y); W.append(x[t - PRE:t + POST])
E, Y, W = np.array(E), np.array(Y), np.array(W)
km = MiniBatchKMeans(K, random_state=0, batch_size=4096, n_init=3).fit(E); c = km.labels_
nmi = normalized_mutual_info_score(Y, c)
pur = sum(np.unique(Y[c == k], return_counts=True)[1].max() for k in range(K) if (c == k).any()) / len(Y)
# purity of minority classes: fraction of V / S beats that fall in clusters dominated by their class
dom = {k: (lambda u: u[0][np.argmax(u[1])])(np.unique(Y[c == k], return_counts=True)) for k in range(K) if (c == k).any()}
cap = {cl: float(np.mean([dom[k] == cl for k in c[Y == cl]])) for cl in ["N", "S", "V", "F"]}
res = dict(K=K, beats=int(len(Y)), nmi=float(nmi), purity=float(pur), minority_capture=cap)
json.dump(res, open(RESULTS / f"vocab_{tag}.json", "w"), indent=1); print(res)

# figure: 12 tokens = 8 most frequent + 4 most V/S-dominated
cnt = np.bincount(c, minlength=K); order = list(np.argsort(-cnt)[:8])
frac_ab = np.array([np.mean(Y[c == k] != "N") if cnt[k] > 50 else 0 for k in range(K)])
order += [k for k in np.argsort(-frac_ab) if k not in order][:4]
fig, ax = plt.subplots(2, 6, figsize=(7.0, 2.0), sharey=True)
t = (np.arange(-PRE, POST)) * 10
for a, k in zip(ax.ravel(), order):
    w = W[c == k]; mu = np.median(w, 0); lo, hi = np.percentile(w, [25, 75], 0)
    u, n = np.unique(Y[c == k], return_counts=True); lab = u[np.argmax(n)]
    col = {"N": "#2563eb", "V": "#dc2626", "S": "#d97706", "F": "#7c3aed", "Q": "#6b7280"}[lab]
    a.fill_between(t, lo, hi, color=col, alpha=0.18, lw=0); a.plot(t, mu, color=col, lw=1.1)
    a.set_title(f"#{k}  {'paced' if lab == 'Q' else lab} {n.max() / n.sum():.0%}  (n={len(w)})", fontsize=5.6)
    a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
fig.suptitle(f"Learned ECG vocabulary on unseen Holter data (K={K}, NMI={nmi:.2f}): median beat per token, colour = dominant AAMI class",
             fontsize=6.4, y=1.02)
fig.savefig(FIGS / "vocab.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(FIGS / "vocab.png", dpi=250, bbox_inches="tight")
import shutil; shutil.copy(FIGS / "vocab.pdf", ROOT / "paper" / "figs" / "vocab.pdf")
