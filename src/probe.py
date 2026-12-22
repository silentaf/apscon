"""Lightweight task heads on frozen embeddings (logistic regression / tiny MLP), all CPU cores."""
import argparse, json, pickle, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.covariance import LedoitWolf
from joblib import Parallel, delayed
from common import PROC, RUNS, RESULTS

DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()


def lr(C=1.0, bal=False):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000,
                         class_weight="balanced" if bal else None))


def fit_heads(E, y, tr, va, Cs=(0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0)):
    """Logistic-regression heads, C chosen on the validation fold (PTB-XL fold 9). Used by every PTB-XL eval."""
    best = None
    for C in Cs:
        ms = [lr(C).fit(E[tr], y[tr, k]) for k in range(y.shape[1])]
        auc = np.mean([roc_auc_score(y[va, k], m.predict_proba(E[va])[:, 1]) for k, m in enumerate(ms)])
        if best is None or auc > best[0]:
            best = (auc, ms, C)
    return best[1], best[2]


def ptbxl_probe(E, frac=1.0, seed=0):
    P = np.load(PROC / "ptbxl.npz"); y, f = P["y"], P["fold"]
    tr = np.where(f <= 8)[0]; va = f == 9; te = f == 10
    rng = np.random.default_rng(seed)
    if frac < 1:
        tr = rng.choice(tr, max(50, int(frac * len(tr))), replace=False)
    ms, C = fit_heads(E, y, tr, va)
    best = (None, ms)
    aucs = [roc_auc_score(y[te, k], m.predict_proba(E[te])[:, 1]) for k, m in enumerate(best[1])]
    return dict(macro_auc=float(np.mean(aucs)), per_class=dict(zip(P["classes"].tolist(), map(float, aucs))),
                n_train=int(len(tr)), C=C)


def beats(recs, names, classes):
    E = np.concatenate([r["emb"] for r in recs if r["rec"] in names])
    y = np.concatenate([r["label"] for r in recs if r["rec"] in names])
    k = np.isin(y, classes); return E[k], y[k]


def beat_report(y, p, classes):
    cm = confusion_matrix(y, p, labels=classes)
    se = cm.diagonal() / cm.sum(1).clip(1); ppv = cm.diagonal() / cm.sum(0).clip(1)
    return dict(acc=float((y == p).mean()), macro_f1=float(f1_score(y, p, labels=classes, average="macro")),
                Se=dict(zip(classes, se.round(4).tolist())), PPV=dict(zip(classes, ppv.round(4).tolist())),
                cm=cm.tolist())


def mitbih_probe(emb):
    cls = ["N", "S", "V", "F"]
    Xtr, ytr = beats(emb["mitdb"], DS1, cls); Xte, yte = beats(emb["mitdb"], DS2, cls)
    out = {}
    m = lr(0.1, bal=True).fit(Xtr, ytr); out["linear"] = beat_report(yte, m.predict(Xte), cls)
    # cross-database (N/S/V): train on all MIT-BIH, test on INCART and SVDB
    c3 = ["N", "S", "V"]
    Xa, ya = beats(emb["mitdb"], DS1 + DS2, c3)
    m3 = lr(0.1, bal=True).fit(Xa, ya)
    for db in ["incart", "svdb"]:
        names = [r["rec"] for r in emb[db]]
        Xd, yd = beats(emb[db], names, c3); out[f"cross_{db}"] = beat_report(yd, m3.predict(Xd), c3)
    out["coverage"] = float(np.mean([r["covered"] for r in emb["mitdb"]]))
    return out


def anomaly(emb, minutes=5):
    """Patient-specific: Gaussian on the first 5 min of beats (no labels), score the rest."""
    per, allS, allY = {}, [], []
    for r in emb["mitdb"]:
        if r["rec"] not in DS2:
            continue
        ref = r["t"] < minutes * 60 * 100
        lw = LedoitWolf().fit(r["emb"][ref])
        s = lw.mahalanobis(r["emb"][~ref]); y = (r["label"][~ref] != "N").astype(int)
        if 0 < y.sum() < len(y):
            per[r["rec"]] = float(roc_auc_score(y, s))
        allS.append((s - np.median(s)) / (np.std(s) + 1e-6)); allY.append(y)
    return dict(pooled_auc=float(roc_auc_score(np.concatenate(allY), np.concatenate(allS))),
                mean_record_auc=float(np.mean(list(per.values()))), per_record=per)


def cinc_probe(E):
    d = pickle.load(open(PROC / "cinc2017.pkl", "rb")); y = np.array(d["label"])
    skf = StratifiedKFold(5, shuffle=True, random_state=0); preds = np.empty(len(y), dtype=object)
    for tr, te in skf.split(E, y):
        m = make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1e-3, max_iter=500, early_stopping=True,
                                                          random_state=0)).fit(E[tr], y[tr])
        preds[te] = m.predict(E[te])
    f1 = f1_score(y, preds, labels=["N", "A", "O"], average=None)
    return dict(F1_NAO=float(f1.mean()), F1=dict(zip("NAO", f1.round(4).tolist())))


def main(tag):
    emb = pickle.load(open(RUNS / f"emb_{tag}.pkl", "rb"))
    jobs = {"ptbxl": lambda: ptbxl_probe(emb["ptbxl"]),
            "ptbxl_frac": lambda: {f: [ptbxl_probe(emb["ptbxl"], f, s)["macro_auc"] for s in range(3)]
                                   for f in [0.01, 0.1]},
            "mitbih": lambda: mitbih_probe(emb), "anomaly": lambda: anomaly(emb),
            "cinc2017": lambda: cinc_probe(emb["cinc2017"])}
    vals = Parallel(n_jobs=len(jobs))(delayed(f)() for f in jobs.values())
    res = dict(zip(jobs, vals))
    json.dump(res, open(RESULTS / f"probe_{tag}.json", "w"), indent=1)
    s = dict(ptbxl=res["ptbxl"]["macro_auc"], frac=res["ptbxl_frac"], mit_f1=res["mitbih"]["linear"]["macro_f1"],
             mit_Se=res["mitbih"]["linear"]["Se"], incart_f1=res["mitbih"]["cross_incart"]["macro_f1"],
             svdb_f1=res["mitbih"]["cross_svdb"]["macro_f1"], anomaly=res["anomaly"]["pooled_auc"],
             anomaly_rec=res["anomaly"]["mean_record_auc"], cinc=res["cinc2017"]["F1_NAO"])
    print(tag, json.dumps(s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); main(ap.parse_args().tag)
