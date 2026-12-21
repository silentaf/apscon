"""Validate the R-peak tokenizer against MIT-BIH reference beat annotations."""
import json, numpy as np, wfdb
from joblib import Parallel, delayed
from common import RAW, RESULTS, to_canonical, FS
from tokenizer import detect_rpeaks, match
D = RAW / "mitdb/mit-bih-arrhythmia-database-1.0.0"
BEATS = set("NLRBAaJSVrFejnE/fQ")
def run(rec):
    r = wfdb.rdrecord(str(D / rec)); a = wfdb.rdann(str(D / rec), "atr")
    x = to_canonical(r.p_signal.T, r.fs)
    ref = np.array([int(round(s * FS / r.fs)) for s, sy in zip(a.sample, a.symbol) if sy in BEATS])
    det = detect_rpeaks(x)
    tp, fp, fn, _ = match(det, ref)
    return rec, tp, fp, fn
recs = sorted({p.stem for p in D.glob("*.hea")})
out = Parallel(n_jobs=22)(delayed(run)(r) for r in recs)
TP, FP, FN = (sum(o[i] for o in out) for i in (1, 2, 3))
res = {"records": len(out), "beats": TP + FN, "Se": TP / (TP + FN), "PPV": TP / (TP + FP),
       "per_record": {o[0]: [o[1], o[2], o[3]] for o in out}}
print(json.dumps({k: v for k, v in res.items() if k != "per_record"}, indent=1))
worst = sorted(out, key=lambda o: -(o[2] + o[3]))[:6]; print("worst", worst)
json.dump(res, open(RESULTS / "tokenizer_mitdb.json", "w"), indent=1)
