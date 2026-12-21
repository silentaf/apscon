"""Preprocess Holter beat databases (MIT-BIH, SVDB, INCART), CinC 2017 and NSTDB noise to 100 Hz."""
import sys, pickle, numpy as np, pandas as pd, wfdb, scipy.io
from joblib import Parallel, delayed
from common import RAW, PROC, to_canonical, lead_index, FS
from tokenizer import detect_rpeaks

AAMI = {**{s: "N" for s in "NLRej"}, **{s: "S" for s in "AaJS"}, **{s: "V" for s in "VE"},
        "F": "F", **{s: "Q" for s in "/fQ"}}
PACED = {"102", "104", "107", "217"}
DS1 = "101 106 108 109 112 114 115 116 118 119 122 124 201 203 205 207 208 209 215 220 223 230".split()
DS2 = "100 103 105 111 113 117 121 123 200 202 210 212 213 214 219 221 222 228 231 232 233 234".split()


def holter_record(path, rec):
    r = wfdb.rdrecord(str(path / rec)); a = wfdb.rdann(str(path / rec), "atr")
    x = to_canonical(r.p_signal.T, r.fs)
    leads = np.array([lead_index(n) for n in r.sig_name])
    ann_s = np.round(np.asarray(a.sample) * FS / r.fs).astype(np.int64)
    sym = np.array(a.symbol)
    keep = np.isin(sym, list(AAMI))
    return dict(rec=rec, x=x.astype(np.float16), leads=leads, fs_orig=r.fs, sig_name=r.sig_name,
                ann=ann_s[keep], aami=np.array([AAMI[s] for s in sym[keep]]),
                rpk=detect_rpeaks(x))


def holter(name, sub):
    path = RAW / name / sub
    recs = sorted({p.stem for p in path.glob("*.hea") if (p.with_suffix(".atr")).exists()})
    out = Parallel(n_jobs=22)(delayed(holter_record)(path, r) for r in recs)
    pickle.dump(out, open(PROC / f"{name}.pkl", "wb"))
    print(name, len(out), "records", sum(len(o["ann"]) for o in out), "beats")


def cinc_record(path, rec):
    m = scipy.io.loadmat(str(path / f"{rec}.mat"))["val"].astype(np.float64) / 1000.0
    x = to_canonical(m, 300)
    return x[0].astype(np.float16), detect_rpeaks(x)


def cinc2017():
    path = RAW / "cinc2017" / "training2017"
    ref = pd.read_csv(path / "REFERENCE.csv", header=None, names=["rec", "label"])
    out = Parallel(n_jobs=22)(delayed(cinc_record)(path, r) for r in ref.rec)
    pickle.dump(dict(rec=list(ref.rec), label=list(ref.label), x=[o[0] for o in out],
                     rpk=[o[1] for o in out]), open(PROC / "cinc2017.pkl", "wb"))
    print("cinc2017", len(out), ref.label.value_counts().to_dict())


def nstdb():
    path = RAW / "nstdb_files"
    noise = {}
    for n in ["bw", "em", "ma"]:
        r = wfdb.rdrecord(str(path / n))
        noise[n] = to_canonical(r.p_signal.T, r.fs) if n != "bw" else _bw(r)
    np.savez(PROC / "nstdb.npz", **noise)
    print("nstdb", {k: v.shape for k, v in noise.items()})


def _bw(r):
    # keep the baseline wander itself (no high-pass), only resample
    from scipy import signal
    return signal.resample_poly(r.p_signal.T, 5, 18, axis=-1).astype(np.float32)


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["mitdb", "svdb", "incart", "cinc2017", "nstdb"]
    for j in jobs:
        if j == "mitdb": holter("mitdb", "mit-bih-arrhythmia-database-1.0.0")
        if j == "svdb": holter("svdb", "mit-bih-supraventricular-arrhythmia-database-1.0.0")
        if j == "incart": holter("incart", "files")
        if j == "cinc2017": cinc2017()
        if j == "nstdb": nstdb()
