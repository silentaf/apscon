"""Preprocess PTB-XL (100 Hz) and Chapman-Ningbo (500 Hz) 12-lead 10 s records."""
import sys, ast, numpy as np, pandas as pd, wfdb
from joblib import Parallel, delayed
from common import RAW, PROC, to_canonical, lead_index, WIN
from tokenizer import detect_rpeaks
MAXB = 32


def pad_rpk(p):
    out = np.full(MAXB, -1, np.int16); p = p[:MAXB]; out[:len(p)] = p; return out


def std12(x, names):
    """Reorder to standard 12-lead order; returns [12, WIN], lead mask."""
    y = np.zeros((12, WIN), np.float32); m = np.zeros(12, bool)
    for i, n in enumerate(names):
        k = lead_index(n)
        if k >= 0:
            seg = x[i, :WIN]; y[k, :len(seg)] = seg; m[k] = np.abs(seg).sum() > 0
    return y, m


def load_rec(path):
    try:
        r = wfdb.rdrecord(path)
        x = to_canonical(r.p_signal.T, r.fs)
        y, m = std12(x, r.sig_name)
        if m.sum() == 0:
            return None
        dx = next((c.split(":", 1)[1].strip() for c in r.comments if c.startswith("Dx")), "")
        return y.astype(np.float16), m, pad_rpk(detect_rpeaks(y, m)), dx
    except Exception as e:
        return None


def ptbxl():
    base = next((RAW / "ptbxl").glob("ptb-xl*"))
    df = pd.read_csv(base / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(base / "scp_statements.csv", index_col=0)
    diag = scp[scp.diagnostic == 1]
    classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    codes = df.scp_codes.apply(ast.literal_eval)
    y = np.zeros((len(df), 5), np.int8)
    for i, c in enumerate(codes):
        for k in c:
            if k in diag.index and diag.loc[k, "diagnostic_class"] in classes:
                y[i, classes.index(diag.loc[k, "diagnostic_class"])] = 1
    out = Parallel(n_jobs=22, batch_size=64)(delayed(load_rec)(str(base / f)) for f in df.filename_lr)
    ok = np.array([o is not None for o in out])
    np.savez(PROC / "ptbxl.npz", X=np.stack([o[0] for o in out if o]), lm=np.stack([o[1] for o in out if o]),
             rpk=np.stack([o[2] for o in out if o]), y=y[ok], classes=classes, fold=df.strat_fold.values[ok],
             age=df.age.values[ok], sex=df.sex.values[ok], ecg_id=df.index.values[ok],
             patient=df.patient_id.values[ok], scp=np.array([str(c) for c in codes])[ok])
    print("ptbxl", ok.sum(), "records; label prevalence", y[ok].mean(0).round(3))


def chapman():
    base = next((RAW / "chapman").glob("a-large-scale*"))
    hdrs = sorted(base.glob("WFDBRecords/*/*/*.hea"))
    out = Parallel(n_jobs=22, batch_size=64)(delayed(load_rec)(str(h.with_suffix(""))) for h in hdrs)
    out = [o for o in out if o]
    np.savez(PROC / "chapman.npz", X=np.stack([o[0] for o in out]), lm=np.stack([o[1] for o in out]),
             rpk=np.stack([o[2] for o in out]), dx=np.array([o[3] for o in out]))
    print("chapman", len(out), "of", len(hdrs), "records")


if __name__ == "__main__":
    for j in sys.argv[1:]:
        {"ptbxl": ptbxl, "chapman": chapman}[j]()
