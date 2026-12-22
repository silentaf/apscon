"""Preprocess extra PhysioNet Challenge 2021 12-lead sources for label-free pretraining:
CPSC 2018, CPSC-Extra, Georgia and PTB. INCART is deliberately excluded (it is a test set);
PTB-XL and Chapman/Ningbo are already in the corpus. Long recordings are cut into up to
MAXW non-overlapping 10-s windows. Labels are not kept."""
import glob, numpy as np, wfdb
from joblib import Parallel, delayed
from common import RAW, PROC, to_canonical, WIN
from tokenizer import detect_rpeaks
from prep_big import std12, pad_rpk

MAXW = 3


def load(path):
    try:
        r = wfdb.rdrecord(path)
        x = to_canonical(r.p_signal.T, r.fs)
        out = []
        for s in range(0, max(x.shape[1] - WIN, 0) + 1, WIN)[:MAXW]:
            y, m = std12(x[:, s:s + WIN], r.sig_name)
            if m.sum() == 0 or x.shape[1] - s < 0.8 * WIN:
                continue
            out.append((y.astype(np.float16), m, pad_rpk(detect_rpeaks(y, m))))
        return out
    except Exception:
        return []


if __name__ == "__main__":
    paths = sorted(p[:-4] for p in glob.glob(str(RAW / "cinc2021" / "*" / "g*" / "*.hea")))
    paths = [p for p in paths if "incart" not in p.lower()]
    res = Parallel(n_jobs=22, batch_size=32)(delayed(load)(p) for p in paths)
    src = [p.split("/cinc2021/")[1].split("/")[0] for p, r in zip(paths, res) for _ in r]
    flat = [w for r in res for w in r]
    X = np.stack([w[0] for w in flat]); LM = np.stack([w[1] for w in flat]); R = np.stack([w[2] for w in flat])
    np.savez(PROC / "cinc2021.npz", X=X, lm=LM, rpk=R, src=np.array(src))
    u, c = np.unique(src, return_counts=True)
    print("records", len(paths), "windows", len(X), dict(zip(u, c.tolist())))
