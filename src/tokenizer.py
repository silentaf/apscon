"""Beat tokenizer: multi-lead R-peak detection at 100 Hz (Pan-Tompkins style, vectorised).

Tokens = heartbeats. Each token is a window [-PRE, +POST) samples around an R-peak,
plus rhythm features (previous / next RR interval).
"""
import numpy as np
from scipy import signal
from common import FS

PRE, POST = 25, 45                    # 250 ms before R, 450 ms after R -> 70 samples
BEAT_LEN = PRE + POST
_SOS_QRS = signal.butter(2, [5, 15], btype="bandpass", fs=FS, output="sos")
_SOS_REF = signal.butter(2, [1, 40], btype="bandpass", fs=FS, output="sos")
MWI = 15                                # 150 ms integration window
THR_FRAC = 0.4
TW_FRAC = 0.6
REFRACT = 25                            # 250 ms -> max 240 bpm


def _detect_chunk(x: np.ndarray) -> np.ndarray:
    """x: [C, T] (only valid leads). Returns R-peak sample indices."""
    if x.shape[-1] < 3 * MWI:
        return np.zeros(0, dtype=np.int64)
    b = signal.sosfiltfilt(_SOS_QRS, x, axis=-1)
    d = np.abs(np.diff(b, axis=-1, prepend=b[:, :1]))
    scale = np.percentile(d, 99, axis=-1, keepdims=True) + 1e-8
    dn = d / scale
    # lead-quality weighting: clean leads have a peaky envelope (high p99/median)
    peaky = np.percentile(dn, 99, axis=-1) / (np.median(dn, axis=-1) + 1e-3)
    w = peaky ** 2; w = w / (w.max() + 1e-8)
    e = (dn * w[:, None]).sum(0)
    e = np.convolve(e, np.ones(MWI) / MWI, mode="same")
    cand, props = signal.find_peaks(e, distance=REFRACT, prominence=1e-6)
    if len(cand) == 0:
        return cand.astype(np.int64)
    h = e[cand]
    big = h[h >= 0.2 * h.max()]
    thr = THR_FRAC * np.median(big)
    # T-wave discrimination: a candidate < 360 ms after an accepted beat must be >= TW_FRAC of it
    acc = []
    for c, hc in zip(cand, h):
        if hc < thr:
            continue
        if acc and c - acc[-1][0] < 36 and hc < TW_FRAC * acc[-1][1]:
            continue
        acc.append((c, hc))
    pk = np.array([c for c, _ in acc], dtype=np.int64)
    # search-back: gaps > 1.66 x median RR are re-searched with half threshold
    if len(pk) > 2:
        rr = np.median(np.diff(pk)); extra = []
        for a0, b0 in zip(pk[:-1], pk[1:]):
            if b0 - a0 > 1.66 * rr:
                m = (cand > a0 + REFRACT) & (cand < b0 - REFRACT) & (h >= 0.5 * thr)
                if m.any():
                    extra.append(cand[m][np.argmax(h[m])])
        pk = np.sort(np.concatenate([pk, np.array(extra, dtype=np.int64)]))
    if len(pk) == 0:
        return pk.astype(np.int64)
    # refine: max of combined |1-40 Hz| activity near the energy peak
    r = signal.sosfiltfilt(_SOS_REF, x, axis=-1)
    a = np.abs(r / (np.percentile(np.abs(r), 99, axis=-1, keepdims=True) + 1e-8)).sum(0)
    out = []
    for p in pk:
        lo, hi = max(0, p - 10), min(len(a), p + 6)
        out.append(lo + int(np.argmax(a[lo:hi])))
    out = np.unique(np.array(out, dtype=np.int64))
    # enforce refractory period after refinement
    keep = [out[0]]
    for q in out[1:]:
        if q - keep[-1] >= REFRACT:
            keep.append(q)
        elif a[q] > a[keep[-1]]:
            keep[-1] = q
    return np.array(keep, dtype=np.int64)


def detect_rpeaks(x: np.ndarray, lead_mask=None, chunk: int = 1000, overlap: int = 100) -> np.ndarray:
    """x: [C, T] at 100 Hz (mV). Works for 10 s records and for long Holter records (chunked)."""
    if lead_mask is not None:
        x = x[np.asarray(lead_mask, bool)]
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[-1]
    if T <= chunk + overlap:
        return _detect_chunk(x)
    peaks = []
    for s in range(0, T, chunk):
        lo, hi = max(0, s - overlap), min(T, s + chunk + overlap)
        p = _detect_chunk(x[:, lo:hi]) + lo
        peaks.append(p[(p >= s) & (p < s + chunk)])
    p = np.concatenate(peaks)
    if len(p) < 2:
        return p
    keep = [p[0]]
    for q in p[1:]:
        if q - keep[-1] >= REFRACT:
            keep.append(q)
    return np.array(keep, dtype=np.int64)


def pseudo_beats(T: int, period: int = 80) -> np.ndarray:
    """Fallback tokens when no reliable beats are found (asystole / heavy noise)."""
    return np.arange(PRE, T - POST, period, dtype=np.int64)


def match(det: np.ndarray, ref: np.ndarray, tol: int = 15):
    """Greedy matching of detected vs reference peaks within tol samples (150 ms).
    Returns (TP, FP, FN, det_index_for_each_ref or -1)."""
    j, tp, assign = 0, 0, np.full(len(ref), -1)
    used = np.zeros(len(det), bool)
    for i, r in enumerate(ref):
        while j < len(det) and det[j] < r - tol:
            j += 1
        best, bd = -1, tol + 1
        for k in range(j, min(j + 3, len(det))):
            dd = abs(det[k] - r)
            if dd <= tol and dd < bd and not used[k]:
                best, bd = k, dd
        if best >= 0:
            used[best] = True
            assign[i] = best
            tp += 1
    return tp, int((~used).sum()), len(ref) - tp, assign
