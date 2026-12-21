"""Shared constants and signal helpers for the PulseLex ECG pipeline."""
from pathlib import Path
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "proc"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
for p in (PROC, RUNS, RESULTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

FS = 100                       # canonical sampling rate (Hz)
WIN = 1000                     # 10 s record window at FS
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NL = len(LEADS)

# Map device-specific lead names to the nearest standard lead.
LEAD_ALIASES = {"MLII": "II", "ML2": "II", "ECG1": "II", "ECG2": "V1", "ECG": "I",
                "D3": "III", "MLIII": "III", "CM5": "V5", "ML5": "V5", "MV1": "V1"}


def lead_index(name: str) -> int:
    n = name.strip().upper().replace(" ", "")
    n = LEAD_ALIASES.get(n, n)
    return LEADS.index(n) if n in LEADS else -1


_SOS_HP = signal.butter(2, 0.5, btype="highpass", fs=FS, output="sos")


def to_canonical(x: np.ndarray, fs: float) -> np.ndarray:
    """x: [C, T] in mV at fs -> [C, T'] at 100 Hz, 0.5 Hz high-passed, clipped, float32."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    if abs(fs - FS) > 1e-6:
        from fractions import Fraction
        fr = Fraction(FS / fs).limit_denominator(1000)
        x = signal.resample_poly(x, fr.numerator, fr.denominator, axis=-1)
    if x.shape[-1] > 30:
        x = signal.sosfiltfilt(_SOS_HP, x, axis=-1)
    return np.clip(x, -10, 10).astype(np.float32)
