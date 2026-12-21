"""ECG strip with shaded beat tokens for the title slide (white on transparent)."""
import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import PROC, FIGS
rec = next(r for r in pickle.load(open(PROC / "mitdb.pkl", "rb")) if r["rec"] == "119")
s = 60000; x = rec["x"][0, s:s + 900].astype(float); rp = rec["rpk"][(rec["rpk"] >= s) & (rec["rpk"] < s + 900)] - s
fig, ax = plt.subplots(figsize=(10, 1.6))
for p in rp:
    ax.axvspan(p - 25, p + 45, color="#E11D48", alpha=0.22, lw=0)
ax.plot(x, color="white", lw=1.6); ax.axis("off"); ax.set_xlim(0, 900)
fig.savefig(FIGS / "strip.png", dpi=220, transparent=True, bbox_inches="tight", pad_inches=0)
