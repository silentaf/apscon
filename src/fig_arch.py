"""Architecture diagram for the paper and deck (matplotlib, vector PDF + PNG)."""
import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import PROC, FIGS, ROOT

INK, MUTED, EDGE_C, ACC, ACC2, FILL = "#1f2933", "#52606d", "#2563eb", "#2563eb", "#0f766e", "#eef2ff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
fig, ax = plt.subplots(figsize=(7.0, 2.35)); ax.set_xlim(0, 102); ax.set_ylim(-2.5, 36); ax.axis("off")


def box(x, y, w, h, title, sub="", fc=FILL, ec=EDGE_C, tc=INK, center=False, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    if center:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=tc); return
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.2, weight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h - 5.6, sub, ha="center", va="top", fontsize=5.4, color=MUTED, linespacing=1.25)


def arrow(x0, y0, x1, y1, c=MUTED):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, shrinkA=0, shrinkB=0))


# real ECG snippet with beat tokens
rec = next(r for r in pickle.load(open(PROC / "mitdb.pkl", "rb")) if r["rec"] == "100")
x = rec["x"][0, 3000:3400].astype(float); rp = rec["rpk"][(rec["rpk"] >= 3000) & (rec["rpk"] < 3400)] - 3000
ex = ax.inset_axes([0.005, 0.50, 0.17, 0.40]); ex.plot(x, color=INK, lw=0.6)
for p in rp:
    ex.axvspan(p - 25, p + 45, color=ACC, alpha=0.13, lw=0)
ex.axis("off")
ax.text(9, 32.6, "Any ECG device", ha="center", fontsize=7.2, weight="bold", color=INK)
ax.text(9, 15.0, "12-lead cart · Holter\nhandheld · patch · watch\n128–500 Hz, 1–12 leads", ha="center", va="top", fontsize=6, color=MUTED)
ax.text(9, 4.5, "shaded = beat tokens", ha="center", fontsize=5.6, color=ACC, style="italic")

box(19.5, 4, 13, 26, "Beat\ntokenizer", "\n\n100 Hz front end\nR-peak detect\n0.7 s beat\nwindows\n+ RR features")
# encoder group
ax.add_patch(FancyBboxPatch((35.5, 1.5), 34.5, 31, boxstyle="round,pad=0.3,rounding_size=1.5", fc="white", ec=ACC, lw=1.1, ls=(0, (3, 2))))
ax.text(52.75, 34.3, "PulseLex edge encoder (281k params · 303 KB int8)", ha="center", fontsize=6.6, color=ACC, weight="bold")
box(37, 18.5, 14, 10, "Beat CNN", "shared over leads\n+ lead embedding")
box(54, 18.5, 14, 10, "Lead fusion", "4-head attention\nover any 1–12 leads")
box(37, 3, 31, 12.5, "Context transformer", "2 layers · RR + continuous-time positions\n→ beat embeddings (words)\n→ 128-D record embedding (sentence)")
arrow(32.9, 17, 36.6, 23.5); arrow(51.3, 23.5, 53.7, 23.5); arrow(61, 18.3, 55, 15.8)
arrow(17.5, 22, 19.3, 18)
# embeddings & heads
box(73, 12, 9.5, 10, "128 B", "embedding\n(int8)", fc="#ecfdf5", ec=ACC2, tc=ACC2)
arrow(70.3, 17, 72.8, 17, ACC2)
heads = ["Diagnosis (PTB-XL)", "Beat class (AAMI)", "AF screening (1-lead)", "Patient anomaly", "…new tasks"]
for i, h in enumerate(heads):
    y = 28.5 - i * 6.2
    box(85.5, y - 2.2, 15.5, 4.4, h, fc="white", ec="#94a3b8", center=True, fs=5.4)
    arrow(82.8, 17, 85.2, y, "#94a3b8")
ax.text(93.25, -2.2, "tiny heads (<10k params)", ha="center", fontsize=6, color=MUTED, style="italic")
fig.savefig(FIGS / "arch.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(FIGS / "arch.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
import shutil; shutil.copy(FIGS / "arch.pdf", ROOT / "paper" / "figs" / "arch.pdf")
print("ok")
