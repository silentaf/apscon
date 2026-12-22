"""Results figures: (a) noise robustness, (b) lead-subset robustness, (c) label efficiency."""
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS, FIGS, ROOT

A, B, C, MUT = "#2563eb", "#d97706", "#0f766e", "#6b7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.edgecolor": "#374151"})
R = json.load(open(RESULTS / "robust_final_s0.json")); PS = [json.load(open(RESULTS / f"probe_final_s{s}.json")) for s in range(3)]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.85), gridspec_kw=dict(wspace=0.42))

# (a) noise
keys = ["clean", "24", "18", "12", "6", "0"]; xs = np.arange(len(keys))
ax[0].plot(xs, [R["noise"][k]["pulselex"] for k in keys], "-o", color=A, ms=3, lw=1.3, label="PulseLex (frozen)")
if "supervised" in R["noise"]["clean"]:
    ax[0].plot(xs, [R["noise"][k]["supervised"] for k in keys], "-s", color=B, ms=3, lw=1.3, label="Supervised")
ax[0].set_xticks(xs, ["clean", "24", "18", "12", "6", "0"]); ax[0].set_xlabel("SNR of em+ma noise (dB)")
ax[0].set_ylabel("PTB-XL macro-AUROC"); ax[0].set_title("(a) Real noise, R-peaks re-detected", fontsize=7, loc="left")
ax[0].legend(frameon=False, fontsize=5.8, loc="lower left"); ax[0].grid(axis="y", lw=0.3, alpha=0.5)

# (b) leads
names = ["12", "6_limb", "3_I_II_V2", "1_II", "1_I"]; lab = ["12", "6 limb", "3", "II", "I"]
xs = np.arange(len(names)); w = 0.36
ax[1].bar(xs - w / 2, [R["leads"][n]["pulselex_refit_head"] for n in names], w, color=A, label="PulseLex")
if "supervised" in R["leads"]["12"]:
    ax[1].bar(xs + w / 2, [R["leads"][n]["supervised"] for n in names], w, color=B, label="Supervised")
ax[1].set_xticks(xs, lab); ax[1].set_xlabel("Leads available at test time")
lo = min(min(R["leads"][n].get("supervised", 1) for n in names), min(R["leads"][n]["pulselex_refit_head"] for n in names))
ax[1].set_ylim(max(0.5, lo - 0.05), 0.95); ax[1].set_title("(b) Any lead subset, one encoder", fontsize=7, loc="left")
ax[1].legend(frameon=False, fontsize=5.8, loc="upper right"); ax[1].grid(axis="y", lw=0.3, alpha=0.5)

# (c) label efficiency
def sup(kind, fr):
    v = [json.load(open(f))["test_auc"] for f in glob.glob(str(RESULTS / f"sup_{kind}_f{fr}_s*.json"))]
    return (np.mean(v), np.std(v)) if v else (np.nan, 0)
fr = [0.01, 0.1, 1.0]; xs = np.arange(3)
per = [[np.mean(P["ptbxl_frac"]["0.01"]) for P in PS], [np.mean(P["ptbxl_frac"]["0.1"]) for P in PS], [P["ptbxl"]["macro_auc"] for P in PS]]
lin = [np.mean(v) for v in per]; lin_e = [np.std(v) for v in per]
ax[2].errorbar(xs, lin, lin_e, fmt="-o", color=A, ms=3, lw=1.3, capsize=2, label="Frozen + linear head")
s = [sup("ft_final_s*_tiny_k4", f) for f in fr]; ax[2].errorbar(xs, [v[0] for v in s], [v[1] for v in s], fmt="-^", color=C, ms=3, lw=1.3, capsize=2, label="Pretrained + fine-tune")
s = [sup("scratch_tiny_k4", f) for f in fr]; ax[2].errorbar(xs, [v[0] for v in s], [v[1] for v in s], fmt="-s", color=B, ms=3, lw=1.3, capsize=2, label="From scratch")
ax[2].set_xticks(xs, ["1%\n(174)", "10%\n(1.7k)", "100%\n(17k)"]); ax[2].set_xlabel("Labelled training ECGs")
ax[2].set_title("(c) Label efficiency", fontsize=7, loc="left"); ax[2].legend(frameon=False, fontsize=5.6, loc="lower right", bbox_to_anchor=(1.06, -0.02), handlelength=1.4)
ax[2].grid(axis="y", lw=0.3, alpha=0.5)
fig.savefig(FIGS / "results.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(FIGS / "results.png", dpi=250, bbox_inches="tight")
import shutil; shutil.copy(FIGS / "results.pdf", ROOT / "paper" / "figs" / "results.pdf"); print("ok")
