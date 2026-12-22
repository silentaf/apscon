"""Rupee sign as tiny vector PDFs (the LaTeX install has no rupee package); FreeSerif matches Times.
The glyph outline is cropped exactly, so LaTeX can scale it to digit height."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch
from matplotlib import font_manager as fm
from common import ROOT

D = "/usr/share/fonts/truetype/freefont/"
for name, f in [("rupee", "FreeSerif.ttf"), ("rupee_b", "FreeSerifBold.ttf")]:
    p = TextPath((0, 0), "\u20b9", size=100, prop=fm.FontProperties(fname=D + f))
    (x0, y0), (x1, y1) = p.get_extents().get_points()
    w, h = x1 - x0, y1 - y0
    fig = plt.figure(figsize=(w / 100, h / 100)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.add_patch(PathPatch(p, fc="black", lw=0)); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    fig.savefig(ROOT / "paper" / "figs" / f"{name}.pdf", pad_inches=0); plt.close(fig)
print("ok")
