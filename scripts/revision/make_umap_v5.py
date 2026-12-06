"""Redraw the ZINC-250k coverage UMAP for the main text of PEARL_ChemInfo_v5.

Identical data to umap_coverage_v3.pdf (same stored UMAP coordinates and the same coverage table);
only the canvas and the font sizes change, so that the figure stays legible when it is placed at
0.92 of a 372pt text block instead of being a full-width supplementary figure.

Reads results/revision/e07_coverage/{umap.npz,per_molecule_coverage.csv,coverage_table.csv}
and writes manuscript/Figures_v3/umap_coverage_v5.pdf.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "revision" / "e07_coverage"
OUT = ROOT / "manuscript" / "Figures_v3" / "umap_coverage_v5.pdf"

NAMES = {"bace": "BACE", "bbbp": "BBBP", "herg": "hERG", "dili": "DILI",
         "caco2": "Caco-2", "half_life": "Half-Life", "flavor": "Flavor"}

z = np.load(SRC / "umap.npz", allow_pickle=True)
emb, lab = z["emb"], z["lab"].astype(str)
P = pd.read_csv(SRC / "per_molecule_coverage.csv")
T = pd.read_csv(SRC / "coverage_table.csv", index_col=0)

DS = [d for d in NAMES if d in set(lab)]
assert len(DS) == 7, DS

# The source figure was 18 x 8.5 in; at 0.92 of a 372pt text block that is a 0.26x reduction and
# the panel titles become illegible. A 13 x 6.6 in canvas with proportionally larger type lands at
# roughly 0.40x, which keeps the titles around 8-9pt on the printed page.
fig, axs = plt.subplots(2, 4, figsize=(13, 6.6))
axs = axs.ravel()
zm = lab == "ZINC"
for k, ds in enumerate(DS):
    ax = axs[k]
    ax.scatter(emb[zm, 0], emb[zm, 1], s=1.0, c="#cccccc", alpha=0.4, rasterized=True)
    m = lab == ds
    ax.scatter(emb[m, 0], emb[m, 1], s=5, c="#d6336c", alpha=0.7, rasterized=True)
    cv = T.loc[ds]
    ax.set_title("%s ($n=%s$)\n%.0f%% at Tanimoto $\\geq 0.4$"
                 % (NAMES[ds], format(int(cv["n"]), ","), 100 * cv[">=0.4"]), fontsize=17)
    ax.set_xticks([])
    ax.set_yticks([])

ax = axs[7]
ax.hist([P[P.dataset == d].max_tanimoto for d in DS], bins=30, histtype="step",
        label=[NAMES[d] for d in DS], density=True, linewidth=1.4)
ax.set_xlabel("max Tanimoto to ZINC-250k", fontsize=16)
ax.set_title("Nearest-neighbor\nsimilarity", fontsize=17)
ax.legend(fontsize=11, frameon=False, ncol=2, loc="upper right")
ax.tick_params(labelsize=14)

fig.tight_layout(pad=1.0, w_pad=1.6, h_pad=1.8)
fig.savefig(OUT)
print("saved", OUT)
