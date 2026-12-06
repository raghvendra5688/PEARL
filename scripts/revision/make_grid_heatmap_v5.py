"""Regenerate the full-configuration-grid heatmap for PEARL_ChemInfo_v5 with a 3x3 layout in which
the seventh (last) panel is centred below the two full rows, instead of being left-aligned.

Reads results/revision/e15_analysis/grid_means.csv (written by scripts/revision/e15_analysis.py) and
writes manuscript/Figures_v3/grid_heatmap_v5.pdf. Values are identical to grid_heatmap_v3.pdf;
only the panel placement changes.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "revision" / "e15_analysis" / "grid_means.csv"
OUT = ROOT / "manuscript" / "Figures_v3" / "grid_heatmap_v5.pdf"

STAGES = {"FT_only": "FT Embed", "base_FT+PC": "FT Embed+PC", "full_RAFE": "RAFE"}
TREES = ["XGBoost", "LightGBM", "CatBoost"]
TABBR = {"XGBoost": "XGB", "LightGBM": "LGBM"}
NAME = {"bace": "BACE", "bbbp": "BBBP", "herg": "hERG", "dili": "DILI",
        "caco2": "Caco-2", "half_life": "Half-Life", "flavor": "Flavor"}
PRETTY = {"chemberta_77m_mlm": "ChemBERTa-MLM", "chemberta_77m_mtr": "ChemBERTa-MTR",
          "molformer_finetuned": "MolFormer", "unimol": "Uni-Mol"}


def pretty(e):
    m = re.match(r"(chemberta_77m_mlm|chemberta_77m_mtr|molformer_finetuned|unimol)_(\w+)", e)
    return PRETTY[m.group(1)] + " " + m.group(2).upper().replace("HUBER", "Huber")


g = pd.read_csv(SRC)
datasets = sorted(set(g.ds))
assert len(datasets) == 7, datasets

# 3 x 3 layout on a 6-column grid: three panels per row (2 columns each);
# the 7th panel occupies columns 2-3 of the bottom row, i.e. centred.
fig = plt.figure(figsize=(5.4 * 3, 11.2))
gs = GridSpec(3, 6, figure=fig)
slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6],
         gs[1, 0:2], gs[1, 2:4], gs[1, 4:6],
         gs[2, 2:4]]

for ds, slot in zip(datasets, slots):
    ax = fig.add_subplot(slot)
    x = g[g.ds == ds]
    cols = [(a, c) for a in STAGES for c in TREES]
    embs = sorted(set(x.emb), key=lambda e: pretty(e))
    M = np.full((len(embs), len(cols)), np.nan)
    for i_, e in enumerate(embs):
        for j_, (a, c) in enumerate(cols):
            s = x[(x.emb == e) & (x.arm == a) & (x.clf == c)]
            if len(s):
                M[i_, j_] = s.test.iloc[0]
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    bi = np.unravel_index(np.nanargmax(M), M.shape)
    ax.add_patch(plt.Rectangle((bi[1] - .5, bi[0] - .5), 1, 1, fill=False, ec="red", lw=2.5))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{STAGES[a].replace('FT Embed', 'FT')} {TABBR.get(c, c)}" for a, c in cols],
                       fontsize=9, fontweight="bold", rotation=90, ha="center", va="top")
    ax.set_yticks(range(len(embs)))
    ax.set_yticklabels([pretty(e) for e in embs], fontsize=10, fontweight="bold")
    ax.set_title(f"{NAME[ds]} (red box: best by test mean)", fontsize=11, fontweight="bold")
    for i_ in range(M.shape[0]):
        for j_ in range(M.shape[1]):
            if np.isfinite(M[i_, j_]):
                ax.text(j_, i_, f"{M[i_, j_]:.2f}", ha="center", va="center",
                        fontsize=8, fontweight="bold", color="w")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    for lbl in cbar.ax.get_yticklabels():
        lbl.set_fontweight("bold")

fig.suptitle("Full configuration grid, mean test metric over 5 seeds "
             "(MCC; Spearman for Caco-2 and Half-Life) -- all 7 datasets",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(OUT)
print("saved", OUT)
