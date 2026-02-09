#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
import re
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, leaves_list

try:
    from scipy.cluster.hierarchy import optimal_leaf_ordering
    HAS_OLO = True
except Exception:
    HAS_OLO = False


INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_coloc_matrix_full")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_CELLS_PER_SPOT = 5.0

MIN_MEAN_PROP_PER_SLIDE = 1e-3
MIN_PRESENT_FRAC_PER_SLIDE = 0.02
MIN_SLIDES_PRESENT = 2

CLR_EPS = 1e-6

DPI = 300
CMAP = "RdBu_r"
VMIN, VMAX = -0.5, 0.5

DELTA_VMIN, DELTA_VMAX = -0.3, 0.3

PLOT_TRIANGLE_ONLY = True
LINEWIDTH = 0.25
TICK_FONTSIZE = 8
TITLE_FONTSIZE = 16

IGNORE_COLS = {
    "Unknown", "prop_background", "background", "unassigned",
    "means_per_cluster_mu_fg"
}

def clean_col(c: str) -> str:
    c = re.sub(r"^q05_?cell_abundance_w_sf_", "", str(c))
    c = re.sub(r"^means_per_cluster_mu_fg_", "", c)
    return c.strip()

def infer_condition(slide_name: str) -> str:
    if re.search(r"(^|_)C[0-9]+", slide_name, re.IGNORECASE):
        return "CRC"
    if re.search(r"(^|_)L[0-9]+", slide_name, re.IGNORECASE):
        return "CRLM"
    return "Other"

def find_h5ad_files(dirs: list[Path]) -> list[Path]:
    found, seen = [], set()
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.h5ad")):
            stem = p.stem.replace("_deconv_split", "").replace("_deconv", "")
            if stem not in seen:
                found.append(p)
                seen.add(stem)
    return found

def get_abundances(adata) -> pd.DataFrame | None:
    for k in ["q05_cell_abundance_w_sf_split", "q05_cell_abundance_w_sf"]:
        if k in adata.obsm:
            m = adata.obsm[k]
            cols = list(m.columns) if hasattr(m, "columns") else [f"col_{i}" for i in range(m.shape[1])]
            df = pd.DataFrame(m, index=adata.obs_names, columns=cols)
            df.columns = [clean_col(c) for c in df.columns]
            return df
    return None

def normalize_to_props_and_filter_spots(df_abund):
    totals = df_abund.sum(axis=1)
    mask = totals > MIN_CELLS_PER_SPOT
    if mask.sum() < 50:
        return None
    df = df_abund.loc[mask]
    totals = totals.loc[mask].replace(0, 1.0)
    return df.div(totals, axis=0)

def clr_transform(df_props, eps=CLR_EPS):
    x = df_props.to_numpy(float) + eps
    gm = np.exp(np.log(x).mean(axis=1))
    return pd.DataFrame(np.log(x / gm[:, None]), index=df_props.index, columns=df_props.columns)

def align_corr_to_global(corr, cols):
    return corr.reindex(index=cols, columns=cols)

def get_order_from_corr(corr):
    c = corr.astype(float).clip(-1, 1).fillna(0.0)
    dist = (1.0 - c).to_numpy()
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    if HAS_OLO:
        Z = optimal_leaf_ordering(Z, squareform(dist, checks=False))
    return list(c.index[leaves_list(Z)])

def plot_heatmap(ax, mat, title, vmin, vmax, cbar=False, cbar_ax=None, cbar_label=None):
    mask = None
    if PLOT_TRIANGLE_ONLY:
        mask = np.triu(np.ones_like(mat, dtype=bool), k=1)

    sns.heatmap(
        mat,
        ax=ax,
        cmap=CMAP,
        vmin=vmin,
        vmax=vmax,
        square=True,
        linewidths=LINEWIDTH,
        linecolor="white",
        mask=mask,
        cbar=cbar,
        cbar_ax=cbar_ax,
        cbar_kws={"label": cbar_label} if cbar_label else None
    )
    ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.set_xlabel("")
    ax.set_ylabel("")


def main():
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No files found.")

    slide_meta, presence = [], {}
    ignore_lower = {x.lower() for x in IGNORE_COLS}

    for f in files:
        tag = f.stem.replace("_deconv_split", "").replace("_deconv", "")
        cond = infer_condition(tag)
        if cond == "Other":
            continue

        ad = sc.read_h5ad(f, backed="r")
        df = get_abundances(ad)
        if df is None:
            continue

        df = df[[c for c in df.columns if c.lower() not in ignore_lower]]
        dfp = normalize_to_props_and_filter_spots(df)
        if dfp is None:
            continue

        for c in dfp.columns:
            presence[c] = presence.get(c, 0) + 1

        slide_meta.append((f, tag, cond))

    global_types = sorted(c for c, n in presence.items() if n >= MIN_SLIDES_PRESENT)

    matrices = {"CRC": [], "CRLM": []}

    for f, tag, cond in slide_meta:
        ad = sc.read_h5ad(f)
        df = get_abundances(ad)
        if df is None:
            continue

        df = df[[c for c in df.columns if c in global_types]]
        dfp = normalize_to_props_and_filter_spots(df)
        if dfp is None:
            continue

        dfp = dfp.reindex(columns=global_types, fill_value=0.0)
        clr = clr_transform(dfp)
        corr = clr.corr(method="spearman")
        matrices[cond].append(corr)

    avg_crc = pd.concat(matrices["CRC"]).groupby(level=0).mean()
    avg_crlm = pd.concat(matrices["CRLM"]).groupby(level=0).mean()

    order = get_order_from_corr(avg_crc)
    avg_crc = avg_crc.reindex(index=order, columns=order)
    avg_crlm = avg_crlm.reindex(index=order, columns=order)

    delta = avg_crlm - avg_crc


    n = len(order)
    fig_h = max(8, n * 0.32)
    fig = plt.figure(figsize=(fig_h * 3.1, fig_h))

    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.04], wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[0, 3])

    plot_heatmap(ax1, avg_crc, "Primary CRC", VMIN, VMAX)
    plot_heatmap(ax2, avg_crlm, "CRLM", VMIN, VMAX)
    plot_heatmap(
        ax3, delta,
        "Δ Co-localisation (CRLM − CRC)",
        DELTA_VMIN, DELTA_VMAX,
        cbar=True,
        cbar_ax=cax,
        cbar_label="Δ Spearman (CLR)"
    )

    plt.tight_layout()
    out = OUT_DIR / "Full_CoVariation_Matrix_CRC_CRLM_DELTA_CLR.png"
    plt.savefig(out, dpi=DPI)
    plt.close()

    print(f"[DONE] Saved 3-panel matrix -> {out}")

if __name__ == "__main__":
    main()