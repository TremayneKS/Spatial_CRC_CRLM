#!/usr/bin/env python3
import sys
import time
from pathlib import Path

import anndata as ad
import scanpy as sc
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


IN_FILES = sorted(Path(".").glob("*_processed.h5ad"))
OUT_DIR = Path("h5ad_umap")
OUT_DIR.mkdir(exist_ok=True)

N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.3
UMAP_SPREAD = 1.0
LEIDEN_RESOLUTION = 0.6
RANDOM_SEED = 0

MIN_GENES_FOR_SCORE = 2
MIN_BEST_SCORE = 0.005
MIN_MARGIN = 0.002

DO_SMOOTH = True
SMOOTH_K = 30
SMOOTH_MIN_MAJ_FRAC = 0.50
SMOOTH_MIN_TOP2_MARGIN_FRAC = 0.05
SMOOTH_N_ITERS = 3
SMOOTH_WEIGHTED = True
SMOOTH_ONLY_IF_UNKNOWN = True

SMOOTH_PASS2 = True
SMOOTH2_K = 30
SMOOTH2_MIN_MAJ_FRAC = 0.70
SMOOTH2_MIN_TOP2_MARGIN_FRAC = 0.20
SMOOTH2_N_ITERS = 2
SMOOTH2_WEIGHTED = True

DPI = 180
WRITE_COMPRESSION = "lzf"

PRINT_TOP_N = 8
PRINT_MIN_FRAC = 0.05
PRINT_SHOW_UNKNOWN = True


PERFECT_DECONVOLUTION_MARKERS = {
    "Tumor_CRC": [
        "EPCAM",
        "CEACAM5",
        "CEACAM6",
        "KRT8",
        "KRT18",
        "KRT19",
        "CLDN3",
        "CLDN4",
        "TACSTD2",
        "S100P",
    ],
    "Normal_Colon_Epith": [
        "CA1",
        "CA2",
        "SLC26A3",
        "MS4A12",
        "AQP8",
        "ZG16",
    ],
    "Hepatocytes": [
        "ALB",
        "TTR",
        "TF",
        "APOA1",
        "APOA2",
        "HP",
        "SERPINA1",
        "CYP3A4",
        "CYP2E1",
        "HNF4A",
    ],
    "Cholangiocytes": [
        "KRT7",
        "SOX9",
        "CFTR",
        "ANXA4",
        "HNF1B",
    ],
    "Fibroblasts_CAF": [
        "COL1A1",
        "COL1A2",
        "DCN",
        "LUM",
        "FAP",
        "PDPN",
        "TAGLN",
        "POSTN",
        "MMP2",
    ],
    "LSECs": [
        "CLEC4G",
        "CLEC4M",
        "STAB1",
        "STAB2",
        "FCGR2B",
        "LYVE1",
        "OIT3",
    ],
    "Endothelial_Vascular": [
        "PECAM1",
        "VWF",
        "PLVAP",
        "CLDN5",
        "CD34",
        "ENG",
    ],
    "Pericytes_SMC": [
        "RGS5",
        "MCAM",
        "NOTCH3",
        "PDGFRB",
        "CSPG4",
    ],
    "Kupffer_Cells": [
        "CD163",
        "VSIG4",
        "MARCO",
        "CD5L",
        "VCAM1",
        "C1QA",
        "C1QB",
        "C1QC",
    ],
    "Macrophages_TAMs": [
        "SPP1",
        "FN1",
        "LGALS3",
        "CTSD",
        "MRC1",
        "LYZ",
        "AIF1",
    ],
    "Monocytes": [
        "FCN1",
        "VCAN",
        "CD14",
        "CD300E",
        "S100A12",
    ],
    "Neutrophils": [
        "S100A8",
        "S100A9",
        "CSF3R",
        "FCGR3B",
        "CXCR2",
        "MMP9",
    ],
    "Mast_Cells": [
        "TPSAB1",
        "TPSB2",
        "CPA3",
        "KIT",
    ],
    "T_cells_CD4": [
        "CD3D",
        "CD3E",
        "CD3G",
        "CD4",
        "IL7R",
        "LTB",
        "CCR7",
    ],
    "T_cells_CD8": [
        "CD3D",
        "CD3E",
        "CD3G",
        "CD8A",
        "CD8B",
        "TRAC",
        "TRBC1",
        "TRBC2",
        "LCK",
        "TRAT1",
    ],
    "NK_Cells": [
        "KLRD1",
        "KLRF1",
        "NCAM1",
        "NCR1",
        "XCL1",
        "XCL2",
    ],
    "B_Cells": [
        "MS4A1",
        "CD79A",
        "CD19",
        "BANK1",
        "PAX5",
    ],
    "Plasma_Cells": [
        "MZB1",
        "JCHAIN",
        "IGHG1",
        "IGKC",
        "SDC1",
    ],
}

CRC_MARKERS = {"cell_types": PERFECT_DECONVOLUTION_MARKERS}

IMMUNE_LABELS = {
    "T_cells_CD4",
    "T_cells_CD8",
    "NK_Cells",
    "B_Cells",
    "Plasma_Cells",
    "Monocytes",
    "Macrophages_TAMs",
    "Kupffer_Cells",
    "Neutrophils",
    "Mast_Cells",
}

NONIMMUNE_LABELS = {
    "Tumor_CRC",
    "Normal_Colon_Epith",
    "Fibroblasts_CAF",
    "Endothelial_Vascular",
    "Pericytes_SMC",
    "LSECs",
}

LIVER_ONLY_LABELS = {"Hepatocytes", "Cholangiocytes"}
CONTAM_LABELS = set()


def _route_from_filename(name: str) -> str:
    n = name.lower()
    if n.endswith("_non_immune_processed.h5ad"):
        return "non_immune"
    if n.endswith("_immune_processed.h5ad"):
        return "immune"
    if n.endswith("_merged_processed.h5ad"):
        return "merged"
    return "unknown"


def _save_umap(adata, colors, out_png, titles=None, legend_loc="right margin"):
    fig = sc.pl.umap(
        adata,
        color=colors,
        title=titles,
        legend_loc=legend_loc,
        show=False,
        return_fig=True,
        frameon=False,
    )
    fig.savefig(out_png, bbox_inches="tight", dpi=DPI)
    plt.close(fig)


def _ensure_umap_and_leiden(adata):
    nn = max(
        N_NEIGHBORS,
        SMOOTH_K if DO_SMOOTH else 0,
        SMOOTH2_K if (DO_SMOOTH and SMOOTH_PASS2) else 0,
    )
    sc.pp.neighbors(adata, n_neighbors=nn, use_rep="X_pca", random_state=RANDOM_SEED)
    sc.tl.umap(adata, min_dist=UMAP_MIN_DIST, spread=UMAP_SPREAD, random_state=RANDOM_SEED)
    sc.tl.leiden(adata, resolution=LEIDEN_RESOLUTION, random_state=RANDOM_SEED, key_added="leiden")


def _score_labels(adata, allowed_labels):
    use_raw_flag = adata.raw is not None
    vnames = adata.raw.var_names if use_raw_flag else adata.var_names
    vset = set(map(str, vnames))

    score_cols = []
    for lab, markers in CRC_MARKERS["cell_types"].items():
        if lab not in allowed_labels:
            continue
        valid = [g for g in markers if g in vset]
        if len(valid) < MIN_GENES_FOR_SCORE:
            continue
        col = f"score__{lab}"
        sc.tl.score_genes(adata, gene_list=valid, score_name=col, use_raw=use_raw_flag)
        score_cols.append(col)
    return score_cols


def _assign_per_cell_labels(adata, score_cols, out_col="cell_type_per_cell"):
    if not score_cols:
        adata.obs[out_col] = pd.Categorical(["Unknown"] * adata.n_obs)
        return

    S = adata.obs[score_cols].to_numpy(dtype=np.float32, copy=True)

    if S.shape[1] == 1:
        best_idx = np.zeros(S.shape[0], dtype=np.int32)
        best_val = S[:, 0]
        margin = np.full(S.shape[0], np.inf, dtype=np.float32)
    else:
        best_idx = np.argmax(S, axis=1).astype(np.int32)
        best_val = S[np.arange(S.shape[0]), best_idx]
        part = np.partition(S, -2, axis=1)
        second = part[:, -2]
        margin = best_val - second

    labels = np.array([score_cols[i].split("__", 1)[1] for i in best_idx], dtype=object)
    bad = (best_val < MIN_BEST_SCORE) | (margin < MIN_MARGIN)
    labels[bad] = "Unknown"
    adata.obs[out_col] = pd.Categorical(labels)


def main():
    if not IN_FILES:
        sys.exit("[FATAL] No *_processed.h5ad files found.")

    for fpath in IN_FILES:
        route = _route_from_filename(fpath.name)

        adata = ad.read_h5ad(fpath)
        if "X_pca" not in adata.obsm:
            continue

        _ensure_umap_and_leiden(adata)

        if route == "immune":
            allowed = IMMUNE_LABELS
        elif route == "non_immune":
            allowed = NONIMMUNE_LABELS
        elif route == "merged":
            allowed = IMMUNE_LABELS | NONIMMUNE_LABELS | LIVER_ONLY_LABELS
        else:
            allowed = set()

        score_cols = _score_labels(adata, allowed)
        _assign_per_cell_labels(adata, score_cols)
        stem = fpath.stem

        _save_umap(
            adata,
            colors="leiden",
            out_png=OUT_DIR / f"{stem}_umap_leiden.png",
            titles=f"{stem} — Leiden clusters",
        )

        _save_umap(
            adata,
            colors="cell_type_per_cell",
            out_png=OUT_DIR / f"{stem}_umap_celltypes.png",
            titles=f"{stem} — Cell types",
        )

        out_h5ad = OUT_DIR / f"{stem}_umap.h5ad"
        adata.write(out_h5ad, compression=WRITE_COMPRESSION)


if __name__ == "__main__":
    main()
