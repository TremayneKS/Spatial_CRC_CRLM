#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
import scanpy as sc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


DECONV_DIR = Path("qc_deconv_figures_split")
OUT_DIR = Path("output9")
FIG_DIR = OUT_DIR / "figures"

AB_KEY_CANDIDATES = [
    "q05_cell_abundance_w_sf_split",
    "q05_cell_abundance_w_sf",
]

COND_RULES = [
    ("CRC",   re.compile(r"(^|_)(C[0-9]+)($|_)", re.IGNORECASE)),
    ("LIVER", re.compile(r"(^|_)(L[0-9]+)($|_)", re.IGNORECASE)),
]

GROUPS = {
    "TUMOUR": [
        "Tumor_CRC",
        "Normal_Colon_Epith",
        "Hepatocytes",
        "Cholangiocytes",
    ],
    "CAF": [
        "CAF_myCAF",
        "CAF_iCAF",
        "CAF_ECM_Remodeling",
    ],
    "MYELOID": [
        "TAM_SPP1_ProTumor",
        "TAM_APC_Inflammatory",
        "Kupffer_Cells",
        "Monocytes",
        "Neutrophils",
        "DC",
        "Mast_Cells",
    ],
    "LYMPHOID": [
        "CD8_Effector",
        "CD8_Exhausted",
        "CD4_Conventional",
        "Treg",
        "NK_Cells",
        "B_Cells",
        "Plasma_Cells",
    ],
    "VASCULAR": [
        "Endothelial_Angiogenic",
        "Endothelial_Inflammatory",
        "LSECs",
        "Pericytes_SMC",
        "Lymphatic_Endothelium",
    ],
}

IGNORE_COLS = {
    "Unknown", "LowQ", "Artifact", "erythrocytes", "platelets", "nan", "doublets"
}


Q_HI = 0.75
Q_LO = 0.25
MIN_HIGH = 30
MIN_LOW = 30
MIN_ANCHOR_MEAN_ABS = 0.25
MIN_TARGET_MEAN_REL = 0.001


PAIRWISE_FOCUS = [
    ("CAF_iCAF", "TAM_APC_Inflammatory"),
    ("CAF_iCAF", "TAM_SPP1_ProTumor"),
    ("CAF_iCAF", "Plasma_Cells"),

    ("CAF_myCAF", "CD8_Effector"),
    ("CAF_myCAF", "CD8_Exhausted"),
    ("CAF_myCAF", "Treg"),

    ("CAF_ECM_Remodeling", "TAM_SPP1_ProTumor"),

    ("Tumor_CRC", "CD8_Effector"),
    ("Tumor_CRC", "CD8_Exhausted"),
    ("Tumor_CRC", "TAM_APC_Inflammatory"),
    ("Tumor_CRC", "TAM_SPP1_ProTumor"),
]

DPI = 300


def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

def clean_col(c: str) -> str:
    c = re.sub(r"^q05_?cell_abundance_w_sf_", "", c)
    c = re.sub(r"^means_per_cluster_mu_fg_", "", c)
    return c

def infer_condition(stem: str) -> str:
    for name, pat in COND_RULES:
        if pat.search(stem):
            return name
    return "UNKNOWN"

def pick_ab_key(adata) -> str | None:
    for k in AB_KEY_CANDIDATES:
        if k in adata.obsm:
            return k
    return None

def rel_abundance(df_abs: pd.DataFrame) -> pd.DataFrame:
    x = df_abs.to_numpy(dtype=float)
    denom = x.sum(axis=1)
    denom[denom == 0] = 1.0
    return pd.DataFrame(x / denom[:, None], index=df_abs.index, columns=df_abs.columns)

def clr_rows(df_rel: pd.DataFrame) -> pd.DataFrame:
    x = df_rel.to_numpy(dtype=float) + 1e-6
    gm = np.exp(np.log(x).mean(axis=1))
    return pd.DataFrame(np.log(x / gm[:, None]), index=df_rel.index, columns=df_rel.columns)

def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pd.Series(a).corr(pd.Series(b), method="spearman")


def calculate_anchor_enrichment(df_abs, df_rel, anchor_name, anchor_cols):
    a_cols = [c for c in anchor_cols if c in df_abs.columns]
    if not a_cols:
        return None

    anchor_abs = df_abs[a_cols].sum(axis=1)
    if anchor_abs.mean() < MIN_ANCHOR_MEAN_ABS:
        return None

    hi = anchor_abs.quantile(Q_HI)
    lo = anchor_abs.quantile(Q_LO)
    mask_high = anchor_abs >= hi
    mask_low = anchor_abs <= lo

    if mask_high.sum() < MIN_HIGH or mask_low.sum() < MIN_LOW:
        return None

    keep = mask_high | mask_low
    df_rel_sub = df_rel.loc[keep]
    anchor_abs_sub = anchor_abs.loc[keep]

    df_clr = clr_rows(df_rel_sub)
    anchor_clr = np.log(anchor_abs_sub + 1e-6) - np.mean(np.log(anchor_abs_sub + 1e-6))

    rows = []
    for col in df_rel.columns:
        if col in IGNORE_COLS or col in a_cols:
            continue
        if df_rel[col].mean() < MIN_TARGET_MEAN_REL:
            continue

        corr = _spearman(df_clr[col].values, anchor_clr.values)

        mu_hi = df_rel.loc[mask_high, col].mean()
        mu_lo = df_rel.loc[mask_low, col].mean()
        log2fc = np.log2((mu_hi + 1e-12) / (mu_lo + 1e-12))

        rows.append({
            "Anchor": anchor_name,
            "Target_Cell": col,
            "Spearman_Corr_CLR": corr,
            "Log2FC_HighVsLow_REL": log2fc,
            "Mean_REL_in_High": mu_hi,
            "Mean_REL_in_Low": mu_lo,
            "High_n": int(mask_high.sum()),
            "Low_n": int(mask_low.sum()),
            "Anchor_Mean_ABS": float(anchor_abs.mean()),
        })

    return pd.DataFrame(rows) if rows else None

def pairwise_corr_focus(df_rel, cond, stem, pairs):
    df_clr = clr_rows(df_rel)
    out = []

    for a, b in pairs:
        if a not in df_rel.columns or b not in df_rel.columns:
            continue
        if a in IGNORE_COLS or b in IGNORE_COLS:
            continue

        mask = df_rel[a] > 1e-6
        if mask.sum() < 30:
            continue

        r = _spearman(df_clr.loc[mask, a].values, df_clr.loc[mask, b].values)

        out.append({
            "Condition": cond,
            "Slide": stem,
            "Cell_A": a,
            "Cell_B": b,
            "Spearman_Corr_CLR": r,
            "Mean_REL_A": float(df_rel.loc[mask, a].mean()),
            "Mean_REL_B": float(df_rel.loc[mask, b].mean()),
            "N_masked": int(mask.sum()),
        })

    return pd.DataFrame(out) if out else None


def plot_anchor_combined(df_pooled: pd.DataFrame, anchor: str, condition: str, out_png: Path, topn: int = 25):
    sub = df_pooled[(df_pooled["Anchor"] == anchor) & (df_pooled["Condition"] == condition)].copy()
    if sub.empty:
        return

    sub = sub.replace([np.inf, -np.inf], np.nan).dropna(subset=["Log2FC_HighVsLow_REL", "Spearman_Corr_CLR"])
    if sub.empty:
        return

    sub["abs_fc"] = sub["Log2FC_HighVsLow_REL"].abs()
    sub = sub.sort_values("abs_fc", ascending=False).head(topn).copy()
    sub = sub.sort_values("Log2FC_HighVsLow_REL", ascending=True).copy()

    fc = sub["Log2FC_HighVsLow_REL"].to_numpy()
    corr = sub["Spearman_Corr_CLR"].to_numpy()
    labels = sub["Target_Cell"].astype(str).to_list()

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    cmap = plt.get_cmap("coolwarm")
    colors = cmap(norm(np.clip(corr, -1, 1)))

    fig_h = max(4.5, 0.22 * len(labels) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_h))

    y = np.arange(len(labels))
    ax.barh(y, fc, color=colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)

    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Log2FC (High vs Low, REL)")
    ax.set_title(f"Anchor={anchor} | {condition} | bar=Log2FC, colour=CorrCLR")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Spearman (CLR)")

    ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.6)
    plt.tight_layout()
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)

def make_anchor_figures(df_pooled: pd.DataFrame):
    for condition in sorted(df_pooled["Condition"].dropna().unique()):
        if condition not in {"CRC", "LIVER"}:
            continue
        for anchor in ["TUMOUR", "CAF", "MYELOID", "LYMPHOID", "VASCULAR"]:
            out_png = FIG_DIR / f"Fig_Anchor_{anchor}_{condition}_Combined.png"
            plot_anchor_combined(df_pooled, anchor, condition, out_png, topn=25)

def main():
    ensure_dirs()

    run_rows = []
    anchor_rows = []
    pair_rows = []

    for p in sorted(DECONV_DIR.rglob("*_deconv_split.h5ad")):
        stem = p.name.replace("_deconv_split.h5ad", "")
        cond = infer_condition(stem)

        print(f"Processing {stem}...", flush=True)

        adata = sc.read_h5ad(p)
        ab_key = pick_ab_key(adata)
        if ab_key is None:
            print(f"  [SKIP] No abundance key found for {stem}", flush=True)
            continue

        df_abs = pd.DataFrame(adata.obsm[ab_key], index=adata.obs_names)
        df_abs.columns = [clean_col(c) for c in df_abs.columns]
        df_rel = rel_abundance(df_abs)

        run_rows.append({
            "Condition": cond,
            "Slide": stem,
            "Abundance_Key": ab_key,
            "N_spots": int(df_abs.shape[0]),
            "N_cols": int(df_abs.shape[1]),
        })

        for g, cols in GROUPS.items():
            res = calculate_anchor_enrichment(df_abs, df_rel, g, cols)
            if res is not None:
                res["Condition"] = cond
                res["Slide"] = stem
                anchor_rows.append(res)

        pr = pairwise_corr_focus(df_rel, cond, stem, PAIRWISE_FOCUS)
        if pr is not None:
            pair_rows.append(pr)

    pd.DataFrame(run_rows).to_csv(OUT_DIR / "Run_Summary.tsv", sep="\t", index=False)

    if anchor_rows:
        df = pd.concat(anchor_rows, ignore_index=True)
        df.to_csv(OUT_DIR / "Anchor_Enrichment_perSlide.tsv", sep="\t", index=False)

        pooled = df.groupby(["Condition", "Anchor", "Target_Cell"], as_index=False).median(numeric_only=True)
        pooled.to_csv(OUT_DIR / "Anchor_Enrichment_PooledMedian.tsv", sep="\t", index=False)

        make_anchor_figures(pooled)

    if pair_rows:
        df = pd.concat(pair_rows, ignore_index=True)
        df.to_csv(OUT_DIR / "Pairwise_Correlation_Focus_perSlide.tsv", sep="\t", index=False)
        df.groupby(["Condition", "Cell_A", "Cell_B"], as_index=False).median(numeric_only=True) \
          .to_csv(OUT_DIR / "Pairwise_Correlation_Focus_PooledMedian.tsv", sep="\t", index=False)
    else:
        print("[WARN] No pairwise correlations found! Check if input H5ADs contain split subtypes.", flush=True)

if __name__ == "__main__":
    main()
