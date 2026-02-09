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

from scipy.stats import spearmanr, mannwhitneyu

INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_colocalization")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300
PALETTE = {"CRC": "#EE4C97", "CRLM": "#0073C2"}

MIN_CELLS_PER_SPOT = 5.0

GENE_SIGNATURES = {
    "Hypoxia_Score": ["VEGFA", "SLC2A1", "CA9", "LDHA", "PGK1", "ENO1", "ADM"],
    "Cytotoxic_Score": ["GZMB", "PRF1", "GNLY", "NKG7", "CST7"],
    "PDL1_Signal": ["CD274"],
}

CELL_DEFINITIONS = {
    "Myeloid": ["Macro", "Mono", "Neutro", "Kupffer", "TAM", "DC", "Mast"],
    "CAF": ["Fibroblast", "CAF", "Stellates"],
    "Tumour": ["Tumor", "Epithelial", "Cholangiocyte", "Hepatocyte"],
}

INTERACTIONS = [
    ("Cytotoxic\nvs Hypoxia", "Cytotoxic_Score", "Hypoxia_Score"),
    ("Myeloid\nvs PD-L1", "Myeloid", "PDL1_Signal"),
    ("CAF\nvs Tumour", "CAF", "Tumour"),
    ("CAF\nvs Hypoxia", "CAF", "Hypoxia_Score"),
]


def clean_col(c: str) -> str:
    c = re.sub(r"^q05_?cell_abundance_w_sf_", "", c)
    c = re.sub(r"^means_per_cluster_mu_fg_", "", c)
    return c


def infer_condition(slide_name: str) -> str:
    if re.search(r"(^|_)C[0-9]+", slide_name, re.IGNORECASE):
        return "CRC"
    if re.search(r"(^|_)L[0-9]+", slide_name, re.IGNORECASE):
        return "CRLM"
    return "Other"


def find_h5ad_files(dirs: list[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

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
    keys = ["q05_cell_abundance_w_sf_split", "q05_cell_abundance_w_sf"]
    for k in keys:
        if k in adata.obsm:
            ob = adata.obsm[k]
            df = pd.DataFrame(ob, index=adata.obs_names, columns=getattr(ob, "columns", None))
            df.columns = [clean_col(c) for c in df.columns]
            return df
    return None


def normalize_abundances(df_abund: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Converts absolute abundance to proportions (Density Correction).
    Returns (df_props, total_counts_per_spot)
    """
    totals = df_abund.sum(axis=1).to_numpy(dtype=float)
    totals_safe = totals.copy()
    totals_safe[totals_safe == 0] = 1.0
    df_props = df_abund.div(totals_safe, axis=0)
    return df_props, totals


def get_vector(adata, df_props: pd.DataFrame, var_name: str) -> np.ndarray:
    if var_name in adata.obs:
        return adata.obs[var_name].to_numpy(dtype=float)

    if var_name in CELL_DEFINITIONS:
        keys = CELL_DEFINITIONS[var_name]
        matches = [c for c in df_props.columns if any(k.lower() in c.lower() for k in keys)]
        if matches:
            return df_props[matches].sum(axis=1).to_numpy(dtype=float)

    if var_name in df_props.columns:
        return df_props[var_name].to_numpy(dtype=float)

    return np.zeros(adata.n_obs, dtype=float)


def score_genes_silent(adata, gene_list, score_name: str) -> None:
    valid = [g for g in gene_list if g in adata.var_names]
    if len(valid) > 0:
        sc.tl.score_genes(adata, valid, score_name=score_name, use_raw=False)
    else:
        adata.obs[score_name] = 0.0



def main():
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No files found.")

    print(f"[INIT] Calculating density-corrected correlations for {len(files)} slides...")
    results = []

    for fpath in files:
        tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
        cond = infer_condition(tag)
        if cond == "Other":
            continue

        try:
            adata = sc.read_h5ad(fpath)
        except Exception:
            continue

        try:
            xmax = float(np.nanmax(adata.X))
        except Exception:
            xmax = 0.0

        if "log1p" not in adata.uns and xmax > 50:
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

        for name, genes in GENE_SIGNATURES.items():
            score_genes_silent(adata, genes, name)

        df_abund = get_abundances(adata)
        if df_abund is None or df_abund.empty:
            continue

        df_props, spot_totals = normalize_abundances(df_abund)

        valid_spots_mask = spot_totals > float(MIN_CELLS_PER_SPOT)
        n_valid = int(np.sum(valid_spots_mask))
        if n_valid < 50:
            print(f" [SKIP] {tag}: Too few valid spots ({n_valid})")
            continue

        adata_sub = adata[valid_spots_mask].copy()
        df_props_sub = df_props.loc[valid_spots_mask].copy()

        for label, v1, v2 in INTERACTIONS:
            vec1 = get_vector(adata_sub, df_props_sub, v1)
            vec2 = get_vector(adata_sub, df_props_sub, v2)

            if np.nanvar(vec1) == 0 or np.nanvar(vec2) == 0:
                rho = np.nan
            else:
                rho, _ = spearmanr(vec1, vec2)

            results.append(
                {
                    "Slide": tag,
                    "Condition": cond,
                    "Interaction": label,
                    "Rho": float(rho) if np.isfinite(rho) else np.nan,
                }
            )

    df = pd.DataFrame(results).dropna()
    df.to_csv(OUT_DIR / "interaction_summary_density_corrected.csv", index=False)

    if df.empty:
        sys.exit("[WARN] No valid correlations found.")

    stats_text = []
    pairs = df["Interaction"].unique()
    for p in pairs:
        sub = df[df["Interaction"] == p]
        crc = sub[sub["Condition"] == "CRC"]["Rho"]
        crlm = sub[sub["Condition"] == "CRLM"]["Rho"]
        if len(crc) > 1 and len(crlm) > 1:
            _, pval = mannwhitneyu(crc, crlm, alternative="two-sided")
            sig = "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            stats_text.append(f"{p}: {sig} (p={pval:.3f})")

    print("\n[STATS (Density Corrected)]")
    for s in stats_text:
        print(s)

    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=df,
        x="Interaction",
        y="Rho",
        hue="Condition",
        palette=PALETTE,
        width=0.6,
        fliersize=0,
    )
    sns.stripplot(
        data=df,
        x="Interaction",
        y="Rho",
        hue="Condition",
        palette={"CRC": "#333333", "CRLM": "#333333"},
        dodge=True,
        jitter=True,
        size=6,
        linewidth=1,
        edgecolor="white",
    )
    plt.axhline(0, linestyle="--", color="gray", linewidth=1, alpha=0.7)
    plt.ylim(-0.6, 1.0)
    plt.title("Spatial Co-localisation (Density Corrected)", fontsize=14, fontweight="bold")
    plt.ylabel("Spearman Correlation (Proportions)", fontsize=12)
    plt.xlabel("")

    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[:2], labels[:2], title="Condition", loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "Summary_Colocalization_Boxplot_DensityCorrected.png", dpi=DPI)
    plt.close()

    print(f"\n[DONE] Plot saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
