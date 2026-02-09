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

INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_cluster_composition")
OUT_DIR.mkdir(parents=True, exist_ok=True)


LEIDEN_RESOLUTION = 0.5
NEIGHBORS_K = 30
MIN_CELLS_PER_SPOT = 5.0  


DPI = 300
PALETTE_COND = {"CRC": "#EE4C97", "CRLM": "#0073C2"}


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


def normalize_to_proportions(df_abund: pd.DataFrame) -> pd.DataFrame | None:
    totals = df_abund.sum(axis=1).to_numpy(dtype=float)
    mask = totals > float(MIN_CELLS_PER_SPOT)
    if int(mask.sum()) < 10:
        return None

    df_valid = df_abund.loc[df_abund.index[mask]].copy()
    totals_valid = pd.Series(totals[mask], index=df_valid.index, dtype=float)
    totals_valid[totals_valid == 0] = 1.0
    return df_valid.div(totals_valid, axis=0)


def plot_stacked_bar(df_pct: pd.DataFrame, title: str, out_path: Path):
    """
    df_pct: Index=Cluster, Columns=CellTypes (values sum to 100 or 1.0)
    """
    keep_cols = df_pct.columns[df_pct.max() > 0.02]
    df_plot = df_pct[keep_cols].copy()

    df_plot = df_plot.div(df_plot.sum(axis=1), axis=0)

    df_plot.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        colormap="tab20",
        width=0.85,
    )
    plt.title(title, fontsize=14)
    plt.ylabel("Fraction of Cluster Composition")
    plt.xlabel("Spatial Cluster")
    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
        title="Cell Type",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI)
    plt.close()


def main():
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No files found.")

    print(f"[INIT] Loading {len(files)} slides for consensus clustering...")
    adatas = []


    for fpath in files:
        tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
        cond = infer_condition(tag)
        if cond == "Other":
            continue

        try:
            ad0 = sc.read_h5ad(fpath)
            df_abund = get_abundances(ad0)
            if df_abund is None or df_abund.empty:
                continue

            df_props = normalize_to_proportions(df_abund)
            if df_props is None:
                continue

            a_sub = sc.AnnData(X=df_props.values)
            a_sub.obs_names = (df_props.index.astype(str) + f"_{tag}").to_numpy()
            a_sub.var_names = df_props.columns.astype(str)
            a_sub.obs["Slide"] = tag
            a_sub.obs["Condition"] = cond

            adatas.append(a_sub)

        except Exception as e:
            print(f" [ERR] {tag}: {e}")
            continue

    if not adatas:
        sys.exit("[FATAL] No valid data loaded.")

    print("[PROCESS] Merging cohort...")
    adata_cons = sc.concat(adatas, join="inner")
    print(f" Total Spots: {adata_cons.n_obs}")
    print(f" Cell Types: {adata_cons.n_vars}")

    print(f"[PROCESS] Running Consensus Clustering (Leiden r={LEIDEN_RESOLUTION})...")

    if adata_cons.n_vars >= 3:
        sc.pp.pca(adata_cons, n_comps=min(20, adata_cons.n_vars - 1))
        sc.pp.neighbors(adata_cons, n_neighbors=NEIGHBORS_K, use_rep="X_pca")
    else:
        sc.pp.neighbors(adata_cons, n_neighbors=NEIGHBORS_K, use_rep="X")

    sc.tl.leiden(adata_cons, resolution=LEIDEN_RESOLUTION, key_added="spatial_cluster")

    df_res = pd.DataFrame(adata_cons.X, index=adata_cons.obs_names, columns=adata_cons.var_names)
    df_res["Cluster"] = adata_cons.obs["spatial_cluster"].astype(str).values
    df_res["Condition"] = adata_cons.obs["Condition"].astype(str).values

    cluster_profiles = df_res.groupby("Cluster").mean(numeric_only=True)
    cluster_profiles.to_csv(OUT_DIR / "Consensus_Cluster_Profiles.csv")

    plt.figure(figsize=(12, 8))
    prof_norm = cluster_profiles.div(cluster_profiles.sum(axis=1), axis=0)
    keep = prof_norm.columns[prof_norm.max() > 0.02]
    sns.heatmap(
        prof_norm[keep],
        cmap="rocket_r",
        linewidths=0.5,
        annot=False,
        cbar_kws={"label": "Mean Fraction"},
    )
    plt.title(f"Consensus Cluster Definitions (n={adata_cons.n_obs} spots)", fontsize=16)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Fig1_Cluster_Definitions_Heatmap.png", dpi=DPI)
    plt.close()
    print("[DONE] Fig1: Cluster Definitions Heatmap")

    plot_stacked_bar(
        cluster_profiles,
        "Global Cluster Composition",
        OUT_DIR / "Fig2_Cluster_Composition_Global.png",
    )
    print("[DONE] Fig2: Global Stacked Bar")

    grouped = df_res.groupby(["Condition", "Cluster"]).mean(numeric_only=True)
    unique_clusters = sorted(df_res["Cluster"].unique(), key=lambda x: int(x) if str(x).isdigit() else str(x))

    print("[PROCESS] Generating Per-Cluster Comparisons...")
    interleaved_index = []
    interleaved_data = []

    for clus in unique_clusters:
        for cond in ["CRC", "CRLM"]:
            try:
                row = grouped.loc[(cond, clus)]
                interleaved_data.append(row)
                interleaved_index.append(f"C{clus}\n{cond}")
            except KeyError:
                pass

    if interleaved_data:
        df_compare = pd.DataFrame(interleaved_data, index=interleaved_index)
        keep_cols_comp = df_compare.columns[df_compare.max() > 0.02]
        df_compare_plot = df_compare[keep_cols_comp].copy()
        df_compare_plot = df_compare_plot.div(df_compare_plot.sum(axis=1), axis=0)

        df_compare_plot.plot(
            kind="bar",
            stacked=True,
            width=0.85,
            colormap="tab20",
            figsize=(16, 8),
        )
        plt.title("Cluster Composition: CRC vs CRLM Context", fontsize=16)
        plt.ylabel("Cell Type Fraction")
        plt.xlabel("Cluster (Split by Condition)")
        plt.legend(
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
            ncol=1,
            title="Cell Type",
        )
        plt.grid(axis="x", linestyle="--", alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "Fig3_Cluster_Composition_CRC_vs_CRLM.png", dpi=DPI)
        plt.close()
        print("[DONE] Fig3: CRC vs CRLM Comparison Bar")
    else:
        print("[WARN] No CRC/CRLM comparison data available for Fig3.")

    counts = df_res.groupby(["Condition", "Cluster"]).size().unstack(fill_value=0)
    props = counts.div(counts.sum(axis=1), axis=0).T * 100.0

    ax = props.plot(
        kind="bar",
        color=[PALETTE_COND["CRC"], PALETTE_COND["CRLM"]],
        width=0.8,
        figsize=(10, 6),
    )
    plt.title("Cluster Prevalence (Frequency)", fontsize=14)
    plt.ylabel("% of Spots in Condition")
    plt.xlabel("Spatial Cluster")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "Fig4_Cluster_Prevalence.png", dpi=DPI)
    plt.close()

    print("[DONE] Fig4: Cluster Prevalence")
    print(f"\n[COMPLETE] Analysis saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
