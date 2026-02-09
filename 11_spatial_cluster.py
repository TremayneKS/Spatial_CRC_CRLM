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
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns


INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_spatial_clustering")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEIDEN_RESOLUTION = 0.6
NEIGHBORS_K = 20
RANDOM_SEED = 42

DPI = 300
IMG_KEY = "hires"
SPOT_SIZE_SCALE = 0.3
ALPHA_SPOTS = 0.60
CMAP_CLUSTERS = "tab20"


def clean_col(c: str) -> str:
    c = re.sub(r"^q05_?cell_abundance_w_sf_", "", c)
    c = re.sub(r"^means_per_cluster_mu_fg_", "", c)
    return c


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


def get_spatial_metadata(adata) -> tuple[str | None, float, np.ndarray | None]:
    if "spatial" not in adata.uns or not adata.uns["spatial"]:
        return None, 1.0, None

    lib_id = list(adata.uns["spatial"].keys())[0]
    sf_key = f"tissue_{IMG_KEY}_scalef"
    sf = adata.uns["spatial"][lib_id]["scalefactors"].get(sf_key, 1.0)
    img = adata.uns["spatial"][lib_id]["images"].get(IMG_KEY)

    return lib_id, float(sf), img


def compute_spot_size(adata, lib_id: str | None, sf: float) -> float:
    try:
        if lib_id is None:
            return 15.0
        d_full = adata.uns["spatial"][lib_id]["scalefactors"].get("spot_diameter_fullres", 65.0)
        d_img = float(d_full) * float(sf)
        return float((d_img * SPOT_SIZE_SCALE) ** 2)
    except Exception:
        return 15.0


def plot_merged_figure(
    df_means: pd.DataFrame,
    coords: pd.DataFrame,
    img: np.ndarray | None,
    clusters: pd.Series,
    spot_s: float,
    title: str,
    out_path: Path,
) -> None:
    df_norm = df_means.div(df_means.sum(axis=1) + 1e-9, axis=0)
    keep = df_norm.columns[df_norm.max() > 0.02]
    df_norm = df_norm[keep]

    fig = plt.figure(figsize=(18, 9))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.2], wspace=0.15)

    ax_heat = fig.add_subplot(gs[0])
    sns.heatmap(
        df_norm,
        cmap="rocket_r",
        linewidths=0.5,
        annot=False,
        cbar_kws={"label": "Avg Fraction", "shrink": 0.6},
        ax=ax_heat,
    )
    ax_heat.set_title("Cluster Composition", fontsize=14)
    ax_heat.set_ylabel("Spatial Cluster")

    ax_map = fig.add_subplot(gs[1])
    if img is not None:
        ax_map.imshow(img)

    unique_clus = sorted(clusters.unique())
    cmap = matplotlib.colormaps[CMAP_CLUSTERS]
    c_map_obj = cmap.resampled(len(unique_clus))
    cat_codes = clusters.cat.codes

    ax_map.scatter(
        coords["x"],
        coords["y"],
        c=cat_codes,
        cmap=c_map_obj,
        s=spot_s,
        alpha=ALPHA_SPOTS,
        linewidths=0,
    )

    handles = []
    for i, clus in enumerate(clusters.cat.categories):
        color = c_map_obj(i / max(1, len(unique_clus) - 1))
        handles.append(mpatches.Patch(color=color, label=f"Clus {clus}"))

    ax_map.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        title="Cluster",
        frameon=False,
    )

    ax_map.set_title("Spatial Distribution", fontsize=14)
    ax_map.axis("off")

    if img is not None:
        ax_map.set_xlim(0, img.shape[1])
        ax_map.set_ylim(img.shape[0], 0)

    fig.suptitle(title, fontsize=16, y=0.98)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()


def main() -> None:
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No input files found.")

    print(f"[INIT] Processing {len(files)} slides.")

    sub_dir = OUT_DIR / "figures_merged"
    sub_dir.mkdir(exist_ok=True)

    clusters_dir = OUT_DIR / "clusters_saved"
    clusters_dir.mkdir(exist_ok=True)

    for fpath in files:
        tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
        print(f"\n[PROCESS] {tag}...")

        try:
            adata = sc.read_h5ad(fpath)
        except Exception as e:
            print(f" [ERR] Load failed: {e}")
            continue

        df_abund = get_abundances(adata)
        if df_abund is None or df_abund.empty:
            continue

        print(" Running Leiden clustering...")
        adata_clus = sc.AnnData(X=df_abund.values)
        adata_clus.obs_names = adata.obs_names

        sc.pp.normalize_total(adata_clus, target_sum=1)
        sc.pp.log1p(adata_clus)
        sc.pp.pca(adata_clus, n_comps=min(15, max(2, df_abund.shape[1] - 1)))
        sc.pp.neighbors(
            adata_clus,
            n_neighbors=NEIGHBORS_K,
            random_state=RANDOM_SEED,
        )
        sc.tl.leiden(
            adata_clus,
            resolution=LEIDEN_RESOLUTION,
            key_added="spatial_cluster",
            random_state=RANDOM_SEED,
        )

        clusters = adata_clus.obs["spatial_cluster"].astype("category")
        adata.obs["spatial_cluster"] = clusters

        cluster_map = pd.DataFrame(
            {"spatial_cluster": clusters.astype(str).values},
            index=adata.obs_names,
        )
        cluster_map.index.name = "spot_id"
        cluster_map.to_csv(clusters_dir / f"{tag}_spatial_cluster.csv")

        pd.DataFrame(
            [{
                "tag": tag,
                "leiden_resolution": LEIDEN_RESOLUTION,
                "neighbors_k": NEIGHBORS_K,
                "random_seed": RANDOM_SEED,
                "n_spots": int(cluster_map.shape[0]),
                "n_clusters": int(cluster_map["spatial_cluster"].nunique()),
            }]
        ).to_csv(clusters_dir / f"{tag}_spatial_cluster_params.csv", index=False)

        lib_id, sf, img = get_spatial_metadata(adata)
        spot_s = compute_spot_size(adata, lib_id, sf)

        if "pxl_col_in_fullres" in adata.obs and "pxl_row_in_fullres" in adata.obs:
            coords = pd.DataFrame(
                {
                    "x": adata.obs["pxl_col_in_fullres"].to_numpy() * sf,
                    "y": adata.obs["pxl_row_in_fullres"].to_numpy() * sf,
                },
                index=adata.obs_names,
            )
        else:
            coords = pd.DataFrame(
                {
                    "x": adata.obs["array_col"].to_numpy(),
                    "y": adata.obs["array_row"].to_numpy(),
                },
                index=adata.obs_names,
            )
            img = None

        df_tmp = df_abund.copy()
        df_tmp["cluster"] = clusters.values
        means = df_tmp.groupby("cluster").mean(numeric_only=True)

        means.to_csv(OUT_DIR / f"{tag}_cluster_profiles.csv")

        guide = []
        for c in means.index:
            top = means.loc[c].nlargest(3)
            desc = ", ".join([f"{k}({v:.2f})" for k, v in top.items()])
            guide.append({"Cluster": c, "Description": desc})
        pd.DataFrame(guide).to_csv(OUT_DIR / f"{tag}_naming_guide.csv", index=False)

        plot_merged_figure(
            means,
            coords,
            img,
            clusters,
            spot_s,
            f"{tag} Spatial Clusters (r={LEIDEN_RESOLUTION})",
            sub_dir / f"{tag}_merged_analysis.png",
        )

        print(f" [DONE] Saved merged analysis to {sub_dir}")

    print(f"\n[ALL DONE] Saved reusable cluster maps to {clusters_dir}")


if __name__ == "__main__":
    main()