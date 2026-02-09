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
import matplotlib.gridspec as gridspec


INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_spatial_features")
OUT_DIR.mkdir(parents=True, exist_ok=True)


DPI = 300
IMG_KEY = "hires"
SPOT_SIZE_SCALE = 0.2
ALPHA_SPOTS = 0.7 
CMAP_SCORES = "viridis"  
CMAP_ABUND = "plasma"    

GENE_SIGNATURES = {
    "Hypoxia_Score": [
        "VEGFA", "SLC2A1", "CA9", "LDHA", "PGK1", "ENO1", "ADM", "DDIT4", "NDRG1"
    ],
    "Cytotoxic_Score": [
        "GZMB", "PRF1", "GNLY", "NKG7", "CST7", "IFNG", "CD8A", "KLRK1"
    ],
}

CELL_GROUPS = {
    "Tumour_Abundance": ["Tumor", "Epithelial", "Cholangiocyte", "Hepatocyte"],
    "Myeloid_Abundance": ["Macro", "Mono", "Neutro", "Kupffer", "TAM", "DC", "Mast"],
    "CAF_Abundance": ["Fibroblast", "CAF", "Stellates"],
}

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


def score_genes_robust(adata, gene_list, score_name):
    """Safely scores genes, handling missing genes in the dataset."""
    valid_genes = [g for g in gene_list if g in adata.var_names]
    if len(valid_genes) < 2:
        print(f" [WARN] Not enough genes for {score_name} (found {len(valid_genes)}/{len(gene_list)})")
        adata.obs[score_name] = 0.0
    else:
        sc.tl.score_genes(adata, valid_genes, score_name=score_name, use_raw=False)


def aggregate_abundance(df_abund, keywords):
    """Sums columns that match any of the keywords."""
    matches = []
    for col in df_abund.columns:
        for k in keywords:
            if k.lower() in col.lower():
                matches.append(col)
                break
    if not matches:
        return np.zeros(len(df_abund), dtype=float)
    return df_abund[matches].sum(axis=1).to_numpy(dtype=float)



def plot_panel_row(
    slide_name: str,
    coords: pd.DataFrame,
    img: np.ndarray | None,
    data_dict: dict,
    spot_s: float,
    out_path: Path,
):
    """Plots a row of 5 panels: Hypoxia, Cytotoxic, Tumour, Myeloid, CAF."""
    panels = [
        ("Hypoxia_Score", CMAP_SCORES),
        ("Cytotoxic_Score", CMAP_SCORES),
        ("Tumour_Abundance", CMAP_ABUND),
        ("Myeloid_Abundance", CMAP_ABUND),
        ("CAF_Abundance", CMAP_ABUND),
    ]

    fig = plt.figure(figsize=(25, 5))
    gs = gridspec.GridSpec(1, 5, wspace=0.1)

    for i, (key, cmap_name) in enumerate(panels):
        ax = fig.add_subplot(gs[i])

        if img is not None:
            ax.imshow(img)

        vals = np.asarray(data_dict.get(key, np.zeros(len(coords))), dtype=float)

        if np.nanmax(vals) > 0:
            vmin, vmax = np.nanpercentile(vals, [2, 98])
            if "Abundance" in key:
                vmin = 0.0
        else:
            vmin, vmax = 0.0, 1.0

        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                vmin, vmax = 0.0, 1.0

        scat = ax.scatter(
            coords["x"],
            coords["y"],
            c=vals,
            cmap=cmap_name,
            s=spot_s,
            alpha=ALPHA_SPOTS,
            vmin=vmin,
            vmax=vmax,
            linewidths=0,
        )

        ax.set_title(key.replace("_", " "), fontsize=14, fontweight="bold")
        ax.axis("off")

        cbar = plt.colorbar(scat, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

        if img is not None:
            ax.set_xlim(0, img.shape[1])
            ax.set_ylim(img.shape[0], 0)

    fig.suptitle(f"{slide_name}: Key Spatial Features", fontsize=16, y=0.98)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()


def main():
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No input files found.")

    print(f"[INIT] Generating spatial features for {len(files)} slides.")

    for fpath in files:
        tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
        print(f"\n[PROCESS] {tag}...")

        try:
            adata = sc.read_h5ad(fpath)
        except Exception as e:
            print(f" [ERR] Load failed: {e}")
            continue

        lib_id, sf, img = get_spatial_metadata(adata)
        spot_s = compute_spot_size(adata, lib_id, sf)

        if "pxl_col_in_fullres" in adata.obs and "pxl_row_in_fullres" in adata.obs:
            coords = pd.DataFrame(
                {
                    "x": adata.obs["pxl_col_in_fullres"].to_numpy(dtype=float) * sf,
                    "y": adata.obs["pxl_row_in_fullres"].to_numpy(dtype=float) * sf,
                },
                index=adata.obs_names,
            )
        else:
            coords = pd.DataFrame(
                {"x": adata.obs["array_col"].to_numpy(), "y": adata.obs["array_row"].to_numpy()},
                index=adata.obs_names,
            )
            img = None

        if "log1p" not in adata.uns and np.nanmax(adata.X) > 50:
            print(" Normalizing counts for gene scoring...")
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

        data_to_plot = {}
        for score_name, genes in GENE_SIGNATURES.items():
            score_genes_robust(adata, genes, score_name)
            data_to_plot[score_name] = adata.obs[score_name].to_numpy(dtype=float)

        df_abund = get_abundances(adata)
        if df_abund is not None:
            for group_name, keywords in CELL_GROUPS.items():
                data_to_plot[group_name] = aggregate_abundance(df_abund, keywords)
        else:
            print(" [WARN] No deconvolution results found. Skipping abundance plots.")
            data_to_plot["Tumour_Abundance"] = np.zeros(adata.n_obs, dtype=float)
            data_to_plot["Myeloid_Abundance"] = np.zeros(adata.n_obs, dtype=float)
            data_to_plot["CAF_Abundance"] = np.zeros(adata.n_obs, dtype=float)

        out_file = OUT_DIR / f"{tag}_spatial_features.png"
        plot_panel_row(tag, coords, img, data_to_plot, spot_s, out_file)
        print(f" [DONE] Saved -> {out_file}")


if __name__ == "__main__":
    main()
