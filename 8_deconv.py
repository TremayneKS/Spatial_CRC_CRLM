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
import matplotlib.patches as mpatches
import matplotlib.cm as cm


DECONV_DIR = Path("h5ad_spatial_deconv")
OUT_DIR = Path("qc_deconv_figures")
IMG_KEY = "hires"  


SPOT_SIZE = 10 
ALPHA = 0.8
DPI = 240

USE_SPOT_DIAMETER = True  
SPOT_DIAMETER_SCALE = 0.4  
MAX_SPOT_S = 25.0 

IN_BOUNDS_FALLBACK = True  
IN_BOUNDS_MIN_FRAC = 0.80

REL_LOG1P_SCALE = 0.01

CLIP_Q = 0.98  

DOMINANT_CMAP = "tab20"
MAX_LEGEND = 12 

MAX_PANELS = 12
PICK_SUBSTR = [
    "CAF", "iCAF", "myCAF", "senescent_like_SASP",
    "neut", "mono", "macro", "myelo",
    "CD8", "CD4", "Treg", "NK",
    "endo", "LSEC", "epi", "tumor",
]

TRIAD_SASP = ["senescent_like_SASP"]
TRIAD_MYELOID = ["neut", "myelo", "macro", "mono"]
TRIAD_TCELL = ["CD8", "exhaust"]

EPS = 1e-9

# =========================
# HELPERS
# =========================
def clean_col(c: str) -> str:
    c = re.sub(r"^q05cell_abundance_w_sf_", "", c)
    c = re.sub(r"^means_per_cluster_mu_fg_", "", c)
    return c


def pick_cols(clean_cols, substr_list, max_panels):
    out, seen = [], set()
    for sub in substr_list:
        for c in clean_cols:
            if sub.lower() in c.lower() and c not in seen:
                seen.add(c)
                out.append(c)
    return out[:max_panels]


def best_match_cols(clean_cols, substr_list):
    out, seen = [], set()
    for sub in substr_list:
        for c in clean_cols:
            if sub.lower() in c.lower() and c not in seen:
                seen.add(c)
                out.append(c)
    return out


def z(x):
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x)
    if sd == 0 or np.isnan(sd):
        return np.zeros_like(x)
    return (x - np.nanmean(x)) / sd


def get_spatial_lib_and_scalefactor(adata) -> tuple[str, float]:
    if "spatial" not in adata.uns or not adata.uns["spatial"]:
        raise ValueError("missing uns['spatial']")
    lib_id = next(iter(adata.uns["spatial"].keys()))
    sf_key = "tissue_hires_scalef" if IMG_KEY == "hires" else "tissue_lowres_scalef"
    sf = adata.uns["spatial"][lib_id]["scalefactors"].get(sf_key)
    if sf is None:
        raise ValueError(f"missing scalefactors['{sf_key}']")
    return lib_id, float(sf)


def get_image(adata, lib_id: str):
    return adata.uns["spatial"][lib_id]["images"].get(IMG_KEY)


def plot_bg(ax, img):
    if img is None:
        return
    ax.imshow(img)
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)


def scatter(ax, x, y, v, title, vmin=0.0, vmax=None, s=None):
    sca = ax.scatter(
        x, y,
        c=v,
        s=(SPOT_SIZE if s is None else s),
        linewidths=0,
        alpha=ALPHA,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    return sca


def neighbor_pairs(array_row, array_col):
    coords = np.vstack([array_row, array_col]).T.astype(int)
    idx = {(r, c): i for i, (r, c) in enumerate(coords)}
    pairs = []
    for i, (r, c) in enumerate(coords):
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            j = idx.get((r + dr, c + dc))
            if j is not None:
                pairs.append((i, j))
    return np.asarray(pairs, dtype=int)


def rel_to_plot(v_rel: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(v_rel, dtype=float) / float(REL_LOG1P_SCALE))


def robust_vmax(v_plot: np.ndarray, q: float) -> float:
    if v_plot.size == 0:
        return 1.0
    vmax = float(np.quantile(v_plot, q))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(np.nanmax(v_plot))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    return vmax


def make_dominant_legend(ax, categories, counts, cmap_name: str, max_legend: int):
    cmap = cm.get_cmap(cmap_name, len(categories))
    top = categories[:max_legend]
    handles = []
    labels = []
    for i, ct in enumerate(top):
        color = cmap(i)
        handles.append(mpatches.Patch(color=color))
        labels.append(f"{ct} ({int(counts[ct])})")
    ax.legend(handles, labels, loc="upper right", fontsize=7, frameon=True)


def compute_spot_s(adata, lib_id: str, sf: float) -> float:
    if not USE_SPOT_DIAMETER:
        return float(SPOT_SIZE)
    try:
        spot_diam = float(adata.uns["spatial"][lib_id]["scalefactors"]["spot_diameter_fullres"])
        diam_px = spot_diam * sf
        diam_pt = diam_px * 72.0 / float(DPI)
        s = (diam_pt * SPOT_DIAMETER_SCALE) ** 2
        if not np.isfinite(s) or s <= 0:
            return float(SPOT_SIZE)
        return float(min(MAX_SPOT_S, max(0.1, s)))
    except Exception:
        return float(SPOT_SIZE)


def in_bounds_qc_and_maybe_fallback(tag: str, img, x, y, x_full, y_full, sf: float):
    if img is None:
        return x, y, sf
    h, w = img.shape[0], img.shape[1]
    inb = (x >= 0) & (x <= w) & (y >= 0) & (y <= h)
    ninb = int(inb.sum())
    n = int(x.shape[0])
    print(
        f"[QC] {tag}: img={IMG_KEY} w={w} h={h} in_bounds={ninb}/{n} "
        f"x=[{x.min():.1f},{x.max():.1f}] y=[{y.min():.1f},{y.max():.1f}] sf={sf:.6f}"
    )
    if IN_BOUNDS_FALLBACK and ninb < IN_BOUNDS_MIN_FRAC * n:
        print(f"[WARN] {tag}: most spots off-canvas -> fallback plotting coords with sf=1.0 (background won't align)")
        sf2 = 1.0
        return x_full * sf2, y_full * sf2, sf2
    return x, y, sf


# =========================
# MAIN
# =========================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    slides = sorted(DECONV_DIR.glob("*_deconv.h5ad"))
    if not slides:
        raise SystemExit(f"No *_deconv.h5ad found in {DECONV_DIR}")

    for p in slides:
        tag = p.stem.replace("_deconv", "")
        out = OUT_DIR / tag
        out.mkdir(parents=True, exist_ok=True)

        a = sc.read_h5ad(p)

        ab = a.obsm.get("q05_cell_abundance_w_sf")
        if not isinstance(ab, pd.DataFrame):
            print(f"[SKIP] {p.name}: missing/invalid obsm['q05_cell_abundance_w_sf']")
            continue

        lib_id, sf = get_spatial_lib_and_scalefactor(a)
        img = get_image(a, lib_id)

        x_full = a.obs["pxl_col_in_fullres"].to_numpy()
        y_full = a.obs["pxl_row_in_fullres"].to_numpy()
        x = x_full * sf
        y = y_full * sf

        x, y, sf_plot = in_bounds_qc_and_maybe_fallback(tag, img, x, y, x_full, y_full, sf)
        spot_s = compute_spot_s(a, lib_id, sf_plot)

        ab = ab.copy()
        ab.columns = [clean_col(c) for c in ab.columns]

        total = ab.sum(axis=1).to_numpy()
        total_safe = total + EPS
        ab_rel = ab.div(total_safe, axis=0)

        dom = ab_rel.columns[np.argmax(ab_rel.to_numpy(), axis=1)]
        picked = pick_cols(list(ab_rel.columns), PICK_SUBSTR, MAX_PANELS)

        df = pd.DataFrame(
            {
                "barcode": a.obs_names,
                "array_row": a.obs["array_row"].to_numpy(),
                "array_col": a.obs["array_col"].to_numpy(),
                "pxl_row_in_fullres": y_full,
                "pxl_col_in_fullres": x_full,
                "img_x": x,
                "img_y": y,
                "total_inferred_cells_q05": total,
                "dominant_cell_type_rel": dom,
            }
        )
        for c in picked:
            df[f"rel_{c}"] = ab_rel[c].to_numpy()

        sasp_cols = best_match_cols(list(ab_rel.columns), TRIAD_SASP)
        my_cols = best_match_cols(list(ab_rel.columns), TRIAD_MYELOID)
        t_cols = best_match_cols(list(ab_rel.columns), TRIAD_TCELL)

        if sasp_cols and my_cols and t_cols:
            sasp = ab_rel[sasp_cols].sum(axis=1).to_numpy()
            my = ab_rel[my_cols].sum(axis=1).to_numpy()
            t = ab_rel[t_cols].sum(axis=1).to_numpy()

            df["triad_score"] = z(sasp) + z(my) - z(t)

            pairs = neighbor_pairs(
                a.obs["array_row"].to_numpy(),
                a.obs["array_col"].to_numpy(),
            )
            if pairs.size:
                neigh_my = np.zeros_like(my)
                deg = np.zeros_like(my)
                for i, j in pairs:
                    neigh_my[i] += my[j]
                    deg[i] += 1
                df["neighbor_mean_myeloid"] = neigh_my / np.maximum(deg, 1)

        df.to_csv(out / "per_spot_summary_relative.tsv.gz", sep="\t", index=False, compression="gzip")

        # -------- PLOTS --------

        plt.figure(figsize=(6, 4))
        plt.hist(total, bins=60)
        plt.title(f"{tag}: total inferred cells")
        plt.tight_layout()
        plt.savefig(out / "01_total_hist.png", dpi=DPI)
        plt.close()

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_bg(ax, img)
        sca = scatter(ax, x, y, total, f"Total inferred cells ({IMG_KEY})", s=spot_s)
        plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(out / "02_total_spatial.png", dpi=DPI)
        plt.close()

        vc = pd.Series(dom).value_counts()
        cats = pd.Categorical(dom, categories=vc.index)
        fig, ax = plt.subplots(figsize=(6, 6))
        plot_bg(ax, img)
        ax.scatter(x, y, c=cats.codes, s=spot_s, linewidths=0, alpha=ALPHA, cmap=DOMINANT_CMAP)
        ax.set_title(f"Dominant cell type (relative) ({IMG_KEY})", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        make_dominant_legend(ax, list(vc.index), vc, DOMINANT_CMAP, MAX_LEGEND)
        plt.tight_layout()
        plt.savefig(out / "03_dominant_spatial.png", dpi=DPI)
        plt.close()

        if picked:
            n = len(picked)
            ncol = 4
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
            axes = np.array(axes).reshape(-1)

            for i, c in enumerate(picked):
                ax = axes[i]
                plot_bg(ax, img)
                v_rel = ab_rel[c].to_numpy()
                v_plot = rel_to_plot(v_rel)
                vmax = robust_vmax(v_plot, CLIP_Q)
                sca = scatter(
                    ax, x, y, v_plot,
                    f"{c}\nrel log1p(v/{REL_LOG1P_SCALE:g})",
                    vmin=0.0, vmax=vmax, s=spot_s,
                )
                plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)

            for j in range(n, len(axes)):
                axes[j].axis("off")

            plt.tight_layout()
            plt.savefig(out / "04_selected_grid_relative_log1p.png", dpi=DPI)
            plt.close()

        if "triad_score" in df.columns:
            triad = df["triad_score"].to_numpy()
            vmin = float(np.quantile(triad, 0.02))
            vmax = float(np.quantile(triad, 0.98))
            fig, ax = plt.subplots(figsize=(6, 6))
            plot_bg(ax, img)
            sca = scatter(
                ax, x, y, triad,
                "Triad score (rel): z(SASP)+z(myeloid)-z(T)",
                vmin=vmin, vmax=vmax, s=spot_s,
            )
            plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(out / "05_triad_spatial_relative.png", dpi=DPI)
            plt.close()

        all_cols = list(ab.columns)
        sums = ab[all_cols].sum(axis=0)
        sorted_cols = sums.sort_values(ascending=False).index.tolist()
        n_all = len(sorted_cols)

        if n_all > 0:
            ncol_all = 5
            nrow_all = int(np.ceil(n_all / ncol_all))
            fig, axes = plt.subplots(nrow_all, ncol_all, figsize=(3.5 * ncol_all, 3.5 * nrow_all))
            axes = np.array(axes).reshape(-1)

            for i, c in enumerate(sorted_cols):
                ax = axes[i]
                plot_bg(ax, img)
                v_rel = ab_rel[c].to_numpy()
                v_plot = rel_to_plot(v_rel)
                vmax = robust_vmax(v_plot, CLIP_Q)
                sca = scatter(
                    ax, x, y, v_plot,
                    f"#{i+1}: {c}\n(Total inferred: {int(sums[c])})",
                    vmin=0.0, vmax=vmax, s=spot_s,
                )
                plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)

            for j in range(n_all, len(axes)):
                axes[j].axis("off")

            plt.tight_layout()
            plt.savefig(out / "06_all_celltypes_grid_sorted.png", dpi=DPI)
            plt.close()

        pd.Series(sorted(ab_rel.columns)).to_csv(out / "celltypes_cleaned_list.txt", index=False, header=False)

        print(
            f"[OK] {tag} lib={lib_id} sf={sf:.6f} sf_plot={sf_plot:.6f} img={IMG_KEY} "
            f"img_shape={None if img is None else img.shape} "
            f"n_spots={a.n_obs} n_celltypes={ab_rel.shape[1]} spot_s={spot_s:.3f}"
        )

    print("[DONE]")


if __name__ == "__main__":
    main()
