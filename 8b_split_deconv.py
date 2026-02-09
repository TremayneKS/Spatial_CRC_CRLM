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


TEXT_SCALE = 1.35  
plt.rcParams.update({
    "font.size": 10 * TEXT_SCALE,
    "axes.titlesize": 12 * TEXT_SCALE,
    "axes.labelsize": 10 * TEXT_SCALE,
    "xtick.labelsize": 9 * TEXT_SCALE,
    "ytick.labelsize": 9 * TEXT_SCALE,
    "legend.fontsize": 7 * TEXT_SCALE,
})


DECONV_DIR = Path("h5ad_spatial_deconv")
OUT_DIR = Path("qc_deconv_figures_split")  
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
    "CAF", "iCAF", "myCAF", "ECM",
    "neut", "mono", "macro", "myelo", "kupffer", "TAM",
    "CD8", "CD4", "Treg", "NK",
    "endo", "LSEC", "epi", "tumor",
]

TRIAD_SASP = ["senescent_like_SASP"]
TRIAD_MYELOID = ["neut", "myelo", "macro", "mono", "kupffer", "tam"]
TRIAD_TCELL = ["CD8", "exhaust"]

EPS = 1e-9

AB_KEY = "q05_cell_abundance_w_sf"
AB_KEY_OUT = "q05_cell_abundance_w_sf_split"

PARENT_ABS_MIN = 0.05
SOFTMAX_T = 0.8
REJECTION_SCORE_MIN = 0.15
INTERFERENCE_WEIGHT = 0.5

SPLIT_CONFIG = {
    "T_cells_CD8": {
        "children": ["CD8_Effector", "CD8_Exhausted"],
        "modules": {
            "cyto": {
                "genes": ["PRF1", "GZMB", "CST7", "TRAC", "CD3E"],
                "target": "CD8_Effector",
                "interference": ["TYROBP", "FCGR3A", "CD14"],
            },
            "exh": {
                "genes": ["PDCD1", "HAVCR2", "LAG3", "TIGIT", "CTLA4", "TOX"],
                "target": "CD8_Exhausted",
                "interference": ["TYROBP", "FCGR3A", "CD14"],
            },
        },
    },
    "T_cells_CD4": {
        "children": ["CD4_Conventional", "Treg"],
        "modules": {
            "CD4_T": {  
                "genes": ["IL7R", "CD40LG", "TCF7", "LEF1", "CCR7", "ICOS"],
                "target": "CD4_Conventional",
                "interference": [],
            },
            "treg": {
                "genes": ["FOXP3", "IL2RA", "IKZF2"],
                "target": "Treg",
                "interference": [],
            },
        },
    },
    "Fibroblasts_CAF": {
        "children": ["CAF_myCAF", "CAF_iCAF", "CAF_ECM_Remodeling"],
        "modules": {
            "my": {
                "genes": ["ACTA2", "TAGLN", "MYL9", "TPM2"],
                "target": "CAF_myCAF",
                "interference": ["PECAM1", "CDH5", "VWF"],
            },
            "ic": {
                "genes": ["CXCL12", "CXCL14", "IL6", "C3", "CFD"],
                "target": "CAF_iCAF",
                "interference": [],
            },
            "rem": {
                "genes": ["POSTN", "TNC", "MMP11", "FN1", "VCAN"],
                "target": "CAF_ECM_Remodeling",
                "interference": [],
            },
        },
    },
    "Macrophages_TAMs": {
        "children": ["TAM_SPP1_ProTumor", "TAM_APC_Inflammatory"],
        "modules": {
            "spp1": {
                "genes": ["SPP1", "GPNMB", "FABP5", "CTSZ"],
                "target": "TAM_SPP1_ProTumor",
                "interference": [],
            },
            "apc": {
                "genes": ["HLA-DRA", "CD74", "CXCL10", "STAT1", "IL1B"],
                "target": "TAM_APC_Inflammatory",
                "interference": [],
            },
        },
    },
    "Endothelial_Vascular": {
        "children": ["Endothelial_Angiogenic", "Endothelial_Inflammatory"],
        "modules": {
            "ang": {
                "genes": ["KDR", "ANGPT2", "PLVAP", "COL4A1"],
                "target": "Endothelial_Angiogenic",
                "interference": [],
            },
            "inf": {
                "genes": ["ICAM1", "VCAM1", "SELE"],
                "target": "Endothelial_Inflammatory",
                "interference": [],
            },
        },
    },
}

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


def robust_scale_context(x, mask=None):
    x = np.asarray(x, dtype=float)
    if mask is not None and mask.any():
        ref_data = x[mask]
    else:
        ref_data = x
    q05 = np.nanquantile(ref_data, 0.05)
    q95 = np.nanquantile(ref_data, 0.95)
    if not np.isfinite(q05) or not np.isfinite(q95):
        return np.zeros_like(x)
    rng = q95 - q05
    if rng <= 1e-9:
        return np.zeros_like(x)
    return np.clip((x - q05) / rng, 0.0, 1.0)


def softmax_rows(X, t=1.0):
    X = np.asarray(X, dtype=float)
    X = X / float(t)
    X = X - np.max(X, axis=1, keepdims=True)
    E = np.exp(X)
    return E / (np.sum(E, axis=1, keepdims=True) + EPS)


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
        x,
        y,
        c=v,
        s=(SPOT_SIZE if s is None else s),
        linewidths=0,
        alpha=ALPHA,
        vmin=vmin,
        vmax=vmax,
    )
    
    ax.set_title(title)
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
    handles = [mpatches.Patch(color=cmap(i)) for i in range(min(len(categories), max_legend))]
    labels = [f"{c} ({int(counts[c])})" for c in categories[:max_legend]]
    # NOTE: removed hardcoded fontsize so rcParams controls it
    ax.legend(handles, labels, loc="upper right", frameon=True)


def compute_spot_s(adata, lib_id: str, sf: float) -> float:
    if not USE_SPOT_DIAMETER:
        return float(SPOT_SIZE)
    try:
        spot_diam = float(adata.uns["spatial"][lib_id]["scalefactors"]["spot_diameter_fullres"])
        s = (spot_diam * sf * 72.0 / DPI * SPOT_DIAMETER_SCALE) ** 2
        return float(min(MAX_SPOT_S, max(0.1, s)))
    except Exception:
        return float(SPOT_SIZE)


def in_bounds_qc(tag, img, x, y, xf, yf, sf):
    if img is None:
        return x, y, sf, None
    h, w = img.shape[:2]
    inb = (x >= 0) & (x <= w) & (y >= 0) & (y <= h)
    if IN_BOUNDS_FALLBACK and inb.sum() < IN_BOUNDS_MIN_FRAC * len(x):
        print(f"[WARN] {tag}: Fallback to fullres coords. DISABLING BACKGROUND IMAGE.")
        return xf, yf, 1.0, None
    return x, y, sf, img


def _score_genes(adata, genes, name, vset_cache):
    use_raw = adata.raw is not None
    valid = [g for g in genes if g in vset_cache]
    if len(valid) < 1:
        adata.obs[name] = 0.0
        return False
    sc.tl.score_genes(adata, gene_list=valid, score_name=name, use_raw=use_raw)
    return True


def _compute_module_scores(adata):
    use_raw = adata.raw is not None
    vnames = adata.raw.var_names if use_raw else adata.var_names
    vset = set(map(str, vnames))

    for parent, config in SPLIT_CONFIG.items():
        for mod_key, rules in config["modules"].items():
            score_col = f"split__{parent}__{mod_key}"
            _score_genes(adata, rules["genes"], score_col, vset)

            if rules.get("interference"):
                inter_col = f"split__{parent}__{mod_key}_inter"
                _score_genes(adata, rules["interference"], inter_col, vset)


def _apply_splits(ab: pd.DataFrame, adata) -> tuple[pd.DataFrame, pd.DataFrame]:
    ab = ab.copy()
    qc_stats = []

    all_children = []
    for config in SPLIT_CONFIG.values():
        all_children.extend(config["children"])
    for child in all_children:
        if child in ab.columns:
            ab[child] = 0.0

    for parent, config in SPLIT_CONFIG.items():
        if parent not in ab.columns:
            continue

        child_names = config["children"]
        child_to_key = {rules["target"]: k for k, rules in config["modules"].items()}

        p_abund = ab[parent].to_numpy(dtype=float)
        p_abund = np.nan_to_num(p_abund, nan=0.0, posinf=0.0, neginf=0.0)

        mask_positive = p_abund > 1e-6
        mask_eligible = p_abund > PARENT_ABS_MIN

        if mask_positive.any():
            nz = p_abund[mask_positive]
            print(f" [{parent}] Elig: {mask_eligible.mean()*100:.1f}%, Median>0: {np.median(nz):.3f}")
        else:
            print(f" [{parent}] Not detected")
            continue

        score_matrix = np.zeros((len(p_abund), len(child_names)))

        for i, child in enumerate(child_names):
            mod_key = child_to_key.get(child)
            if not mod_key:
                continue

            raw_key = f"split__{parent}__{mod_key}"
            inter_key = f"split__{parent}__{mod_key}_inter"

            if raw_key in adata.obs:
                raw = adata.obs[raw_key].to_numpy()
                val = robust_scale_context(raw, mask=mask_positive)

                if inter_key in adata.obs:
                    inter_raw = adata.obs[inter_key].to_numpy()
                    inter_val = robust_scale_context(inter_raw, mask=mask_positive)
                    val = val - (inter_val * INTERFERENCE_WEIGHT)

                val = np.maximum(0.0, val)
                score_matrix[:, i] = val

        final_probs = np.zeros_like(score_matrix)
        residuals = np.ones(len(p_abund))

        if mask_eligible.any():
            scores_masked = score_matrix[mask_eligible]

            max_scores = np.max(scores_masked, axis=1)
            confidence = (max_scores - REJECTION_SCORE_MIN) / (1.0 - REJECTION_SCORE_MIN)
            confidence = np.clip(confidence, 0.0, 1.0)

            scores_shifted = np.maximum(scores_masked - REJECTION_SCORE_MIN, 0.0)

            denom = np.sum(scores_shifted, axis=1, keepdims=True) + EPS
            weights = scores_shifted / denom

            final_probs[mask_eligible] = weights * confidence[:, None]
            residuals[mask_eligible] = 1.0 - confidence

            allocated_masked = (p_abund[mask_eligible][:, None] * final_probs[mask_eligible])

            if mask_eligible.sum() > 10:
                for i, child in enumerate(child_names):
                    if np.var(allocated_masked[:, i]) > 1e-6:
                        corr = np.corrcoef(allocated_masked[:, i], scores_masked[:, i])[0, 1]
                        qc_stats.append(
                            {
                                "parent": parent,
                                "child": child,
                                "corr_alloc_vs_score": corr,
                                "n_eligible": mask_eligible.sum(),
                            }
                        )

        mean_res = residuals[mask_eligible].mean() if mask_eligible.any() else np.nan
        print(f" -> Mean Residual: {mean_res:.2f}")

        adata.obs[f"residprob__{parent}"] = residuals
        adata.obs[f"conf__{parent}"] = 1.0 - residuals
        for i, child in enumerate(child_names):
            adata.obs[f"splitprob__{parent}__{child}"] = final_probs[:, i]

        ab[parent] = p_abund * residuals
        for i, child in enumerate(child_names):
            if child not in ab.columns:
                ab[child] = 0.0
            ab[child] += (p_abund * final_probs[:, i])

    return ab, pd.DataFrame(qc_stats)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    slides = sorted(DECONV_DIR.glob("*_deconv.h5ad"))
    if not slides:
        raise SystemExit(f"No *_deconv.h5ad found in {DECONV_DIR}")

    qc_list = []

    for p in slides:
        tag = p.stem.replace("_deconv", "")
        out = OUT_DIR / tag
        out.mkdir(parents=True, exist_ok=True)

        print(f"Processing {tag}...")

        a = sc.read_h5ad(p)
        ab = a.obsm.get(AB_KEY)
        if not isinstance(ab, pd.DataFrame):
            print(f"[SKIP] {p.name}: missing/invalid obsm['{AB_KEY}']")
            continue

        lib_id, sf = get_spatial_lib_and_scalefactor(a)
        img_raw = get_image(a, lib_id)

        x_full = a.obs["pxl_col_in_fullres"].to_numpy()
        y_full = a.obs["pxl_row_in_fullres"].to_numpy()

        x, y, sf_plot, img_plot = in_bounds_qc(tag, img_raw, x_full * sf, y_full * sf, x_full, y_full, sf)
        spot_s = compute_spot_s(a, lib_id, sf_plot)

        ab0 = ab.copy()
        ab0.columns = [clean_col(c) for c in ab0.columns]

        _compute_module_scores(a)
        ab_split, split_qc = _apply_splits(ab0, a)

        a.obsm[AB_KEY_OUT] = ab_split

        if not split_qc.empty:
            split_qc["slide"] = tag
            qc_list.append(split_qc)

        total = ab_split.sum(axis=1).to_numpy(dtype=float)
        ab_rel = ab_split.div(total + EPS, axis=0)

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
                "total_inferred_cells_q05_split": total,
                "dominant_cell_type_rel_split": dom,
            }
        )

        for c in picked:
            df[f"rel_{c}"] = ab_rel[c].to_numpy()

        for col in a.obs.columns:
            if "residprob__" in col or "splitprob__" in col or "conf__" in col:
                df[col] = a.obs[col].to_numpy()

        sasp = ab_rel[best_match_cols(list(ab_rel.columns), TRIAD_SASP)].sum(axis=1)
        my = ab_rel[best_match_cols(list(ab_rel.columns), TRIAD_MYELOID)].sum(axis=1)
        t = ab_rel[best_match_cols(list(ab_rel.columns), TRIAD_TCELL)].sum(axis=1)

        df["triad_score"] = robust_scale_context(sasp) + robust_scale_context(my) - robust_scale_context(t)

        pairs = neighbor_pairs(a.obs["array_row"].to_numpy(), a.obs["array_col"].to_numpy())
        if pairs.size:
            myv = my.to_numpy(dtype=float)
            neigh_my = np.zeros_like(myv)
            deg = np.zeros_like(myv)
            for i, j in pairs:
                neigh_my[i] += myv[j]
                deg[i] += 1
            df["neighbor_mean_myeloid"] = neigh_my / np.maximum(deg, 1)

        df.to_csv(out / "per_spot_summary_relative_split.tsv.gz", sep="\t", index=False, compression="gzip")
        a.write(out / f"{tag}_deconv_split.h5ad", compression="lzf")

        # -------- PLOTS --------
        plt.figure(figsize=(6, 4))
        plt.hist(total, bins=60)
        plt.title(f"{tag}: total inferred cells (split)")
        plt.tight_layout()
        plt.savefig(out / "01_total_hist_split.png", dpi=DPI)
        plt.close()

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_bg(ax, img_plot)
        sca = scatter(ax, x, y, total, f"Total inferred cells (split) ({IMG_KEY})", s=spot_s)
        plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(out / "02_total_spatial_split.png", dpi=DPI)
        plt.close()

        vc = pd.Series(dom).value_counts()
        cats = pd.Categorical(dom, categories=vc.index)

        fig, ax = plt.subplots(figsize=(6, 6))
        plot_bg(ax, img_plot)
        ax.scatter(x, y, c=cats.codes, s=spot_s, linewidths=0, alpha=ALPHA, cmap=DOMINANT_CMAP)
        ax.set_title(f"Dominant cell type (relative, split) ({IMG_KEY})")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        make_dominant_legend(ax, list(vc.index), vc, DOMINANT_CMAP, MAX_LEGEND)
        plt.tight_layout()
        plt.savefig(out / "03_dominant_spatial_split.png", dpi=DPI)
        plt.close()

        if picked:
            n = len(picked)
            ncol = 4
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
            axes = np.array(axes).reshape(-1)

            for i, c in enumerate(picked):
                ax = axes[i]
                plot_bg(ax, img_plot)
                v_rel = ab_rel[c].to_numpy()
                v_plot = rel_to_plot(v_rel)
                vmax = robust_vmax(v_plot, CLIP_Q)
                sca = scatter(
                    ax,
                    x,
                    y,
                    v_plot,
                    f"{c}\nrel log1p(v/{REL_LOG1P_SCALE:g})",
                    vmin=0.0,
                    vmax=vmax,
                    s=spot_s,
                )
                plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)

            for j in range(n, len(axes)):
                axes[j].axis("off")

            plt.tight_layout()
            plt.savefig(out / "04_selected_grid_relative_log1p_split.png", dpi=DPI)
            plt.close()

        if "triad_score" in df.columns:
            triad = df["triad_score"].to_numpy()
            vmin = float(np.quantile(triad, 0.02))
            vmax = float(np.quantile(triad, 0.98))

            fig, ax = plt.subplots(figsize=(6, 6))
            plot_bg(ax, img_plot)
            sca = scatter(
                ax,
                x,
                y,
                triad,
                "Triad score (split): robust(SASP)+robust(myeloid)-robust(T)",
                vmin=vmin,
                vmax=vmax,
                s=spot_s,
            )
            plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            plt.savefig(out / "05_triad_spatial_relative_split.png", dpi=DPI)
            plt.close()

        all_cols = list(ab_split.columns)
        sums = ab_split[all_cols].sum(axis=0)
        sorted_cols = sums.sort_values(ascending=False).index.tolist()
        n_all = len(sorted_cols)

        if n_all > 0:
            ncol_all = 5
            nrow_all = int(np.ceil(n_all / ncol_all))
            fig, axes = plt.subplots(nrow_all, ncol_all, figsize=(3.5 * ncol_all, 3.5 * nrow_all))
            axes = np.array(axes).reshape(-1)

            for i, c in enumerate(sorted_cols):
                ax = axes[i]
                plot_bg(ax, img_plot)
                v_rel = ab_rel[c].to_numpy()
                v_plot = rel_to_plot(v_rel)
                vmax = robust_vmax(v_plot, CLIP_Q)
                sca = scatter(
                    ax,
                    x,
                    y,
                    v_plot,
                    f"#{i+1}: {c}\n(Total inferred: {float(sums[c]):.2f})",
                    vmin=0.0,
                    vmax=vmax,
                    s=spot_s,
                )
                plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)

            for j in range(n_all, len(axes)):
                axes[j].axis("off")

            plt.tight_layout()
            plt.savefig(out / "06_all_celltypes_grid_sorted_split.png", dpi=DPI)
            plt.close()

        pd.Series(sorted(ab_rel.columns)).to_csv(out / "celltypes_cleaned_list_split.txt", index=False, header=False)

        print(f"[OK] {tag}: Processed {a.n_obs} spots.")

    if qc_list:
        all_qc = pd.concat(qc_list)
        all_qc.to_csv(OUT_DIR / "split_qc_correlations.csv", index=False)

        print("\n--- QC SUMMARY ---")
        print(all_qc.groupby(["parent", "child"])["corr_alloc_vs_score"].mean())

    print("[DONE]")


if __name__ == "__main__":
    main()