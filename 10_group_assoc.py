#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, mannwhitneyu


DECONV_DIR = Path("qc_deconv_figures_split")
OUT_DIR = Path("output10")
FIG_DIR = OUT_DIR / "figures"

AB_KEY_CANDIDATES = [
    "q05_cell_abundance_w_sf_split",
    "q05_cell_abundance_w_sf",
]

COND_RULES = [
    ("CRC", re.compile(r"(^|_)(C[0-9]+)($|_)", re.IGNORECASE)),
    ("LIVER", re.compile(r"(^|_)(L[0-9]+)($|_)", re.IGNORECASE)),
]


GROUPS = {
    "TUMOUR": [
        "Tumor_CRC",
        "Normal_Colon_Epith",
        "Hepatocytes",
        "Cholangiocytes",
        "Tumor",
        "Epithelial",
    ],
    "CAF": [
        "Fibroblasts_CAF",  
        "CAF_myCAF",
        "CAF_iCAF",
        "CAF_ECM_Remodeling",
    ],
    "MYELOID": [
        "Macrophages_TAMs",  
        "TAM_SPP1_ProTumor",
        "TAM_APC_Inflammatory",
        "Kupffer_Cells",
        "Monocytes",
        "Neutrophils",
        "Mast_Cells",
        "DC",
    ],
    "LYMPHOID": [
        "T_cells_CD8",
        "CD8_Effector",
        "CD8_Exhausted",
        "T_cells_CD4",
        "CD4_Conventional",
        "Treg",
        "NK_Cells",
        "B_Cells",
        "Plasma_Cells",
    ],
    "VASCULAR": [
        "Endothelial_Vascular",
        "Endothelial_Angiogenic",
        "Endothelial_Inflammatory",
        "LSECs",
        "Pericytes_SMC",
        "Lymphatic_Endothelium",
    ],
}

DISTANCE_TARGETS = {
    "TUMOUR": GROUPS["TUMOUR"],
    "CAF_myCAF": ["CAF_myCAF"],
    "CAF_iCAF": ["CAF_iCAF"],
    "TAM_SPP1": ["TAM_SPP1_ProTumor"],
    "CD8_Exhausted": ["CD8_Exhausted"],
}

PARENT_CHILD = {
    "Fibroblasts_CAF": ["CAF_myCAF", "CAF_iCAF", "CAF_ECM_Remodeling"],
    "Macrophages_TAMs": ["TAM_SPP1_ProTumor", "TAM_APC_Inflammatory"],
}

IGNORE_COLS = {
    "unknown",
    "lowq",
    "artifact",
    "erythrocytes",
    "platelets",
    "nan",
    "doublets",
}


Q_HI = 0.75
Q_LO = 0.25
MIN_HIGH = 20
MIN_LOW = 20

MIN_TARGET_MEAN_ABS = 0.05
MIN_GROUP_MEAN_ABS = 0.05
MIN_PAIR_MEAN_ABS = 0.05

ABS_ANCHOR_MIN = 0.2
MIN_ANCHOR_N = 30

NEAR_Q = 0.10
FAR_Q = 0.90
MIN_NEAR = 50
MIN_FAR = 50

DPI = 300
TOPN = 15


def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def clean_col(c: str) -> str:
    c = str(c)
    c = re.sub(r"^q05_?cell_abundance_w_sf(_split)?_?", "", c)
    c = re.sub(r"^means_per_cluster_mu_fg_?", "", c)
    return c.strip()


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


def get_in_tissue_mask(adata) -> np.ndarray:
    for key in ("in_tissue", "in_tissue_0", "in_tissue1"):
        if key in adata.obs.columns:
            x = adata.obs[key].to_numpy()
            if np.issubdtype(x.dtype, np.number):
                return x.astype(int) == 1
            return pd.Series(x).astype(str).str.strip().isin({"1", "True", "true"}).to_numpy()

    for key in adata.obs.columns:
        if "in_tissue" in str(key).lower():
            x = adata.obs[key].to_numpy()
            if np.issubdtype(x.dtype, np.number):
                return x.astype(int) == 1
            return pd.Series(x).astype(str).str.strip().isin({"1", "True", "true"}).to_numpy()

    return np.ones(adata.n_obs, dtype=bool)


def get_spatial_coords(adata) -> pd.DataFrame | None:
    if "spatial" in adata.obsm:
        xy = adata.obsm["spatial"]
    elif "X_spatial" in adata.obsm:
        xy = adata.obsm["X_spatial"]
    else:
        return None

    xy = np.asarray(xy)
    if xy.ndim != 2 or xy.shape[1] < 2:
        return None

    return pd.DataFrame(xy[:, :2], index=adata.obs_names, columns=["x", "y"])


def rel_abundance(df: pd.DataFrame) -> pd.DataFrame:
    x = df.to_numpy(dtype=float)
    denom = x.sum(axis=1)
    denom[denom == 0] = 1.0
    return pd.DataFrame(x / denom[:, None], index=df.index, columns=df.columns)


def clr(df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    x = df.to_numpy(dtype=float) + eps
    gm = np.exp(np.log(x).mean(axis=1))
    return pd.DataFrame(np.log(x / gm[:, None]), index=df.index, columns=df.columns)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = p.size
    out = np.full(n, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return out

    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=float)

    q = pv[order] * m / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)

    tmp = np.empty(m, dtype=float)
    tmp[order] = q
    out[ok] = tmp
    return out


def resolve_group_cols(df_cols: list[str], group_cols: list[str]) -> list[str]:
    valid = [c for c in group_cols if c in df_cols]
    if not valid:
        return []

    valid_set = set(valid)
    for parent, kids in PARENT_CHILD.items():
        if parent in valid_set:
            if any(k in valid_set for k in kids):
                valid = [c for c in valid if c != parent]
                valid_set = set(valid)
    return valid


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 3 or y.size < 3:
        return (np.nan, np.nan)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return (np.nan, np.nan)
    rho, p = spearmanr(x, y)
    return (float(rho) if np.isfinite(rho) else np.nan, float(p) if np.isfinite(p) else np.nan)


def mw_p(a: np.ndarray, b: np.ndarray) -> float:
    try:
        if a.size < 3 or b.size < 3:
            return np.nan
        if np.all(a == a[0]) and np.all(b == b[0]) and a[0] == b[0]:
            return np.nan
        stat = mannwhitneyu(a, b, alternative="two-sided")
        p = float(stat.pvalue)
        return p if np.isfinite(p) else np.nan
    except Exception:
        return np.nan



def calculate_group_metrics_abs_and_rel(df_abs, df_rel, group_name, group_cols, cond, stem):
    cols_abs = resolve_group_cols(list(df_abs.columns), group_cols)
    cols_rel = resolve_group_cols(list(df_rel.columns), group_cols)
    if not cols_abs or not cols_rel:
        return None

    group_abs = df_abs[cols_abs].sum(axis=1)
    group_rel = df_rel[cols_rel].sum(axis=1)

    if group_abs.mean() < MIN_GROUP_MEAN_ABS:
        return None

    hi = group_abs.quantile(Q_HI)
    lo = group_abs.quantile(Q_LO)

    mask_high = group_abs >= hi
    mask_low = group_abs <= lo

    if mask_high.sum() < MIN_HIGH or mask_low.sum() < MIN_LOW:
        return None

    keep = mask_high | mask_low

    sub_abs = df_abs.loc[keep].copy()
    sub_log = np.log1p(sub_abs.to_numpy(dtype=float))
    sub_log_df = pd.DataFrame(sub_log, index=sub_abs.index, columns=sub_abs.columns)
    g_log = np.log1p(group_abs.loc[keep].to_numpy(dtype=float))

    sub_rel = df_rel.loc[keep].copy()
    sub_clr = clr(sub_rel)

    rows = []
    for col in sub_abs.columns:
        cl = col.lower()
        if cl in IGNORE_COLS or col in cols_abs:
            continue
        if df_abs[col].mean() < MIN_TARGET_MEAN_ABS:
            continue

        rho_abs, p_abs = safe_spearman(sub_log_df[col].values, g_log)
        rho_clr, p_clr = safe_spearman(
            sub_clr[col].values,
            np.log1p(group_rel.loc[keep].values + 1e-6),
        )

        a_hi = df_abs.loc[mask_high, col].values
        a_lo = df_abs.loc[mask_low, col].values
        mu_hi = np.mean(a_hi) if a_hi.size else np.nan
        mu_lo = np.mean(a_lo) if a_lo.size else np.nan

        fc = np.nan
        if np.isfinite(mu_hi) and np.isfinite(mu_lo):
            fc = np.log2(max(mu_hi, 1e-12) / max(mu_lo, 1e-12))

        p_mw = mw_p(a_hi, a_lo)

        rows.append(
            {
                "Condition": cond,
                "Slide": stem,
                "Versus_Group": group_name,
                "Target_Cell": col,
                "Group_Mean_ABS": group_abs.mean(),
                "Group_Mean_REL": group_rel.mean(),
                "High_n": int(mask_high.sum()),
                "Low_n": int(mask_low.sum()),
                "Mean_In_High_ABS": mu_hi,
                "Mean_In_Low_ABS": mu_lo,
                "Log2FC_HighVsLow_ABS": fc,
                "MW_P_ABS": p_mw,
                "Spearman_Rho_LogABS": rho_abs,
                "Spearman_P_LogABS": p_abs,
                "Spearman_Rho_CLR": rho_clr,
                "Spearman_P_CLR": p_clr,
            }
        )

    if not rows:
        return None

    out = pd.DataFrame(rows)
    out["MW_FDR_ABS"] = bh_fdr(out["MW_P_ABS"].values)
    out["Spearman_FDR_LogABS"] = bh_fdr(out["Spearman_P_LogABS"].values)
    out["Spearman_FDR_CLR"] = bh_fdr(out["Spearman_P_CLR"].values)
    return out


def distance_enrichment_abs(df_abs, coords, g_name, g_cols, cond, stem):
    cols = resolve_group_cols(list(df_abs.columns), g_cols)
    if not cols:
        return []

    g_abs = df_abs[cols].sum(axis=1)
    if g_abs.mean() < MIN_GROUP_MEAN_ABS:
        return []

    thr = max(g_abs.quantile(Q_HI), ABS_ANCHOR_MIN)
    mask_anchor = g_abs >= thr
    if mask_anchor.sum() < MIN_ANCHOR_N:
        return []

    tree = cKDTree(coords.loc[mask_anchor].values)
    d, _ = tree.query(coords.values, k=1)

    dn = np.quantile(d, NEAR_Q)
    dfar = np.quantile(d, FAR_Q)

    mask_near = d <= dn
    mask_far = d >= dfar

    if mask_near.sum() < MIN_NEAR or mask_far.sum() < MIN_FAR:
        return []

    gmean = df_abs.mean(axis=0)
    out = []
    for col in df_abs.columns:
        cl = col.lower()
        if cl in IGNORE_COLS or col in cols:
            continue
        if gmean[col] < MIN_PAIR_MEAN_ABS:
            continue

        mu_near = df_abs.loc[mask_near, col].mean()
        mu_far = df_abs.loc[mask_far, col].mean()
        glob = gmean[col] + 1e-12
        ratio = (mu_near + 1e-12) / (mu_far + 1e-12)
        p_mw = mw_p(df_abs.loc[mask_near, col].values, df_abs.loc[mask_far, col].values)

        out.append(
            {
                "Condition": cond,
                "Slide": stem,
                "Ref_Group": g_name,
                "Target_Cell": col,
                "Anchor_Thr": thr,
                "Anchor_n": int(mask_anchor.sum()),
                "Near_q": NEAR_Q,
                "Far_q": FAR_Q,
                "Near_n": int(mask_near.sum()),
                "Far_n": int(mask_far.sum()),
                "Mean_Near_ABS": mu_near,
                "Mean_Far_ABS": mu_far,
                "Global_Mean_ABS": glob,
                "Enrich_Near": (mu_near + 1e-12) / glob,
                "Enrich_Far": (mu_far + 1e-12) / glob,
                "Dist_Enrichment_Ratio": ratio,
                "MW_P_ABS": p_mw,
            }
        )

    if not out:
        return []

    df = pd.DataFrame(out)
    df["MW_FDR_ABS"] = bh_fdr(df["MW_P_ABS"].values)
    return df.to_dict(orient="records")


def plot_bar_top_bottom(df, value_col, label_col, title, out_png, n=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if df.empty or value_col not in df.columns or label_col not in df.columns:
        return

    d = df[[label_col, value_col]].dropna().copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    if d.empty:
        return

    d = d.sort_values(value_col, ascending=False)
    top = d.head(n)
    bot = d.tail(n).sort_values(value_col, ascending=True)
    tb = pd.concat([top, bot], axis=0).drop_duplicates(subset=[label_col])
    tb = tb.sort_values(value_col, ascending=True)

    plt.figure(figsize=(9, 7))
    plt.barh(tb[label_col], tb[value_col])
    plt.axvline(0, color="k", lw=0.8)
    plt.title(title)
    plt.xlabel(value_col)
    plt.tight_layout()
    plt.savefig(out_png, dpi=DPI)
    plt.close()


def plot_distance_ratio(df, title, out_png, n=15, smallest=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.copy()
    d["Dist_Enrichment_Ratio"] = pd.to_numeric(d["Dist_Enrichment_Ratio"], errors="coerce")
    d = d.dropna(subset=["Dist_Enrichment_Ratio", "Target_Cell"])
    if d.empty:
        return

    d = d.sort_values("Dist_Enrichment_Ratio", ascending=smallest).head(n)

    plt.figure(figsize=(9, 7))
    plt.barh(d["Target_Cell"], d["Dist_Enrichment_Ratio"])
    plt.axvline(1.0, color="k", lw=0.8, ls="--")
    plt.title(title)
    plt.xlabel("Dist_Enrichment_Ratio (near / far)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=DPI)
    plt.close()



def main() -> int:
    ensure_dirs()

    # UPDATED: Recursive glob for split files
    slides = sorted(DECONV_DIR.rglob("*_deconv_split.h5ad"))

    run_rows = []
    group_rows = []
    dist_rows = []

    for p in slides:
        stem = p.name.replace("_deconv_split.h5ad", "")
        cond = infer_condition(stem)

        try:
            adata = sc.read_h5ad(p)
        except Exception:
            continue

        ab_key = pick_ab_key(adata)
        if ab_key is None:
            continue

        df_abs = pd.DataFrame(adata.obsm[ab_key], index=adata.obs_names)
        df_abs.columns = [clean_col(c) for c in df_abs.columns]

        keep_cols = [c for c in df_abs.columns if c.lower() not in IGNORE_COLS]
        df_abs = df_abs.loc[:, keep_cols]

        mask_tissue = get_in_tissue_mask(adata)
        df_abs = df_abs.loc[df_abs.index[mask_tissue]].copy()

        coords = get_spatial_coords(adata)
        if coords is not None:
            coords = coords.loc[df_abs.index].copy()

        df_rel = rel_abundance(df_abs)

        run_rows.append(
            {
                "Condition": cond,
                "Slide": stem,
                "Abundance_Key": ab_key,
                "N_spots": df_abs.shape[0],
                "N_cols": df_abs.shape[1],
            }
        )

        for g_name, g_cols in GROUPS.items():
            res = calculate_group_metrics_abs_and_rel(df_abs, df_rel, g_name, g_cols, cond, stem)
            if res is not None and not res.empty:
                group_rows.append(res)

        if coords is not None and coords.shape[0] == df_abs.shape[0]:
            for g_name, g_cols in DISTANCE_TARGETS.items():
                dist_rows.extend(distance_enrichment_abs(df_abs, coords, g_name, g_cols, cond, stem))

    pd.DataFrame(run_rows).to_csv(OUT_DIR / "Run_Summary.tsv", sep="\t", index=False)

    if group_rows:
        df_groups = pd.concat(group_rows, ignore_index=True)
        df_groups.to_csv(OUT_DIR / "Group_Associations_PerSlide.tsv", sep="\t", index=False)

        def sign_consistency(x):
            x = pd.to_numeric(x, errors="coerce").dropna()
            if x.empty:
                return np.nan
            s = np.sign(x[x != 0])
            if s.empty:
                return 0.0
            return float(max((s > 0).mean(), (s < 0).mean()))

        pooled = []
        for (cond, vg, tc), sub in df_groups.groupby(["Condition", "Versus_Group", "Target_Cell"], sort=False):
            pooled.append(
                {
                    "Condition": cond,
                    "Versus_Group": vg,
                    "Target_Cell": tc,
                    "N_slides": int(sub["Slide"].nunique()),
                    "Median_Log2FC_HighVsLow_ABS": sub["Log2FC_HighVsLow_ABS"].median(),
                    "Median_Spearman_Rho_LogABS": sub["Spearman_Rho_LogABS"].median(),
                    "Median_Spearman_Rho_CLR": sub["Spearman_Rho_CLR"].median(),
                    "SignCons_Log2FC_ABS": sign_consistency(sub["Log2FC_HighVsLow_ABS"]),
                    "Median_MW_P_ABS": sub["MW_P_ABS"].median(),
                    "Median_MW_FDR_ABS": sub["MW_FDR_ABS"].median(),
                }
            )

        df_pool = pd.DataFrame(pooled)
        df_pool.to_csv(OUT_DIR / "Group_Associations_Pooled_Median.tsv", sep="\t", index=False)

        for (cond, vg), sub in df_pool.groupby(["Condition", "Versus_Group"], sort=False):
            s = sub.dropna(subset=["Median_Log2FC_HighVsLow_ABS"]).copy()
            if s.empty:
                continue
            s = s.sort_values(
                ["SignCons_Log2FC_ABS", "Median_Log2FC_HighVsLow_ABS"],
                ascending=[False, False],
            )
            plot_bar_top_bottom(
                s,
                "Median_Log2FC_HighVsLow_ABS",
                "Target_Cell",
                f"{cond} | {vg} High vs Low (Median Log2FC ABS)",
                FIG_DIR / f"Fig_{vg}_{cond}_MedianLog2FC_ABS.png",
                n=TOPN,
            )

    if dist_rows:
        df_dist = pd.DataFrame(dist_rows)
        df_dist.to_csv(OUT_DIR / "Distance_Enrichment_PerSlide.tsv", sep="\t", index=False)

        pooled = []
        for (cond, ref, tc), sub in df_dist.groupby(["Condition", "Ref_Group", "Target_Cell"], sort=False):
            pooled.append(
                {
                    "Condition": cond,
                    "Ref_Group": ref,
                    "Target_Cell": tc,
                    "N_slides": int(sub["Slide"].nunique()),
                    "Median_Dist_Enrichment_Ratio": sub["Dist_Enrichment_Ratio"].median(),
                    "Median_MW_P_ABS": sub["MW_P_ABS"].median(),
                }
            )

        df_pool = pd.DataFrame(pooled)
        df_pool.to_csv(OUT_DIR / "Distance_Enrichment_Pooled_Median.tsv", sep="\t", index=False)

        for (cond, ref), sub in df_pool.groupby(["Condition", "Ref_Group"], sort=False):
            s = sub.dropna(subset=["Median_Dist_Enrichment_Ratio"]).copy()
            if s.empty:
                continue
            plot_distance_ratio(
                s.rename(columns={"Median_Dist_Enrichment_Ratio": "Dist_Enrichment_Ratio"}),
                f"{cond} | Near {ref} (Median ratio, ABS anchors)",
                FIG_DIR / f"Fig_Dist_{ref}_{cond}_MedianNear.png",
                n=TOPN,
                smallest=False,
            )

    return 0


if __name__ == "__main__":
    main()
