#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path("output10")
IN_GROUP_PER = BASE / "Group_Associations_PerSlide.tsv"
IN_GROUP_POOL = BASE / "Group_Associations_Pooled_Median.tsv"
IN_DIST_PER = BASE / "Distance_Enrichment_PerSlide.tsv"
IN_DIST_POOL = BASE / "Distance_Enrichment_Pooled_Median.tsv"

OUT_DIR = BASE / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 400

CONDS = ["CRC", "LIVER"]  
IMMUNE_TARGETS = set([
    "T_cells_CD8", "CD8_Effector", "CD8_Exhausted", "T_cells_CD4", "CD4_Conventional", "Treg",
    "NK_Cells", "B_Cells", "Plasma_Cells",
    "Macrophages_TAMs", "TAM_SPP1_ProTumor", "TAM_APC_Inflammatory", "Kupffer_Cells",
    "Monocytes", "Neutrophils", "Mast_Cells", "DC",
])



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


def summarise_iqr_group(per: pd.DataFrame, pool: pd.DataFrame, versus_group: str, metric: str) -> pd.DataFrame:
    """
    Returns rows per Condition×Target_Cell:
    median, q25, q75 from per-slide metric
    plus N_slides, pooled FDR (if available)
    """
    per = per.copy()
    pool = pool.copy()

    per = per[per["Versus_Group"] == versus_group].copy()
    pool = pool[pool["Versus_Group"] == versus_group].copy()

    g = (
        per.groupby(["Condition", "Target_Cell"], sort=False)[metric]
        .apply(lambda s: pd.to_numeric(s, errors="coerce"))
        .reset_index()
    )

    agg = (
        per.groupby(["Condition", "Target_Cell"], sort=False)
        .agg(
            median=(metric, lambda s: pd.to_numeric(s, errors="coerce").median()),
            q25=(metric, lambda s: pd.to_numeric(s, errors="coerce").quantile(0.25)),
            q75=(metric, lambda s: pd.to_numeric(s, errors="coerce").quantile(0.75)),
            N_slides=("Slide", "nunique"),
        )
        .reset_index()
    )

    fdr_col = None
    p_col = None
    if metric == "Log2FC_HighVsLow_ABS":
        if "Median_MW_FDR_ABS" in pool.columns:
            fdr_col = "Median_MW_FDR_ABS"
        if "Median_MW_P_ABS" in pool.columns:
            p_col = "Median_MW_P_ABS"

    pooled_small = pool[["Condition", "Target_Cell"] + [c for c in [fdr_col, p_col] if c and c in pool.columns]].copy()
    agg = agg.merge(pooled_small, on=["Condition", "Target_Cell"], how="left")

    if fdr_col and fdr_col in agg.columns:
        agg["FDR"] = pd.to_numeric(agg[fdr_col], errors="coerce")
    elif p_col and p_col in agg.columns:
        p = pd.to_numeric(agg[p_col], errors="coerce").values
        agg["FDR"] = bh_fdr(p)
    else:
        agg["FDR"] = np.nan

    agg["Plot_Group"] = versus_group
    agg["Metric"] = metric
    return agg


def summarise_iqr_dist(per: pd.DataFrame, pool: pd.DataFrame, ref_group: str, log2: bool = True) -> pd.DataFrame:
    """
    Returns rows per Condition×Target_Cell:
    median, q25, q75 from per-slide Dist_Enrichment_Ratio (optionally log2)
    plus N_slides and BH-FDR computed from pooled median p (if present) else BH on per-slide pooled MW_P_ABS median.
    """
    per = per.copy()
    pool = pool.copy()

    per = per[per["Ref_Group"] == ref_group].copy()
    pool = pool[pool["Ref_Group"] == ref_group].copy()

    r = pd.to_numeric(per["Dist_Enrichment_Ratio"], errors="coerce")
    if log2:
        r = np.log2(np.maximum(r, 1e-12))
        per["ratio_x"] = r
        metric = "log2(near/far)"
    else:
        per["ratio_x"] = r
        metric = "near/far"

    agg = (
        per.groupby(["Condition", "Target_Cell"], sort=False)
        .agg(
            median=("ratio_x", "median"),
            q25=("ratio_x", lambda s: s.quantile(0.25)),
            q75=("ratio_x", lambda s: s.quantile(0.75)),
            N_slides=("Slide", "nunique"),
        )
        .reset_index()
    )

    if "Median_MW_P_ABS" in pool.columns:
        pooled_p = pool[["Condition", "Target_Cell", "Median_MW_P_ABS"]].copy()
        pooled_p["Median_MW_P_ABS"] = pd.to_numeric(pooled_p["Median_MW_P_ABS"], errors="coerce")
        agg = agg.merge(pooled_p, on=["Condition", "Target_Cell"], how="left")
        agg["FDR"] = bh_fdr(agg["Median_MW_P_ABS"].values)
    else:
        agg["FDR"] = np.nan

    agg["Plot_Group"] = ref_group
    agg["Metric"] = metric
    return agg


def size_from_n(n: float) -> float:
    n = float(n) if np.isfinite(n) else 1.0
    return 20.0 + 25.0 * math.sqrt(max(n, 1.0))


def two_panel_dot_iqr(
    df: pd.DataFrame,
    title: str,
    xlab: str,
    out_prefix: str,
    order_by: str = "CRC",
    refline: float | None = None,
    fdr_alpha: tuple[float, float] = (1.0, 0.25),
):
    """
    df columns required:
      Condition, Target_Cell, median, q25, q75, N_slides, FDR
    """
    d = df.copy()
    d["median"] = pd.to_numeric(d["median"], errors="coerce")
    d["q25"] = pd.to_numeric(d["q25"], errors="coerce")
    d["q75"] = pd.to_numeric(d["q75"], errors="coerce")
    d["N_slides"] = pd.to_numeric(d["N_slides"], errors="coerce")
    d["FDR"] = pd.to_numeric(d["FDR"], errors="coerce")

    d = d.dropna(subset=["median", "q25", "q75", "Target_Cell", "Condition"])
    if d.empty:
        return

    ord_df = d[d["Condition"] == order_by].copy()
    if ord_df.empty:
        ord_df = d.copy()

    ord_df["absmed"] = ord_df["median"].abs()
    y_order = ord_df.sort_values("absmed", ascending=False)["Target_Cell"].tolist()
    y_order = [t for t in y_order if t in set(d["Target_Cell"])]
    for t in d["Target_Cell"].unique().tolist():
        if t not in y_order:
            y_order.append(t)

    y_pos = {t: i for i, t in enumerate(y_order[::-1])}
    d["y"] = d["Target_Cell"].map(y_pos)

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12.5, 0.34 * len(y_order) + 2.2), sharey=True)

    for ax, cond in zip(axes, CONDS):
        sub = d[d["Condition"] == cond].copy()
        ax.set_title(cond)

        for _, r in sub.iterrows():
            y = r["y"]
            a = fdr_alpha[0] if (np.isfinite(r["FDR"]) and r["FDR"] <= 0.05) else fdr_alpha[1]
            ax.hlines(y, r["q25"], r["q75"], lw=1.6, alpha=a)
            ax.scatter(
                r["median"], y,
                s=size_from_n(r["N_slides"]),
                alpha=a,
            )

        if refline is not None:
            ax.axvline(refline, lw=1.0, ls="--")

        ax.set_xlabel(xlab)
        ax.grid(True, axis="x", lw=0.4, alpha=0.35)

    axes[0].set_yticks([y_pos[t] for t in y_order])
    axes[0].set_yticklabels(y_order[::-1])

    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    out_png = OUT_DIR / f"{out_prefix}.png"
    fig.savefig(out_png, dpi=DPI)

    plt.close(fig)


def main() -> int:
    if not IN_GROUP_PER.exists() or not IN_GROUP_POOL.exists() or not IN_DIST_PER.exists() or not IN_DIST_POOL.exists():
        missing = [p.name for p in [IN_GROUP_PER, IN_GROUP_POOL, IN_DIST_PER, IN_DIST_POOL] if not p.exists()]
        raise SystemExit(f"Missing required input(s) in output10/: {', '.join(missing)}")

    group_per = pd.read_csv(IN_GROUP_PER, sep="\t")
    group_pool = pd.read_csv(IN_GROUP_POOL, sep="\t")
    dist_per = pd.read_csv(IN_DIST_PER, sep="\t")
    dist_pool = pd.read_csv(IN_DIST_POOL, sep="\t")
    caf_group = summarise_iqr_group(group_per, group_pool, versus_group="CAF", metric="Log2FC_HighVsLow_ABS")
    two_panel_dot_iqr(
        caf_group,
        title="CAF compartment associations (High vs Low) across slides",
        xlab="Median log2FC (ABS, high vs low CAF) with IQR across slides",
        out_prefix="Fig_CAF_Group_Log2FC_TwoPanel",
        order_by="CRC",
        refline=0.0,
    )

    caf_icaf = summarise_iqr_dist(dist_per, dist_pool, ref_group="CAF_iCAF", log2=True)
    two_panel_dot_iqr(
        caf_icaf,
        title="Adjacency enrichment near iCAF anchors across slides",
        xlab="Median log2(near/far ratio) with IQR across slides",
        out_prefix="Fig_CAF_iCAF_Distance_Log2Ratio_TwoPanel",
        order_by="CRC",
        refline=0.0,
    )

    tum_dist = summarise_iqr_dist(dist_per, dist_pool, ref_group="TUMOUR", log2=True)
    tum_dist = tum_dist[tum_dist["Target_Cell"].isin(IMMUNE_TARGETS)].copy()
    two_panel_dot_iqr(
        tum_dist,
        title="Immune enrichment near tumour anchors across slides",
        xlab="Median log2(near/far ratio) with IQR across slides",
        out_prefix="Fig_Tumour_Distance_ImmuneOnly_Log2Ratio_TwoPanel",
        order_by="CRC",
        refline=0.0,
    )

    tum_group = summarise_iqr_group(group_per, group_pool, versus_group="TUMOUR", metric="Log2FC_HighVsLow_ABS")
    two_panel_dot_iqr(
        tum_group,
        title="Tumour compartment associations (High vs Low) across slides",
        xlab="Median log2FC (ABS, high vs low tumour) with IQR across slides",
        out_prefix="Fig_Tumour_Group_Log2FC_TwoPanel",
        order_by="CRC",
        refline=0.0,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
