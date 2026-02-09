#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
import re

import numpy as np
import pandas as pd
import scanpy as sc
import statsmodels.api as sm
from scipy.stats import spearmanr, zscore

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_cancer_programmes")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_CELLS_PER_SPOT = 5.0

PROGRAMMES = {
    "Proliferation": ["MKI67", "TOP2A", "PCNA", "TYMS", "HMGB2"],
    "EMT_Invasion": ["VIM", "FN1", "ZEB1", "ITGA5", "SNAI2"],
    "Hypoxia_Metabolic": ["CA9", "LDHA", "SLC2A1", "VEGFA", "BNIP3"],
    "ISR_Stress": ["ATF4", "DDIT3", "HSPA5", "XBP1", "HMOX1"],
    "DNA_Damage": ["GADD45A", "RAD51", "BRCA1", "TP53BP1"],
    "Stemness": ["LGR5", "OLFM4", "SOX4", "PROM1", "EPCAM"],
    "Antigen_Presentation": ["HLA-A", "HLA-B", "B2M", "TAP1", "TAP2"],
    "IFN_Gamma_Response": ["STAT1", "CXCL9", "CXCL10", "IRF1", "IFNG"],
    "TNF_NFkB_Inflam": ["TNF", "IL1B", "NFKBIA", "CXCL8", "CCL2"],
    "Immune_Evasion": ["CD274", "IDO1", "LGALS9"],
}

TUMOUR_KEYWORDS = ["Tumor", "Epithelial", "Cholangiocyte", "Hepatocyte", "CRC", "Adeno"]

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
    totals = df_abund.sum(axis=1)
    mask = totals > MIN_CELLS_PER_SPOT
    if mask.sum() < 20:
        return None

    df_valid = df_abund.loc[mask].copy()
    totals_valid = totals.loc[mask].copy()
    totals_valid[totals_valid == 0] = 1.0
    return df_valid.div(totals_valid, axis=0)


def is_tumour_cell(cell_type: str) -> bool:
    return any(k.lower() in cell_type.lower() for k in TUMOUR_KEYWORDS)


def process_slide(fpath: Path):
    tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
    cond = infer_condition(tag)
    if cond == "Other":
        return None

    try:
        adata = sc.read_h5ad(fpath)
    except Exception:
        return None

    if "log1p" not in adata.uns and np.max(adata.X) > 50:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    df_abund = get_abundances(adata)
    if df_abund is None:
        return None

    df_props = normalize_to_proportions(df_abund)
    if df_props is None:
        return None

    adata = adata[df_props.index].copy()

    tumour_cols = [c for c in df_props.columns if is_tumour_cell(c)]
    if tumour_cols:
        total_tumour_prop = df_props[tumour_cols].sum(axis=1).values
    else:
        total_tumour_prop = np.zeros(len(df_props))

    if np.std(total_tumour_prop) > 1e-6:
        tumour_z = zscore(total_tumour_prop)
    else:
        tumour_z = total_tumour_prop

    prog_scores = pd.DataFrame(index=adata.obs_names)
    for prog, genes in PROGRAMMES.items():
        valid = [g for g in genes if g in adata.var_names]
        if len(valid) > 0:
            sc.tl.score_genes(adata, valid, score_name=prog, use_raw=False)
            raw = adata.obs[prog].values
            if np.std(raw) > 1e-6:
                prog_scores[prog] = zscore(raw)
            else:
                prog_scores[prog] = 0.0
        else:
            prog_scores[prog] = np.nan

    df_cells_z = df_props.apply(zscore).fillna(0.0)

    slide_results = []

    for prog in PROGRAMMES.keys():
        if prog not in prog_scores or np.all(np.isnan(prog_scores[prog].values)):
            continue

        y = prog_scores[prog].values

        thresh_hi = np.percentile(y, 80)
        thresh_lo = np.percentile(y, 20)
        mask_hi = y >= thresh_hi
        mask_lo = y <= thresh_lo

        for cell in df_props.columns:
            x_raw = df_props[cell].values
            x_z = df_cells_z[cell].values

            if np.std(x_raw) == 0:
                rho = 0.0
            else:
                rho, _ = spearmanr(y, x_raw)
                if np.isnan(rho):
                    rho = 0.0

            beta_c = np.nan
            try:
                if is_tumour_cell(cell):
                    X = sm.add_constant(x_z)
                    model = sm.OLS(y, X).fit()
                    beta_c = model.params[1]
                else:
                    X = np.column_stack((np.ones(len(y)), x_z, tumour_z))
                    model = sm.OLS(y, X).fit()
                    beta_c = model.params[1]
            except Exception:
                pass

            if mask_hi.sum() > 0 and mask_lo.sum() > 0:
                delta = float(np.mean(x_raw[mask_hi]) - np.mean(x_raw[mask_lo]))
            else:
                delta = 0.0

            slide_results.append(
                {
                    "Slide": tag,
                    "Condition": cond,
                    "Programme": prog,
                    "CellType": cell,
                    "Spearman_R": float(rho),
                    "Beta_Controlled": float(beta_c) if np.isfinite(beta_c) else np.nan,
                    "Delta_HiLo": float(delta),
                }
            )

    return slide_results


def main():
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No files found.")

    print(f"[INIT] Processing {len(files)} slides...")

    all_results = []
    for f in files:
        res = process_slide(f)
        if res:
            all_results.extend(res)
            print(f" [OK] {f.name}")
        else:
            print(f" [SKIP] {f.name}")

    df = pd.DataFrame(all_results)
    if df.empty:
        sys.exit("[FATAL] No results generated.")

    df.to_csv(OUT_DIR / "raw_per_slide_metrics.csv", index=False)

    print("[PROCESS] Aggregating & Scoring...")
    grouped = df.groupby(["Condition", "Programme", "CellType"])

    summary = (
        grouped.agg(
            Mean_Spearman_R=("Spearman_R", "mean"),
            Mean_Beta_Controlled=("Beta_Controlled", "mean"),
            Mean_Delta=("Delta_HiLo", "mean"),
            N_Slides=("Slide", "count"),
        )
        .reset_index()
    )

    def calc_consistency(g: pd.DataFrame) -> float:
        mean_r = float(np.nanmean(g["Spearman_R"].values))
        if abs(mean_r) < 1e-9 or not np.isfinite(mean_r):
            return 0.0
        signs = np.sign(pd.to_numeric(g["Spearman_R"], errors="coerce").fillna(0.0).values)
        return float((signs == np.sign(mean_r)).mean())

    try:
        consistency = grouped.apply(calc_consistency, include_groups=False).reset_index(name="Consistency")
    except TypeError:
        consistency = grouped.apply(calc_consistency).reset_index(name="Consistency")

    summary = pd.merge(summary, consistency, on=["Condition", "Programme", "CellType"], how="left")

    safe_beta = summary["Mean_Beta_Controlled"].fillna(summary["Mean_Spearman_R"])
    summary["Strength_Score"] = (
        summary["Mean_Spearman_R"].abs()
        * summary["Consistency"].fillna(0.0)
        * (0.5 + 0.5 * safe_beta.abs())
    )

    summary = summary.sort_values(["Condition", "Programme", "Strength_Score"], ascending=[True, True, False])

    summary.to_csv(OUT_DIR / "cancer_programme_celltype_colocalisation.tsv", sep="\t", index=False)

    print("[PROCESS] Ranking top 10 cell types per programme...")
    top_per_prog = []
    for cond in summary["Condition"].unique():
        cond_df = summary[summary["Condition"] == cond]
        for prog in cond_df["Programme"].unique():
            prog_df = cond_df[cond_df["Programme"] == prog]
            top = prog_df.nlargest(10, "Strength_Score")
            top_per_prog.append(top)

    df_top10 = pd.concat(top_per_prog, ignore_index=True) if top_per_prog else pd.DataFrame()
    df_top10.to_csv(OUT_DIR / "top10_celltypes_per_programme.tsv", sep="\t", index=False)
    print(f"[DONE] Saved TSV: {OUT_DIR}/top10_celltypes_per_programme.tsv")

    print("[VISUAL] Generating heatmaps...")
    for cond in summary["Condition"].unique():
        sub = summary[summary["Condition"] == cond]
        pivot = sub.pivot(index="Programme", columns="CellType", values="Mean_Spearman_R")

        keep_cols = pivot.columns[pivot.abs().max() > 0.15]
        pivot = pivot[keep_cols]
        if pivot.empty:
            continue

        plt.figure(figsize=(14, 8))
        sns.heatmap(
            pivot,
            cmap="RdBu_r",
            center=0,
            vmin=-0.6,
            vmax=0.6,
            annot=False,
            linewidths=0.5,
            cbar_kws={"label": "Mean Spearman R"},
        )
        plt.title(f"{cond}: Cancer Programme Co-Localisation", fontsize=16)
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"Heatmap_{cond}.png", dpi=300)
        plt.close()

    print("[VISUAL] Generating dot plots...")
    top3_per_prog = []
    for cond in summary["Condition"].unique():
        cond_df = summary[summary["Condition"] == cond]
        for prog in cond_df["Programme"].unique():
            top3_per_prog.append(cond_df[cond_df["Programme"] == prog].nlargest(3, "Strength_Score"))

    df_dot = pd.concat(top3_per_prog, ignore_index=True) if top3_per_prog else pd.DataFrame()
    if not df_dot.empty:
        df_dot["Pair"] = df_dot["Programme"] + " : " + df_dot["CellType"]
        df_dot = df_dot.sort_values(["Condition", "Programme", "Strength_Score"], ascending=[True, True, True])

        plt.figure(figsize=(10, len(df_dot) * 0.25 + 2))
        sns.scatterplot(
            data=df_dot,
            y="Pair",
            x="Mean_Spearman_R",
            hue="Condition",
            size="Consistency",
            sizes=(20, 150),
            palette={"CRC": "#EE4C97", "CRLM": "#0073C2"},
        )
        plt.axvline(0, color="gray", linestyle="--")
        plt.title("Top 3 Cell Associations per Programme", fontsize=14)
        plt.xlabel("Mean Spearman Correlation")
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "Dotplot_Top3_Associations.png", dpi=300)
        plt.close()

    print("[COMPLETE] All analyses finished.")


if __name__ == "__main__":
    main()
