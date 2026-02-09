#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
import re

import numpy as np
import pandas as pd
import scanpy as sc

from scipy import sparse
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

try:
    import gseapy as gp  
    HAS_GSEAPY = True
except Exception:
    HAS_GSEAPY = False


INPUT_DIRS = [
    Path("qc_deconv_figures_split"),
    Path("h5ad_spatial_deconv"),
]

OUT_DIR = Path("analysis_DE_Enrichment")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_COUNTS_PER_SPOT = 100
MIN_SPOTS_PER_GROUP = 30
MIN_CELL_PREVALENCE = 0.05  
PCT_HIGH = 75
PCT_LOW = 25
FDR_THRESHOLD = 0.05
LOGFC_THRESHOLD = 0.25 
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

HALLMARK_GENES = {
    "HM_Glycolysis": ["PGK1", "ENO1", "LDHA", "GAPDH", "HK1", "PKM", "ALDOA", "SLC2A1"],
    "HM_Hypoxia": ["VEGFA", "CA9", "ADM", "NDRG1", "ENO1", "LDHA", "PGK1"],
    "HM_Apoptosis": ["CASP3", "CASP8", "BAX", "BAK1", "FAS", "CDKN1A"],
    "HM_E2F_Targets": ["MKI67", "TOP2A", "TYMS", "PCNA", "MCM6", "MCM4"],
    "HM_EMT": ["VIM", "FN1", "CDH2", "ZEB1", "SNAI2", "COL1A1", "COL1A2"],
    "HM_Inflam_Response": ["CXCL8", "IL6", "IL1B", "CCL2", "NFKB1", "RELA"],
    "HM_Interferon_Gamma": ["IFNG", "STAT1", "CXCL9", "CXCL10", "HLA-DRA", "IDO1"],
    "HM_TNFA_Signaling": ["TNF", "NFKBIA", "JUNB", "IL1B", "CCL20", "CXCL2"],
    "HM_Angiogenesis": ["VEGFA", "KDR", "FLT1", "ANGPT2", "PECAM1"],
    "HM_Oxidative_Phosphorylation": ["COX5A", "ATP5F1A", "CYC1", "UQCRQ"],
    "HM_P53_Pathway": ["CDKN1A", "GADD45A", "MDM2", "BAX"],
    "HM_DNA_Repair": ["RAD51", "MLH1", "MSH2", "XRCC1"],
    "HM_KRAS_Signaling": ["MAPK1", "MAP2K1", "DUSP6", "MYC"],
}


def clean_col(c: str) -> str:
    c = re.sub(r"^q05_?cell_abundance_w_sf_", "", str(c))
    c = re.sub(r"^means_per_cluster_mu_fg_", "", c)
    return c.strip()


def infer_condition(slide_name: str) -> str:
    if re.search(r"(^|_)C[0-9]+", slide_name, re.IGNORECASE):
        return "CRC"
    if re.search(r"(^|_)L[0-9]+", slide_name, re.IGNORECASE):
        return "CRLM"
    return "Other"


def find_h5ad_files(dirs: list[Path]) -> list[Path]:
    candidates: dict[str, list[Path]] = {}
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.h5ad")):
            stem = p.stem.replace("_deconv_split", "").replace("_deconv", "")
            candidates.setdefault(stem, []).append(p)

    final_files: list[Path] = []
    for stem, paths in candidates.items():
        if len(paths) == 1:
            final_files.append(paths[0])
        else:
            split = [x for x in paths if "split" in str(x).lower()]
            final_files.append(split[0] if split else paths[0])

    return sorted(final_files)


def get_abundances_robust(adata) -> pd.DataFrame | None:
    keys = ["q05_cell_abundance_w_sf_split", "q05_cell_abundance_w_sf"]
    for k in keys:
        if k not in adata.obsm:
            continue

        data = adata.obsm[k]

        if isinstance(data, pd.DataFrame):
            df = data.copy()
            df.columns = [clean_col(c) for c in df.columns]
            return df

        cols = None
        if f"{k}_names" in adata.uns:
            cols = adata.uns[f"{k}_names"]
        elif "cell_type_names" in adata.uns:
            cols = adata.uns["cell_type_names"]
        elif isinstance(adata.uns.get("mod", None), dict) and "factor_names" in adata.uns["mod"]:
            cols = adata.uns["mod"]["factor_names"]

        if cols is None:
            continue

        if sparse.issparse(data):
            data = data.toarray()

        if len(cols) != data.shape[1]:
            continue

        df = pd.DataFrame(data, index=adata.obs_names, columns=cols)
        df.columns = [clean_col(c) for c in df.columns]
        return df

    return None


def _x_max(adata) -> float:
    if sparse.issparse(adata.X):
        return float(adata.X.data.max()) if adata.X.nnz > 0 else 0.0
    if getattr(adata.X, "size", 0) == 0:
        return 0.0
    return float(np.max(adata.X))


def _looks_like_counts(adata) -> bool:
    """
    Heuristic:
      - counts often have max >> 30
      - log1p-normalised typically max ~ 8-12
    """
    mx = _x_max(adata)
    if mx >= 30:
        return True
    try:
        if sparse.issparse(adata.X):
            sample = adata.X.data
        else:
            sample = np.asarray(adata.X).ravel()
        if sample.size > 0:
            samp = sample[:: max(1, sample.size // 20000)]
            frac = np.mean(np.isclose(samp, np.round(samp), atol=1e-6))
            if mx >= 15 and frac > 0.95:
                return True
    except Exception:
        pass
    return False


def ensure_log1p_for_de(adata) -> "sc.AnnData":
    """
    Make sure DE runs on log-normalised expression without double-logging.

    Priority:
      1) If a plausible raw counts layer exists, use it and log-normalise.
      2) Else if X looks like counts, log-normalise X.
      3) Else assume X is already log-normalised; leave it alone.
    """
    if "counts" in adata.layers:
        orig_X = adata.X
        adata.X = adata.layers["counts"]
        if _looks_like_counts(adata):
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)
            adata.uns.setdefault("log1p", {"base": None})
            return adata
        adata.X = orig_X

    if _looks_like_counts(adata):
        if "counts" not in adata.layers:
            try:
                adata.layers["counts"] = adata.X.copy()
            except Exception:
                adata.layers["counts"] = adata.X
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata.uns.setdefault("log1p", {"base": None})
        return adata

    return adata


def run_offline_ora(target_genes: list[str], background_genes: list[str], gene_sets: dict[str, list[str]]) -> pd.DataFrame:
    if not target_genes:
        return pd.DataFrame()

    bg_set = set(background_genes)
    target_set = set(target_genes).intersection(bg_set)

    n_target = len(target_set)
    n_bg = len(bg_set)
    if n_target < 3 or n_bg < 50:
        return pd.DataFrame()

    results = []
    for pathway, genes in gene_sets.items():
        path_set = set(genes).intersection(bg_set)
        if len(path_set) < 2:
            continue

        overlap = target_set.intersection(path_set)
        a = len(overlap)
        if a == 0:
            continue

        b = n_target - a
        c = len(path_set) - a
        d = (n_bg - n_target) - c
        if min(a, b, c, d) < 0:
            continue

        odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        results.append(
            {
                "Pathway": pathway,
                "P_Value": float(pval),
                "Odds_Ratio": float(odds) if np.isfinite(odds) else np.nan,
                "Overlap": int(a),
                "Gene_Count": int(len(path_set)),
            }
        )

    if not results:
        return pd.DataFrame()

    res_df = pd.DataFrame(results)
    _, fdr, _, _ = multipletests(res_df["P_Value"].values, method="fdr_bh")
    res_df["FDR"] = fdr
    return res_df.sort_values("FDR")


def run_online_enrichr(gene_list: list[str]) -> pd.DataFrame:
    if not HAS_GSEAPY or not gene_list:
        return pd.DataFrame()

    try:
        enr = gp.enrichr(
            gene_list=gene_list,
            gene_sets=["MSigDB_Hallmark_2020", "KEGG_2021_Human"],
            organism="human",
            outdir=None,
            no_plot=True,
        )
        if not hasattr(enr, "results") or enr.results is None:
            return pd.DataFrame()

        df = enr.results.copy()

        rename_map = {
            "Adjusted P-value": "FDR",
            "Term": "Pathway",
            "Gene_set": "Database",
            "Odds Ratio": "Odds_Ratio",
            "Combined Score": "Combined_Score",
        }
        for k, v in rename_map.items():
            if k in df.columns:
                df = df.rename(columns={k: v})

        need = {"Database", "Pathway", "FDR"}
        if not need.issubset(df.columns):
            return pd.DataFrame()

        df = df[pd.to_numeric(df["FDR"], errors="coerce") < 0.05].copy()

        keep = [c for c in ["Database", "Pathway", "FDR", "Odds_Ratio", "Combined_Score", "Overlap", "Genes"] if c in df.columns]
        return df[keep] if keep else pd.DataFrame()

    except Exception:
        return pd.DataFrame()


def analyze_slide(fpath: Path):
    tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
    cond = infer_condition(tag)

    try:
        adata = sc.read_h5ad(fpath)
    except Exception:
        return [], []

    if "total_counts" not in adata.obs:
        if sparse.issparse(adata.X):
            adata.obs["total_counts"] = np.ravel(adata.X.sum(axis=1))
        else:
            adata.obs["total_counts"] = np.sum(adata.X, axis=1)

    adata = adata[adata.obs["total_counts"].to_numpy(dtype=float) > MIN_COUNTS_PER_SPOT].copy()
    if adata.n_obs < 100:
        return [], []

    adata = ensure_log1p_for_de(adata)

    bg_genes = list(map(str, adata.var_names))

    features_df = pd.DataFrame(index=adata.obs_names)
    feature_types: dict[str, str] = {}

    for prog, genes in PROGRAMMES.items():
        valid = [g for g in genes if g in adata.var_names]
        if len(valid) > 2:
            sc.tl.score_genes(adata, valid, score_name=prog, use_raw=False)
            features_df[prog] = adata.obs[prog].values
            feature_types[prog] = "Programme"

    df_abund = get_abundances_robust(adata)
    if df_abund is not None:
        df_abund = df_abund.loc[features_df.index].copy()
        prevalence = (df_abund.to_numpy(dtype=float) > 0).mean(axis=0)
        keep_mask = prevalence >= MIN_CELL_PREVALENCE
        keep_cols = df_abund.columns[keep_mask].tolist()
        for ct in keep_cols:
            features_df[ct] = df_abund[ct].to_numpy(dtype=float)
            feature_types[ct] = "CellType"

    if features_df.shape[1] == 0:
        return [], []

    de_list: list[dict] = []
    enrich_list: list[dict] = []

    for feat in features_df.columns:
        vals = features_df[feat].to_numpy(dtype=float)
        if not np.isfinite(vals).any():
            continue

        hi = float(np.percentile(vals, PCT_HIGH))
        lo = float(np.percentile(vals, PCT_LOW))
        if hi <= lo:
            continue

        grp = np.full(vals.shape[0], "Mid", dtype=object)
        grp[vals >= hi] = "High"
        grp[vals <= lo] = "Low"
        adata.obs["DE_Group"] = pd.Categorical(grp, categories=["Low", "Mid", "High"], ordered=True)

        counts = adata.obs["DE_Group"].value_counts()
        if int(counts.get("High", 0)) < MIN_SPOTS_PER_GROUP:
            continue
        if int(counts.get("Low", 0)) < MIN_SPOTS_PER_GROUP:
            continue

        try:
            sc.tl.rank_genes_groups(
                adata,
                groupby="DE_Group",
                groups=["High"],
                reference="Low",
                method="wilcoxon",
                pts=True,
                key_added="de_res",
            )
            res_df = sc.get.rank_genes_groups_df(adata, group="High", key="de_res")
        except Exception:
            continue

        if res_df is None or res_df.empty:
            continue

        res_df = res_df.copy()
        if "pvals_adj" not in res_df.columns or "logfoldchanges" not in res_df.columns or "names" not in res_df.columns:
            continue

        sig_df = res_df[
            (pd.to_numeric(res_df["pvals_adj"], errors="coerce") < FDR_THRESHOLD)
            & (pd.to_numeric(res_df["logfoldchanges"], errors="coerce").abs() > LOGFC_THRESHOLD)
        ].dropna(subset=["names", "pvals_adj", "logfoldchanges"])

        if sig_df.empty:
            continue

        up_df = sig_df[sig_df["logfoldchanges"] > 0].sort_values("logfoldchanges", ascending=False)
        down_df = sig_df[sig_df["logfoldchanges"] < 0].sort_values("logfoldchanges", ascending=True)

        ftype = feature_types.get(feat, "Unknown")

        for direction, df_dir in [("UP", up_df), ("DOWN", down_df)]:
            for row in df_dir.head(20).itertuples(index=False):
                de_list.append(
                    {
                        "Slide": tag,
                        "Condition": cond,
                        "Feature": feat,
                        "Feature_Type": ftype,
                        "Direction": direction,
                        "Gene": str(getattr(row, "names")),
                        "LogFC": float(getattr(row, "logfoldchanges")),
                        "Adj_Pval": float(getattr(row, "pvals_adj")),
                    }
                )

        for direction, genes in [("UP", up_df["names"].astype(str).tolist()), ("DOWN", down_df["names"].astype(str).tolist())]:
            if len(genes) < 5:
                continue

            ora_res = run_offline_ora(genes, bg_genes, HALLMARK_GENES)
            if not ora_res.empty:
                ora_res = ora_res[pd.to_numeric(ora_res["FDR"], errors="coerce") < 0.05].copy()
                for row in ora_res.itertuples(index=False):
                    enrich_list.append(
                        {
                            "Slide": tag,
                            "Condition": cond,
                            "Feature": feat,
                            "Feature_Type": ftype,
                            "Direction": direction,
                            "Method": "Offline_ORA",
                            "Database": "Embedded_Hallmark",
                            "Pathway": str(getattr(row, "Pathway")),
                            "FDR": float(getattr(row, "FDR")),
                            "Odds_Ratio": float(getattr(row, "Odds_Ratio")) if np.isfinite(getattr(row, "Odds_Ratio")) else np.nan,
                            "Overlap": int(getattr(row, "Overlap")),
                            "Gene_Count": int(getattr(row, "Gene_Count")),
                        }
                    )

            if HAS_GSEAPY:
                online_res = run_online_enrichr(genes)
                if not online_res.empty:
                    for row in online_res.itertuples(index=False):
                        enrich_list.append(
                            {
                                "Slide": tag,
                                "Condition": cond,
                                "Feature": feat,
                                "Feature_Type": ftype,
                                "Direction": direction,
                                "Method": "Online_Enrichr",
                                "Database": str(getattr(row, "Database", "Unknown")),
                                "Pathway": str(getattr(row, "Pathway", "Unknown")),
                                "FDR": float(getattr(row, "FDR", np.nan)),
                                "Odds_Ratio": float(getattr(row, "Odds_Ratio", np.nan)),
                                "Combined_Score": float(getattr(row, "Combined_Score", np.nan)),
                                "Overlap": str(getattr(row, "Overlap", "")),
                                "Genes": str(getattr(row, "Genes", "")),
                            }
                        )

    return de_list, enrich_list


def main():
    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No files found.")

    print(f"[INIT] Processing {len(files)} slides. GSEApy={HAS_GSEAPY}", flush=True)

    all_de: list[dict] = []
    all_enrich: list[dict] = []

    for f in files:
        print(f"[RUN] {f.stem}", flush=True)
        de, enrich = analyze_slide(f)
        if de:
            all_de.extend(de)
        if enrich:
            all_enrich.extend(enrich)

    if all_de:
        pd.DataFrame(all_de).to_csv(OUT_DIR / "DE_Confident_Results.csv", index=False)
        print(f"[DONE] DE rows: {len(all_de)}", flush=True)
    else:
        print("[WARN] No DE hits passed thresholds.", flush=True)

    if all_enrich:
        pd.DataFrame(all_enrich).to_csv(OUT_DIR / "Enrichment_Results_Hybrid.csv", index=False)
        print(f"[DONE] Enrichment rows: {len(all_enrich)}", flush=True)
    else:
        print("[WARN] No significant enrichment found.", flush=True)


if __name__ == "__main__":
    main()