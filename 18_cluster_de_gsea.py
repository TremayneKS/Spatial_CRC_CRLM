#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
import re

import numpy as np
import pandas as pd
import scanpy as sc

from scipy import sparse
from statsmodels.stats.multitest import multipletests


try:
    import gseapy as gp  
    HAS_GSEAPY = True
except Exception:
    HAS_GSEAPY = False


INPUT_DIRS = [Path("qc_deconv_figures_split"), Path("h5ad_spatial_deconv")]

OUT_DIR = Path("analysis_Cluster_GSEA")
OUT_DIR.mkdir(parents=True, exist_ok=True)


CLUSTERS_DIR = Path("analysis_spatial_clustering") / "clusters_saved"
CLUSTER_KEY_TO_USE = "spatial_cluster"

MIN_COUNTS_PER_SPOT = 100
MIN_SPOTS_PER_CLUSTER = 30


DE_METHOD = "wilcoxon"
TOP_DE_GENES_TO_SAVE = 30  
FDR_THRESHOLD_DE = 0.05
LOGFC_THRESHOLD_DE = 0.25

PERMUTATION_NUM = 1000
MIN_GS_SIZE = 10
MAX_GS_SIZE = 5000
SEED = 0

ONLINE_LIBRARIES = [
    "MSigDB_Hallmark_2020",
    "KEGG_2021_Human",
]

HALLMARK_GENES_FALLBACK = {
    "HM_Glycolysis": ["PGK1", "ENO1", "LDHA", "GAPDH", "HK1", "PKM", "ALDOA", "SLC2A1"],
    "HM_Hypoxia": ["VEGFA", "CA9", "ADM", "NDRG1", "ENO1", "LDHA", "PGK1"],
    "HM_E2F_Targets": ["MKI67", "TOP2A", "TYMS", "PCNA", "MCM6", "MCM4"],
    "HM_EMT": ["VIM", "FN1", "CDH2", "ZEB1", "SNAI2", "COL1A1", "COL1A2"],
    "HM_TNFA_Signaling": ["TNF", "NFKBIA", "JUNB", "IL1B", "CCL20", "CXCL2"],
    "HM_Interferon_Gamma": ["IFNG", "STAT1", "CXCL9", "CXCL10", "HLA-DRA", "IDO1"],
    "HM_Angiogenesis": ["VEGFA", "KDR", "FLT1", "ANGPT2", "PECAM1"],
}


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


def _x_max(adata) -> float:
    if sparse.issparse(adata.X):
        return float(adata.X.data.max()) if adata.X.nnz > 0 else 0.0
    if getattr(adata.X, "size", 0) == 0:
        return 0.0
    return float(np.max(adata.X))


def _looks_like_counts(adata) -> bool:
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


def fetch_online_gene_sets(libraries: list[str]) -> tuple[dict[str, dict[str, list[str]]], list[str]]:
    lib_to_sets: dict[str, dict[str, list[str]]] = {}
    ok: list[str] = []
    if not HAS_GSEAPY:
        return lib_to_sets, ok

    for lib in libraries:
        try:
            gs = gp.get_library(name=lib, organism="Human")  # online
            if isinstance(gs, dict) and len(gs) > 0:
                lib_to_sets[lib] = gs
                ok.append(lib)
        except Exception:
            pass
    return lib_to_sets, ok


def load_saved_clusters(tag: str) -> pd.Series | None:
    p = CLUSTERS_DIR / f"{tag}_spatial_cluster.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0)
    if "spatial_cluster" not in df.columns:
        return None
    s = df["spatial_cluster"]
    s.index = s.index.astype(str)
    return s.astype(str)


def _norm_colname(x: str) -> str:
    s = str(x).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.replace("_", " ")
    s = s.replace("-", " ")
    s = s.replace(".", "")
    s = s.strip()
    return s


def run_prerank_gsea(
    ranked_genes: list[str],
    ranked_scores: np.ndarray,
    gene_sets,
    seed: int = SEED,
) -> pd.DataFrame:
    if not HAS_GSEAPY or not ranked_genes or gene_sets is None:
        return pd.DataFrame()

    rnk = pd.DataFrame({"gene": ranked_genes, "score": ranked_scores})

    try:
        pre = gp.prerank(
            rnk=rnk,
            gene_sets=gene_sets,
            permutation_num=PERMUTATION_NUM,
            processes=1,
            min_size=MIN_GS_SIZE,
            max_size=MAX_GS_SIZE,
            outdir=None,
            no_plot=True,
            seed=seed,
            verbose=False,
        )
    except Exception:
        return pd.DataFrame()

    if not hasattr(pre, "res2d") or pre.res2d is None or pre.res2d.empty:
        return pd.DataFrame()

    df = pre.res2d.copy()

    if "Term" in df.columns:
        df["Pathway"] = df["Term"].astype(str)
    elif "gene_set" in df.columns:
        df["Pathway"] = df["gene_set"].astype(str)
    elif df.index.dtype == object:
        df["Pathway"] = df.index.astype(str)
    else:
        return pd.DataFrame()

    rename_map_norm = {
        "es": "ES",
        "nes": "NES",
        "nom p val": "P_Value",
        "nom pvalue": "P_Value",
        "p val": "P_Value",
        "p value": "P_Value",
        "pval": "P_Value",
        "fdr q val": "FDR",
        "fdr qval": "FDR",
        "fdr": "FDR",
        "q val": "FDR",
        "qval": "FDR",
        "lead genes": "LeadingEdge",
        "leading edge": "LeadingEdge",
        "leadingedge": "LeadingEdge",
    }

    ren = {}
    for c in list(df.columns):
        nc = _norm_colname(c)
        if nc in rename_map_norm:
            ren[c] = rename_map_norm[nc]
    df = df.rename(columns=ren)

    for col in ["ES", "NES", "P_Value", "FDR"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "FDR" not in df.columns:
        if "P_Value" in df.columns:
            p = np.clip(df["P_Value"].fillna(1.0).values, 1e-300, 1.0)
            _, fdr, _, _ = multipletests(p, method="fdr_bh")
            df["FDR"] = fdr
        else:
            df["FDR"] = 1.0

    required = ["Pathway", "NES", "FDR"]
    df = df.dropna(subset=[c for c in required if c in df.columns])

    keep = [c for c in ["Pathway", "ES", "NES", "P_Value", "FDR", "LeadingEdge"] if c in df.columns]
    df = df[keep]

    return df.reset_index(drop=True)



def run_cluster_gsea_for_slide(fpath: Path, lib_to_sets: dict[str, dict[str, list[str]]]):
    tag = fpath.stem.replace("_deconv_split", "").replace("_deconv", "")
    cond = infer_condition(tag)

    try:
        adata = sc.read_h5ad(fpath)
    except Exception:
        return [], [], []

    saved = load_saved_clusters(tag)
    if saved is None:
        print(f"[WARN] Missing saved clusters for {tag}: expected {CLUSTERS_DIR}/{tag}_spatial_cluster.csv", flush=True)
        return [], [], []

    adata.obs[CLUSTER_KEY_TO_USE] = pd.Categorical(
        saved.reindex(adata.obs_names.astype(str)).values
    )
    adata = adata[adata.obs[CLUSTER_KEY_TO_USE].notna()].copy()
    if adata.n_obs < 100:
        return [], [], []

    if "total_counts" not in adata.obs:
        if sparse.issparse(adata.X):
            adata.obs["total_counts"] = np.ravel(adata.X.sum(axis=1))
        else:
            adata.obs["total_counts"] = np.sum(adata.X, axis=1)

    adata = adata[adata.obs["total_counts"].to_numpy(dtype=float) > MIN_COUNTS_PER_SPOT].copy()
    if adata.n_obs < 100:
        return [], [], []

    adata = ensure_log1p_for_de(adata)

    adata.obs["_cluster"] = pd.Categorical(adata.obs[CLUSTER_KEY_TO_USE].astype(str).values)
    vc = adata.obs["_cluster"].value_counts()
    keep_clusters = vc[vc >= MIN_SPOTS_PER_CLUSTER].index.tolist()
    if not keep_clusters:
        return [], [], []

    de_rows: list[dict] = []
    gsea_rows: list[dict] = []
    cluster_meta: list[dict] = []

    for cl in keep_clusters:
        grp = np.where(adata.obs["_cluster"].astype(str).values == str(cl), "Cluster", "Rest")
        adata.obs["_de_grp"] = pd.Categorical(grp, categories=["Rest", "Cluster"], ordered=True)

        try:
            sc.tl.rank_genes_groups(
                adata,
                groupby="_de_grp",
                groups=["Cluster"],
                reference="Rest",
                method=DE_METHOD,
                pts=True,
                key_added="_rg",
            )
            res = sc.get.rank_genes_groups_df(adata, group="Cluster", key="_rg")
        except Exception:
            continue

        if res is None or res.empty:
            continue
        if not {"names", "logfoldchanges", "pvals_adj", "scores"}.issubset(set(res.columns)):
            continue

        res = res.copy()
        res["names"] = res["names"].astype(str)

        sig = res[
            (pd.to_numeric(res["pvals_adj"], errors="coerce") < FDR_THRESHOLD_DE)
            & (pd.to_numeric(res["logfoldchanges"], errors="coerce").abs() > LOGFC_THRESHOLD_DE)
        ].dropna(subset=["names", "pvals_adj", "logfoldchanges"])

        if not sig.empty:
            sig_up = sig[sig["logfoldchanges"] > 0].sort_values("logfoldchanges", ascending=False).head(TOP_DE_GENES_TO_SAVE)
            sig_dn = sig[sig["logfoldchanges"] < 0].sort_values("logfoldchanges", ascending=True).head(TOP_DE_GENES_TO_SAVE)
            for direction, df_dir in [("UP", sig_up), ("DOWN", sig_dn)]:
                for row in df_dir.itertuples(index=False):
                    de_rows.append(
                        {
                            "Slide": tag,
                            "Condition": cond,
                            "Cluster_Key": CLUSTER_KEY_TO_USE,
                            "Cluster": str(cl),
                            "Cluster_Size": int(vc.loc[cl]),
                            "Direction": direction,
                            "Gene": str(getattr(row, "names")),
                            "LogFC": float(getattr(row, "logfoldchanges")),
                            "Adj_Pval": float(getattr(row, "pvals_adj")),
                        }
                    )

        scores = pd.to_numeric(res["scores"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(scores).any() or np.nanmax(np.abs(scores)) == 0:
            lfc = pd.to_numeric(res["logfoldchanges"], errors="coerce").to_numpy(dtype=float)
            p = pd.to_numeric(res["pvals_adj"], errors="coerce").to_numpy(dtype=float)
            p = np.clip(p, 1e-300, 1.0)
            scores = np.sign(lfc) * (-np.log10(p))
            scores[~np.isfinite(scores)] = 0.0

        ranked_genes = res["names"].tolist()
        ranked_scores = np.asarray(scores, dtype=float)

        any_gsea = False
        for libname, gs in lib_to_sets.items():
            gdf = run_prerank_gsea(ranked_genes, ranked_scores, gs, seed=SEED)
            if gdf is None or gdf.empty:
                continue
            any_gsea = True

            for row in gdf.itertuples(index=False):
                gsea_rows.append(
                    {
                        "Slide": tag,
                        "Condition": cond,
                        "Cluster_Key": CLUSTER_KEY_TO_USE,
                        "Cluster": str(cl),
                        "Cluster_Size": int(vc.loc[cl]),
                        "Library": libname,
                        "Pathway": str(getattr(row, "Pathway", "")),
                        "ES": float(getattr(row, "ES", np.nan)) if hasattr(row, "ES") else np.nan,
                        "NES": float(getattr(row, "NES", np.nan)) if hasattr(row, "NES") else np.nan,
                        "P_Value": float(getattr(row, "P_Value", np.nan)) if hasattr(row, "P_Value") else np.nan,
                        "FDR": float(getattr(row, "FDR", np.nan)) if hasattr(row, "FDR") else np.nan,
                        "LeadingEdge": str(getattr(row, "LeadingEdge", "")) if hasattr(row, "LeadingEdge") else "",
                        "Method": "GSEApy_prerank_online_sets",
                    }
                )

        if not any_gsea:
            gdf = run_prerank_gsea(ranked_genes, ranked_scores, HALLMARK_GENES_FALLBACK, seed=SEED)
            if gdf is not None and not gdf.empty:
                for row in gdf.itertuples(index=False):
                    gsea_rows.append(
                        {
                            "Slide": tag,
                            "Condition": cond,
                            "Cluster_Key": CLUSTER_KEY_TO_USE,
                            "Cluster": str(cl),
                            "Cluster_Size": int(vc.loc[cl]),
                            "Library": "FALLBACK",
                            "Pathway": str(getattr(row, "Pathway", "")),
                            "ES": float(getattr(row, "ES", np.nan)) if hasattr(row, "ES") else np.nan,
                            "NES": float(getattr(row, "NES", np.nan)) if hasattr(row, "NES") else np.nan,
                            "P_Value": float(getattr(row, "P_Value", np.nan)) if hasattr(row, "P_Value") else np.nan,
                            "FDR": float(getattr(row, "FDR", np.nan)) if hasattr(row, "FDR") else np.nan,
                            "LeadingEdge": str(getattr(row, "LeadingEdge", "")) if hasattr(row, "LeadingEdge") else "",
                            "Method": "GSEApy_prerank_fallback",
                        }
                    )

        cluster_meta.append(
            {
                "Slide": tag,
                "Condition": cond,
                "Cluster_Key": CLUSTER_KEY_TO_USE,
                "Cluster": str(cl),
                "Cluster_Size": int(vc.loc[cl]),
            }
        )

    return cluster_meta, de_rows, gsea_rows



def main():
    if not HAS_GSEAPY:
        sys.exit("[FATAL] gseapy not installed. Install it or run on your environment where it exists.")

    files = find_h5ad_files(INPUT_DIRS)
    if not files:
        sys.exit("[FATAL] No .h5ad files found.")

    if not CLUSTERS_DIR.exists():
        sys.exit(f"[FATAL] Missing clusters directory: {CLUSTERS_DIR} (run analysis_spatial_clustering first)")

    print(f"[INIT] Slides={len(files)} | Fetching online gene sets: {ONLINE_LIBRARIES}", flush=True)

    lib_to_sets, ok = fetch_online_gene_sets(ONLINE_LIBRARIES)
    if ok:
        print(f"[INIT] Online libraries fetched OK: {ok}", flush=True)
    else:
        print("[WARN] Failed to fetch online libraries. Will fallback to embedded mini sets.", flush=True)

    all_meta: list[dict] = []
    all_de: list[dict] = []
    all_gsea: list[dict] = []

    for f in files:
        print(f"[RUN] {f.stem}", flush=True)
        meta, de, gsea = run_cluster_gsea_for_slide(f, lib_to_sets)
        if meta:
            all_meta.extend(meta)
        if de:
            all_de.extend(de)
        if gsea:
            all_gsea.extend(gsea)

    if all_meta:
        pd.DataFrame(all_meta).to_csv(OUT_DIR / "Clusters_Processed.csv", index=False)
        print(f"[DONE] Clusters: {len(all_meta)}", flush=True)
    else:
        print("[WARN] No clusters processed (min size filters / missing cluster maps?).", flush=True)

    if all_de:
        pd.DataFrame(all_de).to_csv(OUT_DIR / "Cluster_DE_TopGenes.csv", index=False)
        print(f"[DONE] Cluster DE rows: {len(all_de)}", flush=True)
    else:
        print("[WARN] No cluster DE rows produced.", flush=True)

    if all_gsea:
        pd.DataFrame(all_gsea).to_csv(OUT_DIR / "Cluster_GSEA_Results.csv", index=False)
        print(f"[DONE] Cluster GSEA rows: {len(all_gsea)}", flush=True)
    else:
        print("[WARN] No cluster GSEA rows produced.", flush=True)


if __name__ == "__main__":
    main()