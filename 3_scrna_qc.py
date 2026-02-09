#!/usr/bin/env python3
import sys
import time
from pathlib import Path

import anndata as ad
import scanpy as sc
import pandas as pd
import numpy as np


IN_DIR = Path("h5ad_raw")

# Processing Thresholds
MIN_GENES = 200
MIN_COUNTS = 500
TARGET_SUM = 1e4
HVG_N_TOP = 3000
PCA_N_COMPS = 50
RANDOM_SEED = 0



def process_sample(fpath):
    print(f"\n[START] {fpath.name}", flush=True)
    t0 = time.time()

    # 1. Load Data
    try:
        adata = ad.read_h5ad(fpath)
    except Exception as e:
        print(f"[FAIL] Could not read {fpath}: {e}", file=sys.stderr)
        return None

    # Cleanup duplicate columns if re-running
    if any(adata.obs.columns.duplicated()):
        adata.obs = adata.obs.loc[:, ~adata.obs.columns.duplicated()]

    # 2. QC Calculation (Counts & Genes only)
    qc_cols = ["n_counts", "n_genes", "total_counts", "n_genes_by_counts"]
    adata.obs.drop(columns=[c for c in qc_cols if c in adata.obs], inplace=True)

    sc.pp.calculate_qc_metrics(adata, inplace=True, log1p=False)

    adata.obs.rename(
        columns={
            "total_counts": "n_counts",
            "n_genes_by_counts": "n_genes",
        },
        inplace=True,
    )

    # 3. Filtering
    n_raw = adata.n_obs
    keep = (adata.obs["n_genes"] >= MIN_GENES) & (adata.obs["n_counts"] >= MIN_COUNTS)
    adata = adata[keep].copy()
    n_pass = adata.n_obs
    print(f" ... Filtered: {n_raw} -> {n_pass} cells (removed {n_raw - n_pass})")

    # 4. Normalization
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)

    # 5. PCA
    print(" ... Running HVG & PCA...", flush=True)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=HVG_N_TOP,
        flavor="seurat_v3",
        layer="counts",
        subset=True,
    )
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(
        adata,
        n_comps=PCA_N_COMPS,
        svd_solver="arpack",
        random_state=RANDOM_SEED,
    )

    # 6. Save to CURRENT DIRECTORY
    out_name = fpath.stem + "_processed.h5ad"
    out_path = Path(out_name)
    adata.write(out_path, compression="gzip")
    print(f"[DONE] Saved {out_path} ({time.time() - t0:.1f}s)")

    return {
        "dataset": fpath.stem,
        "n_raw": n_raw,
        "n_pass": n_pass,
        "median_counts": float(adata.obs["n_counts"].median()),
    }


def main():
    if not IN_DIR.exists():
        sys.exit(f"[FATAL] {IN_DIR} not found.")

    files = sorted([f for f in IN_DIR.glob("*.h5ad") if "merged" not in f.name.lower()])
    if not files:
        sys.exit(f"[FATAL] No files found in {IN_DIR}")

    print(f"[INIT] Found {len(files)} datasets.")
    stats = []

    for f in files:
        res = process_sample(f)
        if res:
            stats.append(res)

    if stats:
        print("\n" + "=" * 60)
        print(pd.DataFrame(stats)[["dataset", "n_raw", "n_pass", "median_counts"]].to_string(index=False))
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
