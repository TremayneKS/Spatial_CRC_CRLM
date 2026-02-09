#!/usr/bin/env python3
from pathlib import Path

import scanpy as sc
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_DIR = Path("h5ad_spatial_raw")
OUT_DIR = Path("h5ad_spatial_proc")
QC_DIR = Path("qc_spatial")

OUT_DIR.mkdir(exist_ok=True)
QC_DIR.mkdir(exist_ok=True)

MIN_COUNTS = 500
MIN_GENES = 200
MAX_MT_PCT = 20.0
TARGET_SUM = 1e4
DPI = 180


def save_spatial_qc_plots(a, prefix: str):
    sc.pl.spatial(a, color="total_counts", spot_size=1.2, show=False)
    plt.savefig(QC_DIR / f"{prefix}_counts.png", dpi=DPI, bbox_inches="tight")
    plt.close()

    sc.pl.spatial(a, color="n_genes_by_counts", spot_size=1.2, show=False)
    plt.savefig(QC_DIR / f"{prefix}_genes.png", dpi=DPI, bbox_inches="tight")
    plt.close()

    if "pct_counts_mt" in a.obs:
        sc.pl.spatial(a, color="pct_counts_mt", spot_size=1.2, show=False)
        plt.savefig(QC_DIR / f"{prefix}_mt.png", dpi=DPI, bbox_inches="tight")
        plt.close()


def main():
    files = sorted(IN_DIR.glob("*_spatial.h5ad"))
    if not files:
        raise SystemExit(f"[FATAL] No *_spatial.h5ad found in {IN_DIR}")

    for f in files:
        prefix = f.stem.replace("_spatial", "")
        print(f"[LOAD] {f.name}", flush=True)

        a = sc.read_h5ad(f)

        # 1) keep only tissue
        if "in_tissue" in a.obs:
            a = a[a.obs["in_tissue"].astype(int) == 1].copy()

        # 2) QC metrics
        a.var["mt"] = a.var_names.str.upper().str.startswith("MT-")
        sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, log1p=False)

        # 3) pre-filter QC plots
        save_spatial_qc_plots(a, f"{prefix}_prefilter")

        # 4) filter
        keep = (
            (a.obs["total_counts"] >= MIN_COUNTS)
            & (a.obs["n_genes_by_counts"] >= MIN_GENES)
            & (a.obs["pct_counts_mt"] <= MAX_MT_PCT)
        )
        a = a[keep].copy()

        # 5) post-filter QC plots
        save_spatial_qc_plots(a, f"{prefix}_postfilter")

        # 6) preserve raw counts for deconvolution
        a.layers["counts"] = a.X.copy()

        # 7) log-normalize for marker visual sanity checks
        sc.pp.normalize_total(a, target_sum=TARGET_SUM)
        sc.pp.log1p(a)

        out = OUT_DIR / f"{prefix}_spatial_proc.h5ad"
        a.write(out, compression="gzip")
        print(f"[OK] {prefix}: spots={a.n_obs} genes={a.n_vars} -> {out}", flush=True)


if __name__ == "__main__":
    main()
