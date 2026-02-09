#!/usr/bin/env python3
import os
import sys
import time

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse


RAW_DIR = "GSE225857_ingest/raw"
OUT_H5AD_DIR = "h5ad_raw"
OUT_QC_CELL_DIR = "qc_summaries/per_cell_counts"
OUT_QC_SAMPLE = "qc_summaries/per_sample_qc.tsv"

CHUNK_ROWS = 256

DATASETS = [
    (
        "GSM7058754_immune",
        f"{RAW_DIR}/GSM7058754_immune_counts.txt",
        f"{RAW_DIR}/GSM7058754_immune_meta.txt",
        "immune",
    ),
    (
        "GSM7058755_non_immune",
        f"{RAW_DIR}/GSM7058755_non_immune_counts.txt",
        f"{RAW_DIR}/GSM7058755_non_immune_meta.txt",
        "non_immune",
    ),
]


os.makedirs(OUT_H5AD_DIR, exist_ok=True)
os.makedirs(OUT_QC_CELL_DIR, exist_ok=True)
os.makedirs(os.path.dirname(OUT_QC_SAMPLE), exist_ok=True)


def load_one(tag: str, counts_path: str, meta_path: str, compartment: str) -> ad.AnnData:
    print(f"\n[LOAD] {tag}")

    hdr = pd.read_csv(
        counts_path,
        sep="\t",
        nrows=0,
        engine="python",
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )
    gene_col = hdr.columns[0]
    cell_cols_raw = list(hdr.columns[1:])

    if "non_immune" in tag:
        cell_cols_norm = [c.replace(".", "-", 1) for c in cell_cols_raw]
    else:
        cell_cols_norm = cell_cols_raw

    print(f" gene_col={repr(gene_col)} n_cells={len(cell_cols_raw)}")

    meta = pd.read_csv(
        meta_path,
        sep="\t",
        engine="python",
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )

    bc_col = "Unnamed: 0"
    if bc_col not in meta.columns:
        raise ValueError(f"{tag}: meta missing {bc_col}")

    meta = meta.drop_duplicates(subset=[bc_col]).set_index(bc_col)

    obs = meta.reindex(cell_cols_norm)
    miss = int(obs.isna().all(axis=1).sum())
    if miss:
        raise ValueError(f"{tag}: {miss}/{len(cell_cols_norm)} cells missing from meta (IDs don’t match)")

    obs = obs.reset_index().rename(columns={bc_col: "barcode"})
    obs["broad_compartment"] = compartment
    obs.index = obs["barcode"].astype(str)

    print(" streaming counts → sparse")
    t0 = time.time()

    chunks = []
    genes = []

    reader = pd.read_csv(
        counts_path,
        sep="\t",
        chunksize=CHUNK_ROWS,
        engine="python",
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )

    for i, df in enumerate(reader, start=1):
        g = df[gene_col].astype(str).tolist()
        X = df[cell_cols_raw].to_numpy(dtype=np.float32, copy=False)
        chunks.append(sparse.csr_matrix(X))
        genes.extend(g)
        if i % 20 == 0:
            print(f" chunk {i}")

    X = sparse.vstack(chunks, format="csr").T.tocsr()
    print(f" built matrix {X.shape} nnz={X.nnz} time={time.time()-t0:.1f}s")

    var = pd.DataFrame(index=pd.Index(genes, name="gene"))
    var["symbol"] = var.index.astype(str)

    a = ad.AnnData(X=X, obs=obs, var=var)
    a.obs_names_make_unique()
    a.var_names_make_unique()

    a.obs["n_counts"] = pd.to_numeric(a.obs.get("nCount_RNA", 0), errors="coerce").fillna(0).astype(int)
    a.obs["n_genes"] = pd.to_numeric(a.obs.get("nFeature_RNA", 0), errors="coerce").fillna(0).astype(int)
    a.obs["pct_mito"] = pd.to_numeric(a.obs.get("percent.mt", np.nan), errors="coerce")
    a.obs["pct_ribo"] = pd.to_numeric(a.obs.get("percent.ribo", np.nan), errors="coerce")

    a.uns["source_counts"] = counts_path
    a.uns["source_meta"] = meta_path
    a.uns["counts_gene_col"] = gene_col
    a.uns["meta_barcode_col"] = bc_col
    a.uns["counts_cell_cols_raw_are_normalized"] = False
    a.uns["counts_cell_cols_norm_rule"] = "non_immune: replace first '.' with '-'"

    return a


def main() -> int:
    adatas = []
    sample_rows = []

    for tag, counts, meta, comp in DATASETS:
        a = load_one(tag, counts, meta, comp)

        out = os.path.join(OUT_H5AD_DIR, f"{tag}.h5ad")
        a.write(out, compression="gzip")
        print(f"[OK] wrote {out}")

        qc = a.obs[["n_counts", "n_genes", "pct_mito", "pct_ribo", "broad_compartment"]].copy()
        qc.insert(0, "barcode", a.obs_names.astype(str))

        qc_path = os.path.join(OUT_QC_CELL_DIR, f"{tag}.tsv.gz")
        qc.to_csv(qc_path, sep="\t", index=False, compression="gzip")
        print(f"[OK] wrote {qc_path}")

        sample_rows.append(
            {
                "dataset": tag,
                "broad_compartment": comp,
                "n_cells": int(a.n_obs),
                "n_genes_universe": int(a.n_vars),
                "counts_median": float(np.median(a.obs["n_counts"])),
                "genes_median": float(np.median(a.obs["n_genes"])),
                "mito_median_pct": float(np.nanmedian(a.obs["pct_mito"])),
                "ribo_median_pct": float(np.nanmedian(a.obs["pct_ribo"])),
                "h5ad": out,
            }
        )

        adatas.append(a)

    print("\n[MERGE]")
    merged = ad.concat(
        adatas,
        join="outer",
        merge="same",
        label="source_dataset",
        keys=[d[0] for d in DATASETS],
    )
    merged.obs_names_make_unique()

    merged_out = os.path.join(OUT_H5AD_DIR, "GSE225857_scrna_merged.h5ad")
    merged.write(merged_out, compression="gzip")
    print(f"[OK] wrote {merged_out}")

    pd.DataFrame(sample_rows).to_csv(OUT_QC_SAMPLE, sep="\t", index=False)
    print(f"[OK] wrote {OUT_QC_SAMPLE}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
