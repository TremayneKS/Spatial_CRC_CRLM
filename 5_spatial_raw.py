#!/usr/bin/env python3
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from scipy.io import mmread
from PIL import Image


RAW = Path("GSE225857_ingest/raw")
SPAT = Path("spatials")
OUT = Path("h5ad_spatial_raw")

SPAT.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

slides = [
    ("GSM7058756", "C1"),
    ("GSM7058757", "C2"),
    ("GSM7058758", "C3"),
    ("GSM7058759", "C4"),
    ("GSM7058760", "L1"),
    ("GSM7058761", "L2"),
]


def read_img(p: Path):
    if not p.exists():
        return None
    return np.asarray(Image.open(p).convert("RGB"))


def read_positions(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, header=None)
    if df.shape[1] < 6:
        raise ValueError(f"{p}: expected >=6 columns, got {df.shape[1]}")
    df = df.iloc[:, :6].copy()
    df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    df["barcode"] = df["barcode"].astype(str)
    df = df.set_index("barcode")
    return df


def read_10x_mtx_any(mtx_dir: Path) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    mtx = mtx_dir / "matrix.mtx"
    mtx_gz = mtx_dir / "matrix.mtx.gz"

    bc = mtx_dir / "barcodes.tsv"
    bc_gz = mtx_dir / "barcodes.tsv.gz"

    ft = mtx_dir / "features.tsv"
    ft_gz = mtx_dir / "features.tsv.gz"

    mtx_path = mtx_gz if mtx_gz.exists() else mtx
    bc_path = bc_gz if bc_gz.exists() else bc
    ft_path = ft_gz if ft_gz.exists() else ft

    if not mtx_path.exists():
        raise FileNotFoundError(f"Missing {mtx} or {mtx_gz}")
    if not bc_path.exists():
        raise FileNotFoundError(f"Missing {bc} or {bc_gz}")
    if not ft_path.exists():
        raise FileNotFoundError(f"Missing {ft} or {ft_gz}")

    X = mmread(str(mtx_path))
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()

    barcodes = pd.read_csv(bc_path, header=None, sep="\t", dtype=str)[0].astype(str).tolist()
    feat_df = pd.read_csv(ft_path, header=None, sep="\t", dtype=str)

    if feat_df.shape[1] >= 2:
        genes = feat_df.iloc[:, 1].astype(str).tolist()
    else:
        genes = feat_df.iloc[:, 0].astype(str).tolist()

    if X.shape[1] == len(barcodes) and X.shape[0] == len(genes):
        X = X.T.tocsr()
    elif X.shape[0] == len(barcodes) and X.shape[1] == len(genes):
        X = X.tocsr()
    else:
        raise RuntimeError(f"MTX shape {X.shape} not compatible with barcodes={len(barcodes)} genes={len(genes)}")

    return X, barcodes, genes


for gsm, tag in slides:
    name = f"{gsm}_{tag}"

    slide_dir = SPAT / name
    mtx_dir = slide_dir / "filtered_feature_bc_matrix"
    img_dir = slide_dir / "spatial"

    slide_dir.mkdir(exist_ok=True)
    mtx_dir.mkdir(exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    shutil.copy2(RAW / f"{name}.matrix.mtx", mtx_dir / "matrix.mtx")
    shutil.copy2(RAW / f"{name}.barcodes.tsv", mtx_dir / "barcodes.tsv")
    shutil.copy2(RAW / f"{name}.features.tsv", mtx_dir / "features.tsv")

    shutil.copy2(RAW / f"{name}_tissue_positions_list.csv", img_dir / "tissue_positions_list.csv")
    shutil.copy2(RAW / f"{name}_scalefactors_json.json", img_dir / "scalefactors_json.json")
    shutil.copy2(RAW / f"{name}_tissue_hires_image.png", img_dir / "tissue_hires_image.png")
    shutil.copy2(RAW / f"{name}_tissue_lowres_image.png", img_dir / "tissue_lowres_image.png")

    X, barcodes, genes = read_10x_mtx_any(mtx_dir)

    obs = pd.DataFrame(index=pd.Index(barcodes, name="barcode"))
    var = pd.DataFrame(index=pd.Index(genes, name="gene"))
    var["symbol"] = var.index.astype(str)

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    pos = read_positions(img_dir / "tissue_positions_list.csv")
    pos = pos.reindex(adata.obs_names)

    if pos.isna().all(axis=1).any():
        n_miss = int(pos.isna().all(axis=1).sum())
        raise RuntimeError(f"{name}: {n_miss} barcodes missing in tissue_positions_list.csv (barcode mismatch)")

    adata.obs["in_tissue"] = pos["in_tissue"].astype(int).values
    adata.obs["array_row"] = pos["array_row"].astype(int).values
    adata.obs["array_col"] = pos["array_col"].astype(int).values
    adata.obs["pxl_row_in_fullres"] = pos["pxl_row_in_fullres"].astype(float).values
    adata.obs["pxl_col_in_fullres"] = pos["pxl_col_in_fullres"].astype(float).values

    adata.obsm["spatial"] = pos[["array_row", "array_col"]].to_numpy(dtype=np.float32)

    scalefactors = json.loads((img_dir / "scalefactors_json.json").read_text())
    hires = read_img(img_dir / "tissue_hires_image.png")
    lowres = read_img(img_dir / "tissue_lowres_image.png")

    adata.uns["spatial"] = {
        name: {
            "images": {"hires": hires, "lowres": lowres},
            "scalefactors": scalefactors,
            "metadata": {"source": "GSE225857"},
        }
    }

    out = OUT / f"{name}_spatial.h5ad"
    adata.write(out, compression="gzip")
    print(f"[OK] {name} -> {out}")

print("[DONE]")
