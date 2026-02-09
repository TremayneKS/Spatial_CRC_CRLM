#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import os
import logging

import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from cell2location.models import RegressionModel, Cell2location

SCRNA_CANDIDATES_IMM = [
    "h5ad_umap/GSM7058754_immune_processed_umap.h5ad",
    "h5ad_umap/GSM7058754_immune_umap.h5ad",
    "h5ad_umap/GSM7058754_immune_processed.h5ad",
    "h5ad_umap/GSM7058754_immune.h5ad",
]

SCRNA_CANDIDATES_NON = [
    "h5ad_umap/GSM7058755_non_immune_processed_umap.h5ad",
    "h5ad_umap/GSM7058755_non_immune_umap.h5ad",
    "h5ad_umap/GSM7058755_non_immune_processed.h5ad",
    "h5ad_umap/GSM7058755_non_immune.h5ad",
]

SPAT_DIR = Path("h5ad_spatial_proc")
DECONV_OUT = Path("h5ad_spatial_deconv")
ABUND_OUT = Path("abundances")

MIN_CELLS_PER_TYPE = 100

REF_MAX_EPOCHS = 250
REF_BATCH_SIZE = 1024
REF_LR = 0.002

LOC_MAX_EPOCHS = 30000
N_CELLS_PER_LOCATION = 30
DETECTION_ALPHA = 200

TORCH_MATMUL_PRECISION = "high"
TARGET_NUM_WORKERS = 7

LIVER_TAGS = {"_L1_", "_L2_"}  # matched against slide_path.stem
LIVER_ONLY_TYPES = {"hepatocyte", "cholangiocyte", "LSEC"}  # keep out of CRC slides

def configure_perf_and_logging() -> None:
    logging.getLogger("lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

    try:
        import torch

        if torch.cuda.is_available():
            torch.set_float32_matmul_precision(TORCH_MATMUL_PRECISION)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    cpu = os.cpu_count() or 1
    nw = TARGET_NUM_WORKERS if cpu >= (TARGET_NUM_WORKERS + 1) else max(1, cpu - 1)
    scvi.settings.dl_num_workers = int(nw)
    scvi.settings.dl_persistent_workers = bool(nw > 0)
    scvi.settings.seed = 0



def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def pick_first_existing(paths: list[str]) -> Path | None:
    for p in paths:
        pp = Path(p)
        if pp.exists():
            return pp
    return None


def require_counts_layer(a: sc.AnnData, tag: str) -> None:
    if "counts" not in a.layers:
        raise SystemExit(f"[FATAL] {tag}: missing layers['counts']")


def slide_group_from_name(slide_path: Path) -> str:
    s = f"_{slide_path.stem}_"
    for tag in LIVER_TAGS:
        if tag in s:
            return "liver"
    return "crc"


def build_reference(imm_path: Path, non_path: Path) -> sc.AnnData:
    a1 = sc.read_h5ad(imm_path)
    a2 = sc.read_h5ad(non_path)

    if "cell_type_per_cell" not in a1.obs or "cell_type_per_cell" not in a2.obs:
        raise SystemExit("[FATAL] scRNA missing obs['cell_type_per_cell']")

    require_counts_layer(a1, imm_path.name)
    require_counts_layer(a2, non_path.name)

    a1.X = a1.layers["counts"].copy()
    a2.X = a2.layers["counts"].copy()

    a = sc.concat([a1, a2], join="outer", merge="same")
    a.var_names_make_unique()

    lab = a.obs["cell_type_per_cell"].astype(str)
    a = a[lab != "Unknown"].copy()

    lab = a.obs["cell_type_per_cell"].astype(str)
    vc = lab.value_counts()
    keep_types = vc[vc >= MIN_CELLS_PER_TYPE].index.astype(str)
    a = a[lab.isin(keep_types)].copy()

    sc.pp.filter_genes(a, min_cells=10)

    a.layers["counts"] = a.X.copy()
    a.obs["cell_type_robust"] = a.obs["cell_type_per_cell"].astype("category")
    return a


def train_reference(a_ref: sc.AnnData) -> sc.AnnData:
    a_ref.X = a_ref.layers["counts"].copy()

    RegressionModel.setup_anndata(a_ref, labels_key="cell_type_robust")
    mod = RegressionModel(a_ref)

    mod.train(
        max_epochs=REF_MAX_EPOCHS,
        batch_size=REF_BATCH_SIZE,
        lr=REF_LR,
        accelerator="auto",
    )

    a_ref = mod.export_posterior(a_ref, sample_kwargs={"num_samples": 1000, "batch_size": 2500})
    return a_ref


def signatures_from_trained_ref(ref_post: sc.AnnData) -> pd.DataFrame:
    if "means_per_cluster_mu_fg" not in ref_post.varm:
        raise SystemExit("[FATAL] trained reference missing varm['means_per_cluster_mu_fg']")

    sig = ref_post.varm["means_per_cluster_mu_fg"]
    if isinstance(sig, np.ndarray):
        raise SystemExit("[FATAL] reference varm['means_per_cluster_mu_fg'] is ndarray; expected DataFrame")
    if not isinstance(sig, pd.DataFrame):
        sig = pd.DataFrame(sig, index=ref_post.var_names)

    if sig.index.name is None:
        sig.index.name = "gene"

    return sig


def align_spatial_to_signatures(slide: sc.AnnData, sig: pd.DataFrame, tag: str) -> tuple[sc.AnnData, pd.DataFrame]:
    common = slide.var_names.intersection(sig.index)
    if common.size == 0:
        raise SystemExit(f"[FATAL] {tag}: no overlap between spatial genes and reference signatures")

    slide2 = slide[:, common].copy()
    sig2 = sig.loc[common].copy()
    sig2 = sig2.reindex(slide2.var_names)

    if sig2.shape[0] != slide2.n_vars:
        raise SystemExit(f"[FATAL] {tag}: gene alignment failed after reindex")

    return slide2, sig2


def expected_paths_for_slide(slide_path: Path) -> tuple[Path, Path]:
    out_h5ad = DECONV_OUT / f"{slide_path.stem}_deconv.h5ad"
    out_abund = ABUND_OUT / f"{slide_path.stem}_celltype_abundance.tsv.gz"
    return out_h5ad, out_abund


def subset_signatures_by_slide(sig_full: pd.DataFrame, slide_group: str) -> pd.DataFrame:
    cols = sig_full.columns.astype(str)
    if slide_group == "crc":
        keep = [c for c in cols if c not in LIVER_ONLY_TYPES]
        return sig_full[keep].copy()
    return sig_full.copy()


def deconvolve_slide(slide_path: Path, sig_full: pd.DataFrame) -> None:
    slide = sc.read_h5ad(slide_path)
    require_counts_layer(slide, slide_path.name)

    slide.X = slide.layers["counts"].copy()

    grp = slide_group_from_name(slide_path)
    sig = subset_signatures_by_slide(sig_full, grp)

    if sig.shape[1] < 3:
        raise SystemExit(f"[FATAL] {slide_path.name}: too few cell types after routing (group={grp})")

    print(f"[INFO] {slide_path.name}: group={grp} types_used={sig.shape[1]}", flush=True)

    slide, sig_aligned = align_spatial_to_signatures(slide, sig, slide_path.name)

    Cell2location.setup_anndata(slide)
    model = Cell2location(
        slide,
        cell_state_df=sig_aligned,
        N_cells_per_location=N_CELLS_PER_LOCATION,
        detection_alpha=DETECTION_ALPHA,
    )

    model.train(
        max_epochs=LOC_MAX_EPOCHS,
        batch_size=None,
        train_size=1,
        accelerator="auto",
    )

    slide = model.export_posterior(slide, sample_kwargs={"num_samples": 1000, "batch_size": 2500})

    ensure_dir(ABUND_OUT)
    ensure_dir(DECONV_OUT)

    out_h5ad, out_abund = expected_paths_for_slide(slide_path)

    slide.obsm["q05_cell_abundance_w_sf"].to_csv(out_abund, sep="\t", compression="gzip")
    slide.write(out_h5ad, compression="gzip")

    print(f"[OK] deconv {slide_path.name} -> {out_h5ad}", flush=True)


def main() -> int:
    configure_perf_and_logging()

    slides = sorted(SPAT_DIR.glob("*_spatial_proc.h5ad"))
    if not slides:
        raise SystemExit(f"[FATAL] No *_spatial_proc.h5ad in {SPAT_DIR}")

    imm = pick_first_existing(SCRNA_CANDIDATES_IMM)
    non = pick_first_existing(SCRNA_CANDIDATES_NON)

    if imm is None or non is None:
        print("[FATAL] Could not find scRNA h5ads. Tried:", flush=True)
        for p in SCRNA_CANDIDATES_IMM:
            print(f" - {p}", flush=True)
        for p in SCRNA_CANDIDATES_NON:
            print(f" - {p}", flush=True)
        raise SystemExit(2)

    print(f"[OK] scRNA: immune={imm} non_immune={non}", flush=True)

    a_ref = build_reference(imm, non)
    print(
        f"[OK] built ref cells={a_ref.n_obs} genes={a_ref.n_vars} "
        f"types={a_ref.obs['cell_type_robust'].nunique()}",
        flush=True,
    )

    ref_post = train_reference(a_ref)
    print("[OK] trained reference", flush=True)

    sig_full = signatures_from_trained_ref(ref_post)
    print(f"[OK] signatures genes={sig_full.shape[0]} types={sig_full.shape[1]}", flush=True)

    missing_liver = sorted([t for t in LIVER_ONLY_TYPES if t not in sig_full.columns.astype(str)])
    if missing_liver:
        print(f"[WARN] reference missing liver-only types: {missing_liver}", flush=True)

    for s in slides:
        deconvolve_slide(s, sig_full)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
