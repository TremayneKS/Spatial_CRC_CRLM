#!/usr/bin/env bash
set -euo pipefail

# -----------------------
# CONFIG
# -----------------------
PY=python
ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "[INIT] Spatial CRC/CRLM analysis pipeline"
cd "$ROOT"

# -----------------------
# STAGE 1: scRNA reference
# -----------------------
echo "[STAGE 1] scRNA preprocessing"
$PY 2_scrna_h5ad.py
$PY 3_scrna_qc.py
$PY 4_scrna_umap.py

# -----------------------
# STAGE 2: Spatial prep
# -----------------------
echo "[STAGE 2] Spatial preprocessing"
$PY 5_spatial_raw.py
$PY 6_spatial_qc.py

# -----------------------
# STAGE 3: Deconvolution
# -----------------------
echo "[STAGE 3] Deconvolution"
$PY 7_cell2loc.py
$PY 8_deconv.py
$PY 8b_split_deconv.py

# -----------------------
# STAGE 4: Spatial metrics
# -----------------------
echo "[STAGE 4] Spatial metrics"
$PY 9_anchor.py
$PY 10_group_assoc.py
$PY 10b_analysis.py

# -----------------------
# STAGE 5: Clustering
# -----------------------
echo "[STAGE 5] Spatial clustering"
$PY 11_spatial_cluster.py
$PY 15_consensus_cluster.py

# -----------------------
# STAGE 6: Feature maps & colocalisation
# -----------------------
echo "[STAGE 6] Feature maps & co-localisation"
$PY 12_spatial_features.py
$PY 13_coloc_d.py
$PY 14_coloc_matrix.py

# -----------------------
# STAGE 7: Cancer programmes
# -----------------------
echo "[STAGE 7] Cancer programmes"
$PY 16_cancer_programmes.py

# -----------------------
# STAGE 8: DE + enrichment
# -----------------------
echo "[STAGE 8] DE and enrichment"
$PY 17_de_enrich.py
$PY 18_cluster_de_gsea.py
$PY 19_cluster_de_gsea_summary.py

echo "[DONE] Pipeline complete"