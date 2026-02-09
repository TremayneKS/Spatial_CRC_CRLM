# Spatial transcriptomics analysis of CRC and colorectal liver metastases

This repository contains a complete, script-based analysis pipeline for spatial transcriptomics
and matched single-cell data, developed for an academic research paper.

The code performs spatial deconvolution, spatial clustering, co-localisation analysis,
distance-based enrichment, cancer programme scoring, differential expression,
and pathway enrichment across primary colorectal cancer (CRC) and colorectal liver metastases (CRLM).

This is a research pipeline, not a software package.

## Example output

Below is an example spatial clustering result from a colorectal liver metastasis (L2) slide,
showing transcriptionally distinct spatial domains inferred from deconvolved cell-type composition.

![Spatial clustering of CRLM L2 slide](figures/L2_spatial_clusters.png)


## Repository structure

Scripts are numbered in execution order.

### scRNA-seq preprocessing
- `2_scrna_h5ad.py` – build scRNA AnnData objects
- `3_scrna_qc.py` – scRNA quality control
- `4_scrna_umap.py` – scRNA visualisation

### Spatial preprocessing
- `5_spatial_raw.py` – load raw spatial data
- `6_spatial_qc.py` – spatial QC and filtering
- `7_cell2loc.py` – cell2location reference training
- `8_deconv.py` – spatial deconvolution
- `8b_split_deconv.py` – per-slide deconvolution splits

### Spatial analysis
- `9_anchor.py` – anchor-based distance calculations
- `10_group_assoc.py` – group-based association testing
- `10b_analysis.py` – pooled group statistics
- `11_spatial_cluster.py` – Leiden clustering of spatial spots
- `12_spatial_features.py` – spatial feature maps
- `13_coloc_d.py` – density-corrected co-localisation
- `14_coloc_matrix.py` – CLR-based co-variation matrices
- `15_consensus_cluster.py` – cross-slide consensus clustering

### Cancer programmes and enrichment
- `16_cancer_programmes.py` – tumour programme scoring
- `17_de_enrich.py` – DE and enrichment vs spatial features
- `18_cluster_de_gsea.py` – cluster-level DE + preranked GSEA
- `19_cluster_de_gsea_summary.py` – summarise DE/GSEA outputs

### Execution
- `workflow.sh` – runs the full pipeline in order


## Requirements

This pipeline was developed and run using **Python ≥ 3.10**.

### Core Python packages
Required for preprocessing, spatial analysis, statistics, and figure generation:

- numpy
- pandas
- scipy
- matplotlib
- seaborn
- statsmodels
- scanpy
- anndata
- pillow

### Spatial deconvolution and modelling
Required for reference training and spatial deconvolution steps:

- torch
- scvi-tools
- cell2location

### Pathway enrichment
- gseapy (optional)

  Used for online preranked GSEA (MSigDB / KEGG).  
  If unavailable, scripts fall back to embedded gene sets.

No fixed conda environment is enforced; the environment is intentionally kept flexible
to support HPC clusters and module-based installations.

---

## Compute requirements

This is a **research analysis pipeline**, not a lightweight software package.

### CPU
Most steps (QC, clustering, co-localisation, DE, plotting) run efficiently on CPU.

### GPU (optional but recommended)
Required in practice for **cell2location / scvi-tools** model training.

- NVIDIA GPU recommended
- Minimum: ~16 GB VRAM
- Comfortable: 24–48 GB VRAM

### Memory (RAM)
- Typical runs: 32–64 GB
- Large slides / pooled analyses: 64–128 GB recommended

The pipeline is designed to write intermediate outputs to disk to reduce peak memory usage.