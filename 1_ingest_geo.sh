#1
#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

GSE="GSE225857"
PREFIX="GSE225nnn"

ROOT="${PWD}/${GSE}_ingest"
SUPPL="${ROOT}/suppl"
RAW="${ROOT}/raw"
META="${ROOT}/metadata"
SCRNA="${ROOT}/scRNA"
SPAT="${ROOT}/Spatial"
MANIFEST="${ROOT}/manifest.tsv"

mkdir -p "$SUPPL" "$RAW" "$META" "$SCRNA" "$SPAT"

cd "$SUPPL"
wget --show-progress --progress=dot:giga \
  https://ftp.ncbi.nlm.nih.gov/geo/series/GSE225nnn/GSE225857/suppl/GSE225857_RAW.tar

cd "$ROOT"
tar -xf "$SUPPL/GSE225857_RAW.tar" -C "$RAW"
find "$RAW" -type f -name "*.tar" -print0 | xargs -0 -r -I{} tar -xf {} -C "$RAW"
find "$RAW" -type f -name "*.gz" -print0 | xargs -0 -r gunzip -f || true

echo -e "sample_id\tpatient\tsample_type\tmodality\tn_cells\tn_genes\tmtx_nnz\tpath_matrix" > "$MANIFEST"

for mtx in $(find "$RAW" -type f -name "*matrix.mtx"); do
  d="$(dirname "$mtx")"
  bc="$d/barcodes.tsv"
  ft="$d/features.tsv"
  [[ -f "$bc" && -f "$ft" ]] || continue

  sid="$(echo "$mtx" | grep -Eo 'GSM[0-9]+' | head -n1 || echo "$(basename "$d")")"
  patient="$(echo "$mtx" | grep -Eo '(P|PT)[0-9]+' | head -n1 || echo UNKPAT)"
  stype="$(echo "$mtx" | grep -Eo 'CRC[_-]P|CRC[_-]N|LM|LN' | head -n1 | tr '-' '_' || echo UNKTYPE)"
  modality="scRNA"
  echo "$mtx" | grep -qi 'visium\|spatial\|tissue' && modality="Spatial"

  outroot="$SCRNA"
  [[ "$modality" == "Spatial" ]] && outroot="$SPAT"
  out="$outroot/$stype/$patient/$sid"
  mkdir -p "$out"

  cp -n "$mtx" "$out/matrix.mtx"
  cp -n "$bc"  "$out/barcodes.tsv"
  cp -n "$ft"  "$out/features.tsv"

  n_cells=$(wc -l < "$bc")
  n_genes=$(wc -l < "$ft")
  nnz=$(grep -v '^%' "$mtx" | head -n1 | awk '{print $3}')

  echo -e "${sid}\t${patient}\t${stype}\t${modality}\t${n_cells}\t${n_genes}\t${nnz}\t${out}/matrix.mtx" >> "$MANIFEST"
done
