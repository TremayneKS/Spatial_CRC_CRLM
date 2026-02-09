#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd


AXIS_RULES = [
    ("Angiogenesis_Vascular", re.compile(
        r"(angiogen|vegf|vascular|endothel|vasculogenesis|"
        r"ecm[- ]receptor|focal adhesion|cell adhesion|adhesion molecules|"
        r"tight junction|gap junction|nitric|smooth muscle|"
        r"leukocyte transendothel|platelet activation|"
        r"cardiac muscle|dilated cardiomyopathy|hypertrophic cardiomyopathy)",
        re.I
    )),
    ("ECM_Matrix_Stroma", re.compile(
        r"(ecm|collagen|integrin|proteoglycans|matrix|"
        r"focal adhesion|actin cytoskeleton|regulation of actin|"
        r"tgf|wnt|hedgehog|notch|"
        r"proteolysis|metalloproteinase|mmp)",
        re.I
    )),
    ("Hypoxia_Metabolism", re.compile(
        r"(hypoxia|hif|glycolysis|glucose|carbon metabolism|"
        r"oxidative phosphorylation|respiratory|tca|citrate|"
        r"fatty acid|peroxisome|ppar|"
        r"amino acid metabolism|glutathione|pentose phosphate)",
        re.I
    )),
    ("CellCycle_Prolif", re.compile(
        r"(cell cycle|e2f|dna replication|p53|"
        r"mismatch repair|base excision|homologous recombination|"
        r"nucleotide excision|ribosome|spliceosome|proteasome|"
        r"chromosome|mitotic|checkpoint)",
        re.I
    )),
    ("Immune_Inflamm", re.compile(
        r"(cytokine|chemokine|toll-like|jak-stat|"
        r"tnf|nf-?kappa|interferon|antigen|"
        r"t cell|b cell|nk cell|th1|th2|th17|"
        r"complement|il-|inflam|"
        r"leishmania|tuberculosis|viral|staph|salmonella)",
        re.I
    )),
    ("Liver_Hepatocyte", re.compile(
        r"(bile|drug metabolism|cytochrome p450|xenobiotic|retinol|"
        r"steroid hormone|fat digestion|urea|"
        r"glycine|serine|threonine|tryptophan|tyrosine|"
        r"valine|leucine|isoleucine|"
        r"ppar)",
        re.I
    )),
]


def classify_axis(term: str) -> str:
    t = str(term)
    for name, rx in AXIS_RULES:
        if rx.search(t):
            return name
    return "Other"


def load_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p)


def summarize_de_longform(
    de: pd.DataFrame,
    outdir: Path,
    top_n_per_dir: int,
    fdr: float,
    abs_lfc: float
) -> None:
    """
    Output: DE_Summary_TopGenes.csv (LONG FORM)
    One row per gene, filtered + topN per (Slide, Cluster, Direction).
    """
    need = {"Slide", "Cluster", "Gene", "LogFC", "Adj_Pval"}
    if not need.issubset(de.columns):
        raise SystemExit(f"[FATAL] DE missing columns: {sorted(list(need - set(de.columns)))}")

    df = de.copy()
    df["Adj_Pval"] = pd.to_numeric(df["Adj_Pval"], errors="coerce")
    df["LogFC"] = pd.to_numeric(df["LogFC"], errors="coerce")
    df = df.dropna(subset=["Slide", "Cluster", "Gene", "Adj_Pval", "LogFC"])

    df = df[(df["Adj_Pval"] <= fdr) & (df["LogFC"].abs() >= abs_lfc)].copy()
    if df.empty:
        (outdir / "DE_Summary_TopGenes.csv").write_text("")
        return

    df["Direction"] = np.where(df["LogFC"] >= 0, "UP", "DOWN")
    df["RankScore"] = df["LogFC"].abs() * (-np.log10(np.clip(df["Adj_Pval"].values, 1e-300, 1.0)))

    df = df.sort_values(["Slide", "Cluster", "Direction", "RankScore"], ascending=[True, True, True, False])
    df["RankInGroup"] = df.groupby(["Slide", "Cluster", "Direction"], sort=False).cumcount() + 1
    df = df[df["RankInGroup"] <= top_n_per_dir].copy()

    out = df[["Slide", "Cluster", "Direction", "RankInGroup", "Gene", "LogFC", "Adj_Pval", "RankScore"]].copy()
    out.to_csv(outdir / "DE_Summary_TopGenes.csv", index=False)


def summarize_gsea_longform(
    gsea: pd.DataFrame,
    outdir: Path,
    top_n_per_dir: int,
    fdr: float,
    min_abs_nes: float,
    max_terms_per_cluster_axis: int
) -> None:
    """
    Output:
      - GSEA_Summary_TopPathways.csv (LONG FORM): topN pathways per (Slide, Cluster, Library, Direction)
      - GSEA_Axis_Summary.csv: axis counts + best NES per axis per (Slide, Cluster)
    """
    need = {"Slide", "Cluster", "Library", "Pathway", "NES", "FDR"}
    if not need.issubset(gsea.columns):
        raise SystemExit(f"[FATAL] GSEA missing columns: {sorted(list(need - set(gsea.columns)))}")

    df = gsea.copy()
    df["NES"] = pd.to_numeric(df["NES"], errors="coerce")
    df["FDR"] = pd.to_numeric(df["FDR"], errors="coerce")
    if "P_Value" in df.columns:
        df["P_Value"] = pd.to_numeric(df["P_Value"], errors="coerce")
    else:
        df["P_Value"] = np.nan

    if "LeadingEdge" not in df.columns:
        df["LeadingEdge"] = ""

    df = df.dropna(subset=["Slide", "Cluster", "Library", "Pathway", "NES", "FDR"])
    df = df[(df["FDR"] <= fdr) & (df["NES"].abs() >= min_abs_nes)].copy()
    if df.empty:
        (outdir / "GSEA_Summary_TopPathways.csv").write_text("")
        (outdir / "GSEA_Axis_Summary.csv").write_text("")
        return

    df["Direction"] = np.where(df["NES"] >= 0, "UP", "DOWN")
    df["AbsNES"] = df["NES"].abs()
    df["Axis"] = df["Pathway"].map(classify_axis)

    df_top = df.sort_values(
        ["Slide", "Cluster", "Library", "Direction", "AbsNES"],
        ascending=[True, True, True, True, False]
    )
    df_top["RankInGroup"] = df_top.groupby(["Slide", "Cluster", "Library", "Direction"], sort=False).cumcount() + 1
    df_top = df_top[df_top["RankInGroup"] <= top_n_per_dir].copy()

    out_top = df_top[[
        "Slide", "Cluster", "Library", "Direction", "RankInGroup",
        "Axis", "Pathway", "NES", "FDR", "P_Value", "LeadingEdge"
    ]].copy()
    out_top.to_csv(outdir / "GSEA_Summary_TopPathways.csv", index=False)

    axis_rows = []
    for (slide, cluster, axis), sub in df.groupby(["Slide", "Cluster", "Axis"], sort=False):
        pos = sub[sub["NES"] > 0]["NES"]
        neg = sub[sub["NES"] < 0]["NES"]
        axis_rows.append({
            "Slide": slide,
            "Cluster": cluster,
            "Axis": axis,
            "N_terms": int(sub.shape[0]),
            "Best_Pos_NES": float(pos.max()) if not pos.empty else np.nan,
            "Best_Neg_NES": float(neg.min()) if not neg.empty else np.nan,
            "Best_AbsNES": float(sub["AbsNES"].max()),
            "Min_FDR": float(sub["FDR"].min()),
        })
    axis_df = pd.DataFrame(axis_rows)

    axis_df = axis_df.sort_values(
        ["Slide", "Cluster", "N_terms", "Best_AbsNES"],
        ascending=[True, True, False, False]
    )
    axis_df["AxisRank"] = axis_df.groupby(["Slide", "Cluster"], sort=False).cumcount() + 1
    axis_df = axis_df[axis_df["AxisRank"] <= max_terms_per_cluster_axis].copy()
    axis_df.to_csv(outdir / "GSEA_Axis_Summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--de", type=Path, required=True, help="Cluster_DE_TopGenes.csv")
    ap.add_argument("--gsea", type=Path, required=True, help="Cluster_GSEA_Results.csv")
    ap.add_argument("--out", type=Path, default=Path("analysis_Cluster_GSEA_summaries"))

    ap.add_argument("--de_top_n_per_dir", type=int, default=10)     
    ap.add_argument("--gsea_top_n_per_dir", type=int, default=5)    
    ap.add_argument("--axis_top_per_cluster", type=int, default=6)  

    ap.add_argument("--de_fdr", type=float, default=0.15)
    ap.add_argument("--de_abs_lfc", type=float, default=0.15)

    ap.add_argument("--gsea_fdr", type=float, default=0.25)
    ap.add_argument("--gsea_abs_nes", type=float, default=0.8)

    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    de = load_csv(args.de)
    gsea = load_csv(args.gsea)

    summarize_de_longform(
        de,
        args.out,
        top_n_per_dir=args.de_top_n_per_dir,
        fdr=args.de_fdr,
        abs_lfc=args.de_abs_lfc
    )
    summarize_gsea_longform(
        gsea,
        args.out,
        top_n_per_dir=args.gsea_top_n_per_dir,
        fdr=args.gsea_fdr,
        min_abs_nes=args.gsea_abs_nes,
        max_terms_per_cluster_axis=args.axis_top_per_cluster
    )

    print(f"[DONE] {args.out}/DE_Summary_TopGenes.csv")
    print(f"[DONE] {args.out}/GSEA_Summary_TopPathways.csv")
    print(f"[DONE] {args.out}/GSEA_Axis_Summary.csv")


if __name__ == "__main__":
    main()