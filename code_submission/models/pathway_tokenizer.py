"""Pathway dictionaries and gene->pathway membership specs for the pathway encoder.

``build_pathway_spec`` turns one omic's feature names into the edge index used by
``models/proposed.py`` (num_pathways, gene_idx, pw_idx, pw_deg, unmapped_idx).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# Pathway databases
# =============================================================================

PATHWAY_FILES = {
    "hallmark": ROOT / "resources/msigdb/h.all.v7.4.symbols.gmt",
    "pathformer": ROOT / "third_party/pathformer/reference/Pathformer_pathway.txt",
}


def load_pathway_sets(source: str) -> dict[str, set[str]]:
    """Load pathway -> set of uppercase HGNC gene symbols from local files.

    ``pathformer+hallmark`` is the union of both databases (names do not collide).
    """
    if source == "pathformer+hallmark":
        return dict(sorted({**load_pathway_sets("pathformer"), **load_pathway_sets("hallmark")}.items()))
    if source not in PATHWAY_FILES:
        raise ValueError(f"Unknown pathway source '{source}'. Expected one of {list(PATHWAY_FILES)}")
    path = PATHWAY_FILES[source]
    if not path.is_file():
        raise FileNotFoundError(f"Pathway file not found: {path}")

    pathways: dict[str, set[str]] = {}
    if source == "hallmark":
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            name = parts[0].strip()
            genes = {g.strip().upper() for g in parts[2:] if g.strip()}
            if name and genes:
                pathways[name] = genes
    elif source == "pathformer":
        df = pd.read_csv(path, sep="\t")
        for _, row in df.iterrows():
            name = str(row["name"]).strip()
            genes = {g.strip().upper() for g in str(row["gene"]).split(",") if g.strip()}
            if name and genes:
                pathways[name] = genes

    return dict(sorted(pathways.items()))


# =============================================================================
# RPPA antibody name -> gene symbol(s)
# =============================================================================

# Curated RPPA antibody base name (uppercased, stripped of hyphens/underscores/phospho/TCPA suffix)
# -> HGNC gene symbol(s). Multi-isoform antibodies map to their target paralogs so each
# phospho-site/antibody receives independent learned edge weights into its pathways.
# Hand-curated; reference annotation (MD Anderson RPPA core, distributed by GDC):
# resources/gdc/TCGA_antibodies_descriptions.gencode.v36.tsv
# (https://gdc.cancer.gov/about-data/gdc-data-processing/gdc-reference-files).
# Paralog sets differ from that file for some pan/phospho antibodies (P38, P90RSK, JNK, PKC-pan, ...),
# and the PDK1 antibody falls through to PDK1 although the reference target is PDPK1.
RPPA_ALIAS_TO_GENES: dict[str, list[str]] = {
    "1433BETA": ["YWHAB"],
    "1433EPSILON": ["YWHAE"],
    "1433ZETA": ["YWHAZ"],
    "4EBP1": ["EIF4EBP1"],
    "53BP1": ["TP53BP1"],
    "ACC": ["ACACA", "ACACB"],
    "ACC1": ["ACACA"],
    "ACETYLATUBULIN": ["TUBA1B"],
    "ADAR1": ["ADAR"],
    "AKT": ["AKT1", "AKT2", "AKT3"],
    "AMPK": ["PRKAA1", "PRKAA2"],
    "AMPKALPHA": ["PRKAA1", "PRKAA2"],
    "ANNEXIN1": ["ANXA1"],
    "ANNEXINVII": ["ANXA7"],
    "ARAF": ["ARAF"],
    "BAK": ["BAK1"],
    "BAP1C4": ["BAP1"],
    "BCLXL": ["BCL2L1"],
    "BECLIN": ["BECN1"],
    "BETACATENIN": ["CTNNB1"],
    "BIM": ["BCL2L11"],
    "BRAF": ["BRAF"],
    "CABL": ["ABL1"],
    "CASPASE3": ["CASP3"],
    "CASPASE7": ["CASP7"],
    "CASPASE8": ["CASP8"],
    "CAVEOLIN1": ["CAV1"],
    "CD20": ["MS4A1"],
    "CD26": ["DPP4"],
    "CD31": ["PECAM1"],
    "CD49B": ["ITGA2"],
    "CHK1": ["CHEK1"],
    "CHK2": ["CHEK2"],
    "CIAP": ["BIRC2"],
    "CJUN": ["JUN"],
    "CKIT": ["KIT"],
    "CLAUDIN7": ["CLDN7"],
    "CMET": ["MET"],
    "CMYC": ["MYC"],
    "COLLAGENVI": ["COL6A1"],
    "CRAF": ["RAF1"],
    "CYCLINB1": ["CCNB1"],
    "CYCLIND1": ["CCND1"],
    "CYCLINE1": ["CCNE1"],
    "CYCLINE2": ["CCNE2"],
    "DJ1": ["PARK7"],
    "ECADHERIN": ["CDH1"],
    "EIF4G": ["EIF4G1"],
    "ERALPHA": ["ESR1"],
    "ERK2": ["MAPK1"],
    "FIBRONECTIN": ["FN1"],
    "FOXO3A": ["FOXO3"],
    "GCN5L2": ["KAT2A"],
    "GSK3": ["GSK3A", "GSK3B"],
    "GSK3ALPHABETA": ["GSK3A", "GSK3B"],
    "HER2": ["ERBB2"],
    "HER3": ["ERBB3"],
    "HEREGULIN": ["NRG1"],
    "HSP70": ["HSPA1A"],
    "JAB1": ["COPS5"],
    "JNK": ["MAPK8", "MAPK9", "MAPK10"],
    "JNK2": ["MAPK9"],
    "KU80": ["XRCC5"],
    "LKB1": ["STK11"],
    "MAPK": ["MAPK1", "MAPK3"],
    "MEK1": ["MAP2K1"],
    "MIG6": ["ERRFI1"],
    "MRE11": ["MRE11A", "MRE11"],
    "MRE11A": ["MRE11", "MRE11A"],
    "MYOSINIIA": ["MYH9"],
    "NCADHERIN": ["CDH2"],
    "NFKBP65": ["RELA"],
    "P16INK4A": ["CDKN2A"],
    "P21": ["CDKN1A"],
    "P27": ["CDKN1B"],
    "P38": ["MAPK14"],
    "P38MAPK": ["MAPK14"],
    "P53": ["TP53"],
    "P62LCKLIGAND": ["SQSTM1"],
    "P70S6K": ["RPS6KB1"],
    "P70S6K1": ["RPS6KB1"],
    "P90RSK": ["RPS6KA1"],
    "PAI1": ["SERPINE1"],
    "PARP": ["PARP1"],
    "PAXILLIN": ["PXN"],
    "PCADHERIN": ["CDH3"],
    "PDL1": ["CD274"],
    "PI3KP110ALPHA": ["PIK3CA"],
    "PI3KP85": ["PIK3R1"],
    "PKCALPHA": ["PRKCA"],
    "PKCDELTA": ["PRKCD"],
    "PKCPANBETAII": ["PRKCB"],
    "PR": ["PGR"],
    "PRAS40": ["AKT1S1"],
    "RAB11": ["RAB11A", "RAB11B"],
    "RAPTOR": ["RPTOR"],
    "RB": ["RB1"],
    "S6": ["RPS6"],
    "SCD1": ["SCD"],
    "SF2": ["SRSF1"],
    "SHC": ["SHC1"],
    "SHP2": ["PTPN11"],
    "SMAC": ["DIABLO"],
    "SNAIL": ["SNAI1"],
    "STAT5ALPHA": ["STAT5A"],
    "STATHMIN": ["STMN1"],
    "TAZ": ["WWTR1"],
    "TRANSGLUTAMINASE": ["TGM2"],
    "TTF1": ["NKX2-1"],
    "TUBERIN": ["TSC2"],
    "VEGFR2": ["KDR"],
    "YAP": ["YAP1"],
    "YB1": ["YBX1"],
}


def rppa_feature_to_genes(feature_name: str) -> list[str]:
    """Map an RPPA antibody/phospho-protein feature name to HGNC gene symbol(s)."""
    s = str(feature_name).strip()
    # Keep direct HGNC symbols like NKX2-1 intact before hyphen stripping
    upper_raw = s.upper()
    # Strip TCPA antibody validation suffixes: -R-V, -M-V, -R-C, -M-E, -G-C
    s = re.sub(r"-[RMG]-[VCE]$", "", s)
    # Strip phosphorylation / cleavage / acetylation site annotations
    s = re.sub(r"_p[STY]\d.*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"_?cleaved.*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"LYS\d+$", "", s, flags=re.IGNORECASE)
    # Keep true hyphenated HGNC symbols intact before hyphen stripping
    if s.upper() == "NKX2-1":
        return ["NKX2-1"]
    norm = re.sub(r"[-_]", "", s).upper()
    if norm in RPPA_ALIAS_TO_GENES:
        return RPPA_ALIAS_TO_GENES[norm]
    if upper_raw in RPPA_ALIAS_TO_GENES:
        return RPPA_ALIAS_TO_GENES[upper_raw]
    return [norm]


# =============================================================================
# Feature -> pathway edge index
# =============================================================================

#
#   genes = [A, B, C, D, E, F]          nó chính là danh sách gene 
#   pathway_dict  = {
#                       P1: {A, B, C}, 
#                       P2: {C}, 
#                       P3: {D}
#                   }
#
# Mỗi cặp (gene thuộc pathway) là 1 cạnh; cạnh e nối gene gene_idx[e] -> pathway pw_idx[e]:
#   cạnh:          A-P1 B-P1 C-P1 C-P2 D-P3 
#   gene_idx     = [0,   1,   2,   2,   3]
#   pw_idx       = [0,   0,   0,   1,   2]
#   pw_deg       = [3, 1, 1]     # số gene khớp của từng pathway 
#   unmapped_idx = [4, 5]        # E, F không thuộc pathway nào -> đi nhánh residual

def build_pathway_spec(
    feature_names: Sequence[str],
    pathway_dict: dict[str, set[str]],
    feature_mapper: Callable[[str], Sequence[str]] | None = None,
) -> dict:
    """Build edge-indexed gene->pathway membership specification for one omic.

    Returns ``num_pathways``, the edge lists ``gene_idx`` / ``pw_idx`` (edge e links
    feature ``gene_idx[e]`` to pathway ``pw_idx[e]``), ``pw_deg`` (matched features per
    pathway, at least 1) and ``unmapped_idx`` (features in no pathway).
    """
    # --- gene symbol -> feature column(s) ---
    symbol_to_indices: dict[str, list[int]] = {}
    for idx, feat in enumerate(feature_names):
        syms = feature_mapper(str(feat)) if feature_mapper is not None else [feat]
        for sym in syms:
            sym = str(sym).strip().upper()
            if sym:
                symbol_to_indices.setdefault(sym, []).append(idx)

    # --- edges feature -> pathway ---
    gene_idx: list[int] = []
    pw_idx: list[int] = []
    pw_deg: list[int] = []
    for p_i, p_name in enumerate(sorted(pathway_dict)):
        matched = sorted({i for g in pathway_dict[p_name] for i in symbol_to_indices.get(g, [])})
        gene_idx += matched
        pw_idx += [p_i] * len(matched)
        pw_deg.append(max(len(matched), 1))

    # --- features outside every pathway (residual branch) ---
    mapped = set(gene_idx)
    unmapped_idx = [i for i in range(len(feature_names)) if i not in mapped]

    return {
        "num_pathways": len(pathway_dict),
        "gene_idx": gene_idx,
        "pw_idx": pw_idx,
        "pw_deg": pw_deg,
        "unmapped_idx": unmapped_idx,
    }

