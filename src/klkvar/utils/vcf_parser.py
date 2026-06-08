"""
vcf_parser.py — VCF and CSV Input Parsers for KLKVar

Parses variant input from VCF files or CSV files into a standardized
DataFrame format used by the KLKVar pipeline.

Expected CSV columns (minimum): gene, protein_change
Optional CSV columns: chrom, pos, ref, alt, variant_id

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLS = {"gene", "protein_change"}

KLK_GENE_PATTERN = re.compile(r"KLK\d+", re.IGNORECASE)

# Chromosome 19 encompasses all KLK genes (19q13.33)
KLK_CHROM = "19"


def parse_csv(path: Path) -> pd.DataFrame:
    """
    Parse a CSV file containing variant information.

    The CSV must have at minimum 'gene' and 'protein_change' columns.
    Optional columns (chrom, pos, ref, alt) are used for gnomAD lookup.

    Args:
        path: Path to the CSV file.

    Returns:
        Standardized DataFrame with all required columns.

    Raises:
        ValueError: If required columns are missing.
    """
    logger.info("Parsing CSV: %s", path)
    df = pd.read_csv(path)

    # Normalize column names (strip whitespace, lowercase check)
    df.columns = [c.strip() for c in df.columns]

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(
            f"Input CSV missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # Standardize gene names to uppercase
    df["gene"] = df["gene"].str.strip().str.upper()

    # Standardize protein_change format
    df["protein_change"] = df["protein_change"].apply(_normalize_protein_change)

    # Add chrom if missing (all KLK genes are on chr19)
    if "chrom" not in df.columns:
        df["chrom"] = KLK_CHROM

    # Add variant_id if missing
    if "variant_id" not in df.columns:
        df["variant_id"] = df.apply(
            lambda r: f"{r['gene']}_{r['protein_change']}",
            axis=1,
        )

    logger.info("Parsed %d variants from CSV", len(df))
    return df.reset_index(drop=True)


def parse_vcf(path: Path) -> pd.DataFrame:
    """
    Parse a VCF file and extract missense variants in KLK genes.

    Expects standard VCF format (v4.x). Extracts chromosomal coordinates
    and attempts to identify the affected KLK gene from the INFO field
    or a pre-loaded annotation. Protein change must be provided in the
    INFO field as 'HGVS_P=p.Xxx000Yyy' or similar.

    Args:
        path: Path to the VCF file.

    Returns:
        Standardized DataFrame with variant information.
    """
    logger.info("Parsing VCF: %s", path)

    records = []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue  # Skip headers

            parts = line.strip().split("\t")
            if len(parts) < 8:
                continue

            chrom = parts[0].lstrip("chr")
            pos = parts[1]
            var_id = parts[2] if parts[2] != "." else None
            ref = parts[3]
            alt_field = parts[4]
            info = parts[7]

            # Handle multi-allelic sites: split by comma
            for alt in alt_field.split(","):
                gene, protein_change = _extract_from_info(info)
                if gene is None:
                    # Try to infer KLK gene from position (chr19: 51.1-51.6 Mb)
                    try:
                        if chrom == "19" and 51_000_000 <= int(pos) <= 51_600_000:
                            gene = "KLK_UNKNOWN"
                        else:
                            continue  # Skip non-KLK loci
                    except ValueError:
                        continue

                if protein_change is None:
                    logger.debug(
                        "No protein change in VCF INFO for %s:%s; skipping",
                        chrom, pos,
                    )
                    continue

                records.append({
                    "gene": gene.upper(),
                    "chrom": chrom,
                    "pos": int(pos) if pos.isdigit() else None,
                    "ref": ref,
                    "alt": alt,
                    "variant_id": var_id or f"{chrom}:{pos}:{ref}>{alt}",
                    "protein_change": _normalize_protein_change(protein_change),
                })

    if not records:
        logger.warning(
            "No KLK variants with protein changes found in VCF. "
            "Ensure INFO field contains gene annotation and HGVS protein notation."
        )

    df = pd.DataFrame(records)
    logger.info("Parsed %d KLK variants from VCF", len(df))
    return df.reset_index(drop=True)


def _extract_from_info(info: str) -> tuple[str | None, str | None]:
    """
    Extract gene name and protein change from a VCF INFO field.

    Supports common annotation formats:
      - VEP: SYMBOL=KLK15;HGVSp=ENSP00000384563.2:p.Gly226Asp
      - SnpEff: ANN=...KLK15|missense_variant|...|p.Gly226Asp|...

    Args:
        info: VCF INFO field string.

    Returns:
        Tuple of (gene_symbol, protein_change) or (None, None) if not found.
    """
    gene = None
    protein_change = None

    # VEP-style: SYMBOL=KLK15
    symbol_match = re.search(r"SYMBOL=([A-Za-z0-9_]+)", info)
    if symbol_match:
        candidate = symbol_match.group(1)
        if KLK_GENE_PATTERN.match(candidate):
            gene = candidate

    # SnpEff-style ANN field: look for KLK in annotation
    if gene is None:
        ann_match = re.search(r"ANN=([^;]+)", info)
        if ann_match:
            ann_parts = ann_match.group(1).split("|")
            for part in ann_parts:
                if KLK_GENE_PATTERN.match(part.strip()):
                    gene = part.strip()
                    break

    # GENE= format (some custom pipelines)
    if gene is None:
        gene_match = re.search(r"GENE=([A-Za-z0-9_]+)", info)
        if gene_match:
            candidate = gene_match.group(1)
            if KLK_GENE_PATTERN.match(candidate):
                gene = candidate

    # Protein change: HGVSp=...p.Xxx000Yyy
    hgvsp_match = re.search(r"[Hh][Gg][Vv][Ss][Pp]=[\w.]+:(p\.[A-Za-z0-9]+)", info)
    if hgvsp_match:
        protein_change = hgvsp_match.group(1)
    else:
        # SnpEff-style: look for p.XxxNNNYyy pattern
        pc_match = re.search(r"(p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2})", info)
        if pc_match:
            protein_change = pc_match.group(1)

    return gene, protein_change


def _normalize_protein_change(protein_change: str) -> str:
    """
    Normalize a protein change string to the format 'p.Xxx000Yyy'.

    Args:
        protein_change: Input protein change in various formats.

    Returns:
        Normalized protein change string.
    """
    if not isinstance(protein_change, str):
        return str(protein_change)

    pc = protein_change.strip()

    # Ensure 'p.' prefix
    if not pc.startswith("p."):
        if re.match(r"^[A-Z][0-9]+[A-Z]$", pc):
            # Single-letter format: G226D
            pc = "p." + pc
        elif re.match(r"^[A-Z][a-z]{2}[0-9]+[A-Z][a-z]{2}$", pc):
            # Three-letter without prefix: Gly226Asp
            pc = "p." + pc

    return pc
