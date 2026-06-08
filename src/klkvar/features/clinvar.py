"""
clinvar.py — ClinVar Prior Annotation Feature (f8)

Queries local ClinVar flat file for known pathogenic/benign annotations
of KLK variants. Returns a confidence-weighted prior score based on
ClinVar clinical significance classifications.

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import gzip
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# ClinVar significance -> score mapping
SIGNIFICANCE_SCORES: dict[str, float] = {
    "Pathogenic": 1.0,
    "Likely pathogenic": 0.85,
    "Pathogenic/Likely pathogenic": 0.9,
    "Uncertain significance": 0.5,
    "Likely benign": 0.15,
    "Benign": 0.0,
    "Benign/Likely benign": 0.05,
    "Conflicting interpretations of pathogenicity": 0.5,
}

KLK_GENE_IDS = {
    "KLK1": "3816", "KLK2": "3817", "KLK3": "354", "KLK4": "9622",
    "KLK5": "25818", "KLK6": "5653", "KLK7": "5650", "KLK8": "11202",
    "KLK9": "284366", "KLK10": "5655", "KLK11": "11012", "KLK12": "43849",
    "KLK13": "26085", "KLK14": "43847", "KLK15": "55554",
}


class ClinVarFeature:
    """
    Provides a ClinVar-based pathogenicity prior for KLK variants.

    Parses the ClinVar variant_summary.txt.gz flat file downloaded from
    the NCBI FTP site. Returns confidence-weighted scores based on
    clinical significance classifications.

    Attributes:
        data_dir: Path to data directory containing ClinVar files.
        _clinvar_klk: Pre-filtered DataFrame of KLK ClinVar entries.
    """

    def __init__(self, data_dir: Path) -> None:
        """
        Initialize ClinVarFeature.

        Args:
            data_dir: Path to data directory. Should contain
                      clinvar_klk.tsv (filtered ClinVar table).
        """
        self.data_dir = data_dir
        self._clinvar_klk: pd.DataFrame | None = None
        self._load_clinvar()

    def _load_clinvar(self) -> None:
        """
        Load filtered KLK ClinVar data from disk.

        Looks for data/clinvar_klk.tsv; falls back to parsing
        variant_summary.txt.gz if the filtered file is absent.
        """
        filtered_path = self.data_dir / "clinvar_klk.tsv"

        if filtered_path.exists():
            try:
                self._clinvar_klk = pd.read_csv(
                    filtered_path,
                    sep="\t",
                    low_memory=False,
                )
                logger.info(
                    "Loaded %d KLK ClinVar entries from %s",
                    len(self._clinvar_klk),
                    filtered_path,
                )
            except Exception as exc:
                logger.warning("Could not load ClinVar filtered file: %s", exc)
        else:
            self._parse_clinvar_bulk()

    def _parse_clinvar_bulk(self) -> None:
        """
        Parse the full ClinVar variant_summary.txt.gz and filter for KLK genes.

        Writes a filtered clinvar_klk.tsv for future runs.
        """
        bulk_gz = self.data_dir / "variant_summary.txt.gz"
        bulk_txt = self.data_dir / "variant_summary.txt"

        source = None
        if bulk_gz.exists():
            source = bulk_gz
        elif bulk_txt.exists():
            source = bulk_txt

        if source is None:
            logger.warning(
                "ClinVar variant_summary not found. "
                "Download from: "
                "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
            )
            return

        try:
            logger.info("Parsing ClinVar bulk file %s (this may take a minute)...", source)

            if str(source).endswith(".gz"):
                opener = gzip.open(source, "rt")
            else:
                opener = open(source, "r")

            klk_gene_names = set(KLK_GENE_IDS.keys())
            chunks = pd.read_csv(
                opener,
                sep="\t",
                low_memory=False,
                chunksize=100_000,
            )

            klk_rows = []
            for chunk in chunks:
                if "GeneSymbol" in chunk.columns:
                    mask = chunk["GeneSymbol"].isin(klk_gene_names)
                    klk_rows.append(chunk[mask])

            if klk_rows:
                self._clinvar_klk = pd.concat(klk_rows, ignore_index=True)
                filtered_path = self.data_dir / "clinvar_klk.tsv"
                self._clinvar_klk.to_csv(filtered_path, sep="\t", index=False)
                logger.info(
                    "Filtered %d KLK ClinVar entries; saved to %s",
                    len(self._clinvar_klk),
                    filtered_path,
                )
            else:
                logger.warning("No KLK entries found in ClinVar bulk file")

        except Exception as exc:
            logger.error("ClinVar parse error: %s", exc)

    def _lookup_variant(
        self,
        gene: str,
        protein_change: str,
    ) -> float:
        """
        Look up a variant by gene + protein_change in the ClinVar table.

        Also checks for other variants at the same protein position across
        KLK genes as a weaker positional prior.

        Args:
            gene: KLK gene name.
            protein_change: HGVS protein notation (e.g. 'p.Gly226Asp').

        Returns:
            Score between 0.0 and 1.0.
        """
        if self._clinvar_klk is None or len(self._clinvar_klk) == 0:
            return 0.5

        df = self._clinvar_klk
        pc_norm = protein_change.replace(" ", "")

        # Exact match on gene + protein change
        exact = df[
            (df.get("GeneSymbol", pd.Series(dtype=str)) == gene)
            & (
                df.get("Name", pd.Series(dtype=str)).str.contains(
                    pc_norm.replace("p.", ""), na=False, regex=False
                )
            )
        ]

        if len(exact) > 0:
            sig = str(exact["ClinicalSignificance"].iloc[0])
            score = SIGNIFICANCE_SCORES.get(sig, 0.5)
            logger.debug("ClinVar exact match for %s %s: %s -> %.2f", gene, protein_change, sig, score)
            return score

        # Positional prior: same position, any amino acid change, same gene
        import re
        pos_match = re.search(r"(\d+)", pc_norm)
        if pos_match:
            pos = pos_match.group(1)
            positional = df[
                (df.get("GeneSymbol", pd.Series(dtype=str)) == gene)
                & (
                    df.get("Name", pd.Series(dtype=str)).str.contains(
                        pos, na=False, regex=False
                    )
                )
            ]
            if len(positional) > 0:
                scores = [
                    SIGNIFICANCE_SCORES.get(str(sig), 0.5)
                    for sig in positional["ClinicalSignificance"]
                ]
                positional_score = sum(scores) / len(scores)
                # Attenuate positional prior (it's less certain than an exact match)
                return 0.5 + 0.5 * (positional_score - 0.5)

        return 0.5  # No information; neutral prior

    def score(self, variants: pd.DataFrame) -> list[float]:
        """
        Compute ClinVar prior scores for all variants.

        Args:
            variants: DataFrame with columns gene and protein_change.

        Returns:
            List of f8 scores (0.0-1.0), one per variant row.
        """
        return [
            self._lookup_variant(
                str(row.get("gene", "")),
                str(row.get("protein_change", "")),
            )
            for _, row in variants.iterrows()
        ]
