"""
grantham.py — Grantham Physicochemical Distance Feature (f7)

Computes the Grantham distance between reference and alternate amino acids
for missense variants. High Grantham distance = radical substitution.

Reference: Grantham R. (1974). Amino acid difference formula to help explain
protein evolution. Science, 185(4154), 862-864.

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Grantham (1974) distance matrix (upper triangle; symmetric)
# Values represent physicochemical dissimilarity between amino acid pairs.
# Higher = more radical substitution.
GRANTHAM_MATRIX: dict[tuple[str, str], int] = {
    ("A", "R"): 112, ("A", "N"): 111, ("A", "D"): 126, ("A", "C"): 195,
    ("A", "Q"): 91,  ("A", "E"): 107, ("A", "G"): 60,  ("A", "H"): 86,
    ("A", "I"): 94,  ("A", "L"): 96,  ("A", "K"): 106, ("A", "M"): 84,
    ("A", "F"): 113, ("A", "P"): 27,  ("A", "S"): 99,  ("A", "T"): 58,
    ("A", "W"): 148, ("A", "Y"): 112, ("A", "V"): 64,
    ("R", "N"): 86,  ("R", "D"): 96,  ("R", "C"): 180, ("R", "Q"): 43,
    ("R", "E"): 54,  ("R", "G"): 125, ("R", "H"): 29,  ("R", "I"): 97,
    ("R", "L"): 102, ("R", "K"): 26,  ("R", "M"): 91,  ("R", "F"): 97,
    ("R", "P"): 103, ("R", "S"): 110, ("R", "T"): 71,  ("R", "W"): 101,
    ("R", "Y"): 77,  ("R", "V"): 96,
    ("N", "D"): 23,  ("N", "C"): 139, ("N", "Q"): 46,  ("N", "E"): 42,
    ("N", "G"): 80,  ("N", "H"): 68,  ("N", "I"): 149, ("N", "L"): 153,
    ("N", "K"): 94,  ("N", "M"): 142, ("N", "F"): 158, ("N", "P"): 91,
    ("N", "S"): 46,  ("N", "T"): 65,  ("N", "W"): 174, ("N", "Y"): 143,
    ("N", "V"): 133,
    ("D", "C"): 154, ("D", "Q"): 61,  ("D", "E"): 45,  ("D", "G"): 94,
    ("D", "H"): 81,  ("D", "I"): 168, ("D", "L"): 172, ("D", "K"): 101,
    ("D", "M"): 160, ("D", "F"): 177, ("D", "P"): 108, ("D", "S"): 65,
    ("D", "T"): 85,  ("D", "W"): 181, ("D", "Y"): 160, ("D", "V"): 152,
    ("C", "Q"): 154, ("C", "E"): 170, ("C", "G"): 159, ("C", "H"): 174,
    ("C", "I"): 198, ("C", "L"): 198, ("C", "K"): 202, ("C", "M"): 196,
    ("C", "F"): 205, ("C", "P"): 169, ("C", "S"): 112, ("C", "T"): 149,
    ("C", "W"): 215, ("C", "Y"): 194, ("C", "V"): 192,
    ("Q", "E"): 29,  ("Q", "G"): 87,  ("Q", "H"): 24,  ("Q", "I"): 109,
    ("Q", "L"): 113, ("Q", "K"): 53,  ("Q", "M"): 101, ("Q", "F"): 116,
    ("Q", "P"): 76,  ("Q", "S"): 68,  ("Q", "T"): 42,  ("Q", "W"): 130,
    ("Q", "Y"): 99,  ("Q", "V"): 96,
    ("E", "G"): 98,  ("E", "H"): 40,  ("E", "I"): 134, ("E", "L"): 138,
    ("E", "K"): 56,  ("E", "M"): 126, ("E", "F"): 140, ("E", "P"): 93,
    ("E", "S"): 80,  ("E", "T"): 65,  ("E", "W"): 152, ("E", "Y"): 122,
    ("E", "V"): 121,
    ("G", "H"): 98,  ("G", "I"): 135, ("G", "L"): 138, ("G", "K"): 127,
    ("G", "M"): 127, ("G", "F"): 153, ("G", "P"): 42,  ("G", "S"): 56,
    ("G", "T"): 59,  ("G", "W"): 184, ("G", "Y"): 147, ("G", "V"): 109,
    ("H", "I"): 94,  ("H", "L"): 99,  ("H", "K"): 32,  ("H", "M"): 87,
    ("H", "F"): 100, ("H", "P"): 77,  ("H", "S"): 89,  ("H", "T"): 47,
    ("H", "W"): 115, ("H", "Y"): 83,  ("H", "V"): 84,
    ("I", "L"): 5,   ("I", "K"): 102, ("I", "M"): 10,  ("I", "F"): 21,
    ("I", "P"): 95,  ("I", "S"): 142, ("I", "T"): 89,  ("I", "W"): 61,
    ("I", "Y"): 33,  ("I", "V"): 29,
    ("L", "K"): 107, ("L", "M"): 15,  ("L", "F"): 22,  ("L", "P"): 98,
    ("L", "S"): 145, ("L", "T"): 92,  ("L", "W"): 61,  ("L", "Y"): 36,
    ("L", "V"): 32,
    ("K", "M"): 95,  ("K", "F"): 102, ("K", "P"): 103, ("K", "S"): 121,
    ("K", "T"): 78,  ("K", "W"): 110, ("K", "Y"): 85,  ("K", "V"): 97,
    ("M", "F"): 28,  ("M", "P"): 87,  ("M", "S"): 135, ("M", "T"): 81,
    ("M", "W"): 67,  ("M", "Y"): 36,  ("M", "V"): 21,
    ("F", "P"): 114, ("F", "S"): 155, ("F", "T"): 103, ("F", "W"): 40,
    ("F", "Y"): 22,  ("F", "V"): 50,
    ("P", "S"): 74,  ("P", "T"): 38,  ("P", "W"): 147, ("P", "Y"): 110,
    ("P", "V"): 68,
    ("S", "T"): 58,  ("S", "W"): 177, ("S", "Y"): 144, ("S", "V"): 124,
    ("T", "W"): 128, ("T", "Y"): 92,  ("T", "V"): 69,
    ("W", "Y"): 37,  ("W", "V"): 88,
    ("Y", "V"): 55,
}

# Maximum Grantham distance in the matrix (C->W = 215)
MAX_GRANTHAM = 215.0

# Three-letter to one-letter amino acid code mapping
AA3_TO_1: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}


class GranthamFeature:
    """
    Computes the Grantham physicochemical distance for missense variants.

    Distance is normalized to [0, 1] relative to the maximum observed
    Grantham distance (Cys->Trp = 215). High score = radical substitution.
    """

    @staticmethod
    def get_distance(aa_ref: str, aa_alt: str) -> float | None:
        """
        Retrieve the Grantham distance between two amino acids.

        Args:
            aa_ref: Reference amino acid (single-letter code).
            aa_alt: Alternate amino acid (single-letter code).

        Returns:
            Grantham distance as a float, or None if not found.
        """
        aa_ref = aa_ref.upper()
        aa_alt = aa_alt.upper()

        if aa_ref == aa_alt:
            return 0.0

        key = (aa_ref, aa_alt)
        rev_key = (aa_alt, aa_ref)

        if key in GRANTHAM_MATRIX:
            return float(GRANTHAM_MATRIX[key])
        elif rev_key in GRANTHAM_MATRIX:
            return float(GRANTHAM_MATRIX[rev_key])

        return None

    @staticmethod
    def normalize(distance: float) -> float:
        """
        Normalize a Grantham distance to [0, 1].

        Args:
            distance: Raw Grantham distance (0-215).

        Returns:
            Normalized score (0.0-1.0).
        """
        return min(distance / MAX_GRANTHAM, 1.0)

    def score(self, variants: pd.DataFrame) -> list[float]:
        """
        Compute Grantham scores for all variants.

        Parses protein_change to extract reference and alternate amino acids.
        Returns 0.5 for variants where the change cannot be parsed or the
        amino acid pair is not in the matrix.

        Args:
            variants: DataFrame with column protein_change.

        Returns:
            List of f7 scores (0.0-1.0), one per variant row.
        """
        scores = []

        for _, row in variants.iterrows():
            protein_change = str(row.get("protein_change", ""))
            try:
                aa_ref, aa_alt = self._parse_amino_acids(protein_change)
                dist = self.get_distance(aa_ref, aa_alt)
                if dist is None:
                    logger.debug(
                        "Grantham distance not found for %s->%s; using 0.5",
                        aa_ref, aa_alt,
                    )
                    scores.append(0.5)
                else:
                    scores.append(self.normalize(dist))
            except (ValueError, AttributeError):
                scores.append(0.5)

        return scores

    @staticmethod
    def _parse_amino_acids(protein_change: str) -> tuple[str, str]:
        """
        Extract reference and alternate amino acids from a protein change string.

        Handles both three-letter (p.Gly226Asp) and one-letter (G226D) formats.

        Args:
            protein_change: Protein change string.

        Returns:
            Tuple of (ref_aa_1letter, alt_aa_1letter).

        Raises:
            ValueError: If the format cannot be parsed.
        """
        pc = protein_change.strip().lstrip("p.")

        if len(pc) < 3:
            raise ValueError(f"Too short: '{protein_change}'")

        # Three-letter format: Gly226Asp
        if pc[0].isupper() and len(pc) > 2 and pc[1].islower():
            aa3_ref = pc[:3]
            rest = pc[3:]
            aa3_alt = rest.lstrip("0123456789")

            aa1_ref = AA3_TO_1.get(aa3_ref, "")
            aa1_alt = AA3_TO_1.get(aa3_alt[:3] if len(aa3_alt) >= 3 else "", "")

            if aa1_ref and aa1_alt:
                return aa1_ref, aa1_alt

        # One-letter format: G226D
        if pc[0].isupper() and pc[0].isalpha():
            aa1_ref = pc[0]
            aa1_alt = pc[-1]
            if aa1_ref.isalpha() and aa1_alt.isalpha() and aa1_ref != aa1_alt:
                return aa1_ref, aa1_alt

        raise ValueError(f"Could not parse amino acids from '{protein_change}'")
