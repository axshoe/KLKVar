"""
foldx.py — FoldX Thermodynamic Stability Feature (f2)

Computes ΔΔG (change in folding free energy) for KLK missense variants using
FoldX PositionScan on AlphaFold2/PDB structures. Destabilizing variants
(ΔΔG > +2 kcal/mol) receive high pathogenicity scores.

Requires FoldX binary installed locally. Academic license:
https://foldxsuite.crg.eu/academic-license-info

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ΔΔG thresholds (kcal/mol)
DDG_NEUTRAL = 0.0     # score approaches 0.5 here
DDG_PATHOGENIC = 2.0  # score = 1.0 at or above this
DDG_STABILIZING = -2.0  # score = 0.0 at or below this

# Chymotrypsinogen-to-KLK residue offset per gene (approximate, refined by alignment)
# KLK active site catalytic triad residues (chymotrypsinogen numbering: H57, D102, S195)
CATALYTIC_TRIAD_CHYMOTRYPSINOGEN = {57, 102, 195}


class FoldXFeature:
    """
    Runs FoldX PositionScan to compute ΔΔG for KLK missense variants.

    Attributes:
        data_dir: Path to data directory containing KLK structures and
                  a pre-computed DDG cache.
        foldx_path: Path to the FoldX binary. Searches PATH if not set.
        _cache: Dict mapping (gene, protein_change) -> float ddg.
    """

    def __init__(
        self,
        data_dir: Path,
        foldx_binary: str = "foldx",
    ) -> None:
        """
        Initialize FoldXFeature.

        Args:
            data_dir: Path to data directory.
            foldx_binary: Name or full path to the FoldX executable.
        """
        self.data_dir = data_dir
        self.foldx_binary = foldx_binary
        self._cache: dict[tuple[str, str], float] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        """Load pre-computed ΔΔG values from disk cache."""
        cache_file = self.data_dir / "foldx_ddg_cache.csv"
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file)
                for _, row in df.iterrows():
                    key = (str(row["gene"]), str(row["protein_change"]))
                    self._cache[key] = float(row["ddg"])
                logger.debug("Loaded %d cached FoldX ΔΔG entries", len(self._cache))
            except Exception as exc:
                logger.warning("Could not load FoldX cache: %s", exc)

    def _save_cache(self) -> None:
        """Persist computed ΔΔG values to disk."""
        cache_file = self.data_dir / "foldx_ddg_cache.csv"
        rows = [
            {"gene": k[0], "protein_change": k[1], "ddg": v}
            for k, v in self._cache.items()
        ]
        if rows:
            pd.DataFrame(rows).to_csv(cache_file, index=False)

    def _get_structure_path(self, gene: str) -> Path | None:
        """
        Locate the PDB/AlphaFold2 structure for a given KLK gene.

        Priority: repaired PDB structure > AlphaFold2 structure.
        Structure files should be in data/structures/

        Args:
            gene: Gene name (e.g. 'KLK15').

        Returns:
            Path to the structure file, or None if not found.
        """
        structures_dir = self.data_dir / "structures"
        repaired = structures_dir / f"{gene.lower()}_Repair.pdb"
        alphafold = structures_dir / f"{gene.lower()}_alphafold.pdb"

        if repaired.exists():
            return repaired
        elif alphafold.exists():
            return alphafold
        else:
            logger.warning("No structure found for %s in %s", gene, structures_dir)
            return None

    def _run_foldx_position_scan(
        self,
        gene: str,
        protein_change: str,
        structure_path: Path,
    ) -> float:
        """
        Run FoldX PositionScan for a single variant.

        Args:
            gene: Gene name (e.g. 'KLK15').
            protein_change: HGVS protein change (e.g. 'p.Gly226Asp').
            structure_path: Path to the repaired PDB structure.

        Returns:
            ΔΔG in kcal/mol. Returns 0.0 on failure.
        """
        # Parse protein change: p.Gly226Asp -> G226D (FoldX single-letter format)
        try:
            aa3_ref, pos_str, aa3_alt = self._parse_protein_change(protein_change)
            pos = int(pos_str)
        except (ValueError, TypeError) as exc:
            logger.warning("Could not parse protein_change '%s': %s", protein_change, exc)
            return 0.0

        aa1_ref = _AA3_TO_1.get(aa3_ref, "X")
        aa1_alt = _AA3_TO_1.get(aa3_alt, "X")
        if aa1_ref == "X" or aa1_alt == "X":
            logger.warning("Unknown amino acid in '%s'", protein_change)
            return 0.0

        mutation_str = f"{aa1_ref}{pos}{aa1_alt}"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # Write individual_list.txt for FoldX
            individual_list = tmp_path / "individual_list.txt"
            individual_list.write_text(f"{mutation_str};\n")

            cmd = [
                self.foldx_binary,
                "--command=PositionScan",
                f"--pdb={structure_path.name}",
                f"--pdb-dir={structure_path.parent}",
                f"--output-dir={tmp_path}",
                f"--mutant-file={individual_list}",
                "--numberOfRuns=1",
                "--water=-IGNORE",
                "--pH=7",
            ]

            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    cwd=tmp_path,
                )
                if result.returncode != 0:
                    logger.warning(
                        "FoldX failed for %s %s: %s",
                        gene, protein_change, result.stderr[:200],
                    )
                    return 0.0

                # Parse FoldX output file
                ddg = self._parse_foldx_output(tmp_path, structure_path.stem)
                return ddg

            except subprocess.TimeoutExpired:
                logger.warning("FoldX timed out for %s %s", gene, protein_change)
                return 0.0
            except FileNotFoundError:
                logger.error(
                    "FoldX binary not found at '%s'. "
                    "Install FoldX and ensure it is in your PATH. "
                    "Academic license: https://foldxsuite.crg.eu/academic-license-info",
                    self.foldx_binary,
                )
                return 0.0

    def _parse_foldx_output(self, output_dir: Path, pdb_stem: str) -> float:
        """
        Parse ΔΔG from FoldX output files.

        Args:
            output_dir: Directory where FoldX wrote output.
            pdb_stem: PDB filename without extension.

        Returns:
            ΔΔG in kcal/mol, or 0.0 on parse failure.
        """
        output_file = output_dir / f"PS_{pdb_stem}_scanning_output.txt"
        if not output_file.exists():
            # Try alternative naming
            candidates = list(output_dir.glob("PS_*_scanning_output.txt"))
            if candidates:
                output_file = candidates[0]
            else:
                logger.warning("FoldX output file not found in %s", output_dir)
                return 0.0

        try:
            lines = output_file.read_text().strip().split("\n")
            for line in lines[1:]:  # Skip header
                parts = line.split("\t")
                if len(parts) >= 2:
                    return float(parts[1])
        except Exception as exc:
            logger.warning("Could not parse FoldX output: %s", exc)

        return 0.0

    @staticmethod
    def _parse_protein_change(protein_change: str) -> tuple[str, str, str]:
        """
        Parse an HGVS protein change string into (ref_aa, position, alt_aa).

        Args:
            protein_change: String like 'p.Gly226Asp' or 'G226D'.

        Returns:
            Tuple of (three_letter_ref, position_str, three_letter_alt).

        Raises:
            ValueError: If the format cannot be parsed.
        """
        pc = protein_change.lstrip("p.")
        if len(pc) == 0:
            raise ValueError(f"Empty protein change: {protein_change}")

        # Handle 3-letter format: Gly226Asp
        if pc[0].isupper() and pc[1].islower():
            aa3_ref = pc[:3]
            rest = pc[3:]
            digits = ""
            for char in rest:
                if char.isdigit():
                    digits += char
                else:
                    break
            aa3_alt = rest[len(digits):]
            if len(aa3_alt) == 1:
                # Convert single-letter back to three-letter
                aa3_alt = _AA1_TO_3.get(aa3_alt, aa3_alt)
            return aa3_ref, digits, aa3_alt

        # Handle 1-letter format: G226D
        aa1_ref = pc[0]
        digits = ""
        for char in pc[1:]:
            if char.isdigit():
                digits += char
            else:
                break
        aa1_alt = pc[1 + len(digits):]
        aa3_ref = _AA1_TO_3.get(aa1_ref, aa1_ref)
        aa3_alt = _AA1_TO_3.get(aa1_alt, aa1_alt)
        return aa3_ref, digits, aa3_alt

    @staticmethod
    def ddg_to_score(ddg: float) -> float:
        """
        Convert ΔΔG (kcal/mol) to a 0-1 pathogenicity sub-score.

        Highly destabilizing variants (ΔΔG >= +2.0) score 1.0.
        Stabilizing variants (ΔΔG <= -2.0) score 0.0.
        Linear interpolation in between.

        Args:
            ddg: FoldX ΔΔG in kcal/mol.

        Returns:
            Pathogenicity sub-score between 0.0 and 1.0.
        """
        if ddg >= DDG_PATHOGENIC:
            return 1.0
        elif ddg <= DDG_STABILIZING:
            return 0.0
        else:
            span = DDG_PATHOGENIC - DDG_STABILIZING
            return (ddg - DDG_STABILIZING) / span

    def score(self, variants: pd.DataFrame) -> list[float]:
        """
        Compute FoldX ΔΔG scores for all variants.

        Uses disk cache for previously computed variants. Runs FoldX for
        new variants when the binary is available.

        Args:
            variants: DataFrame with columns gene and protein_change.

        Returns:
            List of f2 scores (0.0-1.0), one per variant row.
        """
        scores = []
        new_computations = 0

        for _, row in variants.iterrows():
            gene = str(row.get("gene", ""))
            protein_change = str(row.get("protein_change", ""))

            if not gene or not protein_change or protein_change == "nan":
                scores.append(0.5)
                continue

            key = (gene, protein_change)
            if key in self._cache:
                scores.append(self.ddg_to_score(self._cache[key]))
                continue

            structure_path = self._get_structure_path(gene)
            if structure_path is None:
                logger.warning("No structure for %s; using neutral FoldX score", gene)
                scores.append(0.5)
                continue

            ddg = self._run_foldx_position_scan(gene, protein_change, structure_path)
            self._cache[key] = ddg
            scores.append(self.ddg_to_score(ddg))
            new_computations += 1

        if new_computations > 0:
            self._save_cache()
            logger.info("Ran FoldX for %d new variants; cache updated", new_computations)

        return scores


# Amino acid conversion tables
_AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "X", "Stop": "X",
}
_AA1_TO_3 = {v: k for k, v in _AA3_TO_1.items()}
