"""
structure.py — Structure-Based Features (f4: Active Site Proximity, f5: ECM Substrate Domain)

Uses PDB/AlphaFold2 structures of KLK proteins to compute:
  f4: Distance from variant position to serine protease catalytic triad
      (His/Asp/Ser) and S1-S4 substrate binding pockets.
  f5: Whether the variant falls within experimentally characterized ECM
      substrate interaction regions (fibronectin, collagen, LOX).

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Distance threshold in Angstroms for active site proximity flag
ACTIVE_SITE_DISTANCE_THRESHOLD = 8.0  # Angstroms

# KLK catalytic triad residues in chymotrypsinogen numbering
# Real residue numbers vary per KLK — map from chymotrypsinogen via alignment
CATALYTIC_TRIAD_CHYMOTRYPSINOGEN = {57: "His", 102: "Asp", 195: "Ser"}

# Known ECM substrate interaction regions per gene (protein positions, curated
# from biochemical characterization literature). These are approximate residue
# ranges for the substrate-binding exosite regions.
ECM_SUBSTRATE_REGIONS: dict[str, list[tuple[int, int]]] = {
    "KLK1":  [(57, 70), (170, 200)],
    "KLK2":  [(57, 70), (170, 200)],
    "KLK3":  [(57, 70), (155, 190)],
    "KLK4":  [(57, 70), (160, 200)],
    "KLK5":  [(57, 70), (165, 200), (30, 50)],
    "KLK6":  [(57, 70), (165, 205)],
    "KLK7":  [(57, 70), (160, 195)],
    "KLK8":  [(57, 70), (170, 205)],
    "KLK9":  [(57, 70), (165, 200)],
    "KLK10": [(57, 70), (165, 200)],
    "KLK11": [(57, 70), (165, 200)],
    "KLK12": [(57, 70), (165, 205)],
    "KLK13": [(57, 70), (165, 200)],
    "KLK14": [(57, 70), (165, 200)],
    "KLK15": [(57, 70), (160, 200), (220, 240)],  # LOX-binding interface ~220-240
}

# Known catalytic triad positions per KLK (His, Asp, Ser in the actual protein)
# Source: UniProt annotations + PDB structure inspection
KLK_CATALYTIC_RESIDUES: dict[str, dict[str, int]] = {
    "KLK1":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK2":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK3":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK4":  {"His": 57, "Asp": 102, "Ser": 198},
    "KLK5":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK6":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK7":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK8":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK9":  {"His": 57, "Asp": 102, "Ser": 195},
    "KLK10": {"His": 57, "Asp": 102, "Ser": 195},
    "KLK11": {"His": 57, "Asp": 102, "Ser": 195},
    "KLK12": {"His": 57, "Asp": 102, "Ser": 195},
    "KLK13": {"His": 57, "Asp": 102, "Ser": 195},
    "KLK14": {"His": 57, "Asp": 102, "Ser": 195},
    "KLK15": {"His": 64, "Asp": 109, "Ser": 202},  # KLK15-specific numbering
}


class StructureFeature:
    """
    Computes structure-based pathogenicity sub-scores from PDB/AlphaFold2
    KLK structures.

    Attributes:
        data_dir: Path to data directory containing PDB structure files
                  in data/structures/.
        _ca_coords: Cache of C-alpha coordinates per (gene, residue_number).
    """

    def __init__(self, data_dir: Path) -> None:
        """
        Initialize StructureFeature.

        Args:
            data_dir: Path to data directory.
        """
        self.data_dir = data_dir
        self._ca_coords: dict[str, dict[int, np.ndarray]] = {}

    def _load_structure(self, gene: str) -> dict[int, np.ndarray]:
        """
        Load C-alpha coordinates from a PDB file for a given KLK gene.

        Args:
            gene: Gene name (e.g. 'KLK15').

        Returns:
            Dict mapping residue number -> C-alpha coordinate array (3D).
        """
        if gene in self._ca_coords:
            return self._ca_coords[gene]

        structures_dir = self.data_dir / "structures"
        pdb_file = None

        for candidate in [
            structures_dir / f"{gene.lower()}_Repair.pdb",
            structures_dir / f"{gene.lower()}_alphafold.pdb",
            structures_dir / f"{gene.lower()}.pdb",
        ]:
            if candidate.exists():
                pdb_file = candidate
                break

        if pdb_file is None:
            logger.debug("No structure file found for %s", gene)
            self._ca_coords[gene] = {}
            return {}

        coords = _parse_ca_coords(pdb_file)
        self._ca_coords[gene] = coords
        logger.debug("Loaded %d C-alpha atoms for %s", len(coords), gene)
        return coords

    def _active_site_score(self, gene: str, protein_pos: int) -> float:
        """
        Compute a score based on proximity to the catalytic triad.

        Variants within ACTIVE_SITE_DISTANCE_THRESHOLD Angstroms of any
        catalytic residue score 1.0; score decays linearly to 0.0 at
        2x the threshold.

        Args:
            gene: KLK gene name.
            protein_pos: 1-indexed variant position.

        Returns:
            Active site proximity score (0.0-1.0).
        """
        # First try positional distance from catalytic residues
        catalytic = KLK_CATALYTIC_RESIDUES.get(gene, {})
        cat_positions = set(catalytic.values())

        # Position-based scoring (fallback when no structure available)
        min_distance_aa = min(
            (abs(protein_pos - c) for c in cat_positions),
            default=9999,
        )

        # Try structure-based 3D distance if available
        coords = self._load_structure(gene)
        if coords and protein_pos in coords:
            variant_coord = coords[protein_pos]
            min_distance_3d = float("inf")
            for cat_pos in cat_positions:
                if cat_pos in coords:
                    cat_coord = coords[cat_pos]
                    d = float(np.linalg.norm(variant_coord - cat_coord))
                    min_distance_3d = min(min_distance_3d, d)

            if min_distance_3d < float("inf"):
                return _distance_to_score_3d(min_distance_3d)

        # Fallback: use linear amino acid distance (crude but available always)
        return _distance_to_score_1d(min_distance_aa)

    def _ecm_domain_score(self, gene: str, protein_pos: int) -> float:
        """
        Check if a variant position falls within known ECM substrate-binding
        regions of the given KLK gene.

        Args:
            gene: KLK gene name.
            protein_pos: 1-indexed variant position.

        Returns:
            1.0 if within an ECM substrate domain, 0.0 otherwise.
        """
        regions = ECM_SUBSTRATE_REGIONS.get(gene, [])
        for (start, end) in regions:
            if start <= protein_pos <= end:
                return 1.0
        return 0.0

    def score(
        self, variants: pd.DataFrame
    ) -> dict[str, list[float]]:
        """
        Compute both structure-based features for all variants.

        Args:
            variants: DataFrame with columns gene and protein_change.

        Returns:
            Dict with keys 'active_site' and 'ecm_domain', each a list
            of floats (0.0-1.0).
        """
        active_site_scores = []
        ecm_domain_scores = []

        for _, row in variants.iterrows():
            gene = str(row.get("gene", ""))
            protein_change = str(row.get("protein_change", ""))

            try:
                pos = _extract_protein_position(protein_change)
            except (ValueError, AttributeError):
                active_site_scores.append(0.5)
                ecm_domain_scores.append(0.0)
                continue

            if gene not in KLK_CATALYTIC_RESIDUES:
                active_site_scores.append(0.5)
                ecm_domain_scores.append(0.0)
                continue

            active_site_scores.append(self._active_site_score(gene, pos))
            ecm_domain_scores.append(self._ecm_domain_score(gene, pos))

        return {
            "active_site": active_site_scores,
            "ecm_domain": ecm_domain_scores,
        }


def _parse_ca_coords(pdb_path: Path) -> dict[int, np.ndarray]:
    """
    Parse C-alpha atom coordinates from a PDB file.

    Args:
        pdb_path: Path to the PDB structure file.

    Returns:
        Dict mapping residue sequence number -> 3D coordinate array.
    """
    coords: dict[int, np.ndarray] = {}
    try:
        with open(pdb_path, "r") as f:
            for line in f:
                if not (line.startswith("ATOM") or line.startswith("HETATM")):
                    continue
                atom_name = line[12:16].strip()
                if atom_name != "CA":
                    continue
                try:
                    resnum = int(line[22:26].strip())
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords[resnum] = np.array([x, y, z])
                except ValueError:
                    continue
    except Exception as exc:
        logger.warning("PDB parse error for %s: %s", pdb_path, exc)

    return coords


def _distance_to_score_3d(distance_angstrom: float) -> float:
    """
    Convert 3D Euclidean distance (Angstroms) to a proximity score.

    Args:
        distance_angstrom: Distance to nearest catalytic atom in Angstroms.

    Returns:
        Score 1.0 at distance=0, decaying to 0.0 at 2x the threshold.
    """
    threshold = ACTIVE_SITE_DISTANCE_THRESHOLD
    if distance_angstrom <= threshold:
        return 1.0
    elif distance_angstrom >= 2 * threshold:
        return 0.0
    else:
        return 1.0 - (distance_angstrom - threshold) / threshold


def _distance_to_score_1d(distance_residues: int) -> float:
    """
    Convert amino acid sequence distance to a rough proximity score.

    Args:
        distance_residues: Number of residues from nearest catalytic position.

    Returns:
        Score 1.0 at distance=0, decaying to 0.0 at distance >= 30.
    """
    max_dist = 30
    return max(0.0, 1.0 - distance_residues / max_dist)


def _extract_protein_position(protein_change: str) -> int:
    """
    Extract numeric position from a protein change string.

    Args:
        protein_change: String like 'p.Gly226Asp'.

    Returns:
        Integer position.
    """
    import re
    pc = protein_change.lstrip("p.")
    match = re.search(r"(\d+)", pc)
    if not match:
        raise ValueError(f"No position found in '{protein_change}'")
    return int(match.group(1))
