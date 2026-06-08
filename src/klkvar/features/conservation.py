"""
conservation.py — Jensen-Shannon Divergence Conservation Feature (f3)

Computes per-position conservation across the 15 KLK paralogs and selected
vertebrate orthologs using a multiple sequence alignment (MAFFT). High
conservation (low JSdiv) at a position increases pathogenicity score for
variants at that site.

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")


class ConservationFeature:
    """
    Computes a conservation-based pathogenicity sub-score using Jensen-Shannon
    divergence from a KLK multiple sequence alignment.

    A highly conserved position (low column entropy) suggests strong functional
    constraint; variants there receive higher f3 scores.

    Attributes:
        data_dir: Path to data directory containing the MSA file.
        _jsd_cache: Dict mapping (gene, protein_position) -> float jsd score.
    """

    def __init__(self, data_dir: Path) -> None:
        """
        Initialize ConservationFeature.

        Args:
            data_dir: Path to data directory. Should contain
                      klk_alignment.fasta (pre-built MSA).
        """
        self.data_dir = data_dir
        self._jsd_cache: dict[tuple[str, int], float] = {}
        self._alignment: dict[str, str] = {}
        self._position_jsd: dict[int, float] = {}
        self._load_alignment()

    def _load_alignment(self) -> None:
        """
        Load the KLK MSA from disk and compute per-column JSD values.

        The alignment file klk_alignment.fasta should contain sequences for
        KLK1-KLK15 and vertebrate KLK15 orthologs, produced by:
            mafft --auto klk_sequences.fasta > klk_alignment.fasta
        """
        msa_path = self.data_dir / "klk_alignment.fasta"
        if not msa_path.exists():
            logger.warning(
                "MSA file not found at %s. "
                "Run: mafft --auto data/klk_sequences.fasta > data/klk_alignment.fasta",
                msa_path,
            )
            return

        try:
            seqs = _parse_fasta(msa_path)
            if not seqs:
                logger.warning("Empty MSA file: %s", msa_path)
                return

            self._alignment = seqs
            self._position_jsd = _compute_column_jsd(list(seqs.values()))
            logger.info(
                "Loaded MSA with %d sequences, %d positions",
                len(seqs),
                len(self._position_jsd),
            )
        except Exception as exc:
            logger.error("Failed to load MSA: %s", exc)

    def _build_msa(self) -> bool:
        """
        Attempt to build the MSA using MAFFT if not already present.

        Requires MAFFT installed and klk_sequences.fasta in data_dir.

        Returns:
            True if MSA was successfully built; False otherwise.
        """
        seqs_path = self.data_dir / "klk_sequences.fasta"
        msa_path = self.data_dir / "klk_alignment.fasta"

        if not seqs_path.exists():
            logger.error(
                "KLK sequences FASTA not found at %s. "
                "Download from UniProt: see SETUP.md.",
                seqs_path,
            )
            return False

        try:
            logger.info("Building KLK MSA with MAFFT...")
            result = subprocess.run(
                ["mafft", "--auto", str(seqs_path)],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode == 0:
                msa_path.write_text(result.stdout)
                logger.info("MSA written to %s", msa_path)
                self._load_alignment()
                return True
            else:
                logger.error("MAFFT failed: %s", result.stderr[:200])
                return False
        except FileNotFoundError:
            logger.error(
                "MAFFT binary not found. "
                "Install with: conda install -c bioconda mafft "
                "or from https://mafft.cbrc.jp/alignment/software/"
            )
            return False
        except subprocess.TimeoutExpired:
            logger.error("MAFFT timed out")
            return False

    @staticmethod
    def conservation_to_score(jsd: float) -> float:
        """
        Convert a Jensen-Shannon divergence value to a pathogenicity sub-score.

        High JSD means high column entropy (low conservation) -> lower score.
        Low JSD means low entropy (highly conserved) -> higher score.

        Args:
            jsd: Jensen-Shannon divergence (0.0-1.0).

        Returns:
            Conservation score (0.0-1.0); high = conserved = more likely pathogenic.
        """
        # JSD near 0 = conserved = high score
        # JSD near 1 = variable = low score
        return 1.0 - float(np.clip(jsd, 0.0, 1.0))

    def _protein_pos_to_alignment_col(
        self, gene: str, protein_pos: int
    ) -> int | None:
        """
        Map a protein position in a specific KLK to its alignment column.

        Accounts for gaps in the aligned sequence by counting only non-gap
        characters up to the requested position.

        Args:
            gene: Gene name (e.g. 'KLK15').
            protein_pos: 1-indexed amino acid position in the protein.

        Returns:
            0-indexed alignment column, or None if not found.
        """
        gene_key = None
        for k in self._alignment:
            if gene.upper() in k.upper():
                gene_key = k
                break

        if gene_key is None:
            return None

        seq = self._alignment[gene_key]
        aa_count = 0
        for col_idx, char in enumerate(seq):
            if char != "-":
                aa_count += 1
                if aa_count == protein_pos:
                    return col_idx

        return None

    def score(self, variants: pd.DataFrame) -> list[float]:
        """
        Compute conservation scores for all variants.

        Args:
            variants: DataFrame with columns gene and protein_change.

        Returns:
            List of f3 scores (0.0-1.0), one per variant row.
        """
        if not self._position_jsd:
            if not self._build_msa():
                logger.warning("MSA unavailable; returning neutral conservation scores")
                return [0.5] * len(variants)

        scores = []

        for _, row in variants.iterrows():
            gene = str(row.get("gene", ""))
            protein_change = str(row.get("protein_change", ""))

            try:
                pos = _extract_protein_position(protein_change)
            except (ValueError, AttributeError):
                scores.append(0.5)
                continue

            col = self._protein_pos_to_alignment_col(gene, pos)
            if col is not None and col in self._position_jsd:
                jsd = self._position_jsd[col]
                scores.append(self.conservation_to_score(jsd))
            else:
                scores.append(0.5)

        return scores


def _parse_fasta(path: Path) -> dict[str, str]:
    """
    Parse a FASTA file into a dict of header -> sequence.

    Args:
        path: Path to the FASTA file.

    Returns:
        Dict mapping sequence header to aligned sequence string.
    """
    sequences: dict[str, str] = {}
    current_header = None
    current_seq: list[str] = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_header is not None:
                    sequences[current_header] = "".join(current_seq)
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line.upper())

    if current_header is not None:
        sequences[current_header] = "".join(current_seq)

    return sequences


def _compute_column_jsd(sequences: list[str]) -> dict[int, float]:
    """
    Compute Jensen-Shannon divergence for each alignment column.

    JSD measures how much the amino acid distribution at a column diverges
    from the background distribution across the full alignment.

    Args:
        sequences: List of aligned sequences (must be the same length).

    Returns:
        Dict mapping column index (0-based) to JSD value (0.0-1.0).
    """
    if not sequences:
        return {}

    alignment_len = len(sequences[0])
    all_chars: list[str] = []

    # Build background distribution from all non-gap positions
    for seq in sequences:
        for char in seq:
            if char in AA_ORDER:
                all_chars.append(char)

    background = _aa_frequency(all_chars)
    jsd_per_col: dict[int, float] = {}

    for col_idx in range(alignment_len):
        column_chars = [
            seq[col_idx] for seq in sequences
            if col_idx < len(seq) and seq[col_idx] in AA_ORDER
        ]

        if len(column_chars) < 2:
            jsd_per_col[col_idx] = 0.5
            continue

        col_freq = _aa_frequency(column_chars)
        jsd = _jensen_shannon_divergence(col_freq, background)
        jsd_per_col[col_idx] = jsd

    return jsd_per_col


def _aa_frequency(chars: list[str]) -> np.ndarray:
    """
    Compute a normalized amino acid frequency vector.

    Args:
        chars: List of amino acid single-letter codes.

    Returns:
        Normalized frequency array of shape (20,) corresponding to AA_ORDER.
    """
    counts = np.zeros(len(AA_ORDER))
    for char in chars:
        if char in AA_ORDER:
            counts[AA_ORDER.index(char)] += 1
    total = counts.sum()
    if total == 0:
        return np.ones(len(AA_ORDER)) / len(AA_ORDER)
    return counts / total


def _jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute Jensen-Shannon divergence between two probability distributions.

    JSD(P||Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M) where M = 0.5*(P+Q).
    Returns a value in [0, 1] (using log base 2).

    Args:
        p: First probability distribution.
        q: Second probability distribution.

    Returns:
        JSD value between 0.0 and 1.0.
    """
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))

    jsd = 0.5 * kl_pm + 0.5 * kl_qm
    return float(np.clip(jsd, 0.0, 1.0))


def _extract_protein_position(protein_change: str) -> int:
    """
    Extract the numeric position from a protein change string.

    Args:
        protein_change: String like 'p.Gly226Asp' or 'G226D'.

    Returns:
        Integer position.

    Raises:
        ValueError: If no position can be parsed.
    """
    import re
    pc = protein_change.lstrip("p.")
    match = re.search(r"(\d+)", pc)
    if not match:
        raise ValueError(f"No position found in '{protein_change}'")
    return int(match.group(1))
