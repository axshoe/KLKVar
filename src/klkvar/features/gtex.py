"""
gtex.py — GTEx Tissue Expression Weighting Feature (f9)

Weights KLK variant pathogenicity by the expression level of the affected
gene in hEDS-relevant tissues. KLK15 is expressed in fibroblasts and
cardiac tissue. PSA (KLK3) is prostate-specific and receives low weights
for a connective tissue disease context.

Data source: GTEx v10 median TPM per tissue per gene.
API: https://gtexportal.org/api/v2/expression/geneExpression

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
import time
from pathlib import Path

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

GTEX_API_URL = "https://gtexportal.org/api/v2/expression/geneExpression"

# Tissues most relevant to hEDS pathogenesis, in priority order
HEDS_RELEVANT_TISSUES = [
    "Skin - Sun Exposed (Lower leg)",
    "Skin - Not Sun Exposed (Suprapubic)",
    "Artery - Tibial",
    "Heart - Left Ventricle",
    "Colon - Sigmoid",
    "Fibroblasts - EBV-transformed lymphocytes",
    "Nerve - Tibial",
    "Adipose - Subcutaneous",
]

# Known tissue specificity priors for KLK genes in connective tissue context
# Based on Human Protein Atlas and published KLK biology.
# 1.0 = broadly expressed in connective tissue; 0.0 = highly tissue-restricted elsewhere
KLK_TISSUE_PRIORS: dict[str, float] = {
    "KLK1":  0.7,   # expressed in kidney, pancreas; some connective tissue
    "KLK2":  0.3,   # primarily prostate
    "KLK3":  0.1,   # PSA: prostate-specific; low prior in hEDS context
    "KLK4":  0.6,   # enamel/skin
    "KLK5":  0.8,   # skin/ECM; Netherton syndrome involvement
    "KLK6":  0.7,   # brain/skin; broad expression
    "KLK7":  0.7,   # skin/cornified layers
    "KLK8":  0.6,   # skin/brain
    "KLK9":  0.6,   # broad expression
    "KLK10": 0.6,   # breast/prostate; moderate connective tissue
    "KLK11": 0.6,   # broad expression
    "KLK12": 0.7,   # skin/breast
    "KLK13": 0.6,   # skin/endocrine tissues
    "KLK14": 0.7,   # skin/testis
    "KLK15": 0.9,   # connective tissue, cardiac; directly implicated in hEDS
}


class GTExFeature:
    """
    Computes a tissue-expression-weighted pathogenicity context score for
    KLK variants in hEDS-relevant tissues.

    High expression of the affected KLK gene in connective/cardiac/skin
    tissues increases the prior probability that a damaging variant in
    that gene is relevant to hEDS.

    Attributes:
        data_dir: Path to data directory for caching expression data.
        _expression_cache: Dict mapping gene -> median TPM in hEDS-relevant tissues.
    """

    def __init__(self, data_dir: Path) -> None:
        """
        Initialize GTExFeature.

        Args:
            data_dir: Path to data directory.
        """
        self.data_dir = data_dir
        self._expression_cache: dict[str, float] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        """Load cached GTEx expression values from disk."""
        cache_file = self.data_dir / "gtex_klk_expression.csv"
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file)
                for _, row in df.iterrows():
                    self._expression_cache[str(row["gene"])] = float(row["expression_score"])
                logger.debug("Loaded %d GTEx expression entries from cache", len(self._expression_cache))
            except Exception as exc:
                logger.warning("Could not load GTEx cache: %s", exc)

    def _save_cache(self) -> None:
        """Persist expression scores to disk."""
        cache_file = self.data_dir / "gtex_klk_expression.csv"
        rows = [{"gene": k, "expression_score": v} for k, v in self._expression_cache.items()]
        if rows:
            pd.DataFrame(rows).to_csv(cache_file, index=False)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _fetch_gtex_expression(self, gene_symbol: str) -> float:
        """
        Fetch median TPM expression from GTEx API for hEDS-relevant tissues.

        Args:
            gene_symbol: HGNC gene symbol (e.g. 'KLK15').

        Returns:
            Mean of median TPM across hEDS-relevant tissues,
            normalized to [0, 1] relative to the maximum observed KLK expression.
        """
        params = {
            "gencodeId": gene_symbol,
            "datasetId": "gtex_v10",
            "format": "json",
        }

        try:
            response = requests.get(GTEX_API_URL, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()

            expressions = data.get("data", [])
            if not expressions:
                logger.debug("No GTEx data for %s", gene_symbol)
                return KLK_TISSUE_PRIORS.get(gene_symbol, 0.5)

            # Filter to hEDS-relevant tissues and compute mean median TPM
            relevant_tpm = []
            for item in expressions:
                tissue_name = item.get("tissueSiteDetail", "")
                if any(t in tissue_name for t in HEDS_RELEVANT_TISSUES):
                    median_tpm = item.get("median", 0.0)
                    if median_tpm is not None:
                        relevant_tpm.append(float(median_tpm))

            if not relevant_tpm:
                return KLK_TISSUE_PRIORS.get(gene_symbol, 0.5)

            mean_tpm = sum(relevant_tpm) / len(relevant_tpm)
            # Normalize: KLK genes are generally low-medium expressors
            # Use 50 TPM as a practical ceiling for normalization
            return min(mean_tpm / 50.0, 1.0)

        except requests.exceptions.RequestException as exc:
            logger.warning("GTEx API unavailable for %s: %s", gene_symbol, exc)
            return KLK_TISSUE_PRIORS.get(gene_symbol, 0.5)

    def get_expression_score(self, gene: str) -> float:
        """
        Get the tissue-expression context score for a KLK gene.

        Uses cached values when available. Falls back to curated priors
        when the API is unavailable.

        Args:
            gene: KLK gene symbol (e.g. 'KLK15').

        Returns:
            Expression context score (0.0-1.0).
        """
        if gene in self._expression_cache:
            return self._expression_cache[gene]

        # Use tissue priors as fallback before trying API
        prior = KLK_TISSUE_PRIORS.get(gene, 0.5)

        try:
            score = self._fetch_gtex_expression(gene)
            # Blend with tissue prior (50/50) for robustness
            blended = 0.5 * score + 0.5 * prior
            self._expression_cache[gene] = blended
            self._save_cache()
            time.sleep(0.3)  # polite rate limiting
            return blended
        except Exception as exc:
            logger.warning("GTEx fetch failed for %s, using prior: %s", gene, exc)
            self._expression_cache[gene] = prior
            return prior

    def score(self, variants: pd.DataFrame) -> list[float]:
        """
        Compute GTEx tissue expression context scores for all variants.

        Args:
            variants: DataFrame with column gene.

        Returns:
            List of f9 scores (0.0-1.0), one per variant row.
        """
        return [
            self.get_expression_score(str(row.get("gene", "")))
            for _, row in variants.iterrows()
        ]
