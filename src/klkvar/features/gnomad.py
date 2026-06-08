"""
gnomad.py — gnomAD v4 Allele Frequency Feature (f1)

Fetches population allele frequencies for KLK variants from the gnomAD v4
GraphQL API. Score is 1.0 for ultrarare variants (MAF < 0.0001) and decays
linearly to 0.0 at MAF = 0.01.

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
import time
from pathlib import Path

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

GNOMAD_API_URL = "https://gnomad.broadinstitute.org/api"
GNOMAD_DATASET = "gnomad_r4"
MAF_PATHOGENIC_THRESHOLD = 0.0001  # score = 1.0 below this
MAF_BENIGN_THRESHOLD = 0.01         # score = 0.0 above this


class GnomADFeature:
    """
    Fetches gnomAD v4 allele frequencies and converts to a 0-1 pathogenicity
    sub-score for use in the KLKVar CPS model.

    Attributes:
        data_dir: Path to the data directory. Used for caching query results.
        cache: Dict mapping (chrom, pos, ref, alt) -> float frequency.
    """

    def __init__(self, data_dir: Path) -> None:
        """
        Initialize GnomADFeature.

        Args:
            data_dir: Path to data directory for caching.
        """
        self.data_dir = data_dir
        self._cache: dict[tuple, float] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        """Load previously fetched frequencies from disk cache."""
        cache_file = self.data_dir / "gnomad_cache.csv"
        if cache_file.exists():
            try:
                df = pd.read_csv(cache_file, dtype={"chrom": str})
                for _, row in df.iterrows():
                    key = (
                        str(row["chrom"]),
                        int(row["pos"]),
                        str(row["ref"]),
                        str(row["alt"]),
                    )
                    self._cache[key] = float(row["af"])
                logger.debug("Loaded %d cached gnomAD entries", len(self._cache))
            except Exception as exc:
                logger.warning("Could not load gnomAD cache: %s", exc)

    def _save_cache(self) -> None:
        """Persist fetched frequencies to disk."""
        cache_file = self.data_dir / "gnomad_cache.csv"
        rows = [
            {"chrom": k[0], "pos": k[1], "ref": k[2], "alt": k[3], "af": v}
            for k, v in self._cache.items()
        ]
        if rows:
            pd.DataFrame(rows).to_csv(cache_file, index=False)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _query_gnomad(
        self,
        chrom: str,
        pos: int,
        ref: str,
        alt: str,
        dataset: str = GNOMAD_DATASET,
    ) -> float:
        """
        Query gnomAD v4 API for the allele frequency of a specific variant.

        Args:
            chrom: Chromosome (e.g. '19' for all KLK genes).
            pos: Genomic position (GRCh38).
            ref: Reference allele.
            alt: Alternate allele.
            dataset: gnomAD dataset version string.

        Returns:
            Allele frequency as a float (0.0 if variant absent in gnomAD).
        """
        query = """
        {
          variant(dataset: %s, variantId: "%s-%d-%s-%s") {
            genome {
              af
            }
          }
        }
        """ % (dataset, chrom, pos, ref, alt)

        response = requests.post(
            GNOMAD_API_URL,
            json={"query": query},
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()

        try:
            af = data["data"]["variant"]["genome"]["af"]
            return float(af) if af is not None else 0.0
        except (KeyError, TypeError):
            return 0.0

    @staticmethod
    def maf_to_score(maf: float) -> float:
        """
        Convert allele frequency to a 0-1 pathogenicity contribution.

        Rare variants (MAF < 1e-4) score 1.0. Common variants (MAF > 0.01)
        score 0.0. Linear interpolation in between.

        Args:
            maf: Minor allele frequency from gnomAD.

        Returns:
            Score between 0.0 and 1.0.
        """
        if maf <= MAF_PATHOGENIC_THRESHOLD:
            return 1.0
        elif maf >= MAF_BENIGN_THRESHOLD:
            return 0.0
        else:
            # Linear decay from 1 to 0 across the MAF range
            span = MAF_BENIGN_THRESHOLD - MAF_PATHOGENIC_THRESHOLD
            return 1.0 - (maf - MAF_PATHOGENIC_THRESHOLD) / span

    def score(self, variants: pd.DataFrame) -> list[float]:
        """
        Compute gnomAD frequency scores for all variants.

        Fetches missing variants from the API; uses disk cache for known ones.
        Variants missing chrom/pos/ref/alt receive a neutral score of 0.5.

        Args:
            variants: DataFrame with optional columns chrom, pos, ref, alt.

        Returns:
            List of f1 scores (0.0-1.0), one per variant row.
        """
        scores = []
        new_queries = 0

        for _, row in variants.iterrows():
            chrom = str(row.get("chrom", "19"))
            pos = row.get("pos", None)
            ref = row.get("ref", None)
            alt = row.get("alt", None)

            if any(v is None or (isinstance(v, float) and pd.isna(v)) for v in [pos, ref, alt]):
                logger.debug("Missing coords for variant; using neutral score")
                scores.append(0.5)
                continue

            key = (chrom, int(pos), str(ref), str(alt))

            if key in self._cache:
                scores.append(self.maf_to_score(self._cache[key]))
            else:
                try:
                    af = self._query_gnomad(chrom, int(pos), str(ref), str(alt))
                    self._cache[key] = af
                    scores.append(self.maf_to_score(af))
                    new_queries += 1
                    time.sleep(0.5)  # polite API rate limiting
                except Exception as exc:
                    logger.warning(
                        "gnomAD query failed for %s:%d %s>%s: %s",
                        chrom, pos, ref, alt, exc,
                    )
                    scores.append(0.5)

        if new_queries > 0:
            self._save_cache()
            logger.info("Fetched %d new gnomAD entries; cache updated", new_queries)

        return scores
