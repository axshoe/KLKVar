"""
KLKVar — KLK Gene Family Variant Pathogenicity Pipeline for hEDS
The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar

Main pipeline CLI. Accepts a VCF or CSV of missense variants across
any of the 15 KLK genes and outputs a Composite Pathogenicity Score (CPS)
per variant with bootstrap confidence intervals, severity tiers, and
a dominant-negative flag.

Usage:
    python -m klkvar.klkvar --input variants.csv --output output/ --train
    python -m klkvar.klkvar --input patient_variants.vcf --output output/
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from klkvar.features.gnomad import GnomADFeature
from klkvar.features.foldx import FoldXFeature
from klkvar.features.conservation import ConservationFeature
from klkvar.features.structure import StructureFeature
from klkvar.features.clinvar import ClinVarFeature
from klkvar.features.grantham import GranthamFeature
from klkvar.features.gtex import GTExFeature
from klkvar.model.cps_model import CPSModel
from klkvar.utils.vcf_parser import parse_vcf, parse_csv
from klkvar.utils.report import generate_html_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("klkvar")

KLK_GENES = [f"KLK{i}" for i in range(1, 16)]


def build_feature_matrix(
    variants: pd.DataFrame,
    data_dir: Path,
    use_foldx: bool = True,
) -> pd.DataFrame:
    """
    Compute all nine CPS features for each variant in the input dataframe.

    Args:
        variants: DataFrame with columns [gene, chrom, pos, ref, alt,
                  protein_change] at minimum.
        data_dir: Path to the data/ directory containing pre-downloaded
                  reference files.
        use_foldx: Whether to run FoldX (requires local installation).
                   Set False for rapid scoring without thermodynamics.

    Returns:
        DataFrame with one row per variant and columns f1-f9 plus metadata.
    """
    logger.info("Building feature matrix for %d variants", len(variants))

    features = {}

    # f1: gnomAD allele frequency
    logger.info("Computing f1: gnomAD allele frequency")
    gnomad = GnomADFeature(data_dir)
    features["f1_gnomad_maf"] = gnomad.score(variants)

    # f2: FoldX thermodynamic stability
    if use_foldx:
        logger.info("Computing f2: FoldX ΔΔG")
        foldx = FoldXFeature(data_dir)
        features["f2_foldx_ddg"] = foldx.score(variants)
    else:
        logger.warning("FoldX disabled; f2 set to 0.5 (neutral)")
        features["f2_foldx_ddg"] = [0.5] * len(variants)

    # f3: Jensen-Shannon divergence conservation
    logger.info("Computing f3: Jensen-Shannon divergence (conservation)")
    conservation = ConservationFeature(data_dir)
    features["f3_jsd_conservation"] = conservation.score(variants)

    # f4 + f5: Structure-based features (active site + ECM substrate domain)
    logger.info("Computing f4/f5: structural proximity features")
    structure = StructureFeature(data_dir)
    struct_scores = structure.score(variants)
    features["f4_active_site_proximity"] = struct_scores["active_site"]
    features["f5_ecm_substrate_domain"] = struct_scores["ecm_domain"]

    # f6: CADD-PHRED (pre-downloaded flat file)
    logger.info("Computing f6: CADD-PHRED score")
    cadd_scores = _lookup_cadd(variants, data_dir)
    features["f6_cadd_phred"] = cadd_scores

    # f7: Grantham physicochemical distance
    logger.info("Computing f7: Grantham distance")
    grantham = GranthamFeature()
    features["f7_grantham"] = grantham.score(variants)

    # f8: ClinVar prior
    logger.info("Computing f8: ClinVar prior annotation")
    clinvar = ClinVarFeature(data_dir)
    features["f8_clinvar_prior"] = clinvar.score(variants)

    # f9: GTEx tissue expression weighting
    logger.info("Computing f9: GTEx expression context")
    gtex = GTExFeature(data_dir)
    features["f9_gtex_expression"] = gtex.score(variants)

    feature_df = pd.DataFrame(features, index=variants.index)
    return pd.concat([variants, feature_df], axis=1)


def _lookup_cadd(variants: pd.DataFrame, data_dir: Path) -> list[float]:
    """
    Look up pre-computed CADD-PHRED scores from a local flat file.
    Normalizes to 0-1 range (PHRED 0-50 -> 0-1).

    Args:
        variants: Variant dataframe.
        data_dir: Path containing cadd_klk.tsv.gz.

    Returns:
        List of normalized CADD scores (0.5 if not found).
    """
    cadd_file = data_dir / "cadd_klk.tsv.gz"
    if not cadd_file.exists():
        logger.warning(
            "CADD file not found at %s; returning neutral scores. "
            "Run: python scripts/download_cadd.py",
            cadd_file,
        )
        return [0.5] * len(variants)

    try:
        cadd = pd.read_csv(
            cadd_file,
            sep="\t",
            compression="gzip",
            usecols=["#Chrom", "Pos", "Ref", "Alt", "PHRED"],
            dtype={"#Chrom": str, "Pos": int},
        )
        cadd.columns = ["chrom", "pos", "ref", "alt", "phred"]

        scores = []
        for _, row in variants.iterrows():
            match = cadd[
                (cadd["chrom"] == str(row.get("chrom", "19")))
                & (cadd["pos"] == row.get("pos", -1))
                & (cadd["ref"] == row.get("ref", ""))
                & (cadd["alt"] == row.get("alt", ""))
            ]
            if len(match) > 0:
                phred = float(match["phred"].iloc[0])
                scores.append(min(phred / 50.0, 1.0))
            else:
                scores.append(0.5)
        return scores
    except Exception as exc:
        logger.error("CADD lookup failed: %s", exc)
        return [0.5] * len(variants)


def score_variants(
    feature_df: pd.DataFrame,
    model: CPSModel,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Apply the trained CPS model to compute scores with bootstrap CIs.

    Args:
        feature_df: Output of build_feature_matrix().
        model: Trained CPSModel instance.
        n_bootstrap: Number of bootstrap iterations for CI estimation.
        random_seed: Random seed for reproducibility.

    Returns:
        DataFrame with CPS, CI lower/upper, severity tier, and DN flag.
    """
    np.random.seed(random_seed)
    feature_cols = [c for c in feature_df.columns if c.startswith("f")]
    X = feature_df[feature_cols].values

    cps_scores = model.predict_proba(X)
    ci_lower, ci_upper = model.bootstrap_ci(X, n_bootstrap=n_bootstrap)
    tiers = [_assign_tier(s) for s in cps_scores]
    dn_flags = _compute_dn_flag(feature_df)

    results = feature_df.copy()
    results["cps"] = cps_scores
    results["cps_ci_lower"] = ci_lower
    results["cps_ci_upper"] = ci_upper
    results["severity_tier"] = tiers
    results["dominant_negative_flag"] = dn_flags

    return results


def _assign_tier(cps: float) -> str:
    """
    Convert a CPS score to a human-readable severity tier.

    Args:
        cps: Composite Pathogenicity Score (0.0-1.0).

    Returns:
        Tier string: 'Tier 1 (Likely Benign)', 'Tier 2 (Uncertain)',
        'Tier 3 (Likely Pathogenic)', or 'Tier 4 (High Confidence Pathogenic)'.
    """
    if cps < 0.3:
        return "Tier 1 (Likely Benign)"
    elif cps < 0.6:
        return "Tier 2 (Uncertain)"
    elif cps < 0.8:
        return "Tier 3 (Likely Pathogenic)"
    else:
        return "Tier 4 (High Confidence Pathogenic)"


def _compute_dn_flag(feature_df: pd.DataFrame) -> list[bool]:
    """
    Flag variants likely to exert a dominant-negative effect based on
    structural proximity to the LOX-binding interface and
    fibronectin-cleavage region (f4 + f5 combined threshold).

    Args:
        feature_df: Feature DataFrame including f4 and f5.

    Returns:
        List of booleans; True = elevated dominant-negative probability.
    """
    if "f4_active_site_proximity" not in feature_df.columns:
        return [False] * len(feature_df)
    flags = (
        (feature_df["f4_active_site_proximity"] > 0.7)
        | (feature_df["f5_ecm_substrate_domain"] > 0.7)
    ).tolist()
    return flags


def main() -> None:
    """Entry point for the KLKVar pipeline CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "KLKVar: Composite Pathogenicity Scoring for KLK Gene Variants in hEDS. "
            "The Xiu Lab | thexiulab.org"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input file (.vcf or .csv). CSV must have columns: "
             "gene, protein_change (e.g. p.Gly226Asp). Optional: chrom, pos, ref, alt.",
    )
    parser.add_argument(
        "--output",
        default="output/",
        help="Output directory for results CSV and HTML report (default: output/).",
    )
    parser.add_argument(
        "--data-dir",
        default="data/",
        help="Directory containing reference data files (default: data/).",
    )
    parser.add_argument(
        "--model-path",
        default="data/klkvar_model.pkl",
        help="Path to trained CPS model pickle (default: data/klkvar_model.pkl).",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the CPS model on data/training_variants.csv before scoring.",
    )
    parser.add_argument(
        "--no-foldx",
        action="store_true",
        help="Skip FoldX thermodynamic calculations (faster; less accurate).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap iterations for CI estimation (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )

    args = parser.parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    input_path = Path(args.input)
    output_dir = Path(args.output)
    data_dir = Path(args.data_dir)
    model_path = Path(args.model_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    # Parse input
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    if input_path.suffix.lower() == ".vcf":
        variants = parse_vcf(input_path)
    else:
        variants = parse_csv(input_path)

    logger.info("Loaded %d variants from %s", len(variants), input_path)

    # Validate KLK genes
    invalid_genes = variants[~variants["gene"].isin(KLK_GENES)]["gene"].unique()
    if len(invalid_genes) > 0:
        logger.warning(
            "Non-KLK genes detected (will be processed but scores may be unreliable): %s",
            list(invalid_genes),
        )

    # Build feature matrix
    feature_df = build_feature_matrix(
        variants,
        data_dir=data_dir,
        use_foldx=not args.no_foldx,
    )

    # Train or load model
    model = CPSModel(random_state=args.seed)
    if args.train:
        training_path = data_dir / "training_variants.csv"
        if not training_path.exists():
            logger.error(
                "Training data not found at %s. "
                "See SETUP.md for data acquisition instructions.",
                training_path,
            )
            sys.exit(1)
        logger.info("Training CPS model on %s", training_path)
        training_raw = pd.read_csv(training_path)
        logger.info("Building feature matrix for %d training variants", len(training_raw))
        training_features = build_feature_matrix(
            training_raw,
            data_dir=data_dir,
            use_foldx=not args.no_foldx,
        )
        if "label" in training_raw.columns:
            training_features["label"] = training_raw["label"].values
        model.train(training_features)
        model.save(model_path)
        logger.info("Model saved to %s", model_path)
    elif model_path.exists():
        model.load(model_path)
        logger.info("Loaded pre-trained model from %s", model_path)
    else:
        logger.error(
            "No trained model found at %s. Run with --train to train first.",
            model_path,
        )
        sys.exit(1)

    # Score variants
    logger.info("Scoring variants (n_bootstrap=%d)", args.n_bootstrap)
    results = score_variants(
        feature_df,
        model=model,
        n_bootstrap=args.n_bootstrap,
        random_seed=args.seed,
    )

    # Write outputs
    output_csv = output_dir / "klkvar_results.csv"
    results.to_csv(output_csv, index=False)
    logger.info("Results written to %s", output_csv)

    # Generate HTML report with figures
    logger.info("Generating HTML report and figures")
    generate_html_report(results, model, output_dir=output_dir)

    logger.info("KLKVar pipeline complete. Results in %s/", output_dir)


if __name__ == "__main__":
    main()
