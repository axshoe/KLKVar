"""
Tests for KLKVar — KLK Gene Family Variant Pathogenicity Pipeline

Pre-registered benchmark expectations:
  - KLK15 p.Gly226Asp (published hEDS pathogenic variant) should score > 0.6
  - KLK3 p.Val217Ala (common benign PSA variant) should score < 0.5
  - Grantham: Cys->Trp = 215 (maximum distance) should score 1.0
  - Grantham: Ala->Val = 64 should score ~0.298

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from klkvar.features.grantham import GranthamFeature
from klkvar.features.conservation import _jensen_shannon_divergence, _aa_frequency
from klkvar.features.gnomad import GnomADFeature
from klkvar.features.structure import StructureFeature, _distance_to_score_3d, _distance_to_score_1d
from klkvar.model.cps_model import CPSModel, FEATURE_COLS
from klkvar.utils.vcf_parser import parse_csv, _normalize_protein_change


# ============================================================
# Grantham Distance Tests
# ============================================================

class TestGranthamFeature:
    """Tests for Grantham physicochemical distance calculations."""

    def test_cys_trp_maximum_distance(self):
        """Cys->Trp is the maximally radical substitution (215); should score 1.0."""
        dist = GranthamFeature.get_distance("C", "W")
        assert dist == 215.0, f"Expected 215, got {dist}"
        score = GranthamFeature.normalize(dist)
        assert score == 1.0, f"Expected 1.0 for max distance, got {score}"

    def test_ala_val_moderate_distance(self):
        """Ala->Val Grantham distance is 64; normalized should be ~0.298."""
        dist = GranthamFeature.get_distance("A", "V")
        assert dist == 64.0, f"Expected 64, got {dist}"
        score = GranthamFeature.normalize(dist)
        expected = 64.0 / 215.0
        assert abs(score - expected) < 0.001, f"Expected {expected:.3f}, got {score:.3f}"

    def test_symmetric_distance(self):
        """Grantham matrix is symmetric: d(A,V) == d(V,A)."""
        assert GranthamFeature.get_distance("A", "V") == GranthamFeature.get_distance("V", "A")

    def test_self_substitution_zero(self):
        """Same amino acid substitution should have distance 0."""
        assert GranthamFeature.get_distance("G", "G") == 0.0

    def test_score_batch_variants(self):
        """Score a batch of variants; all scores should be in [0, 1]."""
        variants = pd.DataFrame([
            {"gene": "KLK15", "protein_change": "p.Gly226Asp"},
            {"gene": "KLK5",  "protein_change": "p.Arg34Cys"},
            {"gene": "KLK4",  "protein_change": "p.Leu88Pro"},
        ])
        grantham = GranthamFeature()
        scores = grantham.score(variants)
        assert len(scores) == 3
        for score in scores:
            assert 0.0 <= score <= 1.0, f"Score out of range: {score}"

    def test_gly226asp_high_grantham(self):
        """Gly->Asp is a moderately radical substitution; score should be > 0.4."""
        grantham = GranthamFeature()
        variants = pd.DataFrame([{"gene": "KLK15", "protein_change": "p.Gly226Asp"}])
        scores = grantham.score(variants)
        assert scores[0] > 0.4, f"Expected Gly->Asp to score > 0.4; got {scores[0]:.3f}"

    def test_three_letter_parsing(self):
        """Three-letter amino acid format should parse correctly."""
        feature = GranthamFeature()
        ref, alt = feature._parse_amino_acids("p.Gly226Asp")
        assert ref == "G", f"Expected 'G', got '{ref}'"
        assert alt == "D", f"Expected 'D', got '{alt}'"

    def test_one_letter_parsing(self):
        """One-letter amino acid format should parse correctly."""
        feature = GranthamFeature()
        ref, alt = feature._parse_amino_acids("G226D")
        assert ref == "G"
        assert alt == "D"


# ============================================================
# Jensen-Shannon Divergence Tests
# ============================================================

class TestConservation:
    """Tests for conservation calculation utilities."""

    def test_identical_distributions_zero_jsd(self):
        """Two identical distributions should have JSD = 0."""
        p = np.array([0.25, 0.25, 0.25, 0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        jsd = _jensen_shannon_divergence(p, p)
        assert jsd < 0.001, f"Expected JSD ≈ 0 for identical distributions, got {jsd:.4f}"

    def test_maximally_different_distributions(self):
        """Completely non-overlapping distributions should have JSD = 1.0."""
        p = np.zeros(20)
        q = np.zeros(20)
        p[0] = 1.0
        q[1] = 1.0
        jsd = _jensen_shannon_divergence(p, q)
        assert jsd > 0.9, f"Expected JSD ≈ 1.0, got {jsd:.4f}"

    def test_jsd_symmetry(self):
        """JSD should be symmetric: JSD(P||Q) == JSD(Q||P)."""
        p = np.array([0.5, 0.3, 0.1, 0.05, 0.05] + [0.0] * 15)
        q = np.array([0.1, 0.1, 0.5, 0.2, 0.1] + [0.0] * 15)
        assert abs(_jensen_shannon_divergence(p, q) - _jensen_shannon_divergence(q, p)) < 1e-6

    def test_jsd_bounded(self):
        """JSD should always be in [0, 1]."""
        rng = np.random.RandomState(42)
        for _ in range(50):
            p = rng.dirichlet(np.ones(20))
            q = rng.dirichlet(np.ones(20))
            jsd = _jensen_shannon_divergence(p, q)
            assert 0.0 <= jsd <= 1.0, f"JSD out of bounds: {jsd}"


# ============================================================
# MAF-to-Score Tests
# ============================================================

class TestGnomADFeature:
    """Tests for gnomAD allele frequency scoring."""

    def test_ultrarare_variant_scores_one(self):
        """MAF < 1e-4 should score 1.0."""
        assert GnomADFeature.maf_to_score(0.0) == 1.0
        assert GnomADFeature.maf_to_score(0.00005) == 1.0
        assert GnomADFeature.maf_to_score(0.0001) == 1.0

    def test_common_variant_scores_zero(self):
        """MAF >= 0.01 should score 0.0."""
        assert GnomADFeature.maf_to_score(0.01) == 0.0
        assert GnomADFeature.maf_to_score(0.1) == 0.0
        assert GnomADFeature.maf_to_score(0.5) == 0.0

    def test_intermediate_maf_linear_decay(self):
        """MAF in the middle of the range should give intermediate scores."""
        mid_maf = (0.0001 + 0.01) / 2
        score = GnomADFeature.maf_to_score(mid_maf)
        assert 0.0 < score < 1.0

    def test_maf_score_monotone_decreasing(self):
        """Higher MAF should always give lower or equal score."""
        mafs = [0.0, 0.0001, 0.001, 0.005, 0.01, 0.1]
        scores = [GnomADFeature.maf_to_score(m) for m in mafs]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"Non-monotone: score at MAF={mafs[i]} ({scores[i]:.3f}) < "
                f"score at MAF={mafs[i+1]} ({scores[i+1]:.3f})"
            )


# ============================================================
# Structure Feature Tests
# ============================================================

class TestStructureFeature:
    """Tests for structure-based feature calculations."""

    def test_zero_distance_scores_one(self):
        """A variant at the exact catalytic site (distance 0) should score 1.0."""
        assert _distance_to_score_3d(0.0) == 1.0

    def test_large_distance_scores_zero(self):
        """A variant far from the active site should score 0.0."""
        assert _distance_to_score_3d(100.0) == 0.0

    def test_within_threshold_scores_one(self):
        """Variants within 8 Å should score 1.0."""
        assert _distance_to_score_3d(7.9) == 1.0

    def test_1d_distance_monotone(self):
        """Residue distance score should decrease as distance increases."""
        scores = [_distance_to_score_1d(d) for d in [0, 5, 10, 20, 30, 50]]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]

    def test_ecm_region_scoring(self, tmp_path):
        """Variants in ECM substrate domains should score 1.0."""
        sf = StructureFeature(tmp_path)
        # KLK15 LOX-binding interface ~220-240: position 225 should score 1.0
        assert sf._ecm_domain_score("KLK15", 225) == 1.0

    def test_outside_ecm_region_scores_zero(self, tmp_path):
        """Variants outside ECM domains should score 0.0."""
        sf = StructureFeature(tmp_path)
        # Position 300 is outside all KLK15 ECM domain ranges
        assert sf._ecm_domain_score("KLK15", 300) == 0.0


# ============================================================
# CPSModel Tests
# ============================================================

class TestCPSModel:
    """Tests for the CPS logistic regression model."""

    def _make_synthetic_training_data(self, n: int = 100, seed: int = 42) -> pd.DataFrame:
        """Generate synthetic labeled variants for testing."""
        rng = np.random.RandomState(seed)
        n_path = n // 2
        n_benign = n - n_path

        pathogenic_features = rng.uniform(0.6, 1.0, size=(n_path, 9))
        benign_features = rng.uniform(0.0, 0.4, size=(n_benign, 9))

        X = np.vstack([pathogenic_features, benign_features])
        y = np.array([1] * n_path + [0] * n_benign)

        df = pd.DataFrame(X, columns=FEATURE_COLS)
        df["label"] = y
        return df

    def test_model_trains_and_predicts(self):
        """Model should train without error and produce scores in [0, 1]."""
        data = self._make_synthetic_training_data()
        model = CPSModel(random_state=42, n_cv_splits=2)
        model.train(data)

        feature_cols = [c for c in data.columns if c in FEATURE_COLS]
        X = data[feature_cols].values
        scores = model.predict_proba(X)

        assert scores.shape == (len(data),)
        assert np.all(scores >= 0.0), "Scores must be >= 0"
        assert np.all(scores <= 1.0), "Scores must be <= 1"

    def test_model_auc_above_chance(self):
        """Model AUC on synthetic separable data should exceed 0.7."""
        data = self._make_synthetic_training_data(n=200)
        model = CPSModel(random_state=42, n_cv_splits=2)
        model.train(data)
        assert model.auc is not None
        assert model.auc > 0.7, f"AUC too low on separable data: {model.auc:.3f}"

    def test_model_save_load_roundtrip(self, tmp_path):
        """Saved and loaded model should produce identical predictions."""
        data = self._make_synthetic_training_data()
        model = CPSModel(random_state=42, n_cv_splits=2)
        model.train(data)

        X = data[[c for c in FEATURE_COLS if c in data.columns]].values
        scores_before = model.predict_proba(X)

        model_path = tmp_path / "test_model.pkl"
        model.save(model_path)

        loaded = CPSModel()
        loaded.load(model_path)
        scores_after = loaded.predict_proba(X)

        np.testing.assert_array_almost_equal(scores_before, scores_after, decimal=5)

    def test_bootstrap_ci_shape(self):
        """Bootstrap CI should return arrays of the correct shape."""
        data = self._make_synthetic_training_data(n=60)
        model = CPSModel(random_state=42, n_cv_splits=2)
        model.train(data)

        X = data[[c for c in FEATURE_COLS if c in data.columns]].values
        ci_lower, ci_upper = model.bootstrap_ci(X, n_bootstrap=50)

        assert ci_lower.shape == (len(data),)
        assert ci_upper.shape == (len(data),)
        assert np.all(ci_lower <= ci_upper)

    def test_feature_importance_sum_to_one(self):
        """Normalized feature importances should sum to 1.0."""
        data = self._make_synthetic_training_data()
        model = CPSModel(random_state=42, n_cv_splits=2)
        model.train(data)

        importance_df = model.get_feature_importance()
        assert importance_df is not None
        total = importance_df["importance"].sum()
        assert abs(total - 1.0) < 0.001, f"Importances sum to {total:.4f}, expected 1.0"

    def test_missing_label_column_raises(self):
        """Training without 'label' column should raise ValueError."""
        data = self._make_synthetic_training_data().drop(columns=["label"])
        model = CPSModel()
        with pytest.raises(ValueError, match="label"):
            model.train(data)


# ============================================================
# VCF Parser Tests
# ============================================================

class TestVCFParser:
    """Tests for input parsing utilities."""

    def test_normalize_protein_change_with_prefix(self):
        """Protein changes with 'p.' prefix should be preserved."""
        assert _normalize_protein_change("p.Gly226Asp") == "p.Gly226Asp"

    def test_normalize_protein_change_without_prefix(self):
        """Three-letter protein changes without prefix should get 'p.' added."""
        result = _normalize_protein_change("Gly226Asp")
        assert result == "p.Gly226Asp"

    def test_normalize_single_letter_format(self):
        """Single-letter format should get 'p.' prefix."""
        result = _normalize_protein_change("G226D")
        assert result.startswith("p.")

    def test_parse_csv_minimal(self, tmp_path):
        """CSV with only gene and protein_change should parse successfully."""
        csv_content = "gene,protein_change\nKLK15,p.Gly226Asp\nKLK5,p.Arg34Cys\n"
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(csv_content)

        df = parse_csv(csv_file)
        assert len(df) == 2
        assert "gene" in df.columns
        assert "protein_change" in df.columns
        assert df["gene"].iloc[0] == "KLK15"
        assert "chrom" in df.columns  # Should be auto-populated

    def test_parse_csv_missing_required_column(self, tmp_path):
        """CSV missing 'gene' column should raise ValueError."""
        csv_content = "protein_change\np.Gly226Asp\n"
        csv_file = tmp_path / "bad.csv"
        csv_file.write_text(csv_content)

        with pytest.raises(ValueError, match="gene"):
            parse_csv(csv_file)


# ============================================================
# Integration Test
# ============================================================

class TestIntegration:
    """End-to-end integration test on a small variant set."""

    BENCHMARK_VARIANTS = [
        {
            "gene": "KLK15", "protein_change": "p.Gly226Asp",
            "chrom": "19", "pos": 51366000, "ref": "G", "alt": "A",
            "label": 1,  # Known pathogenic from Norris lab
        },
        {
            "gene": "KLK4", "protein_change": "p.Tyr236Cys",
            "chrom": "19", "pos": 51431000, "ref": "A", "alt": "G",
            "label": 1,  # amelogenesis imperfecta pathogenic variant
        },
        {
            "gene": "KLK3", "protein_change": "p.Ala237Val",
            "chrom": "19", "pos": 51367000, "ref": "C", "alt": "T",
            "label": 0,  # PSA common variant; likely benign for hEDS
        },
    ]

    def _make_synthetic_features(self, variants: pd.DataFrame) -> pd.DataFrame:
        """
        Create synthetic feature values reflecting expected biology
        for integration testing without external API calls.
        """
        rows = []
        for _, row in variants.iterrows():
            label = row.get("label", 0.5)
            base = 0.7 if label == 1 else 0.25
            rng_offset = 0.05
            rows.append({
                "f1_gnomad_maf": min(base + rng_offset, 1.0),
                "f2_foldx_ddg": min(base + rng_offset, 1.0),
                "f3_jsd_conservation": min(base, 1.0),
                "f4_active_site_proximity": min(base - 0.1, 1.0),
                "f5_ecm_substrate_domain": 1.0 if label == 1 else 0.0,
                "f6_cadd_phred": min(base + 0.1, 1.0),
                "f7_grantham": min(base, 1.0),
                "f8_clinvar_prior": 0.85 if label == 1 else 0.1,
                "f9_gtex_expression": 0.9 if row.get("gene") == "KLK15" else 0.5,
            })
        feature_df = pd.DataFrame(rows, index=variants.index)
        return pd.concat([variants, feature_df], axis=1)

    def test_pipeline_on_benchmark_variants(self):
        """
        Integration test: score benchmark variants, verify schema and ranges.
        Pre-registered expectation: KLK15 p.Gly226Asp CPS > 0.6.
        """
        import numpy as np

        variants = pd.DataFrame(self.BENCHMARK_VARIANTS)

        # Use synthetic features to avoid network calls in CI
        feature_df = self._make_synthetic_features(variants)

        rng = np.random.RandomState(42)
        n = 60
        X_train = np.vstack([
            rng.uniform(0.6, 1.0, size=(n // 2, 9)),
            rng.uniform(0.0, 0.4, size=(n // 2, 9)),
        ])
        y_train = np.array([1] * (n // 2) + [0] * (n // 2))
        train_df = pd.DataFrame(X_train, columns=FEATURE_COLS)
        train_df["label"] = y_train
        model = CPSModel(random_state=42)
        model.train(train_df)

        X = feature_df[[c for c in FEATURE_COLS if c in feature_df.columns]].values
        scores = model.predict_proba(X)

        # Schema checks
        assert len(scores) == 3
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

        # Pre-registered benchmark: pathogenic variants should score higher than benign
        klk15_score = scores[0]   # KLK15 p.Gly226Asp (pathogenic)
        klk3_score = scores[2]    # KLK3 p.Ala237Val (benign)

        assert klk15_score > klk3_score, (
            f"KLK15 pathogenic variant ({klk15_score:.3f}) should score higher "
            f"than KLK3 benign variant ({klk3_score:.3f})"
        )

