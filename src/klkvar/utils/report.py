"""
report.py — HTML Report and Plotly Figure Generation for KLKVar

Generates four publication-quality interactive HTML figures and a
consolidated variant report. All figures use white backgrounds, Arial
fonts, and the Xiu Lab color palette.

Figures produced:
  Figure 1: CPS distribution by KLK gene
  Figure 2: ROC curve with AUC (from model training)
  Figure 3: Feature contribution bar chart (example variant)
  Figure 4: Calibration curve

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# Xiu Lab color palette
COLOR_PRIMARY = "#2C5F8A"    # navy blue
COLOR_ALERT = "#E84A3A"      # red/alert
COLOR_POSITIVE = "#4CAF50"   # green
COLOR_NEUTRAL = "#888888"    # grey
COLOR_LIGHT = "#E5E5E5"      # gridlines
COLOR_TIER1 = "#4CAF50"
COLOR_TIER2 = "#FFA500"
COLOR_TIER3 = "#E84A3A"
COLOR_TIER4 = "#8B0000"

FONT_FAMILY = "Arial, Helvetica, sans-serif"

BASE_LAYOUT = dict(
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(family=FONT_FAMILY, size=13),
    margin=dict(l=80, r=40, t=80, b=80),
    legend=dict(
        bgcolor="white",
        bordercolor="#CCCCCC",
        borderwidth=1,
    ),
)

AXIS_STYLE = dict(
    showgrid=True,
    gridcolor=COLOR_LIGHT,
    gridwidth=1,
    showline=True,
    linecolor="#333333",
    linewidth=1.5,
    ticks="outside",
)

TIER_COLORS = {
    "Tier 1 (Likely Benign)": COLOR_TIER1,
    "Tier 2 (Uncertain)": COLOR_TIER2,
    "Tier 3 (Likely Pathogenic)": COLOR_TIER3,
    "Tier 4 (High Confidence Pathogenic)": COLOR_TIER4,
}

FEATURE_LABELS = {
    "f1_gnomad_maf": "gnomAD Allele Frequency (f1)",
    "f2_foldx_ddg": "FoldX ΔΔG Stability (f2)",
    "f3_jsd_conservation": "JSD Conservation (f3)",
    "f4_active_site_proximity": "Active Site Proximity (f4)",
    "f5_ecm_substrate_domain": "ECM Substrate Domain (f5)",
    "f6_cadd_phred": "CADD-PHRED (f6)",
    "f7_grantham": "Grantham Distance (f7)",
    "f8_clinvar_prior": "ClinVar Prior (f8)",
    "f9_gtex_expression": "GTEx Expression Context (f9)",
}


def _apply_base_layout(fig: go.Figure, title: str, width: int = 1000, height: int = 600) -> go.Figure:
    """Apply Xiu Lab standard layout to a figure."""
    layout = dict(BASE_LAYOUT)
    layout["title"] = dict(
        text=title,
        font=dict(family=FONT_FAMILY, size=18, color="#222222"),
        x=0.5,
        xanchor="center",
    )
    layout["width"] = width
    layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)
    return fig


def figure1_cps_distribution(results: pd.DataFrame, output_dir: Path) -> Path:
    """
    Figure 1: CPS score distribution across KLK genes, colored by severity tier.

    Shows all scored variants as a strip/jitter plot with gene on the x-axis
    and CPS on the y-axis. Error bars indicate 95% bootstrap CI.

    Args:
        results: KLKVar results DataFrame.
        output_dir: Directory to write the HTML file.

    Returns:
        Path to the output HTML file.
    """
    fig = go.Figure()

    genes = sorted(results["gene"].unique())

    for tier, color in TIER_COLORS.items():
        tier_data = results[results["severity_tier"] == tier]
        if len(tier_data) == 0:
            continue

        error_y = None
        if "cps_ci_lower" in tier_data.columns and "cps_ci_upper" in tier_data.columns:
            error_y = dict(
                type="data",
                symmetric=False,
                array=(tier_data["cps_ci_upper"] - tier_data["cps"]).tolist(),
                arrayminus=(tier_data["cps"] - tier_data["cps_ci_lower"]).tolist(),
                color=color,
                thickness=1.5,
                width=3,
            )

        hover_text = [
            f"<b>{row['gene']}</b> {row['protein_change']}<br>"
            f"CPS: {row['cps']:.3f}<br>"
            f"Tier: {row['severity_tier']}<br>"
            f"DN Flag: {'Yes' if row.get('dominant_negative_flag', False) else 'No'}"
            for _, row in tier_data.iterrows()
        ]

        # Add jitter for readability
        np.random.seed(42)
        jitter = np.random.uniform(-0.2, 0.2, size=len(tier_data))
        x_positions = [genes.index(g) + j for g, j in zip(tier_data["gene"], jitter)]

        fig.add_trace(go.Scatter(
            x=x_positions,
            y=tier_data["cps"].tolist(),
            mode="markers",
            name=tier,
            marker=dict(color=color, size=10, opacity=0.85, line=dict(color="white", width=0.5)),
            error_y=error_y,
            hovertext=hover_text,
            hoverinfo="text",
        ))

    # Horizontal threshold lines
    for threshold, label in [(0.3, "Tier 1|2 boundary"), (0.6, "Tier 2|3 boundary"), (0.8, "Tier 3|4 boundary")]:
        fig.add_hline(
            y=threshold,
            line_dash="dot",
            line_color=COLOR_NEUTRAL,
            line_width=1.5,
            annotation_text=label,
            annotation_position="right",
            annotation_font=dict(size=10, color=COLOR_NEUTRAL),
        )

    fig.update_xaxes(
        tickvals=list(range(len(genes))),
        ticktext=genes,
        title_text="KLK Gene",
        title_font=dict(size=14),
        **AXIS_STYLE,
    )
    fig.update_yaxes(
        title_text="Composite Pathogenicity Score (CPS)",
        title_font=dict(size=14),
        range=[-0.05, 1.05],
        **AXIS_STYLE,
    )

    fig = _apply_base_layout(
        fig,
        "KLKVar: Composite Pathogenicity Score Distribution by Gene",
    )

    output_path = output_dir / "figures" / "figure1_cps_distribution.html"
    fig.write_html(str(output_path), include_plotlyjs=True, full_html=True)
    logger.info("Figure 1 written to %s", output_path)
    return output_path


def figure2_roc_curve(model, results: pd.DataFrame, output_dir: Path) -> Path:
    """
    Figure 2: ROC curve with AUC annotation.

    Uses training data labels if available; otherwise constructs a
    simplified ROC from CPS scores and available labels in results.

    Args:
        model: Trained CPSModel instance.
        results: KLKVar results DataFrame.
        output_dir: Directory to write the HTML file.

    Returns:
        Path to the output HTML file.
    """
    from sklearn.metrics import roc_curve

    fig = go.Figure()

    # Diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(dash="dot", color=COLOR_NEUTRAL, width=1.5),
        name="Random classifier",
        hoverinfo="skip",
    ))

    # Plot ROC if ground truth labels present
    if "label" in results.columns:
        y_true = results["label"].astype(int).values
        y_score = results["cps"].values
        fpr, tpr, thresholds = roc_curve(y_true, y_score)

        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_score)

        fig.add_trace(go.Scatter(
            x=fpr.tolist(),
            y=tpr.tolist(),
            mode="lines",
            line=dict(color=COLOR_PRIMARY, width=2.5),
            name=f"KLKVar CPS (AUC = {auc:.3f})",
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        ))

        # Add threshold annotations at 0.3, 0.6, 0.8
        for thresh_val, tier_label in [
            (0.3, "Tier 1|2"),
            (0.6, "Tier 2|3"),
            (0.8, "Tier 3|4"),
        ]:
            idx = np.argmin(np.abs(thresholds - thresh_val))
            if idx < len(fpr):
                fig.add_trace(go.Scatter(
                    x=[fpr[idx]],
                    y=[tpr[idx]],
                    mode="markers+text",
                    marker=dict(color=COLOR_ALERT, size=10, symbol="diamond"),
                    text=[f"CPS={thresh_val}"],
                    textposition="top right",
                    textfont=dict(size=10),
                    showlegend=False,
                    hoverinfo="skip",
                ))
    else:
        # Placeholder when no labels are available
        auc_val = model.auc if model.auc is not None else 0.0
        cv_text = ""
        if model.cv_auc is not None:
            cv_mean, cv_std = model.cv_auc
            cv_text = f"5-fold CV AUC: {cv_mean:.3f} ± {cv_std:.3f}"

        fig.add_annotation(
            x=0.5, y=0.5,
            text=f"Training AUC: {auc_val:.3f}<br>{cv_text}",
            showarrow=False,
            font=dict(size=14, color=COLOR_PRIMARY),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor=COLOR_PRIMARY,
            borderwidth=1,
        )

    fig.update_xaxes(
        title_text="False Positive Rate",
        title_font=dict(size=14),
        range=[-0.02, 1.02],
        **AXIS_STYLE,
    )
    fig.update_yaxes(
        title_text="True Positive Rate (Sensitivity)",
        title_font=dict(size=14),
        range=[-0.02, 1.02],
        **AXIS_STYLE,
    )

    cv_subtitle = ""
    if model.cv_auc:
        cv_subtitle = f" | 5-fold CV AUC: {model.cv_auc[0]:.3f} ± {model.cv_auc[1]:.3f}"

    fig = _apply_base_layout(
        fig,
        f"KLKVar: ROC Curve — Composite Pathogenicity Score{cv_subtitle}",
    )

    output_path = output_dir / "figures" / "figure2_roc_curve.html"
    fig.write_html(str(output_path), include_plotlyjs=True, full_html=True)
    logger.info("Figure 2 written to %s", output_path)
    return output_path


def figure3_feature_importance(model, results: pd.DataFrame, output_dir: Path) -> Path:
    """
    Figure 3: Feature contribution bar chart for the highest-CPS variant.

    Shows the individual feature scores for the variant with the highest CPS,
    annotated with the model's learned feature weights.

    Args:
        model: Trained CPSModel instance.
        results: KLKVar results DataFrame.
        output_dir: Directory to write the HTML file.

    Returns:
        Path to the output HTML file.
    """
    fig = go.Figure()

    feature_importance = model.get_feature_importance()
    if feature_importance is not None:
        labels = [FEATURE_LABELS.get(f, f) for f in feature_importance["feature"]]
        values = feature_importance["importance"].tolist()

        colors = [COLOR_PRIMARY if v >= 0 else COLOR_ALERT for v in values]

        fig.add_trace(go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=COLOR_PRIMARY, line=dict(color="white", width=0.5)),
            hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
        ))

        fig.add_vline(
            x=0,
            line_color="#333333",
            line_width=1,
        )
    else:
        # Show raw feature scores for highest-CPS variant
        if len(results) > 0 and "f1_gnomad_maf" in results.columns:
            top_variant = results.nlargest(1, "cps").iloc[0]
            feature_cols = [c for c in results.columns if c.startswith("f") and c in FEATURE_LABELS]
            labels = [FEATURE_LABELS.get(f, f) for f in feature_cols]
            values = [float(top_variant.get(f, 0.5)) for f in feature_cols]
            variant_label = f"{top_variant.get('gene', 'Unknown')} {top_variant.get('protein_change', '')}"

            colors = [COLOR_ALERT if v > 0.6 else COLOR_PRIMARY if v > 0.3 else COLOR_POSITIVE for v in values]

            fig.add_trace(go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker=dict(color=colors, line=dict(color="white", width=0.5)),
                hovertemplate="%{y}<br>Score: %{x:.3f}<extra></extra>",
            ))

            fig.add_annotation(
                text=f"Variant: {variant_label} | CPS: {top_variant.get('cps', 0):.3f}",
                xref="paper", yref="paper",
                x=0.5, y=1.08, showarrow=False,
                font=dict(size=12, color="#666666"),
                xanchor="center",
            )

    fig.update_xaxes(
        title_text="Feature Score / Normalized Importance",
        title_font=dict(size=14),
        range=[0, 1.05],
        **AXIS_STYLE,
    )
    fig.update_yaxes(
        title_font=dict(size=14),
        **AXIS_STYLE,
    )

    fig = _apply_base_layout(
        fig,
        "KLKVar: Feature Contributions to Composite Pathogenicity Score",
        height=500,
    )

    output_path = output_dir / "figures" / "figure3_feature_importance.html"
    fig.write_html(str(output_path), include_plotlyjs=True, full_html=True)
    logger.info("Figure 3 written to %s", output_path)
    return output_path


def figure4_calibration(results: pd.DataFrame, output_dir: Path) -> Path:
    """
    Figure 4: Calibration curve — CPS vs. observed pathogenicity fraction.

    Bins variants by CPS and plots the fraction of known pathogenic variants
    in each bin. A well-calibrated model lies near the diagonal.

    Args:
        results: KLKVar results DataFrame. Requires 'label' column for
                 calibration assessment; shows CPS distribution if absent.
        output_dir: Directory to write the HTML file.

    Returns:
        Path to the output HTML file.
    """
    fig = go.Figure()

    if "label" in results.columns and results["label"].notna().sum() > 10:
        # Calibration plot: bin by CPS, compute fraction pathogenic
        bins = np.linspace(0, 1, 11)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        observed_fractions = []
        ci_errors = []

        for i in range(len(bins) - 1):
            mask = (results["cps"] >= bins[i]) & (results["cps"] < bins[i + 1])
            subset = results[mask]
            if len(subset) == 0:
                observed_fractions.append(np.nan)
                ci_errors.append(0)
                continue
            frac = subset["label"].mean()
            observed_fractions.append(frac)
            # Wilson interval approximation
            n = len(subset)
            p = frac
            z = 1.96
            ci = z * np.sqrt(p * (1 - p) / n) if n > 0 else 0
            ci_errors.append(ci)

        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line=dict(dash="dot", color=COLOR_NEUTRAL, width=1.5),
            name="Perfect calibration",
            hoverinfo="skip",
        ))

        valid = [(x, y, e) for x, y, e in zip(bin_centers, observed_fractions, ci_errors) if not np.isnan(y)]
        if valid:
            x_vals, y_vals, e_vals = zip(*valid)
            fig.add_trace(go.Scatter(
                x=list(x_vals),
                y=list(y_vals),
                mode="lines+markers",
                line=dict(color=COLOR_PRIMARY, width=2.5),
                marker=dict(color=COLOR_PRIMARY, size=10),
                error_y=dict(type="data", array=list(e_vals), color=COLOR_PRIMARY, thickness=1.5, width=4),
                name="KLKVar CPS",
                hovertemplate="CPS bin: %{x:.2f}<br>Observed pathogenic fraction: %{y:.3f}<extra></extra>",
            ))

        fig.update_xaxes(
            title_text="Mean Predicted CPS",
            title_font=dict(size=14),
            range=[-0.02, 1.02],
            **AXIS_STYLE,
        )
        fig.update_yaxes(
            title_text="Observed Fraction Pathogenic",
            title_font=dict(size=14),
            range=[-0.02, 1.02],
            **AXIS_STYLE,
        )

        title = "KLKVar: Calibration Curve — Predicted vs. Observed Pathogenicity"

    else:
        # No labels: show CPS density distribution instead
        fig.add_trace(go.Histogram(
            x=results["cps"].tolist(),
            nbinsx=20,
            marker=dict(color=COLOR_PRIMARY, line=dict(color="white", width=1)),
            name="CPS distribution",
            hovertemplate="CPS range: %{x}<br>Count: %{y}<extra></extra>",
        ))

        for threshold, color, label in [
            (0.3, COLOR_TIER2, "Tier 1|2"),
            (0.6, COLOR_TIER3, "Tier 2|3"),
            (0.8, COLOR_TIER4, "Tier 3|4"),
        ]:
            fig.add_vline(
                x=threshold,
                line_dash="dot",
                line_color=color,
                line_width=2,
                annotation_text=label,
                annotation_position="top",
            )

        fig.update_xaxes(
            title_text="Composite Pathogenicity Score (CPS)",
            title_font=dict(size=14),
            **AXIS_STYLE,
        )
        fig.update_yaxes(
            title_text="Number of Variants",
            title_font=dict(size=14),
            **AXIS_STYLE,
        )
        title = "KLKVar: CPS Score Distribution with Severity Tier Thresholds"

    fig = _apply_base_layout(fig, title)

    output_path = output_dir / "figures" / "figure4_calibration.html"
    fig.write_html(str(output_path), include_plotlyjs=True, full_html=True)
    logger.info("Figure 4 written to %s", output_path)
    return output_path


def generate_html_report(
    results: pd.DataFrame,
    model,
    output_dir: Path,
) -> None:
    """
    Generate all four KLKVar figures and write a summary HTML report.

    Args:
        results: KLKVar results DataFrame.
        model: Trained CPSModel instance.
        output_dir: Directory to write output files.
    """
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig1_path = figure1_cps_distribution(results, output_dir)
    fig2_path = figure2_roc_curve(model, results, output_dir)
    fig3_path = figure3_feature_importance(model, results, output_dir)
    fig4_path = figure4_calibration(results, output_dir)

    # Summary HTML report (index.html linking all figures)
    tier_counts = results["severity_tier"].value_counts().to_dict() if "severity_tier" in results.columns else {}
    dn_count = int(results["dominant_negative_flag"].sum()) if "dominant_negative_flag" in results.columns else 0
    auc_str = f"{model.auc:.3f}" if model.auc else "N/A"
    cv_auc_str = ""
    if model.cv_auc:
        cv_auc_str = f"5-fold CV AUC: {model.cv_auc[0]:.3f} ± {model.cv_auc[1]:.3f}"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KLKVar Results | The Xiu Lab</title>
    <style>
        body {{ font-family: Arial, Helvetica, sans-serif; margin: 40px; color: #222; background: #fff; }}
        h1 {{ color: {COLOR_PRIMARY}; }}
        h2 {{ color: #333; margin-top: 32px; }}
        .stat-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 24px 0; }}
        .stat-box {{ border: 1px solid #ddd; border-radius: 4px; padding: 16px; text-align: center; }}
        .stat-num {{ font-size: 32px; font-weight: bold; color: {COLOR_PRIMARY}; }}
        .stat-label {{ font-size: 12px; color: #666; margin-top: 4px; }}
        .figure-link {{ display: block; margin: 12px 0; padding: 12px 16px; background: #f5f5f5;
                        border-left: 4px solid {COLOR_PRIMARY}; text-decoration: none; color: #333;
                        font-size: 14px; }}
        .figure-link:hover {{ background: #e8f0f7; }}
        footer {{ margin-top: 48px; border-top: 1px solid #ddd; padding-top: 16px;
                  font-size: 12px; color: #888; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 16px; font-size: 13px; }}
        th {{ background: {COLOR_PRIMARY}; color: white; padding: 8px 12px; text-align: left; }}
        td {{ border-bottom: 1px solid #eee; padding: 8px 12px; }}
        tr:hover td {{ background: #f9f9f9; }}
        .tier1 {{ color: {COLOR_TIER1}; }} .tier2 {{ color: {COLOR_TIER2}; }}
        .tier3 {{ color: {COLOR_TIER3}; }} .tier4 {{ color: {COLOR_TIER4}; font-weight: bold; }}
    </style>
</head>
<body>
    <h1>KLKVar Results</h1>
    <p>KLK Gene Family Variant Pathogenicity Pipeline for hEDS &mdash;
       <a href="https://thexiulab.org">thexiulab.org</a> |
       <a href="https://github.com/axshoe/klkvar">github.com/axshoe/klkvar</a></p>

    <div class="stat-grid">
        <div class="stat-box"><div class="stat-num">{len(results)}</div><div class="stat-label">Variants Scored</div></div>
        <div class="stat-box"><div class="stat-num">{auc_str}</div><div class="stat-label">Model AUC</div></div>
        <div class="stat-box"><div class="stat-num">{dn_count}</div><div class="stat-label">DN-Flagged Variants</div></div>
        <div class="stat-box"><div class="stat-num">{tier_counts.get('Tier 4 (High Confidence Pathogenic)', 0)}</div><div class="stat-label">Tier 4 (High Confidence)</div></div>
    </div>

    {f'<p><em>{cv_auc_str}</em></p>' if cv_auc_str else ""}

    <h2>Figures</h2>
    <a class="figure-link" href="figures/figure1_cps_distribution.html">Figure 1: CPS Score Distribution by Gene</a>
    <a class="figure-link" href="figures/figure2_roc_curve.html">Figure 2: ROC Curve with AUC</a>
    <a class="figure-link" href="figures/figure3_feature_importance.html">Figure 3: Feature Contribution Chart</a>
    <a class="figure-link" href="figures/figure4_calibration.html">Figure 4: Calibration Curve / Score Distribution</a>

    <h2>Variant Results</h2>
    <table>
        <thead>
            <tr>
                <th>Variant ID</th>
                <th>Gene</th>
                <th>Protein Change</th>
                <th>CPS</th>
                <th>95% CI</th>
                <th>Tier</th>
                <th>DN Flag</th>
            </tr>
        </thead>
        <tbody>
"""

    for _, row in results.sort_values("cps", ascending=False).iterrows():
        tier = str(row.get("severity_tier", ""))
        tier_class = "tier1" if "1" in tier else "tier2" if "2" in tier else "tier3" if "3" in tier else "tier4"
        ci_lower = row.get("cps_ci_lower", "")
        ci_upper = row.get("cps_ci_upper", "")
        ci_str = f"[{ci_lower:.3f}, {ci_upper:.3f}]" if isinstance(ci_lower, float) else "—"
        dn = "Yes" if row.get("dominant_negative_flag", False) else "No"
        html += f"""
            <tr>
                <td>{row.get('variant_id', '—')}</td>
                <td>{row.get('gene', '—')}</td>
                <td>{row.get('protein_change', '—')}</td>
                <td><b>{row.get('cps', 0):.3f}</b></td>
                <td>{ci_str}</td>
                <td class="{tier_class}">{tier}</td>
                <td>{dn}</td>
            </tr>"""

    html += f"""
        </tbody>
    </table>

    <footer>
        KLKVar | The Xiu Lab 2026 | thexiulab.org | github.com/axshoe/klkvar<br>
        Angie Xiu. For research use only. Open source under MIT License.
    </footer>
</body>
</html>"""

    report_path = output_dir / "klkvar_report.html"
    report_path.write_text(html, encoding="utf-8")
    logger.info("HTML report written to %s", report_path)
