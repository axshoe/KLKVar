# KLKVar

**KLK Gene Family Variant Pathogenicity Pipeline for hEDS**

The Xiu Lab | [thexiulab.org](https://thexiulab.org) | [github.com/axshoe/klkvar](https://github.com/axshoe/klkvar)

---

KLKVar computes a Composite Pathogenicity Score (CPS) for missense variants across all 15 KLK genes in the context of hypermobile Ehlers-Danlos Syndrome. It integrates nine biological features — population allele frequency, thermodynamic stability, conservation, structural proximity to the catalytic triad, ECM substrate domain membership, CADD score, physicochemical distance, ClinVar prior, and tissue expression context — into a single 0-1 score with bootstrap 95% confidence intervals. It is the first variant pathogenicity tool built specifically for the KLK protease family in hEDS.

KLKVar is Layer 1 of MoSEDS (Molecular Stratification of EDS). It feeds CPS scores into HyphenScore for patient subtype classification.

---

## Installation

See [SETUP.md](SETUP.md) for full instructions. Quick start:

```powershell
git clone https://github.com/axshoe/klkvar.git
cd klkvar
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
```

## Quick Start

Train the model and score variants:

```powershell
python -m klkvar.klkvar --input data\training_variants.csv --output output\ --train
python -m klkvar.klkvar --input my_variants.csv --output output\ --model-path data\klkvar_model.pkl
```

This produces `output\klkvar_results.csv` and interactive HTML figures.

---

## Methodology

KLKVar mirrors the ChanVar architecture (CACNA1A, AUC 0.751) from the MiSOF series.

**Nine features (f1-f9):**

| Feature | Source | Rationale |
|---------|--------|-----------|
| f1: gnomAD MAF | gnomAD v4 API | Rare variants more likely pathogenic |
| f2: FoldX ΔΔG | FoldX on AlphaFold2/PDB structures | Destabilization predicts loss-of-function |
| f3: JSD conservation | MAFFT alignment of KLK1-15 + orthologs | Constrained sites functionally critical |
| f4: Active site proximity | PDB/AlphaFold2 C-alpha distances | Catalytic triad proximity predicts impact |
| f5: ECM substrate domain | Curated substrate-binding regions | KLK-ECM interaction zones |
| f6: CADD-PHRED | CADD v1.7 | Generic deleteriousness prior |
| f7: Grantham distance | Grantham 1974 matrix | Radical substitutions more damaging |
| f8: ClinVar prior | ClinVar variant_summary | Existing annotation signal |
| f9: GTEx expression | GTEx v10 | Tissue-relevance weighting |

**Scores are combined with logistic regression** trained on 34 labeled variants from the Norris/Gensemer lab (MUSC) hEDS WES dataset (iScience 2025) and known KLK pathogenic variants from other diseases. Calibrated with Platt scaling.

**Output tiers:**

| Tier | CPS Range | Interpretation |
|------|-----------|---------------|
| Tier 1 | < 0.3 | Likely benign |
| Tier 2 | 0.3-0.6 | Uncertain significance |
| Tier 3 | 0.6-0.8 | Likely pathogenic |
| Tier 4 | > 0.8 | High confidence pathogenic |

Variants in the LOX-binding interface or fibronectin-cleavage regions receive an additional dominant-negative (DN) flag based on structural context.

---

## Scientific Motivation

The 2024-2025 work from the Norris/Gensemer lab at MUSC identified the KLK gene family as the first genetically and biologically validated contributor to hEDS pathogenesis. KLK15 p.Gly226Asp segregated with disease in two families; rare KLK variants were enriched across 197 sporadic hEDS patients at p = 2.28×10^-14. No disease-specific variant scoring tool existed for this gene family before KLKVar.

---

## Running Tests

```powershell
pytest tests\ -v
```

---

## Citation

If you use KLKVar in your research:

```
Xiu, A. (2026). KLKVar: KLK Gene Family Variant Pathogenicity Pipeline for hEDS.
The Xiu Lab. https://github.com/axshoe/klkvar
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

Open source. Free for research and clinical use.

---

The Xiu Lab | thexiulab.org | Angie Xiu | June 2026
