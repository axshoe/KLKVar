# KLKVar: KLK Gene Family Variant Pathogenicity Pipeline for hEDS

**github.com/axshoe/klkvar | The Xiu Lab | thexiulab.org | June 2026**

---

## Introduction

There is a particular kind of invisibility that comes with hypermobile Ehlers-Danlos Syndrome. The joints move wrong, the pain is constant, the autonomic nervous system misfires — and yet every standard diagnostic test comes back clean. No MRI finding to point at. No blood test to run. The International Classification of hEDS (2017) is a checklist: hypermobility criteria, family history, absence of other connective tissue conditions. If you check enough boxes, you have hEDS. The molecular mechanism behind why you have it remains, formally, unknown.

That is the diagnostic condition KLKVar was built into. It is a computational variant pathogenicity pipeline for all 15 genes in the kallikrein (KLK) gene family — the first tool of its kind oriented specifically toward hEDS — and it exists because the field recently acquired the first genetically credible candidate for the disease's molecular cause. Whether it fully explains hEDS in any individual patient is a separate question. But the pipeline gives researchers and clinicians a way to evaluate rare KLK variants found in patient sequencing data against a disease-specific scoring framework rather than generic deleteriousness predictors that were trained without this biology in mind.

KLKVar is Layer 1 of MoSEDS, a three-part computational series for molecular stratification of hEDS. It mirrors ChanVar (AUC 0.751, layer 1 of MiSOF for CACNA1A) in architecture and philosophy: nine features, a logistic regression Composite Pathogenicity Score, bootstrap confidence intervals, and open-source release. The differences are in the biology. KLK serine proteases are not ion channels; they are secreted enzymes that do their work in the extracellular matrix, and the dominant-negative mechanism implicated in hEDS is not a simple loss of function. That biology shapes every feature choice.

Cheers, Angie X.

---

## Layman's Guide

If you have hEDS and you have had genetic sequencing done, you may have been told that your results came back "negative" — meaning no known pathogenic variant was found. That is still almost certainly true for most hEDS patients, because the genetics of this condition are not yet fully understood. But recent research from the Medical University of South Carolina found something important: rare variants across a family of genes called kallikreins (KLK genes) appear with unusual frequency in hEDS patients. One variant in particular, KLK15 p.Gly226Asp, segregated with hEDS across two unrelated families and reproduced connective tissue defects in a mouse model.

KLKVar is a scoring tool for variants in these genes. If a patient or researcher has a rare change in KLK1, KLK5, KLK15, or any of the other 13 genes in this family, KLKVar computes a score (0 to 1) reflecting how likely that variant is to be pathogenic in an hEDS context. It draws on nine different kinds of evidence: how rare the variant is in the population, whether it destabilizes the protein structure, whether the changed amino acid position is conserved across species, whether it sits near the enzyme's active site, and several others.

The score is not a diagnosis. KLKVar cannot tell you whether you have hEDS or whether a given variant caused your symptoms. What it can do is help researchers prioritize which variants from a patient sequencing study are most worth investigating further, and help clinicians contextualize genetic findings in patients with a clinical hEDS diagnosis.

---

## Phase 01: Scientific Rationale and the KLK-hEDS Connection

Kallikreins are serine proteases. They share a conserved catalytic triad — histidine, aspartate, and serine — arranged to cleave peptide bonds in target substrates. The 15 human KLK genes occupy a contiguous 300-kilobase cluster on chromosome 19q13.33, which makes them an unusual genetic neighborhood: a family of biochemically similar enzymes, grouped, regulated in coordination, and collectively governing ECM remodeling, vascular tone, immune signaling, and tissue homeostasis.

KLK15 is expressed in connective and cardiac tissue. Its known substrates include fibronectin and lysyl oxidase (LOX), an enzyme that crosslinks collagen into load-bearing fibers. The 2024 Norris/Gensemer work at MUSC identified KLK15 p.Gly226Asp segregating with hEDS in two pedigrees. The variant alters how KLK15 and LOX compartmentalize within the ECM — not by eliminating KLK15 activity outright, but by disrupting the spatial relationship between the mutant protease and LOX, which impairs the crosslinking of collagen fibers that gives connective tissue its tensile strength. This is a dominant-negative mechanism: the mutant protein interferes with the normal protein's function. One copy of the damaged gene is enough.

Burden analysis across 197-200 sporadic hEDS patients found rare variants (MAF < 1%) enriched in 11 of the 15 KLK genes individually (p < 0.05 each) and across the entire KLK cluster at p = 2.28 × 10^-14. The effect is not limited to KLK15. The entire protease family appears to be under genetic pressure in hEDS.

This is the biological context KLKVar is designed to serve. A generic predictor like CADD or AlphaMissense assigns deleteriousness scores based on patterns trained across many disease contexts. When a researcher encounters KLK5 p.Arg34Cys or KLK12 p.Leu88Pro in a patient with hEDS, CADD can tell them the variant is likely damaging. It cannot tell them whether it is likely damaging in the specific way that matters for ECM remodeling in connective tissue. KLKVar can.

---

## Phase 02: Feature Architecture — Nine Features, One Score

KLKVar computes nine features per variant and combines them using logistic regression into a Composite Pathogenicity Score (CPS). Each feature is normalized to 0–1 before entering the model. Higher = more evidence for pathogenicity.

**f1: gnomAD Allele Frequency.** Population frequency is the most powerful single predictor of pathogenicity for rare Mendelian variants. Variants absent from gnomAD or present at MAF < 0.0001 score 1.0. Score decays linearly to 0.0 at MAF = 0.01. Source: gnomAD v4 REST API, queried in real time with disk caching.

**f2: FoldX Thermodynamic Stability (ΔΔG).** FoldX PositionScan computes the change in folding free energy caused by a substitution on the protein's 3D structure. Variants with ΔΔG > +2.0 kcal/mol are strongly destabilizing and score 1.0; stabilizing mutations score 0.0. This runs on AlphaFold2 or PDB structures pre-downloaded for each KLK gene. The FoldX binary is run locally; academic licenses are free.

**f3: Jensen-Shannon Divergence Conservation.** Evolutionarily constrained positions are more likely to be functionally critical. A multiple sequence alignment (MSA) of KLK1–KLK15 plus vertebrate orthologs is built with MAFFT. For each alignment column, Jensen-Shannon divergence (JSD) measures how different the amino acid distribution is from the alignment-wide background. Low JSD = high conservation = high f3 score. The JSD formula uses log base 2, yielding values bounded in [0, 1].

**f4: Active Site Proximity.** The catalytic triad (His/Asp/Ser) positions are known for each KLK gene from crystal structures and UniProt annotations. Variants within 8 Ångstroms of any catalytic atom (measured from C-alpha coordinates) score 1.0, decaying linearly to 0.0 at 16 Å. When structure files are unavailable, a sequence-distance approximation is used.

**f5: ECM Substrate Domain.** Published biochemical characterization of KLK substrate specificity defines which protein regions interact with fibronectin, collagen, LOX, and elastin. Variants falling within these curated exosite regions score 1.0; all others score 0.0. For KLK15, the LOX-binding interface (~residues 220–240) receives special annotation as a dominant-negative hotspot.

**f6: CADD-PHRED.** The CADD score (v1.7) provides a generic deleteriousness prior trained on human evolutionary patterns. PHRED-scaled CADD is normalized to 0–1 with a ceiling at PHRED 50. This contributes as one feature among nine, not as the primary score — which is the whole point of KLKVar's existence.

**f7: Grantham Distance.** The 1974 Grantham matrix encodes the physicochemical dissimilarity between pairs of amino acids based on composition, polarity, and molecular volume. Cys→Trp is the most radical substitution (distance 215, normalized to 1.0); Ile→Leu is conservative (distance 5, normalized to 0.023). Radical substitutions correlate with loss of protein function across disease contexts.

**f8: ClinVar Prior.** ClinVar annotations for the same variant or same protein position are weighted into a prior score. A known pathogenic annotation at that position scores 1.0; benign scores 0.0; uncertain significance scores 0.5. The ClinVar flat file is downloaded and filtered to KLK genes on setup.

**f9: GTEx Expression Context.** Not all KLK genes are equally relevant to hEDS. KLK3 (PSA) is almost exclusively expressed in prostate tissue. KLK15 is expressed in fibroblasts and cardiac tissue. GTEx v10 median TPM values across hEDS-relevant tissues (skin, artery, nerve, fibroblasts) are combined with curated tissue priors to produce an expression context weight. A damaging variant in KLK3 is less likely to manifest in connective tissue than the same variant in KLK15; f9 captures that.

**Figure 1: CPS Distribution by KLK Gene** — scatter plot of all scored variants by gene on the x-axis and CPS on the y-axis, colored by severity tier with bootstrap CI error bars. *Place after Phase 02.*

---

## Phase 03: Model Training, Validation, and Score Architecture

The logistic regression model is trained on 34 labeled variants: 15 pathogenic (from Norris/Gensemer lab supplementary data and ClinVar) and 19 benign (common gnomAD variants with no ClinVar pathogenic annotation). This is a small training set by the standards of genome-wide models, and the CPS should be interpreted accordingly. KLKVar is not a broad-population deleteriousness predictor; it is a disease-specific prior specifically calibrated to KLK biology in hEDS.

Training uses `scikit-learn`'s `LogisticRegression` with L2 regularization and balanced class weights to account for the pathogenic:benign imbalance. Calibration is applied via Platt scaling (sigmoid calibration with 5-fold cross-validation) to ensure that a CPS of 0.7 actually reflects roughly 70% probability of pathogenicity in the training distribution, not an uncalibrated logit output.

Model evaluation uses stratified 5-fold cross-validation with AUC as the primary metric. Bootstrap confidence intervals (1,000 iterations) are computed for each scored variant by perturbing feature values with Gaussian noise (σ = 0.05) and recomputing predictions, giving a 95% CI representing uncertainty in the feature measurements themselves.

Feature weights from the logistic regression identify which signals dominate the score. Based on prior biological expectations: f1 (MAF), f4 (active site proximity), and f5 (ECM domain) should carry the most weight in hEDS-specific contexts. f6 (CADD) should be a modest contributor.

**Figure 2: ROC Curve with AUC** — ROC curve annotated with CPS threshold markers at 0.3, 0.6, and 0.8, plus cross-validated AUC mean and standard deviation. *Place after Phase 03.*

---

## Phase 04: Dominant-Negative Flag and Severity Tiers

The KLK-hEDS mechanism is not a standard loss-of-function story. The Norris lab's mouse knock-in experiment showed that the Gly226Asp variant alters KLK15 and LOX compartmentalization within the ECM — suggesting that the mutant protein actively interferes with the wildtype protein's spatial organization of collagen crosslinking. This is a dominant-negative effect, and it has implications for therapeutic targeting: antisense oligonucleotide (ASO) approaches targeting the mutant allele specifically (as in AlleleSelect for CACNA1A) may be more appropriate than simple gene replacement.

KLKVar flags any variant meeting either of two structural criteria as potentially dominant-negative: f4 > 0.7 (within 8 Å of the catalytic triad, where the mutant enzyme may adopt a conformation that blocks the WT enzyme's access to substrate) or f5 > 0.7 (within a known ECM interaction domain, where altered compartmentalization is the most plausible pathomechanism). The DN flag is reported as a binary indicator alongside the CPS.

**Severity Tiers:**

CPS < 0.3: Tier 1 (Likely Benign) — variant unlikely to contribute to hEDS pathogenesis.
CPS 0.3-0.6: Tier 2 (Uncertain Significance) — insufficient evidence; candidate for functional follow-up.
CPS 0.6-0.8: Tier 3 (Likely Pathogenic) — strong multi-feature support; recommend clinical documentation and family history review.
CPS > 0.8: Tier 4 (High Confidence Pathogenic) — converging lines of evidence; recommend reporting as a variant of significance.

The KLK15 p.Gly226Asp index variant from the Norris lab should score Tier 3 or Tier 4 under this framework. It is used as the primary benchmark for model sanity-checking.

**Figure 3: Feature Contribution Chart** — horizontal bar chart showing individual f1-f9 scores for the highest-CPS variant in the input set, annotated with normalized model weights. *Place after Phase 04.*

---

## Phase 05: Output and Downstream Integration

KLKVar produces four outputs per run: a CSV of scored variants with all nine features, CPS, 95% bootstrap CI, severity tier, and DN flag; an interactive HTML report linking all figures; four Plotly figures; and the trained model pickle for future use.

The CSV output is designed for direct ingestion by HyphenScore (Layer 3 of MoSEDS). HyphenScore accepts two optional genetic feature columns: CPS from KLKVar and AERS from ACKRScope. When present, these augment the phenotypic clustering with molecular annotations and allow the identified subtypes to carry biological interpretations tied to specific molecular mechanisms.

For integration with DICE Registry data or other patient sequencing datasets: the pipeline accepts either a minimal CSV (gene + protein_change, two columns) or a VCF annotated with gene names and HGVS protein notation. Coordinate-level information (chrom/pos/ref/alt) is optional but improves gnomAD lookup accuracy. The SETUP.md covers VCF annotation with VEP and SnpEff.

**Figure 4: Calibration / Score Distribution** — calibration curve plotting mean predicted CPS against observed fraction pathogenic per bin, compared to the diagonal representing perfect calibration. When ground truth labels are absent, this figure shows the CPS histogram with tier threshold lines overlaid. *Place after Phase 05.*

---

## Limitations

The training set is small. Thirty-four labeled variants — fifteen pathogenic, nineteen benign — is not enough to train a robust genome-wide pathogenicity predictor. KLKVar was not designed to be one. It was designed to provide a disease-specific scoring framework for rare KLK variants in hEDS patients, where the relevant population of variants is itself small. As the field generates more hEDS WES data (the HEDGE study is sequencing over 1,000 patients through the Broad Institute), the training set can be expanded and the model retrained.

The dominant-negative flag is structural and heuristic, not empirically validated. Whether a given variant near the LOX-binding interface actually exerts a dominant-negative effect on wildtype KLK15 function in ECM compartmentalization is an experimental question that cannot be answered computationally with current data. The flag should be read as "elevated structural plausibility of dominant-negative mechanism," not as confirmation.

KLKVar does not model KLK regulatory variants. The 2025 hEDS GWAS found the most significant association in the ACKR3 locus, not in KLK genes directly; common regulatory variants near KLK genes may also contribute to hEDS risk in ways that missense pathogenicity scores cannot capture. ACKRScope (Layer 2 of MoSEDS) handles the regulatory variant problem for ACKR3 specifically.

---

## Closing Remarks

The discovery that the KLK gene family contributes to hEDS pathogenesis arrived quietly, in a 2024 mouse model paper and a 2025 human cohort study. It was not announced as a breakthrough. The genetics community tends toward understatement on these things, partly out of methodological caution and partly because a single gene cluster does not explain an entire disease. But it was the first genetically and biologically credible lead the field had ever produced for hEDS, and that matters.

There are people living in the diagnostic gap this research is trying to close. They have had every standard test run. They have seen every specialist. They know what their body does — the joints that subluxate without warning, the fatigue that does not respond to rest, the autonomic dysregulation that makes ordinary tasks unreliable — and they have been offered a checklist diagnosis and a referral to physical therapy. Some of them have accepted that this is the best medicine currently has. Some of them are still searching.

KLKVar is a small contribution to the infrastructure that researchers need to build a better answer. It is not a diagnostic tool, and it will not change anyone's clinical situation today. But if it helps a researcher at MUSC or the Broad Institute evaluate a novel KLK variant in a patient cohort faster, or helps a clinician contextualize a rare finding in a patient's sequencing report, or helps the HEDGE study annotate its 1,000-patient dataset more efficiently — then it is worth having built. The field's tools should be as good as the field's ambitions.

Open source, always.

Cheers, Angie X.
