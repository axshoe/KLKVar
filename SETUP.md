# KLKVar — Setup Guide

**KLK Gene Family Variant Pathogenicity Pipeline for hEDS**
The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar

---

## Prerequisites

### Required

| Tool | Version | Purpose | Download |
|------|---------|---------|----------|
| Python | 3.10+ | Core runtime | https://python.org/downloads |
| Git | 2.40+ | Version control | https://git-scm.com/downloads |
| MAFFT | 7.5+ | Multiple sequence alignment (f3) | https://mafft.cbrc.jp/alignment/software/ |

### Optional (Recommended)

| Tool | Purpose | Download |
|------|---------|----------|
| FoldX 5 | Thermodynamic stability (f2) | https://foldxsuite.crg.eu/academic-license-info |
| PyCharm | IDE | https://jetbrains.com/pycharm |

### FoldX Academic License

FoldX is free for academic use. Register at:
https://foldxsuite.crg.eu/academic-license-info

After registration, download `foldx_20231231.zip`, extract, and place the
`foldx` binary (or `foldx.exe` on Windows) in a directory on your PATH:

```powershell
# Windows PowerShell: add FoldX to PATH
$env:PATH += ";C:\tools\foldx"
# Or set permanently via System Properties > Environment Variables
```

If FoldX is unavailable, run with `--no-foldx` to skip f2. Scores will be less
accurate but the pipeline remains fully functional.

---

## Environment Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/axshoe/klkvar.git
cd klkvar
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If you encounter a PowerShell execution policy error:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 3. Install Python Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add src to PYTHONPATH

```powershell
$env:PYTHONPATH = "$PWD\src"
```

To make this permanent, add to your PowerShell profile:

```powershell
# Open profile in editor
notepad $PROFILE
# Add this line:
$env:PYTHONPATH = "C:\path\to\klkvar\src"
```

---

## Data Acquisition

All data sources are free and publicly accessible.

### 1. ClinVar Variant Summary

Download the ClinVar flat file (~700MB compressed):

```powershell
# Download to data/ directory
Invoke-WebRequest `
  -Uri "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz" `
  -OutFile "data\variant_summary.txt.gz"
```

KLKVar will auto-filter for KLK genes on first run and save `data\clinvar_klk.tsv`.

### 2. KLK Protein Sequences (for MSA)

Download all 15 human KLK sequences from UniProt in FASTA format:

```powershell
# Download KLK1-15 from UniProt
Invoke-WebRequest `
  -Uri "https://rest.uniprot.org/uniprotkb/stream?query=gene:KLK+AND+organism_id:9606+AND+reviewed:true&format=fasta" `
  -OutFile "data\klk_sequences.fasta"
```

### 3. Build Multiple Sequence Alignment (MAFFT)

Once MAFFT is installed:

```powershell
mafft --auto data\klk_sequences.fasta > data\klk_alignment.fasta
```

This takes about 30 seconds. The alignment is saved and reused on subsequent runs.

### 4. AlphaFold2 Structures (for FoldX and active site proximity)

Download pre-computed AlphaFold2 structures for each KLK gene:

```powershell
# Create structures directory
New-Item -ItemType Directory -Force data\structures

# Download KLK1-KLK15 (UniProt accession numbers)
$klk_uniprot = @{
  KLK1="P06870"; KLK2="P20151"; KLK3="P07288"; KLK4="Q9Y5K2";
  KLK5="Q9XXL7"; KLK6="P49862"; KLK7="P49863"; KLK8="O60259";
  KLK9="Q9UKR0"; KLK10="O43240"; KLK11="Q9UBX7"; KLK12="Q9UKR3";
  KLK13="Q9UKR2"; KLK14="Q9P0G3"; KLK15="Q9H2R5"
}

foreach ($gene in $klk_uniprot.Keys) {
    $accession = $klk_uniprot[$gene]
    $url = "https://alphafold.ebi.ac.uk/files/AF-${accession}-F1-model_v4.pdb"
    $output = "data\structures\${gene.ToLower()}_alphafold.pdb"
    Invoke-WebRequest -Uri $url -OutFile $output
    Write-Host "Downloaded $gene"
}
```

### 5. CADD Scores for KLK Locus

CADD pre-computed scores for chromosome 19 (KLK region, ~51.1-51.6 Mb):

```powershell
# Download CADD scores for the KLK locus (chr19, GRCh38)
# Full genome file is large; use the CADD API for targeted lookup if preferred
# API: https://cadd.gs.washington.edu/api/v1.0/
Invoke-WebRequest `
  -Uri "https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz" `
  -OutFile "data\cadd_whole_genome.tsv.gz"

# Extract KLK region only (optional, saves space)
# This requires 7-Zip or equivalent
# 7z e data\cadd_whole_genome.tsv.gz -so | findstr "^19" | awk '{if($2>=51100000 && $2<=51600000) print}' > data\cadd_klk.tsv
```

Alternatively, KLKVar will call the CADD API for individual variants if the local file is absent.

---

## Configuration

No API keys required. All data sources have free tiers.

Optional configuration file `config.yaml`:

```yaml
# config.yaml — KLKVar runtime configuration
gnomad_dataset: gnomad_r4
foldx_binary: foldx          # path to foldx binary; "foldx" if on PATH
n_bootstrap: 1000
random_seed: 42
data_dir: data/
output_dir: output/
use_foldx: true
log_level: INFO
```

---

## How to Run

### Train Model on Training Variants

```powershell
python -m klkvar.klkvar `
  --input data\training_variants.csv `
  --output output\ `
  --train `
  --seed 42
```

This trains the CPS model and saves it to `data\klkvar_model.pkl`.

### Score New Variants (CSV Input)

Your CSV needs at minimum: `gene`, `protein_change` columns.

```powershell
python -m klkvar.klkvar `
  --input my_variants.csv `
  --output output\ `
  --model-path data\klkvar_model.pkl `
  --n-bootstrap 1000
```

### Score New Variants (VCF Input)

```powershell
python -m klkvar.klkvar `
  --input patient.vcf `
  --output output\ `
  --model-path data\klkvar_model.pkl
```

### Skip FoldX (Faster Run)

```powershell
python -m klkvar.klkvar `
  --input my_variants.csv `
  --output output\ `
  --no-foldx
```

### Outputs

After a successful run, `output\` will contain:

```
output/
  klkvar_results.csv          — full results with CPS, CI, tier, DN flag
  klkvar_report.html          — interactive HTML report
  figures/
    figure1_cps_distribution.html   — CPS by gene (screenshottable)
    figure2_roc_curve.html          — ROC curve with AUC
    figure3_feature_importance.html — feature contributions
    figure4_calibration.html        — calibration / score distribution
```

---

## How to Run Tests

```powershell
pytest tests\ -v --tb=short
```

With coverage:

```powershell
pytest tests\ --cov=src/klkvar --cov-report=term-missing
```

Individual test class:

```powershell
pytest tests\test_klkvar.py::TestGranthamFeature -v
```

---

## GitHub Setup

### Initialize Repository

```powershell
cd klkvar
git init
git add .
git commit -m "Initial KLKVar pipeline — The Xiu Lab"
git remote add origin https://github.com/axshoe/klkvar.git
git branch -M main
git push -u origin main
```

### GitHub Actions (CI)

CI is configured in `.github\workflows\ci.yml`. It runs automatically on push
to `main` or `dev`. No additional setup required.

---

## Troubleshooting

### PowerShell Execution Policy

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### MAFFT Not Found

Ensure MAFFT is on your PATH. Test:

```powershell
mafft --version
```

Download from: https://mafft.cbrc.jp/alignment/software/

### gnomAD API Timeouts

gnomAD queries cache automatically to `data\gnomad_cache.csv`. If the API is slow,
first runs may take a few minutes. Subsequent runs use the cache.

### FoldX Binary Not Found

Set the full path explicitly:

```powershell
python -m klkvar.klkvar --input ... --model-path ... --no-foldx
# Then use --no-foldx until FoldX is installed
```

---

Cheers, Angie X.
The Xiu Lab | thexiulab.org | June 2026
