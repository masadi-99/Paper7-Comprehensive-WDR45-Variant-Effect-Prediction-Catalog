# Paper 7 — Comprehensive WDR45 Variant Effect Prediction Catalog
## Status: PIPELINE COMPLETE — Two optional improvements ready to run, then manuscript

---

## WHO IS TARA
Stanford Neuroscience PhD student studying BPAN (Beta-Propeller Associated Neurodegeneration), a rare X-linked neurodegenerative disease caused by mutations in WDR45. This is Paper 7 in a series of computational biology papers. She prefers autonomous execution, frequent git commits, and pinned versions. Random seed 42. Never fabricate data.

## HARDWARE
DGX Spark: 128 GB RAM, 20 ARM cores, NVIDIA GB10 GPU (sm_121 — NOT compatible with stable PyTorch CUDA, so ESM-1v ran on CPU), Ubuntu. Python 3.12.3, venv at `/home/masadi/Tara/.venv/`.

---

## WHAT THIS PROJECT DOES
Runs ALL 6,840 possible WDR45 missense variants (360 amino acids × 19 substitutions each) through 16 computational pathogenicity predictors. Creates an ensemble score, benchmarks against known pathogenic/benign variants, reclassifies VUS, and produces an interactive web resource.

**Target journals:** AJHG, Genetics in Medicine, or Human Mutation.

---

## DIRECTORY STRUCTURE
```
Paper7-Comprehensive-WDR45-Variant-Effect-Prediction-Catalog/
├── code/
│   ├── 01_variant_prep/
│   │   ├── generate_saturation_variants.py   # Step 2: generates 6,840 variants
│   │   ├── build_truth_set.py                # Step 3: truth set (OUTDATED — see below)
│   │   └── prepare_input_formats.py          # Step 4: VCF, protein, cDNA formats
│   ├── 02_predictors/
│   │   ├── run_alphamissense.py              # 100% coverage
│   │   ├── run_eve.py                        # WDR45 not in EVE (documented gap)
│   │   ├── run_esm1v.py                      # 100% coverage, CPU inference
│   │   ├── run_dbnsfp.py                     # 14 predictors via myvariant.info API
│   │   ├── run_polyphen2.py                  # Batch API failed; scores from dbNSFP instead
│   │   ├── integrate_cadd_prescored.py       # Maps CADD pre-scored SNVs to protein variants
│   │   └── merge_scores.py                   # Merges all into master table
│   ├── 03_analysis/
│   │   ├── benchmark_predictors.py           # ROC/PR AUC, bootstrap CIs
│   │   ├── ensemble_scoring.py               # AUC-weighted ensemble
│   │   ├── structural_correlation.py         # Correlates with Paper 4 structure
│   │   └── vus_reclassification.py           # ACMG/AMP-style reclassification
│   ├── 04_web_resource/
│   │   └── build_web_resource.py             # Standalone interactive HTML
│   └── 05_figures/
│       └── generate_figures.py               # 6 publication figures
├── data/
│   ├── external/
│   │   ├── alphamissense/                    # Downloaded AM files (~1.8 GB total)
│   │   ├── cadd/wdr45_cadd_prescored.tsv     # 18,000 pre-scored SNVs from CADD v1.7
│   │   └── dbnsfp/                           # Empty (used API instead of download)
│   ├── processed/
│   │   ├── saturation_variants.csv           # 6,840 rows, the master variant list
│   │   ├── truth_set.csv                     # 33 variants (24P, 9B)
│   │   ├── variant_coordinate_mapping.csv    # Protein → genomic coordinate map
│   │   ├── input_vcf/wdr45_saturation.vcf    # 2,130 single-nt VCF entries
│   │   ├── input_protein_format.tsv          # For protein-level predictors
│   │   ├── input_polyphen2.txt               # PolyPhen-2 batch format
│   │   ├── input_provean/                    # FASTA + variant list
│   │   └── predictor_scores/                 # One CSV per predictor + combined
│   │       ├── alphamissense.csv             # 6,840 scored
│   │       ├── esm1v.csv                     # 6,840 scored
│   │       ├── eve.csv                       # Empty (WDR45 not covered)
│   │       ├── dbnsfp_combined.csv           # 14 predictors, ~2,130 scored each
│   │       ├── revel.csv, sift.csv, ...      # Individual extracts from dbNSFP
│   │       └── polyphen2.csv                 # From dbNSFP (batch API didn't work)
│   └── raw/
│       ├── clinvar_significance_cache.json   # ClinVar germline_classification
│       ├── ensembl_cds_to_genomic.json       # 1,083 CDS→genomic position mappings
│       ├── ncbi_transcript_info.json         # CDS sequence for NM_001029896.2
│       ├── exon_coordinates.json             # NCBI gene API response
│       └── gnomad_missense_real.csv          # 229 real gnomAD missense variants
├── results/
│   ├── tables/
│   │   ├── merged_scores.csv                 # 6,840 × 49 columns, master table
│   │   ├── benchmark_metrics.csv             # Per-predictor AUC, CI, MCC
│   │   ├── roc_pr_curves.json                # Curve data for plotting
│   │   ├── ensemble_scores.csv               # 6,840 rows with ensemble + tiers
│   │   ├── structural_correlation.csv        # Per-position structural features
│   │   └── vus_reclassification.csv          # 118 VUS with recommendations
│   ├── figures/                              # PNG + PDF for all 6 figures
│   └── web/
│       ├── index.html                        # Standalone interactive heatmap (2.4 MB)
│       └── data.json                         # Embedded data for web resource
├── manuscript/                               # EMPTY — not yet drafted
├── environment.yml
└── lab_notebook.md                           # Comprehensive decision log
```

---

## CRITICAL REFERENCE INFORMATION

### Gene/Protein IDs
- **Gene:** WDR45 (also called WIPI4), located at Xp11.23, **minus strand**
- **Transcript (MANE Select):** NM_001029896.2
- **Protein:** NP_001025067.1 = UniProt Q9Y484 = **360 amino acids**
- **Ensembl canonical transcript:** ENST00000376372
- **CDS:** 1,083 nt (360 codons + 1 stop), starts at mRNA position 155

### Protein Sequence Source
`Paper4-.../data/structures/Q9Y484.fasta` — verified identical to NP_001025067.1.

**IMPORTANT ISOFORM NOTE:** There are TWO RefSeq proteins:
- NP_009006.2 = isoform 1, **361 aa** (from NM_007075.4, 12 exons)
- NP_001025067.1 = isoform 2, **360 aa** (from NM_001029896.2, 11 exons, MANE Select)

These are NOT just offset by 1 — they diverge at position 79 due to alternative splicing. Our entire analysis uses the 360-aa isoform (Q9Y484 = NP_001025067.1).

### Genomic Coordinates
- CDS position 1 (start codon) → chrX:49078095 (GRCh38)
- Minus strand: CDS position increases as genomic position decreases
- Full CDS-to-genomic mapping cached in `data/raw/ensembl_cds_to_genomic.json`
- Validated: c.1A>G = chrX:49078095 (p.Met1Val) ✓

### WD40 Structure
7-bladed beta-propeller:
- Blade 1: 48-87, Blade 2: 90-129, Blade 3: 137-176, Blade 4: 179-218
- Blade 5: 221-260, Blade 6: 268-311, Blade 7: 314-354
- **LRRG motif** (PI3P-binding): positions 231-234 (highest pathogenicity scores)

---

## KNOWN BUG IN PAPER 4 DATA

**Paper 4's `wdr45_variant_database.csv` has WRONG protein positions and ref_aa/alt_aa for ALL variants.** The `position` field and amino acid fields do not correspond to the Q9Y484 sequence. This was discovered when truth set variants failed to match the saturation variant grid.

**Root cause:** Paper 4's `compile_variants.py` parsed ClinVar HGVS protein notation but mapped positions incorrectly — possibly using a different isoform's numbering or an offset bug in the HGVS parser.

**Resolution for Paper 7:** Truth set was rebuilt from scratch:
- Pathogenic (24 variants): ClinVar variant IDs → esummary API → canonical SPDI → genomic coordinates → reverse-mapped through Ensembl CDS-to-genomic → verified protein position against Q9Y484
- Benign (9 variants): gnomAD API v4 → filtered for missense with AF > 0.00005 → verified ref_aa against Q9Y484

**This bug also affects Paper 4's planned analyses** (FoldX, variant mapping) which haven't been run yet. Paper 4 needs the same coordinate verification treatment before proceeding.

---

## PREDICTOR RESULTS

### Coverage Summary
| Predictor | Coverage | Source | Notes |
|-----------|----------|--------|-------|
| AlphaMissense | 6,840 (100%) | Pre-computed protein-level TSV | Google Cloud download |
| ESM-1v | 6,840 (100%) | Local CPU inference (1 of 5 checkpoints) | ~35 min on DGX Spark CPU |
| GERP++ | 6,840 (100%) | myvariant.info → position-level extension | Same score for all AAs at a position |
| PhyloP | 6,840 (100%) | myvariant.info → position-level extension | Same score for all AAs at a position |
| phastCons | 6,840 (100%) | myvariant.info → position-level extension | Same score for all AAs at a position |
| REVEL | 2,111 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| MetaRNN | 2,114 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| SIFT | 2,111 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| MPC | 2,075 (30%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| PrimateAI | 2,073 (30%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| PolyPhen-2 | 2,105 (31%) | myvariant.info (dbNSFP) | Batch API failed |
| FATHMM | 2,110 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| VEST4 | 2,108 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| ClinPred | 2,130 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| CADD | 2,130 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| PROVEAN | 2,110 (31%) | myvariant.info (dbNSFP) | Only single-nt codon changes |
| EVE | 0 (0%) | Not available | WDR45 not in EVE database |

**Why ~31% coverage for SNV-based predictors:** These tools operate on genomic coordinates (VCF format) and only score single-nucleotide variants. Of 6,840 amino acid substitutions, only 2,130 can be caused by a single nucleotide change in the codon. The rest require 2-3 nucleotide changes and have no genomic-level score. This is an inherent limitation, not a bug.

### Benchmark (ROC AUC, n=33: 24 pathogenic, 9 benign)
| Rank | Predictor | AUC | 95% CI | Coverage |
|------|-----------|-----|--------|----------|
| 1 | MetaRNN | 1.000 | [1.000-1.000] | 31% |
| 2 | ClinPred | 1.000 | [1.000-1.000] | 31% |
| 3 | **ESM-1v** | **0.968** | [0.900-1.000] | **100%** |
| 4 | VEST4 | 0.958 | [0.880-1.000] | 31% |
| 5 | PolyPhen-2 | 0.956 | [0.861-1.000] | 31% |
| 6 | CADD | 0.933 | [0.838-0.995] | 31% |
| 7 | **AlphaMissense** | **0.931** | [0.833-1.000] | **100%** |
| 8 | SIFT | 0.910 | [0.729-1.000] | 31% |
| 9 | REVEL | 0.907 | [0.700-1.000] | 31% |
| 10 | MPC | 0.884 | [0.716-1.000] | 30% |
| 11 | PrimateAI | 0.878 | [0.672-1.000] | 30% |
| 12 | PROVEAN | 0.806 | [0.616-0.957] | 31% |
| 13-16 | Conservation scores & FATHMM | <0.57 | — | 100%/31% |

**Caveat:** MetaRNN and ClinPred achieving perfect AUC (1.000) likely reflects data leakage — they were trained on ClinVar data that overlaps with our truth set. ESM-1v (0.968, 100% coverage, no ClinVar training) is arguably the most useful single predictor for WDR45.

### Ensemble Scoring
- Method: AUC-weighted average of min-max normalized scores (1 = most damaging)
- Inverted predictors (lower = more damaging → flipped): SIFT, PROVEAN, FATHMM, ESM-1v
- Score distribution: mean 0.659, median 0.701
- Pathogenicity tiers: 1,645 high-confidence pathogenic, 22 high-confidence benign

### VUS Reclassification
- 118 ClinVar VUS missense variants evaluated
- 41 → Likely pathogenic (PP3_Strong): ensemble score ≥ 10th percentile of truth set pathogenic
- 31 → Likely benign (BP4_Moderate): score ≤ 90th percentile of truth set benign
- 11 → Likely benign (BP4_Strong): score ≤ median of truth set benign
- 35 → Uncertain

### Structural Correlation
- FRRG/LRRG motif (positions 231-234): mean score 0.853 (highest in protein)
- Blade 5 (PI3P-binding region, 221-260): highest blade score (0.728)
- WD40 blade vs loop: p=0.08 (marginal, protein is ~80% blade)

---

## FIGURES GENERATED
1. **Saturation mutagenesis heatmap** — 360 × 20 grid, ensemble score coloring, WD40 blade annotations
2. **ROC curves** — all 16 predictors on same axes
3. **AUC comparison bar chart** — sorted with 95% bootstrap CIs
4. **Predictor correlation matrix** — Spearman pairwise correlations
5. **Structural correlation** — 3 panels: per-position profile, blade vs loop violin, per-blade bars
6. **VUS reclassification waterfall** — sorted by ensemble score with recommendation coloring

All in PNG (300 dpi) + PDF format.

---

## WHAT'S NOT DONE

### 1. ESM-1v: Run all 5 checkpoints (READY TO GO)
**Status:** Script already updated, all 5 model checkpoints already downloaded to `~/.cache/torch/hub/checkpoints/`.
The file `code/02_predictors/run_esm1v.py` has been edited to list all 5 models. Just run:
```bash
source /home/masadi/Tara/.venv/bin/activate
OMP_NUM_THREADS=4 python Paper7-.../code/02_predictors/run_esm1v.py
```
This takes ~2.5 hours on CPU (5 × ~30 min each). After completion, re-run the full pipeline from merge_scores.py onward.

Currently using only checkpoint 1. Meier et al. 2021 recommend averaging all 5 for more robust scoring. Current ESM-1v AUC = 0.968 with 1 checkpoint; expect marginal improvement with 5.

### 2. CADD pre-scored integration (DONE but scores unchanged)
Downloaded 18,000 CADD pre-scored SNVs from the whole-genome file via remote tabix (with SSL fix: `export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`). Script at `code/02_predictors/integrate_cadd_prescored.py`.

**Result:** Coverage stays at 2,130/6,840 (31.1%) — this is the theoretical maximum for CADD since only 2,130 amino acid substitutions are reachable via single-nucleotide codon changes. The pre-scored file confirmed our existing scores; no new coverage gained. The ~31% limit applies to ALL SNV-based predictors (REVEL, SIFT, MetaRNN, etc.) and is fundamental, not fixable.

The downloaded CADD file is at `data/external/cadd/wdr45_cadd_prescored.tsv`.

### 3. dbNSFP bulk download (NOT NEEDED)
We attempted downloading dbNSFP chrX from S3 — URLs are not valid for direct download (requires academic license portal). However, myvariant.info API already got 2,111/2,130 SNV-accessible variants (99.1%). The 19 missing variants are negligible. **No action needed.**

### 4. Manuscript (manuscript/ is empty)
The manuscript has not been drafted. All data, figures, and tables are ready.

### 5. Optional predictor additions (low priority)
- **MutPred2:** Requires manual web submission at mutpred2.mutdb.org, 2-5 day queue. Would add molecular mechanism predictions (which pathways are disrupted).
- **PROVEAN standalone:** The standalone PROVEAN server (provean.jcvi.org) could give 100% coverage vs the 31% from dbNSFP. Requires batch submission in groups of 100.
- **PolyPhen-2 standalone:** Same situation — batch web submission could give 100% coverage.

### Self-checks from the briefing (status)
- [x] Correct transcript/protein for all coordinate systems (verified NM_001029896.2 → Q9Y484)
- [x] Truth set free of circular logic (documented which predictors may have leakage)
- [ ] Hemizygous vs heterozygous contexts — not explicitly handled (WDR45 is X-linked)
- [x] Ensemble weights from test performance
- [x] Disclosed which predictors may have seen WDR45 variants during training

---

## GIT
- **Parent repo (Tara):** `origin https://github.com/masadi-99/BPAN-Drug-Repurposing.git` on branch `master`
- **Paper 7 standalone repo:** `origin https://github.com/masadi-99/Paper7-Comprehensive-WDR45-Variant-Effect-Prediction-Catalog.git` on branch `main`
  - Has its own `.git` inside the Paper7 folder
  - Git config: user.name "Tara", user.email "tara@stanford.edu"

---

## HOW TO RE-RUN THE PIPELINE
```bash
cd /home/masadi/Tara
source .venv/bin/activate
P7=Paper7-Comprehensive-WDR45-Variant-Effect-Prediction-Catalog

# Step 2-4: Variant prep (fast, ~2 min)
python $P7/code/01_variant_prep/generate_saturation_variants.py
python $P7/code/01_variant_prep/build_truth_set.py
python $P7/code/01_variant_prep/prepare_input_formats.py

# Step 5-12: Predictors
python $P7/code/02_predictors/run_alphamissense.py          # ~1 min
python $P7/code/02_predictors/run_dbnsfp.py                 # ~5 min (API calls)
python $P7/code/02_predictors/run_eve.py                    # instant (WDR45 not in EVE)
OMP_NUM_THREADS=4 python $P7/code/02_predictors/run_esm1v.py  # ~2.5 hrs (5 checkpoints) or ~30 min (1 checkpoint)
python $P7/code/02_predictors/integrate_cadd_prescored.py   # instant (uses pre-downloaded file)

# Step 13-17: Analysis (~1 min total)
python $P7/code/02_predictors/merge_scores.py
python $P7/code/03_analysis/benchmark_predictors.py
python $P7/code/03_analysis/ensemble_scoring.py
python $P7/code/03_analysis/structural_correlation.py
python $P7/code/03_analysis/vus_reclassification.py

# Step 18-19: Outputs (~30 sec)
python $P7/code/05_figures/generate_figures.py
python $P7/code/04_web_resource/build_web_resource.py
```

### CADD pre-scored download (if needed again)
The CADD tabix fetch requires an SSL cert fix on this system:
```bash
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export HTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
```
Then use pysam TabixFile to fetch from `https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz` region `X:49074000-49080000`. See `integrate_cadd_prescored.py` for the full integration.

---

## KEY FILES FOR A NEW SESSION TO READ FIRST
1. This file (`STATUS.md`)
2. `lab_notebook.md` — detailed decision log with rationale
3. `results/tables/benchmark_metrics.csv` — predictor performance
4. `results/tables/ensemble_scores.csv` — the main output (6,840 rows)
5. `data/processed/truth_set.csv` — the 33 verified truth set variants
