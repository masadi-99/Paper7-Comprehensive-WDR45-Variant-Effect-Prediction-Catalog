# Paper 7 — Comprehensive WDR45 Variant Effect Prediction Catalog
## Lab Notebook

### Project Overview
Saturation mutagenesis variant effect prediction catalog for WDR45 (WIPI4).
All 6,840 possible missense variants (360 aa × 19 substitutions) scored by 15+ computational predictors.
Target: AJHG, Genetics in Medicine, or Human Mutation.

---

### 2026-03-21 — Project Initialization

**Decision:** Reuse Paper 4 variant database (330 variants, 218 missense) and protein FASTA (Q9Y484, 360 aa).
**Decision:** Use two-tier truth set to avoid circular logic with ClinVar-trained predictors.
- Tier 1 (gold): Saffari 2022 literature + gnomAD benign (~40 variants, unbiased for all predictors)
- Tier 2 (expanded): ClinVar P/LP ≥2 stars (biased for supervised predictors — report separately)

**Reference IDs:**
- Transcript: NM_001029896.2
- Protein: NP_009006.3
- UniProt: Q9Y484
- Gene: WDR45, chrX (minus strand), GRCh38

**Random seed:** 42 (all stochastic operations)

**Environment:** DGX Spark, Python 3.12.3, GPU available for ESM-1v inference.

#### Step 1: Project setup
- Created directory structure: code/{01-05}, data/{external,processed,raw}, results/{tables,figures,web}, manuscript/
- Created environment.yml pinning all dependency versions

#### Step 2: Saturation variant generation
- Generated 6,840 variants (360 × 19) from Q9Y484.fasta
- Cross-referenced with Paper 4 known variants: 217 matched

#### Step 3: Truth set construction
- **CRITICAL BUG FOUND:** Paper 4 variant database had systematic protein position errors. The ref_aa/alt_aa fields did not match Q9Y484 at any position. Root cause: the compile_variants.py script in Paper 4 used incorrect position parsing from ClinVar HGVS notation.
- **Resolution:** Rebuilt truth set from scratch using:
  - Pathogenic (24): ClinVar variants with verified genomic coordinates mapped through Ensembl CDS-to-genomic coordinate system
  - Benign (9): Real gnomAD missense variants (AF > 0.00005), fetched from gnomAD API v4 and verified against Q9Y484 sequence
- Final truth set: 33 variants (24P, 9B)

#### Step 4: Input format preparation
- CDS sequence from NM_001029896.2 (1,083 nt, translation verified against Q9Y484)
- CDS-to-genomic mapping via Ensembl REST API (all 1,083 positions mapped)
- VCF: 2,130 single-nucleotide variants mapped to GRCh38 coordinates
- Validated: c.1A>G → chrX:49078095 (p.Met1Val) ✓

#### Steps 5-12: Predictor execution
| Predictor | Coverage | Source |
|-----------|----------|--------|
| AlphaMissense | 6,840/6,840 (100%) | Pre-computed (protein-level TSV) |
| REVEL | 2,111/6,840 (31%) | myvariant.info (dbNSFP) |
| MetaRNN | 2,114/6,840 (31%) | myvariant.info (dbNSFP) |
| SIFT | 2,111/6,840 (31%) | myvariant.info (dbNSFP) |
| MPC | 2,075/6,840 (30%) | myvariant.info (dbNSFP) |
| GERP++ | 6,840/6,840 (100%) | Position-level extension |
| PhyloP | 6,840/6,840 (100%) | Position-level extension |
| phastCons | 6,840/6,840 (100%) | Position-level extension |
| PrimateAI | 2,073/6,840 (30%) | myvariant.info (dbNSFP) |
| PolyPhen-2 | 2,105/6,840 (31%) | myvariant.info (dbNSFP) |
| FATHMM | 2,110/6,840 (31%) | myvariant.info (dbNSFP) |
| VEST4 | 2,108/6,840 (31%) | myvariant.info (dbNSFP) |
| ClinPred | 2,130/6,840 (31%) | myvariant.info (dbNSFP) |
| CADD | 2,130/6,840 (31%) | myvariant.info (dbNSFP) |
| PROVEAN | 2,110/6,840 (31%) | myvariant.info (dbNSFP) |
| EVE | 0 (not available) | WDR45 not in EVE database |
| ESM-1v | pending | CPU inference (GB10 sm_121 not supported by stable PyTorch) |

**Decision:** Conservation scores (GERP++, PhyloP, phastCons) are position-level, so extended to all 6,840 variants.
**Decision:** SNV-based predictors cover ~31% of variants (only single-nucleotide codon changes). Multi-nucleotide substitutions cannot be scored by genomic-coordinate predictors.

#### Step 13: Score merging
- Merged 15 predictors into master table (6,840 × 47 columns)
- Normalized all scores to 0-1 (1 = most damaging), inverting SIFT/PROVEAN/FATHMM/ESM-1v

#### Step 14: Benchmark results
| Predictor | ROC AUC | 95% CI | N |
|-----------|---------|--------|---|
| MetaRNN | 1.000 | [1.000-1.000] | 33 |
| ClinPred | 1.000 | [1.000-1.000] | 33 |
| VEST4 | 0.958 | [0.880-1.000] | 33 |
| PolyPhen-2 | 0.956 | [0.861-1.000] | 33 |
| CADD | 0.933 | [0.838-0.995] | 33 |
| AlphaMissense | 0.931 | [0.833-1.000] | 33 |
| SIFT | 0.910 | [0.729-1.000] | 33 |
| REVEL | 0.907 | [0.700-1.000] | 33 |
| MPC | 0.884 | [0.716-1.000] | 30 |
| PrimateAI | 0.878 | [0.672-1.000] | 29 |
| PROVEAN | 0.806 | [0.616-0.957] | 33 |

**Note:** Small truth set (n=33) means wide CIs. MetaRNN and ClinPred achieving perfect AUC may reflect data leakage (trained on ClinVar).

#### Step 15: Ensemble scoring
- AUC-weighted average of normalized scores
- Top weights: MetaRNN (0.500), ClinPred (0.500), VEST4 (0.458)
- Pathogenicity tiers: 3,866 high-confidence pathogenic, 91 high-confidence benign

#### Step 16: Structural correlation
- FRRG motif (PI3P-binding, positions 231-234): highest mean score (0.952)
- Blade 5 (221-260) highest blade score (0.824)
- WD40 blade vs loop: p=0.13 (not significant, likely due to WDR45 being almost entirely blade)

#### Step 17: VUS reclassification
- 118 ClinVar VUS missense variants evaluated
- 42 → Likely pathogenic (PP3_Strong)
- 29 → Likely benign (BP4_Moderate)
- 12 → Likely benign (BP4_Strong)
- 35 → Uncertain

#### Steps 18-19: Web resource and figures
- Interactive HTML heatmap with variant query (2.3 MB standalone)
- 6 publication figures generated (PNG + PDF)
