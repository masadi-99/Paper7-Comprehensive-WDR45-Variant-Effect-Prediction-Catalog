#!/usr/bin/env python3
"""
Paper 7 — Integrate CADD pre-scored SNVs from tabix-extracted whole-genome file.

The pre-scored file covers ALL possible SNVs in the WDR45 region, giving us
CADD scores for every single-nucleotide variant (vs ~31% from dbNSFP via
myvariant.info).

Maps genomic coordinates → protein positions using the coordinate mapping,
then updates the existing CADD scores in dbnsfp_combined.csv.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
CADD_FILE = PROJECT_DIR / "data/external/cadd/wdr45_cadd_prescored.tsv"
COORD_MAP = PROJECT_DIR / "data/processed/variant_coordinate_mapping.csv"
VARIANTS = PROJECT_DIR / "data/processed/saturation_variants.csv"
DBNSFP_COMBINED = PROJECT_DIR / "data/processed/predictor_scores/dbnsfp_combined.csv"
CADD_OUTPUT = PROJECT_DIR / "data/processed/predictor_scores/cadd.csv"

# WDR45 CDS info (NM_001029896.2, minus strand)
# CDS positions mapped via Ensembl
CDS_TO_GENOMIC_CACHE = PROJECT_DIR / "data/raw/ensembl_cds_to_genomic.json"


def load_cds_mapping():
    """Load CDS-to-genomic position mapping."""
    import json
    with open(CDS_TO_GENOMIC_CACHE) as f:
        cds_map = json.load(f)
    # Convert to {genomic_pos: cds_pos} dict
    genomic_to_cds = {}
    for cds_str, gpos in cds_map.items():
        genomic_to_cds[int(gpos)] = int(cds_str)
    return genomic_to_cds


def codon_table():
    """Standard genetic code."""
    bases = ['T', 'C', 'A', 'G']
    codons = [a + b + c for a in bases for b in bases for c in bases]
    amino_acids = (
        'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'
    )
    return dict(zip(codons, amino_acids))


def main():
    print("=" * 60)
    print("Paper 7 — Integrate CADD Pre-scored SNVs")
    print("=" * 60)

    # Load CADD pre-scored
    cadd = pd.read_csv(CADD_FILE, sep='\t', comment='#',
                       names=['chrom', 'pos', 'ref', 'alt', 'raw_score', 'phred'])
    print(f"Loaded {len(cadd)} CADD pre-scored SNVs")

    # Load CDS mapping
    genomic_to_cds = load_cds_mapping()
    print(f"CDS mapping: {len(genomic_to_cds)} positions")

    # Load CDS sequence to determine codons
    import json
    with open(PROJECT_DIR / "data/raw/ncbi_transcript_info.json") as f:
        tx_info = json.load(f)
    cds_seq = tx_info['cds_sequence']
    print(f"CDS sequence: {len(cds_seq)} nt")

    codon_map = codon_table()

    # For each CADD SNV, determine protein-level consequence
    # WDR45 is on MINUS strand: genomic REF complement = CDS base
    complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

    results = []
    for _, row in cadd.iterrows():
        gpos = int(row['pos'])
        if gpos not in genomic_to_cds:
            continue  # Not in CDS

        cds_pos = genomic_to_cds[gpos]  # 1-based CDS position
        cds_idx = cds_pos - 1  # 0-based

        # Determine codon position (0, 1, or 2 within codon)
        codon_num = cds_idx // 3  # 0-based codon index
        codon_offset = cds_idx % 3
        codon_start = codon_num * 3

        if codon_start + 3 > len(cds_seq):
            continue  # Stop codon area

        ref_codon = cds_seq[codon_start:codon_start + 3]
        ref_aa = codon_map.get(ref_codon, '?')

        # Minus strand: genomic alt → complement for CDS
        alt_base = complement.get(row['alt'], '?')

        # Build mutant codon
        mut_codon = list(ref_codon)
        mut_codon[codon_offset] = alt_base
        mut_codon = ''.join(mut_codon)
        alt_aa = codon_map.get(mut_codon, '?')

        if ref_aa == alt_aa:
            continue  # Synonymous
        if alt_aa == '*':
            continue  # Nonsense, not missense

        protein_pos = codon_num + 1  # 1-based

        results.append({
            'position': protein_pos,
            'ref_aa': ref_aa,
            'alt_aa': alt_aa,
            'cadd_raw': row['raw_score'],
            'cadd_phred': row['phred'],
            'genomic_pos': gpos,
            'ref_nt': row['ref'],
            'alt_nt': row['alt'],
        })

    cadd_df = pd.DataFrame(results)
    print(f"\nMapped to {len(cadd_df)} missense variants")

    # Load saturation variants to check coverage
    sat = pd.read_csv(VARIANTS)
    print(f"Saturation variants: {len(sat)}")

    # Merge — some amino acid changes can come from multiple SNVs
    # Take highest CADD score when multiple SNVs produce the same AA change
    cadd_best = cadd_df.groupby(['position', 'ref_aa', 'alt_aa']).agg({
        'cadd_raw': 'max',
        'cadd_phred': 'max',
    }).reset_index()

    # Merge with saturation variants
    merged = sat[['position', 'ref_aa', 'alt_aa']].merge(
        cadd_best, on=['position', 'ref_aa', 'alt_aa'], how='left'
    )

    scored = merged['cadd_phred'].notna().sum()
    print(f"CADD coverage: {scored}/{len(merged)} ({100*scored/len(merged):.1f}%)")

    # Save standalone CADD file
    os.makedirs(CADD_OUTPUT.parent, exist_ok=True)
    merged.to_csv(CADD_OUTPUT, index=False)
    print(f"Saved to {CADD_OUTPUT}")

    # Update dbnsfp_combined.csv with improved CADD scores
    if DBNSFP_COMBINED.exists():
        dbnsfp = pd.read_csv(DBNSFP_COMBINED)
        old_cadd = dbnsfp['cadd_phred'].notna().sum()

        # Update CADD columns with pre-scored values (prefer pre-scored)
        for _, row in cadd_best.iterrows():
            mask = (dbnsfp['position'] == row['position']) & \
                   (dbnsfp['ref_aa'] == row['ref_aa']) & \
                   (dbnsfp['alt_aa'] == row['alt_aa'])
            if mask.any():
                dbnsfp.loc[mask, 'cadd_raw'] = row['cadd_raw']
                dbnsfp.loc[mask, 'cadd_phred'] = row['cadd_phred']

        new_cadd = dbnsfp['cadd_phred'].notna().sum()
        print(f"\nUpdated dbnsfp_combined.csv CADD coverage: {old_cadd} → {new_cadd}")
        dbnsfp.to_csv(DBNSFP_COMBINED, index=False)

    print("\nDone!")


if __name__ == "__main__":
    main()
