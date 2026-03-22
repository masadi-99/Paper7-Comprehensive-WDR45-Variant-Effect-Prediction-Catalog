#!/usr/bin/env python3
"""
Paper 7 — Step 2: Generate all possible single amino acid substitutions for WDR45.

Produces 360 positions × 19 non-self substitutions = 6,840 variants.
Cross-references with Paper 4's known variant database.

Input:  Paper4 Q9Y484.fasta + wdr45_missense_variants.csv
Output: data/processed/saturation_variants.csv
"""

import os
import sys
from pathlib import Path
import pandas as pd
from Bio import SeqIO

# Paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
PAPER4_DIR = Path("/home/masadi/Tara/Paper4-Structure-Based-Variant-Mapping-and-Druggability-Analysis")
FASTA_PATH = PAPER4_DIR / "data/structures/Q9Y484.fasta"
KNOWN_VARIANTS_PATH = PAPER4_DIR / "data/variants/wdr45_missense_variants.csv"
OUTPUT_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"

# Standard amino acids
AMINO_ACIDS = sorted("ACDEFGHIKLMNPQRSTVWY")

# Three-letter codes for HGVS notation
AA_3LETTER = {
    'A': 'Ala', 'C': 'Cys', 'D': 'Asp', 'E': 'Glu', 'F': 'Phe',
    'G': 'Gly', 'H': 'His', 'I': 'Ile', 'K': 'Lys', 'L': 'Leu',
    'M': 'Met', 'N': 'Asn', 'P': 'Pro', 'Q': 'Gln', 'R': 'Arg',
    'S': 'Ser', 'T': 'Thr', 'V': 'Val', 'W': 'Trp', 'Y': 'Tyr',
}


def read_protein_sequence(fasta_path):
    """Read the WDR45 protein sequence from FASTA."""
    record = SeqIO.read(fasta_path, "fasta")
    seq = str(record.seq)
    print(f"Read protein sequence: {record.id}")
    print(f"  Length: {len(seq)} amino acids")
    print(f"  First 10: {seq[:10]}")
    print(f"  Last 10:  {seq[-10:]}")
    return seq


def load_known_variants(path):
    """Load known missense variants from Paper 4 database."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} known missense variants from Paper 4")
    # Create lookup key: (position, alt_aa)
    known = {}
    for _, row in df.iterrows():
        key = (int(row['position']), row['alt_aa'])
        known[key] = {
            'clinvar_id': row.get('clinvar_id', ''),
            'clinical_significance': row.get('clinical_significance', ''),
            'source': row.get('source', ''),
            'hgvs': row.get('hgvs', ''),
        }
    return known


def generate_saturation_variants(sequence, known_variants):
    """Generate all possible single amino acid substitutions."""
    variants = []
    for pos_idx, ref_aa in enumerate(sequence):
        position = pos_idx + 1  # 1-based
        if ref_aa not in AMINO_ACIDS:
            print(f"  WARNING: Non-standard AA '{ref_aa}' at position {position}, skipping")
            continue
        for alt_aa in AMINO_ACIDS:
            if alt_aa == ref_aa:
                continue
            hgvs_p = f"p.{AA_3LETTER[ref_aa]}{position}{AA_3LETTER[alt_aa]}"
            key = (position, alt_aa)
            known_info = known_variants.get(key, {})
            variants.append({
                'position': position,
                'ref_aa': ref_aa,
                'alt_aa': alt_aa,
                'hgvs_p': hgvs_p,
                'is_known': bool(known_info),
                'known_source': known_info.get('source', ''),
                'known_clinvar_id': known_info.get('clinvar_id', ''),
                'known_significance': known_info.get('clinical_significance', ''),
            })
    return variants


def validate_output(df, sequence):
    """Run validation checks on the generated variant set."""
    errors = []
    # Check total count
    expected = len(sequence) * 19
    if len(df) != expected:
        errors.append(f"Expected {expected} variants, got {len(df)}")
    # Check 19 variants per position
    counts = df.groupby('position').size()
    bad_positions = counts[counts != 19]
    if len(bad_positions) > 0:
        errors.append(f"Positions with != 19 variants: {bad_positions.to_dict()}")
    # Check ref_aa matches sequence
    for pos in range(1, len(sequence) + 1):
        pos_variants = df[df['position'] == pos]
        if len(pos_variants) == 0:
            errors.append(f"No variants at position {pos}")
            continue
        ref_in_df = pos_variants['ref_aa'].iloc[0]
        ref_in_seq = sequence[pos - 1]
        if ref_in_df != ref_in_seq:
            errors.append(f"Position {pos}: ref_aa mismatch ({ref_in_df} vs {ref_in_seq})")
    # Check no self-substitutions
    self_subs = df[df['ref_aa'] == df['alt_aa']]
    if len(self_subs) > 0:
        errors.append(f"Found {len(self_subs)} self-substitutions")
    return errors


def main():
    print("=" * 60)
    print("Paper 7 — Step 2: Generate Saturation Variants")
    print("=" * 60)

    # Read protein sequence
    sequence = read_protein_sequence(FASTA_PATH)
    assert len(sequence) == 360, f"Expected 360 aa, got {len(sequence)}"

    # Load known variants
    known_variants = load_known_variants(KNOWN_VARIANTS_PATH)

    # Generate all substitutions
    print(f"\nGenerating all possible single amino acid substitutions...")
    variants = generate_saturation_variants(sequence, known_variants)
    df = pd.DataFrame(variants)
    print(f"  Generated {len(df)} variants")
    print(f"  Known variants matched: {df['is_known'].sum()}")

    # Validate
    print("\nValidating output...")
    errors = validate_output(df, sequence)
    if errors:
        for e in errors:
            print(f"  ERROR: {e}")
        sys.exit(1)
    else:
        print("  All validation checks passed!")

    # Summary statistics
    print(f"\nSummary:")
    print(f"  Total variants: {len(df)}")
    print(f"  Positions covered: {df['position'].nunique()}")
    print(f"  Known variants: {df['is_known'].sum()}")
    if df['is_known'].sum() > 0:
        known_sources = df[df['is_known']]['known_source'].value_counts()
        print(f"  Known by source:")
        for source, count in known_sources.items():
            print(f"    {source}: {count}")

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
