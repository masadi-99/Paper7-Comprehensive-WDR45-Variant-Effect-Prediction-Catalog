#!/usr/bin/env python3
"""
Paper 7 — AlphaMissense predictor.

Downloads pre-computed AlphaMissense scores and extracts WDR45 (Q9Y484) variants.
Source: https://storage.googleapis.com/dm_alphamissense/

AlphaMissense covers all possible single amino acid substitutions for
human proteins — should provide complete coverage of our 6,840 variants.
"""

import os
import gzip
import csv
from pathlib import Path
import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parents[2]
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
CACHE_DIR = PROJECT_DIR / "data/external/alphamissense"
OUTPUT_PATH = PROJECT_DIR / "data/processed/predictor_scores/alphamissense.csv"

# AlphaMissense pre-computed scores by protein
# The per-gene file contains all possible substitutions for each UniProt protein
AM_URL = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz"
AM_UNIPROT_URL = "https://zenodo.org/records/8208688/files/AlphaMissense_aa_substitutions.tsv.gz"

UNIPROT_ID = "Q9Y484"


def download_and_extract_wdr45():
    """Download AlphaMissense scores and extract WDR45 entries."""
    wdr45_cache = CACHE_DIR / "wdr45_alphamissense.tsv"

    if wdr45_cache.exists():
        print(f"  Using cached WDR45 AlphaMissense scores")
        return pd.read_csv(wdr45_cache, sep='\t')

    os.makedirs(CACHE_DIR, exist_ok=True)

    # Try the direct Google Storage URL first
    gz_path = CACHE_DIR / "AlphaMissense_aa_substitutions.tsv.gz"

    if not gz_path.exists():
        print(f"  Downloading AlphaMissense pre-computed scores...")
        print(f"  URL: {AM_URL}")
        print(f"  This is a large file (~3.5 GB), may take a while...")

        try:
            resp = requests.get(AM_URL, stream=True, timeout=30)
            resp.raise_for_status()
            total = int(resp.headers.get('content-length', 0))

            downloaded = 0
            with open(gz_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total and downloaded % (100 * 1024 * 1024) == 0:
                        pct = downloaded / total * 100
                        print(f"    {downloaded / 1024 / 1024:.0f} MB / {total / 1024 / 1024:.0f} MB ({pct:.1f}%)")
        except Exception as e:
            print(f"  Google Storage failed: {e}")
            print(f"  Trying Zenodo mirror...")
            try:
                resp = requests.get(AM_UNIPROT_URL, stream=True, timeout=30)
                resp.raise_for_status()
                with open(gz_path, 'wb') as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
            except Exception as e2:
                print(f"  Zenodo also failed: {e2}")
                print(f"  Will try alternative approach...")
                return None

    # Extract WDR45 entries from the gzipped file
    print(f"  Extracting WDR45 ({UNIPROT_ID}) entries from AlphaMissense...")
    wdr45_rows = []
    header = None
    line_count = 0

    with gzip.open(gz_path, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            line_count += 1
            if header is None:
                header = line.strip().split('\t')
                continue

            # The file format: protein_variant, am_pathogenicity, am_class
            # protein_variant is like "Q9Y484_M1V"
            if line.startswith(f"{UNIPROT_ID}_"):
                parts = line.strip().split('\t')
                wdr45_rows.append(parts)

            if line_count % 50000000 == 0:
                print(f"    Processed {line_count / 1000000:.0f}M lines, found {len(wdr45_rows)} WDR45 variants")

    if not wdr45_rows:
        print(f"  WARNING: No WDR45 entries found in AlphaMissense file")
        return None

    df = pd.DataFrame(wdr45_rows, columns=header)
    df.to_csv(wdr45_cache, sep='\t', index=False)
    print(f"  Extracted {len(df)} WDR45 entries, cached to {wdr45_cache}")
    return df


def try_hg38_file():
    """Alternative: use the hg38 genomic coordinates file."""
    # The hg38 file has columns: CHROM, POS, REF, ALT, genome, uniprot_id,
    # transcript_id, protein_variant, am_pathogenicity, am_class
    hg38_url = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz"
    gz_path = CACHE_DIR / "AlphaMissense_hg38.tsv.gz"
    wdr45_cache = CACHE_DIR / "wdr45_alphamissense_hg38.tsv"

    if wdr45_cache.exists():
        print(f"  Using cached hg38 WDR45 AlphaMissense scores")
        return pd.read_csv(wdr45_cache, sep='\t')

    os.makedirs(CACHE_DIR, exist_ok=True)

    if not gz_path.exists():
        print(f"  Downloading AlphaMissense hg38 file...")
        try:
            resp = requests.get(hg38_url, stream=True, timeout=30)
            resp.raise_for_status()
            with open(gz_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
            print(f"  Downloaded {gz_path.stat().st_size / 1024 / 1024:.0f} MB")
        except Exception as e:
            print(f"  Failed: {e}")
            return None

    # Extract WDR45 entries (chrX, in the WDR45 region)
    print(f"  Extracting chrX WDR45 region...")
    wdr45_rows = []
    header = None

    with gzip.open(gz_path, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            if header is None:
                header = line.strip().split('\t')
                continue
            parts = line.strip().split('\t')
            if len(parts) >= 6 and parts[5] == UNIPROT_ID:
                wdr45_rows.append(parts)

    if wdr45_rows:
        df = pd.DataFrame(wdr45_rows, columns=header)
        df.to_csv(wdr45_cache, sep='\t', index=False)
        print(f"  Extracted {len(df)} entries")
        return df
    return None


def parse_alphamissense(am_df, variants_df):
    """Parse AlphaMissense output and match to our saturation variants."""
    results = []

    # Build lookup from AM data
    am_lookup = {}
    for _, row in am_df.iterrows():
        # Parse protein_variant: e.g., "Q9Y484_M1V" or just "M1V"
        pv = str(row.get('protein_variant', ''))
        if '_' in pv:
            pv = pv.split('_', 1)[1]

        if len(pv) >= 3:
            ref_aa = pv[0]
            alt_aa = pv[-1]
            try:
                position = int(pv[1:-1])
            except ValueError:
                continue
            am_lookup[(position, ref_aa, alt_aa)] = {
                'am_pathogenicity': float(row.get('am_pathogenicity', 0)),
                'am_class': row.get('am_class', ''),
            }

    # Match to our variants
    matched = 0
    for _, var in variants_df.iterrows():
        key = (int(var['position']), var['ref_aa'], var['alt_aa'])
        am = am_lookup.get(key, {})
        results.append({
            'position': int(var['position']),
            'ref_aa': var['ref_aa'],
            'alt_aa': var['alt_aa'],
            'am_pathogenicity': am.get('am_pathogenicity', None),
            'am_class': am.get('am_class', ''),
        })
        if am:
            matched += 1

    print(f"  Matched {matched}/{len(variants_df)} variants")
    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("Paper 7 — AlphaMissense Predictor")
    print("=" * 60)

    variants_df = pd.read_csv(VARIANTS_PATH)
    print(f"Loaded {len(variants_df)} saturation variants")

    # Try the protein substitutions file first (most complete)
    print(f"\n--- Attempting protein substitutions file ---")
    am_df = download_and_extract_wdr45()

    if am_df is None or len(am_df) == 0:
        print(f"\n--- Trying hg38 genomic file ---")
        am_df = try_hg38_file()

    if am_df is None or len(am_df) == 0:
        print("ERROR: Could not obtain AlphaMissense scores for WDR45")
        print("Manual download may be required from:")
        print("  https://storage.googleapis.com/dm_alphamissense/")
        return

    print(f"\nAlphaMissense data: {len(am_df)} entries")
    print(f"Columns: {list(am_df.columns)}")

    # Parse and match
    result_df = parse_alphamissense(am_df, variants_df)

    # Summary
    coverage = result_df['am_pathogenicity'].notna().sum()
    print(f"\nCoverage: {coverage}/{len(result_df)} ({coverage/len(result_df)*100:.1f}%)")

    if coverage > 0:
        scored = result_df[result_df['am_pathogenicity'].notna()]
        print(f"Score distribution:")
        print(f"  Mean: {scored['am_pathogenicity'].mean():.3f}")
        print(f"  Median: {scored['am_pathogenicity'].median():.3f}")
        print(f"  Min: {scored['am_pathogenicity'].min():.3f}")
        print(f"  Max: {scored['am_pathogenicity'].max():.3f}")
        if 'am_class' in result_df.columns:
            print(f"Class distribution:")
            print(f"  {scored['am_class'].value_counts().to_dict()}")

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
