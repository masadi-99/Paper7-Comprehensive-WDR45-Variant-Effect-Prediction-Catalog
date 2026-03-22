#!/usr/bin/env python3
"""
Paper 7 — EVE (Evolutionary model of Variant Effect) predictor.

Checks if WDR45 (Q9Y484) has a pre-computed EVE model and downloads scores.
EVE covers ~3,200 human proteins. WDR45 may or may not be included.

Source: https://evemodel.org/
"""

import os
import re
from pathlib import Path
import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parents[2]
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
CACHE_DIR = PROJECT_DIR / "data/external/eve"
OUTPUT_PATH = PROJECT_DIR / "data/processed/predictor_scores/eve.csv"

UNIPROT_ID = "Q9Y484"
GENE_NAME = "WDR45"


def check_eve_availability():
    """Check if WDR45 has a pre-computed EVE model."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Try the EVE API
    print("Checking EVE model availability for WDR45...")

    # Method 1: Direct protein lookup
    url = f"https://evemodel.org/api/proteins/{UNIPROT_ID}/"
    try:
        resp = requests.get(url, timeout=30, allow_redirects=True)
        if resp.status_code == 200:
            print(f"  EVE model found for {UNIPROT_ID}")
            return resp.json()
        else:
            print(f"  API returned status {resp.status_code}")
    except Exception as e:
        print(f"  API request failed: {e}")

    # Method 2: Try the bulk download index
    # EVE scores are available at https://evemodel.org/download/protein
    url2 = f"https://evemodel.org/api/proteins/?search={GENE_NAME}"
    try:
        resp2 = requests.get(url2, timeout=30)
        if resp2.status_code == 200:
            data = resp2.json()
            results = data.get('results', data) if isinstance(data, dict) else data
            if results:
                print(f"  Found {len(results)} results for {GENE_NAME}")
                for r in results[:3]:
                    print(f"    {r}")
                return results
    except Exception as e:
        print(f"  Search failed: {e}")

    # Method 3: Try downloading from the bulk release
    # The EVE scores CSV files are named by UniProt ID
    bulk_url = f"https://evemodel.org/api/proteins/{UNIPROT_ID}/scores/"
    try:
        resp3 = requests.get(bulk_url, timeout=30)
        if resp3.status_code == 200:
            print(f"  Found EVE scores via scores endpoint")
            return resp3.json()
    except Exception as e:
        print(f"  Scores endpoint failed: {e}")

    return None


def download_eve_scores():
    """Attempt to download EVE variant scores for WDR45."""
    cache_path = CACHE_DIR / f"{UNIPROT_ID}_eve_scores.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    # Try direct CSV download
    urls_to_try = [
        f"https://evemodel.org/api/proteins/{UNIPROT_ID}/scores/download/",
        f"https://evemodel.org/download/protein/{UNIPROT_ID}",
    ]

    for url in urls_to_try:
        try:
            resp = requests.get(url, timeout=60, allow_redirects=True)
            if resp.status_code == 200 and len(resp.content) > 100:
                # Check if it's CSV data
                content = resp.text
                if ',' in content or '\t' in content:
                    with open(cache_path, 'w') as f:
                        f.write(content)
                    print(f"  Downloaded EVE scores from {url}")
                    return pd.read_csv(cache_path)
        except Exception as e:
            print(f"  Download from {url} failed: {e}")

    return None


def parse_eve_scores(eve_df, variants_df):
    """Parse EVE scores and match to saturation variants."""
    # EVE output columns typically: protein, position, wt, mt, EVE_scores_ASM, EVE_classes_75_pct
    # Column names may vary
    print(f"  EVE columns: {list(eve_df.columns)}")
    print(f"  EVE rows: {len(eve_df)}")

    # Try to identify the right columns
    score_col = None
    class_col = None
    pos_col = None
    wt_col = None
    mt_col = None

    for col in eve_df.columns:
        col_lower = col.lower()
        if 'score' in col_lower and 'eve' in col_lower:
            score_col = col
        elif 'class' in col_lower and 'eve' in col_lower:
            class_col = col
        elif col_lower in ('position', 'pos'):
            pos_col = col
        elif col_lower in ('wt', 'wt_aa', 'ref_aa', 'wildtype'):
            wt_col = col
        elif col_lower in ('mt', 'mt_aa', 'alt_aa', 'mutant'):
            mt_col = col

    if not all([score_col, pos_col, wt_col, mt_col]):
        print(f"  WARNING: Could not identify EVE columns")
        return None

    eve_lookup = {}
    for _, row in eve_df.iterrows():
        key = (int(row[pos_col]), row[wt_col], row[mt_col])
        eve_lookup[key] = {
            'eve_score': float(row[score_col]),
            'eve_class': row.get(class_col, '') if class_col else '',
        }

    results = []
    matched = 0
    for _, var in variants_df.iterrows():
        key = (int(var['position']), var['ref_aa'], var['alt_aa'])
        eve = eve_lookup.get(key, {})
        results.append({
            'position': int(var['position']),
            'ref_aa': var['ref_aa'],
            'alt_aa': var['alt_aa'],
            'eve_score': eve.get('eve_score', None),
            'eve_class': eve.get('eve_class', ''),
        })
        if eve:
            matched += 1

    print(f"  Matched {matched}/{len(variants_df)} variants")
    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("Paper 7 — EVE Predictor")
    print("=" * 60)

    variants_df = pd.read_csv(VARIANTS_PATH)

    # Check availability
    info = check_eve_availability()

    if info is None:
        print("\nEVE model not available for WDR45")
        print("This is expected — EVE covers ~3,200 human proteins")
        print("Documenting gap and creating empty output")

        # Create empty output
        result_df = variants_df[['position', 'ref_aa', 'alt_aa']].copy()
        result_df['eve_score'] = None
        result_df['eve_class'] = ''
        os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
        result_df.to_csv(OUTPUT_PATH, index=False)
        print(f"Saved empty EVE output to {OUTPUT_PATH}")
        return

    # Try to download scores
    eve_df = download_eve_scores()
    if eve_df is not None:
        result_df = parse_eve_scores(eve_df, variants_df)
        if result_df is not None:
            os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
            result_df.to_csv(OUTPUT_PATH, index=False)
            coverage = result_df['eve_score'].notna().sum()
            print(f"\nCoverage: {coverage}/{len(result_df)}")
            print(f"Saved to {OUTPUT_PATH}")
            return

    print("\nCould not download EVE scores — documenting gap")
    result_df = variants_df[['position', 'ref_aa', 'alt_aa']].copy()
    result_df['eve_score'] = None
    result_df['eve_class'] = ''
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved empty EVE output to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
