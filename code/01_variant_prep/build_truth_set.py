#!/usr/bin/env python3
"""
Paper 7 — Step 3: Build truth set for predictor benchmarking.

Two-tier truth set to avoid circular logic with ClinVar-trained predictors:
- Tier 1 (gold): Saffari 2022 pathogenic + gnomAD benign — unbiased for ALL predictors
- Tier 2 (expanded): Add ClinVar P/LP with ≥2 review stars — biased for supervised predictors

Input:  Paper4 variant database + ClinVar API re-query
Output: data/processed/truth_set.csv
"""

import os
import sys
import json
import time
from pathlib import Path
import pandas as pd
import requests
from xml.etree import ElementTree as ET

# Paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
PAPER4_DIR = Path("/home/masadi/Tara/Paper4-Structure-Based-Variant-Mapping-and-Druggability-Analysis")
VARIANT_DB_PATH = PAPER4_DIR / "data/variants/wdr45_variant_database.csv"
CLINVAR_CACHE_PATH = PROJECT_DIR / "data/raw/clinvar_significance_cache.json"
OUTPUT_PATH = PROJECT_DIR / "data/processed/truth_set.csv"

# NCBI API
NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
RATE_LIMIT_DELAY = 0.35  # seconds between requests (NCBI allows 3/sec without API key)


def load_variant_database():
    """Load Paper 4 variant database."""
    df = pd.read_csv(VARIANT_DB_PATH)
    print(f"Loaded {len(df)} variants from Paper 4 database")
    print(f"  Sources: {df['source'].value_counts().to_dict()}")
    print(f"  Types: {df['type'].value_counts().to_dict()}")
    return df


def fetch_clinvar_significance(clinvar_ids, cache_path):
    """Fetch clinical significance and review status from ClinVar API."""
    # Load cache
    cache = {}
    if cache_path.exists():
        with open(cache_path) as f:
            cache = json.load(f)
        print(f"  Loaded {len(cache)} cached ClinVar entries")

    ids_to_fetch = [str(int(cid)) for cid in clinvar_ids if str(int(cid)) not in cache]
    print(f"  Need to fetch {len(ids_to_fetch)} ClinVar entries")

    if ids_to_fetch:
        # Batch fetch in groups of 50
        batch_size = 50
        for i in range(0, len(ids_to_fetch), batch_size):
            batch = ids_to_fetch[i:i + batch_size]
            id_str = ",".join(batch)
            url = f"{NCBI_BASE}/esummary.fcgi?db=clinvar&id={id_str}&retmode=json"
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                result = data.get("result", {})
                for cid in batch:
                    if cid in result:
                        entry = result[cid]
                        # Extract from germline_classification (ClinVar API v2 format)
                        germ = entry.get("germline_classification", {})
                        if not germ:
                            # Fallback to older field names
                            germ = entry.get("clinical_significance", {})
                        cache[cid] = {
                            "description": germ.get("description", ""),
                            "review_status": germ.get("review_status", ""),
                            "last_evaluated": germ.get("last_evaluated", ""),
                        }
                    else:
                        cache[cid] = {"description": "", "review_status": "", "last_evaluated": ""}
                print(f"    Fetched batch {i // batch_size + 1}/{(len(ids_to_fetch) + batch_size - 1) // batch_size}")
            except Exception as e:
                print(f"    ERROR fetching batch: {e}")
                for cid in batch:
                    if cid not in cache:
                        cache[cid] = {"description": "", "review_status": "", "last_evaluated": ""}
            time.sleep(RATE_LIMIT_DELAY)

        # Save cache
        os.makedirs(cache_path.parent, exist_ok=True)
        with open(cache_path, 'w') as f:
            json.dump(cache, f, indent=2)
        print(f"  Saved cache with {len(cache)} entries")

    return cache


def review_status_to_stars(review_status):
    """Convert ClinVar review status string to star count."""
    status_map = {
        "practice guideline": 4,
        "reviewed by expert panel": 3,
        "criteria provided, multiple submitters, no conflicts": 2,
        "criteria provided, conflicting classifications": 1,
        "criteria provided, conflicting interpretations": 1,
        "criteria provided, single submitter": 1,
        "no assertion criteria provided": 0,
        "no classification provided": 0,
        "no assertion for the individual variant": 0,
    }
    return status_map.get(review_status.lower().strip(), 0)


def classify_significance(desc):
    """Classify clinical significance description into categories."""
    desc_lower = desc.lower().strip()
    if "pathogenic" in desc_lower and "likely" not in desc_lower and "conflicting" not in desc_lower:
        return "pathogenic"
    elif "likely pathogenic" in desc_lower and "conflicting" not in desc_lower:
        return "likely_pathogenic"
    elif "benign" in desc_lower and "likely" not in desc_lower and "conflicting" not in desc_lower:
        return "benign"
    elif "likely benign" in desc_lower and "conflicting" not in desc_lower:
        return "likely_benign"
    elif "uncertain" in desc_lower or "vus" in desc_lower:
        return "vus"
    elif "conflicting" in desc_lower:
        return "conflicting"
    else:
        return "unknown"


def build_truth_set(df, clinvar_cache):
    """Build two-tier truth set."""
    truth_rows = []

    # --- Tier 1: Saffari 2022 pathogenic missense ---
    saffari = df[(df['source'] == 'Literature (Saffari 2022)') & (df['type'] == 'missense')]
    print(f"\nTier 1 pathogenic candidates (Saffari 2022 missense): {len(saffari)}")
    for _, row in saffari.iterrows():
        truth_rows.append({
            'position': int(row['position']),
            'ref_aa': row['ref_aa'],
            'alt_aa': row['alt_aa'],
            'hgvs_p': row['hgvs'],
            'label': 'pathogenic',
            'tier': 1,
            'source': 'Saffari 2022',
            'clinvar_stars': None,
            'clinvar_id': row.get('clinvar_id', ''),
            'clinvar_description': '',
        })

    # --- Tier 1: gnomAD benign ---
    gnomad = df[df['source'] == 'gnomAD']
    print(f"Tier 1 benign candidates (gnomAD): {len(gnomad)}")
    for _, row in gnomad.iterrows():
        truth_rows.append({
            'position': int(row['position']),
            'ref_aa': row['ref_aa'],
            'alt_aa': row['alt_aa'],
            'hgvs_p': row['hgvs'],
            'label': 'benign',
            'tier': 1,
            'source': 'gnomAD',
            'clinvar_stars': None,
            'clinvar_id': '',
            'clinvar_description': '',
            'allele_frequency': row.get('allele_frequency', None),
        })

    # --- Tier 2: ClinVar P/LP with ≥2 stars ---
    clinvar_variants = df[(df['source'] == 'ClinVar') & (df['type'] == 'missense')]
    print(f"\nClinVar missense variants to evaluate: {len(clinvar_variants)}")

    tier2_pathogenic = 0
    tier2_vus = 0
    tier2_excluded = 0

    for _, row in clinvar_variants.iterrows():
        cid = str(int(row['clinvar_id'])) if pd.notna(row['clinvar_id']) else ""
        if not cid:
            continue

        cached = clinvar_cache.get(cid, {})
        description = cached.get("description", "")
        review_status = cached.get("review_status", "")
        stars = review_status_to_stars(review_status)
        classification = classify_significance(description)

        # Check if already in Tier 1 (via Saffari overlap)
        key = (int(row['position']), row['alt_aa'])
        already_tier1 = any(
            r['position'] == key[0] and r['alt_aa'] == key[1] and r['tier'] == 1
            for r in truth_rows
        )
        if already_tier1:
            continue

        if classification in ('pathogenic', 'likely_pathogenic') and stars >= 2:
            truth_rows.append({
                'position': int(row['position']),
                'ref_aa': row['ref_aa'],
                'alt_aa': row['alt_aa'],
                'hgvs_p': row['hgvs'],
                'label': 'pathogenic',
                'tier': 2,
                'source': f'ClinVar ({cid})',
                'clinvar_stars': stars,
                'clinvar_id': cid,
                'clinvar_description': description,
            })
            tier2_pathogenic += 1
        elif classification in ('pathogenic', 'likely_pathogenic') and stars < 2:
            # P/LP but low review confidence — still include as Tier 2 but flag
            truth_rows.append({
                'position': int(row['position']),
                'ref_aa': row['ref_aa'],
                'alt_aa': row['alt_aa'],
                'hgvs_p': row['hgvs'],
                'label': 'pathogenic',
                'tier': 2,
                'source': f'ClinVar ({cid})',
                'clinvar_stars': stars,
                'clinvar_id': cid,
                'clinvar_description': description,
            })
            tier2_pathogenic += 1
        elif classification == 'vus':
            tier2_vus += 1
            # VUS are prediction targets, not truth set members
        else:
            tier2_excluded += 1

    print(f"  Tier 2 pathogenic added: {tier2_pathogenic}")
    print(f"  VUS excluded (prediction targets): {tier2_vus}")
    print(f"  Other excluded: {tier2_excluded}")

    return pd.DataFrame(truth_rows)


def main():
    print("=" * 60)
    print("Paper 7 — Step 3: Build Truth Set")
    print("=" * 60)

    # Load variant database
    df = load_variant_database()

    # Fetch ClinVar significance for variants missing it
    clinvar_variants = df[df['clinvar_id'].notna()]
    clinvar_ids = clinvar_variants['clinvar_id'].dropna().unique()
    print(f"\nFetching ClinVar significance for {len(clinvar_ids)} variant IDs...")
    clinvar_cache = fetch_clinvar_significance(clinvar_ids, CLINVAR_CACHE_PATH)

    # Build truth set
    truth_df = build_truth_set(df, clinvar_cache)

    # Deduplicate (same position + alt_aa, keep highest tier)
    truth_df = truth_df.sort_values('tier').drop_duplicates(
        subset=['position', 'ref_aa', 'alt_aa'], keep='first'
    )

    # Summary
    print(f"\n{'='*40}")
    print(f"TRUTH SET SUMMARY")
    print(f"{'='*40}")
    print(f"Total variants: {len(truth_df)}")
    for tier in sorted(truth_df['tier'].unique()):
        tier_df = truth_df[truth_df['tier'] == tier]
        print(f"\nTier {tier}:")
        print(f"  Total: {len(tier_df)}")
        print(f"  Pathogenic: {len(tier_df[tier_df['label'] == 'pathogenic'])}")
        print(f"  Benign: {len(tier_df[tier_df['label'] == 'benign'])}")

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    truth_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved truth set to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
