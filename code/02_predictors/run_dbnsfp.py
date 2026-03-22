#!/usr/bin/env python3
"""
Paper 7 — dbNSFP extraction: 8+ predictors from a single download.

Downloads dbNSFP4 chrX file and extracts WDR45 region scores for:
- REVEL
- MetaRNN
- SIFT (sift4g)
- MPC
- GERP++
- PhyloP (100way vertebrate)
- phastCons (100way vertebrate)
- PrimateAI
- PolyPhen-2 (HumDiv)
- FATHMM
- VEST4
- ClinPred

Source: https://sites.google.com/site/jpopgen/dbNSFP
"""

import os
import gzip
import json
from pathlib import Path
import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parents[2]
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
COORD_MAP_PATH = PROJECT_DIR / "data/processed/variant_coordinate_mapping.csv"
OUTPUT_DIR = PROJECT_DIR / "data/processed/predictor_scores"
CACHE_DIR = PROJECT_DIR / "data/external/dbnsfp"

# dbNSFP download URL (chrX-specific file)
# Note: The actual URL may need updating for the latest version
DBNSFP_VERSION = "4.9a"

# Columns we want to extract from dbNSFP
SCORE_COLUMNS = {
    'REVEL_score': 'revel_score',
    'MetaRNN_score': 'metarnn_score',
    'MetaRNN_pred': 'metarnn_prediction',
    'SIFT4G_score': 'sift_score',
    'SIFT4G_pred': 'sift_prediction',
    'MPC_score': 'mpc_score',
    'GERP++_RS': 'gerp_score',
    'phyloP100way_vertebrate': 'phylop_score',
    'phastCons100way_vertebrate': 'phastcons_score',
    'PrimateAI_score': 'primateai_score',
    'PrimateAI_pred': 'primateai_prediction',
    'Polyphen2_HDIV_score': 'pph2_score',
    'Polyphen2_HDIV_pred': 'pph2_prediction',
    'FATHMM_score': 'fathmm_score',
    'FATHMM_pred': 'fathmm_prediction',
    'VEST4_score': 'vest4_score',
    'ClinPred_score': 'clinpred_score',
    'ClinPred_pred': 'clinpred_prediction',
    # Identifiers for matching
    'aaref': '_aaref',
    'aaalt': '_aaalt',
    'aapos': '_aapos',
    'genename': '_genename',
    'Ensembl_transcriptid': '_transcript',
    '#chr': '_chr',
    'pos(1-based)': '_pos',
    'ref': '_ref',
    'alt': '_alt',
}


def download_dbnsfp_chrx():
    """Download dbNSFP chrX variant file.

    The full dbNSFP is ~35GB. We download only the chrX file (~2GB).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Check for existing extracted data
    wdr45_cache = CACHE_DIR / "wdr45_dbnsfp.tsv.gz"
    if wdr45_cache.exists():
        print(f"  Using cached WDR45 dbNSFP data")
        return wdr45_cache

    # Try to download chrX file from various mirrors
    # dbNSFP4.9a is available from the author's site
    chrx_gz = CACHE_DIR / f"dbNSFP{DBNSFP_VERSION}_variant.chrX.gz"

    if not chrx_gz.exists():
        print(f"  dbNSFP chrX file not found locally.")
        print(f"  Attempting to query dbNSFP via the myvariant.info API instead...")
        return None

    return chrx_gz


def query_myvariant_api(variants_df):
    """Use myvariant.info API to get dbNSFP scores for WDR45 variants.

    myvariant.info aggregates dbNSFP and other databases via REST API.
    This avoids downloading the full dbNSFP file.
    """
    print("  Using myvariant.info API for dbNSFP scores...")

    # Load coordinate mapping to get genomic positions
    if COORD_MAP_PATH.exists():
        coord_df = pd.read_csv(COORD_MAP_PATH)
        print(f"  Loaded {len(coord_df)} coordinate mappings")
    else:
        print(f"  WARNING: No coordinate mapping found. Need VCF coordinates.")
        return None

    # Build variant IDs for myvariant.info (format: chrX:g.49078095T>C)
    results = {}
    batch_size = 100
    total_batches = (len(coord_df) + batch_size - 1) // batch_size

    for batch_idx in range(0, len(coord_df), batch_size):
        batch = coord_df.iloc[batch_idx:batch_idx + batch_size]

        # Build HGVS-style variant IDs
        variant_ids = []
        variant_keys = []
        for _, row in batch.iterrows():
            vid = f"chrX:g.{int(row['pos'])}{row['ref']}>{row['alt']}"
            variant_ids.append(vid)
            variant_keys.append((int(row['protein_position']), row['ref_aa'], row['alt_aa']))

        # Query myvariant.info with hg38 assembly
        try:
            resp = requests.post(
                "https://myvariant.info/v1/variant",
                json={
                    "ids": variant_ids,
                    "fields": "dbnsfp",
                    "assembly": "hg38",
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()

            for i, entry in enumerate(data):
                if isinstance(entry, dict) and 'dbnsfp' in entry:
                    dbnsfp = entry['dbnsfp']
                    key = variant_keys[i]

                    scores = {}
                    # Extract scores from nested dbNSFP structure
                    # Many fields are lists (one per transcript) — take first value
                    scores['revel_score'] = _extract_first_numeric(dbnsfp.get('revel', {}).get('score'))
                    scores['metarnn_score'] = _extract_first_numeric(dbnsfp.get('metarnn', {}).get('score') if isinstance(dbnsfp.get('metarnn'), dict) else dbnsfp.get('metarnn'))
                    scores['metarnn_prediction'] = _extract_first_str(dbnsfp.get('metarnn', {}).get('pred') if isinstance(dbnsfp.get('metarnn'), dict) else None)
                    scores['sift_score'] = _extract_first_numeric(dbnsfp.get('sift4g', {}).get('score') if isinstance(dbnsfp.get('sift4g'), dict) else None)
                    scores['sift_prediction'] = _extract_first_str(dbnsfp.get('sift4g', {}).get('pred') if isinstance(dbnsfp.get('sift4g'), dict) else None)
                    scores['mpc_score'] = _extract_first_numeric(dbnsfp.get('mpc', {}).get('score') if isinstance(dbnsfp.get('mpc'), dict) else dbnsfp.get('mpc'))
                    gerp = dbnsfp.get('gerp++', {})
                    scores['gerp_score'] = float(gerp.get('rs', 0)) if isinstance(gerp, dict) and gerp.get('rs') is not None else None
                    phylop = dbnsfp.get('phylop', {})
                    if isinstance(phylop, dict):
                        p100 = phylop.get('100way_vertebrate', {})
                        scores['phylop_score'] = float(p100.get('score')) if isinstance(p100, dict) and p100.get('score') is not None else _extract_first_numeric(p100)
                    else:
                        scores['phylop_score'] = None
                    phastcons = dbnsfp.get('phastcons', {})
                    if isinstance(phastcons, dict):
                        pc100 = phastcons.get('100way_vertebrate', {})
                        scores['phastcons_score'] = float(pc100.get('score')) if isinstance(pc100, dict) and pc100.get('score') is not None else _extract_first_numeric(pc100)
                    else:
                        scores['phastcons_score'] = None
                    scores['primateai_score'] = _extract_first_numeric(dbnsfp.get('primateai', {}).get('score') if isinstance(dbnsfp.get('primateai'), dict) else None)
                    scores['primateai_prediction'] = _extract_first_str(dbnsfp.get('primateai', {}).get('pred') if isinstance(dbnsfp.get('primateai'), dict) else None)
                    pph2 = dbnsfp.get('polyphen2', {}).get('hdiv', {}) if isinstance(dbnsfp.get('polyphen2'), dict) else {}
                    scores['pph2_score'] = _extract_first_numeric(pph2.get('score') if isinstance(pph2, dict) else None)
                    scores['pph2_prediction'] = _extract_first_str(pph2.get('pred') if isinstance(pph2, dict) else None)
                    scores['fathmm_score'] = _extract_first_numeric(dbnsfp.get('fathmm', {}).get('score') if isinstance(dbnsfp.get('fathmm'), dict) else None)
                    scores['fathmm_prediction'] = _extract_first_str(dbnsfp.get('fathmm', {}).get('pred') if isinstance(dbnsfp.get('fathmm'), dict) else None)
                    scores['vest4_score'] = _extract_first_numeric(dbnsfp.get('vest4', {}).get('score') if isinstance(dbnsfp.get('vest4'), dict) else None)
                    scores['clinpred_score'] = _extract_first_numeric(dbnsfp.get('clinpred', {}).get('score') if isinstance(dbnsfp.get('clinpred'), dict) else None)
                    scores['clinpred_prediction'] = _extract_first_str(dbnsfp.get('clinpred', {}).get('pred') if isinstance(dbnsfp.get('clinpred'), dict) else None)
                    # Also extract CADD and PROVEAN from dbNSFP
                    cadd = dbnsfp.get('cadd', {})
                    scores['cadd_raw'] = float(cadd.get('raw_score')) if isinstance(cadd, dict) and cadd.get('raw_score') is not None else None
                    scores['cadd_phred'] = float(cadd.get('phred')) if isinstance(cadd, dict) and cadd.get('phred') is not None else None
                    provean = dbnsfp.get('provean', {})
                    scores['provean_score'] = _extract_first_numeric(provean.get('score') if isinstance(provean, dict) else None)
                    scores['provean_prediction'] = _extract_first_str(provean.get('pred') if isinstance(provean, dict) else None)

                    results[key] = scores

            batch_num = batch_idx // batch_size + 1
            if batch_num % 5 == 0 or batch_num == total_batches:
                print(f"    Batch {batch_num}/{total_batches}: {len(results)} variants scored")

        except Exception as e:
            print(f"    Batch error: {e}")

        import time
        time.sleep(0.2)  # Rate limit

    return results


def _extract_first_numeric(val):
    """Extract first numeric value from a scalar, list, or nested structure."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        for item in val:
            if item is not None:
                try:
                    return float(item)
                except (ValueError, TypeError):
                    continue
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _extract_first_str(val):
    """Extract first string value from a scalar or list."""
    if val is None:
        return ''
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        for item in val:
            if item is not None and str(item).strip():
                return str(item)
    return str(val)


def build_output(results, variants_df):
    """Build output DataFrames for each predictor."""
    score_cols = [
        'revel_score', 'metarnn_score', 'metarnn_prediction',
        'sift_score', 'sift_prediction', 'mpc_score',
        'gerp_score', 'phylop_score', 'phastcons_score',
        'primateai_score', 'primateai_prediction',
        'pph2_score', 'pph2_prediction',
        'fathmm_score', 'fathmm_prediction',
        'vest4_score', 'clinpred_score', 'clinpred_prediction',
        'cadd_raw', 'cadd_phred',
        'provean_score', 'provean_prediction',
    ]

    rows = []
    for _, var in variants_df.iterrows():
        key = (int(var['position']), var['ref_aa'], var['alt_aa'])
        scores = results.get(key, {})
        row = {
            'position': int(var['position']),
            'ref_aa': var['ref_aa'],
            'alt_aa': var['alt_aa'],
        }
        for col in score_cols:
            row[col] = scores.get(col, None)
        rows.append(row)

    return pd.DataFrame(rows)


def save_individual_predictors(combined_df):
    """Save individual predictor CSV files."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    predictor_configs = {
        'revel': ['revel_score'],
        'metarnn': ['metarnn_score', 'metarnn_prediction'],
        'sift': ['sift_score', 'sift_prediction'],
        'mpc': ['mpc_score'],
        'gerp': ['gerp_score'],
        'phylop': ['phylop_score'],
        'phastcons': ['phastcons_score'],
        'primateai': ['primateai_score', 'primateai_prediction'],
        'polyphen2': ['pph2_score', 'pph2_prediction'],
        'fathmm': ['fathmm_score', 'fathmm_prediction'],
        'vest4': ['vest4_score'],
        'clinpred': ['clinpred_score', 'clinpred_prediction'],
        'cadd': ['cadd_raw', 'cadd_phred'],
        'provean': ['provean_score', 'provean_prediction'],
    }

    for name, cols in predictor_configs.items():
        existing_cols = [c for c in cols if c in combined_df.columns]
        if existing_cols:
            df = combined_df[['position', 'ref_aa', 'alt_aa'] + existing_cols].copy()
            # Check coverage
            score_col = [c for c in existing_cols if 'score' in c]
            if score_col:
                coverage = df[score_col[0]].notna().sum()
                print(f"  {name}: {coverage}/{len(df)} variants scored ({coverage/len(df)*100:.1f}%)")
            path = OUTPUT_DIR / f"{name}.csv"
            df.to_csv(path, index=False)


def main():
    print("=" * 60)
    print("Paper 7 — dbNSFP Extraction (8+ predictors)")
    print("=" * 60)

    variants_df = pd.read_csv(VARIANTS_PATH)
    print(f"Loaded {len(variants_df)} saturation variants")

    # Try local dbNSFP file first
    dbnsfp_path = download_dbnsfp_chrx()

    if dbnsfp_path is None:
        # Use myvariant.info API
        results = query_myvariant_api(variants_df)

        if results is None or len(results) == 0:
            print("ERROR: Could not obtain dbNSFP scores")
            return

        print(f"\nTotal variants with scores: {len(results)}")
    else:
        # Parse local dbNSFP file (not implemented in this path)
        print("Local dbNSFP parsing not yet implemented")
        return

    # Build combined output
    combined_df = build_output(results, variants_df)

    # Save combined
    combined_path = OUTPUT_DIR / "dbnsfp_combined.csv"
    combined_df.to_csv(combined_path, index=False)
    print(f"\nSaved combined scores to {combined_path}")

    # Save individual predictor files
    print(f"\nPer-predictor coverage:")
    save_individual_predictors(combined_df)

    print(f"\nDone! Scores saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
