#!/usr/bin/env python3
"""
Paper 7 — PolyPhen-2 predictor.

Submits variants to the PolyPhen-2 batch API and retrieves predictions.
API: http://genetics.bwh.harvard.edu/pph2/bgi.shtml

Input format: acc_id position aa1 aa2 (UniProt format)
"""

import os
import time
import re
from pathlib import Path
import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parents[2]
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
OUTPUT_PATH = PROJECT_DIR / "data/processed/predictor_scores/polyphen2.csv"
CACHE_DIR = PROJECT_DIR / "data/raw/polyphen2"

UNIPROT_ID = "Q9Y484"
PPH2_SUBMIT_URL = "http://genetics.bwh.harvard.edu/pph2/bgi.shtml"
PPH2_BATCH_URL = "http://genetics.bwh.harvard.edu/cgi-bin/ggi/ggi2.cgi"


def prepare_batch_input(variants_df):
    """Prepare PolyPhen-2 batch input."""
    lines = []
    for _, row in variants_df.iterrows():
        lines.append(f"{UNIPROT_ID}\t{row['position']}\t{row['ref_aa']}\t{row['alt_aa']}")
    return "\n".join(lines)


def submit_batch(batch_input):
    """Submit batch to PolyPhen-2 and get session ID."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Check for cached results
    result_cache = CACHE_DIR / "pph2_results.txt"
    if result_cache.exists():
        print("  Using cached PolyPhen-2 results")
        return None, result_cache

    print(f"  Submitting {batch_input.count(chr(10)) + 1} variants to PolyPhen-2...")

    try:
        resp = requests.post(
            PPH2_BATCH_URL,
            data={
                '_ggi_project': 'PPHWeb2',
                '_ggi_origin': 'query',
                '_ggi_target_pipeline': '1',  # HumDiv
                MODELNAME: 'HumDiv',
                UCSCDB: 'hg38',
                SNPFUNC: 'c',  # coding
                _ggi_batch: batch_input,
            },
            timeout=120,
        )
        resp.raise_for_status()

        # Parse the response to get the session ID
        text = resp.text
        # Look for session ID in the response
        sid_match = re.search(r'sid=([a-f0-9]+)', text)
        if sid_match:
            session_id = sid_match.group(1)
            print(f"  Session ID: {session_id}")
            return session_id, None
        else:
            print(f"  Could not find session ID in response")
            print(f"  Response preview: {text[:500]}")
            return None, None

    except Exception as e:
        print(f"  Submission failed: {e}")
        return None, None


def poll_results(session_id, max_wait=3600, poll_interval=30):
    """Poll PolyPhen-2 for batch results."""
    result_url = f"http://genetics.bwh.harvard.edu/ggi/pph2/{session_id}/1/pph2-short.txt"

    print(f"  Polling for results (max {max_wait}s)...")
    start = time.time()

    while time.time() - start < max_wait:
        try:
            resp = requests.get(result_url, timeout=30)
            if resp.status_code == 200 and len(resp.text) > 100:
                result_cache = CACHE_DIR / "pph2_results.txt"
                with open(result_cache, 'w') as f:
                    f.write(resp.text)
                print(f"  Results received after {time.time() - start:.0f}s")
                return result_cache
        except:
            pass
        time.sleep(poll_interval)

    print(f"  Timed out after {max_wait}s")
    return None


def parse_results(result_path, variants_df):
    """Parse PolyPhen-2 output and match to variants."""
    # PolyPhen-2 short output format:
    # #o_acc  o_pos  o_aa1  o_aa2  rsid  o_snp_id  ...  pph2_prob  pph2_FPR  pph2_TPR  pph2_FDR  pph2_class
    try:
        # Read the result file
        with open(result_path) as f:
            content = f.read()

        # Parse tab-separated results, skip comment lines
        lines = [l for l in content.strip().split('\n') if not l.startswith('#')]
        if not lines:
            print("  No results in output file")
            return None

        # Try to read as TSV
        from io import StringIO
        # Get header from comment line
        header_line = [l for l in content.strip().split('\n') if l.startswith('#o_acc')]
        if header_line:
            header = header_line[0].lstrip('#').strip().split('\t')
            result_df = pd.read_csv(StringIO('\n'.join(lines)), sep='\t',
                                     names=header, na_values=['?', 'NA', ''])
        else:
            result_df = pd.read_csv(StringIO('\n'.join(lines)), sep='\t')

        print(f"  Parsed {len(result_df)} results")
        print(f"  Columns: {list(result_df.columns)}")

        # Build lookup
        pph2_lookup = {}
        for _, row in result_df.iterrows():
            pos = int(row.get('o_pos', row.get('pos', 0)))
            aa1 = str(row.get('o_aa1', row.get('aa1', '')))
            aa2 = str(row.get('o_aa2', row.get('aa2', '')))
            score = row.get('pph2_prob', None)
            pred = row.get('pph2_class', row.get('prediction', ''))
            pph2_lookup[(pos, aa1, aa2)] = {
                'pph2_score': float(score) if pd.notna(score) else None,
                'pph2_prediction': str(pred),
            }

        # Match to variants
        results = []
        matched = 0
        for _, var in variants_df.iterrows():
            key = (int(var['position']), var['ref_aa'], var['alt_aa'])
            pph2 = pph2_lookup.get(key, {})
            results.append({
                'position': int(var['position']),
                'ref_aa': var['ref_aa'],
                'alt_aa': var['alt_aa'],
                'pph2_score': pph2.get('pph2_score', None),
                'pph2_prediction': pph2.get('pph2_prediction', ''),
            })
            if pph2:
                matched += 1

        print(f"  Matched {matched}/{len(variants_df)}")
        return pd.DataFrame(results)

    except Exception as e:
        print(f"  Error parsing results: {e}")
        return None


def main():
    print("=" * 60)
    print("Paper 7 — PolyPhen-2 Predictor")
    print("=" * 60)

    variants_df = pd.read_csv(VARIANTS_PATH)
    print(f"Loaded {len(variants_df)} variants")

    # Prepare batch input
    batch_input = prepare_batch_input(variants_df)

    # Submit batch
    session_id, result_path = submit_batch(batch_input)

    if result_path:
        # Cached results exist
        result_df = parse_results(result_path, variants_df)
    elif session_id:
        # Poll for results
        result_path = poll_results(session_id)
        if result_path:
            result_df = parse_results(result_path, variants_df)
        else:
            print("Could not retrieve PolyPhen-2 results")
            result_df = None
    else:
        print("PolyPhen-2 batch submission failed")
        print("NOTE: PolyPhen-2 API may require manual web submission")
        print("  1. Go to http://genetics.bwh.harvard.edu/pph2/bgi.shtml")
        print("  2. Upload the file: data/processed/input_polyphen2.txt")
        print("  3. Save results to: data/raw/polyphen2/pph2_results.txt")
        print("  4. Re-run this script")
        result_df = None

    if result_df is not None:
        coverage = result_df['pph2_score'].notna().sum()
        print(f"\nCoverage: {coverage}/{len(result_df)}")
        os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
        result_df.to_csv(OUTPUT_PATH, index=False)
        print(f"Saved to {OUTPUT_PATH}")
    else:
        # Create empty output
        result_df = variants_df[['position', 'ref_aa', 'alt_aa']].copy()
        result_df['pph2_score'] = None
        result_df['pph2_prediction'] = ''
        os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
        result_df.to_csv(OUTPUT_PATH, index=False)
        print(f"\nSaved empty PolyPhen-2 output (requires manual submission)")
        print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
