#!/usr/bin/env python3
"""
Paper 7 — Merge all predictor scores into a single master table.

Reads individual predictor CSV files, joins on (position, ref_aa, alt_aa),
normalizes all scores to 0-1 (1 = most damaging), and outputs merged table.

Output: results/tables/merged_scores.csv
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
SCORES_DIR = PROJECT_DIR / "data/processed/predictor_scores"
OUTPUT_PATH = PROJECT_DIR / "results/tables/merged_scores.csv"

# Predictor normalization configuration
# direction: 'higher_damaging' or 'lower_damaging'
# 'higher_damaging' means higher score = more damaging (default for most)
# 'lower_damaging' means lower score = more damaging (SIFT, PROVEAN, ESM-1v)
PREDICTOR_CONFIG = {
    'am_pathogenicity': {'name': 'AlphaMissense', 'direction': 'higher_damaging', 'range': (0, 1)},
    'revel_score': {'name': 'REVEL', 'direction': 'higher_damaging', 'range': (0, 1)},
    'metarnn_score': {'name': 'MetaRNN', 'direction': 'higher_damaging', 'range': (0, 1)},
    'sift_score': {'name': 'SIFT', 'direction': 'lower_damaging', 'range': (0, 1)},
    'mpc_score': {'name': 'MPC', 'direction': 'higher_damaging', 'range': None},
    'gerp_score': {'name': 'GERP++', 'direction': 'higher_damaging', 'range': None},
    'phylop_score': {'name': 'PhyloP', 'direction': 'higher_damaging', 'range': None},
    'phastcons_score': {'name': 'phastCons', 'direction': 'higher_damaging', 'range': (0, 1)},
    'primateai_score': {'name': 'PrimateAI', 'direction': 'higher_damaging', 'range': (0, 1)},
    'pph2_score': {'name': 'PolyPhen-2', 'direction': 'higher_damaging', 'range': (0, 1)},
    'fathmm_score': {'name': 'FATHMM', 'direction': 'lower_damaging', 'range': None},
    'vest4_score': {'name': 'VEST4', 'direction': 'higher_damaging', 'range': (0, 1)},
    'clinpred_score': {'name': 'ClinPred', 'direction': 'higher_damaging', 'range': (0, 1)},
    'cadd_phred': {'name': 'CADD', 'direction': 'higher_damaging', 'range': None},
    'provean_score': {'name': 'PROVEAN', 'direction': 'lower_damaging', 'range': None},
    'esm1v_score': {'name': 'ESM-1v', 'direction': 'lower_damaging', 'range': None},
}


def load_all_scores(variants_df):
    """Load all predictor scores and merge with saturation variants."""
    merged = variants_df[['position', 'ref_aa', 'alt_aa', 'hgvs_p',
                           'is_known', 'known_source', 'known_significance']].copy()

    # Load AlphaMissense
    am_path = SCORES_DIR / "alphamissense.csv"
    if am_path.exists():
        am = pd.read_csv(am_path)
        merged = merged.merge(
            am[['position', 'ref_aa', 'alt_aa', 'am_pathogenicity', 'am_class']],
            on=['position', 'ref_aa', 'alt_aa'], how='left'
        )
        print(f"  AlphaMissense: {am['am_pathogenicity'].notna().sum()} scored")

    # Load dbNSFP combined
    dbnsfp_path = SCORES_DIR / "dbnsfp_combined.csv"
    if dbnsfp_path.exists():
        dbnsfp = pd.read_csv(dbnsfp_path)
        # Get score columns (exclude position/ref/alt)
        dbnsfp_score_cols = [c for c in dbnsfp.columns
                             if c not in ['position', 'ref_aa', 'alt_aa']]
        merged = merged.merge(
            dbnsfp[['position', 'ref_aa', 'alt_aa'] + dbnsfp_score_cols],
            on=['position', 'ref_aa', 'alt_aa'], how='left'
        )
        print(f"  dbNSFP: {len(dbnsfp_score_cols)} score columns loaded")

    # Load ESM-1v
    esm_path = SCORES_DIR / "esm1v.csv"
    if esm_path.exists():
        esm = pd.read_csv(esm_path)
        if 'esm1v_score' in esm.columns and esm['esm1v_score'].notna().sum() > 0:
            merged = merged.merge(
                esm[['position', 'ref_aa', 'alt_aa', 'esm1v_score']],
                on=['position', 'ref_aa', 'alt_aa'], how='left'
            )
            print(f"  ESM-1v: {esm['esm1v_score'].notna().sum()} scored")

    # Load EVE (may be empty)
    eve_path = SCORES_DIR / "eve.csv"
    if eve_path.exists():
        eve = pd.read_csv(eve_path)
        if 'eve_score' in eve.columns and eve['eve_score'].notna().sum() > 0:
            merged = merged.merge(
                eve[['position', 'ref_aa', 'alt_aa', 'eve_score']],
                on=['position', 'ref_aa', 'alt_aa'], how='left'
            )
            print(f"  EVE: {eve['eve_score'].notna().sum()} scored")

    return merged


def normalize_scores(merged):
    """Normalize all predictor scores to 0-1 (1 = most damaging)."""
    for col, config in PREDICTOR_CONFIG.items():
        if col not in merged.columns:
            continue
        if merged[col].notna().sum() == 0:
            continue

        values = merged[col].copy()
        valid = values.notna()

        if config['direction'] == 'lower_damaging':
            # Invert: lower original = more damaging → higher normalized
            values[valid] = -values[valid]

        # Min-max normalization
        vmin = values[valid].min()
        vmax = values[valid].max()
        if vmax > vmin:
            normalized = (values[valid] - vmin) / (vmax - vmin)
        else:
            normalized = pd.Series(0.5, index=values[valid].index)

        norm_col = col.replace('_score', '_norm').replace('_phred', '_norm').replace('_pathogenicity', '_norm')
        merged[norm_col] = np.nan
        merged.loc[valid, norm_col] = normalized

    return merged


def compute_coverage_summary(merged):
    """Print coverage summary for all predictors."""
    print(f"\n{'='*60}")
    print(f"PREDICTOR COVERAGE SUMMARY")
    print(f"{'='*60}")
    print(f"{'Predictor':<20} {'Scored':>8} {'Coverage':>10}")
    print(f"{'-'*40}")

    for col, config in PREDICTOR_CONFIG.items():
        if col in merged.columns:
            scored = merged[col].notna().sum()
            pct = scored / len(merged) * 100
            print(f"{config['name']:<20} {scored:>8} {pct:>9.1f}%")


def main():
    print("=" * 60)
    print("Paper 7 — Merge All Predictor Scores")
    print("=" * 60)

    # Load saturation variants
    variants_df = pd.read_csv(VARIANTS_PATH)
    print(f"Loaded {len(variants_df)} saturation variants")

    # Load all predictor scores
    print("\nLoading predictor scores...")
    merged = load_all_scores(variants_df)

    # Normalize scores
    print("\nNormalizing scores (0-1, 1 = most damaging)...")
    merged = normalize_scores(merged)

    # Coverage summary
    compute_coverage_summary(merged)

    # Count predictors per variant
    score_cols = [col for col in PREDICTOR_CONFIG.keys() if col in merged.columns]
    merged['n_predictors_scored'] = merged[score_cols].notna().sum(axis=1)
    print(f"\nPredictors scored per variant:")
    print(merged['n_predictors_scored'].describe())

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved merged scores to {OUTPUT_PATH}")
    print(f"  Rows: {len(merged)}")
    print(f"  Columns: {len(merged.columns)}")


if __name__ == "__main__":
    main()
