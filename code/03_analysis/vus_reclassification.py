#!/usr/bin/env python3
"""
Paper 7 — VUS reclassification using ensemble predictions.

For each ClinVar VUS missense variant, applies ensemble score thresholds
calibrated on the truth set and reports reclassification recommendations
using ACMG/AMP-compliant language.

Output: results/tables/vus_reclassification.csv
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
ENSEMBLE_PATH = PROJECT_DIR / "results/tables/ensemble_scores.csv"
TRUTH_PATH = PROJECT_DIR / "data/processed/truth_set.csv"
CLINVAR_CACHE = PROJECT_DIR / "data/raw/clinvar_significance_cache.json"
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
PAPER4_VARIANTS = Path("/home/masadi/Tara/Paper4-Structure-Based-Variant-Mapping-and-Druggability-Analysis/data/variants/wdr45_variant_database.csv")
OUTPUT_PATH = PROJECT_DIR / "results/tables/vus_reclassification.csv"


def identify_vus_variants():
    """Identify ClinVar VUS missense variants."""
    import json

    # Load ClinVar significance cache
    with open(CLINVAR_CACHE) as f:
        clinvar = json.load(f)

    # Load Paper 4 variant database
    variants_db = pd.read_csv(PAPER4_VARIANTS)
    clinvar_missense = variants_db[
        (variants_db['source'] == 'ClinVar') & (variants_db['type'] == 'missense')
    ].copy()

    # Add significance from cache
    vus_variants = []
    for _, row in clinvar_missense.iterrows():
        cid = str(int(row['clinvar_id'])) if pd.notna(row['clinvar_id']) else ''
        cached = clinvar.get(cid, {})
        desc = cached.get('description', '').lower()

        if 'uncertain' in desc:
            vus_variants.append({
                'position': int(row['position']),
                'ref_aa': row['ref_aa'],
                'alt_aa': row['alt_aa'],
                'hgvs': row['hgvs'],
                'clinvar_id': cid,
                'clinvar_description': cached.get('description', ''),
                'review_status': cached.get('review_status', ''),
            })

    return pd.DataFrame(vus_variants)


def calibrate_thresholds(ensemble_df, truth_df):
    """Calibrate pathogenicity thresholds from truth set."""
    truth_scored = truth_df.merge(
        ensemble_df[['position', 'ref_aa', 'alt_aa', 'ensemble_score']],
        on=['position', 'ref_aa', 'alt_aa'],
        how='inner'
    ).dropna(subset=['ensemble_score'])

    pathogenic = truth_scored[truth_scored['label'] == 'pathogenic']['ensemble_score']
    benign = truth_scored[truth_scored['label'] == 'benign']['ensemble_score']

    thresholds = {
        'pathogenic_p10': pathogenic.quantile(0.10) if len(pathogenic) > 0 else 0.8,
        'pathogenic_median': pathogenic.median() if len(pathogenic) > 0 else 0.7,
        'benign_p90': benign.quantile(0.90) if len(benign) > 0 else 0.4,
        'benign_median': benign.median() if len(benign) > 0 else 0.3,
    }

    print(f"Calibrated thresholds:")
    print(f"  Pathogenic 10th percentile: {thresholds['pathogenic_p10']:.3f}")
    print(f"  Pathogenic median: {thresholds['pathogenic_median']:.3f}")
    print(f"  Benign 90th percentile: {thresholds['benign_p90']:.3f}")
    print(f"  Benign median: {thresholds['benign_median']:.3f}")

    return thresholds


def classify_vus(vus_df, ensemble_df, thresholds):
    """Classify VUS variants using ensemble scores and thresholds."""
    # Merge VUS with ensemble scores
    vus_scored = vus_df.merge(
        ensemble_df[['position', 'ref_aa', 'alt_aa', 'ensemble_score',
                      'ensemble_n_predictors', 'pathogenicity_tier']],
        on=['position', 'ref_aa', 'alt_aa'],
        how='left'
    )

    # Classify based on thresholds
    def recommend(row):
        if pd.isna(row['ensemble_score']):
            return 'Insufficient data'
        score = row['ensemble_score']

        if score >= thresholds['pathogenic_p10']:
            return 'Likely pathogenic (PP3_Strong)'
        elif score >= thresholds['pathogenic_median']:
            return 'Likely pathogenic (PP3_Moderate)'
        elif score <= thresholds['benign_median']:
            return 'Likely benign (BP4_Strong)'
        elif score <= thresholds['benign_p90']:
            return 'Likely benign (BP4_Moderate)'
        else:
            return 'Uncertain (insufficient computational evidence)'

    vus_scored['recommendation'] = vus_scored.apply(recommend, axis=1)

    # Add concordance info
    norm_cols = [c for c in ensemble_df.columns if c.endswith('_norm')]
    for _, row in vus_scored.iterrows():
        idx = row.name
        pos, ref, alt = int(row['position']), row['ref_aa'], row['alt_aa']
        variant_row = ensemble_df[
            (ensemble_df['position'] == pos) &
            (ensemble_df['ref_aa'] == ref) &
            (ensemble_df['alt_aa'] == alt)
        ]
        if len(variant_row) > 0:
            scores = variant_row[norm_cols].iloc[0]
            n_above_05 = (scores > 0.5).sum()
            n_total = scores.notna().sum()
            vus_scored.loc[idx, 'concordance'] = f"{n_above_05}/{n_total} damaging"

    return vus_scored


def main():
    print("=" * 60)
    print("Paper 7 — VUS Reclassification")
    print("=" * 60)

    # Load data
    ensemble_df = pd.read_csv(ENSEMBLE_PATH)
    truth_df = pd.read_csv(TRUTH_PATH)

    # Identify VUS variants
    vus_df = identify_vus_variants()
    print(f"ClinVar VUS missense variants: {len(vus_df)}")

    if len(vus_df) == 0:
        print("No VUS variants found")
        return

    # Calibrate thresholds
    thresholds = calibrate_thresholds(ensemble_df, truth_df)

    # Classify VUS
    result = classify_vus(vus_df, ensemble_df, thresholds)

    # Summary
    print(f"\n{'='*50}")
    print("VUS RECLASSIFICATION SUMMARY")
    print(f"{'='*50}")
    print(result['recommendation'].value_counts().to_string())

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")

    # Print examples
    print(f"\nTop reclassification candidates:")
    scored = result[result['ensemble_score'].notna()].sort_values('ensemble_score', ascending=False)
    for _, row in scored.head(10).iterrows():
        print(f"  {row['hgvs']}: score={row['ensemble_score']:.3f} → {row['recommendation']}")


if __name__ == "__main__":
    main()
