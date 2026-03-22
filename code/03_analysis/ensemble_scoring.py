#!/usr/bin/env python3
"""
Paper 7 — Ensemble scoring.

Computes AUC-weighted average of normalized predictor ranks.
Also computes simple rank average as robustness check.

Output: results/tables/ensemble_scores.csv
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

PROJECT_DIR = Path(__file__).resolve().parents[2]
MERGED_PATH = PROJECT_DIR / "results/tables/merged_scores.csv"
METRICS_PATH = PROJECT_DIR / "results/tables/benchmark_metrics.csv"
OUTPUT_PATH = PROJECT_DIR / "results/tables/ensemble_scores.csv"

# Normalized score columns (1 = most damaging)
NORM_COLUMNS = [
    'am_norm', 'revel_norm', 'metarnn_norm', 'sift_norm', 'mpc_norm',
    'gerp_norm', 'phylop_norm', 'phastcons_norm', 'primateai_norm',
    'pph2_norm', 'fathmm_norm', 'vest4_norm', 'clinpred_norm',
    'cadd_norm', 'provean_norm', 'esm1v_norm',
]


def compute_ensemble(merged, metrics):
    """Compute AUC-weighted ensemble scores."""
    # Get available normalized columns
    available = [c for c in NORM_COLUMNS if c in merged.columns and merged[c].notna().sum() > 0]
    print(f"Available normalized score columns: {len(available)}")
    for c in available:
        n = merged[c].notna().sum()
        print(f"  {c}: {n} scored ({n/len(merged)*100:.1f}%)")

    # Get Tier 1 AUC weights from benchmark
    if metrics is not None and len(metrics) > 0:
        tier1 = metrics[metrics['tier'] == 'Tier 1']
        weights = {}
        for _, row in tier1.iterrows():
            # Map predictor name back to normalized column
            for col in available:
                if row['score_column'] == col:
                    weights[col] = max(row['roc_auc'] - 0.5, 0)  # Only weight above chance
                    break
        # For predictors not in Tier 1, use a small default weight
        for col in available:
            if col not in weights:
                weights[col] = 0.1
        print(f"\nAUC weights (above chance):")
        for col, w in sorted(weights.items(), key=lambda x: -x[1]):
            print(f"  {col}: {w:.3f}")
    else:
        # Equal weights if no benchmark available
        weights = {col: 1.0 for col in available}
        print("Using equal weights (no benchmark metrics)")

    # Compute weighted ensemble
    weighted_sum = pd.Series(0.0, index=merged.index)
    weight_sum = pd.Series(0.0, index=merged.index)
    n_scored = pd.Series(0, index=merged.index)

    for col in available:
        mask = merged[col].notna()
        weighted_sum[mask] += merged.loc[mask, col] * weights[col]
        weight_sum[mask] += weights[col]
        n_scored[mask] += 1

    # Normalized weighted average
    merged['ensemble_score'] = np.where(weight_sum > 0, weighted_sum / weight_sum, np.nan)
    merged['ensemble_n_predictors'] = n_scored

    # Simple rank average (robustness check)
    simple_sum = pd.Series(0.0, index=merged.index)
    simple_count = pd.Series(0, index=merged.index)
    for col in available:
        mask = merged[col].notna()
        simple_sum[mask] += merged.loc[mask, col]
        simple_count[mask] += 1

    merged['ensemble_simple_avg'] = np.where(simple_count > 0, simple_sum / simple_count, np.nan)

    # Pathogenicity tiers based on ensemble score
    def assign_tier(row):
        if pd.isna(row['ensemble_score']):
            return 'unscored'
        s = row['ensemble_score']
        n = row['ensemble_n_predictors']
        if s >= 0.8 and n >= 3:
            return 'Tier 1 (high confidence pathogenic)'
        elif s >= 0.6:
            return 'Tier 2 (likely pathogenic)'
        elif s >= 0.4:
            return 'Tier 3 (uncertain)'
        elif s >= 0.2:
            return 'Tier 4 (likely benign)'
        else:
            return 'Tier 5 (high confidence benign)'

    merged['pathogenicity_tier'] = merged.apply(assign_tier, axis=1)

    return merged


def main():
    print("=" * 60)
    print("Paper 7 — Ensemble Scoring")
    print("=" * 60)

    merged = pd.read_csv(MERGED_PATH)
    print(f"Loaded {len(merged)} variants")

    # Load benchmark metrics if available
    metrics = None
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH)
        print(f"Loaded benchmark metrics: {len(metrics)} entries")

    # Compute ensemble
    result = compute_ensemble(merged, metrics)

    # Summary
    print(f"\n{'='*40}")
    print(f"ENSEMBLE SCORE SUMMARY")
    print(f"{'='*40}")
    scored = result[result['ensemble_score'].notna()]
    print(f"Scored: {len(scored)}/{len(result)}")
    print(f"Mean: {scored['ensemble_score'].mean():.3f}")
    print(f"Median: {scored['ensemble_score'].median():.3f}")
    print(f"\nPathogenicity tier distribution:")
    print(result['pathogenicity_tier'].value_counts().to_string())

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
