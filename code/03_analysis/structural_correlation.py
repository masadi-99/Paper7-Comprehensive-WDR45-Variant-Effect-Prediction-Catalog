#!/usr/bin/env python3
"""
Paper 7 — Structural correlation analysis.

Correlates ensemble pathogenicity scores with Paper 4 structural features:
- Burial status (buried vs surface)
- WD40 blade membership
- Distance to PI3P binding site
- Distance to ATG2A interface

Output: results/tables/structural_correlation.csv
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)

PROJECT_DIR = Path(__file__).resolve().parents[2]
PAPER4_DIR = Path("/home/masadi/Tara/Paper4-Structure-Based-Variant-Mapping-and-Druggability-Analysis")
ENSEMBLE_PATH = PROJECT_DIR / "results/tables/ensemble_scores.csv"
STRUCTURE_PATH = PAPER4_DIR / "results/tables/structure_summary.json"
OUTPUT_PATH = PROJECT_DIR / "results/tables/structural_correlation.csv"


def load_structural_features():
    """Load structural features from Paper 4."""
    with open(STRUCTURE_PATH) as f:
        structure = json.load(f)

    # Build per-position structural annotation
    blades = structure.get('wd40_blades', {})
    frrg = structure.get('frrg_motif', {})
    burial = structure.get('burial_stats', {})

    position_features = {}
    for pos in range(1, 361):
        feat = {
            'blade': None,
            'is_blade': False,
            'is_frrg': False,
        }

        # Check blade membership
        for blade_name, blade_info in blades.items():
            if blade_info['start'] <= pos <= blade_info['end']:
                feat['blade'] = blade_name
                feat['is_blade'] = True
                break

        # Check FRRG motif
        if frrg.get('start') and frrg['start'] <= pos <= frrg['end']:
            feat['is_frrg'] = True

        position_features[pos] = feat

    return position_features


def compute_per_position_scores(ensemble_df):
    """Compute per-position aggregated pathogenicity scores."""
    scored = ensemble_df[ensemble_df['ensemble_score'].notna()]

    per_pos = scored.groupby('position').agg({
        'ensemble_score': ['mean', 'max', 'median', 'std'],
        'ensemble_n_predictors': 'mean',
    }).reset_index()

    # Flatten column names
    per_pos.columns = ['position', 'mean_score', 'max_score', 'median_score',
                        'std_score', 'mean_n_predictors']

    return per_pos


def main():
    print("=" * 60)
    print("Paper 7 — Structural Correlation Analysis")
    print("=" * 60)

    # Load ensemble scores
    ensemble_df = pd.read_csv(ENSEMBLE_PATH)
    print(f"Loaded {len(ensemble_df)} variants with ensemble scores")
    print(f"  Scored: {ensemble_df['ensemble_score'].notna().sum()}")

    # Load structural features
    struct_features = load_structural_features()
    print(f"Loaded structural features for {len(struct_features)} positions")

    # Compute per-position scores
    per_pos = compute_per_position_scores(ensemble_df)
    print(f"Per-position scores computed for {len(per_pos)} positions")

    # Add structural annotations
    per_pos['blade'] = per_pos['position'].map(lambda p: struct_features.get(p, {}).get('blade', None))
    per_pos['is_blade'] = per_pos['position'].map(lambda p: struct_features.get(p, {}).get('is_blade', False))
    per_pos['is_frrg'] = per_pos['position'].map(lambda p: struct_features.get(p, {}).get('is_frrg', False))

    # Region classification
    per_pos['region'] = per_pos.apply(
        lambda r: 'FRRG motif' if r['is_frrg'] else ('WD40 blade' if r['is_blade'] else 'Loop/linker'),
        axis=1
    )

    # --- Statistical tests ---
    print(f"\n{'='*50}")
    print("STRUCTURAL CORRELATION RESULTS")
    print(f"{'='*50}")

    # Test 1: WD40 blade vs loop/linker
    blade_scores = per_pos[per_pos['is_blade']]['mean_score']
    loop_scores = per_pos[~per_pos['is_blade']]['mean_score']
    u_stat, u_pval = stats.mannwhitneyu(blade_scores, loop_scores, alternative='greater')
    print(f"\n1. WD40 blade vs loop/linker:")
    print(f"   Blade mean: {blade_scores.mean():.3f} (n={len(blade_scores)})")
    print(f"   Loop mean:  {loop_scores.mean():.3f} (n={len(loop_scores)})")
    print(f"   Mann-Whitney U = {u_stat:.1f}, p = {u_pval:.4f}")

    # Test 2: Per-blade analysis
    print(f"\n2. Per-blade mean pathogenicity:")
    for blade_name in sorted(per_pos['blade'].dropna().unique()):
        blade_data = per_pos[per_pos['blade'] == blade_name]
        print(f"   {blade_name}: mean={blade_data['mean_score'].mean():.3f} "
              f"(positions {blade_data['position'].min()}-{blade_data['position'].max()})")

    # Test 3: FRRG motif
    frrg_scores = per_pos[per_pos['is_frrg']]['mean_score']
    non_frrg = per_pos[~per_pos['is_frrg']]['mean_score']
    print(f"\n3. FRRG motif (PI3P-binding):")
    print(f"   FRRG mean: {frrg_scores.mean():.3f} (n={len(frrg_scores)})")
    print(f"   Non-FRRG mean: {non_frrg.mean():.3f}")

    # Test 4: N-terminal vs C-terminal vs core
    n_term = per_pos[per_pos['position'] <= 47]['mean_score']
    c_term = per_pos[per_pos['position'] >= 355]['mean_score']
    core = per_pos[(per_pos['position'] > 47) & (per_pos['position'] < 355)]['mean_score']
    print(f"\n4. Positional analysis:")
    print(f"   N-terminal (1-47): mean={n_term.mean():.3f} (n={len(n_term)})")
    print(f"   Core (48-354):     mean={core.mean():.3f} (n={len(core)})")
    print(f"   C-terminal (355+): mean={c_term.mean():.3f} (n={len(c_term)})")

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    per_pos.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved structural correlation data to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
