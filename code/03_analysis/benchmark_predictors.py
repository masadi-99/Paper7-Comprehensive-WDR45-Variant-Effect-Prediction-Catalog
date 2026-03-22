#!/usr/bin/env python3
"""
Paper 7 — Benchmark predictors against truth set.

Computes ROC AUC, PR AUC, and MCC for each predictor.
Reports Tier 1 (unbiased) and Tier 2 (expanded) separately.
Bootstrap 95% CIs (n=1000, seed=42).

Output: results/tables/benchmark_metrics.csv
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    matthews_corrcoef
)

np.random.seed(42)

PROJECT_DIR = Path(__file__).resolve().parents[2]
MERGED_PATH = PROJECT_DIR / "results/tables/merged_scores.csv"
TRUTH_PATH = PROJECT_DIR / "data/processed/truth_set.csv"
OUTPUT_PATH = PROJECT_DIR / "results/tables/benchmark_metrics.csv"
CURVES_PATH = PROJECT_DIR / "results/tables/roc_pr_curves.json"

# Score columns to benchmark (normalized, 1 = most damaging)
SCORE_COLUMNS = {
    'am_norm': 'AlphaMissense',
    'revel_norm': 'REVEL',
    'metarnn_norm': 'MetaRNN',
    'sift_norm': 'SIFT',
    'mpc_norm': 'MPC',
    'gerp_norm': 'GERP++',
    'phylop_norm': 'PhyloP',
    'phastcons_norm': 'phastCons',
    'primateai_norm': 'PrimateAI',
    'pph2_norm': 'PolyPhen-2',
    'fathmm_norm': 'FATHMM',
    'vest4_norm': 'VEST4',
    'clinpred_norm': 'ClinPred',
    'cadd_norm': 'CADD',
    'provean_norm': 'PROVEAN',
    'esm1v_norm': 'ESM-1v',
}


def bootstrap_auc(y_true, y_score, n_boot=1000, metric='roc_auc'):
    """Bootstrap confidence interval for AUC."""
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        y_t = y_true[idx]
        y_s = y_score[idx]
        # Need both classes
        if len(np.unique(y_t)) < 2:
            continue
        try:
            if metric == 'roc_auc':
                aucs.append(roc_auc_score(y_t, y_s))
            else:
                aucs.append(average_precision_score(y_t, y_s))
        except:
            continue

    if len(aucs) < 10:
        return np.nan, np.nan

    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def benchmark_predictor(name, score_col, merged, truth, tier=None):
    """Benchmark a single predictor on the truth set."""
    # Filter truth set by tier
    if tier is not None:
        truth_filtered = truth[truth['tier'] <= tier]
    else:
        truth_filtered = truth

    # Merge scores with truth labels
    eval_df = truth_filtered.merge(
        merged[['position', 'ref_aa', 'alt_aa', score_col]],
        on=['position', 'ref_aa', 'alt_aa'],
        how='inner'
    )

    # Drop NaN scores
    eval_df = eval_df.dropna(subset=[score_col])

    if len(eval_df) < 5:
        return None

    # Binary labels (1 = pathogenic, 0 = benign)
    y_true = (eval_df['label'] == 'pathogenic').astype(int).values
    y_score = eval_df[score_col].values

    if len(np.unique(y_true)) < 2:
        return None

    # Metrics
    try:
        roc_auc = roc_auc_score(y_true, y_score)
    except:
        roc_auc = np.nan

    try:
        pr_auc = average_precision_score(y_true, y_score)
    except:
        pr_auc = np.nan

    # MCC at median threshold
    threshold = np.median(y_score)
    y_pred = (y_score >= threshold).astype(int)
    try:
        mcc = matthews_corrcoef(y_true, y_pred)
    except:
        mcc = np.nan

    # Bootstrap CIs
    roc_ci_lo, roc_ci_hi = bootstrap_auc(y_true, y_score, metric='roc_auc')
    pr_ci_lo, pr_ci_hi = bootstrap_auc(y_true, y_score, metric='pr_auc')

    # ROC and PR curve data
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    return {
        'predictor': name,
        'score_column': score_col,
        'n_total': len(eval_df),
        'n_pathogenic': int(y_true.sum()),
        'n_benign': int((1 - y_true).sum()),
        'roc_auc': roc_auc,
        'roc_auc_ci_lo': roc_ci_lo,
        'roc_auc_ci_hi': roc_ci_hi,
        'pr_auc': pr_auc,
        'pr_auc_ci_lo': pr_ci_lo,
        'pr_auc_ci_hi': pr_ci_hi,
        'mcc': mcc,
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'precision': precision.tolist(),
        'recall': recall.tolist(),
    }


def main():
    print("=" * 60)
    print("Paper 7 — Benchmark Predictors")
    print("=" * 60)

    # Load data
    merged = pd.read_csv(MERGED_PATH)
    truth = pd.read_csv(TRUTH_PATH)
    print(f"Merged scores: {len(merged)} variants, {len(merged.columns)} columns")
    print(f"Truth set: {len(truth)} variants")
    print(f"  Tier 1: {len(truth[truth['tier'] == 1])} ({(truth[truth['tier']==1]['label']=='pathogenic').sum()} P, {(truth[truth['tier']==1]['label']=='benign').sum()} B)")
    print(f"  Tier 2: {len(truth[truth['tier'] <= 2])} ({(truth[truth['tier']<=2]['label']=='pathogenic').sum()} P, {(truth[truth['tier']<=2]['label']=='benign').sum()} B)")

    results = []
    curves = {}

    # Check which score columns exist
    available_cols = {col: name for col, name in SCORE_COLUMNS.items() if col in merged.columns}
    print(f"\nAvailable predictors: {len(available_cols)}")

    for score_col, name in available_cols.items():
        print(f"\n--- {name} ({score_col}) ---")

        # Tier 1 only
        t1 = benchmark_predictor(name, score_col, merged, truth, tier=1)
        if t1:
            t1['tier'] = 'Tier 1'
            curves[f"{name}_tier1"] = {
                'fpr': t1.pop('fpr'),
                'tpr': t1.pop('tpr'),
                'precision': t1.pop('precision'),
                'recall': t1.pop('recall'),
            }
            results.append(t1)
            print(f"  Tier 1: ROC AUC = {t1['roc_auc']:.3f} [{t1['roc_auc_ci_lo']:.3f}-{t1['roc_auc_ci_hi']:.3f}], "
                  f"PR AUC = {t1['pr_auc']:.3f}, MCC = {t1['mcc']:.3f} "
                  f"(n={t1['n_total']}: {t1['n_pathogenic']}P/{t1['n_benign']}B)")
        else:
            print(f"  Tier 1: insufficient data")

        # Tier 1+2 combined
        t12 = benchmark_predictor(name, score_col, merged, truth, tier=2)
        if t12:
            t12['tier'] = 'Tier 1+2'
            curves[f"{name}_tier12"] = {
                'fpr': t12.pop('fpr'),
                'tpr': t12.pop('tpr'),
                'precision': t12.pop('precision'),
                'recall': t12.pop('recall'),
            }
            results.append(t12)
            print(f"  Tier 1+2: ROC AUC = {t12['roc_auc']:.3f} [{t12['roc_auc_ci_lo']:.3f}-{t12['roc_auc_ci_hi']:.3f}], "
                  f"PR AUC = {t12['pr_auc']:.3f}, MCC = {t12['mcc']:.3f} "
                  f"(n={t12['n_total']}: {t12['n_pathogenic']}P/{t12['n_benign']}B)")
        else:
            print(f"  Tier 1+2: insufficient data")

    # Save metrics
    if results:
        metrics_df = pd.DataFrame(results)
        os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
        metrics_df.to_csv(OUTPUT_PATH, index=False)
        print(f"\n\nSaved benchmark metrics to {OUTPUT_PATH}")

        # Print summary table
        print(f"\n{'='*80}")
        print(f"BENCHMARK SUMMARY (Tier 1 — Unbiased)")
        print(f"{'='*80}")
        tier1 = metrics_df[metrics_df['tier'] == 'Tier 1'].sort_values('roc_auc', ascending=False)
        print(f"{'Predictor':<20} {'ROC AUC':>10} {'95% CI':>20} {'PR AUC':>10} {'MCC':>8} {'N':>6}")
        print(f"{'-'*74}")
        for _, row in tier1.iterrows():
            print(f"{row['predictor']:<20} {row['roc_auc']:>10.3f} "
                  f"[{row['roc_auc_ci_lo']:.3f}-{row['roc_auc_ci_hi']:.3f}]{' ':>2} "
                  f"{row['pr_auc']:>10.3f} {row['mcc']:>8.3f} {row['n_total']:>6}")

    # Save curve data for plotting
    import json
    with open(CURVES_PATH, 'w') as f:
        json.dump(curves, f)
    print(f"Saved ROC/PR curve data to {CURVES_PATH}")


if __name__ == "__main__":
    main()
