#!/usr/bin/env python3
"""
Paper 7 — Generate all publication figures.

1. Saturation mutagenesis heatmap
2. ROC curves for all predictors
3. Predictor AUC comparison bar chart
4. Predictor correlation matrix
5. Structural correlation panels
6. VUS reclassification waterfall

Output: results/figures/
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

np.random.seed(42)

PROJECT_DIR = Path(__file__).resolve().parents[2]
ENSEMBLE_PATH = PROJECT_DIR / "results/tables/ensemble_scores.csv"
METRICS_PATH = PROJECT_DIR / "results/tables/benchmark_metrics.csv"
CURVES_PATH = PROJECT_DIR / "results/tables/roc_pr_curves.json"
STRUCT_PATH = PROJECT_DIR / "results/tables/structural_correlation.csv"
VUS_PATH = PROJECT_DIR / "results/tables/vus_reclassification.csv"
TRUTH_PATH = PROJECT_DIR / "data/processed/truth_set.csv"
FIG_DIR = PROJECT_DIR / "results/figures"

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# WD40 blade boundaries
BLADES = {
    'Blade 1': (48, 87), 'Blade 2': (90, 129), 'Blade 3': (137, 176),
    'Blade 4': (179, 218), 'Blade 5': (221, 260), 'Blade 6': (268, 311),
    'Blade 7': (314, 354),
}


def figure1_saturation_heatmap(ensemble_df):
    """Saturation mutagenesis heatmap (360 positions x 20 amino acids)."""
    print("  Generating Figure 1: Saturation mutagenesis heatmap...")

    # Build matrix
    matrix = np.full((20, 360), np.nan)
    for _, row in ensemble_df.iterrows():
        pos = int(row['position']) - 1  # 0-based
        aa_idx = AMINO_ACIDS.index(row['alt_aa']) if row['alt_aa'] in AMINO_ACIDS else None
        if aa_idx is not None and pos < 360:
            matrix[aa_idx, pos] = row['ensemble_score']

    # Custom colormap: blue (benign) → white → red (pathogenic)
    cmap = LinearSegmentedColormap.from_list('pathogenicity',
        [(0, '#2166AC'), (0.3, '#67A9CF'), (0.5, '#F7F7F7'),
         (0.7, '#EF8A62'), (1, '#B2182B')])

    fig, ax = plt.subplots(figsize=(24, 6))
    im = ax.imshow(matrix, aspect='auto', cmap=cmap, vmin=0, vmax=1,
                    interpolation='none')

    # Annotate WD40 blades on x-axis
    for blade_name, (start, end) in BLADES.items():
        ax.axvspan(start - 1.5, end - 0.5, alpha=0.08, color='gray')
        mid = (start + end) / 2 - 1
        ax.text(mid, -1.5, blade_name.replace('Blade ', 'B'),
                ha='center', va='bottom', fontsize=7, color='gray')

    # Mark FRRG motif
    ax.axvspan(230.5, 233.5, alpha=0.2, color='green')

    ax.set_yticks(range(20))
    ax.set_yticklabels(AMINO_ACIDS, fontsize=8)
    ax.set_xlabel('WDR45 Protein Position', fontsize=12)
    ax.set_ylabel('Substituted Amino Acid', fontsize=12)
    ax.set_title('WDR45 Saturation Mutagenesis — Ensemble Pathogenicity Score', fontsize=14)

    # X-axis ticks every 20 positions
    xticks = list(range(0, 360, 20))
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x + 1) for x in xticks], fontsize=7)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('Ensemble Pathogenicity Score', fontsize=10)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "figure1_saturation_heatmap.png", dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / "figure1_saturation_heatmap.pdf", bbox_inches='tight')
    plt.close()


def figure2_roc_curves(curves_data, metrics_df):
    """ROC curves for all predictors."""
    print("  Generating Figure 2: ROC curves...")

    fig, ax = plt.subplots(figsize=(8, 8))

    # Sort by AUC
    tier1 = metrics_df[metrics_df['tier'] == 'Tier 1'].sort_values('roc_auc', ascending=False)

    colors = plt.cm.tab20(np.linspace(0, 1, len(tier1)))

    for i, (_, row) in enumerate(tier1.iterrows()):
        key = f"{row['predictor']}_tier1"
        if key in curves_data:
            curve = curves_data[key]
            ax.plot(curve['fpr'], curve['tpr'],
                    label=f"{row['predictor']} (AUC={row['roc_auc']:.3f})",
                    color=colors[i], linewidth=1.5)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — WDR45 Variant Predictors', fontsize=14)
    ax.legend(fontsize=8, loc='lower right')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "figure2_roc_curves.png", dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / "figure2_roc_curves.pdf", bbox_inches='tight')
    plt.close()


def figure3_auc_comparison(metrics_df):
    """AUC comparison bar chart with 95% CIs."""
    print("  Generating Figure 3: Predictor AUC comparison...")

    tier1 = metrics_df[metrics_df['tier'] == 'Tier 1'].sort_values('roc_auc', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    y_pos = range(len(tier1))
    bars = ax.barh(y_pos, tier1['roc_auc'], height=0.6,
                    color=[plt.cm.RdYlGn(v) for v in tier1['roc_auc']],
                    edgecolor='gray', linewidth=0.5)

    # Error bars
    xerr_lo = tier1['roc_auc'] - tier1['roc_auc_ci_lo']
    xerr_hi = tier1['roc_auc_ci_hi'] - tier1['roc_auc']
    ax.errorbar(tier1['roc_auc'], y_pos,
                xerr=[xerr_lo.values, xerr_hi.values],
                fmt='none', color='black', capsize=3, linewidth=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(tier1['predictor'], fontsize=10)
    ax.set_xlabel('ROC AUC', fontsize=12)
    ax.set_title('Predictor Performance on WDR45 Truth Set', fontsize=14)
    ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.3, label='Random')
    ax.set_xlim(0, 1.05)

    # Add AUC value labels
    for i, (_, row) in enumerate(tier1.iterrows()):
        ax.text(row['roc_auc'] + 0.01, i,
                f"{row['roc_auc']:.3f}", va='center', fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "figure3_auc_comparison.png", dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / "figure3_auc_comparison.pdf", bbox_inches='tight')
    plt.close()


def figure4_predictor_correlation(ensemble_df):
    """Predictor correlation matrix (Spearman)."""
    print("  Generating Figure 4: Predictor correlation matrix...")

    norm_cols = [c for c in ensemble_df.columns if c.endswith('_norm')]
    if len(norm_cols) < 2:
        print("    Insufficient normalized columns for correlation")
        return

    # Rename for display
    name_map = {
        'am_norm': 'AlphaMissense', 'revel_norm': 'REVEL', 'metarnn_norm': 'MetaRNN',
        'sift_norm': 'SIFT', 'mpc_norm': 'MPC', 'gerp_norm': 'GERP++',
        'phylop_norm': 'PhyloP', 'phastcons_norm': 'phastCons',
        'primateai_norm': 'PrimateAI', 'pph2_norm': 'PolyPhen-2',
        'fathmm_norm': 'FATHMM', 'vest4_norm': 'VEST4',
        'clinpred_norm': 'ClinPred', 'cadd_norm': 'CADD',
        'provean_norm': 'PROVEAN', 'esm1v_norm': 'ESM-1v',
    }

    available = [c for c in norm_cols if c in ensemble_df.columns and ensemble_df[c].notna().sum() > 100]
    subset = ensemble_df[available].dropna()

    if len(subset) < 50:
        # Use pairwise correlation instead of complete cases
        corr = ensemble_df[available].corr(method='spearman')
    else:
        corr = subset.corr(method='spearman')

    # Rename columns
    corr = corr.rename(columns=name_map, index=name_map)

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                annot=True, fmt='.2f', square=True, ax=ax,
                annot_kws={'fontsize': 7}, linewidths=0.5)
    ax.set_title('Predictor Correlation Matrix (Spearman)', fontsize=14)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "figure4_predictor_correlation.png", dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / "figure4_predictor_correlation.pdf", bbox_inches='tight')
    plt.close()


def figure5_structural_correlation(struct_df):
    """Structural correlation panels."""
    print("  Generating Figure 5: Structural correlation...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel A: Per-position pathogenicity along protein
    ax = axes[0]
    ax.fill_between(struct_df['position'], struct_df['mean_score'],
                     alpha=0.3, color='steelblue')
    ax.plot(struct_df['position'], struct_df['mean_score'],
            color='steelblue', linewidth=0.5)

    # Shade WD40 blades
    for name, (start, end) in BLADES.items():
        ax.axvspan(start, end, alpha=0.1, color='gray')

    # Mark FRRG
    ax.axvspan(231, 234, alpha=0.3, color='green')

    ax.set_xlabel('Position', fontsize=10)
    ax.set_ylabel('Mean Ensemble Score', fontsize=10)
    ax.set_title('A. Pathogenicity Along Protein', fontsize=11)
    ax.set_xlim(1, 360)

    # Panel B: WD40 blade vs loop
    ax = axes[1]
    blade_data = struct_df[struct_df['is_blade']]['mean_score']
    loop_data = struct_df[~struct_df['is_blade']]['mean_score']

    parts = ax.violinplot([blade_data, loop_data], positions=[0, 1], showmeans=True)
    for pc in parts['bodies']:
        pc.set_facecolor('steelblue')
        pc.set_alpha(0.5)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(['WD40 Blade', 'Loop/Linker'], fontsize=10)
    ax.set_ylabel('Mean Ensemble Score', fontsize=10)
    ax.set_title('B. Blade vs Loop', fontsize=11)

    # Panel C: Per-blade scores
    ax = axes[2]
    blade_names = []
    blade_scores = []
    for name, (start, end) in BLADES.items():
        data = struct_df[(struct_df['position'] >= start) & (struct_df['position'] <= end)]
        blade_names.append(name.replace('Blade ', 'B'))
        blade_scores.append(data['mean_score'].mean())

    ax.bar(range(len(blade_names)), blade_scores, color='steelblue', alpha=0.7)
    ax.set_xticks(range(len(blade_names)))
    ax.set_xticklabels(blade_names, fontsize=9)
    ax.set_ylabel('Mean Ensemble Score', fontsize=10)
    ax.set_title('C. Per-Blade Pathogenicity', fontsize=11)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "figure5_structural_correlation.png", dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / "figure5_structural_correlation.pdf", bbox_inches='tight')
    plt.close()


def figure6_vus_reclassification(vus_df):
    """VUS reclassification waterfall."""
    print("  Generating Figure 6: VUS reclassification...")

    scored = vus_df[vus_df['ensemble_score'].notna()].sort_values('ensemble_score', ascending=False)

    if len(scored) == 0:
        print("    No scored VUS variants")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = []
    for _, row in scored.iterrows():
        rec = row['recommendation']
        if 'pathogenic' in rec.lower() and 'Strong' in rec:
            colors.append('#B2182B')
        elif 'pathogenic' in rec.lower():
            colors.append('#EF8A62')
        elif 'benign' in rec.lower() and 'Strong' in rec:
            colors.append('#2166AC')
        elif 'benign' in rec.lower():
            colors.append('#67A9CF')
        else:
            colors.append('#999999')

    ax.bar(range(len(scored)), scored['ensemble_score'], color=colors, width=1.0)

    ax.set_xlabel('VUS Variants (ranked by ensemble score)', fontsize=12)
    ax.set_ylabel('Ensemble Pathogenicity Score', fontsize=12)
    ax.set_title('VUS Reclassification by Ensemble Score', fontsize=14)

    # Threshold lines
    ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='Strong pathogenic')
    ax.axhline(y=0.6, color='orange', linestyle='--', alpha=0.5, label='Moderate pathogenic')
    ax.axhline(y=0.3, color='blue', linestyle='--', alpha=0.5, label='Strong benign')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#B2182B', label='Likely pathogenic (Strong)'),
        mpatches.Patch(facecolor='#EF8A62', label='Likely pathogenic (Moderate)'),
        mpatches.Patch(facecolor='#999999', label='Uncertain'),
        mpatches.Patch(facecolor='#67A9CF', label='Likely benign (Moderate)'),
        mpatches.Patch(facecolor='#2166AC', label='Likely benign (Strong)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "figure6_vus_reclassification.png", dpi=300, bbox_inches='tight')
    fig.savefig(FIG_DIR / "figure6_vus_reclassification.pdf", bbox_inches='tight')
    plt.close()


def main():
    print("=" * 60)
    print("Paper 7 — Generate Figures")
    print("=" * 60)

    os.makedirs(FIG_DIR, exist_ok=True)

    # Load data
    ensemble_df = pd.read_csv(ENSEMBLE_PATH)
    metrics_df = pd.read_csv(METRICS_PATH)
    struct_df = pd.read_csv(STRUCT_PATH)
    vus_df = pd.read_csv(VUS_PATH)

    with open(CURVES_PATH) as f:
        curves_data = json.load(f)

    # Generate figures
    figure1_saturation_heatmap(ensemble_df)
    figure2_roc_curves(curves_data, metrics_df)
    figure3_auc_comparison(metrics_df)
    figure4_predictor_correlation(ensemble_df)
    figure5_structural_correlation(struct_df)
    figure6_vus_reclassification(vus_df)

    print(f"\nAll figures saved to {FIG_DIR}/")
    for f in sorted(FIG_DIR.glob("*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
