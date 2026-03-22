#!/usr/bin/env python3
"""
Paper 7 — ESM-1v protein language model variant effect prediction.

Uses masked marginal scoring: for each position, mask that residue and
compute log-likelihood ratio: log P(mutant) - log P(wildtype).

More negative = more damaging (wildtype more likely than mutant).

Uses CPU since GB10 GPU (sm_121) is not yet supported by stable PyTorch.
For a 360-aa protein, CPU inference takes ~5-15 minutes.

Reference: Meier et al. 2021, bioRxiv
"""

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parents[2]
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
OUTPUT_PATH = PROJECT_DIR / "data/processed/predictor_scores/esm1v.csv"

PROTEIN_SEQ = None  # loaded from saturation_variants

# ESM-1v has 5 model checkpoints — average all 5 for robust scoring.
# Meier et al. 2021 recommend averaging across all checkpoints.
ESM1V_MODELS = [
    "esm1v_t33_650M_UR90S_1",
    "esm1v_t33_650M_UR90S_2",
    "esm1v_t33_650M_UR90S_3",
    "esm1v_t33_650M_UR90S_4",
    "esm1v_t33_650M_UR90S_5",
]

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def load_protein_sequence():
    """Load protein sequence from the saturation variants (reconstruct from ref_aa)."""
    from Bio import SeqIO
    fasta_path = Path("/home/masadi/Tara/Paper4-Structure-Based-Variant-Mapping-and-Druggability-Analysis/data/structures/Q9Y484.fasta")
    record = SeqIO.read(fasta_path, "fasta")
    return str(record.seq)


def compute_esm1v_scores(sequence, model_name, device='cpu'):
    """Compute masked marginal log-likelihood ratios for all positions."""
    import esm

    print(f"  Loading model {model_name}...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model = model.to(device)
    model.eval()

    batch_converter = alphabet.get_batch_converter()

    # Tokenize the sequence
    data = [("WDR45", sequence)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)

    # For each position, mask it and compute log-probabilities
    seq_len = len(sequence)
    # scores[i, j] = log P(aa_j at position i) under the masked model
    all_scores = np.zeros((seq_len, len(AMINO_ACIDS)))

    with torch.no_grad():
        for pos_idx in range(seq_len):
            # Create masked input
            masked_tokens = tokens.clone()
            # Token index offset: ESM adds <cls> at position 0
            token_pos = pos_idx + 1
            masked_tokens[0, token_pos] = alphabet.mask_idx

            # Forward pass
            logits = model(masked_tokens)["logits"]

            # Extract log-probabilities at the masked position
            log_probs = torch.nn.functional.log_softmax(logits[0, token_pos], dim=-1)

            for aa_idx, aa in enumerate(AMINO_ACIDS):
                aa_token_idx = alphabet.get_idx(aa)
                all_scores[pos_idx, aa_idx] = log_probs[aa_token_idx].item()

            if (pos_idx + 1) % 60 == 0:
                print(f"    Position {pos_idx + 1}/{seq_len}")

    return all_scores


def main():
    print("=" * 60)
    print("Paper 7 — ESM-1v Predictor")
    print("=" * 60)

    variants_df = pd.read_csv(VARIANTS_PATH)
    sequence = load_protein_sequence()
    print(f"Protein length: {len(sequence)} aa")

    device = 'cpu'  # GB10 sm_121 not yet supported by stable PyTorch
    print(f"Using device: {device}")
    print(f"Running {len(ESM1V_MODELS)} ESM-1v model checkpoints...")

    # Accumulate scores across all 5 models
    all_model_scores = []

    for model_name in ESM1V_MODELS:
        print(f"\n--- Model: {model_name} ---")
        scores = compute_esm1v_scores(sequence, model_name, device)
        all_model_scores.append(scores)

    # Average across models
    avg_scores = np.mean(all_model_scores, axis=0)

    # Compute log-likelihood ratios for each variant
    results = []
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

    for _, row in variants_df.iterrows():
        pos = int(row['position'])
        ref_aa = row['ref_aa']
        alt_aa = row['alt_aa']

        pos_idx = pos - 1  # 0-based

        ref_idx = aa_to_idx.get(ref_aa)
        alt_idx = aa_to_idx.get(alt_aa)

        if ref_idx is not None and alt_idx is not None:
            # Log-likelihood ratio: positive = mutant more likely (benign),
            # negative = wildtype more likely (damaging)
            llr = avg_scores[pos_idx, alt_idx] - avg_scores[pos_idx, ref_idx]
            results.append({
                'position': pos,
                'ref_aa': ref_aa,
                'alt_aa': alt_aa,
                'esm1v_score': llr,
                'esm1v_wt_logprob': avg_scores[pos_idx, ref_idx],
                'esm1v_mt_logprob': avg_scores[pos_idx, alt_idx],
            })
        else:
            results.append({
                'position': pos,
                'ref_aa': ref_aa,
                'alt_aa': alt_aa,
                'esm1v_score': None,
                'esm1v_wt_logprob': None,
                'esm1v_mt_logprob': None,
            })

    result_df = pd.DataFrame(results)

    # Summary
    scored = result_df[result_df['esm1v_score'].notna()]
    print(f"\nCoverage: {len(scored)}/{len(result_df)} ({len(scored)/len(result_df)*100:.1f}%)")
    print(f"\nScore distribution (log-likelihood ratio, more negative = more damaging):")
    print(f"  Mean: {scored['esm1v_score'].mean():.3f}")
    print(f"  Median: {scored['esm1v_score'].median():.3f}")
    print(f"  Min: {scored['esm1v_score'].min():.3f}")
    print(f"  Max: {scored['esm1v_score'].max():.3f}")

    # Save
    os.makedirs(OUTPUT_PATH.parent, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
