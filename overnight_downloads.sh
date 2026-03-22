#!/bin/bash
set -e
source /home/masadi/Tara/.venv/bin/activate
cd /home/masadi/Tara/Paper7-Comprehensive-WDR45-Variant-Effect-Prediction-Catalog

LOG="data/external/download_log.txt"
mkdir -p data/external/cadd data/external/dbnsfp

echo "$(date): Starting overnight downloads" >> "$LOG"

# ============================================
# 1. CADD pre-scored SNVs for WDR45 region
# ============================================
echo "$(date): Downloading CADD pre-scored SNVs for WDR45 region..." >> "$LOG"
python3 -c "
import pysam
import csv
import os

output_path = 'data/external/cadd/wdr45_cadd_prescored.tsv'
if os.path.exists(output_path):
    print('CADD file already exists, skipping')
else:
    print('Fetching CADD scores for chrX:49074000-49080000...')
    # CADD v1.7 pre-scored file with tabix index
    url = 'https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz'
    try:
        tbx = pysam.TabixFile(url)
        rows = []
        for row in tbx.fetch('X', 49074000, 49080000):
            rows.append(row)
        
        with open(output_path, 'w') as f:
            f.write('#Chrom\tPos\tRef\tAlt\tRawScore\tPHRED\n')
            for r in rows:
                f.write(r + '\n')
        print(f'Saved {len(rows)} CADD scores')
    except Exception as e:
        print(f'CADD download failed: {e}')
        # Try alternative: download just the index first
        try:
            import requests
            # Download the tabix index
            idx_url = url + '.tbi'
            print(f'Trying to download index from {idx_url}...')
        except:
            pass
" >> "$LOG" 2>&1

# ============================================
# 2. dbNSFP chrX search file
# ============================================
echo "$(date): Downloading dbNSFP4.9a chrX search file..." >> "$LOG"
# dbNSFP academic download from Google Drive is complex
# Instead, download the lightweight search file
DBNSFP_URL="https://dbnsfp.s3.amazonaws.com/dbNSFP4.9a_variant.chrX.gz"
DBNSFP_FILE="data/external/dbnsfp/dbNSFP4.9a_variant.chrX.gz"

if [ -f "$DBNSFP_FILE" ]; then
    echo "dbNSFP chrX file already exists, skipping" >> "$LOG"
else
    echo "Attempting dbNSFP download from S3..." >> "$LOG"
    wget -q --show-progress -O "$DBNSFP_FILE" "$DBNSFP_URL" >> "$LOG" 2>&1 || {
        echo "S3 download failed, trying alternative..." >> "$LOG"
        # Try the author's drive link
        DBNSFP_URL2="https://dbnsfp.s3.amazonaws.com/dbNSFP4.8a_variant.chrX.gz"
        wget -q --show-progress -O "$DBNSFP_FILE" "$DBNSFP_URL2" >> "$LOG" 2>&1 || {
            echo "dbNSFP download failed from all sources" >> "$LOG"
        }
    }
fi

# ============================================
# 3. ESM-1v remaining 4 checkpoints (for averaging)
# ============================================
echo "$(date): Downloading remaining ESM-1v checkpoints..." >> "$LOG"
python3 -c "
import torch
import esm
models = [
    'esm1v_t33_650M_UR90S_2',
    'esm1v_t33_650M_UR90S_3',
    'esm1v_t33_650M_UR90S_4',
    'esm1v_t33_650M_UR90S_5',
]
import os
for m in models:
    cache_path = os.path.expanduser(f'~/.cache/torch/hub/checkpoints/{m}.pt')
    if os.path.exists(cache_path):
        print(f'{m}: already cached')
        continue
    print(f'Downloading {m}...')
    try:
        model, alphabet = esm.pretrained.load_model_and_alphabet(m)
        del model  # Free memory
        print(f'{m}: downloaded successfully')
    except Exception as e:
        print(f'{m}: failed - {e}')
" >> "$LOG" 2>&1

echo "$(date): All downloads complete" >> "$LOG"
