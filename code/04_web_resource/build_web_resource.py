#!/usr/bin/env python3
"""
Paper 7 — Build interactive web resource.

Creates a standalone HTML page with:
1. Interactive saturation mutagenesis heatmap
2. Variant query interface
All data embedded as JSON — no server needed.

Output: results/web/index.html
"""

import os
import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
ENSEMBLE_PATH = PROJECT_DIR / "results/tables/ensemble_scores.csv"
TRUTH_PATH = PROJECT_DIR / "data/processed/truth_set.csv"
VUS_PATH = PROJECT_DIR / "results/tables/vus_reclassification.csv"
OUTPUT_DIR = PROJECT_DIR / "results/web"

# WD40 blade boundaries
BLADES = [
    {'name': 'Blade 1', 'start': 48, 'end': 87},
    {'name': 'Blade 2', 'start': 90, 'end': 129},
    {'name': 'Blade 3', 'start': 137, 'end': 176},
    {'name': 'Blade 4', 'start': 179, 'end': 218},
    {'name': 'Blade 5', 'start': 221, 'end': 260},
    {'name': 'Blade 6', 'start': 268, 'end': 311},
    {'name': 'Blade 7', 'start': 314, 'end': 354},
]

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")


def build_data_json(ensemble_df, truth_df, vus_df):
    """Build compact JSON data for the web resource."""
    # Build variant lookup: position -> alt_aa -> scores
    data = {
        'amino_acids': AMINO_ACIDS,
        'protein_length': 360,
        'blades': BLADES,
        'frrg_motif': {'start': 231, 'end': 234},
        'variants': {},
        'truth_set': [],
        'vus': [],
    }

    # Score columns to include
    score_cols = [c for c in ensemble_df.columns if
                  c.endswith('_norm') or c in ['ensemble_score', 'am_pathogenicity',
                  'am_class', 'pathogenicity_tier', 'ensemble_n_predictors']]

    for _, row in ensemble_df.iterrows():
        pos = str(int(row['position']))
        if pos not in data['variants']:
            data['variants'][pos] = {'ref_aa': row['ref_aa']}

        variant_data = {}
        for col in score_cols:
            val = row.get(col)
            if pd.notna(val):
                if isinstance(val, float):
                    variant_data[col] = round(val, 4)
                else:
                    variant_data[col] = val

        variant_data['is_known'] = bool(row.get('is_known', False))
        variant_data['known_source'] = str(row.get('known_source', ''))
        data['variants'][pos][row['alt_aa']] = variant_data

    # Truth set
    for _, row in truth_df.iterrows():
        data['truth_set'].append({
            'position': int(row['position']),
            'ref_aa': row['ref_aa'],
            'alt_aa': row['alt_aa'],
            'label': row['label'],
            'source': row.get('source', ''),
        })

    # VUS reclassification
    if vus_df is not None:
        for _, row in vus_df.iterrows():
            if pd.notna(row.get('ensemble_score')):
                data['vus'].append({
                    'position': int(row['position']),
                    'ref_aa': row['ref_aa'],
                    'alt_aa': row['alt_aa'],
                    'hgvs': row.get('hgvs', ''),
                    'score': round(float(row['ensemble_score']), 4),
                    'recommendation': row.get('recommendation', ''),
                })

    return data


def build_html(data_json):
    """Build the HTML page with embedded data and interactive heatmap."""
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WDR45 Variant Effect Prediction Catalog</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #fafafa; }}
  h1 {{ color: #333; margin-bottom: 5px; }}
  .subtitle {{ color: #666; margin-bottom: 20px; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  .section {{ background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  .query-box {{ display: flex; gap: 10px; align-items: center; margin-bottom: 15px; }}
  .query-box input {{ padding: 8px 12px; border: 1px solid #ddd; border-radius: 4px; font-size: 14px; width: 200px; }}
  .query-box button {{ padding: 8px 16px; background: #2166AC; color: white; border: none; border-radius: 4px; cursor: pointer; }}
  .query-box button:hover {{ background: #1a5490; }}
  #result {{ margin-top: 10px; }}
  .score-table {{ width: 100%; border-collapse: collapse; }}
  .score-table th, .score-table td {{ padding: 6px 10px; border: 1px solid #ddd; text-align: left; font-size: 13px; }}
  .score-table th {{ background: #f5f5f5; font-weight: 600; }}
  .pathogenic {{ color: #B2182B; font-weight: 600; }}
  .benign {{ color: #2166AC; font-weight: 600; }}
  .uncertain {{ color: #999; }}
  canvas {{ border: 1px solid #ddd; }}
  .legend {{ display: flex; gap: 15px; margin-top: 10px; font-size: 12px; }}
  .legend-item {{ display: flex; align-items: center; gap: 4px; }}
  .legend-swatch {{ width: 16px; height: 16px; border-radius: 2px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 20px; }}
  .stat-card {{ background: #f8f9fa; padding: 15px; border-radius: 6px; text-align: center; }}
  .stat-value {{ font-size: 24px; font-weight: 700; color: #333; }}
  .stat-label {{ font-size: 12px; color: #666; margin-top: 4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>WDR45 Variant Effect Prediction Catalog</h1>
  <p class="subtitle">Comprehensive saturation mutagenesis with 15 computational predictors | Paper 7</p>

  <div class="stats">
    <div class="stat-card"><div class="stat-value">6,840</div><div class="stat-label">Total Variants Scored</div></div>
    <div class="stat-card"><div class="stat-value">15</div><div class="stat-label">Predictors Used</div></div>
    <div class="stat-card"><div class="stat-value">360</div><div class="stat-label">Amino Acid Positions</div></div>
    <div class="stat-card"><div class="stat-value" id="vus-count">-</div><div class="stat-label">VUS Reclassified</div></div>
  </div>

  <div class="section">
    <h2>Saturation Mutagenesis Heatmap</h2>
    <p style="font-size:13px;color:#666;">Hover over cells to see variant details. Positions colored by ensemble pathogenicity score.</p>
    <canvas id="heatmap" width="1350" height="400"></canvas>
    <div id="tooltip" style="position:fixed;display:none;background:white;border:1px solid #ccc;padding:10px;border-radius:4px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,0.15);z-index:100;max-width:300px;"></div>
    <div class="legend">
      <div class="legend-item"><div class="legend-swatch" style="background:#2166AC"></div> Benign (0.0)</div>
      <div class="legend-item"><div class="legend-swatch" style="background:#67A9CF"></div> Likely benign</div>
      <div class="legend-item"><div class="legend-swatch" style="background:#F7F7F7;border:1px solid #ddd"></div> Uncertain (0.5)</div>
      <div class="legend-item"><div class="legend-swatch" style="background:#EF8A62"></div> Likely pathogenic</div>
      <div class="legend-item"><div class="legend-swatch" style="background:#B2182B"></div> Pathogenic (1.0)</div>
      <div class="legend-item"><div class="legend-swatch" style="background:#4CAF50;opacity:0.3"></div> LRRG motif</div>
    </div>
  </div>

  <div class="section">
    <h2>Variant Query</h2>
    <div class="query-box">
      <input type="text" id="query-input" placeholder="e.g. R133Q or 133">
      <button onclick="queryVariant()">Search</button>
    </div>
    <div id="result"></div>
  </div>

  <div class="section">
    <h2>VUS Reclassification</h2>
    <div id="vus-table"></div>
  </div>
</div>

<script>
const DATA = {data_json};
const AAs = DATA.amino_acids;
const CELL_W = 3.5;
const CELL_H = 18;
const MARGIN_L = 25;
const MARGIN_T = 20;

function scoreToColor(score) {{
  if (score === null || score === undefined) return '#eee';
  const r = score < 0.5 ? Math.round(33 + (247-33) * score * 2) : Math.round(247 + (178-247) * (score-0.5) * 2);
  const g = score < 0.5 ? Math.round(102 + (247-102) * score * 2) : Math.round(247 + (24-247) * (score-0.5) * 2);
  const b = score < 0.5 ? Math.round(172 + (247-172) * score * 2) : Math.round(247 + (43-247) * (score-0.5) * 2);
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function drawHeatmap() {{
  const canvas = document.getElementById('heatmap');
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Draw FRRG motif background
  const frrg = DATA.frrg_motif;
  ctx.fillStyle = 'rgba(76,175,80,0.15)';
  ctx.fillRect(MARGIN_L + (frrg.start-1)*CELL_W, MARGIN_T, (frrg.end-frrg.start+1)*CELL_W, 20*CELL_H);

  // Draw blade backgrounds
  DATA.blades.forEach((b, i) => {{
    if (i % 2 === 0) {{
      ctx.fillStyle = 'rgba(0,0,0,0.03)';
      ctx.fillRect(MARGIN_L + (b.start-1)*CELL_W, MARGIN_T, (b.end-b.start+1)*CELL_W, 20*CELL_H);
    }}
  }});

  // Draw cells
  for (let pos = 1; pos <= 360; pos++) {{
    const posData = DATA.variants[pos];
    if (!posData) continue;
    for (let aaIdx = 0; aaIdx < 20; aaIdx++) {{
      const aa = AAs[aaIdx];
      if (aa === posData.ref_aa) continue;
      const v = posData[aa];
      const score = v ? v.ensemble_score : null;
      ctx.fillStyle = scoreToColor(score);
      ctx.fillRect(MARGIN_L + (pos-1)*CELL_W, MARGIN_T + aaIdx*CELL_H, CELL_W, CELL_H);
    }}
  }}

  // Y-axis labels
  ctx.fillStyle = '#333';
  ctx.font = '10px monospace';
  for (let i = 0; i < 20; i++) {{
    ctx.fillText(AAs[i], 5, MARGIN_T + i*CELL_H + 13);
  }}

  // X-axis ticks
  ctx.font = '8px sans-serif';
  for (let p = 1; p <= 360; p += 20) {{
    ctx.fillText(p, MARGIN_L + (p-1)*CELL_W, MARGIN_T + 20*CELL_H + 12);
  }}
}}

// Tooltip
const canvas = document.getElementById('heatmap');
const tooltip = document.getElementById('tooltip');
canvas.addEventListener('mousemove', (e) => {{
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const pos = Math.floor((x - MARGIN_L) / CELL_W) + 1;
  const aaIdx = Math.floor((y - MARGIN_T) / CELL_H);
  if (pos >= 1 && pos <= 360 && aaIdx >= 0 && aaIdx < 20) {{
    const posData = DATA.variants[pos];
    if (posData) {{
      const aa = AAs[aaIdx];
      const ref = posData.ref_aa;
      const v = posData[aa];
      let html = `<b>p.${{ref}}${{pos}}${{aa}}</b><br>`;
      if (aa === ref) {{
        html += '<i>Wild-type residue</i>';
      }} else if (v) {{
        html += `Ensemble: <b>${{v.ensemble_score !== undefined ? v.ensemble_score.toFixed(3) : 'N/A'}}</b><br>`;
        if (v.am_norm !== undefined) html += `AlphaMissense: ${{v.am_norm.toFixed(3)}}<br>`;
        if (v.revel_norm !== undefined) html += `REVEL: ${{v.revel_norm.toFixed(3)}}<br>`;
        if (v.clinpred_norm !== undefined) html += `ClinPred: ${{v.clinpred_norm.toFixed(3)}}<br>`;
        if (v.cadd_norm !== undefined) html += `CADD: ${{v.cadd_norm.toFixed(3)}}<br>`;
        if (v.pathogenicity_tier) html += `Tier: ${{v.pathogenicity_tier}}<br>`;
        if (v.is_known) html += `<span style="color:orange">Known: ${{v.known_source}}</span>`;
      }} else {{
        html += 'No data';
      }}
      tooltip.innerHTML = html;
      tooltip.style.display = 'block';
      tooltip.style.left = (e.clientX + 15) + 'px';
      tooltip.style.top = (e.clientY + 15) + 'px';
    }}
  }} else {{
    tooltip.style.display = 'none';
  }}
}});
canvas.addEventListener('mouseleave', () => {{ tooltip.style.display = 'none'; }});

function queryVariant() {{
  const q = document.getElementById('query-input').value.trim();
  const result = document.getElementById('result');
  const m = q.match(/^([A-Z])?(\d+)([A-Z])?$/i);
  if (!m) {{ result.innerHTML = '<p>Enter a variant like R133Q or just a position like 133</p>'; return; }}
  const pos = parseInt(m[2]);
  const posData = DATA.variants[pos];
  if (!posData) {{ result.innerHTML = `<p>Position ${{pos}} not found</p>`; return; }}
  const ref = posData.ref_aa;
  const altFilter = m[3] ? m[3].toUpperCase() : null;

  let html = `<h3>Position ${{pos}} (wild-type: ${{ref}})</h3><table class="score-table"><tr>
    <th>Variant</th><th>Ensemble</th><th>AlphaMissense</th><th>REVEL</th><th>ClinPred</th>
    <th>CADD</th><th>SIFT</th><th>PolyPhen-2</th><th>Tier</th><th>Known</th></tr>`;

  AAs.forEach(aa => {{
    if (aa === ref) return;
    if (altFilter && aa !== altFilter) return;
    const v = posData[aa] || {{}};
    const fmt = (x) => x !== undefined && x !== null ? x.toFixed(3) : '-';
    const cls = v.ensemble_score > 0.7 ? 'pathogenic' : v.ensemble_score < 0.3 ? 'benign' : 'uncertain';
    html += `<tr><td class="${{cls}}">p.${{ref}}${{pos}}${{aa}}</td>
      <td>${{fmt(v.ensemble_score)}}</td><td>${{fmt(v.am_norm)}}</td><td>${{fmt(v.revel_norm)}}</td>
      <td>${{fmt(v.clinpred_norm)}}</td><td>${{fmt(v.cadd_norm)}}</td><td>${{fmt(v.sift_norm)}}</td>
      <td>${{fmt(v.pph2_norm)}}</td><td style="font-size:11px">${{v.pathogenicity_tier||'-'}}</td>
      <td>${{v.is_known ? v.known_source : '-'}}</td></tr>`;
  }});
  html += '</table>';
  result.innerHTML = html;
}}

// VUS table
function buildVUSTable() {{
  const vus = DATA.vus.sort((a,b) => b.score - a.score);
  document.getElementById('vus-count').textContent = vus.length;
  let html = '<table class="score-table"><tr><th>Variant</th><th>Ensemble Score</th><th>Recommendation</th></tr>';
  vus.forEach(v => {{
    const cls = v.recommendation.includes('pathogenic') ? 'pathogenic' : v.recommendation.includes('benign') ? 'benign' : 'uncertain';
    html += `<tr><td>${{v.hgvs || `p.${{v.ref_aa}}${{v.position}}${{v.alt_aa}}`}}</td>
      <td>${{v.score.toFixed(3)}}</td><td class="${{cls}}">${{v.recommendation}}</td></tr>`;
  }});
  html += '</table>';
  document.getElementById('vus-table').innerHTML = html;
}}

drawHeatmap();
buildVUSTable();
</script>
</body>
</html>"""
    return html


def main():
    print("=" * 60)
    print("Paper 7 — Build Web Resource")
    print("=" * 60)

    # Load data
    ensemble_df = pd.read_csv(ENSEMBLE_PATH)
    truth_df = pd.read_csv(TRUTH_PATH)
    vus_df = pd.read_csv(VUS_PATH) if VUS_PATH.exists() else None

    # Build JSON data
    print("Building data JSON...")
    data = build_data_json(ensemble_df, truth_df, vus_df)

    # Build HTML
    print("Building HTML...")
    data_json = json.dumps(data, separators=(',', ':'))
    html = build_html(data_json)

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    html_path = OUTPUT_DIR / "index.html"
    with open(html_path, 'w') as f:
        f.write(html)
    print(f"Saved to {html_path}")
    print(f"File size: {html_path.stat().st_size / 1024:.0f} KB")

    # Also save data.json separately
    json_path = OUTPUT_DIR / "data.json"
    with open(json_path, 'w') as f:
        json.dump(data, f)
    print(f"Saved data to {json_path}")


if __name__ == "__main__":
    main()
