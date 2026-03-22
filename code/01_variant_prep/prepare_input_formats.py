#!/usr/bin/env python3
"""
Paper 7 — Step 4: Prepare input formats for all predictors.

Converts the 6,840 saturation variants into multiple input formats:
- Protein format (UniProt ID + position + ref/alt AA) — for AlphaMissense, EVE, ESM-1v
- VCF format (chrX genomic coordinates) — for CADD, dbNSFP
- cDNA/HGVS format — for PolyPhen-2, SIFT
- FASTA + substitution list — for PROVEAN, MutPred2

WDR45 is on the MINUS strand of chrX.
Transcript: NM_001029896.2
Protein: NP_009006.3

Input:  data/processed/saturation_variants.csv
Output: data/processed/input_vcf/, data/processed/input_protein.tsv, etc.
"""

import os
import json
import time
from pathlib import Path
import pandas as pd
import requests
from Bio import SeqIO

# Paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
PAPER4_DIR = Path("/home/masadi/Tara/Paper4-Structure-Based-Variant-Mapping-and-Druggability-Analysis")
VARIANTS_PATH = PROJECT_DIR / "data/processed/saturation_variants.csv"
FASTA_PATH = PAPER4_DIR / "data/structures/Q9Y484.fasta"
OUTPUT_DIR = PROJECT_DIR / "data/processed"

# Reference IDs
UNIPROT_ID = "Q9Y484"
TRANSCRIPT_ID = "NM_001029896.2"
PROTEIN_ID = "NP_009006.3"

# Standard codon table
CODON_TABLE = {
    'F': ['TTT', 'TTC'], 'L': ['TTA', 'TTG', 'CTT', 'CTC', 'CTA', 'CTG'],
    'I': ['ATT', 'ATC', 'ATA'], 'M': ['ATG'],
    'V': ['GTT', 'GTC', 'GTA', 'GTG'],
    'S': ['TCT', 'TCC', 'TCA', 'TCG', 'AGT', 'AGC'],
    'P': ['CCT', 'CCC', 'CCA', 'CCG'],
    'T': ['ACT', 'ACC', 'ACA', 'ACG'],
    'A': ['GCT', 'GCC', 'GCA', 'GCG'],
    'Y': ['TAT', 'TAC'],
    'H': ['CAT', 'CAC'], 'Q': ['CAA', 'CAG'],
    'N': ['AAT', 'AAC'], 'K': ['AAA', 'AAG'],
    'D': ['GAT', 'GAC'], 'E': ['GAA', 'GAG'],
    'C': ['TGT', 'TGC'], 'W': ['TGG'],
    'R': ['CGT', 'CGC', 'CGA', 'CGG', 'AGA', 'AGG'],
    'G': ['GGT', 'GGC', 'GGA', 'GGG'],
    '*': ['TAA', 'TAG', 'TGA'],
}

COMPLEMENT = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}


def reverse_complement(seq):
    return "".join(COMPLEMENT[b] for b in reversed(seq))


def fetch_cds_and_exons():
    """Fetch CDS sequence and exon structure from NCBI for NM_001029896.2."""
    cache_path = PROJECT_DIR / "data/raw/ncbi_transcript_info.json"
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    print("Fetching transcript info from NCBI...")

    # Fetch the nucleotide record for the transcript
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nucleotide&id={TRANSCRIPT_ID}&rettype=gb&retmode=text"
    )
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    gb_text = resp.text

    # Parse CDS location and sequence from GenBank record
    from Bio import SeqIO
    from io import StringIO
    record = SeqIO.read(StringIO(gb_text), "genbank")

    cds_feature = None
    for feature in record.features:
        if feature.type == "CDS":
            cds_feature = feature
            break

    if not cds_feature:
        raise ValueError("No CDS feature found in transcript record")

    cds_seq = str(cds_feature.extract(record.seq))
    cds_start = int(cds_feature.location.start)  # 0-based
    cds_end = int(cds_feature.location.end)

    print(f"  CDS: positions {cds_start + 1}-{cds_end} (1-based)")
    print(f"  CDS length: {len(cds_seq)} nt ({len(cds_seq) // 3} codons)")
    print(f"  First codon: {cds_seq[:3]} (should be ATG)")
    print(f"  Last codon: {cds_seq[-3:]} (should be stop)")

    # Now fetch genomic coordinates via Entrez
    # Use NCBI datasets or the variation_reporter for coordinate mapping
    # We'll use the ClinVar esummary data we already have to get genomic positions
    time.sleep(0.5)

    # Fetch the gene record to get exon coordinates on GRCh38
    gene_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        "?db=gene&id=11152&retmode=xml"
    )
    gene_resp = requests.get(gene_url, timeout=60)
    gene_resp.raise_for_status()

    info = {
        "transcript_id": TRANSCRIPT_ID,
        "cds_sequence": cds_seq,
        "cds_start_in_mrna": cds_start,  # 0-based position in mRNA
        "cds_end_in_mrna": cds_end,
        "protein_length": (len(cds_seq) - 3) // 3,  # exclude stop codon
    }

    os.makedirs(cache_path.parent, exist_ok=True)
    with open(cache_path, 'w') as f:
        json.dump(info, f, indent=2)

    return info


def get_genomic_mapping_from_clinvar():
    """Use ClinVar cached data to build protein-to-genomic coordinate mapping."""
    clinvar_cache_path = PROJECT_DIR / "data/raw/clinvar_significance_cache.json"
    clinvar_variants_path = PAPER4_DIR / "data/variants/wdr45_variant_database.csv"

    # Load variant database with ClinVar titles containing cDNA changes
    df = pd.read_csv(clinvar_variants_path)
    clinvar_df = df[df['source'] == 'ClinVar'].copy()

    # Extract cDNA position and genomic position from title
    # Title format: NM_001029896.2(WDR45):c.505C>T (p.Arg169Trp)
    genomic_map = {}
    for _, row in clinvar_df.iterrows():
        title = str(row.get('title', ''))
        if ':c.' in title:
            # Extract cDNA change
            cdna_part = title.split(':c.')[1].split(' ')[0] if ':c.' in title else ''
            if cdna_part:
                pos = int(row['position'])
                aa_ref = row['ref_aa']
                aa_alt = row['alt_aa']
                genomic_map[(pos, aa_ref, aa_alt)] = {
                    'cdna_change': f'c.{cdna_part}',
                    'title': title,
                }

    return genomic_map


def protein_pos_to_cdna_pos(protein_pos):
    """Convert 1-based protein position to CDS nucleotide positions (1-based).
    Returns (codon_start, codon_end) in CDS coordinates.
    """
    codon_start = (protein_pos - 1) * 3 + 1
    codon_end = codon_start + 2
    return codon_start, codon_end


def find_minimal_nucleotide_change(ref_codon, ref_aa, alt_aa):
    """Find the minimal nucleotide change(s) to go from ref_codon to an alt_aa codon.
    Returns list of (codon_position_0based, ref_nt, alt_nt, alt_codon).
    Prefers single nucleotide changes.
    """
    alt_codons = CODON_TABLE.get(alt_aa, [])
    single_changes = []
    for alt_codon in alt_codons:
        diffs = [(i, ref_codon[i], alt_codon[i])
                 for i in range(3) if ref_codon[i] != alt_codon[i]]
        if len(diffs) == 1:
            pos, ref_nt, alt_nt = diffs[0]
            single_changes.append((pos, ref_nt, alt_nt, alt_codon))

    if single_changes:
        # Return the first single nucleotide change
        return single_changes[0]
    # If no single nt change exists, return None (rare for missense)
    return None


def generate_vcf(variants_df, cds_seq, cds_start_in_mrna):
    """Generate VCF format entries for all variants.

    WDR45 is on chrX MINUS strand. The genomic reference is reverse-complemented
    relative to the mRNA/CDS.

    We use a known ClinVar coordinate to anchor our mapping.
    Known: p.Met1Val = c.1A>G, genomic chrX:49078095 (GRCh38)
    The CDS position 1 in mRNA corresponds to genomic position 49078095 on minus strand.
    So CDS pos 1 → genomic 49078095, and because minus strand:
    CDS pos N → genomic (49078095 - (N-1))
    But we need to verify with exon structure since there are introns.
    """
    # For now, we'll generate cDNA-level changes and use the known ClinVar
    # coordinate mapping to establish the genomic anchor.
    # We'll fetch actual exon coordinates from the ClinVar esummary data.

    # Use ClinVar esummary to get genomic coordinates for known variants
    clinvar_cache_path = PROJECT_DIR / "data/raw/clinvar_significance_cache.json"
    if clinvar_cache_path.exists():
        with open(clinvar_cache_path) as f:
            clinvar_cache = json.load(f)
    else:
        clinvar_cache = {}

    # Get known variant genomic positions from ClinVar variation_loc
    # We already have this from the ClinVar API - let's fetch it properly
    known_db = pd.read_csv(PAPER4_DIR / "data/variants/wdr45_variant_database.csv")
    clinvar_db = known_db[known_db['source'] == 'ClinVar'].copy()

    # Build exon coordinate map from ClinVar variant positions
    # Each ClinVar entry has variation_loc with GRCh38 coordinates
    # We need to fetch these
    print("  Building genomic coordinate map from ClinVar and NCBI...")

    # Fetch exon coordinates from NCBI RefSeq
    # Using the Entrez efetch for the transcript
    exon_cache_path = PROJECT_DIR / "data/raw/exon_coordinates.json"
    if exon_cache_path.exists():
        with open(exon_cache_path) as f:
            exon_data = json.load(f)
    else:
        # Fetch genomic coordinates for the transcript via NCBI datasets API
        print("  Fetching exon coordinates from NCBI...")

        # Use Entrez to get the gene/transcript annotation
        # Gene ID for WDR45 is 11152
        url = (
            "https://api.ncbi.nlm.nih.gov/datasets/v2/gene/id/11152"
        )
        headers = {"Accept": "application/json"}
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            gene_data = resp.json()

            # Extract transcript annotation
            genes = gene_data.get("genes", [])
            if genes:
                gene_info = genes[0].get("gene", {})
                transcripts = gene_info.get("transcripts", [])

                # Find our transcript
                target_transcript = None
                for t in transcripts:
                    accver = t.get("accession_version", "")
                    if "NM_001029896" in accver:
                        target_transcript = t
                        break

                if target_transcript:
                    genomic_range = target_transcript.get("genomic_range", {})
                    exons = target_transcript.get("exons", [])
                    cds = target_transcript.get("cds", {})

                    exon_data = {
                        "transcript": target_transcript.get("accession_version", ""),
                        "genomic_range": genomic_range,
                        "exons": exons,
                        "cds": cds,
                        "chromosome": "X",
                        "strand": "minus",
                    }
                else:
                    print("    WARNING: Target transcript not found in NCBI response")
                    exon_data = {"error": "transcript not found"}
            else:
                exon_data = {"error": "no genes returned"}

        except Exception as e:
            print(f"    WARNING: Could not fetch from NCBI datasets API: {e}")
            exon_data = {"error": str(e)}

        os.makedirs(exon_cache_path.parent, exist_ok=True)
        with open(exon_cache_path, 'w') as f:
            json.dump(exon_data, f, indent=2)

    # Build CDS-to-genomic coordinate map from exon data
    cds_to_genomic = build_cds_to_genomic_map(exon_data, cds_start_in_mrna)

    if not cds_to_genomic:
        print("  WARNING: Could not build CDS-to-genomic map, using cDNA coordinates only")
        return None

    # Generate VCF entries
    vcf_rows = []
    unmapped = 0
    for _, row in variants_df.iterrows():
        pos = int(row['position'])
        ref_aa = row['ref_aa']
        alt_aa = row['alt_aa']

        # Get codon positions in CDS (1-based)
        codon_start, codon_end = protein_pos_to_cdna_pos(pos)

        # Get the reference codon from CDS sequence
        ref_codon = cds_seq[codon_start - 1:codon_end]

        # Find minimal nucleotide change
        change = find_minimal_nucleotide_change(ref_codon, ref_aa, alt_aa)
        if change is None:
            unmapped += 1
            continue

        codon_offset, ref_nt, alt_nt, alt_codon = change
        cds_nt_pos = codon_start + codon_offset  # 1-based CDS position

        # Map CDS position to genomic coordinate
        if cds_nt_pos in cds_to_genomic:
            genomic_pos = cds_to_genomic[cds_nt_pos]
            # On minus strand, the VCF ref/alt are complemented
            vcf_ref = COMPLEMENT[ref_nt]
            vcf_alt = COMPLEMENT[alt_nt]

            vcf_rows.append({
                'chrom': 'X',
                'pos': genomic_pos,
                'id': f'WDR45_{row["hgvs_p"]}',
                'ref': vcf_ref,
                'alt': vcf_alt,
                'qual': '.',
                'filter': '.',
                'info': f'AA={ref_aa}{pos}{alt_aa};CDS=c.{cds_nt_pos}{ref_nt}>{alt_nt}',
                # Keep protein-level info for joining back
                'protein_position': pos,
                'ref_aa': ref_aa,
                'alt_aa': alt_aa,
                'hgvs_p': row['hgvs_p'],
                'cdna_change': f'c.{cds_nt_pos}{ref_nt}>{alt_nt}',
            })
        else:
            unmapped += 1

    if unmapped > 0:
        print(f"  WARNING: {unmapped} variants could not be mapped to genomic coordinates")

    return pd.DataFrame(vcf_rows) if vcf_rows else None


def build_cds_to_genomic_map(exon_data, cds_start_in_mrna):
    """Build a mapping from CDS nucleotide position (1-based) to genomic coordinate.

    For minus-strand genes, genomic coordinates decrease as CDS position increases.
    """
    if "error" in exon_data:
        return {}

    exons = exon_data.get("exons", [])
    genomic_range = exon_data.get("genomic_range", {})
    cds_info = exon_data.get("cds", {})

    if not exons:
        return {}

    # Sort exons by their order in the transcript (for minus strand,
    # exons are ordered 5'→3' in mRNA, which is 3'→5' on genomic)
    # The NCBI API returns exons with begin/end in genomic coordinates

    # Build mRNA position → genomic position map
    mrna_to_genomic = {}
    mrna_pos = 1  # 1-based mRNA position

    # For minus strand: exons go from high genomic to low genomic
    # Each exon: begin < end in genomic coords, but in mRNA order
    # the first exon has the highest genomic coordinates
    sorted_exons = sorted(exons, key=lambda e: e.get("begin", e.get("start", 0)))

    # For minus strand, exons in mRNA order go from highest to lowest genomic coords
    if exon_data.get("strand") == "minus":
        sorted_exons = sorted(exons,
                              key=lambda e: e.get("end", e.get("stop", 0)),
                              reverse=True)

    for exon in sorted_exons:
        # Get exon boundaries (genomic coordinates, 0-based from NCBI)
        exon_begin = exon.get("begin", exon.get("start"))
        exon_end = exon.get("end", exon.get("stop"))

        if exon_begin is None or exon_end is None:
            continue

        exon_length = exon_end - exon_begin

        if exon_data.get("strand") == "minus":
            # On minus strand, mRNA 5' end corresponds to high genomic coordinate
            for i in range(exon_length):
                genomic_coord = exon_end - 1 - i  # 0-based genomic, counting down
                mrna_to_genomic[mrna_pos] = genomic_coord + 1  # convert to 1-based
                mrna_pos += 1
        else:
            for i in range(exon_length):
                genomic_coord = exon_begin + i
                mrna_to_genomic[mrna_pos] = genomic_coord + 1
                mrna_pos += 1

    # Now convert CDS positions to genomic positions
    # CDS position 1 = mRNA position (cds_start_in_mrna + 1) in 1-based
    cds_to_genomic = {}
    for cds_pos in range(1, 1081 + 3):  # 360 aa * 3 + stop codon
        mrna_pos_for_cds = cds_start_in_mrna + cds_pos  # both 1-based after adjustment
        if mrna_pos_for_cds in mrna_to_genomic:
            cds_to_genomic[cds_pos] = mrna_to_genomic[mrna_pos_for_cds]

    return cds_to_genomic


def validate_vcf_against_clinvar(vcf_df, clinvar_db):
    """Validate VCF coordinates against known ClinVar entries."""
    if vcf_df is None:
        print("  No VCF data to validate")
        return

    # Known validation points from ClinVar esummary
    # p.Met1Val = c.1A>G = chrX:49078095 (from ClinVar esummary)
    validation_cases = []

    # Check our generated VCF entries
    m1v = vcf_df[(vcf_df['protein_position'] == 1) & (vcf_df['alt_aa'] == 'V')]
    if len(m1v) > 0:
        entry = m1v.iloc[0]
        validation_cases.append({
            'variant': 'p.Met1Val',
            'expected_genomic': 49078095,
            'got_genomic': entry['pos'],
            'cdna': entry['cdna_change'],
            'match': entry['pos'] == 49078095,
        })

    print(f"\n  Validation against known ClinVar coordinates:")
    for v in validation_cases:
        status = "PASS" if v['match'] else "FAIL"
        print(f"    {v['variant']}: expected {v['expected_genomic']}, "
              f"got {v['got_genomic']} ({v['cdna']}) — {status}")

    return validation_cases


def generate_protein_format(variants_df):
    """Generate protein-format input for sequence-based predictors."""
    rows = []
    for _, row in variants_df.iterrows():
        rows.append({
            'uniprot_id': UNIPROT_ID,
            'position': int(row['position']),
            'ref_aa': row['ref_aa'],
            'alt_aa': row['alt_aa'],
            'hgvs_p': row['hgvs_p'],
            'substitution': f"{row['ref_aa']}{row['position']}{row['alt_aa']}",
        })
    return pd.DataFrame(rows)


def generate_provean_input(protein_seq, variants_df):
    """Generate PROVEAN batch input format: FASTA + variant list."""
    fasta_str = f">WDR45_Q9Y484\n{protein_seq}\n"
    variant_lines = []
    for _, row in variants_df.iterrows():
        variant_lines.append(f"{row['ref_aa']}{row['position']}{row['alt_aa']}")
    return fasta_str, variant_lines


def main():
    print("=" * 60)
    print("Paper 7 — Step 4: Prepare Input Formats")
    print("=" * 60)

    # Load saturation variants
    variants_df = pd.read_csv(VARIANTS_PATH)
    print(f"Loaded {len(variants_df)} saturation variants")

    # Read protein sequence
    record = SeqIO.read(FASTA_PATH, "fasta")
    protein_seq = str(record.seq)

    # Fetch CDS sequence and transcript info
    print("\n--- Fetching CDS sequence ---")
    tx_info = fetch_cds_and_exons()
    cds_seq = tx_info["cds_sequence"]
    cds_start = tx_info["cds_start_in_mrna"]
    print(f"CDS length: {len(cds_seq)} nt")
    print(f"CDS start in mRNA: position {cds_start + 1}")

    # Validate CDS translates to our protein
    from Bio.Seq import Seq
    translated = str(Seq(cds_seq).translate())
    if translated.rstrip('*') == protein_seq:
        print("CDS translation matches protein sequence: PASS")
    else:
        print("WARNING: CDS translation does not match protein sequence!")
        print(f"  Translated: {translated[:20]}...{translated[-20:]}")
        print(f"  Expected:   {protein_seq[:20]}...{protein_seq[-20:]}")

    # --- Generate protein format ---
    print("\n--- Generating protein format ---")
    protein_df = generate_protein_format(variants_df)
    protein_path = OUTPUT_DIR / "input_protein_format.tsv"
    protein_df.to_csv(protein_path, sep='\t', index=False)
    print(f"  Saved {len(protein_df)} entries to {protein_path}")

    # --- Generate VCF format ---
    print("\n--- Generating VCF format ---")
    vcf_df = generate_vcf(variants_df, cds_seq, cds_start)
    if vcf_df is not None:
        # Validate
        clinvar_db = pd.read_csv(PAPER4_DIR / "data/variants/wdr45_variant_database.csv")
        validate_vcf_against_clinvar(vcf_df, clinvar_db)

        # Save VCF
        vcf_dir = OUTPUT_DIR / "input_vcf"
        os.makedirs(vcf_dir, exist_ok=True)

        vcf_path = vcf_dir / "wdr45_saturation.vcf"
        with open(vcf_path, 'w') as f:
            f.write("##fileformat=VCFv4.2\n")
            f.write(f"##reference=GRCh38\n")
            f.write(f"##INFO=<ID=AA,Number=1,Type=String,Description=\"Amino acid change\">\n")
            f.write(f"##INFO=<ID=CDS,Number=1,Type=String,Description=\"CDS change\">\n")
            f.write(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            for _, row in vcf_df.sort_values('pos').iterrows():
                f.write(f"{row['chrom']}\t{row['pos']}\t{row['id']}\t"
                        f"{row['ref']}\t{row['alt']}\t{row['qual']}\t"
                        f"{row['filter']}\t{row['info']}\n")
        print(f"  Saved VCF with {len(vcf_df)} entries to {vcf_path}")

        # Also save the mapping table
        mapping_path = OUTPUT_DIR / "variant_coordinate_mapping.csv"
        vcf_df.to_csv(mapping_path, index=False)
        print(f"  Saved coordinate mapping to {mapping_path}")
    else:
        print("  WARNING: Could not generate VCF format")

    # --- Generate PROVEAN input ---
    print("\n--- Generating PROVEAN input ---")
    fasta_str, variant_lines = generate_provean_input(protein_seq, variants_df)
    provean_dir = OUTPUT_DIR / "input_provean"
    os.makedirs(provean_dir, exist_ok=True)

    with open(provean_dir / "wdr45.fasta", 'w') as f:
        f.write(fasta_str)
    with open(provean_dir / "variants.txt", 'w') as f:
        f.write("\n".join(variant_lines) + "\n")
    print(f"  Saved PROVEAN input: {len(variant_lines)} variants")

    # --- Generate PolyPhen-2 batch input ---
    print("\n--- Generating PolyPhen-2 batch input ---")
    pph2_path = OUTPUT_DIR / "input_polyphen2.txt"
    with open(pph2_path, 'w') as f:
        for _, row in variants_df.iterrows():
            # PolyPhen-2 batch format: acc_id position aa1 aa2
            f.write(f"{UNIPROT_ID}\t{row['position']}\t{row['ref_aa']}\t{row['alt_aa']}\n")
    print(f"  Saved PolyPhen-2 input: {len(variants_df)} variants to {pph2_path}")

    # Summary
    print(f"\n{'='*40}")
    print("INPUT FORMAT SUMMARY")
    print(f"{'='*40}")
    print(f"Protein format: {protein_path}")
    if vcf_df is not None:
        print(f"VCF format: {vcf_dir}/wdr45_saturation.vcf ({len(vcf_df)} variants)")
    print(f"PROVEAN input: {provean_dir}/")
    print(f"PolyPhen-2 input: {pph2_path}")


if __name__ == "__main__":
    main()
