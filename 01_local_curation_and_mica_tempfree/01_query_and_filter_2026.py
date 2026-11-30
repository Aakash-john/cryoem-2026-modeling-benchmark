"""Stage 1: Query RCSB PDB for 2026 cryo-EM protein entries (<= 4.0 A) and filter non-standard residues."""

import argparse
import os
import pandas as pd
import requests
from Bio import SeqIO

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def query_rcsb_2026(max_res=4.0, start_date="2026-01-01"):
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "ELECTRON MICROSCOPY"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "em_3d_reconstruction.resolution", "operator": "less_or_equal", "value": max_res}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": start_date}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_nucleic_acid", "operator": "equals", "value": 0}},
            ],
        },
        "return_type": "entry",
        "request_options": {"return_all_hits": True},
    }
    resp = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=query, timeout=30)
    resp.raise_for_status()
    return [hit["identifier"] for hit in resp.json().get("result_set", [])]


def main():
    parser = argparse.ArgumentParser(description="Query and clean 2026 cryo-EM benchmark candidates.")
    parser.add_argument("--base_dir", default="/home/john/mica_benchmark/data_2026")
    parser.add_argument("--max_res", type=float, default=4.0)
    parser.add_argument("--start_date", default="2026-01-01")
    args = parser.parse_args()

    fasta_dir = os.path.join(args.base_dir, "fasta")
    os.makedirs(fasta_dir, exist_ok=True)
    raw_fa = os.path.join(fasta_dir, "candidates_2026.fasta")
    clean_fa = os.path.join(fasta_dir, "cleaned_candidates_2026.fasta")
    clean_csv = os.path.join(args.base_dir, "cleaned_candidates_2026.csv")

    pdb_ids = query_rcsb_2026(args.max_res, args.start_date)
    print(f"Found {len(pdb_ids)} candidate entries from RCSB.")

    rows = []
    with open(raw_fa, "w") as f_raw:
        for pid in pdb_ids:
            meta = requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", timeout=20).json()
            em_ids = meta.get("rcsb_entry_container_identifiers", {}).get("emdb_ids", [])
            if not em_ids:
                continue
            res_list = meta.get("em_3d_reconstruction", [{}])
            resolution = res_list[0].get("resolution") if res_list else None
            rel_date = meta.get("rcsb_accession_info", {}).get("initial_release_date", "")
            monomers = meta.get("rcsb_entry_info", {}).get("deposited_monomer_count", 0)

            fa_resp = requests.get(f"https://www.rcsb.org/fasta/entry/{pid}", timeout=20)
            if fa_resp.status_code != 200:
                continue
            f_raw.write(fa_resp.text.strip() + "\n")
            rows.append({
                "pdb_id": pid,
                "emdb_id": em_ids[0],
                "release_date": rel_date,
                "resolution_A": resolution,
                "monomer_count": monomers,
            })

    valid_pdbs = set()
    kept_records = []
    for rec in SeqIO.parse(raw_fa, "fasta"):
        seq_str = str(rec.seq).strip().upper()
        if len(seq_str) >= 30 and set(seq_str).issubset(STANDARD_AA):
            kept_records.append(rec)
            valid_pdbs.add(rec.id.split("_")[0].upper())

    SeqIO.write(kept_records, clean_fa, "fasta")
    df = pd.DataFrame([r for r in rows if r["pdb_id"].upper() in valid_pdbs])
    df.to_csv(clean_csv, index=False)
    print(f"Saved {len(df)} cleaned entries ({len(kept_records)} chains) to {clean_csv}")


if __name__ == "__main__":
    main()
