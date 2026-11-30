"""Stage 4: Generate MICA-compliant FASTA files and AlphaFold3 JSON inputs."""

import argparse
import os
import subprocess
import sys
import pandas as pd
from Bio import SeqIO


def main():
    parser = argparse.ArgumentParser(description="Generate sequential FASTAs and AF3 JSONs for MICA.")
    parser.add_argument("--root_dir", default="/home/john/mica_benchmark")
    args = parser.parse_args()

    targets_csv = os.path.join(args.root_dir, "data_2026", "benchmark_targets_final.csv")
    clean_fa = os.path.join(args.root_dir, "data_2026", "fasta", "cleaned_candidates_2026.fasta")
    af3_root = os.path.join(args.root_dir, "af3_inputs")
    mica_dir = os.path.join(args.root_dir, "MICA")
    json_script = os.path.join(mica_dir, "utils", "fasta_to_AF3_json.py")

    df = pd.read_csv(targets_csv)
    seqs_by_pdb = {}
    for rec in SeqIO.parse(clean_fa, "fasta"):
        seqs_by_pdb.setdefault(rec.id.split("_")[0].upper(), []).append(rec)

    for _, row in df.iterrows():
        pid = row["pdb_id"].strip().upper()
        em_num = row["emdb_id"].replace("EMD-", "").strip()
        out_dir = os.path.join(af3_root, pid)
        os.makedirs(out_dir, exist_ok=True)
        target_fa = os.path.join(out_dir, f"{pid.lower()}.fasta")

        recs = seqs_by_pdb.get(pid, [])
        with open(target_fa, "w") as out:
            for idx, rec in enumerate(recs, start=1):
                parts = rec.description.split("|")
                rest = "|".join(parts[1:]) if len(parts) > 1 else f"Chain {idx}"
                out.write(f">{pid}_{idx}|{rest.replace('_', '-')}\n{str(rec.seq).strip().upper()}\n")

        subprocess.run([sys.executable, json_script, "-f", target_fa, "-n", em_num], cwd=mica_dir, check=True)
        print(f"[{pid}] Prepared {len(recs)} chain(s) & AF3 JSONs in input/{em_num}/AF3_JSON/")


if __name__ == "__main__":
    main()
