"""Stage 2: Deduplicate 2026 candidates at <=25% sequence identity using MMseqs2."""

import argparse
from collections import defaultdict
import os
import subprocess
import pandas as pd
from Bio import SeqIO


def main():
    parser = argparse.ArgumentParser(description="Cluster 2026 candidates at <=25% sequence identity.")
    parser.add_argument("--base_dir", default="/home/john/mica_benchmark/data_2026")
    parser.add_argument("--min_seq_id", type=float, default=0.25)
    args = parser.parse_args()

    clean_csv = os.path.join(args.base_dir, "cleaned_candidates_2026.csv")
    raw_fa = os.path.join(args.base_dir, "fasta", "candidates_2026.fasta")
    clean_fa = os.path.join(args.base_dir, "fasta", "cleaned_candidates_2026.fasta")
    mmseqs_dir = os.path.join(args.base_dir, "mmseqs_self")
    os.makedirs(mmseqs_dir, exist_ok=True)

    cluster_prefix = os.path.join(mmseqs_dir, "clu25")
    tmp_dir = os.path.join(mmseqs_dir, "tmp")

    subprocess.run(
        ["mmseqs", "easy-cluster", clean_fa, cluster_prefix, tmp_dir, "--min-seq-id", str(args.min_seq_id), "-c", "0.5", "--cov-mode", "0"],
        check=True,
    )

    adj = defaultdict(set)
    all_pdbs = set()
    with open(cluster_prefix + "_cluster.tsv") as f:
        for line in f:
            rep, mem = line.strip().split("\t")
            p1, p2 = rep.split("_")[0], mem.split("_")[0]
            all_pdbs.update([p1, p2])
            adj[p1].add(p2)
            adj[p2].add(p1)

    visited, families = set(), []
    for pid in sorted(all_pdbs):
        if pid not in visited:
            comp, stack = [], [pid]
            visited.add(pid)
            while stack:
                curr = stack.pop()
                comp.append(curr)
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            families.append(sorted(comp))

    raw_counts = defaultdict(int)
    for rec in SeqIO.parse(raw_fa, "fasta"):
        raw_counts[rec.id.split("_")[0]] += 1

    clean_counts, chain_desc = defaultdict(int), {}
    for rec in SeqIO.parse(clean_fa, "fasta"):
        pid = rec.id.split("_")[0]
        clean_counts[pid] += 1
        if pid not in chain_desc:
            parts = rec.description.split("|")
            chain_desc[pid] = parts[2] if len(parts) > 2 else rec.description

    df = pd.read_csv(clean_csv).set_index("pdb_id")
    reps = []
    for fam_idx, fam in enumerate(families, start=1):
        best = sorted(fam, key=lambda p: (0 if raw_counts[p] == clean_counts[p] else 1, df.loc[p, "resolution_A"]))[0]
        row = df.loc[best]
        reps.append({
            "family_id": fam_idx,
            "pdb_id": best,
            "emdb_id": row["emdb_id"],
            "release_date": str(row["release_date"])[:10],
            "resolution_A": row["resolution_A"],
            "monomer_count": int(row["monomer_count"]),
            "num_chains": clean_counts[best],
            "complete_entry": raw_counts[best] == clean_counts[best],
            "family_size": len(fam),
            "description": chain_desc.get(best, ""),
        })

    rep_df = pd.DataFrame(reps).sort_values("resolution_A")
    out_csv = os.path.join(args.base_dir, "nonredundant_2026.csv")
    rep_df.to_csv(out_csv, index=False)
    print(f"Clustered {len(all_pdbs)} entries into {len(rep_df)} unique protein families -> {out_csv}")


if __name__ == "__main__":
    main()
