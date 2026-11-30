"""Generate a single AlphaFold Server batch JSON for the 7 benchmark targets."""

import glob
import json
import os
import shutil
from Bio.PDB import MMCIFParser, PDBParser
from Bio.Data.IUPACData import protein_letters_3to1

TARGETS = ["10ED", "10ND", "10WC", "10AC", "10OY", "10BX", "10UP"]


def three_to_one(resname):
    return protein_letters_3to1.get(resname.strip().capitalize(), "X")


def chains_from_structure(pid, root_dir):
    gt_path = None
    for dp, _, fns in os.walk(os.path.join(root_dir, "data_2026")):
        for fn in fns:
            if fn.lower() in {f"{pid.lower()}.cif", f"{pid.lower()}.pdb"}:
                gt_path = os.path.join(dp, fn)
                break
        if gt_path:
            break
    if not gt_path:
        raise FileNotFoundError(f"Structure for {pid} not found under {root_dir}/data_2026")

    parser = MMCIFParser(QUIET=True) if gt_path.endswith(".cif") else PDBParser(QUIET=True)
    structure = parser.get_structure("s", gt_path)
    model = next(structure.get_models())

    groups = {}
    for chain in model:
        seq = "".join(three_to_one(r.get_resname()) for r in chain if r.id[0] == " " and "CA" in r)
        if len(seq) >= 10:
            groups[seq] = groups.get(seq, 0) + 1
    return [{"proteinChain": {"sequence": seq, "count": cnt}} for seq, cnt in groups.items()]


def main():
    root_dir = os.path.expanduser("~/mica_benchmark")
    batch_jobs = []

    for pid in TARGETS:
        fa_path = os.path.join(root_dir, "colab_7targets", "fasta_emodelx", f"{pid}.fasta")
        if os.path.exists(fa_path):
            sequences = []
            with open(fa_path, "r") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            for i in range(0, len(lines), 2):
                _, copy_count, seq = lines[i].lstrip(">").split(";", 2)
                sequences.append({
                    "proteinChain": {
                        "sequence": seq,
                        "count": int(copy_count),
                    }
                })
        else:
            sequences = chains_from_structure(pid, root_dir)

        batch_jobs.append({
            "name": pid,
            "modelSeeds": [],
            "sequences": sequences,
            "dialect": "alphafoldserver",
            "version": 1,
        })

    out_path = os.path.join(root_dir, "alphafoldserver_7targets_batch.json")
    with open(out_path, "w") as f:
        json.dump(batch_jobs, f, indent=2)

    print(f"[OK] Saved {len(batch_jobs)} jobs -> {out_path}")
    for job in batch_jobs:
        summary = ", ".join(
            f"{s['proteinChain']['count']}x({len(s['proteinChain']['sequence'])} aa)"
            for s in job["sequences"]
        )
        print(f"  {job['name']}: {summary}")

    # Also copy to Windows Downloads folder if running under WSL2
    win_downloads = glob.glob("/mnt/c/Users/*/Downloads")
    for dl_dir in win_downloads:
        if os.access(dl_dir, os.W_OK):
            win_copy = os.path.join(dl_dir, "alphafoldserver_7targets_batch.json")
            shutil.copy2(out_path, win_copy)
            print(f"[OK] Copied to Windows Downloads -> {win_copy}")
            break


if __name__ == "__main__":
    main()
