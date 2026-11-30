"""Stage 10: Package the 7 completed 2026 targets with tool-specific FASTAs for Google Colab."""

import os
import shutil
import tarfile
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser
from Bio.Data.IUPACData import protein_letters_3to1

TARGETS = ["10ED", "10ND", "10WC", "10AC", "10OY", "10BX", "10UP"]


def three_to_one(resname):
    return protein_letters_3to1.get(resname.strip().capitalize(), "X")


def get_gt_chains(struct_path):
    parser = MMCIFParser(QUIET=True) if struct_path.endswith(".cif") else PDBParser(QUIET=True)
    structure = parser.get_structure("s", struct_path)
    model = next(structure.get_models())
    chains = []
    for chain in model:
        seq = [three_to_one(r.get_resname()) for r in chain if r.id[0] == " " and "CA" in r]
        if len(seq) >= 10:
            chains.append((chain.id, "".join(seq)))
    return chains


def main():
    root = "/home/john/mica_benchmark"
    bundle_dir = os.path.join(root, "colab_7targets")
    if os.path.exists(bundle_dir):
        shutil.rmtree(bundle_dir)

    for sub in ["maps", "structures", "fasta_unique", "fasta_per_chain", "fasta_emodelx", "af3_jsons"]:
        os.makedirs(os.path.join(bundle_dir, sub), exist_ok=True)

    df = pd.read_csv(os.path.join(root, "results", "symmetry_aware_benchmark_2026.csv"))
    df = df[df["pdb_id"].isin(TARGETS)].copy()
    df.to_csv(os.path.join(bundle_dir, "targets_7.csv"), index=False)

    for _, r in df.iterrows():
        pid = r["pdb_id"].strip().upper()
        em_num = r["emdb_id"].replace("EMD-", "").strip()

        # 1. Copy density map
        src_map = os.path.join(root, "data_2026", "maps", f"emd_{em_num}.map")
        shutil.copy2(src_map, os.path.join(bundle_dir, "maps", f"emd_{em_num}.map"))

        # 2. Locate and copy ground-truth structure
        gt_path = None
        for dp, _, fns in os.walk(os.path.join(root, "data_2026")):
            for fn in fns:
                if fn.lower() in {f"{pid.lower()}.cif", f"{pid.lower()}.pdb"}:
                    gt_path = os.path.join(dp, fn)
                    break
            if gt_path:
                break
        shutil.copy2(gt_path, os.path.join(bundle_dir, "structures", os.path.basename(gt_path)))

        # 3. Copy AlphaFold3 JSON (for uploading to alphafoldserver.com)
        src_json = os.path.join(root, "af3_inputs", pid, f"{pid.lower()}.json")
        if os.path.exists(src_json):
            shutil.copy2(src_json, os.path.join(bundle_dir, "af3_jsons", f"{pid.lower()}.json"))

        # 4. Build stoichiometrically accurate FASTAs from ground-truth chains
        chains = get_gt_chains(gt_path)
        unique_groups = {}
        for cid, seq in chains:
            unique_groups.setdefault(seq, []).append(cid)

        # (a) Unique-only FASTA (for CryoAtom2)
        with open(os.path.join(bundle_dir, "fasta_unique", f"{pid}.fasta"), "w") as f:
            for idx, (seq, cids) in enumerate(unique_groups.items(), 1):
                f.write(f">{pid}_{idx}|chains_{'_'.join(cids)}\n{seq}\n")

        # (b) Per-chain-copy FASTA (for ModelAngelo)
        with open(os.path.join(bundle_dir, "fasta_per_chain", f"{pid}.fasta"), "w") as f:
            for cid, seq in chains:
                f.write(f">{pid}_{cid}\n{seq}\n")

        # (c) EModelX FASTA format (>name;copy_count;sequence)
        with open(os.path.join(bundle_dir, "fasta_emodelx", f"{pid}.fasta"), "w") as f:
            for idx, (seq, cids) in enumerate(unique_groups.items(), 1):
                f.write(f">{pid}_{idx};{len(cids)};{seq}\n")

    archive_path = os.path.join(root, "colab_7targets_bundle.tar.gz")
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(bundle_dir, arcname="colab_7targets")

    size_mb = os.path.getsize(archive_path) / (1024 * 1024)
    print(f"Created {archive_path} ({size_mb:.1f} MB) with maps, structures, AF3 JSONs, and tool-specific FASTAs.")


if __name__ == "__main__":
    main()
