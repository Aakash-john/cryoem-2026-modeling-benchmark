"""Stage 6: Evaluate predicted MICA all-atom structures against ground-truth PDB/CIF models."""

import argparse
import os
import warnings
import numpy as np
import pandas as pd
from Bio import Align, PDB
from Bio.SeqUtils import seq1

warnings.filterwarnings("ignore")


def extract_ca_chains(struct_path):
    parser = PDB.MMCIFParser(QUIET=True) if struct_path.lower().endswith(".cif") else PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("s", struct_path)
    model = next(structure.get_models())
    chains = {}
    for chain in model:
        coords, seq_chars = [], []
        for res in chain:
            if PDB.is_aa(res, standard=True) and "CA" in res:
                coords.append(res["CA"].get_coord())
                seq_chars.append(seq1(res.get_resname()))
        if coords:
            chains[chain.id] = ("".join(seq_chars), np.array(coords, dtype=np.float64))
    return chains


def kabsch_rmsd_and_tm(pred_ca, ref_ca, target_len):
    n = len(ref_ca)
    if n < 3:
        return np.nan, np.nan
    pred_c = pred_ca - pred_ca.mean(axis=0)
    ref_c = ref_ca - ref_ca.mean(axis=0)
    H = pred_c.T @ ref_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = pred_c @ R.T
    dists = np.linalg.norm(aligned - ref_c, axis=1)
    rmsd = float(np.sqrt(np.mean(dists ** 2)))
    d0 = 1.24 * ((target_len - 15) ** (1.0 / 3.0)) - 1.8 if target_len > 21 else 0.5
    tm = float(np.sum(1.0 / (1.0 + (dists / d0) ** 2)) / target_len)
    return round(rmsd, 3), round(tm, 4)


def evaluate_pair(pred_path, gt_path):
    gt_chains = extract_ca_chains(gt_path)
    pred_chains = extract_ca_chains(pred_path)
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5

    total_gt_res = sum(len(v[0]) for v in gt_chains.values())
    total_pred_res = sum(len(v[0]) for v in pred_chains.values())

    matched_pred, matched_gt = [], []
    used_pred = set()
    for gt_cid, (gt_seq, gt_coords) in gt_chains.items():
        best_score, best_pid, best_aln = -1e9, None, None
        for p_cid, (p_seq, _) in pred_chains.items():
            if p_cid in used_pred:
                continue
            aln = aligner.align(gt_seq, p_seq)[0]
            if aln.score > best_score:
                best_score, best_pid, best_aln = aln.score, p_cid, aln
        if best_pid is not None:
            used_pred.add(best_pid)
            _, p_coords = pred_chains[best_pid]
            for (g0, g1), (p0, p1) in zip(*best_aln.aligned):
                for gi, pi in zip(range(g0, g1), range(p0, p1)):
                    matched_gt.append(gt_coords[gi])
                    matched_pred.append(p_coords[pi])

    if len(matched_gt) < 3:
        return total_gt_res, total_pred_res, 0.0, np.nan, np.nan

    matched_gt = np.array(matched_gt)
    matched_pred = np.array(matched_pred)
    completeness = round(100.0 * len(matched_gt) / total_gt_res, 2)
    rmsd, tm = kabsch_rmsd_and_tm(matched_pred, matched_gt, total_gt_res)
    return total_gt_res, total_pred_res, completeness, rmsd, tm


def main():
    parser = argparse.ArgumentParser(description="Evaluate MICA predictions against 2026 ground-truth structures.")
    parser.add_argument("--root_dir", default="/home/john/mica_benchmark")
    parser.add_argument("--protocol", default="AF3_struct_free")
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(args.root_dir, "data_2026", "benchmark_targets_final.csv"))
    out_dir = os.path.join(args.root_dir, "MICA", "output")
    suffix = "MICA_TempFree_all_atom_model.pdb" if args.protocol == "AF3_struct_free" else "MICA_all_atom_model.pdb"

    metrics = []
    for _, row in df.iterrows():
        pid = row["pdb_id"].strip().upper()
        em_num = row["emdb_id"].replace("EMD-", "").strip()
        pred_pdb = os.path.join(out_dir, f"{em_num}_{pid.lower()}_{suffix}")
        if not os.path.exists(pred_pdb):
            metrics.append({
                "pdb_id": pid, "emdb_id": f"EMD-{em_num}", "resolution_A": row["resolution_A"],
                "status": "PENDING", "gt_ca": np.nan, "pred_ca": np.nan,
                "completeness_pct": np.nan, "ca_rmsd_A": np.nan, "tm_score": np.nan,
            })
            continue

        gt_ca, pred_ca, comp, rmsd, tm = evaluate_pair(pred_pdb, row["gt_structure_path"])
        metrics.append({
            "pdb_id": pid, "emdb_id": f"EMD-{em_num}", "resolution_A": row["resolution_A"],
            "status": "EVALUATED", "gt_ca": gt_ca, "pred_ca": pred_ca,
            "completeness_pct": comp, "ca_rmsd_A": rmsd, "tm_score": tm,
        })

    res_df = pd.DataFrame(metrics)
    metrics_csv = os.path.join(args.root_dir, "results", "benchmark_metrics_2026.csv")
    res_df.to_csv(metrics_csv, index=False)
    print(res_df.to_string(index=False))
    print(f"\nSaved evaluation metrics -> {metrics_csv}")


if __name__ == "__main__":
    main()
