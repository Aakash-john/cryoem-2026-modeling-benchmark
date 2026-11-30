"""Stage 8: Fast CPU-only symmetry-aware complex and per-chain evaluation for completed models."""

import os
import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser
from Bio.Data.IUPACData import protein_letters_3to1
from scipy.optimize import linear_sum_assignment


def three_to_one(resname):
    key = resname.strip().capitalize()
    return protein_letters_3to1.get(key, "X")


def extract_chains_ca(struct_path):
    parser = MMCIFParser(QUIET=True) if struct_path.endswith(".cif") else PDBParser(QUIET=True)
    structure = parser.get_structure("s", struct_path)
    model = next(structure.get_models())
    chains = {}
    for chain in model:
        coords, seq = [], []
        for res in chain:
            if res.id[0] == " " and "CA" in res:
                coords.append(res["CA"].get_coord())
                seq.append(three_to_one(res.get_resname()))
        if len(coords) >= 10:
            chains[chain.id] = {
                "seq": "".join(seq),
                "coords": np.asarray(coords, dtype=np.float64),
            }
    return chains


def align_sequences(seq_gt, seq_pr):
    n, m = len(seq_gt), len(seq_pr)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        g_ch = seq_gt[i - 1]
        for j in range(1, m + 1):
            match = dp[i - 1, j - 1] + (2 if g_ch == seq_pr[j - 1] else -1)
            gap1 = dp[i - 1, j] - 2
            gap2 = dp[i, j - 1] - 2
            dp[i, j] = max(match, gap1, gap2)

    i, j = n, m
    pairs = []
    while i > 0 and j > 0:
        score = dp[i, j]
        diag = dp[i - 1, j - 1] + (2 if seq_gt[i - 1] == seq_pr[j - 1] else -1)
        if score == diag:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif score == dp[i - 1, j] - 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return np.array([p[0] for p in pairs], dtype=int), np.array([p[1] for p in pairs], dtype=int)


def tm_superpose(gt_xyz, pr_xyz, l_target, n_iter=6):
    d0 = 1.24 * (max(l_target - 15, 1) ** (1.0 / 3.0)) - 1.8
    d0 = max(d0, 0.5)
    weights = np.ones(len(gt_xyz), dtype=np.float64)

    best_tm = -1.0
    best_R = np.eye(3)
    best_t = np.zeros(3)

    for _ in range(n_iter):
        w = weights / np.sum(weights)
        c_gt = np.sum(gt_xyz * w[:, None], axis=0)
        c_pr = np.sum(pr_xyz * w[:, None], axis=0)
        H = (pr_xyz - c_pr).T @ ((gt_xyz - c_gt) * w[:, None])
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t = c_gt - c_pr @ R.T

        aligned = pr_xyz @ R.T + t
        dists = np.linalg.norm(gt_xyz - aligned, axis=1)
        tm = float(np.sum(1.0 / (1.0 + (dists / d0) ** 2)) / l_target)
        if tm > best_tm:
            best_tm = tm
            best_R = R
            best_t = t
        weights = 1.0 / (1.0 + (dists / d0) ** 2)

    aligned_best = pr_xyz @ best_R.T + best_t
    rmsd = float(np.sqrt(np.mean(np.sum((gt_xyz - aligned_best) ** 2, axis=1))))
    return best_tm, rmsd, best_R, best_t


def evaluate_complex(gt_chains, pr_chains):
    gt_ids = list(gt_chains.keys())
    pr_ids = list(pr_chains.keys())
    l_total = sum(len(gt_chains[c]["coords"]) for c in gt_ids)

    pair_align = {}
    for g in gt_ids:
        for p in pr_ids:
            idx_g, idx_p = align_sequences(gt_chains[g]["seq"], pr_chains[p]["seq"])
            if len(idx_g) >= 10:
                pair_align[(g, p)] = (idx_g, idx_p)

    # Best single-chain score (mean across ground-truth chains)
    single_tms, single_rmsds = [], []
    for g in gt_ids:
        best_c_tm, best_c_rmsd = 0.0, 999.0
        for p in pr_ids:
            if (g, p) in pair_align:
                ig, ip = pair_align[(g, p)]
                tm, rmsd, _, _ = tm_superpose(gt_chains[g]["coords"][ig], pr_chains[p]["coords"][ip], len(gt_chains[g]["coords"]))
                if tm > best_c_tm:
                    best_c_tm, best_c_rmsd = tm, rmsd
        single_tms.append(best_c_tm)
        single_rmsds.append(best_c_rmsd)

    # Optimal complex chain-permutation search seeded by each chain-pair superposition
    best_complex_tm = -1.0
    best_complex_rmsd = 999.0

    for (g_seed, p_seed), (ig_s, ip_s) in pair_align.items():
        _, _, R_seed, t_seed = tm_superpose(
            gt_chains[g_seed]["coords"][ig_s],
            pr_chains[p_seed]["coords"][ip_s],
            len(gt_chains[g_seed]["coords"]),
        )
        cost = np.full((len(gt_ids), len(pr_ids)), 1e6, dtype=np.float64)
        for i, g in enumerate(gt_ids):
            for j, p in enumerate(pr_ids):
                if (g, p) in pair_align:
                    ig, ip = pair_align[(g, p)]
                    pr_moved = pr_chains[p]["coords"][ip] @ R_seed.T + t_seed
                    d = np.linalg.norm(gt_chains[g]["coords"][ig] - pr_moved, axis=1)
                    cost[i, j] = np.mean(d)

        row_ind, col_ind = linear_sum_assignment(cost)
        all_gt, all_pr = [], []
        for i, j in zip(row_ind, col_ind):
            g, p = gt_ids[i], pr_ids[j]
            if (g, p) in pair_align:
                ig, ip = pair_align[(g, p)]
                all_gt.append(gt_chains[g]["coords"][ig])
                all_pr.append(pr_chains[p]["coords"][ip])

        if all_gt:
            cat_gt = np.vstack(all_gt)
            cat_pr = np.vstack(all_pr)
            c_tm, c_rmsd, _, _ = tm_superpose(cat_gt, cat_pr, l_total)
            if c_tm > best_complex_tm:
                best_complex_tm = c_tm
                best_complex_rmsd = c_rmsd

    return {
        "sym_complex_rmsd_A": round(best_complex_rmsd, 3),
        "sym_complex_tm_score": round(best_complex_tm, 4),
        "mean_chain_rmsd_A": round(float(np.mean(single_rmsds)), 3),
        "mean_chain_tm_score": round(float(np.mean(single_tms)), 4),
    }


def main():
    root = "/home/john/mica_benchmark"
    df = pd.read_csv(os.path.join(root, "results", "completed_benchmark_targets.csv"))
    rows = []

    for _, r in df.iterrows():
        pid = r["pdb_id"].strip().upper()
        em_num = r["emdb_id"].replace("EMD-", "").strip()
        gt_path = None
        for dirpath, _, filenames in os.walk(os.path.join(root, "data_2026")):
            for fn in filenames:
                if fn.lower() in {f"{pid.lower()}.cif", f"{pid.lower()}.pdb"}:
                    gt_path = os.path.join(dirpath, fn)
                    break
            if gt_path:
                break
        if not gt_path:
            raise FileNotFoundError(f"No ground-truth .cif/.pdb found for {pid} under data_2026/")
        pr_path = os.path.join(root, "MICA", "output", f"{em_num}_{pid.lower()}_MICA_TempFree_all_atom_model.pdb")

        gt_chains = extract_chains_ca(gt_path)
        pr_chains = extract_chains_ca(pr_path)
        res = evaluate_complex(gt_chains, pr_chains)
        rows.append({
            "pdb_id": pid,
            "emdb_id": r["emdb_id"],
            "resolution_A": r["resolution_A"],
            "chains": len(gt_chains),
            "completeness_pct": r["completeness_pct"],
            "raw_rmsd_A": r["ca_rmsd_A"],
            "raw_tm": r["tm_score"],
            **res,
        })

    out_df = pd.DataFrame(rows).sort_values("resolution_A")
    out_csv = os.path.join(root, "results", "symmetry_aware_benchmark_2026.csv")
    out_df.to_csv(out_csv, index=False)

    print("=== SYMMETRY-AWARE COMPLEX & PER-CHAIN METRICS (n=7) ===")
    print(out_df.to_string(index=False))
    print("\n=== AGGREGATE SYMMETRY-AWARE SUMMARY ===")
    print(
        f"Mean Completeness: {out_df['completeness_pct'].mean():.2f}% | "
        f"Mean Complex TM-score: {out_df['sym_complex_tm_score'].mean():.4f} "
        f"(Median: {out_df['sym_complex_tm_score'].median():.4f}) | "
        f"Mean Single-Chain TM-score: {out_df['mean_chain_tm_score'].mean():.4f}"
    )
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
