import glob
import os
import warnings
import numpy as np
import pandas as pd
from Bio import Align, PDB
from Bio.Data.IUPACData import protein_letters_3to1
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

REP_DIR = os.path.expanduser("~/cryoem_benchmark_report")
GT_CSV = os.path.join(REP_DIR, "01_ground_truth/targets_7.csv")
GT_STRUCT_DIR = os.path.join(REP_DIR, "01_ground_truth/structures")
PRED_BASE = os.path.join(REP_DIR, "02_predictions")
OUT_DIR = os.path.join(REP_DIR, "03_evaluation")

MODELS = [
    ("MICA_TempFree", "Template-Free"),
    ("ModelAngelo", "Template-Free"),
    ("EMProt", "Template-Free"),
    ("EModelX_AF", "AF3-Guided"),
    ("MICA_AF3", "AF3-Guided"),
]


def three_to_one(resname):
    return protein_letters_3to1.get(resname.strip().capitalize(), "X")


def extract_chains_ca(struct_path):
    parser = PDB.MMCIFParser(QUIET=True) if struct_path.lower().endswith(".cif") else PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("s", struct_path)
    model = next(structure.get_models())
    chains = {}
    all_coords, all_resnames = [], []
    for chain in model:
        coords, seq = [], []
        for res in chain:
            if res.id[0] == " " and "CA" in res:
                xyz = res["CA"].get_coord()
                coords.append(xyz)
                seq.append(three_to_one(res.get_resname()))
                all_coords.append(xyz)
                all_resnames.append(res.get_resname().strip().upper())
        if len(coords) >= 10:
            chains[chain.id] = {
                "seq": "".join(seq),
                "coords": np.asarray(coords, dtype=np.float64),
            }
    flat_xyz = np.asarray(all_coords, dtype=np.float64) if all_coords else np.empty((0, 3))
    return chains, flat_xyz, all_resnames


def align_sequences_fast(seq_gt, seq_pr):
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -2.0
    aln = aligner.align(seq_gt, seq_pr)[0]
    idx_g = [i for (g0, g1), _ in zip(*aln.aligned) for i in range(g0, g1)]
    idx_p = [j for _, (p0, p1) in zip(*aln.aligned) for j in range(p0, p1)]
    return np.asarray(idx_g, dtype=int), np.asarray(idx_p, dtype=int)


def tm_superpose(gt_xyz, pr_xyz, l_target, n_iter=6):
    d0 = max(1.24 * (max(l_target - 15, 1) ** (1.0 / 3.0)) - 1.8, 0.5)
    weights = np.ones(len(gt_xyz), dtype=np.float64)
    best_tm, best_R, best_t = -1.0, np.eye(3), np.zeros(3)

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
            best_tm, best_R, best_t = tm, R, t
        weights = 1.0 / (1.0 + (dists / d0) ** 2)

    aligned_best = pr_xyz @ best_R.T + best_t
    rmsd = float(np.sqrt(np.mean(np.sum((gt_xyz - aligned_best) ** 2, axis=1))))
    return best_tm, rmsd, best_R, best_t


def evaluate_complex(gt_chains, pr_chains):
    gt_ids = list(gt_chains.keys())
    pr_ids = list(pr_chains.keys())
    l_total = sum(len(gt_chains[c]["coords"]) for c in gt_ids)

    if not pr_ids:
        return {
            "Completeness_%": 0.0,
            "Sym_Complex_TM": 0.0,
            "Sym_Complex_RMSD_A": np.nan,
            "Mean_Chain_TM": 0.0,
            "Mean_Chain_RMSD_A": np.nan,
        }

    pair_align = {}
    for g in gt_ids:
        for p in pr_ids:
            ig, ip = align_sequences_fast(gt_chains[g]["seq"], pr_chains[p]["seq"])
            if len(ig) >= 10:
                pair_align[(g, p)] = (ig, ip)

    single_tms, single_rmsds = [], []
    for g in gt_ids:
        best_c_tm, best_c_rmsd = 0.0, np.nan
        for p in pr_ids:
            if (g, p) in pair_align:
                ig, ip = pair_align[(g, p)]
                tm, rmsd, _, _ = tm_superpose(
                    gt_chains[g]["coords"][ig],
                    pr_chains[p]["coords"][ip],
                    len(gt_chains[g]["coords"]),
                )
                if tm > best_c_tm:
                    best_c_tm, best_c_rmsd = tm, rmsd
        single_tms.append(best_c_tm)
        if not np.isnan(best_c_rmsd):
            single_rmsds.append(best_c_rmsd)

    best_complex_tm, best_complex_rmsd, best_matched_res = -1.0, np.nan, 0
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
                    cost[i, j] = float(np.mean(np.linalg.norm(gt_chains[g]["coords"][ig] - pr_moved, axis=1)))

        row_ind, col_ind = linear_sum_assignment(cost)
        all_gt, all_pr = [], []
        for i, j in zip(row_ind, col_ind):
            if cost[i, j] < 1e5:
                ig, ip = pair_align[(gt_ids[i], pr_ids[j])]
                all_gt.append(gt_chains[gt_ids[i]]["coords"][ig])
                all_pr.append(pr_chains[pr_ids[j]]["coords"][ip])

        if all_gt:
            cat_gt = np.vstack(all_gt)
            cat_pr = np.vstack(all_pr)
            c_tm, c_rmsd, _, _ = tm_superpose(cat_gt, cat_pr, l_total)
            if c_tm > best_complex_tm:
                best_complex_tm = c_tm
                best_complex_rmsd = c_rmsd
                best_matched_res = len(cat_gt)

    return {
        "Completeness_%": round(100.0 * best_matched_res / l_total, 2),
        "Sym_Complex_TM": round(max(best_complex_tm, 0.0), 4),
        "Sym_Complex_RMSD_A": round(best_complex_rmsd, 3) if not np.isnan(best_complex_rmsd) else np.nan,
        "Mean_Chain_TM": round(float(np.mean(single_tms)), 4),
        "Mean_Chain_RMSD_A": round(float(np.mean(single_rmsds)), 3) if single_rmsds else np.nan,
    }


def evaluate_map_frame(gt_xyz, gt_res, pr_xyz, pr_res):
    n_gt = len(gt_xyz)
    if len(pr_xyz) == 0:
        return {
            "Map_CA_Recall_3A_%": 0.0,
            "Map_CA_Prec_3A_%": 0.0,
            "Map_Seq_Recall_3A_%": 0.0,
            "Map_Mean_CA_Err_A": np.nan,
        }
    pr_tree = cKDTree(pr_xyz)
    gt_tree = cKDTree(gt_xyz)

    d_gt2pr, idx_gt2pr = pr_tree.query(gt_xyz, k=1)
    rec_mask = d_gt2pr <= 3.0
    ca_rec = 100.0 * rec_mask.mean()
    seq_hits = sum(1 for i, ok in enumerate(rec_mask) if ok and gt_res[i] == pr_res[idx_gt2pr[i]])
    seq_rec = 100.0 * seq_hits / n_gt
    mean_err = float(d_gt2pr[rec_mask].mean()) if rec_mask.any() else np.nan

    d_pr2gt, _ = gt_tree.query(pr_xyz, k=1)
    ca_prec = 100.0 * (d_pr2gt <= 3.0).mean()

    return {
        "Map_CA_Recall_3A_%": round(ca_rec, 2),
        "Map_CA_Prec_3A_%": round(ca_prec, 2),
        "Map_Seq_Recall_3A_%": round(seq_rec, 2),
        "Map_Mean_CA_Err_A": round(mean_err, 3) if not np.isnan(mean_err) else np.nan,
    }


def find_struct(folder, pid):
    hits = [
        p for p in glob.glob(os.path.join(folder, "*"))
        if pid.lower() in os.path.basename(p).lower() and p.lower().endswith((".cif", ".pdb"))
    ]
    return hits[0] if hits else None


def main():
    df_targets = pd.read_csv(GT_CSV).sort_values("resolution_A")
    rows = []

    for _, trow in df_targets.iterrows():
        pid = trow["pdb_id"].strip().upper()
        emdb = trow["emdb_id"].strip()
        res_a = float(trow["resolution_A"])
        gt_p = find_struct(GT_STRUCT_DIR, pid)
        gt_chains, gt_xyz, gt_res = extract_chains_ca(gt_p)

        for model_name, category in MODELS:
            pr_p = find_struct(os.path.join(PRED_BASE, model_name), pid)
            assert pr_p, f"Missing {pid} in {model_name}"
            pr_chains, pr_xyz, pr_res = extract_chains_ca(pr_p)

            comp_metrics = evaluate_complex(gt_chains, pr_chains)
            map_metrics = evaluate_map_frame(gt_xyz, gt_res, pr_xyz, pr_res)

            rows.append({
                "PDB": pid,
                "EMDB": emdb,
                "Res_A": res_a,
                "Chains": len(gt_chains),
                "GT_Res": len(gt_xyz),
                "Model": model_name,
                "Category": category,
                "Pred_Res": len(pr_xyz),
                **map_metrics,
                **comp_metrics,
            })

    df_all = pd.DataFrame(rows)
    all_csv = os.path.join(OUT_DIR, "benchmark_5models_per_target.csv")
    df_all.to_csv(all_csv, index=False)

    metric_cols = [
        "Map_CA_Recall_3A_%",
        "Map_CA_Prec_3A_%",
        "Map_Seq_Recall_3A_%",
        "Map_Mean_CA_Err_A",
        "Completeness_%",
        "Sym_Complex_TM",
        "Sym_Complex_RMSD_A",
        "Mean_Chain_TM",
        "Mean_Chain_RMSD_A",
    ]
    summary = (
        df_all.groupby(["Model", "Category"], sort=False, as_index=False)[metric_cols]
        .mean()
        .round(3)
    )
    sum_csv = os.path.join(OUT_DIR, "benchmark_5models_summary.csv")
    summary.to_csv(sum_csv, index=False)

    print("\n=== PER-TARGET 5-MODEL BENCHMARK (SORTED BY RESOLUTION) ===")
    print(df_all.to_string(index=False))
    print("\n=== AGGREGATE MEAN PERFORMANCE ACROSS ALL 7 TARGETS ===")
    print(summary.to_string(index=False))
    print(f"\nSaved -> {all_csv}\nSaved -> {sum_csv}")


if __name__ == "__main__":
    main()
