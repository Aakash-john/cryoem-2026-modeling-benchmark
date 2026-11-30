import glob
import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import Align, PDB
from Bio.Data.IUPACData import protein_letters_3to1
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

REP_DIR = os.path.expanduser("~/cryoem_benchmark_report")
GT_CSV = os.path.join(REP_DIR, "01_ground_truth/targets_7.csv")
GT_STRUCT_DIR = os.path.join(REP_DIR, "01_ground_truth/structures")
FASTA_DIR = os.path.join(REP_DIR, "01_ground_truth/fasta_per_chain")
PRED_BASE = os.path.join(REP_DIR, "02_predictions")
OUT_EVAL = os.path.join(REP_DIR, "03_evaluation")
OUT_FIG = os.path.join(REP_DIR, "04_report_figures")

MODELS = [
    ("MICA_TempFree", "Template-Free"),
    ("ModelAngelo", "Template-Free"),
    ("EMProt", "Template-Free"),
    ("EModelX_AF", "AF3-Guided"),
    ("MICA_AF3", "AF3-Guided"),
]

PALETTE = {
    "MICA_TempFree": "#1b9e77",
    "ModelAngelo": "#d95f02",
    "EMProt": "#7570b3",
    "EModelX_AF": "#e7298a",
    "MICA_AF3": "#2b8cbe",
}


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


def extract_nonoverlapping_subchains(gt_seq, pr_seq, pr_coords):
    """Extract 1 or more non-overlapping subunit instances from a predicted chain
    (handles tools like EMProt that concatenate homomeric copies into one chain ID)."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -1.0

    used_mask = np.zeros(len(pr_seq), dtype=bool)
    instances = []
    min_cov = max(10, int(0.35 * len(gt_seq)))

    while True:
        # Mask already-assigned residue positions with 'X'
        masked_pr = "".join("X" if used_mask[k] else ch for k, ch in enumerate(pr_seq))
        aln = aligner.align(gt_seq, masked_pr)[0]
        ig, ip = [], []
        for (g0, g1), (p0, p1) in zip(*aln.aligned):
            for gi, pi in zip(range(g0, g1), range(p0, p1)):
                if not used_mask[pi] and masked_pr[pi] != "X":
                    ig.append(gi)
                    ip.append(pi)
        if len(ig) < min_cov:
            break
        used_mask[ip] = True
        instances.append((np.asarray(ig, dtype=int), np.asarray(ip, dtype=int)))
        if len(pr_seq) - used_mask.sum() < min_cov:
            break

    return instances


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


def evaluate_complex_subchain_aware(gt_chains, pr_chains):
    gt_ids = list(gt_chains.keys())
    l_total = sum(len(gt_chains[c]["coords"]) for c in gt_ids)

    # Expand predicted chains into non-overlapping subunit candidates per GT sequence
    # Deduplicate candidate coordinate blocks by centroid proximity (1.0 A)
    cand_units = []
    for p_cid, p_data in pr_chains.items():
        for g_cid in gt_ids:
            insts = extract_nonoverlapping_subchains(
                gt_chains[g_cid]["seq"], p_data["seq"], p_data["coords"]
            )
            for idx, (ig, ip) in enumerate(insts):
                sub_xyz = p_data["coords"][ip]
                cent = sub_xyz.mean(axis=0)
                is_dup = any(
                    len(u["coords"]) == len(sub_xyz) and np.linalg.norm(u["cent"] - cent) < 1.0
                    for u in cand_units
                )
                if not is_dup:
                    cand_units.append({
                        "uid": f"{p_cid}_{idx}_{len(cand_units)}",
                        "seq": "".join(p_data["seq"][k] for k in ip),
                        "coords": sub_xyz,
                        "cent": cent,
                    })

    if not cand_units:
        return {
            "Completeness_%": 0.0,
            "Sym_Complex_TM": 0.0,
            "Sym_Complex_RMSD_A": np.nan,
            "Mean_Chain_TM": 0.0,
            "Mean_Chain_RMSD_A": np.nan,
        }

    pair_align = {}
    for g in gt_ids:
        for u_idx, u in enumerate(cand_units):
            insts = extract_nonoverlapping_subchains(gt_chains[g]["seq"], u["seq"], u["coords"])
            if insts:
                pair_align[(g, u_idx)] = insts[0]

    single_tms, single_rmsds = [], []
    for g in gt_ids:
        best_c_tm, best_c_rmsd = 0.0, np.nan
        for u_idx, u in enumerate(cand_units):
            if (g, u_idx) in pair_align:
                ig, ip = pair_align[(g, u_idx)]
                tm, rmsd, _, _ = tm_superpose(
                    gt_chains[g]["coords"][ig],
                    u["coords"][ip],
                    len(gt_chains[g]["coords"]),
                )
                if tm > best_c_tm:
                    best_c_tm, best_c_rmsd = tm, rmsd
        single_tms.append(best_c_tm)
        if not np.isnan(best_c_rmsd):
            single_rmsds.append(best_c_rmsd)

    best_complex_tm, best_complex_rmsd, best_matched_res = -1.0, np.nan, 0
    for (g_seed, u_seed), (ig_s, ip_s) in pair_align.items():
        _, _, R_seed, t_seed = tm_superpose(
            gt_chains[g_seed]["coords"][ig_s],
            cand_units[u_seed]["coords"][ip_s],
            len(gt_chains[g_seed]["coords"]),
        )
        cost = np.full((len(gt_ids), len(cand_units)), 1e6, dtype=np.float64)
        for i, g in enumerate(gt_ids):
            for j, u in enumerate(cand_units):
                if (g, j) in pair_align:
                    ig, ip = pair_align[(g, j)]
                    pr_moved = u["coords"][ip] @ R_seed.T + t_seed
                    cost[i, j] = float(np.mean(np.linalg.norm(gt_chains[g]["coords"][ig] - pr_moved, axis=1)))

        row_ind, col_ind = linear_sum_assignment(cost)
        all_gt, all_pr = [], []
        for i, j in zip(row_ind, col_ind):
            if cost[i, j] < 1e5:
                ig, ip = pair_align[(gt_ids[i], j)]
                all_gt.append(gt_chains[gt_ids[i]]["coords"][ig])
                all_pr.append(cand_units[j]["coords"][ip])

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

    print("=== CHAIN DIAGNOSTICS FOR 10ED & 10ND ===")
    for pid in ["10ED", "10ND"]:
        gt_chains, _, _ = extract_chains_ca(find_struct(GT_STRUCT_DIR, pid))
        info = {cid: len(v["seq"]) for cid, v in gt_chains.items()}
        print(f"  {pid} GT chains: {info}")

    for _, trow in df_targets.iterrows():
        pid = trow["pdb_id"].strip().upper()
        emdb = trow["emdb_id"].strip()
        res_a = float(trow["resolution_A"])
        gt_p = find_struct(GT_STRUCT_DIR, pid)
        gt_chains, gt_xyz, gt_res = extract_chains_ca(gt_p)

        for model_name, category in MODELS:
            pr_p = find_struct(os.path.join(PRED_BASE, model_name), pid)
            pr_chains, pr_xyz, pr_res = extract_chains_ca(pr_p)
            comp_metrics = evaluate_complex_subchain_aware(gt_chains, pr_chains)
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
    df_all.to_csv(os.path.join(OUT_EVAL, "benchmark_5models_corrected_per_target.csv"), index=False)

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
    summary_all = (
        df_all.groupby(["Model", "Category"], sort=False, as_index=False)[metric_cols]
        .mean()
        .round(3)
    )
    summary_all.to_csv(os.path.join(OUT_EVAL, "benchmark_5models_corrected_summary.csv"), index=False)

    # Also compute mean across the 5 targets where all 5 models built complete assemblies
    df_5t = df_all[~df_all["PDB"].isin(["10ED", "10ND"])]
    summary_5t = (
        df_5t.groupby(["Model", "Category"], sort=False, as_index=False)[metric_cols]
        .mean()
        .round(3)
    )
    summary_5t.to_csv(os.path.join(OUT_EVAL, "benchmark_5models_5complete_targets_summary.csv"), index=False)

    print("\n=== CORRECTED PER-TARGET BENCHMARK (ALL 7 TARGETS) ===")
    print(df_all.to_string(index=False))
    print("\n=== CORRECTED AGGREGATE SUMMARY (ALL 7 TARGETS) ===")
    print(summary_all.to_string(index=False))
    print("\n=== AGGREGATE SUMMARY ON 5 COMPLETE-ASSEMBLY TARGETS (EXCL. 10ED/10ND) ===")
    print(summary_5t.to_string(index=False))

    # ---------------------------------------------------------
    # GENERATE PUBLICATION FIGURES (300 DPI)
    # ---------------------------------------------------------
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    model_order = [m[0] for m in MODELS]

    # Figure 1: 4-Panel Overall Comparison
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=300)
    panels = [
        ("Map_CA_Recall_3A_%", "Map-Frame Cα Recall @ 3.0 Å (%)", (0, 108)),
        ("Map_Seq_Recall_3A_%", "Map-Frame Sequence Recall @ 3.0 Å (%)", (0, 108)),
        ("Sym_Complex_TM", "Symmetry-Aware Complex TM-score", (0, 1.08)),
        ("Map_Mean_CA_Err_A", "Map-Frame Mean Cα Error (Å) [Lower = Better]", (0, 0.95)),
    ]
    for ax, (col, title, ylim) in zip(axes.flat, panels):
        sns.barplot(
            data=df_all, x="Model", y=col, order=model_order,
            palette=PALETTE, estimator=np.mean, errorbar=None, alpha=0.82, ax=ax
        )
        sns.stripplot(
            data=df_all, x="Model", y=col, order=model_order,
            color="#222222", size=6.5, jitter=0.12, ax=ax
        )
        for idx, m in enumerate(model_order):
            val = df_all[df_all["Model"] == m][col].mean()
            offset = ylim[1] * 0.02
            ax.text(idx, min(val + offset, ylim[1] * 0.95), f"{val:.2f}" if "%" in title else f"{val:.3f}",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_ylim(*ylim)
        ax.tick_params(axis="x", rotation=18)

    plt.suptitle("Cryo-EM Automated Atomic Modeling Benchmark (7 Targets, 2026 Release)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "Fig1_Overall_5Model_Comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 2: Resolution Dependence Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    df_all["Target_Label"] = df_all["PDB"] + "\n(" + df_all["Res_A"].map(lambda x: f"{x:.2f}Å") + ")"
    target_order = (
        df_all[["PDB", "Res_A", "Target_Label"]]
        .drop_duplicates()
        .sort_values("Res_A")["Target_Label"]
        .tolist()
    )

    for ax, (col, ylabel) in zip(
        axes,
        [("Map_CA_Recall_3A_%", "Map-Frame Cα Recall @ 3.0 Å (%)"),
         ("Sym_Complex_TM", "Symmetry-Aware Complex TM-score")],
    ):
        for m in model_order:
            sub = df_all[df_all["Model"] == m].sort_values("Res_A")
            ls = "--" if "AF" in m else "-"
            mk = "s" if "AF" in m else "o"
            ax.plot(
                sub["Target_Label"], sub[col],
                label=m, color=PALETTE[m], linestyle=ls, marker=mk, linewidth=2.2, markersize=7
            )
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_xlabel("Target PDB (Sorted High → Low Resolution)", fontweight="bold")
        ax.set_ylim(-3, 106 if "%" in ylabel else 1.06)
        ax.legend(frameon=True, fontsize=9.5, loc="lower left")

    plt.suptitle("Resolution Sensitivity Across Cryo-EM Targets (1.95 Å – 2.86 Å)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "Fig2_Resolution_Dependence.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 3: Per-Target Heatmaps (Cα Recall & Complex TM-score)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    piv_rec = df_all.pivot(index="Target_Label", columns="Model", values="Map_CA_Recall_3A_%").loc[target_order, model_order]
    piv_tm = df_all.pivot(index="Target_Label", columns="Model", values="Sym_Complex_TM").loc[target_order, model_order]

    sns.heatmap(piv_rec, annot=True, fmt=".1f", cmap="YlGnBu", vmin=50, vmax=100, cbar_kws={"label": "%"}, ax=axes[0])
    axes[0].set_title("Map-Frame Cα Recall @ 3.0 Å (%)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="x", rotation=20)

    sns.heatmap(piv_tm, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.4, vmax=1.0, cbar_kws={"label": "TM-score"}, ax=axes[1])
    axes[1].set_title("Symmetry-Aware Complex TM-score", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "Fig3_PerTarget_Heatmaps.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 4: Coordinate Precision vs. Sequence Recall Trade-off
    fig, ax = plt.subplots(figsize=(7.5, 5.8), dpi=300)
    for m in model_order:
        sub = df_all[df_all["Model"] == m]
        mk = "^" if "AF" in m else "o"
        ax.scatter(
            sub["Map_Mean_CA_Err_A"], sub["Map_Seq_Recall_3A_%"],
            label=m, color=PALETTE[m], marker=mk, s=95, edgecolors="black", linewidths=0.6, alpha=0.9
        )
    ax.set_xlabel("Map-Frame Mean Cα Error (Å)  [← Higher Backbone Precision]", fontweight="bold")
    ax.set_ylabel("Map-Frame Sequence Recall @ 3.0 Å (%)  [Higher = Better →]", fontweight="bold")
    ax.set_title("Backbone Precision vs. Sequence Assignment Trade-off", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "Fig4_Precision_vs_Sequence_Tradeoff.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n[OK] Saved 4 publication figures -> {OUT_FIG}")


if __name__ == "__main__":
    main()
