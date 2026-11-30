import glob
import os
import warnings
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns
from Bio import PDB
from Bio.PDB.Polypeptide import PPBuilder
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

REP_DIR = os.path.expanduser("~/cryoem_benchmark_report")
GT_STRUCT_DIR = os.path.join(REP_DIR, "01_ground_truth/structures")
PRED_BASE = os.path.join(REP_DIR, "02_predictions")
OUT_EVAL = os.path.join(REP_DIR, "03_evaluation")
OUT_FIG = os.path.join(REP_DIR, "04_report_figures")
os.makedirs(OUT_FIG, exist_ok=True)

MODELS = ["MICA_TempFree", "ModelAngelo", "EMProt", "EModelX_AF", "MICA_AF3"]
ALL6 = ["AF3_Standalone", "MICA_TempFree", "ModelAngelo", "EMProt", "EModelX_AF", "MICA_AF3"]
PALETTE = {
    "AF3_Standalone": "#666666",
    "MICA_TempFree": "#1b9e77",
    "ModelAngelo": "#d95f02",
    "EMProt": "#7570b3",
    "EModelX_AF": "#e7298a",
    "MICA_AF3": "#2b8cbe",
}

# ---------------------------------------------------------
# 1. CPU Stereochemical Validation Across All 35 Models
# ---------------------------------------------------------
cif_parser = PDB.MMCIFParser(QUIET=True)
pdb_parser = PDB.PDBParser(QUIET=True)
ppb = PPBuilder()

def eval_stereochem(struct_path):
    parser = cif_parser if struct_path.lower().endswith(".cif") else pdb_parser
    structure = parser.get_structure("s", struct_path)
    model = next(structure.get_models())

    # Ramachandran phi/psi favored check (general + Gly/Pro regions)
    favored, total_phi_psi = 0, 0
    for pp in ppb.build_peptides(model):
        phi_psi = pp.get_phi_psi_list()
        for idx, (phi, psi) in enumerate(phi_psi):
            if phi is None or psi is None:
                continue
            phi_d, psi_d = np.degrees(phi), np.degrees(psi)
            resname = pp[idx].get_resname().strip().upper()
            total_phi_psi += 1
            in_alpha = (-160 <= phi_d <= -35) and (-70 <= psi_d <= 35)
            in_beta = (-180 <= phi_d <= -45) and (75 <= psi_d <= 180)
            in_lalpha = (35 <= phi_d <= 110) and (-20 <= psi_d <= 75)
            if resname == "GLY":
                in_gly = (30 <= phi_d <= 180) and (-180 <= psi_d <= 180)
                if in_alpha or in_beta or in_lalpha or in_gly:
                    favored += 1
            elif in_alpha or in_beta or in_lalpha:
                favored += 1

    rama_fav_pct = 100.0 * favored / total_phi_psi if total_phi_psi > 0 else np.nan

    # Heavy-atom steric clashscore (< 2.2 A between non-adjacent residues)
    atom_xyz, res_uid = [], []
    ca_outliers, ca_links = 0, 0
    uid_counter = 0
    for ch in model:
        prev_ca = None
        for res in ch:
            if res.id[0] != " ":
                continue
            uid_counter += 1
            if "CA" in res:
                ca_xyz = res["CA"].get_coord()
                if prev_ca is not None:
                    d_ca = np.linalg.norm(ca_xyz - prev_ca)
                    if d_ca < 6.0:  # consecutive peptide link
                        ca_links += 1
                        if abs(d_ca - 3.80) > 0.35:
                            ca_outliers += 1
                prev_ca = ca_xyz
            for atom in res:
                if atom.element != "H":
                    atom_xyz.append(atom.get_coord())
                    res_uid.append(uid_counter)

    atom_xyz = np.asarray(atom_xyz, dtype=np.float64)
    res_uid = np.asarray(res_uid, dtype=int)
    tree = cKDTree(atom_xyz)
    pairs = tree.query_pairs(r=2.2)
    clashes = sum(1 for i, j in pairs if abs(res_uid[i] - res_uid[j]) > 1)
    clash_per_1000 = 1000.0 * clashes / max(len(atom_xyz), 1)
    ca_out_pct = 100.0 * ca_outliers / max(ca_links, 1)

    return round(rama_fav_pct, 2), round(clash_per_1000, 2), round(ca_out_pct, 2)

df_per = pd.read_csv(os.path.join(OUT_EVAL, "benchmark_5models_corrected_per_target.csv"))
stereo_rows = []
for _, r in df_per.iterrows():
    pid, m = r["PDB"], r["Model"]
    pr_p = [p for p in glob.glob(os.path.join(PRED_BASE, m, "*")) if pid.lower() in os.path.basename(p).lower()][0]
    rama, clash, ca_out = eval_stereochem(pr_p)
    stereo_rows.append({
        "PDB": pid, "Res_A": r["Res_A"], "Model": m,
        "Rama_Favored_%": rama, "Clashscore_per_1k": clash, "CA_Bond_Outlier_%": ca_out
    })

df_stereo = pd.DataFrame(stereo_rows)
df_stereo.to_csv(os.path.join(OUT_EVAL, "stereochemistry_validation_35models.csv"), index=False)
stereo_sum = df_stereo.groupby("Model", sort=False, as_index=False)[["Rama_Favored_%", "Clashscore_per_1k", "CA_Bond_Outlier_%"]].mean().round(2)
print("=== STEREOCHEMISTRY SUMMARY (35 MODELS) ===")
print(stereo_sum.to_string(index=False))

# Load remaining CSVs for visual rendering
df_master = pd.read_csv(os.path.join(OUT_EVAL, "master_6model_comparison.csv"))
df_5comp = pd.read_csv(os.path.join(OUT_EVAL, "benchmark_5models_5complete_targets_summary.csv"))
df_af3 = pd.read_csv(os.path.join(OUT_EVAL, "af3_standalone_and_confidences.csv"))
df_rt = pd.read_csv(os.path.join(OUT_EVAL, "runtime_comparison_t4.csv"))
df_sel = pd.read_csv(os.path.join(OUT_EVAL, "selected_7targets_map_rationale.csv"))
df_funnel = pd.read_csv(os.path.join(OUT_EVAL, "dataset_curation_funnel.csv"))

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)

# ---------------------------------------------------------
# FIG 1: Master 6-Model Scorecard Heatmap (Replaces Master CSV Table)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=300)
m_df = df_master.set_index("Model").loc[ALL6]
cols_show = [
    ("Map_CA_Recall_3A_%", "Map Cα Recall\n@ 3Å (%)", True),
    ("Map_CA_Prec_3A_%", "Map Cα Prec.\n@ 3Å (%)", True),
    ("Map_Seq_Recall_3A_%", "Sequence Recall\n@ 3Å (%)", True),
    ("Map_Mean_CA_Err_A", "Mean Cα Error\n(Å, Lower=Better)", False),
    ("Completeness_%", "Complex\nCompleteness (%)", True),
    ("Sym_Complex_TM", "Sym-Aware\nComplex TM", True),
    ("Mean_Chain_TM", "Single-Chain\nTM-Score", True),
    ("Mean_T4_Runtime_sec", "GPU Time\n(s, Lower=Better)", False),
]
raw_mat = np.zeros((len(ALL6), len(cols_show)))
norm_mat = np.zeros_like(raw_mat)
annot_mat = np.empty(raw_mat.shape, dtype=object)

for j, (col, _, higher_better) in enumerate(cols_show):
    vals = m_df[col].values.astype(float)
    raw_mat[:, j] = vals
    valid = vals[~np.isnan(vals)]
    vmin, vmax = valid.min(), valid.max()
    for i, v in enumerate(vals):
        if np.isnan(v):
            norm_mat[i, j] = np.nan
            annot_mat[i, j] = "N/A\n(No Map)"
        else:
            s = (v - vmin) / (vmax - vmin + 1e-9)
            norm_mat[i, j] = s if higher_better else (1.0 - s)
            if "%" in cols_show[j][1]:
                annot_mat[i, j] = f"{v:.1f}%"
            elif "TM" in cols_show[j][1]:
                annot_mat[i, j] = f"{v:.3f}"
            elif "Error" in cols_show[j][1]:
                annot_mat[i, j] = f"{v:.3f} Å"
            else:
                annot_mat[i, j] = f"{v:.0f} s"

sns.heatmap(
    norm_mat, annot=annot_mat, fmt="", cmap="RdYlGn", vmin=0.0, vmax=1.0,
    xticklabels=[c[1] for c in cols_show], yticklabels=ALL6,
    cbar_kws={"label": "Relative Performance Score (Green = Best, Red = Lowest)"},
    linewidths=1.2, linecolor="white", ax=ax, annot_kws={"fontweight": "bold", "fontsize": 9.5}
)
ax.set_facecolor("#eeeeee")
ax.set_title("Master 6-Model Benchmark Scorecard Across All 7 Cryo-EM Targets (2026 Release)", fontweight="bold", pad=12, fontsize=13)
plt.yticks(rotation=0, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig1_Master_6Model_Heatmap.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 2: All 7 Targets vs. 5 Complete-Prior Targets Comparison
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
c7 = df_master.set_index("Model").loc[MODELS].reset_index()
c5 = df_5comp.set_index("Model").loc[MODELS].reset_index()

for ax, (metric, title, ylim) in zip(
    axes,
    [("Sym_Complex_TM", "Symmetry-Aware Complex TM-Score", (0, 1.12)),
     ("Map_CA_Recall_3A_%", "Map-Frame Cα Backbone Recall @ 3.0 Å (%)", (0, 112))]
):
    x = np.arange(len(MODELS))
    w = 0.36
    b1 = ax.bar(x - w/2, c7[metric], width=w, label="All 7 Targets (Incl. 10ED & 10ND)", color="#8da0cb", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w/2, c5[metric], width=w, label="5 Complete-Prior Targets (Excl. 10ED & 10ND)", color="#1b9e77", edgecolor="black", linewidth=0.6)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + ylim[1]*0.015, f"{h:.3f}" if ylim[1] < 2 else f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, rotation=16, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8, loc="lower right")

plt.suptitle("Impact of Incomplete Input Stoichiometry (10ED & 10ND) on Aggregate Rankings", fontweight="bold", fontsize=13.5, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig2_All7_vs_Complete5_Bars.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 3: Per-Target Heatmaps (Map Cα Recall & Complex TM-Score)
# ---------------------------------------------------------
df_per["Target_Label"] = df_per["PDB"] + " (" + df_per["Res_A"].map(lambda v: f"{v:.2f}Å") + ")"
t_order = df_per[["PDB", "Res_A", "Target_Label"]].drop_duplicates().sort_values("Res_A")["Target_Label"].tolist()

fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=300)
piv_rec = df_per.pivot(index="Target_Label", columns="Model", values="Map_CA_Recall_3A_%").loc[t_order, MODELS]
piv_tm = df_per.pivot(index="Target_Label", columns="Model", values="Sym_Complex_TM").loc[t_order, MODELS]

sns.heatmap(piv_rec, annot=True, fmt=".1f", cmap="YlGnBu", vmin=40, vmax=100, cbar_kws={"label": "Recall (%)"}, linewidths=0.8, ax=axes[0], annot_kws={"fontweight": "bold"})
axes[0].set_title("Map-Frame Cα Recall @ 3.0 Å (%) by Target", fontweight="bold")
axes[0].set_xlabel("")
axes[0].set_ylabel("")
axes[0].tick_params(axis="x", rotation=18)

sns.heatmap(piv_tm, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.3, vmax=1.0, cbar_kws={"label": "TM-score"}, linewidths=0.8, ax=axes[1], annot_kws={"fontweight": "bold"})
axes[1].set_title("Symmetry-Aware Complex TM-Score by Target", fontweight="bold")
axes[1].set_xlabel("")
axes[1].set_ylabel("")
axes[1].tick_params(axis="x", rotation=18)

plt.suptitle("Target-by-Target Performance Matrix (Sorted High → Low Resolution)", fontweight="bold", fontsize=13.5, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig3_PerTarget_Heatmaps.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 4: Cryo-EM Map Rescue of AlphaFold 3 Mis-Assemblies
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=300)
pids = df_af3["PDB"].tolist()
x = np.arange(len(pids))
w = 0.26

af3_tms = df_af3["AF3_Sym_Complex_TM"].values
mica_af3_tms = [df_per[(df_per["PDB"] == p) & (df_per["Model"] == "MICA_AF3")]["Sym_Complex_TM"].values[0] for p in pids]
mica_tf_tms = [df_per[(df_per["PDB"] == p) & (df_per["Model"] == "MICA_TempFree")]["Sym_Complex_TM"].values[0] for p in pids]

ax.bar(x - w, af3_tms, width=w, label="AF3_Standalone (Sequence Only, No Map)", color="#7f7f7f", edgecolor="black", linewidth=0.6)
ax.bar(x, mica_af3_tms, width=w, label="MICA_AF3 (AF3 + Cryo-EM Map)", color="#2b8cbe", edgecolor="black", linewidth=0.6)
ax.bar(x + w, mica_tf_tms, width=w, label="MICA_TempFree (Cryo-EM Map Only, No AF3)", color="#1b9e77", edgecolor="black", linewidth=0.6)

# Annotate dramatic map rescues on 10WC and 10OY
for idx, p in enumerate(pids):
    delta = mica_af3_tms[idx] - af3_tms[idx]
    if delta > 0.2:
        ax.annotate(
            f"+{delta:.3f} TM\nMap Rescue!",
            xy=(x[idx], mica_af3_tms[idx]), xytext=(x[idx], min(mica_af3_tms[idx] + 0.13, 1.07)),
            ha="center", fontweight="bold", fontsize=9, color="#08519c",
            arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.4)
        )

xlabels = [f"{r['PDB']}\n({r['Res_A']:.2f}Å, ipTM={r['AF3_ipTM']:.2f})" if pd.notna(r['AF3_ipTM']) else f"{r['PDB']}\n({r['Res_A']:.2f}Å, 1-Chain)" for _, r in df_af3.iterrows()]
ax.set_xticks(x)
ax.set_xticklabels(xlabels, fontsize=9, fontweight="bold")
ax.set_ylim(0, 1.16)
ax.set_ylabel("Symmetry-Aware Complex TM-Score", fontweight="bold")
ax.set_title("How Cryo-EM Density Rescues Quaternary Mis-Assemblies from AlphaFold 3", fontweight="bold", fontsize=13)
ax.legend(frameon=True, loc="upper right", fontsize=9.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig4_AF3_Rescue_Comparison.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 5: Backbone Precision Trade-off & GPU Runtime Efficiency
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.3), dpi=300)

for m in MODELS:
    sub = df_per[df_per["Model"] == m]
    mk = "^" if "AF" in m else "o"
    axes[0].scatter(
        sub["Map_Mean_CA_Err_A"], sub["Map_Seq_Recall_3A_%"],
        label=m, color=PALETTE[m], marker=mk, s=95, edgecolors="black", linewidths=0.6, alpha=0.9
    )
axes[0].axvspan(0.10, 0.43, color="#1b9e77", alpha=0.08, label="De Novo High-Precision Zone (<0.43 Å)")
axes[0].set_xlabel("Map-Frame Mean Cα Error (Å) [← Tighter Density Centering]", fontweight="bold")
axes[0].set_ylabel("Map-Frame Sequence Recall @ 3.0 Å (%)", fontweight="bold")
axes[0].set_title("A. Backbone Precision vs. Sequence Recall", fontweight="bold")
axes[0].set_ylim(0, 106)
axes[0].legend(frameon=True, fontsize=8.3, loc="lower left")

rt_models = ["EModelX_AF", "MICA_AF3", "EMProt"]
rt_means = [df_rt[f"{m}_sec"].mean() for m in rt_models]
rt_stds = [df_rt[f"{m}_sec"].std() for m in rt_models]
bars = axes[1].bar(rt_models, rt_means, yerr=rt_stds, capsize=6, color=[PALETTE[m] for m in rt_models], edgecolor="black", linewidth=0.7, width=0.52)
for b, val in zip(bars, rt_means):
    axes[1].text(b.get_x() + b.get_width()/2, val + 140, f"{val:.1f} s\n({val/60:.1f} min)", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
axes[1].set_ylabel("Mean Wall-Clock Time per Target (s) [NVIDIA T4 GPU]", fontweight="bold")
axes[1].set_title("B. GPU Computational Throughput (Lower = Faster)", fontweight="bold")
axes[1].set_ylim(0, 1750)

plt.suptitle("Accuracy–Precision–Speed Engineering Trade-Offs", fontweight="bold", fontsize=13.5, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig5_Precision_and_Runtime_Tradeoffs.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 6: Stereochemical Geometry Heatmap (35 Models)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
piv_rama = df_stereo.pivot(index="PDB", columns="Model", values="Rama_Favored_%").loc[pids, MODELS]
piv_clash = df_stereo.pivot(index="PDB", columns="Model", values="Clashscore_per_1k").loc[pids, MODELS]

sns.heatmap(piv_rama, annot=True, fmt=".1f", cmap="YlGn", vmin=75, vmax=100, cbar_kws={"label": "Favored (%)"}, linewidths=0.8, ax=axes[0], annot_kws={"fontweight": "bold"})
axes[0].set_title("Ramachandran Favored Backbone Angles (%)", fontweight="bold")
axes[0].set_xlabel("")
axes[0].set_ylabel("")
axes[0].tick_params(axis="x", rotation=18)

sns.heatmap(piv_clash, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=35, cbar_kws={"label": "Clashes / 1k atoms"}, linewidths=0.8, ax=axes[1], annot_kws={"fontweight": "bold"})
axes[1].set_title("Steric Clashes (< 2.2 Å) per 1,000 Heavy Atoms [Lower = Better]", fontweight="bold")
axes[1].set_xlabel("")
axes[1].set_ylabel("")
axes[1].tick_params(axis="x", rotation=18)

plt.suptitle("Physical Stereochemistry Audit Across All 35 Predicted Structures", fontweight="bold", fontsize=13.5, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig6_Stereochemistry_Heatmap.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# FIG 7: Zero-Leakage 2026 Curation Funnel & Dataset Overview
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

stages = [
    "1. Initial 2026 EMDB/PDB Query\n(< 3.0 Å Single-Particle)",
    "2. Quality & Metadata Filter",
    "3. MMseqs2 Sequence Clustering\n(Non-Redundant Families)",
    "4. Stratified Candidate Pool",
    "5. Final Leakage-Free Benchmark\n(Verified Map + AF3 + GT)"
]
counts = [79, 79, 31, 12, 7]
colors_f = ["#bdd7e7", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]
y_pos = np.arange(len(stages))[::-1]

axes[0].barh(y_pos, counts, color=colors_f, edgecolor="black", height=0.58)
for y, c in zip(y_pos, counts):
    axes[0].text(c + 1.8, y, f"n = {c}", va="center", fontweight="bold", fontsize=10)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(stages, fontsize=9, fontweight="bold")
axes[0].set_xlim(0, 95)
axes[0].set_xlabel("Number of Cryo-EM Entries", fontweight="bold")
axes[0].set_title("A. Zero-Leakage 2026 Dataset Curation Funnel", fontweight="bold")

# Panel B: Target Resolution & Residue Size Visual Card
res_vals = df_sel["Res_A"].values
gt_sizes = [df_per[df_per["PDB"] == p]["GT_Res"].values[0] for p in df_sel["PDB"]]
t_names = [f"{r['PDB']} ({r['Annotation'][:22]})" for _, r in df_sel.iterrows()]
y2 = np.arange(len(t_names))[::-1]

bars2 = axes[1].barh(y2, res_vals, color="#1b9e77", edgecolor="black", height=0.55)
for y, res_v, sz in zip(y2, res_vals, gt_sizes):
    axes[1].text(res_v + 0.05, y, f"{res_v:.2f} Å  |  {sz} aa", va="center", fontweight="bold", fontsize=9)
axes[1].set_yticks(y2)
axes[1].set_yticklabels(t_names, fontsize=9, fontweight="bold")
axes[1].set_xlim(0, 3.85)
axes[1].set_xlabel("Nominal Cryo-EM Map Resolution (Å)", fontweight="bold")
axes[1].set_title("B. Final 7 Benchmark Complexes (May–Oct 2026)", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG, "Fig7_Curation_Funnel_and_Targets.png"), dpi=300, bbox_inches="tight")
plt.close()

print("\n[OK] Generated all 7 visual PNG figures ->", OUT_FIG)
