"""Stage 9: Export clean Markdown report and updated symmetry-aware plot (CPU-only)."""

import os
import pandas as pd


def df_to_md(df):
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + rows)


def main():
    root = "/home/john/mica_benchmark"
    sym_csv = os.path.join(root, "results", "symmetry_aware_benchmark_2026.csv")
    md_out = os.path.join(root, "results", "MICA_2026_Benchmark_Report.md")
    fig_out = os.path.join(root, "results", "mica_2026_symmetry_aware_summary.png")

    df = pd.read_csv(sym_csv).sort_values("resolution_A")

    lines = [
        "# MICA (AF3_struct_free) Benchmark on 2026 Cryo-EM Structures (n = 7)",
        "",
        "## Aggregate Performance (Symmetry-Aware)",
        f"- **Targets evaluated:** {len(df)} non-redundant 2026 cryo-EM entries ({df['resolution_A'].min():.2f}–{df['resolution_A'].max():.2f} Å)",
        f"- **Completeness:** {df['completeness_pct'].mean():.2f}% mean ({df['completeness_pct'].median():.2f}% median)",
        f"- **Complex Cα RMSD:** {df['sym_complex_rmsd_A'].mean():.3f} Å mean ({df['sym_complex_rmsd_A'].median():.3f} Å median)",
        f"- **Complex TM-score:** {df['sym_complex_tm_score'].mean():.4f} mean ({df['sym_complex_tm_score'].median():.4f} median)",
        f"- **Single-Chain Cα RMSD:** {df['mean_chain_rmsd_A'].mean():.3f} Å mean ({df['mean_chain_rmsd_A'].median():.3f} Å median)",
        f"- **Single-Chain TM-score:** {df['mean_chain_tm_score'].mean():.4f} mean ({df['mean_chain_tm_score'].median():.4f} median)",
        "",
        "## Per-Target Results",
        "",
        df_to_md(df),
        "",
    ]

    with open(md_out, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved Markdown report -> {md_out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

        axes[0].scatter(df["resolution_A"], df["raw_tm"], color="#999999", marker="x", s=65, label="Fixed chain ID")
        axes[0].scatter(df["resolution_A"], df["sym_complex_tm_score"], color="#1f77b4", s=75, zorder=3, label="Symmetry-aware")
        for _, r in df.iterrows():
            axes[0].annotate(r["pdb_id"], (r["resolution_A"], r["sym_complex_tm_score"]), xytext=(5, 4), textcoords="offset points", fontsize=9)
        axes[0].set_xlabel("Cryo-EM Map Resolution (Å)")
        axes[0].set_ylabel("Complex TM-score")
        axes[0].set_title("Complex TM-score vs. Resolution")
        axes[0].set_ylim(0, 1.08)
        axes[0].legend(loc="lower left")
        axes[0].grid(True, alpha=0.3)

        axes[1].scatter(df["resolution_A"], df["sym_complex_rmsd_A"], color="#2ca02c", s=75, zorder=3)
        for _, r in df.iterrows():
            axes[1].annotate(r["pdb_id"], (r["resolution_A"], r["sym_complex_rmsd_A"]), xytext=(5, 4), textcoords="offset points", fontsize=9)
        axes[1].set_xlabel("Cryo-EM Map Resolution (Å)")
        axes[1].set_ylabel("Symmetry-Aware Complex Cα RMSD (Å)")
        axes[1].set_title("Complex Cα RMSD vs. Resolution")
        axes[1].set_ylim(0, 5.6)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(fig_out, dpi=200)
        print(f"Saved updated plot    -> {fig_out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
