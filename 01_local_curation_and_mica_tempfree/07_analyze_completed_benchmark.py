"""Stage 7: Summarize and analyze completed MICA (AF3_struct_free) benchmark targets."""

import os
import pandas as pd


def main():
    root_dir = "/home/john/mica_benchmark"
    metrics_csv = os.path.join(root_dir, "results", "benchmark_metrics_2026.csv")
    out_targets_csv = os.path.join(root_dir, "results", "completed_benchmark_targets.csv")
    out_stats_csv = os.path.join(root_dir, "results", "completed_benchmark_stats.csv")
    out_fig = os.path.join(root_dir, "results", "mica_2026_benchmark_summary.png")

    df = pd.read_csv(metrics_csv)
    done = df[df["status"] == "EVALUATED"].copy().sort_values("resolution_A")

    if done.empty:
        print("No EVALUATED targets found in benchmark_metrics_2026.csv.")
        return

    # Classify fold-level vs. multimeric chain-order mismatch
    done["fold_class"] = done["tm_score"].apply(
        lambda x: "Correct global fold (TM >= 0.85)" if x >= 0.85 else "Chain-order / symmetry mismatch (TM < 0.85)"
    )

    done.to_csv(out_targets_csv, index=False)

    print("=== EVALUATED 2026 TARGETS (SORTED BY RESOLUTION) ===")
    cols = ["pdb_id", "emdb_id", "resolution_A", "gt_ca", "pred_ca", "completeness_pct", "ca_rmsd_A", "tm_score", "fold_class"]
    print(done[cols].to_string(index=False))

    high_tm = done[done["tm_score"] >= 0.85]
    stats_rows = [
        {
            "subset": f"All evaluated targets (n={len(done)})",
            "res_range_A": f"{done['resolution_A'].min():.2f}-{done['resolution_A'].max():.2f}",
            "mean_completeness_pct": round(done["completeness_pct"].mean(), 2),
            "median_completeness_pct": round(done["completeness_pct"].median(), 2),
            "mean_ca_rmsd_A": round(done["ca_rmsd_A"].mean(), 3),
            "median_ca_rmsd_A": round(done["ca_rmsd_A"].median(), 3),
            "mean_tm_score": round(done["tm_score"].mean(), 4),
            "median_tm_score": round(done["tm_score"].median(), 4),
        },
        {
            "subset": f"Correct global fold TM >= 0.85 (n={len(high_tm)})",
            "res_range_A": f"{high_tm['resolution_A'].min():.2f}-{high_tm['resolution_A'].max():.2f}",
            "mean_completeness_pct": round(high_tm["completeness_pct"].mean(), 2),
            "median_completeness_pct": round(high_tm["completeness_pct"].median(), 2),
            "mean_ca_rmsd_A": round(high_tm["ca_rmsd_A"].mean(), 3),
            "median_ca_rmsd_A": round(high_tm["ca_rmsd_A"].median(), 3),
            "mean_tm_score": round(high_tm["tm_score"].mean(), 4),
            "median_tm_score": round(high_tm["tm_score"].median(), 4),
        },
    ]
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(out_stats_csv, index=False)

    print("\n=== AGGREGATE BENCHMARK SUMMARY ===")
    print(stats_df.to_string(index=False))
    print(f"\nSaved per-target table -> {out_targets_csv}")
    print(f"Saved aggregate stats  -> {out_stats_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        # Panel A: Resolution vs TM-score
        colors = ["#1f77b4" if tm >= 0.85 else "#d62728" for tm in done["tm_score"]]
        axes[0].scatter(done["resolution_A"], done["tm_score"], c=colors, s=75, zorder=3)
        for _, r in done.iterrows():
            axes[0].annotate(r["pdb_id"], (r["resolution_A"], r["tm_score"]), xytext=(5, 4), textcoords="offset points", fontsize=9)
        axes[0].axhline(0.85, color="gray", linestyle="--", linewidth=1, label="TM = 0.85")
        axes[0].set_xlabel("Cryo-EM Map Resolution (Å)")
        axes[0].set_ylabel("TM-score")
        axes[0].set_title("MICA (AF3-free) TM-score vs. Resolution")
        axes[0].set_ylim(0, 1.08)
        axes[0].grid(True, alpha=0.3)

        # Panel B: Resolution vs Completeness
        axes[1].scatter(done["resolution_A"], done["completeness_pct"], c=colors, s=75, zorder=3)
        for _, r in done.iterrows():
            axes[1].annotate(r["pdb_id"], (r["resolution_A"], r["completeness_pct"]), xytext=(5, 4), textcoords="offset points", fontsize=9)
        axes[1].set_xlabel("Cryo-EM Map Resolution (Å)")
        axes[1].set_ylabel("Residue Completeness (%)")
        axes[1].set_title("MICA (AF3-free) Completeness vs. Resolution")
        axes[1].set_ylim(85, 102)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(out_fig, dpi=200)
        print(f"Saved summary plot     -> {out_fig}")
    except ImportError:
        print("matplotlib not installed; skipped PNG plot generation.")


if __name__ == "__main__":
    main()
