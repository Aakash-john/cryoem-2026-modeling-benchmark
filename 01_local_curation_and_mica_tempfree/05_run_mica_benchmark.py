"""Stage 5: Batch-run MICA structure modeling across all benchmark targets with WSL2-safe resource limits."""

import argparse
import os
import shutil
import subprocess
import time
import pandas as pd


def get_expected_output(mica_dir, em_num, pid, protocol):
    suffix = "MICA_TempFree_all_atom_model.pdb" if protocol == "AF3_struct_free" else "MICA_all_atom_model.pdb"
    return os.path.join(mica_dir, "output", f"{em_num}_{pid.lower()}_{suffix}")


def cleanup_temp_files(target_in_dir):
    grids_dir = os.path.join(target_in_dir, "grids")
    norm_map = os.path.join(target_in_dir, "resampled_normalized_map.mrc")
    if os.path.exists(grids_dir):
        shutil.rmtree(grids_dir, ignore_errors=True)
    if os.path.exists(norm_map):
        os.remove(norm_map)


def main():
    parser = argparse.ArgumentParser(description="Run MICA inference across benchmark targets.")
    parser.add_argument("--root_dir", default="/home/john/mica_benchmark")
    parser.add_argument("--mica_py", default="/home/john/miniconda3/envs/MICA/bin/python")
    parser.add_argument("--protocol", default="AF3_struct_free", choices=["AF3_struct_free", "AF3_struct"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mul_proc_num", type=int, default=2, help="Limit CPU workers for WSL2 3.8GB RAM safety")
    parser.add_argument("--targets", nargs="*", default=None, help="Optional list of PDB IDs to run (e.g., 10ED 10ZL)")
    parser.add_argument("--force", action="store_true", help="Re-run even if output PDB already exists")
    args = parser.parse_args()

    mica_dir = os.path.join(args.root_dir, "MICA")
    targets_csv = os.path.join(args.root_dir, "data_2026", "benchmark_targets_final.csv")
    maps_dir = os.path.join(args.root_dir, "data_2026", "maps")
    af3_root = os.path.join(args.root_dir, "af3_inputs")
    results_dir = os.path.join(args.root_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    summary_csv = os.path.join(results_dir, "mica_execution_summary.csv")

    run_env = os.environ.copy()
    stub_so = "/home/john/miniconda3/envs/MICA/lib/libijit_stub.so"
    if os.path.exists(stub_so) and stub_so not in run_env.get("LD_PRELOAD", ""):
        prev = run_env.get("LD_PRELOAD", "")
        run_env["LD_PRELOAD"] = f"{stub_so}:{prev}" if prev else stub_so

    df = pd.read_csv(targets_csv)
    if args.targets:
        order = [t.upper() for t in args.targets]
        df = df[df["pdb_id"].str.upper().isin(order)].copy()
        df["_order"] = df["pdb_id"].str.upper().map({t: i for i, t in enumerate(order)})
        df = df.sort_values("_order").drop(columns=["_order"])

    summary_rows = []
    for _, row in df.iterrows():
        pid = row["pdb_id"].strip().upper()
        em_num = row["emdb_id"].replace("EMD-", "").strip()
        res_a = row["resolution_A"]
        expected_pdb = get_expected_output(mica_dir, em_num, pid, args.protocol)
        target_in_dir = os.path.join(mica_dir, "input", em_num)

        if os.path.exists(expected_pdb) and os.path.getsize(expected_pdb) > 1000 and not args.force:
            print(f"[{pid} / EMD-{em_num}] SKIPPED (already exists: {os.path.basename(expected_pdb)})")
            summary_rows.append({
                "pdb_id": pid,
                "emdb_id": f"EMD-{em_num}",
                "resolution_A": res_a,
                "protocol": args.protocol,
                "status": "SKIPPED_EXISTS",
                "runtime_sec": 0.0,
                "output_pdb": expected_pdb,
            })
            pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
            continue

        cleanup_temp_files(target_in_dir)
        af3_res_dir = os.path.join(target_in_dir, "AF3_results")
        os.makedirs(af3_res_dir, exist_ok=True)

        src_map = os.path.join(maps_dir, f"emd_{em_num}.map")
        dst_map = os.path.join(target_in_dir, f"emd_{em_num}.map")
        if not os.path.exists(dst_map):
            os.symlink(src_map, dst_map)

        src_fa = os.path.join(af3_root, pid, f"{pid.lower()}.fasta")
        dst_fa = os.path.join(target_in_dir, f"{pid.lower()}.fasta")
        shutil.copy2(src_fa, dst_fa)

        cmd = [
            args.mica_py, "run.py",
            "--protocol", args.protocol,
            "-m", f"input/{em_num}/emd_{em_num}.map",
            "-f", f"input/{em_num}/{pid.lower()}.fasta",
            "-a", f"input/{em_num}/AF3_results",
            "--run_pulchra",
            "-p", "modules/pulchra304/src/pulchra",
            "--device", args.device,
            "--mul_proc_num", str(args.mul_proc_num),
        ]

        print(f"\n=== Running MICA [{pid} / EMD-{em_num} | {res_a} A | {args.protocol}] ===")
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=mica_dir, env=run_env)
        elapsed = round(time.time() - t0, 2)

        ok = proc.returncode == 0 and os.path.exists(expected_pdb) and os.path.getsize(expected_pdb) > 1000
        if not ok:
            cleanup_temp_files(target_in_dir)
        status = "COMPLETED" if ok else f"FAILED_RC_{proc.returncode}"
        print(f"=== Finished [{pid}]: {status} in {elapsed}s ===")

        summary_rows.append({
            "pdb_id": pid,
            "emdb_id": f"EMD-{em_num}",
            "resolution_A": res_a,
            "protocol": args.protocol,
            "status": status,
            "runtime_sec": elapsed,
            "output_pdb": expected_pdb if ok else "",
        })
        pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    print(f"\nExecution summary saved to: {summary_csv}")


if __name__ == "__main__":
    main()
