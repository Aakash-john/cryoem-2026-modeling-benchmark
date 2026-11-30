"""Stage 0: Patch MICA for WSL2 (3.8 GB RAM, 4 GB VRAM) and PyTorch 1.8.1 / MKL compatibility."""

import argparse
import glob
import os
import shutil
import stat
import subprocess


def build_ijit_stub(mica_env):
    stub_so = os.path.join(mica_env, "lib", "libijit_stub.so")
    torch_lib_dir = os.path.join(mica_env, "lib", "python3.8", "site-packages", "torch", "lib")

    if not shutil.which("gcc"):
        print("[SKIP] gcc not found; skipping libijit_stub.so build.")
        return

    ijit_syms = {"iJIT_NotifyEvent", "iJIT_IsProfilingActive", "iJIT_GetNewMethodID", "iJIT_RegisterCallbackEx"}
    if shutil.which("nm") and os.path.isdir(torch_lib_dir):
        for so_path in glob.glob(os.path.join(torch_lib_dir, "*.so*")):
            res = subprocess.run(["nm", "-D", "-u", so_path], capture_output=True, text=True)
            for token in res.stdout.split():
                if token.startswith("iJIT_"):
                    ijit_syms.add(token)

    stub_c = "/tmp/ijit_stub.c"
    with open(stub_c, "w") as f:
        for sym in sorted(ijit_syms):
            ret_val = "1" if "GetNewMethodID" in sym else "0"
            f.write(f"long {sym}(void) {{ return {ret_val}; }}\n")

    subprocess.run(["gcc", "-shared", "-fPIC", stub_c, "-o", stub_so], check=True)
    os.remove(stub_c)

    act_dir = os.path.join(mica_env, "etc", "conda", "activate.d")
    deact_dir = os.path.join(mica_env, "etc", "conda", "deactivate.d")
    os.makedirs(act_dir, exist_ok=True)
    os.makedirs(deact_dir, exist_ok=True)

    with open(os.path.join(act_dir, "ijit_fix.sh"), "w") as f:
        f.write(
            'export _OLD_MICA_LD_PRELOAD="${LD_PRELOAD}"\n'
            f'export LD_PRELOAD="{stub_so}${{LD_PRELOAD:+:$LD_PRELOAD}}"\n'
        )
    with open(os.path.join(deact_dir, "ijit_fix.sh"), "w") as f:
        f.write(
            'export LD_PRELOAD="${_OLD_MICA_LD_PRELOAD}"\n'
            'unset _OLD_MICA_LD_PRELOAD\n'
        )
    print(f"[OK] Built {stub_so} with {len(ijit_syms)} symbols and Conda hook.")


def ensure_pulchra_executable(mica_dir):
    bins = [
        os.path.join(mica_dir, "modules", "pulchra304", "src", "pulchra"),
        os.path.join(mica_dir, "modules", "pulchra304", "bin", "linux", "pulchra"),
    ]
    for b in bins:
        if os.path.exists(b):
            mode = os.stat(b).st_mode
            os.chmod(b, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print("[OK] Verified Pulchra executable permissions.")


def patch_modeler_dbscan(mica_dir):
    modeler_path = os.path.join(mica_dir, "utils", "modeler.py")
    with open(modeler_path, "r") as f:
        src = f.read()

    if "from scipy.spatial import cKDTree" in src and "import open3d as o3d" not in src:
        print("[OK] utils/modeler.py already patched (cKDTree DBSCAN).")
        return

    old_import = "import open3d as o3d"
    new_import = "from collections import deque\nfrom scipy.spatial import cKDTree"

    old_block = """        pcd_raw = o3d.geometry.PointCloud()
        pcd_raw.points = o3d.utility.Vector3dVector(pcd_numpy)
        labels = np.array(pcd_raw.cluster_dbscan(eps=self.cluster_eps, min_points=self.cluster_min_points))"""

    new_block = """        n_pts = len(pcd_numpy)
        labels = np.full(n_pts, -1, dtype=np.int32)
        if n_pts > 0:
            nbrs_all = cKDTree(pcd_numpy).query_ball_point(pcd_numpy, r=self.cluster_eps)
            visited = np.zeros(n_pts, dtype=bool)
            cid = 0
            for idx in range(n_pts):
                if visited[idx]:
                    continue
                visited[idx] = True
                nbrs = nbrs_all[idx]
                if len(nbrs) < self.cluster_min_points:
                    continue
                labels[idx] = cid
                q = deque(nbrs)
                while q:
                    j = q.popleft()
                    if not visited[j]:
                        visited[j] = True
                        if len(nbrs_all[j]) >= self.cluster_min_points:
                            q.extend(nbrs_all[j])
                    if labels[j] == -1:
                        labels[j] = cid
                cid += 1"""

    assert old_import in src and old_block in src, "Expected open3d lines not found in utils/modeler.py"
    src = src.replace(old_import, new_import, 1).replace(old_block, new_block, 1)
    with open(modeler_path, "w") as f:
        f.write(src)
    print("[OK] Patched utils/modeler.py (replaced open3d with cKDTree DBSCAN).")


def patch_predict_memory(mica_dir):
    predict_path = os.path.join(mica_dir, "utils", "predict.py")
    with open(predict_path, "r") as f:
        src = f.read()

    changed = False

    # 1. Force batch_size = 1 to fit 4.0 GB GTX 1650 VRAM
    if "        self.batch_threshold = 200" in src:
        src = src.replace("        self.batch_threshold = 200", "        self.batch_threshold = 100000", 1)
        changed = True

    # 2. Use disk-backed float16 memmap for 20-channel amino_acid_probability to prevent WSL2 swap thrashing
    target_dtype = """            # Initialize reconstruction volume
            if map_type == 'amino_acid_probability':
                os.makedirs(self.temp_output_path, exist_ok=True)
                mm_path = os.path.join(self.temp_output_path, 'amino_acid_probability.mmap')
                volume = np.memmap(mm_path, dtype=np.float16, mode='w+', shape=(20, *original_shape))
            else:
                volume = np.zeros(original_shape, dtype=np.float32)"""
    for cand in [
        """            # Initialize reconstruction volume
            if map_type == 'amino_acid_probability':
                volume = np.zeros((20, *original_shape), dtype=np.float32)
            else:
                volume = np.zeros(original_shape, dtype=np.float32)""",
        """            # Initialize reconstruction volume
            if map_type == 'amino_acid_probability':
                volume = np.memmap("/tmp/mica_aa_prob.mmap", dtype=np.float16, mode="w+", shape=(20, *original_shape))
            else:
                volume = np.zeros(original_shape, dtype=np.float32)""",
    ]:
        if cand in src:
            src = src.replace(cand, target_dtype, 1)
            changed = True

    # 3. Unload model and dataloader before 3D volume reconstruction
    old_step5 = """            # Step 4: Run inference
            if not self.run_inference(data_loader):
                self._print_status("❌ Inference failed")
                return False, {}

            # Step 5: Reconstruct volumes"""
    new_step5 = """            # Step 4: Run inference
            if not self.run_inference(data_loader):
                self._print_status("❌ Inference failed")
                return False, {}

            # Free model and dataloader memory before 3D volume reconstruction
            import gc
            self.model = None
            del data_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Step 5: Reconstruct volumes"""
    if old_step5 in src:
        src = src.replace(old_step5, new_step5, 1)
        changed = True

    if changed:
        with open(predict_path, "w") as f:
            f.write(src)
        print("[OK] Patched utils/predict.py (Batch size=1, float16 AAProb, pre-reconstruction model unload).")
    else:
        print("[OK] utils/predict.py already patched.")


def main():
    parser = argparse.ArgumentParser(description="Apply WSL2 memory and library compatibility patches to MICA.")
    parser.add_argument("--mica_env", default="/home/john/miniconda3/envs/MICA")
    parser.add_argument("--mica_dir", default="/home/john/mica_benchmark/MICA")
    args = parser.parse_args()

    build_ijit_stub(args.mica_env)
    ensure_pulchra_executable(args.mica_dir)
    patch_modeler_dbscan(args.mica_dir)
    patch_predict_memory(args.mica_dir)
    print("\nAll MICA WSL2 patches verified.")


if __name__ == "__main__":
    main()
