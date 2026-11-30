"""Stage 3: Fetch EMDB contour levels and download cryo-EM maps + ground-truth PDB/CIF structures."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import os
import shutil
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def make_session():
    sess = requests.Session()
    retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def fetch_target(row_dict, maps_dir, pdbs_dir):
    sess = make_session()
    pid = row_dict["pdb_id"].strip()
    emdb_id = row_dict["emdb_id"].strip()
    em_num = emdb_id.replace("EMD-", "").strip()

    contour = None
    try:
        r_em = sess.get(f"https://www.ebi.ac.uk/emdb/api/entry/{emdb_id}", timeout=(6, 12))
        if r_em.status_code == 200:
            c_list = r_em.json().get("map", {}).get("contour_list", {}).get("contour", [])
            if isinstance(c_list, list) and c_list:
                contour = c_list[0].get("level")
    except Exception:
        pass

    map_gz = os.path.join(maps_dir, f"emd_{em_num}.map.gz")
    map_out = os.path.join(maps_dir, f"emd_{em_num}.map")
    map_url = f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{em_num}/map/emd_{em_num}.map.gz"
    if not os.path.exists(map_out) or os.path.getsize(map_out) == 0:
        with sess.get(map_url, stream=True, timeout=(8, 60)) as r_map:
            r_map.raise_for_status()
            with open(map_gz, "wb") as f:
                for chunk in r_map.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        with gzip.open(map_gz, "rb") as f_in, open(map_out, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(map_gz)

    pdb_file = os.path.join(pdbs_dir, f"{pid.lower()}.pdb")
    cif_file = os.path.join(pdbs_dir, f"{pid.lower()}.cif")
    if os.path.exists(pdb_file) and os.path.getsize(pdb_file) > 500:
        gt_path, gt_fmt = pdb_file, "PDB"
    elif os.path.exists(cif_file) and os.path.getsize(cif_file) > 500:
        gt_path, gt_fmt = cif_file, "CIF"
    else:
        r_pdb = sess.get(f"https://files.rcsb.org/download/{pid.upper()}.pdb", timeout=(8, 20))
        if r_pdb.status_code == 200 and len(r_pdb.text) > 500:
            with open(pdb_file, "w") as f:
                f.write(r_pdb.text)
            gt_path, gt_fmt = pdb_file, "PDB"
        else:
            r_cif = sess.get(f"https://files.rcsb.org/download/{pid.upper()}.cif", timeout=(8, 30))
            r_cif.raise_for_status()
            with open(cif_file, "w") as f:
                f.write(r_cif.text)
            gt_path, gt_fmt = cif_file, "CIF"

    out = dict(row_dict)
    out["recommended_contour"] = contour
    out["gt_structure_path"] = gt_path
    out["gt_format"] = gt_fmt
    return out


def main():
    parser = argparse.ArgumentParser(description="Download maps and reference structures for top N targets.")
    parser.add_argument("--base_dir", default="/home/john/mica_benchmark/data_2026")
    parser.add_argument("--top_n", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    maps_dir = os.path.join(args.base_dir, "maps")
    pdbs_dir = os.path.join(args.base_dir, "pdbs")
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(pdbs_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(args.base_dir, "nonredundant_2026.csv"))
    sel = df[df["complete_entry"] == True].sort_values("resolution_A").head(args.top_n)

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_target, rec, maps_dir, pdbs_dir) for rec in sel.to_dict(orient="records")]
        for fut in as_completed(futs):
            row = fut.result()
            results.append(row)
            print(f"[{row['pdb_id']} / {row['emdb_id']}] Format: {row['gt_format']} | Contour: {row['recommended_contour']}")

    out_csv = os.path.join(args.base_dir, "benchmark_targets_final.csv")
    pd.DataFrame(results).sort_values("resolution_A").to_csv(out_csv, index=False)
    print(f"Saved final benchmark table -> {out_csv}")


if __name__ == "__main__":
    main()
