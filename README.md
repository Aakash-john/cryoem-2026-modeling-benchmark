# Automated Cryo-EM Atomic Model Building Benchmark (2026 Release)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](environment.yml)
[![Dataset DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24694337-1682D4.svg)](https://doi.org/10.5281/zenodo.24694337)

End-to-end, zero-leakage benchmark evaluating five automated cryo-EM atomic model-building pipelines—**`MICA_TempFree`**, **`ModelAngelo`**, **`EMProt`**, **`EModelX_AF`**, and **`MICA_AF3`**—alongside an unguided **`AF3_Standalone`** control across seven non-redundant macromolecular complexes released in **2026** (`1.95 Å – 2.86 Å`, 42 total structures).

---

## Key Findings

* **Highest Cross-Dataset Reliability (`MICA_TempFree`):** Achieved the highest 7-target mean symmetry-aware complex TM-score (**0.948**) and map-frame Cα recall (**96.54%**) with zero failed assemblies.
* **Tightest Backbone Centering & Sequence Assignment (`EMProt` & `ModelAngelo`):** *De novo* builders placed Cα atoms **>2× closer** to experimental density maxima (**0.252 Å** and **0.277 Å**) than AlphaFold 3-guided tools (**0.584–0.592 Å**), with **95.36%** and **94.95%** sequence recall @ `3.0 Å`.
* **Best Quaternary Assembly with Complete Priors (`MICA_AF3`):** Ranked first across complexes supplied with complete multi-chain AlphaFold 3 priors ($n = 5$, complex TM-score **0.964**, completeness **98.18%**), rescuing severe `AF3_Standalone` quaternary mis-assemblies on **`10WC`** (`+0.484` TM) and **`10OY`** (`+0.438` TM).
* **Critical Failure Modes:** Template-guided pipelines (`EModelX_AF`, `MICA_AF3`) traced 100% of supplied chains on partial-prior heterodimers (`10ED`, `10ND`) but omitted unrepresented partner subunits, whereas `EMProt` exhibited homomeric chain-boundary fusion on `10WC` (`TM = 0.207`) and `10BX` (`TM = 0.487`) despite >90% map-frame Cα recall.

---


### Visual Highlights

![Master 6-Model Benchmark Scorecard](figures/Fig1_Master_6Model_Heatmap.png)

![Cryo-EM Density Rescue of AlphaFold 3](figures/Fig4_AF3_Rescue_Comparison.png)

## Master Benchmark Scorecard

| Method | Paradigm | Map Cα Recall @ 3.0 Å | Map Cα Prec. @ 3.0 Å | Seq. Recall @ 3.0 Å | Mean Cα Error | Complex TM (All 7) | Complex TM (Complete 5) | T4 GPU Time / Target |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AF3_Standalone`** | Sequence-only control | — | — | — | — | 0.641 | 0.728 | — |
| **`MICA_TempFree`** | Template-free | **96.54%** | 97.4% | 93.6% | 0.545 Å | **0.948** | 0.950 | — |
| **`ModelAngelo`** | Template-free | 96.0% | 97.8% | 94.95% | 0.277 Å | 0.906 | 0.877 | — |
| **`EMProt`** | Template-free | 95.9% | 98.2% | **95.36%** | **0.252 Å** | 0.794 | 0.724 | 1067.4 s |
| **`EModelX_AF`** | AF3-guided | 78.6% *(96.2%)* | 98.2% | 76.6% | 0.592 Å | 0.784 | 0.959 | **300.9 s** |
| **`MICA_AF3`** | AF3-guided | 79.1% *(96.9%)* | **98.6%** | 77.5% | 0.584 Å | 0.788 | **0.964** | 781.7 s |

*(Values in parentheses for `EModelX_AF` and `MICA_AF3` denote map-frame Cα recall across the $n = 5$ complete-prior complexes excluding single-chain priors `10ED` and `10ND`.)*

---

## 2026 Zero-Leakage Benchmark Dataset

All targets were released between **May and October 2026** at nominal resolutions `< 3.0 Å` and deduplicated at `≤ 25%` sequence identity via `MMseqs2` (`79 → 31 → 12 → 7`):

| PDB ID | EMDB ID | Complex Name | Resolution | Ground-Truth Chains | AF3 Prior Input |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`10ED`** | EMD-75104 | Histidine kinase | 1.95 Å | `X:51aa; A:596aa` (647 aa) | `51aa (x1)` |
| **`10ND`** | EMD-75301 | VHH antibody E07 complex | 2.40 Å | `A:203aa; B:124aa` (327 aa) | `203aa (x1)` |
| **`10WC`** | EMD-75498 | KpSwz DUF4062 hexamer | 2.42 Å | `A–F: 6×172aa` (1,032 aa) | `172aa (x6)` |
| **`10AC`** | EMD-75023 | Outer membrane porin trimer | 2.47 Å | `A–C: 3×402aa` (1,206 aa) | `402aa (x3)` |
| **`10OY`** | EMD-75365 | Potassium channel TASK2 | 2.62 Å | `A:253aa; B:252aa; D:33aa` (538 aa) | `253aa (x1), 33aa (x1)` |
| **`10BX`** | EMD-75055 | Phosphatidylserine synthase | 2.80 Å | `C:356aa; A:356aa` (712 aa) | `356aa (x2)` |
| **`10UP`** | EMD-75471 | Transmembrane 6 superfamily 1 | 2.86 Å | `A:363aa; B:363aa` (726 aa) | `363aa (x2)` |

---

## Chronological Repository Structure

1. **`01_local_curation_and_mica_tempfree/`** — Local Linux/WSL2 scripts (`00`–`11`) for RCSB/EMDB querying, `MMseqs2` `≤25%` sequence clustering, map/CIF downloading, stoichiometry FASTA standardization, local `MICA_TempFree` (`AF3_struct_free`) execution, and Colab/AlphaFold Server input packaging.
2. **`02_colab_modelangelo/`** — Clean Google Colab T4 notebook (`Colab_ModelAngelo_Clean_Pipeline.ipynb`) implementing system-RAM check bypass, `.map → .mrc` symlinking, single-threaded CPU execution (`OMP_NUM_THREADS=1`), and Round-3/Round-1 model collection.
3. **`03_kaggle_emprot_emodelx_mica/`** — Clean Kaggle Dual-T4 GPU notebook (`Kaggle_DualT4_Benchmark_Clean_Pipeline.ipynb`) implementing 24-rotation octahedral rigid docking of `AF3_Standalone` priors, `PULCHRA` compilation, `superpose3d` compatibility patches, and parallel dual-GPU execution for `EMProt`, `EModelX_AF`, and `MICA_AF3`.
4. **`04_evaluation_and_figures/`** — Dual-frame evaluation (`evaluate_all_5_models.py`, `generate_final_report.py`) and stereochemistry/visualization scripts (`build_all_visuals_and_stereochem.py`).
5. **`results/`**, **`figures/`**, **`metadata/`** — Complete per-target and aggregate CSV tables, 300-DPI publication figures (`Fig1`–`Fig7`), and target manifests.

---

## Reproducing All Metrics & Figures

```bash
conda env create -f environment.yml
conda activate cryoem_eval

python 04_evaluation_and_figures/generate_final_report.py
python 04_evaluation_and_figures/build_all_visuals_and_stereochem.py
