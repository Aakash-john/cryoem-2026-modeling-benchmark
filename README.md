# Automated Cryo-EM Atomic Model Building Benchmark (2026 Release)

End-to-end benchmark evaluating `MICA_TempFree`, `ModelAngelo`, `EMProt`, `EModelX_AF`, `MICA_AF3`, and `AF3_Standalone` across 7 non-redundant 2026 cryo-EM targets (1.95-2.86 A).

## Chronological Pipeline
1. `01_local_curation_and_mica_tempfree/` - 2026 PDB/EMDB curation, MMseqs2 <=25% clustering, FASTA prep, and local MICA_TempFree.
2. `02_colab_modelangelo/` - Clean Google Colab T4 notebook for ModelAngelo.
3. `03_kaggle_emprot_emodelx_mica/` - Clean Kaggle Dual-T4 notebook for EMProt, EModelX_AF, and MICA_AF3.
4. `04_evaluation_and_figures/` - Dual-frame metrics, stereochemistry validation, and 300-DPI figure scripts.
5. `results/`, `figures/`, `metadata/` - Benchmark CSV tables, PNG plots, and target manifests.
