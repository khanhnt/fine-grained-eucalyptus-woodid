# Revision analyses

Scripts and result tables added for the revised manuscript. They use the split manifests in `../manifests/` and the checkpoints trained with `../train_benchmark.py`.

## Setup

```bash
pip install -r ../requirements.txt imagehash scipy pyyaml
```

1. Build the Split B folders with `../scripts/materialize_split.py`.
2. Put the 12 checkpoints in `../checkpoints/` as `{Model}_seed{seed}_best.pth`.
3. Put the *E. globulus* images (Cano Sáenz et al., 2022) in one folder.
4. Set the paths in `config.yaml`.

## Scripts

Run from this folder, in this order. Tables are written to `outputs/tables/`.

| Script | Purpose | Tables |
|---|---|---|
| `scripts/build_image_cache.py` | cache resized images | – |
| `scripts/02_predict_all.py` | logits and embeddings of all checkpoints (`cache/`) | – |
| `scripts/00_env_check.py` | check that the reported scores are reproduced | `repro_check` |
| `scripts/01_split_audit.py` | components of Split B, sensitivity to the pHash threshold | `component_summary`, `phash_threshold_sensitivity`, `splitA_pairs_le10` |
| `scripts/03_seed_consistency.py` | errors and confused species per seed | `errors_by_seed`, `error_pairs_by_seed`, `seed_agreement` |
| `scripts/04_calibration_ts.py` | calibration, OOD detection, rejection thresholds, temperature scaling | `calibration_all`, `calibration_bins_all`, `ood_all`, `threshold_rejection_all`, `gate_from_val` |
| `scripts/05_mcnemar.py` | paired tests between architectures | `mcnemar_pairs` |
| `scripts/06a_ood_forced_and_resolution.py` | forced predictions for *E. globulus*, image sizes | `ood_forced_all`, `resolution_by_class`, `cladocalyx_by_resolution` |
| `scripts/06b_resolution_control.py` | effect of pixel size on the predictions | `resolution_control`, `resolution_control_by_class` |
| `scripts/07_embedding_distances.py` | centroid distances and silhouette | `centroid_distances`, `silhouette` |
| `scripts/08_grouping_control.py` | control classifier for grouping and allocation | `control_paper_splits`, `control_grouping_factorial`, `splitA_pair_exposure` |
| `scripts/09_ci_gate_summary.py` | component-level bootstrap intervals, validation-based gate | `cluster_bootstrap_ci`, `gate_val95_and_temperature` |
| `scripts/10_series_exposure.py` | test errors by image series | `test_errors_by_exposure` |
| `scripts/11_similarity_comparison.py` | pHash compared with SSIM | `phash_vs_ssim_splitA` |
| `scripts/12_gpu_runs.py` | analysis of the additional training runs | `gpu_splitA_*`, `nols_*` |

`outputs/figures/splitA_15pairs.jpg` shows the 15 near-duplicate pairs that cross the partitions of Split A.

## Additional training runs

`gpu/run_additional_training.py` trains 27 models: Split A with and without the near-duplicate pairs (four architectures, three seeds) and ConvNeXt-Tiny on Split B without label smoothing (three seeds).

```bash
cd gpu
python run_additional_training.py --images ../../data --ood /path/to/Eucalyptus_globulus_external
```

`gpu/results/` holds the logits (`*.npz`), the per-epoch logs, the software versions, and summary tables. Checkpoints are not included.
