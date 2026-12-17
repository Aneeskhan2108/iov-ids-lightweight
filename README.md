# Lightweight detection of Sybil and CAM tampering attacks in the Internet of Vehicles

Code and per-run result files for the article

> A. Khan, A. Khattak, A. H. Afridi and M. Ramzan, "Lightweight Detection of Sybil and CAM Tampering
> Attacks in the Internet of Vehicles: Per-Attack Analysis, Receiver-View Evaluation and
> Latency-Aware Model Selection" (manuscript in preparation, 2026).

## Contents

| Path | What it is |
|---|---|
| `code/ids_pipeline.py` | The whole experiment as one script (cell markers `# %%`). |
| `code/ids_pipeline.ipynb` | The same code as a Jupyter notebook, without outputs. |
| `results/oracle_view/` | Result files of the run with one stream per physical sender (`IDS_STREAM=sender_id`). |
| `results/receiver_view/` | Result files of the run with one stream per pseudonym (`IDS_STREAM=pseudo_id`). |
| `requirements.txt` | Package versions of the reported runs. |

## Result files (each exists once per view, suffix `_oracle` or `_pseudo`)

| File | Content |
|---|---|
| `in-distribution_results` | Accuracy, macro-F1, weighted F1, macro precision and recall of the five models, seed 42. |
| `per-class_p_r_f1` | Precision, recall and F1 per class, seed 42. |
| `confusion_matrix_<model>` | Confusion matrix of each model, seed 42. |
| `recall_per_veremi_attack_code` | Recall per VeReMi Extension attack code, with test rows per code. |
| `multiseed_per_seed`, `five_seeds`, `paired_per-seed_macro-f1` | Five seeds (42, 7, 123, 2024, 99): per seed, mean and standard deviation, paired differences. |
| `ablation` | Macro-F1 with `delta_time`, and the features derived from it, removed. |
| `rf_gini_importance_percent`, `xgboost_permutation_importance` | Feature importance. |
| `rf_grid_search` | Random Forest grid search with vehicle-grouped folds. |
| `latency`, `model_size` | Single-CAM prediction latency (median, p95, p99) and pickled model size. |
| `dataset_check` | Vehicles, pseudonyms, rows and timing per class. |
| `run_info` (JSON) | Configuration, hardware and package versions of the run. |

The latency-aware accuracy index of the article is computed from these files as
`LAAI = accuracy / (1 + p99 latency in ms)`, with accuracy from `in-distribution_results` and the
single-thread p99 from `latency`.

## Data

The experiments use the VeReMi Extension dataset (Kamel et al., IEEE ICC 2020,
doi:10.1109/ICC40277.2020.9149132), which is public and is not redistributed here. The script expects
one CSV of its messages with the columns
`type, sendTime, sender, senderPseudo, class, posx, posy, spdx, spdy, aclx, acly, hedx, hedy`.
Attack codes 1-8 are mapped to CAM tampering, 16-19 to Sybil, and 0 to normal.

## How to run

```
pip install -r requirements.txt
IDS_SRC=path/to/veremi_extension.csv IDS_STREAM=sender_id python code/ids_pipeline.py   # oracle view
IDS_SRC=path/to/veremi_extension.csv IDS_STREAM=pseudo_id python code/ids_pipeline.py   # receiver view
```

Output goes to `results/`. Optional settings: `IDS_VPC` (vehicles per class, default 900),
`IDS_RETUNE=0` (skip the Random Forest grid search), `IDS_XGB_N` (XGBoost trees, default 300).

## Notes

- The result files were produced by the full pipeline that the first author ran for the MS thesis this
  article is derived from. `code/ids_pipeline.py` is that pipeline with the cells that are outside the
  scope of the article removed; the columns from those cells were likewise removed from `ablation`,
  `multiseed_per_seed` and `five_seeds`. No number was changed.
- Latency values depend on the machine (see `run_info`); they will differ on other hardware.
- Local file paths in `run_info` were replaced by a placeholder.

## Contact

Anees Khan, Institute of Management Sciences (IMSciences), Peshawar, Pakistan - aniskhan2108@gmail.com
