# Validation record

Validation was run on 2026-08-18 in the workspace environment.

## Automated tests

```text
8 passed
```

Coverage includes scenario ordering, StandardScaler behavior, DFS2 filename ordering, target quantization, spatial masking, release-format CSV layout, repeated holdout training, multiprocessing on Windows, and full-map prediction.

## Published score oracle

The public Code Ocean `score_data.csv` was downloaded independently (126,441,475 bytes) and parsed as a stream. It contains 277,964 spatial rows. Column means were:

| Metric | AB | DT | GP | KNN | LDA | NB | NN | RF | SVM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R2 | 0.9540 | 0.9917 | 0.9967 | 0.9935 | 0.6964 | 0.8109 | 0.9945 | 0.9962 | 0.9183 |
| MAE | 2.9228 | 0.7676 | 0.5355 | 0.7003 | 4.7405 | 3.3178 | 0.7225 | 0.4839 | 2.7779 |
| MSE | 15.4770 | 2.7781 | 1.6430 | 2.3706 | 97.0793 | 61.9524 | 2.3352 | 1.2769 | 34.6907 |
| RMSE | 3.5911 | 1.4715 | 0.8846 | 1.3081 | 8.6050 | 6.9702 | 1.1428 | 0.9735 | 4.7141 |
| MedAE | 2.5152 | 0.2991 | 0.3195 | 0.2813 | 1.7745 | 1.0894 | 0.3962 | 0.1540 | 1.0645 |
| MaxE | 10.4238 | 8.0101 | 5.2160 | 6.9888 | 33.3425 | 35.2183 | 5.2944 | 5.6994 | 20.2934 |

Every value rounds to the corresponding number in published Table 1. `verify-table` exits successfully only when all 54 comparisons pass.

## Smoke runs

- All nine model constructors fit and score a demo inundation cell.
- A two-worker benchmark completed and retained deterministic spatial row order.
- A two-worker Gaussian Process map prediction completed and produced a non-negative centimetre grid.

The full 5.4 GB inundation cube was not duplicated inside git. The released aggregate score file is the validation oracle; users can download the full cube through the documented command for a fresh multi-day training run.

