# HCMC urban-flood surrogate replication

This repository reproduces the method and executable choices behind Dang et al. (2024), *Application of machine learning-based surrogate models for urban flood depth modeling in Ho Chi Minh City, Vietnam* ([article DOI](https://doi.org/10.1016/j.asoc.2023.111031), [Code Ocean DOI](https://doi.org/10.24433/CO.0026690.v1)).

The default `codeocean_v1` profile follows the released code that generated Table 1, including details that differ from the prose of the paper. The untouched release files are preserved under `reference/codeocean_v1/`.

## What is replicated

- 806 forcing scenarios: tide from -2.0 to 3.0 m by 0.2 m, rainfall from 0 to 300 mm by 10 mm, tide-major ordering.
- Two standardized inputs: tide and 2-hour cumulative rainfall.
- One independent model per inundated 2 m grid cell.
- Inundated-cell mask from the MIKE+ scenario tide = 2.0 m and rain = 200 mm, depth >= 0.01 m.
- Nine scikit-learn estimators: AB, DT, GP, KNN, LDA, NB, NN, RF, and SVM.
- Five repeated wet/dry-stratified random splits and the seven metrics stored by the public release.
- Full-map prediction by fitting one surrogate per selected grid cell.
- Streaming DFS2-to-NPY conversion and memory-mapped training so the 5.4 GB processed cube does not need to fit in RAM.

## Important paper/release differences

| Choice | Paper prose | Code Ocean v1 / Table 1 |
|---|---:|---:|
| Test fraction | 20% | 30% |
| NN iterations | 5,000 | 10,000 |
| Target for score table | flood depth | `int(depth_m * 100)`, i.e. truncated centimetres |
| Reported cells | about 270,000 | 277,964 rows in released `score_data.csv` |
| R2 implementation | equation shown in paper | `sklearn.metrics.r2_score` |

For numerical agreement with Table 1, use `codeocean_v1` (the default). `configs/paper_text.yaml` records the prose-only alternative for auditability.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/hcmc-flood-replication scenarios
.venv/Scripts/hcmc-flood-replication demo-data --output data/demo_inundation.npy
.venv/Scripts/hcmc-flood-replication benchmark \
  --input data/demo_inundation.npy \
  --output results/demo_scores.csv \
  --models DT KNN --limit 3 --repetitions 2 --seed 42
```

On Linux/macOS, use `.venv/bin/python` and `.venv/bin/hcmc-flood-replication`.

## Verify the published Table 1

The released score file is 126 MB and is intentionally not committed:

```bash
hcmc-flood-replication download score --output data/processed_data/score_data.csv
hcmc-flood-replication verify-table data/processed_data/score_data.csv
```

The command streams the CSV, recomputes the nine column means, and fails if the rounded values differ from `reference/table1_expected.csv`.

## Run on the released MIKE+ cube

The processed cube is about 5.4 GB. Confirm that you have enough disk space before downloading it:

```bash
hcmc-flood-replication download inundation --output data/processed_data/inundation_data.npy
hcmc-flood-replication benchmark \
  --input data/processed_data/inundation_data.npy \
  --output results/score_data_replication.csv \
  --jobs 8
```

The complete 277,964-cell, nine-model, five-repeat benchmark can take days. Use `--num-shards N --shard-index I` for resumable cluster/domain runs, then summarize each CSV or concatenate them.

To generate a prediction map in centimetres, matching the release path used for Fig. 10:

```bash
hcmc-flood-replication predict-map \
  --input data/processed_data/inundation_data.npy \
  --output results/map_t_15_r_65_GP.npy \
  --model GP --tide 1.5 --rain 65
```

## Convert the raw MIKE+ outputs

Install the optional DHI reader and place the 806 DFS2 files under `data/raw_dfs2_mike_results/`:

```bash
python -m pip install -e ".[mike]"
hcmc-flood-replication convert-dfs2 \
  --input-dir data/raw_dfs2_mike_results \
  --output data/processed_data/inundation_data.npy
```

The file naming and scenario order are identical to the public release (`T-20_R000.dfs2` through `T030_R300.dfs2`).

## Data and licensing

The original code is MIT licensed. The Code Ocean data is CC BY-NC-SA 4.0 and remains hosted by the authors; download commands preserve the upstream data license rather than silently bundling multi-gigabyte artifacts. MIKE+ itself is commercial DHI software and is not redistributed here.

See `docs/METHOD_SPEC.md` for a paper-to-code trace and `reference/codeocean_v1/PROVENANCE.md` for release identifiers.

