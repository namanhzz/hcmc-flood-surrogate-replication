# Data boundary

Large upstream artifacts are intentionally ignored by git.

- `processed_data/inundation_data.npy`: 5,399,848,712 bytes, shape `(1107, 1513, 806)`, flood depth in metres.
- `processed_data/score_data.csv`: 126,441,475 bytes, 277,964 rows, release-format per-cell metrics.
- `raw_dfs2_mike_results/`: 806 MIKE+ DFS2 files, about 10.8 GB total.

Use `hcmc-flood-replication download ...` for public processed assets. Upstream data is CC BY-NC-SA 4.0. The downloader places a copy of the data license beside the artifact.

