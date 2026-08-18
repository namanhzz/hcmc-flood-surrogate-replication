# Method specification and traceability

## Source hierarchy

1. Article PDF: scientific intent, study domain, MIKE+ setup, evaluation narrative, figures, and reported tables.
2. Code Ocean DOI `10.24433/CO.0026690.v1`: executable authority for Table 1.
3. Released `score_data.csv`: numerical oracle for the aggregate Table 1 values.

Where the article and release disagree, this repository makes the choice explicit instead of blending them. The default follows source 2 because its output exactly averages to source 3 and the published table.

## Pipeline

1. MIKE+ runs 806 compound rainfall/tide scenarios on a 1107 x 1513 grid at 2 m resolution.
2. `pre_processing_data.py` reads item `Maximum water depth` from every DFS2 file and stacks it as `(row, column, scenario)`.
3. Tide/rain pairs are generated with tide in the outer loop and rain in the inner loop. `StandardScaler` is fit once to all 806 pairs.
4. The spatial training mask is `depth(T=2.0 m, R=200 mm) >= 0.01 m`. The release contains 277,964 such points.
5. For the score table, every cell's depths are converted to centimetres and truncated to integer labels. This makes LDA and GaussianNB executable as classifiers beside seven regressors.
6. For each cell and estimator, the release performs five independent `train_test_split` calls with `test_size=0.3`, stratified only by `target_cm > 0`.
7. Metrics are computed per split, averaged over the five repetitions, written per cell, and finally averaged over all selected cells.
8. For map prediction, the released code fits each cell on all 806 scenarios and predicts a requested tide/rain pair. Unlike score-table training, the map path retains continuous centimetres.

## Estimator constructors

All parameters are scikit-learn defaults except the neural network:

```text
AdaBoostRegressor()
DecisionTreeRegressor()
GaussianProcessRegressor()
KNeighborsRegressor()
LinearDiscriminantAnalysis()
GaussianNB()
MLPRegressor(max_iter=10000)
RandomForestRegressor()
SVR()
```

No hyperparameter optimization or spatial-neighbour feature is used. Every grid cell is independent.

## Metrics

The release records `r2_score`, mean absolute error, mean squared error, root mean squared error, median absolute error, maximum error, and explained variance. The paper calls median absolute error “MAD/mean absolute deviation”; the released implementation and Table 1 values are median absolute error.

## Reproducibility limitations inherited from v1

- Random seeds are unset in the public release, so a fresh full training run is method-reproducible but not bit-for-bit deterministic.
- The Code Ocean base image did not pin all scientific Python package versions in its Dockerfile.
- The Code Ocean `run` script benchmarks only three test cells and plots a precomputed `score_data.csv`; it does not regenerate the complete table during a normal reproducible run.
- MIKE+ calibration and scenario generation require commercial software and source infrastructure data. The authors' released 806 DFS2 outputs and processed NumPy cube are the reproducible boundary for the surrogate stage.

This implementation adds optional seeds, sharding, memory maps, atomic output, and tests without changing the default model/split/metric definitions.

