"""Command-line interface for the replication workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmark import BenchmarkSettings, benchmark_cube
from .constants import MODEL_ORDER, UPSTREAM_ASSETS
from .data import convert_dfs2_directory, make_demo_cube
from .download import copy_upstream_license, download_asset
from .metrics import stream_legacy_means, table_text, verify_table1
from .predict import predict_map
from .scenarios import dfs2_stems, standardized_scenarios, tide_rain_scenarios


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hcmc-flood-replication",
        description="Replicate Dang et al. (2024) HCMC flood surrogate models.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("scenarios", help="inspect the exact 806 forcing pairs")

    demo = subparsers.add_parser("demo-data", help="create a small smoke-test cube")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--rows", type=int, default=12)
    demo.add_argument("--columns", type=int, default=10)

    download = subparsers.add_parser("download", help="download a public release asset")
    download.add_argument("asset", choices=tuple(UPSTREAM_ASSETS))
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--force", action="store_true")

    convert = subparsers.add_parser("convert-dfs2", help="stream 806 DFS2 maps to NPY")
    convert.add_argument("--input-dir", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--item-name", default="Maximum water depth")
    convert.add_argument("--dtype", default="float32")

    benchmark = subparsers.add_parser("benchmark", help="run the per-cell score benchmark")
    benchmark.add_argument("--input", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--models", nargs="+", default=list(MODEL_ORDER))
    benchmark.add_argument("--repetitions", type=int, default=5)
    benchmark.add_argument("--test-size", type=float, default=0.30)
    benchmark.add_argument("--mlp-max-iter", type=int, default=10_000)
    benchmark.add_argument("--seed", type=int)
    benchmark.add_argument("--jobs", type=int, default=1)
    benchmark.add_argument("--chunk-size", type=int, default=25)
    benchmark.add_argument("--limit", type=int)
    benchmark.add_argument("--num-shards", type=int, default=1)
    benchmark.add_argument("--shard-index", type=int, default=0)

    summary = subparsers.add_parser("summarize", help="average release-format score CSVs")
    summary.add_argument("paths", nargs="+", type=Path)

    verify = subparsers.add_parser(
        "verify-table", help="compare a score CSV against published Table 1"
    )
    verify.add_argument("paths", nargs="+", type=Path)

    prediction = subparsers.add_parser(
        "predict-map", help="fit cell models and save a centimetre map"
    )
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--model", default="GP", choices=MODEL_ORDER)
    prediction.add_argument("--tide", type=float, default=1.5)
    prediction.add_argument("--rain", type=float, default=65.0)
    prediction.add_argument("--jobs", type=int, default=1)
    prediction.add_argument("--chunk-size", type=int, default=50)
    prediction.add_argument("--limit", type=int)
    prediction.add_argument("--mlp-max-iter", type=int, default=10_000)
    prediction.add_argument("--seed", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "scenarios":
        scenarios = tide_rain_scenarios()
        normalized = standardized_scenarios()
        print(f"count={len(scenarios)}")
        print(f"first={scenarios[0].tolist()} last={scenarios[-1].tolist()}")
        print(
            f"normalized_min={normalized.min(axis=0).tolist()} "
            f"normalized_max={normalized.max(axis=0).tolist()}"
        )
        print(f"first_file={dfs2_stems()[0]}.dfs2 last_file={dfs2_stems()[-1]}.dfs2")
        return 0

    if args.command == "demo-data":
        path = make_demo_cube(args.output, rows=args.rows, columns=args.columns)
        print(path)
        return 0

    if args.command == "download":
        metadata = UPSTREAM_ASSETS[args.asset]
        if int(metadata["size"]) >= 1_000_000_000:
            print(
                f"Downloading {int(metadata['size']):,} bytes from Code Ocean...",
                file=sys.stderr,
            )
        path = download_asset(args.asset, args.output, force=args.force)
        license_path = copy_upstream_license(path.parent)
        print(path)
        print(f"data license: {license_path}")
        return 0

    if args.command == "convert-dfs2":
        path = convert_dfs2_directory(
            args.input_dir,
            args.output,
            item_name=args.item_name,
            dtype=args.dtype,
        )
        print(path)
        return 0

    if args.command == "benchmark":
        settings = BenchmarkSettings(
            models=tuple(args.models),
            repetitions=args.repetitions,
            test_size=args.test_size,
            mlp_max_iter=args.mlp_max_iter,
            seed=args.seed,
        )
        path, count = benchmark_cube(
            args.input,
            args.output,
            settings=settings,
            jobs=args.jobs,
            chunk_size=args.chunk_size,
            limit=args.limit,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
        )
        print(f"wrote {count:,} cells to {path}")
        return 0

    if args.command in {"summarize", "verify-table"}:
        rows, means = stream_legacy_means(args.paths)
        print(table_text(rows, means))
        if args.command == "verify-table":
            failures = verify_table1(means)
            if failures:
                print("Table 1 verification FAILED:", file=sys.stderr)
                for failure in failures:
                    print(f"- {failure}", file=sys.stderr)
                return 1
            print("Table 1 verification PASSED")
        return 0

    if args.command == "predict-map":
        path, count = predict_map(
            args.input,
            args.output,
            model_name=args.model,
            tide_m=args.tide,
            rain_mm=args.rain,
            jobs=args.jobs,
            chunk_size=args.chunk_size,
            limit=args.limit,
            mlp_max_iter=args.mlp_max_iter,
            seed=args.seed,
        )
        print(f"predicted {count:,} cells to {path} (centimetres)")
        return 0

    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

