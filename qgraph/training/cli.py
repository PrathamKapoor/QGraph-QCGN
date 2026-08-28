"""Console entry points for the qgraph package (declared in pyproject [project.scripts])."""

from __future__ import annotations


def run_experiment_main() -> None:
    import argparse

    from qgraph.training.runner import run_experiment

    parser = argparse.ArgumentParser(
        prog="qgraph-experiment",
        description="Run a QGraph experiment from a YAML config.",
    )
    parser.add_argument("config", help="Path to an experiment YAML under configs/experiments/")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="Stage 3 (Phase P): run the config once per seed. Every seed "
                             "produces an independent timestamped artifact; nothing is "
                             "overwritten.")
    args = parser.parse_args()
    seeds = args.seeds if args.seeds else [None]
    last_dir = None
    for seed in seeds:
        overrides = {"seed": seed} if seed is not None else {}
        out = (args.output_dir or "experiments") if seed is not None else args.output_dir
        last_dir = run_experiment(args.config, output_dir=out,
                                  config_overrides=overrides)
    if len(seeds) > 1:
        print(f"[multi-seed] completed {len(seeds)} independent runs; "
              f"last artifact dir: {last_dir}")


def prepare_data_main() -> None:
    """CLI: explicitly download and validate datasets into data/raw."""
    from qgraph.data.loaders import load_dataset
    from qgraph.data.stats import describe_graph_dataset, describe_node_data, format_stats
    from qgraph.data.validation import validate_graph_dataset, validate_node_data

    import argparse

    parser = argparse.ArgumentParser(
        prog="qgraph-prepare-data",
        description="Download and validate QGraph datasets (explicit, cached).",
    )
    parser.add_argument("--datasets", nargs="*", default=["cora", "mutag"],
                        help="Subset of: cora mutag synthetic_node synthetic_graph")
    args = parser.parse_args()

    for name in args.datasets:
        print(f"=== preparing dataset: {name} ===")
        bundle = load_dataset({"name": name, "task": None, "root": "data/raw",
                               "split_seed": 42})
        if bundle.task == "node_classification":
            validate_node_data(bundle.data, n_classes=bundle.num_classes)
            print(format_stats(describe_node_data(bundle.data)))
        else:
            validate_graph_dataset(bundle.data, n_classes=bundle.num_classes)
            stats = describe_graph_dataset(bundle.data)
            stats["split_method"] = bundle.split_method
            print(format_stats(stats))
        print(f"source: {bundle.source}\n")


def inspect_dataset_main() -> None:
    """CLI: print actual properties of a configured dataset (no model, no training)."""
    prepare_data_main()


if __name__ == "__main__":  # manual invocation: python -m qgraph.training.cli <cmd>
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "experiment"
    if cmd == "experiment":
        sys.argv = sys.argv[1:]
        run_experiment_main()
    elif cmd == "prepare-data":
        sys.argv = sys.argv[1:]
        prepare_data_main()
    else:
        raise SystemExit(f"Unknown command {cmd!r}; use 'experiment' or 'prepare-data'")
