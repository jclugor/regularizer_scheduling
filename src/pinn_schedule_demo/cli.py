"""Command-line entry point for running experiments and generating figures."""

from __future__ import annotations

import argparse

from pinn_schedule_demo.train import run_experiment, run_many


def main() -> None:
    parser = argparse.ArgumentParser(description="PINN loss-weight scheduling demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run one or more experiment configs")
    run_parser.add_argument("configs", nargs="+", help="YAML config paths")
    run_parser.add_argument("--output-root", default="runs")
    run_parser.add_argument("--device", default="cpu")

    plot_parser = subparsers.add_parser("plot", help="Generate figures from saved runs")
    plot_parser.add_argument("configs", nargs="+", help="YAML config paths")
    plot_parser.add_argument("--runs-root", default="runs")
    plot_parser.add_argument("--figures-dir", default="figures")
    plot_parser.add_argument("--device", default="cpu")

    args = parser.parse_args()
    if args.command == "run":
        if len(args.configs) == 1:
            run_experiment(args.configs[0], output_root=args.output_root, device=args.device)
        else:
            run_many(args.configs, output_root=args.output_root, device=args.device)
    elif args.command == "plot":
        from pinn_schedule_demo.viz import make_all_figures

        make_all_figures(args.configs, runs_root=args.runs_root, figures_dir=args.figures_dir, device=args.device)


if __name__ == "__main__":
    main()
