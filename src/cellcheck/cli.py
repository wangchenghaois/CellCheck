"""Command-line interface for CellCheck."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import anndata as ad
import pandas as pd

from cellcheck.demo import run_demo
from cellcheck.engine import evaluate, write_report


def _evaluate_files(true_path: str, pred_path: str, args: argparse.Namespace, out_dir: str) -> None:
    true, pred = ad.read_h5ad(true_path), ad.read_h5ad(pred_path)
    metrics, alerts, summary = evaluate(true, pred, perturbation_key=args.pert_col,
                                        control_label=args.ctrl_label, context_key=args.context_col,
                                        top_k=args.top_k)
    write_report(metrics, alerts, summary, out_dir)
    print(json.dumps({"summary": summary, "alerts": alerts, "report": str(Path(out_dir) / "report.html")}, indent=2, allow_nan=True))


def main() -> None:
    parser = argparse.ArgumentParser(prog="cellcheck", description="Effect-level diagnostics for virtual-cell perturbation predictions")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Evaluate one prediction AnnData")
    run.add_argument("--true-data", required=True)
    run.add_argument("--pred-data", required=True)
    run.add_argument("--pert-col")
    run.add_argument("--ctrl-label")
    run.add_argument("--context-col")
    run.add_argument("--top-k", type=int, default=50)
    run.add_argument("--output-dir", required=True)
    compare = sub.add_parser("compare", help="Compare one or more named prediction AnnData files")
    compare.add_argument("--true-data", required=True)
    compare.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    compare.add_argument("--pert-col")
    compare.add_argument("--ctrl-label")
    compare.add_argument("--context-col")
    compare.add_argument("--top-k", type=int, default=50)
    compare.add_argument("--output-dir", required=True)
    demo = sub.add_parser("demo", help="Run a deterministic synthetic example")
    demo.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.command == "demo":
        print(run_demo(args.out_dir))
    elif args.command == "run":
        _evaluate_files(args.true_data, args.pred_data, args, args.output_dir)
    else:
        true = ad.read_h5ad(args.true_data)
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        summaries = []
        for specification in args.model:
            if "=" not in specification:
                parser.error(f"Invalid --model {specification!r}; expected NAME=PATH")
            name, path = specification.split("=", 1)
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in {".", ".."}:
                parser.error(f"Invalid model name {name!r}; use letters, digits, dot, underscore, or hyphen.")
            metrics, alerts, summary = evaluate(true, ad.read_h5ad(path), perturbation_key=args.pert_col,
                                                control_label=args.ctrl_label, context_key=args.context_col,
                                                top_k=args.top_k)
            model_dir = output / name
            write_report(metrics, alerts, summary, model_dir)
            metrics.insert(0, "model", name)
            summaries.append(metrics)
        combined = pd.concat(summaries, ignore_index=True)
        combined.to_csv(output / "comparison.csv", index=False)
        print(f"Wrote {len(summaries)} model reports and comparison.csv to {output}")


if __name__ == "__main__":
    main()
