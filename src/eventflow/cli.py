"""Command line: eventflow <command> ..."""

import argparse
import importlib
import json
from pathlib import Path

from eventflow import evaluate, runner
from eventflow.config import load_config
from eventflow.data import load_train
from eventflow.splits import cv_settings, make_manifest, save_manifest
from eventflow.utils import setup_logging


def get_cfg(args):
    return load_config(args.config, args.set, machine=args.machine)


def cmd_make_splits(args):
    cfg = get_cfg(args)
    path = Path(cv_settings(cfg)["manifest_path"])
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists and is frozen. use --force to rebuild it")
    manifest = make_manifest(load_train(cfg), cfg)
    save_manifest(manifest, path)
    print(f"wrote {len(manifest)} validation cutoffs to {path}")


def cmd_cv(args):
    cfg = get_cfg(args)
    for seed in args.seed:
        status = runner.run_cv(cfg, seed, restart=args.restart)
        print(json.dumps({k: v["status"] for k, v in status.items()}))
        if all(v["status"] in runner.DONE for k, v in status.items() if k.startswith("fold_")):
            evaluate.evaluate_cv(cfg, seed)


def cmd_fit_test(args):
    cfg = get_cfg(args)
    for seed in args.seed:
        print(json.dumps(runner.fit_test(cfg, seed, restart=args.restart)["test"]))


def cmd_evaluate(args):
    cfg = get_cfg(args)
    for seed in args.seed:
        print(json.dumps(evaluate.evaluate_cv(cfg, seed), indent=2))


def cmd_evaluate_test(args):
    cfg = get_cfg(args)
    for seed in args.seed:
        print(json.dumps(evaluate.evaluate_test(cfg, seed), indent=2))


def cmd_compare(args):
    print(json.dumps(evaluate.compare_runs(args.run_a, args.run_b, n_boot=args.n_boot), indent=2))


def cmd_summarize(args):
    summary = evaluate.summarize(args.outputs, args.results)
    print(summary.to_string(index=False, float_format="%.4f"))


def cmd_tune(args):
    from eventflow.tuning import run_tuning

    trials = run_tuning(get_cfg(args), seed=args.seed[0])
    print(trials.sort_values("value").head(10).to_string(index=False))


def cmd_make_jobs(args):
    lines = [f"eventflow {args.command} --config {c} --seed {s}" for c in args.configs for s in args.seeds]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} jobs to {args.out}")


# commands that live in each team member's part. they are added only if that file exists,
# so the core works on its own before the other parts are pushed
EXTRA_COMMANDS = {
    "eda": ("eventflow.eda", "data statistics for the report"),
    "analyze": ("eventflow.analysis", "error analysis of saved predictions"),
    "ensemble": ("eventflow.ensemble", "blend saved predictions (nested cv)"),
    "generate": ("eventflow.rollout", "sample rollouts and score them (brief 4.4)"),
}


def build_parser():
    parser = argparse.ArgumentParser(prog="eventflow")
    sub = parser.add_subparsers(required=True, metavar="command")

    def add(name, func, help_text, config=True, seeds=False):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        if config:
            p.add_argument("--config", required=True)
            p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                           help="override a config value, e.g. model.params.order=4")
            p.add_argument("--machine", default=None, help="laptop or hpc (configs/machines/)")
        if seeds:
            p.add_argument("--seed", type=int, nargs="+", default=[0])
        return p

    add("make-splits", cmd_make_splits, "make the frozen validation manifest").add_argument(
        "--force", action="store_true")
    for name, func, help_text in [("cv", cmd_cv, "cross-validate one experiment"),
                                  ("fit-test", cmd_fit_test, "fit on all training data, predict test")]:
        add(name, func, help_text, seeds=True).add_argument(
            "--restart", action="store_true", help="throw away a half-finished run and start again")
    add("evaluate", cmd_evaluate, "score saved fold predictions", seeds=True)
    add("evaluate-test", cmd_evaluate_test, "score test predictions (final, once)", seeds=True)
    add("tune", cmd_tune, "optuna search over tuning.space", seeds=True)

    p = add("compare", cmd_compare, "paired bootstrap of two runs", config=False)
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--n-boot", type=int, default=2000)

    p = add("summarize", cmd_summarize, "collect all metrics into results/", config=False)
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--results", default="results")

    p = add("make-jobs", cmd_make_jobs, "write a slurm job file", config=False)
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--command", default="cv", choices=["cv", "fit-test"])
    p.add_argument("--out", required=True)

    for name, (module, help_text) in EXTRA_COMMANDS.items():
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError:
            continue
        mod.add_command(add, name, help_text)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup_logging()
    args.func(args)


if __name__ == "__main__":
    main()
