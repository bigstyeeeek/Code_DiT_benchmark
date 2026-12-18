"""Run from the repository root with python -m boundary_bench.cli."""
import argparse
from pathlib import Path

from dotenv import load_dotenv

from .eval import OUTPUT


def main(argv=None):
    load_dotenv(".env", override=False)
    parser = argparse.ArgumentParser(prog="boundary_bench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    commands.add_parser("validate")
    seed = commands.add_parser("run-seed")
    seed.add_argument("--systems", nargs="+", choices=["pure_code", "pure_dit", "hybrid_ref"],
                      default=["pure_code"])
    seed.add_argument("--backend", choices=["fal", "minimax_h3"], default="fal")
    seed.add_argument("--dry-run", action="store_true")
    seed.add_argument("--out", type=Path, default=OUTPUT)
    run = commands.add_parser("evaluate")
    run.add_argument("--submissions", "--system-dir", required=True, type=Path)
    run.add_argument("--out", type=Path)
    run.add_argument("--split", choices=["seed", "full"], default="seed")
    run.add_argument("--judge-mode", choices=["none", "live"], default="none")
    run.add_argument("--judge-model")
    run.add_argument("--usd-budget", type=float, default=3.)
    run.add_argument("--generation-budget", type=float)
    run.add_argument("--mask-dir", type=Path)
    run.add_argument("--tasks", nargs="+", help="Optional subset of task IDs to evaluate")
    comp = commands.add_parser("compare")
    comp.add_argument("dirs", nargs="+", type=Path)
    comp.add_argument("--out", type=Path, default=OUTPUT/"comparison")
    audit = commands.add_parser("audit-judge")
    audit.add_argument("--report-dir", required=True, type=Path)
    audit.add_argument("--submissions", required=True, type=Path)
    audit.add_argument("--out", type=Path, default=OUTPUT/"audit")
    audit.add_argument("--sample-size", type=int, default=12)
    audit.add_argument("--judge-model", default="anthropic/claude-opus-5.5")
    audit.add_argument("--usd-budget", type=float, default=3.)
    args = parser.parse_args(argv)
    if args.command == "build":
        from .tasks.catalog import build_all
        build_all()
    elif args.command == "validate":
        from .tasks.validate import main as validate
        return validate()
    elif args.command == "run-seed":
        from .baselines import pure_code, pure_dit, hybrid_ref
        for name in args.systems:
            if name == "pure_code":
                if args.dry_run:
                    print("pure_code: 10 planned, USD 0")
                    continue
                rows = pure_code.run(args.out)
            elif name == "pure_dit":
                rows = pure_dit.run(args.out, backend=args.backend, dry_run=args.dry_run)
            else:
                rows = hybrid_ref.run(args.out, dry_run=args.dry_run)
            cost = sum(r.get("compute_ledger", r)["estimated_usd"] for r in rows)
            print(name, len(rows), "planned" if args.dry_run else "written", f"USD {cost:.2f}")
    elif args.command == "evaluate":
        from .eval.runner import evaluate
        evaluate(args.submissions, args.out, args.split, args.judge_mode, args.judge_model,
                 usd_budget=args.usd_budget, task_ids=args.tasks,
                 generation_budget=args.generation_budget, mask_dir=args.mask_dir)
    elif args.command == "compare":
        from .eval.compare import compare
        compare(args.dirs, args.out)
    else:
        from .eval.compare import audit_judge
        result = audit_judge(args.report_dir, args.submissions, args.out,
                             args.sample_size, args.judge_model, usd_budget=args.usd_budget)
        print(result["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
