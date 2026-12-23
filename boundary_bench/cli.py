"""Run from the repository root with python -m boundary_bench.cli."""
import argparse
from pathlib import Path

from .tasks.catalog import SIZES

from .eval import OUTPUT

BACKENDS = ("codex_cli", "fal", "openai", "openai_compat", "anthropic", "gemini")


def add_pairwise_arguments(parser):
    parser.add_argument("dirs", nargs="*", type=Path)
    parser.add_argument("--submissions", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT/"pairwise_elo")
    parser.add_argument("--split", choices=SIZES, default="seed")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--judge-backend", choices=BACKENDS)
    parser.add_argument("--judge-model")
    parser.add_argument("--send-video", action="store_true")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--usd-budget", type=float, default=3.)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="boundary_bench")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    commands.add_parser("validate")
    seed = commands.add_parser("run-seed")
    seed.add_argument("--systems", nargs="+", choices=["pure_code", "pure_dit", "hybrid_ref"],
                      default=["pure_code"])
    seed.add_argument("--dit-backend", "--backend", choices=["fal", "minimax_h3"], default="minimax_h3")
    seed.add_argument("--split", choices=SIZES, default="seed")
    seed.add_argument("--tasks", nargs="+")
    seed.add_argument("--dry-run", action="store_true")
    seed.add_argument("--out", type=Path, default=OUTPUT)
    run = commands.add_parser("evaluate")
    run.add_argument("--submissions", "--system-dir", required=True, type=Path)
    run.add_argument("--out", type=Path)
    run.add_argument("--split", choices=SIZES, default="seed")
    run.add_argument("--judge-mode", choices=["none", "live"], default="none")
    run.add_argument("--vision-mode", "--video-metrics", choices=["live", "auto", "off", "fast"], default="live")
    run.add_argument("--clip-model")
    run.add_argument("--dino-model")
    run.add_argument("--vision-device")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--usd-budget", type=float, default=3.)
    run.add_argument("--generation-budget", type=float)
    run.add_argument("--mask-dir", type=Path)
    run.add_argument("--tasks", nargs="+", help="Optional subset of task IDs to evaluate")
    add_pairwise_arguments(commands.add_parser("pairwise-elo"))
    comp = commands.add_parser("compare")
    comp.add_argument("dirs", nargs="+", type=Path)
    comp.add_argument("--out", type=Path, default=OUTPUT/"comparison")
    audit = commands.add_parser("audit-judge")
    audit.add_argument("--report-dir", required=True, type=Path)
    audit.add_argument("--submissions", required=True, type=Path)
    audit.add_argument("--out", type=Path, default=OUTPUT/"audit")
    audit.add_argument("--sample-size", type=int, default=12)
    for cmd in (run, audit):
        cmd.add_argument("--judge-model")
        cmd.add_argument("--judge-backend", choices=BACKENDS)
    audit.add_argument("--usd-budget", type=float, default=3.)
    args = parser.parse_args(argv)
    if args.command == "build":
        from .tasks.catalog import write_catalog
        write_catalog()
    elif args.command == "validate":
        from .tasks.validate import main as validate
        return validate()
    elif args.command == "run-seed":
        from .baselines import pure_code, pure_dit, hybrid_ref
        for name in args.systems:
            module = {"pure_code": pure_code, "pure_dit": pure_dit, "hybrid_ref": hybrid_ref}[name]
            options = {} if name == "pure_code" else {"backend": args.dit_backend}
            rows = module.run(args.out, tasks=args.tasks, split=args.split, dry_run=args.dry_run, **options)
            cost = sum(r.get("compute_ledger", r)["estimated_usd"] for r in rows)
            print(name, len(rows), "planned" if args.dry_run else "written", f"USD {cost:.2f}")
    elif args.command == "evaluate":
        from dotenv import load_dotenv
        load_dotenv()
        from .eval.runner import evaluate
        if args.dry_run:
            from .eval.runner import admit
            print("Admitted", len(admit(args.submissions)[1]), "submissions")
            return 0
        evaluate(args.submissions, args.out, args.split, args.judge_mode, args.judge_model,
                 usd_budget=args.usd_budget, task_ids=args.tasks,
                 generation_budget=args.generation_budget, mask_dir=args.mask_dir,
                 judge_backend=args.judge_backend, vision_mode=args.vision_mode,
                 clip_model=args.clip_model, dino_model=args.dino_model, vision_device=args.vision_device)
    elif args.command == "pairwise-elo":
        from .eval.pairwise_elo import run_cli
        run_cli(args)
    elif args.command == "compare":
        from .eval.compare import compare
        compare(args.dirs, args.out)
    else:
        from .eval.compare import audit_judge
        result = audit_judge(args.report_dir, args.submissions, args.out,
                             args.sample_size, args.judge_model, usd_budget=args.usd_budget,
                             judge_backend=args.judge_backend)
        print(result["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
