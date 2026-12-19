# `boundary_bench` — Unified Law 1–3 Evaluation on CodeDiT-Bench Tasks

`boundary_bench/` combines the imported task suite and multimodal assets from [`LuyangLyu/CodeDiT-Bench`](https://github.com/LuyangLyu/CodeDiT-Bench) (`v1`: 60 tasks / 8 contrast pairs, `v1_full`: 120 tasks / 16 contrast pairs, 12 SHA-256 verified assets, plus a curated 8-task `seed` split) with our **unified Law 1–3 decoupled evaluation system**, **zero-leakage generator manifests**, **local isolated read-only `codex_cli` VLM judge (`gpt-6.3-astra`)**, and **MiniMax-H3 local gateway integration**.

Run all commands from the repository root (`Python 3.11+`, `Pillow`, `NumPy`, `SciPy`, `httpx`, `requests`, `ffmpeg`, `ffprobe`). Default outputs go to `boundary_bench/outputs/boundary_v2/` and caches to `boundary_bench/cache/`.

## Offline Build, Validation & Tests (`$0` API Spend)

```powershell
# 1. Regenerate seed_index.json and zero-leakage manifest_public.jsonl for seed / v1 / v1_full
python -m boundary_bench.cli build

# 2. Validate all 120 tasks, 60 v1 tasks, 8+16 contrast pairs, 12 asset SHA-256s, and public manifests
python -m boundary_bench.cli validate

# 3. Run full offline contract, physics, preservation, mocked Codex-CLI/fal judge, and end-to-end tests
python -m unittest boundary_bench.tasks.test_validate boundary_bench.test_benchmark dit_api.test_minimax_h3 -v

# 4. Dry-run seed baselines (reads ONLY zero-leakage manifest_public.jsonl; defaults to minimax_h3)
python -m boundary_bench.cli run-seed --systems pure_code
python -m boundary_bench.cli run-seed --systems pure_dit hybrid_ref --dit-backend minimax_h3 --dry-run
```

## Evaluating Submissions & Judging

`evaluate` checks delivered videos strictly against each task's `video` specification (`1280×720 @ 24 fps`, `3s–12s` = `72–288` frames; only generators may normalize before submission) and outputs schema-validated `results.json` and `summary.md`.

### Local Isolated Read-Only Codex CLI Judge (`gpt-6.3-astra`, `$0.00`)

Recommended when judging locally without external API spend:

```powershell
$root = "boundary_bench/outputs/boundary_v2"
python -m boundary_bench.cli evaluate `
  --submissions "$root/submissions/pure_code" `
  --out "$root/reports/pure_code" `
  --split seed `
  --judge-mode live `
  --judge-backend codex_cli `
  --judge-model gpt-6.3-astra `
  --usd-budget 0
```

Each call launches `codex exec -m gpt-6.3-astra -s read-only -C <outside_temp_dir> --skip-git-repo-check --ephemeral --ignore-rules --no-subagents -i <frame_pngs...> -o <answer.json> -` in a fresh empty directory outside the repository with stripped env vars, ensuring complete blindness to code, scripts, and pipeline metadata.

### Cloud VLM Judge Backends (`fal`, `openai`, `openai_compat`, `anthropic`, `gemini`)

```powershell
$root = "boundary_bench/outputs/boundary_v2"
python -m boundary_bench.cli evaluate `
  --submissions "$root/submissions/pure_code" `
  --out "$root/reports/pure_code" `
  --split seed `
  --judge-mode live `
  --judge-backend fal `
  --judge-model openai/gpt-6.3-astra `
  --usd-budget 1.5

python -m boundary_bench.cli compare `
  "$root/reports/pure_code" "$root/reports/pure_dit" "$root/reports/hybrid_ref" `
  --out "$root/comparison"

python -m boundary_bench.cli audit-judge `
  --report-dir "$root/reports/pure_code" `
  --submissions "$root/submissions/pure_code" `
  --sample-size 6 `
  --judge-backend fal `
  --judge-model anthropic/claude-opus-5.5 `
  --out "$root/audit/pure_code"
```

## Key Architecture Details

- **Zero Pipeline Leakage**: `tasks/{seed,v1,v1_full}/manifest_public.jsonl` strips `regime`, `subtask`, `axes`, `metrics`, `constraints`, `rubrics`, `physics_ref`, `frontier_failure_analysis`, and `hypothesis`, exposing only natural-language `instruction`, `preserve`, `video`, and referenced `assets`.
- **Unified Decoupled Scoring (`eval/scoring.py`)**: Automatically derives task-only `presentation_target` (`graphic_clarity`, `photoreal_organic`, `mixed`) and `axis_weights`; maps Turn-1 `dimension == "preservation"` rubrics to `temporal_coherence` (preventing false `missing_preservation` blocks on single-turn tasks) while keeping Turn ≥ 2 `preservation` rubrics + Track-1 `eval_preservation` / `eval_cumulative_drift` on `preservation_score`.
- **All 5 Reference Physics Models (`eval/physics_gt.py`, `eval/trackers.py`)**: Supports `incline`, `projectile`, `pendulum` (RK4), `elastic_collision_1d` (arbitrary mass ratios), and `bounce`, alongside all-frame blank/frozen/abrupt-jump detection.
- **Historical Archive**: Prior seed v2 evaluation snapshots remain under `boundary_bench/results/seed_v2/`; earlier locally authored v2 task drafts are kept locally in gitignored `boundary_bench/tasks/local_v2/`.
