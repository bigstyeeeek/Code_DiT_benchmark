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

### CLIP and DINOv2

`evaluate` defaults to `--vision-mode live` independently of `--judge-mode`. Install `requirements.txt` for local inference. The first run may download weights from Hugging Face. For an offline run with weights, point both model flags at local model directories. The alias `--video-metrics` accepts the same modes. Strict `live` requires both models. `auto` tries both and skips them only on ImportError, OSError or RuntimeError during initialization. `off` and `fast` skip both. Check `summary.md` for disabled metrics before promotion. With `--judge-mode none`, missing rubric evidence still blocks joint scores.

| Flag | Environment variable | Default |
|---|---|---|
| `--clip-model` | `BOUNDARY_CLIP_MODEL` | `openai/clip-vit-base-patch32` |
| `--dino-model` | `BOUNDARY_DINO_MODEL` | `facebook/dinov2-base` |
| `--vision-device` | `BOUNDARY_VISION_DEVICE` | CUDA if available, otherwise CPU |

The runner loads one encoder per run. Its only visual inputs are decoded RGB frames and public reference images. CLIP receives the public instruction. Protected patch measurements reuse the custodian masks supplied to Track 1 via `--mask-dir`. The evaluator caches measurements under `boundary_bench/cache/vision_v1/` by model names, input hashes and sample indices. Use distinct model names or directories when changing weights.

`results.json` includes five nullable scores per report and the complete measurements under `details[uid].vision`. The comparison matrix groups CLIP-Text, CLIP-Frame and DINO-Subj by system and regime alongside the fused joint score and pass rate. DINO-Pres only applies to edits and DINO-Asset only to tasks with public image assets. Missing values display as dashes. Secondary audits reuse the frozen measurements. See [the evaluation protocol](EVALUATION_PROTOCOL.md) for thresholds and fusion rules.

### Reading scores

Higher is better on every scale. Seam ratings run from 0 for visible cutouts or detached overlays to 2 for seamless lighting and edges. A pass requires no violations, minimum active axis ≥ 0.70 and joint score ≥ 0.65. Fatal integrity failures score zero. Otherwise each failed authoritative non-region Track 1 check multiplies precision by 0.65 and each distinct violation multiplies the resulting joint score by 0.60. A positive score with violations cannot serve as a valid first turn.

OCR samples about three frames per second, bounded to 16–24 available frames (frame zero for start-only checks). Substring CER tolerates surrounding labels. An independent VLM transcription may rescue unobservable text, confidence below 0.85 or CER above 0.45. Confident near misses stay failed. Audits use `raw_checks` before applying their own transcriptions. Freeze detection checks adjacent and roughly half-second differences together to retain subtle local motion.

### Blind pairwise Elo

```powershell
python -m boundary_bench.cli pairwise-elo DIR_A DIR_B --split seed --tasks R3c_01 --judge-backend codex_cli --usd-budget 0
python -m boundary_bench.eval.pairwise_elo DIR_A DIR_B DIR_C --judge-backend gemini --judge-model $env:VLM_JUDGE_MODEL --send-video --usd-budget 3
```

Use distinct systems and a compatible judge model. Every pair plays both orders on all shared turns. All six backends support paired frames (`--k 8`). Only `gemini` and `openai_compat` accept `--send-video`, which transmits original validated MP4 bytes. Use anonymized files, including embedded metadata. Relative edit locality is limited to visible evidence in the two candidates.

`pairwise_elo.json` records votes, costs and position consistency. Both JSON and `pairwise_elo.md` show regularized Bradley–Terry Elo for controllability, realism and overall preference with 95% task-bootstrap intervals (`--seed 2026 --n-bootstrap 1000`). Cached votes under `cache/pairwise_elo_v1` cost nothing. Uncached provider calls reserve USD 0.25 each unless using the local CLI. Reported provider cost replaces the estimate when available and may exceed the reserve.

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
