# Boundary benchmark v2

Run from the repository root with Python 3.11+, Pillow, NumPy, SciPy, httpx, ffmpeg and ffprobe. The CLI keeps its default outputs in `boundary_bench/outputs/boundary_v2/` and its caches in `boundary_bench/cache/`. Paths in submission records are relative to the JSON file.

## Offline

```powershell
python -m boundary_bench.cli build
python -m boundary_bench.cli validate
python -m unittest boundary_bench.test_benchmark -v
python -m boundary_bench.cli run-seed --systems pure_code
python -m boundary_bench.cli run-seed --systems pure_dit hybrid_ref --dry-run
$root = "boundary_bench/outputs/boundary_v2"
python -m boundary_bench.cli evaluate --submissions "$root/submissions/pure_code" --judge-mode none
```

Offline evaluation writes Track 1 diagnostics and fails closed on unavailable judgments. A zero joint score in this mode carries no evidence about visual quality. Missing submissions count as failures. In particular the limited hybrid reference covers three turns, so a full seed comparison includes uncovered tasks.

## Generation and judging

CLI commands load `.env` automatically without overriding exported environment variables. Only run generation or live judging with an authorized budget.

* Removing `--dry-run` enables generation. The fal baseline pins Wan turbo at 480p (`fal-ai/wan/v2.2-a14b/text-to-video/turbo`), estimates USD 0.05 per fresh request and caps the client at USD 0.55 for ten requests. `--backend minimax_h3` selects the local H3 client for `pure_dit`. The hybrid reference reuses the local `outputs/seed/T-W5-01_W5_V0.mp4` pour clip for `B3_01` ($0.00) and spends $0.05 on `B1_01`. Cached inputs incur zero incremental generation cost.
* Generation normalizes native resolution and resamples native frame indices if needed. Evaluation strictly checks the delivered file (`848x480, 81 frames @ 16 fps`). Local edits use lossless H.264 coding after 4:2:0 conversion to avoid compression changes elsewhere.
* `evaluate --judge-mode live` and `audit-judge` enable paid judging on cache misses. Single-turn clips sample milestone-aligned frames `[0, 8, 16, 32, 40, 48, 64, 80]` (every whole second `0..5 s` plus `0.5 s` and `2.5 s`); edit turns send six matched BEFORE/AFTER full-resolution labeled pairs `[0, 16, 32, 48, 64, 80]`. Set `VLM_JUDGE_BACKEND`, `VLM_JUDGE_MODEL` and `VLM_JUDGE_REASONING` or pass `--judge-model` (and optional `--tasks B1_01 B3_01` for partial systems). The default fal model is `openai/gpt-6.3-astra` (`reasoning=true`); secondary audit defaults to `anthropic/claude-opus-5.5`.
* `--usd-budget` applies per judge run. Every uncached attempt reserves USD 0.25 before dispatch and reconciles to provider-reported cost on return. Set `--generation-budget` separately to compare declared per-turn generation costs in the matched-budget compute ledger.
* Use `--split full` to include all 73 turns. Keep held-out reports private. The report schema stores decoupled scores (`precision_score`, `presentation_fitness`, `photorealism_raw`, `graphic_clarity_raw`, `temporal_coherence`, `seam_score`, `preservation_score`), hard `constraint_violations`, `joint_score`, `joint_pass`, and structured `rsi_feedback`.
* For edits, `--mask-dir` accepts custodian-provided boolean NumPy arrays named like `B3_03_T2.npy` of shape `(480,848)` or `(81,480,848)`.

```powershell
python -m boundary_bench.cli evaluate --submissions "$root/submissions/pure_code" --out "$root/reports/pure_code" --split seed --judge-mode live --judge-model openai/gpt-6.3-astra --usd-budget 1.5
python -m boundary_bench.cli evaluate --submissions "$root/submissions/hybrid_ref" --out "$root/reports/hybrid_ref" --split seed --tasks B1_01 B3_01 --judge-mode live --judge-model openai/gpt-6.3-astra --usd-budget 0.6
python -m boundary_bench.cli compare "$root/reports/pure_code" "$root/reports/pure_dit" "$root/reports/hybrid_ref" --out "$root/comparison"
python -m boundary_bench.cli audit-judge --report-dir "$root/reports/pure_code" --submissions "$root/submissions/pure_code" --sample-size 6 --judge-model anthropic/claude-opus-5.5 --out "$root/audit/pure_code"
```

## Live Seed Validation & Cross-Judge Audit (Verified)

On the 8-task seed suite (10 turns for `pure_code` and `pure_dit`, 3 turns for `hybrid_ref` on `B1_01`/`B3_01`) judged blindly by `openai/gpt-6.3-astra`:

- **`D1_symbolic_precision`** (`C1_01`, `C2_01` T1–T2): `pure_code` **2/2 PASS** (`Precision=1.000`, `Graphic_raw=0.980`, `Preservation=1.000`, `Joint=0.975`) vs `pure_dit` **0/2** (`Precision=0.085`, `Preservation=0.000`, `Joint=0.000`).
- **`D2_perceptual_organic`** (`D1_01`, `D2_01`): `pure_dit` achieves `Photoreal_raw=0.875` (`Precision=0.750`) vs `pure_code` `Photoreal_raw=0.025` (0/2 pass; Wan 2.2 Turbo also missed framing/lighting details caught cleanly by the judge).
- **`D3_dual_demand`** (`B1_01`, `B2_01`, `B3_01` T1–T2, `B4_01`): `pure_code` achieves `Precision=1.000`, `Preservation=0.998`, `Photoreal_raw=0.043` (0/4 pass); `pure_dit` achieves `Photoreal_raw=0.849`, `Precision=0.193`, `Preservation=0.000` (0/4 pass); `hybrid_ref` passes `B1_01` (`Precision=1.000`, `Photoreal_raw=0.890`, `Graphic_raw=0.980`, `Seam=1.000`, `Joint=0.861`) and exposes `B3_01`'s cropped-inset ceiling (`Photoreal_raw=0.360`).
- **Cross-Judge Reliability (`openai/gpt-6.3-astra` vs `anthropic/claude-opus-5.5`, 15 stratified clips / 138 atomic rubrics)**: Pass/Fail agreement **100.0%** (Cohen's $\kappa = 1.000$), `joint_score` Pearson $r = 1.0000$ (MAE $= 0.0099$), `precision_score` $r = 0.9779$, `photorealism_raw` $r = 0.9832$, rubric exact agreement **89.9%** (`124/138`), within-1 agreement **99.3%** (`137/138`).
