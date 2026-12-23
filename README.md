# CodeDiT-Bench

**Unified Capability-Boundary Evaluation System on CodeDiT-Bench Tasks for Code, DiT, Hybrid, and RSI Video Generation**

This repository pairs the full benchmark task corpus and multimodal assets from [`LuyangLyu/CodeDiT-Bench`](https://github.com/LuyangLyu/CodeDiT-Bench) (`v1`: 60 core tasks + 8 contrast pairs; `v1_full`: 120 full tasks + 16 contrast pairs; 12 SHA-256 verified assets; plus a curated 8-task `seed` split) with our **unified Law 1–3 blind evaluation engine** (`boundary_bench/`), **zero-leakage generator manifests**, **isolated read-only `codex_cli` VLM judge (`gpt-6.3-astra`)**, and **lab MiniMax-H3 DiT gateway client** (`dit_api/`).

---

## Core Benchmark & Evaluation Suite (`boundary_bench/`, Primary)

- **Reference Task Corpus (`tasks/v1`, `tasks/v1_full`, `tasks/seed`, `assets/`)**:
  - **120 tasks (`v1_full`) / 60 core tasks (`v1`) / 8 representative tasks (`seed`)** spanning `R1_pure_code`, `R2_pure_dit`, and `R3_hybrid` across **11 subtasks**, `3s–12s @ 24 fps (1280×720)`, **20 multi-turn local-edit tasks** (2-turn and 3-turn), **14 quantitative physics tasks** across 5 analytic/RK4 physics models (`incline`, `projectile`, `pendulum`, `elastic_collision_1d`, `bounce`), **12 verified multimodal assets** (4 SVG, 4 PNG, 4 OBJ meshes), and **8 / 16 minimal-contrast capability-flip pairs**.
  - **Zero-Leakage Public Manifests (`manifest_public.jsonl`)**: Automatically strips `regime`, `subtask`, `axes`, `metrics`, `constraints`, `rubrics`, `physics_ref`, `frontier_failure_analysis`, and `hypothesis` so generators choose their own execution pipeline purely from natural-language requirements and available API descriptions.
- **One Unified Blind Standard (Law 1–3)**:
  - **Law 1 (System Blindness)**: Evaluators never see `system_id`, `paradigm_tag`, generation code, scripts, file paths, or compute ledgers.
  - **Law 2 (Decoupled Multi-Axis Profile)**: Reports `precision_score`, `graphic_clarity_raw (G)`, `photorealism_raw (R)`, task-derived `presentation_fitness` (`G`, `R`, or `min(G, R)`), `temporal_coherence` (incorporating Turn-1 stability rubrics and all-frame freeze/blank/jump diagnostics), `seam_score`, and Turn ≥ 2 `preservation_score` (including Turn `1 -> k` cumulative drift and no-op edit checks).
  - **Law 3 (RSI-Safe Symmetric Bottleneck Gate)**: Computes $J_{\text{soft}} = m \cdot Q$ where $m = \min_{k \in A} s_k$, blocks passing on any violation, zeros fatal failures and multiplies the score by 0.60 per distinct nonfatal violation (with smooth `0/1/2` rubric partial credit and code-level 2D-vector photorealism clamping `R <= 0.20`), and emits structured `rsi_feedback` + `lexicographic_rank_key` for safe recursive self-improvement.
- **CLIP + DINOv2** (`eval/vision_metrics.py`) measure temporal continuity, public instruction alignment, protected edit regions and reference image fidelity. The comparison matrix shows these baselines alongside fused Law 1–3 scores. Physics, OCR, freeze detection and atomic VLM ratings retain their separate roles.
- **Flagship Blind VLM Judge (`eval/vlm_judge.py`)**:
  - **Local Isolated Read-Only `codex_cli`** (`gpt-6.3-astra`, `$0.00`): runs `codex exec -m gpt-6.3-astra -s read-only -C <outside_temp_dir> --skip-git-repo-check --ephemeral --ignore-rules --no-subagents` with stripped environment variables so the judge only sees labeled sampled PNGs and blind rubric JSON.
  - Also supports `fal` (`openrouter/router/vision`, default `openai/gpt-6.3-astra`, audit default `anthropic/claude-opus-5.5`), `openai`, `openai_compat`, `anthropic`, and `gemini`, with content-addressed caching and USD budget guards.

### Evaluation options

`--video-metrics` aliases `--vision-mode`. The default `live` requires CLIP and DINOv2. With `auto`, check the summary for a load failure. Both `off` and `fast` skip these metrics. Each failed authoritative non-region Track 1 constraint multiplies precision by 0.65 before scoring.

Higher VLM scores always mean better results, including seamless integration. OCR samples 16–24 frames when available, except for start-only targets. Independent transcriptions can resolve misses and weak reads while confident near-miss typos still fail. Freeze detection requires both adjacent and roughly half-second comparisons to indicate stillness.

`python -m boundary_bench.cli pairwise-elo DIR_A DIR_B --judge-backend codex_cli` compares common turns in both orders using eight matched frame pairs. For native dual MP4s use `--send-video` with `gemini` or `openai_compat` and a video-capable model. The [reports](boundary_bench/README.md#blind-pairwise-elo) include controllability, realism and overall Elo with task-bootstrap intervals.

### Task Distribution (`boundary_bench/tasks/`)

| Regime | Subtasks | `v1` | `v1_full` | Curated `seed` |
|---|---|---:|---:|---|
| **`R1_pure_code`** | `R1a_stem_derivation`, `R1b_data_infographic`, `R1c_ui_motion_graphics`, `R1d_cad_kinematics` | 12 | 24 | `R1_01`, `R1_05` |
| **`R2_pure_dit`** | `R2a_human_acting`, `R2b_organic_fluid_nature`, `R2c_cinematic_vfx` | 12 | 24 | `R2_01`, `R2_05` |
| **`R3_hybrid`** | `R3a_weak_layer`, `R3b_keyframe_interp`, `R3c_local_coupled_edit`, `R3d_global_3d_physics` | 36 | 72 | `R3a_01`, `R3b_01`, `R3c_01` (2-turn), `R3d_01` (physics) |
| **Total** | **11 subtasks + 12 verified assets** | **60 (8 pairs)** | **120 (16 pairs)** | **8 tasks (9 turns)** |

See [`boundary_bench/EVALUATION_PROTOCOL.md`](boundary_bench/EVALUATION_PROTOCOL.md) and [`boundary_bench/README.md`](boundary_bench/README.md) for the full mathematical specification, anti-reward-hacking safeguards, and CLI flags.

---

## Quick Start

### 1. Prerequisites & Installation
- **Python 3.11+** with **`ffmpeg`** and **`ffprobe`** on `PATH`.
```powershell
pip install -r requirements.txt
```

### 2. Offline Build, Validation & Contract Tests (`$0` API Spend)
```powershell
# Generate seed_index.json and zero-leakage manifest_public.jsonl for seed / v1 / v1_full
python -m boundary_bench.cli build

# Validate all 120 tasks, 12 asset SHA-256 checksums, contrast pairs, and zero-leakage manifests
python -m boundary_bench.cli validate

# Run full offline unit test suite (contracts, 5 physics models, preservation, Codex-CLI/fal mocks, e2e)
python -m unittest boundary_bench.tasks.test_validate boundary_bench.test_benchmark dit_api.test_minimax_h3 -v
```

### 3. Generation & Blind Evaluation
```powershell
# Dry-run seed baselines (defaults to local MiniMax-H3 gateway)
python -m boundary_bench.cli run-seed --systems pure_code
python -m boundary_bench.cli run-seed --systems pure_dit hybrid_ref --dit-backend minimax_h3 --dry-run

# Evaluate with CLIP + DINOv2 and the isolated read-only Codex CLI judge
$root = "boundary_bench/outputs/boundary_v2"
python -m boundary_bench.cli evaluate --submissions "$root/submissions/pure_code" --out "$root/reports/pure_code" --split seed --judge-mode live --judge-backend codex_cli --judge-model gpt-6.3-astra --usd-budget 0

# Offline diagnostics without neural models or a VLM judge
python -m boundary_bench.cli evaluate --submissions "$root/submissions/pure_code" --out "$root/reports/diagnostics" --vision-mode off --judge-mode none

# Compare multiple systems across regimes, 11 subtasks, contrast pairs, and routing oracle
python -m boundary_bench.cli compare "$root/reports/pure_code" "$root/reports/pure_dit" "$root/reports/hybrid_ref" --out "$root/comparison"
```

---

## Lab Local MiniMax-H3 Setup (`dit_api/`)

`dit_api/minimax_h3_client.py` connects to the lab MiniMax-H3 HTTP gateway (`server39` GPU 1, port `18090`) and automatically disables environment proxy hijacking (`trust_env = False`) for `localhost`, `127.0.0.1`, LAN (`10.*`, `192.168.*`, `172.16-31.*`), and Tailscale (`100.64.0.0/10`) hosts.

```powershell
# Forward port 18090 when off-LAN (or use ssh server39-h3 if configured in ~/.ssh/config)
ssh -L 18090:127.0.0.1:18090 server39 -N

# Check gateway health
python -m dit_api.minimax_h3_client
```

Copy `.env.example` to `.env` to configure `DIT_BACKEND` (`minimax_h3` or `fal`), `MINIMAX_H3_BASE_URL`, `VLM_JUDGE_BACKEND` (`codex_cli`, `fal`, `openai`, `anthropic`, `gemini`), and optional API keys.

---

## Repository Structure

```text
CodeDiT-Bench/
├── boundary_bench/              # Primary benchmark corpus & unified Law 1-3 evaluation system
│   ├── assets/                  # 12 SHA-256 verified multimodal assets (SVG, PNG, OBJ) + registry.json
│   ├── tasks/
│   │   ├── seed/                # Curated 8-task seed index & zero-leakage manifest_public.jsonl
│   │   ├── v1/                  # 60 core reference tasks, 8 contrast pairs & manifest_public.jsonl
│   │   ├── v1_full/             # 120 full reference tasks, 16 contrast pairs & manifest_public.jsonl
│   │   ├── catalog.py           # Split loader, zero-leakage manifest builder, task eval profile derivation
│   │   ├── validate.py          # Zero-dependency strict Draft-07 & corpus/SHA-256 validator
│   │   └── test_validate.py     # Contract & negative-control unit tests
│   ├── schema/                  # task.schema.json, submission.schema.json, eval_report.schema.json
│   ├── eval/                    # video_io, physics_gt (5 models), trackers, preservation, ocr_eval,
│   │                            # vision_metrics (CLIP/DINOv2), scoring (Law 1-3 + RSI),
│   │                            # vlm_judge (codex_cli + cloud), pairwise_elo, runner, compare
│   ├── baselines/               # Zero-leakage public-manifest baselines (pure_code, pure_dit, hybrid_ref)
│   ├── results/seed_v2/         # Historical v2 seed validation & cross-judge reliability snapshots
│   ├── cli.py                   # CLI entrypoint (build / validate / run-seed / evaluate / pairwise-elo / compare / audit-judge)
│   ├── EVALUATION_PROTOCOL.md   # Full Law 1-3 mathematical & anti-cheat protocol
│   ├── README.md                # Detailed CLI & judging guide
│   └── test_benchmark.py        # Offline unit & end-to-end test suite
├── dit_api/                     # DiT client wrappers (MiniMax-H3 local gateway + fal.ai) with caching
├── seed_bench/                  # Legacy v1 workflow pilot (W1-W6, preserved for historical comparison)
├── .env.example                 # Configuration template (MiniMax-H3, fal, Codex CLI / VLM judge)
├── requirements.txt             # Python dependencies
└── README.md
```

---

## Legacy v1 Workflow Pilot (`seed_bench/`)

The original workflow-oriented pilot (`W1`–`W6`, 60 task families / 180 versioned targets) remains preserved under [`seed_bench/`](seed_bench/README.md) for historical reference (`python -m unittest seed_bench.test_pilot -v`).
