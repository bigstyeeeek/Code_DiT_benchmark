# CodeDiT-Bench

**Pipeline-Agnostic Capability Boundary Benchmark for Code, DiT, and RSI Video Generation**

CodeDiT-Bench v2 (`boundary_bench/`) maps the intrinsic capability boundaries between procedural code generation, Diffusion Transformer (DiT) synthesis, and adaptive/hybrid or RSI-evolved video generation systems across diverse real-world domains — **without tying tasks to any fixed production pipeline (`W1`–`W6` / `H1`–`H6`)**.

---

## v2 Capability-Boundary Benchmark (`boundary_bench/`, Primary)

- **60 pipeline-agnostic tasks (73 turns)** across **3 intrinsic demand regimes × 11 real-world domains**, partitioned into `seed` (**8 tasks / 10 turns**), `dev_opt` (**22 tasks** for RSI), and `eval_heldout` (**30 tasks**).
- **10 multi-turn surgical edit tasks** (including 3 three-turn cumulative drift tasks) and **10 minimal-contrast capability-flip pairs** (`contrast_pairs.json`).
- **One Unified Blind Standard for All Systems**: Pure-Code, Pure-DiT, Hybrid, and RSI candidates are scored identically with zero paradigm leakage, reporting **decoupled orthogonal axes** (`precision_score`, `presentation_fitness`, `photorealism_raw`, `graphic_clarity_raw`, `temporal_coherence`, `seam_score`, `preservation_score`), mandatory `constraint_violations`, symmetric bottleneck-gated `joint_score` / `joint_pass`, and structured `rsi_feedback`.
- **Calibrated Frontier VLM Judge**: Defaults to `openai/gpt-6.3-astra` (`reasoning=true`) via fal `openrouter/router/vision` (also supporting `anthropic/claude-opus-5.5`, `google/gemini-3.1-pro-preview`, direct OpenAI/Anthropic/Gemini) with milestone-aligned full-resolution frames, paired BEFORE/AFTER edit frames, visual prompt-injection defense, content-addressed caching, and cross-judge reliability auditing.

### Intrinsic Capability Demand Regimes (`boundary_bench/`)

| Regime | Task IDs | Domains | Core Capability Demands | Split (`seed/dev/heldout`) |
|---|---|---|---|---|
| **`D1_symbolic_precision`** | `C1`–`C4` | `stem_derivation`, `data_infographic`, `ui_state_machine`, `precision_kinematics` | Exact formulas/text/data, kinematics, multi-turn graphic edits (`graphic_clarity`) | `2 / 6 / 8` (16) |
| **`D2_perceptual_organic`** | `D1`–`D3` | `human_dexterity_acting`, `organic_nature_fluid`, `cinematic_optics_vfx` | Human hands/expression, fluid/weather/nature, optical lighting (`photoreal_organic`) | `2 / 6 / 8` (16) |
| **`D3_dual_demand`** | `B1`–`B4` | `symbolic_photoreal_coexistence`, `boundary_locked_evolution`, `interactive_local_revision`, `quantitative_3d_physics` | Simultaneous high precision + photorealism, spatial locks, zero-drift edits, quantitative 3D physics (`mixed` / `photoreal_organic`) | `4 / 10 / 14` (28) |

For the complete v2 evaluation protocol (including the theoretical and empirical justification for one unified decoupled standard over system-specific standards) see [`boundary_bench/EVALUATION_PROTOCOL.md`](boundary_bench/EVALUATION_PROTOCOL.md) and [`boundary_bench/README.md`](boundary_bench/README.md).

### v2 Quick Start

```powershell
# 1. Build & validate all 60 tasks, 10 contrast pairs, schemas and zero-leakage public manifests
python -m boundary_bench.cli build
python -m boundary_bench.cli validate

# 2. Run offline adversarial & contract test suite (28 tests, $0 API spend)
python -m unittest boundary_bench.test_benchmark boundary_bench.tasks.test_validate -v

# 3. Generate seed baselines (pure_code is $0; --dry-run inspects fal cost before spending)
python -m boundary_bench.cli run-seed --systems pure_code
python -m boundary_bench.cli run-seed --systems pure_dit hybrid_ref --dry-run

# 4. Evaluate blindly with flagship VLM judge (cached in boundary_bench/cache/vlm_v2/)
python -m boundary_bench.cli evaluate --submissions boundary_bench/outputs/boundary_v2/submissions/pure_code --out boundary_bench/outputs/boundary_v2/reports/pure_code --split seed --judge-mode live --judge-model openai/gpt-6.3-astra --usd-budget 1.5
python -m boundary_bench.cli compare boundary_bench/outputs/boundary_v2/reports/pure_code boundary_bench/outputs/boundary_v2/reports/pure_dit boundary_bench/outputs/boundary_v2/reports/hybrid_ref --out boundary_bench/outputs/boundary_v2/comparison
python -m boundary_bench.cli audit-judge --report-dir boundary_bench/outputs/boundary_v2/reports/pure_code --submissions boundary_bench/outputs/boundary_v2/submissions/pure_code --sample-size 6 --judge-model anthropic/claude-opus-5.5 --out boundary_bench/outputs/boundary_v2/audit/pure_code
```

### Verified Seed Benchmark & Cross-Judge Audit Highlights

On the 8-task seed suite (10 turns each for `pure_code` and `pure_dit` via Wan 2.2 Turbo 480p, plus 3 reference hybrid turns on `B1_01`/`B3_01`) judged blindly by `openai/gpt-6.3-astra` and cross-audited by `anthropic/claude-opus-5.5` across 15 stratified clips (138 atomic rubrics):

- **`D1_symbolic_precision`**: `pure_code` passes **2/2** (`Precision=1.000`, `Graphic_raw=0.980`, `Preservation=1.000`, `Joint=0.975`) vs `pure_dit` **0/2** (`Precision=0.085`, `Preservation=0.000`).
- **`D2_perceptual_organic`**: `pure_dit` reaches `Photoreal_raw=0.875` (`Precision=0.750`) vs `pure_code` `Photoreal_raw=0.025` (0/2 pass; the judge also catches Wan 2.2 Turbo framing/lightning defects without false leniency).
- **`D3_dual_demand`**: `pure_code` scores `Precision=1.000`, `Preservation=0.998`, `Photoreal_raw=0.043` (0/4); `pure_dit` scores `Photoreal_raw=0.849`, `Precision=0.193`, `Preservation=0.000` (0/4); `hybrid_ref` passes `B1_01` (`Precision=1.000`, `Photoreal_raw=0.890`, `Graphic_raw=0.980`, `Seam=1.000`, `Joint=0.861`).
- **Inter-Judge Reliability (`gpt-6.3-astra` vs `claude-opus-5.5`)**: Pass/Fail agreement **100.0%** ($\kappa = 1.000$), `joint_score` Pearson $r = 1.0000$ (MAE $= 0.0099$), `precision_score` $r = 0.9779$, `photorealism_raw` $r = 0.9832$, rubric exact agreement **89.9%** (`124/138`), within-1 agreement **99.3%** (`137/138`).

---

## Legacy v1 Workflow Pilot (`seed_bench/`)

The original workflow-oriented pilot (`W1`–`W6`) remains available under `seed_bench/` for historical comparison:

- **60 task families** across **6 workflows** (`W1`–`W6`, 10 tasks each)
- **180 versioned targets** (`V0` baseline + `V1`/`V2` independent edits)
- **120 paired edits** testing edit adherence alongside exterior preservation (`SSIM`, `PSNR`, pixel change fraction)
- Standardized **848 × 480, 81 frames @ 16 fps** delivery format with automated programmatic diagnostics and blind VLM rubric export

---

## Workflow Taxonomy

| Workflow | Category | Production Route | Primary Capability Tested |
|---|---|---|---|
| **W1** | Pure Code | Procedural motion graphics & data visualization | Exact CSV/geometry/clock/text carriers & local edits |
| **W2** | Pure DiT | Text-to-Video natural & physical phenomena | Photographic richness, coherent motion & global relighting |
| **W3** | Hybrid | DiT Text-to-Image plate + code HUD overlay | Static photographic plate with analytic curves & readouts |
| **W4** | Hybrid | Code anchor frames + DiT first/last-frame interpolation | Endpoint silhouette fidelity & smooth intermediate transition |
| **W5** | Hybrid | Code instrument UI + local DiT ROI inpainting | Localized physical dynamics with seam & UI preservation |
| **W6** | Hybrid | Code rigid-body physics simulator + orthographic depth control | Causal contact ordering, trajectory accuracy & visual realism |

For the full Stage 1 data contract, literature mapping, and task specifications, see [`seed_bench/BENCHMARK_TAXONOMY.md`](seed_bench/BENCHMARK_TAXONOMY.md).  
For diagnostic thresholds, physics solver details, and fal.ai cost accounting, see [`seed_bench/README.md`](seed_bench/README.md).

---

## Repository Structure

```text
CodeDiT-Bench/
├── dit_api/                     # DiT client wrappers (fal.ai & lab local MiniMax-H3) with caching & tracing
│   ├── __init__.py
│   ├── fal_client_wrapper.py
│   └── minimax_h3_client.py
├── seed_bench/                  # Benchmark tasks, renderers, physics sim, diagnostics & pilot harness
│   ├── tasks/                   # 60 task families (T-W1-01 .. T-W6-10), each with brief/spec/deltas/rubric
│   ├── BENCHMARK_TAXONOMY.md    # Full taxonomy, workflow contract & literature mapping
│   ├── README.md                # Pilot protocol, diagnostic definitions & billing accounting
│   ├── pilot.py                 # Main CLI runner (offline / evaluate / live / judge)
│   ├── render.py                # Procedural W1 renderer, control-input generators & ffmpeg I/O
│   ├── graphics.py              # W1/W3/W5 procedural graphics primitives
│   ├── phenomena.py             # W2 seeded procedural comparators
│   ├── morph.py                 # W4 anchor & procedural transition utilities
│   ├── w6_physics.py            # W6 512 Hz rigid-body domino/sphere simulator & depth raycaster
│   ├── metrics.py               # Automated geometric, motion, seam & edit-locality metrics
│   ├── diagnostics.py           # Diagnostic aggregation and report formatting
│   ├── vlm_judge.py             # Blind, content-addressed VLM frame rubric judge
│   └── test_pilot.py            # Unit and integration tests
├── .env.example                 # Environment template (fal.ai endpoints, budgets, VLM judge config)
├── .gitignore                   # Excludes .env, caches, traces, generated outputs & media files
├── requirements.txt             # Python package dependencies
└── README.md
```

---

## Quick Start

### 1. Prerequisites
- **Python 3.11+**
- **`ffmpeg`** and **`ffprobe`** available on `PATH`

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Copy `.env.example` to `.env` and fill in your API keys (only required for live DiT generation or VLM judging; offline evaluation works without keys):

```bash
cp .env.example .env
```

Key settings in `.env`:
- `DIT_BACKEND`: Select `fal` (fal.ai cloud) or `minimax_h3` (lab local MiniMax-H3 gateway on `server39` GPU 1)
- `MINIMAX_H3_BASE_URL`: Local MiniMax-H3 endpoint (`http://127.0.0.1:18090` via SSH tunnel, or `http://192.168.162.39:18090` on lab LAN)
- `FAL_KEY` / `FAL_BILLING_KEY`: fal.ai API and billing reconciliation keys (when using `DIT_BACKEND=fal`)
- `DIT_USD_BUDGET`: Hard spend cap (default `5.0`)
- `DIT_DRY_RUN`: Set `true` to prevent any remote API submissions
- `OPENAI_API_KEY` / `VLM_JUDGE_MODEL`: Configuration for blind VLM rubric judging

#### Lab Local MiniMax-H3 Quick Setup (`server39` GPU 1)
1. Forward port `18090` from `server39` (skip if directly on lab LAN `192.168.162.0/24`):
   ```bash
   ssh -J <jumpUser>@10.81.129.61 -L 18090:127.0.0.1:18090 badcode@192.168.162.39 -N
   # or if ~/.ssh/config defines server39:
   ssh -L 18090:127.0.0.1:18090 server39 -N
   ```
2. Verify gateway health:
   ```bash
   python -m dit_api.minimax_h3_client
   ```
3. Run the pilot with MiniMax-H3:
   ```bash
   python -m seed_bench.pilot --live --backend minimax_h3
   ```

### 4. Verify Installation
Run the unit test suite from the repository root:

```bash
python -m unittest seed_bench.test_pilot -v
```

### 5. Run the Seed Pilot
```bash
# Offline mode: regenerates local W1 clips, control inputs, and cached compositions (no API spend)
python -m seed_bench.pilot

# Re-evaluate existing manifest and clips without re-running generation
python -m seed_bench.pilot --evaluate

# Live generation for W6 depth-controlled arm only (estimated ceiling $0.25)
python -m seed_bench.pilot --live-w6

# Full live seed matrix (guarded by DIT_USD_BUDGET)
python -m seed_bench.pilot --live

# Run blind VLM judging on the saved manifest
python -m seed_bench.pilot --judge
```

Additional CLI options:
- `--suite {seed,full}`: Select the 6-task seed pilot or full 60-task suite (default: `seed`)
- `--tasks T-W1-01,T-W3-01`: Run a comma-separated subset of tasks
- `--versions {pilot,all}`: Run pilot versions (`V0`/`V1`) or all versions (`V0`/`V1`/`V2`)

---

## Seed Pilot Highlights

In the 6-task seed pilot (24 clips across `T-W1-01` through `T-W6-01`, 8 paired edits):
- **Pure Code (`W1`)** passes all programmatic geometry, text, and edit-locality checks (`SSIM > 0.999`) at `$0` marginal cost, but lacks photographic texture on natural phenomena (`W2`).
- **Pure DiT (`W2`)** excels on natural-phenomenon richness (`T-W2-01`) but fails exact chart/HUD/physics constraints and breaks edit locality (`0/4` paired edits passed).
- **Hybrid Workflows (`W3`–`W6`)** recover structural, temporal, and physical compliance (`W3` HUD overlay, `W4` FLF anchors, `W5` localized ROI dynamics, `W6` depth-guided rigid-body causality) while preserving exterior fidelity on local edits.

Generated reports (`outputs/seed_boundary_report.md`, `outputs/seed_boundary_report.json`, and `outputs/vlm_rubric_prompts.json`) are written locally under `outputs/` (excluded from Git).
