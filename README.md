# CodeDiT-Bench

**Capability Boundary Benchmark for Pure-Code, Pure-DiT, and Hybrid (W3–W6) Video Generation**

CodeDiT-Bench evaluates where procedural code rendering, Diffusion Transformer (DiT) synthesis, and their hybrid combinations succeed or fail across motion graphics, temporal text fidelity, physical behavior, and local video editing.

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
├── dit_api/                     # fal.ai DiT client wrapper with caching, tracing & budget guard
│   ├── __init__.py
│   └── fal_client_wrapper.py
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
- `FAL_KEY` / `FAL_BILLING_KEY`: fal.ai API and billing reconciliation keys
- `DIT_USD_BUDGET`: Hard spend cap (default `5.0`)
- `DIT_DRY_RUN`: Set `true` to prevent any remote API submissions
- `OPENAI_API_KEY` / `VLM_JUDGE_MODEL`: Configuration for blind VLM rubric judging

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
