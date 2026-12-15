# Code x DiT boundary benchmark

Run from the repository root with Python 3.11+, Pillow, NumPy, SciPy, requests, python-dotenv, fal-client, ffmpeg and ffprobe. Keep fonts and codec versions fixed for repeatability.

```powershell
python -m unittest seed_bench.test_pilot -v
python -m seed_bench.pilot
python -m seed_bench.pilot --evaluate
```

The default regenerates the local W1 clips, control inputs and cached compositions offline. Missing rows are marked offline. `--evaluate` remeasures the existing manifest using its clips, the original W4 download, task data and the two W4 anchor PNGs. It preserves the recorded run accounting. Archive a report before starting another run.

Only `--live-w6` and `--live` enable fal requests. The former allows generation solely for the W6 depth arm with a $0.25 estimated ceiling. The latter permits the full matrix up to $5. A smaller DIT_USD_BUDGET takes precedence and DIT_DRY_RUN=true disables submissions. Cache keys include input hashes. A pending marker protects uncertain submissions against duplicate charges. Reconcile an empty marker with fal before any retry.

The matrix contains 24 deliveries across six tasks. W1 is the procedural comparator, W2 is text-to-video, and W3 through W6 are specialized workflows. Tasks 1, 3 and 5 have one edit. Each delivery uses 848 × 480, 81 frames at 16 fps. Native model videos are sampled uniformly, including endpoints.

## Expanded suite

See [BENCHMARK_TAXONOMY.md](BENCHMARK_TAXONOMY.md) for the literature matrix, schema, version rules, catalog and gate definitions. Task identity and production pipeline are separate. The full suite has 60 tasks and 180 targets. Each target has a local procedural delivery and a text-to-video comparison. Tasks in W3 through W6 add a specialized pipeline. This gives 480 planned deliveries, including 180 local clips, before accounting for unavailable media.

```powershell
python -m seed_bench.pilot --suite full --tasks T-W1-04,T-W3-04,T-W6-10
python -m seed_bench.pilot --suite full --versions pilot
python -m seed_bench.pilot --suite full
python -m seed_bench.pilot --suite full --evaluate
```

- The default `--suite seed` uses the original 24 rows. The full suite defaults to `--versions all`. Both suites accept a comma-separated task filter within their own catalog. The pilot schedule requests V0 everywhere and V1 for W1, W3 and W5, giving 240 rows across all 60 tasks.
- Apply V1 and V2 independently to V0. Compare each edit with V0 in its own pipeline. Do not chain edits. Preserve leading zeroes in the timing CSV. The original six briefs use paragraph one for generation. Their V0/V1 judge specs use the historical allowlist and questions. The 15 DiT rows in the default matrix share 13 request keys through plate and inset reuse.
- Full runs write clips to `outputs/full/`, controls to `outputs/full/controls/<task_id>_V<version>_*`, reports to `outputs/full_boundary_report.json` and `.md`, and jobs to `outputs/full_vlm_rubric_prompts.json`. A filtered run replaces the selected suite's report. Evaluation and judging use the entire saved manifest. Use a separate working directory with the package on PYTHONPATH to preserve prior results.
- Offline generation accepts cache hits and records misses as offline. No missing model result is replaced by a procedural clip. `--judge` is separate and can submit uncached requests when configured. Seven samples (0, 10, 25, 40, 55, 68, 80) support semantic review. The judge sees visible targets and paired version labels. A sampled answer cannot establish uninterrupted motion.
- `render.task(id, version)` accepts an integer seed or canonical ID. `frame(id, f/80, spec)` returns a Pillow RGB frame. `inputs_for_task(id, version)` returns paths for the applicable FLF anchors, ROI and mask, or depth video. `render.simulate_task(spec)` returns read-only cached states indexed by frame and body with channels (x, y, vx, vy, angle, angular velocity), event times in seconds and diagnostic data. Use the dense domino trace for contacts. Its sampled velocity channels are finite differences. Pendulum events denote turning points, cradle events denote transfers, and ramp events mark the foot and block contact.

### Expanded automated gates

| Workflow | Evidence and limitations |
|---|---|
| W1 | Test the per-frame row, arc, segment, strip, window, disk, node or bit level against the authored clock. For edits, compare changed stroke pixels only when revealed. This layout-specific test can penalize legitimate alternate layouts. |
| W2 | Compute richness and require active frame changes plus a phenomenon signature such as paired flashes, plume spread, reflected brightness, crystal extension or cooling. A global edit needs a mean RGB shift on at least 80% of frames and correlated spatial structure. These are visual proxies for the phenomenon. |
| W3 | Check curve geometry and progression, stationary plate and formatted glyph footprints. Reuse one plate across versions. Apply unit conversion before rounding. |
| W4 | Check anchor masks including holes and separate components, terminal color coverage, motion and cuts. A shape change and a tint change have different final-mask requirements. The raw FLF delivery is evaluated without replacing its endpoints. |
| W5 | Inspect the instrument crop, progressing level or transferred material, readout footprint and rim. The card gate checks changed glyphs and fill separately. The local baseline uses simplified 2-D material guides. |
| W6 | Use event-split hinged bodies, analytic ballistic and collision segments, or the nonlinear pendulum solution. RGB and depth share nearest-surface geometry. Compare visible projected silhouettes over the moving region and verify altered timing against the new rollout. Track IoU assumes a fixed camera and contrasting background. Generated pixels cannot prove conservation laws. |

`task_valid` reports completion. `edit_applied` reports paired change and preservation. Inspect both when determining overall success. `strict_locality_ok` requires outside SSIM above 0.99. The historical seed V1 gate retains its original locality rule. Color and glyph thresholds are sensitive to typography, antialiasing and compression. Review exact text, human preference and naturalness independently. Report unavailable clips and unmatched pairs alongside rates.

## Interpreting the original seed diagnostics

All thresholds are exploratory and specific to the task layouts. The tests include positive examples, failure cases and independent geometric checks. Scores use all 81 frames or 80 adjacent pairs. Pixel diagnostics use the declared layout and reference geometry.

- **T-W1-01** detects colored rectangular components before checking normalized chromaticity, centers, 96 px widths, baseline and CSV proportions. The count must be four from frame 3 onward. Each bar starts near zero, grows on at least 20 steps, advances at 10, 25, 40 and 55, and finishes within 5 px of its value at frame 80. The edited bar must also reach the requested height within 3 px. All three other height traces must agree within 3 px.
- **T-W2-01** reports original-grid one-pixel horizontal and vertical luminance autocorrelation, mean normalized RGB range and coherent motion. The block matcher searches shifts on a quarter-scale grid, requires a residual improvement and checks neighboring directions. Static blocks receive no motion credit. Random noise can be colorful. Read the diagnostics together. Smooth procedural motion can also score well.
- **T-W3-01** measures the overlay independently of the top 300 rows. It tracks the tip, samples a column-centroid polyline, checks horizontal coverage, slope, aspect and length, and tests dense growth. The background has separate spatial and motion diagnostics. Static plates must stay within one mean intensity level of the first frame and of adjacent frames.
- **T-W4-01** uses unpinned normalized native FLF frames. Foreground retains substantial components separated from the border color, including intentional holes. Endpoint silhouette IoU tolerates a different fill. The 79 interiors contribute foreground area, eroded-mask high-frequency texture and luminance spread. Adjacent mask IoU and shape motion test progression. Boundary and maximum jumps divide the larger boundary MAE and the largest overall MAE respectively by median interior adjacent RGB MAE, floored at 0.01.
- **T-W5-01** measures the stream and surface within the requested crop. A narrow vertical warm feature and a widening region of warm liquid near the bottom support a pour. Surface rise compares the first and last six-frame medians. The four sides each contribute four inner and four outer samples per normal. The seam ratio compares the cross-border RGB step with neighboring steps with a one-level stabilizer. The report also gives the jump between band means and its frame-to-frame variation. A ratio above 2 with a mean jump above 10 flags a hard seam. Deliberate graphic edges can contribute.
- **T-W6-01** tracks a circular contour in the left lane and discovers seven upright zones in the initial upper-body band. It tests ordered first motion, proximity at first impact, incoming motion before each outgoing response, post-impact displacement, visibility and jumps. Active coverage counts adjacent pairs with supported translations or tracked sphere motion. Blank frames, missing tracks or unresolved zones fail the combined gate. These are fixed-camera observations. Large camera or scale changes can defeat the detector. Only simulator states support a numerical nonpenetration claim.

### W6 simulation

A solid sphere rolls on a plane with effective mass 1.4 times its mass. Its normal impulse uses restitution 0.55 and transfers angular momentum about the first hinge. Each domino uses a slender-rod mass distribution and finite rectangular contact geometry. Leading feet are fixed hinges. Free acceleration is `3g sin(theta)/(2L)`. Substeps at 512 Hz split at incoming impacts. For pitch D, thickness W and length L the first contact angle is `asin((D-W)/L)`.

For moving pairs the limiting feature switches from the upstream tip against the downstream rear face to the lower rear vertex against the upstream face. The solver projects resting contact drift and solves coupled plastic angular impulses, removing tensile reactions. The final piece meets a floor stop. The tests project all pairs onto both rectangles' axes at every stored substep, check the sphere and floor, and allow 1e-12 m roundoff. Orthographic rays intersect the sphere and oriented boxes per pixel. The nearest surface sets depth in a shared buffer. The encoded depth map conditions generation only.

### Edit and semantic evidence

Outside the edit box, PSNR uses RGB MSE and SSIM uses fully exterior 8 × 8 luminance windows. Exact equality has infinite PSNR, represented by JSON null with outside_identical=true. Changed fraction and p95 use maximum absolute channel error per pixel-frame. Historical seed locality requires changed fraction above 10 intensity levels below 0.05 or SSIM above 0.95. A successful edit also needs target evidence on at least 80% of frames and task-specific checks. W3 and W5 require foreground lettering changes as well as the new color. A successful card edit and convincing fluid dynamics are separate findings.

Exact transcription, semantic compliance and photorealism require a calibrated VLM or human panel. `outputs/vlm_rubric_prompts.json` exports task-specific jobs with clip paths, edit pairs, requested values, questions and a response schema. No judge runs automatically. The JSON report retains traces, separate region metrics, per-request provenance and per-clip areas. The Markdown report summarizes them. One seed cannot establish a general model ranking.

## Accounting

| Arm | Model and input | Cold tariff estimate, USD |
|---|---|---|
| W1 | Local rendering | 0 |
| W2 | [Wan Turbo T2V](https://fal.ai/models/fal-ai/wan/v2.2-a14b/text-to-video/turbo/api), 480p | 0.05 |
| W3 | [FLUX Schnell](https://fal.ai/models/fal-ai/flux/schnell/api), 848 × 480 plate | 0.003 |
| W4 | [Wan Turbo I2V](https://fal.ai/models/fal-ai/wan/v2.2-a14b/image-to-video/turbo/api), first and last PNG | 0.05 |
| W5 | [Wan VACE](https://fal.ai/models/fal-ai/wan-vace-14b), inpainting with 352 × 352 ROI and mask | 0.2025 |
| W6 | Same VACE with depth control and preprocessing disabled | 0.2025 |

The pilot pins the endpoints in DiTConfig. Nine T2V calls, one image, one FLF and two VACE calls total $0.908 at the configured tariffs. VACE uses 81 output frames at $0.04 per 16 frames. No elapsed time enters costs. Tariffs can change.

Cold creation estimates include a generation even for a warm cache. Marginal edit estimates charge only new inputs within the pair. W3 and W5 reuse the same source. Actual run totals exclude hits. Only a matching [billing event](https://fal.ai/docs/platform-apis/v1/models/billing-events) with cost_total supports settlement. cost_estimate_nano_usd divided by 1e9 is an estimate, with a tariff fallback. Incomplete settlement or pending submissions leave the settled total null. Never add the estimate to the settled amount.

Native area divides the model artifact's original pixels times frames by one delivered clip, even on cache hits. A still counts once and an upscaled crop can exceed 1. Visible area measures the composited footprint, excluding the W3 panel or counting just the W5 crop. The pair table shows V0. Individual rows retain both ratios for every version.

## Design references

These are local diagnostics inspired by the following evaluations. Their published scores are not reproduced.

- [VTR-Bench](https://arxiv.org/abs/2610.01499), [TextVBench](https://arxiv.org/abs/2610.13412), [MotionGraphicsBench](https://huggingface.co/blog/figma-ai/motion-graphics-bench) and [CodingVBench](https://arxiv.org/abs/2611.36927) inform temporal text review, programmatic checks and structured judging.
- [FiVE-Bench](https://github.com/MinghanLi/FiVE-Bench) and [PAI-Studio](https://showlab.github.io/PAI-Studio/) motivate separate edit, preservation and boundary measurements.
- [Morpheus](https://arxiv.org/abs/2504.02918), [Physics-IQ Verified](https://arxiv.org/abs/2606.18943) and [RigidBench](https://arxiv.org/abs/2608.15555) motivate physical event checks and explicit verification.
- [ChronoMagic-Bench](https://arxiv.org/abs/2406.18522) motivates checking transition progress and continuity separately.

