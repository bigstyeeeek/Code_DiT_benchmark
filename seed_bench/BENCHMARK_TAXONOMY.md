# Code x DiT Boundary Benchmark

## Executive summary

**60 task families, 180 versioned targets, 120 paired edits.** Each of six workflows contributes ten tasks. For each task, V0 is the authored baseline. V1 and V2 independently edit V0. A target describes what to deliver. A pipeline identifies how it was made. Rendering each target by multiple pipelines increases the number of clips, never the number of independent tasks.

The benchmark asks where procedural control, diffusion synthesis and their combination succeed at motion, text, physical behavior and revision. The central comparison is between pipelines on the **same task and version**. W3 deliberately repeats a single HUD layout across ten signals. W1 varies geometry across ten layouts. Consequently an average difference between W1 and W3 also reflects a change in content.

This is the Stage 1 data contract. The existing pilot selects the six 01 tasks and a single edit. New loaders, renderers, metric adapters and judge projection belong to Stage 2. No model scores or validated thresholds for new detectors are implied here.

| Workflow | Target production route | Controlled evidence | Revision test |
|---|---|---|---|
| W1 | Pure procedural motion graphics and data visualization | CSV values, geometry, clock, text carriers | One row, signal or local interval |
| W2 | Pure DiT natural and physical phenomena | Photographic scene, seeded procedural comparator, temporal cues | Global relighting with preserved landmarks and phenomenon |
| W3 | DiT text-to-image plate plus code HUD | Single frozen photograph, analytic signal, unit and text | Conversion or new terminal reading on the same plate |
| W4 | Code anchors plus DiT first/last-frame transition | Two exact silhouettes and an unconstrained liquid intermediate | New endpoint geometry or tint with the same start |
| W5 | Code instrument UI plus local DiT inpainting | Square moving inset, mask, readout and separate card | Card-only changes with the same inset |
| W6 | Code physics simulation plus orthographic depth control | SI state, contacts, projection and frontmost surface depth | Same motion under new light or a new rollout and finish |

## Literature mapping matrix

The links identify the source for each design idea. The checks, task names, thresholds and questions below are local adaptations. No source benchmark clips, scores or leaderboards are pooled.

| Source and borrowed idea | Workflows | Automated evidence | Edit locality and persistence | Blind chain of query (CoQ) |
|---|---|---|---|---|
| [VTR-Bench, arXiv 2610.01499](https://arxiv.org/abs/2610.01499) separates carrier transcription from scene and motion queries across advertising, science, UI, culture and daily life. | W1, W3, W5 | Match text to its carrier, then measure character errors and exact strings at each time. | Keep the correct string on the correct object throughout its visible interval. | Read first, then check whether the associated motion agrees. |
| [TextVBench, arXiv 2610.13412](https://arxiv.org/abs/2610.13412) distinguishes prompt text creation from reference text preservation. | W1, W3, W5 | Associate split OCR spans spatially, then check temporal stability and extra text. | Score replaced text against the new target and untouched text against the paired reference. | Ask separately about punctuation, units and drift. |
| [MotionGraphicsBench, Stanford and Figma](https://huggingface.co/blog/figma-ai/motion-graphics-bench) programmatically verifies 17 requirement types grouped by spatial structure, temporal sequencing and appearance/visibility. | W1, W3, W4 | Check positions, onset, reveal, opacity, shape and color over time. | Preserve unselected elements and their schedules. | Identify layout before testing order and continuity. |
| [CodingVBench, arXiv 2611.36927](https://arxiv.org/abs/2611.36927) tests evaluators using executable programs, pixel generation and controlled behavioral versus hue changes. | W1–W6 | Measure the requested event independently of visual appeal. | Compare appearance-only edits with behavior-sensitive variants where available. | Name the event and cite evidence of completion or omission. |
| [FiVE-Bench, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_FiVE-Bench_A_Fine-grained_Video_Editing_Benchmark_for_Evaluating_Emerging_Diffusion_ICCV_2025_paper.pdf) evaluates six fine-grained edits and preservation. | W1–W6 | Test change inside the target and damage to protected content independently. | Use exterior SSIM for local edits, anchor or identity constraints elsewhere. | Compare matched before/after samples and name collateral changes. |
| [PAI-Studio, Show Lab and Utopai, arXiv 2606.01399](https://arxiv.org/abs/2606.01399) separates foreground preservation, background replacement, camera alignment and relighting. | W3, W5 | Measure plate drift and inspect composite boundaries, lighting and temporal flicker. | Reuse the plate or inset. A stable but visible seam still fails the composite check. | Inspect the edge and its relation to nearby surfaces. |
| [Morpheus, arXiv 2504.02918](https://arxiv.org/abs/2504.02918) evaluates real Newtonian experiments through governing ODEs and physical invariants. | W6 | Check energy, impulse, constraints and flight residuals where applicable. | Recompute the expected state after a parameter edit. | Identify the actors, then ask what caused the motion. |
| [Physics-IQ Verified, arXiv 2606.18943](https://arxiv.org/abs/2606.18943) audits physical prompts and references and emphasizes sample-level scoring. | W2, W5, W6 | Audit initial state and reference validity across fluids, solid mechanics, optics and thermodynamics. | Keep physical conditions fixed under lighting changes. | Distinguish a change in illumination from movement or phase change. |
| [RigidBench, arXiv 2608.15555](https://arxiv.org/abs/2608.15555) supplies simulator rollouts with masks, depth, 6-DoF tracks and contacts. | W6 | Compare projected tracks, visible silhouettes, contact order and depth ordering. | Reuse V0 depth for V1. Rebuild it from V2 parameters. | Count objects and track identity through occlusion and impact. |
| [ChronoMagic-Bench, arXiv 2406.18522](https://arxiv.org/abs/2406.18522) spans biological, human-created, meteorological and physical time lapse. | W2, W4 | Separate change amplitude (MTScore motivation) from temporal coherence (CHScore motivation). | Require the edited endpoint or lighting without losing the intervening process. | Describe how far the scene changed and whether it changed continuously. |

### Coverage and edit vocabulary

VTR carrier shorthand here is AD, SCI, UI, CULT and LIFE. The [paper tables](https://arxiv.org/html/2610.01499v1) use AD, Sci, UI, Cul and DL. Our primary carriers are scientific readouts and interfaces. The other categories are context for the mapping, without a claim of balanced coverage. Physics-IQ also includes magnetism. This suite uses a narrower physical selection plus its own phenomenon domains. W2 optical motion and W5 filling are observational proxies. In particular, the aurora task examines reflection, and the ember task examines plume behavior.

| Local edit types | Closest source concept | What must survive |
|---|---|---|
| `color_alteration`, `global_illumination_shift`, `illumination_and_palette_shift` | FiVE color alteration and CodingVBench appearance control. Relighting is a broader local extension of that taxonomy. | Motion, object identity and layout |
| `value_update`, `timing_update`, `color_and_value_update` | CodingVBench controlled program variants, optionally paired with color | All other signals and their clocks |
| `unit_and_palette_conversion` | Controlled representation change, TextVBench carrier fidelity | Physical signal and untouched plate |
| `card_text_and_color_swap` | Fixed-geometry replacement plus color | Header, fine print, readout and inset |
| `non_rigid_target_morph` | FiVE replacement with non-rigid deformation | Initial anchor and continuous transformation |
| `material_and_parameter_shift` | FiVE material modification plus a controlled parameter intervention | Specified laws and camera, with a freshly derived reference |

FiVE's object replacement without deformation, replacement with deformation, color, material, addition and removal motivate the vocabulary. A card swap is only analogous to rigid replacement. There are no standalone object addition or removal trials. Mixed edits do not identify the independent causal effect of either component. Both W5 alternatives deliberately use the same edit class.

## Standard task package schema

Directory pattern `tasks/T-W{1..6}-{01..10}/`. All package files are ASCII bytes, valid UTF-8 without a BOM. Decode JSON escapes before measuring text. For instance the plus/minus glyph in the first scale card is stored as a JSON escape. Use a CSV parser and preserve leading zeroes in bitstrings.

| File | Contract |
|---|---|
| `brief.md` | Split at the first blank line after newline normalization. Paragraph one is the V0 canonical prompt. Scene & Layout, Temporal Dynamics (81 frames @ 16 fps) and Invariance & Failure Modes specify the extended contract. |
| `spec.json` | Baseline object with string `task_id`, integer `workflow`, slug `archetype`, string `title`, `size=[848,480]`, `fps=16`, `frames=81`, integer `seed`, arm inputs, `literature` and `verification`. New tasks also carry `scene_prompt`. |
| `data.csv` | Required only for W1. Header and ordered records, unique string `label`, no index column. Read colors as #RRGGBB. |
| `delta_1.json`, `delta_2.json` | Independent patches with string `edit_type` and `edit_summary`. W1/W3/W5 include a half-open `box`. W2/W6 set `edit_scope=global`. W4 sets `edit_scope=endpoint_morph`. Remaining keys are replacements, with the W1 row rule below. |
| `rubric.json` | Matching task ID, seven `frame_indices`, two ordered `questions`, one separate `edit_question`, and per-question `scoring_anchors` keyed by strings 0, 1 and 2. |

The literature object contains a nonempty ordered list `primary_benchmarks` (first entry heads the catalog), a local `category`, an array of `capability_axes` and a task-specific `design_rationale`. Verification contains `automated_family`, a list of `primary_gates` and a list of protected `invariants`. Gate names are diagnostic contracts for adapters. They do not invoke Python functions.

### Applying versions

1. Load a fresh V0 for each run. At frame `f=0..80`, normalized progress is `u=f/80` and elapsed time is `s=f/16`. Endpoints are 5 seconds apart. Encoded duration is 81/16 seconds.
2. For W1 select exactly one CSV record by `row == label`, update only keys present in that record, and retain its index. Never mutate the source CSV. Else replace the named baseline fields. A replacement `physics_params` is complete. Keep edit metadata separate from rendering arguments.
3. Versioned parameters override V0 descriptions. For new prompts use the resolved subject, display text, geometry and lighting. Substitute changed attributes in the baseline description before generation. In particular replace W4 target shape, W5 card ID and W2 light. Keep W3 plate and W5 inpaint requests free of UI edits. Freeze seed and generation settings within each comparison.
4. Pixel origin is upper left, x right and y down. Crops, edit boxes, tile and mask rectangles use [left, top, right, bottom) in pixel coordinates. Subtract one from exclusive right/bottom for inclusive drawing APIs. The historical W3 `panel_box` is **inclusive**. Its edit box is [32,304,816,464). Plot boxes and curve endpoints are geometric landmarks. Keep strokes, glyphs and antialiasing inside their assigned regions.

### Seed compatibility boundary

The six 01 prompts preserve original line bytes excluding the line terminator. Load `raw.split("\n\n", 1)[0]` after universal newline decoding. Preserve the old request strings, option ordering, seed 73, disabled expansion where used, and image/video input bytes. The current loader reads the entire brief. A run before Stage 2 can miss cache entries.

**The VLM key also depends on the serialized target.** The current [prompt builder](vlm_judge.py#L32) serializes every spec field except `csv`, and [judge](vlm_judge.py#L199) hashes prompt, clip hashes, backend options and frame settings. For 01 V0/V1 reconstruct the legacy target from the following allowlist, including `size`, `fps`, `frames` and paragraph-one `brief` in every row. Apply the old V1 overwrites before projection.

| Seed | Additional V0 fields for judge | V1 additions or overwrites |
|---|---|---|
| W1 | rows in CSV order, retaining string values | row, value, color, box, with the selected row value an integer |
| W2 | light | light |
| W3 | start, end, unit, color | unit, color, box and rounded start/end in feet |
| W4 | sides, color | sides, color |
| W5 | card, color, roi | card, color, box |
| W6 | light | light |

Use the existing two questions verbatim, appending the seed edit question only with a paired baseline. Keep the [pilot](pilot.py#L24) pure-video detail whitelist and serialization order separate from this judge projection. The original plate and inpaint prompts are stored as W3-01 `plate_prompt` and W5-01 `inpaint_prompt`. The original W6-01 control request concatenates `control_prompt`, a space and `light`. Preserve the original seed renderer and encoding for historical controls. Cache reuse still requires identical media and model settings. For new tasks and V2, project only visible requirements and the requested edit. Never expose route names, task IDs, file paths, control data, literature, scoring rules or solver internals. Update the current hard-coded AFTER (V1) label for V2.

## Rendering and verification by workflow

### W1 · chart_geometry_and_text

`csv` points to the local table. The layout and timing strings supplement the numeric geometry. Use fixed fonts with measured widths, a fixed canvas and stable draw order across versions. Use the pilot's bold font resolution for legacy output. Pin the resolved font and renderer in future run manifests. Neutral axes and connectors are independent of row colors.

| Suffix | Columns after label | Reference construction and locality |
|---|---|---|
| 01 | value, color | Height = round(3 × value × min(1, 1.4u)). Keep the target value above the moving top. |
| 02 | value, color | Width = 520 × value/100 × clamp((f − start)/48, 0, 1). Keep target text in its row. |
| 03 | Supply, Demand | Map x linearly across five rows and y = 390 − 3v. Clip the completed graph at the reveal front. An interior edit covers the two adjoining segments. |
| 04 | value, color | Sweep 3.6 × value × u degrees clockwise. Center round(value × u) with a percent sign. |
| 05 | start_pct, end_pct, color | Draw dim windows and fill the intersection with the passed portion. Only the selected window changes. |
| 06 | value, capacity, color | Tint a fixed tile, roll the integer count and fill a strip by value × u / capacity. |
| 07 | base, delta, color | Validate adjacent base = previous base + delta. Interpolate one signed contribution per 20 frames. Only the last magnitude changes in V1. |
| 08 | cx, cy, radius, color | Scale each radius by 3u² − 2u³. Preserve labels and centers. |
| 09 | angle_deg, omega_deg_s, color, status, badge_color | Integrate signed speed in seconds, wrap at 360 degrees, center a compact ID and angle inside the inner ring. Badge fill is independent of node color. |
| 10 | bits, color | Parse ten characters per row. Draw high above center, low below. Clip at the shared cursor. Include both vertical boundary edges of any edited run. |

### W2 · phenomenon_motion

`phenomenon_domain` is one of meteorological, fluid_dynamics, biological, thermodynamics, optics, phase_change or granular_flow. Render `subject` under `light` using the three `palette` entries as background, subject and highlight references. The offline `comparator` fixes the phenomenon-specific control points, counts, amplitudes or ranges. Use a per-task seeded stream (comparator seed takes precedence), draw random features once and evolve the same features over time. Interpolate specified endpoints over u unless the timing specifies a window. Keep feature realizations identical under relighting. Use the legacy ocean function for the original pair.

Measure foreground movement relative to stationary landmarks after compensating for brightness. Check flash timing, spread, growth or advection as specified per task. Confirm lighting change separately from retention of structure. A natural video need not match a procedural wave pixel for pixel. An intensity change alone cannot establish movement.

### W3 · telemetry_and_plate

Use `plate_prompt` for a single FLUX Schnell image. Cache that image once per task and use the same crop in all frames and versions. For an offline comparator use `plate_theme` and `plate_seed` to select a static landscape with the named landmark. The legacy alpine plate uses seed 1. The lower overlay has an 18 px corner radius. Draw the title and reading left aligned and keep the trace in the right compartment.

For trace position q in [0,u], use r(q) = q − (curve_amp_px / 96) sin(2π × curve_wave_hz × 5q). Coordinates are (331 + 442q, 432 − 96r(q)). Use 90 equally spaced samples, a 5 px line and a 6 px tip. Read the signal at q=u. Compute `(start + (end - start) * r) * display_scale + display_offset` before formatting to `decimals` with comma grouping and the literal unit appended. Use nearest-even rounding. A conversion preserves the underlying measurement. The seed uses the original division by 0.3048 for feet. Compare panel text, tip position and plate separately.

### W4 · anchor_and_transition

Use `shape_library` keyed by resolved `start_shape` and `end_shape`. Multiply normalized coordinates by `radius` and translate by `center`. Angles run clockwise from the top. Regular polygons use unit circumradius. Alternate star radii, repeat the four gear radii per tooth, and use base + amplitude × cos(3θ) for the trefoil. Interpret boxes by half extents, the cross as a union, the ring as an annulus, and the twin disks as two separate circles. Close polygon vertices in order. A cubic path begins with one point followed by control/control/end triples. The `sides` field counts polygon edges, gear teeth, pill caps or the single teardrop tip as appropriate.

Render exact first and last images for first/last-frame conditioning. In the procedural comparison use the original radial formula for 01. For other shapes blend signed distance fields (negative inside) with weight 3u² − 2u³. Subtract sin(πu) times the sum of A1 sin(5θ + 12u) and A2 cos(9θ − 16u) in pixels before thresholding at zero. Interpolate RGB endpoints with the same smooth weight. Lock endpoint masks exactly. Compare raw generated endpoints separately from any enforced anchors. Inspect the interior for motion, abrupt cuts, disappearing shapes and stale source features.

### W5 · instrument_composite

`roi=[64,16,416,368]` extracts a 352 × 352 source. The local mask covers [1,2,350,340) in that crop. Use `source_xy`, `vessel_box` and `level_y` (start and end surface y in full-frame coordinates) to build the guide. Use `liquid_color` for the collected material and `stream_color` for the jet, grain, glint or bubble. Interpolate level over u, with discrete arrivals for drop tasks. For sand, conserve transferred volume across the two bulbs. For electrolysis the moving surface is inside each collector. Inpaint only the inset with `inpaint_prompt`. Keep the source, mask, inset result and composite policy identical across edits.

Place the readout at (240,414) with 44 px type. Interpolate the two `readout_*` endpoints linearly using specified decimals and literal unit. This display is a commanded trajectory, so discrete drops can coexist with a smooth counter. Center header, ID and subtext at x=640 and y=144,222,315 using 19,38,23 px type. The rounded card fills `card_box=[480,80,800,400]` with radius 22. Use a neutral separator at y=264. Card and inset are disjoint. Test readout error, material transport and boundary discontinuity even if card locality passes. Compare gradients across the inset rim with parallel bands on either side, excluding deliberate UI edges, and inspect temporal variation.

### W6 · rigid_rollout_and_depth

Use SI units in `physics_params`. Mass is in kg (including m1 and m2), dimensions in meters, angles in radians and velocities per second. World Y points upward, gravity acts downward, z=0 is the center plane and static supports have infinite mass. Omitted initial velocities are zero. Frictionless translation is the default outside specified rolling systems. Use analytic segments or split integration steps at contact. For numerical evolution use the stated substeps per frame and an independently checked convergence tolerance. Restitution is normal relative separation speed divided by approach speed. Null means no impact.

| Suffix | Reference dynamics | Falsifiable check |
|---|---|---|
| 01, 08 | Hinged uniform rods, inertia mL²/3. Acceleration 1.5g sin(θ)/L. Front foot pivots follow cumulative pitches. Use rolling effective mass 1.4m, ball impulse at height R, then plastic neighbor contacts and floor constraints as in the seed solver. Use each actual pitch for contact limits. | First touch uses gap divided by speed. A stationary downstream rod is contacted at asin((pitch − width)/L). Require distinct ordered onsets, reversal and no penetration. |
| 02 | Fixed-length equal bobs, each governed by the pendulum equation. At bottom transfer tangential speed through the touching row to the opposite end. | Only one departing bob. Compare endpoint rise and bottom speed across cycles. |
| 03 | Solid rolling sphere, acceleration g sin(incline)/(1 + inertia_factor). Redirect tangential speed at the foot without loss. On the level use rolling effective mass for the normal impulse against the free translating block. | Check slope energy including spin, then block onset and separation. |
| 04 | Ballistic segments, outgoing vertical speed = 0.72 × incoming magnitude. | First contact at 1.25 s, then 3.05 and 4.346 s. Height above contact scales by 0.72² per rebound. |
| 05 | Isolated elastic collisions of equal masses exchange velocities. | Three transfers, momentum and kinetic energy conserved. |
| 06 | Ballistic center clears the wall, then contacts the horizontal far pad at center height R. Sum the geometric series of rebound durations. At its finite limit constrain the ball to the pad and continue horizontal motion. | Measure minimum sphere-to-wall clearance over the whole crossing and test pad containment. |
| 07 | θ'' = −g sin(θ)/L, measured from downward vertical. Use the full nonlinear equation at 1.15 rad. | Check constant radius, energy and period against a converged trajectory. |
| 09 | One-dimensional contact impulse J = (1+e)(v1−v2)/(1/m1+1/m2). Subtract J/m1 from v1, add J/m2 to v2. | Momentum is conserved. Energy loss follows e=0.9. |
| 10 | Tread k starts at first_edge_x + k × width and height (3−k) × drop for k=0..3. Test swept sphere contact with faces and corners. | Four distinct top contacts, with no hit on a vertical riser. |

Project using the shared `camera`. For yaw a and pitch b, right = (cos a, 0, −sin a), far = (sin a, 0, cos a), up = (0, cos b, 0) + far × sin b. Add scaled right and negative up dot products to `origin_px`. Ray direction is right cross up. Keep nearest surface depth z and encode clamp(depth_bias − depth_gain × z, depth_clip) as grayscale with the declared background depth. Reuse this buffer for visibility and RGB. Append resolved appearance and illumination to `control_prompt` for new requests. Verify contacts in simulator space. Generated RGB supports only image-space evidence of identity, motion and apparent interpenetration.

## Evaluation protocol

1. **Freeze inputs.** Register task, version, pipeline, seed, model revision, control hashes, prompt and encoding settings. Check 81 decodable frames, frame rate, size, blank output and invalid references. Report any frame resampling. Keep pre-composition and delivered metrics separate.
2. **Test completion.** Evaluate all 81 delivered frames. Extract expected geometry or signals independently from spec and CSV. Check observed pixels or tracks against them. Exact transcription includes case, separators, units and precision. Track missing and extra text separately. Retain event timing error in frames, position error in pixels, mask IoU, color error, order violations and trajectory residuals as appropriate. Calibrate remaining numeric tolerances on held-out controls before comparing pipelines. Leave unimplemented or indeterminate gates unscored.
3. **Test the requested change.** Pair V1 and V2 separately with V0 from the same pipeline and seed. Require the correct versioned target throughout its applicable interval. A shared first frame, a future bit or an unrevealed segment need not visibly change yet. A no-op cannot pass by preservation alone. For W4 require the same start, coherent intermediate change and correct final target. For global edits compare landmarks or the version-specific rollout, without imposing a local exterior threshold.
4. **Test preservation.** For W1, W3 and W5 require `outside_ssim > 0.99` using [preservation](metrics.py#L337) on paired clips. The function averages luminance SSIM over disjoint 8 × 8 windows wholly outside the half-open box and across frames. Also report exterior RGB changes and worst frame. Require exact exterior identity on uncompressed procedural layers. Recheck encoded deliveries. Test protected content inside the box separately, such as a second line crossing a changed segment.
5. **Blind review.** Show samples 0, 10, 25, 40, 55, 68 and 80 in order. For edits show paired BEFORE and AFTER samples. Ask Q1 for literal text or structure, Q2 for dynamics and Q3 only for a paired edit. Preserve the legacy wording even where it combines checks. Record question index, score (0 failure, 1 partial, 2 full, null uncertain), evidence indices and observations. Use only supplied indices. Score visible evidence before comparing with the expected answer. A seven-frame judgment cannot confirm every collision or exclude single-frame flicker.
6. **Report coverage and uncertainty.** Report planned, rendered, evaluable and passed counts for each route, workflow and version. Present completion, preservation, edit success, visual quality and judge coverage separately. An edit succeeds only if completion, change and applicable preservation gates all pass. Report unknowns and failures alongside conditional rates and a passed/planned lower bound. Average questions over non-null answers with denominators. Average versions within task before equal-weight workflow means. Compare pipelines on matched task IDs. For paired intervals resample task IDs within workflows, keeping versions, routes and seeds together. Ten tasks per workflow make intervals exploratory.

Before accepting an adapter, challenge it with a frozen frame, a swapped label, a misplaced but readable number, an unchanged edit, an off-box recolor, a sharp inset seam, a hard anchor cut and a premature collision as applicable. Confirm that palette-only edits do not trigger a false motion failure. These are proposed evaluator controls, outside the 180 authored targets.

## Full 60-task catalog

The source column gives the first literature entry in each spec. Other mappings remain in the packages and matrix. Gates below refer to the delivered version and applicable edit checks.

### W1

| Task ID | Title | Archetype | Primary literature source | V1 edit type | V2 edit type | Verification gates |
|---|---|---|---|---|---|---|
| T-W1-01 | Regional volume | vertical_bars | MotionGraphicsBench | color_and_value_update | color_and_value_update | bar height, synchronous growth, exact text, outside SSIM > 0.99 |
| T-W1-02 | Quota progress | horizontal_bars | MotionGraphicsBench | color_and_value_update | color_and_value_update | onset order, quota width, exact text, outside SSIM > 0.99 |
| T-W1-03 | Crossing forecasts | dual_line | MotionGraphicsBench | value_update | value_update | vertex error, crossing count, reveal front, exact text, outside SSIM > 0.99 |
| T-W1-04 | Capacity dials | radial_gauges | MotionGraphicsBench | color_and_value_update | color_and_value_update | sweep angle, live percent, exact text, outside SSIM > 0.99 |
| T-W1-05 | Pipeline windows | gantt_timeline | MotionGraphicsBench | timing_update | timing_update | activation frames, playhead position, exact text, outside SSIM > 0.99 |
| T-W1-06 | Production scorecards | kpi_cards | MotionGraphicsBench | color_and_value_update | color_and_value_update | count trajectory, strip ratio, exact text, outside SSIM > 0.99 |
| T-W1-07 | Variance bridge | waterfall_chart | MotionGraphicsBench | color_and_value_update | color_alteration | cumulative endpoints, connector continuity, stage timing, exact text, outside SSIM > 0.99 |
| T-W1-08 | Portfolio quadrants | bubble_quadrant | MotionGraphicsBench | color_and_value_update | color_and_value_update | disk centers, radius trajectory, exact text, outside SSIM > 0.99 |
| T-W1-09 | Orbital telemetry | orbital_clockwork | MotionGraphicsBench | color_and_value_update | value_update | angular speed, angle wrap, badge identity, exact text, outside SSIM > 0.99 |
| T-W1-10 | Logic analyzer | logic_waveforms | MotionGraphicsBench | timing_update | timing_update | bit values, edge timing, cursor position, exact text, outside SSIM > 0.99 |

### W2

| Task ID | Title | Archetype | Primary literature source | V1 edit type | V2 edit type | Verification gates |
|---|---|---|---|---|---|---|
| T-W2-01 | Basalt storm surf | storm_surf | Physics-IQ Verified | global_illumination_shift | illumination_and_palette_shift | spray motion, flash timing, light direction and hue, anchor stability |
| T-W2-02 | Valley inversion | cloud_inversion | ChronoMagic-Bench | global_illumination_shift | illumination_and_palette_shift | fog front displacement, summit visibility, light direction and hue, anchor stability |
| T-W2-03 | Submerged ink fan | ink_diffusion | Physics-IQ Verified | global_illumination_shift | illumination_and_palette_shift | plume spread, centroid descent, light direction and hue, anchor stability |
| T-W2-04 | Orchid opening | orchid_bloom | ChronoMagic-Bench | global_illumination_shift | illumination_and_palette_shift | corolla area, stem displacement, light direction and hue, anchor stability |
| T-W2-05 | Rising embers | ember_plume | Physics-IQ Verified | global_illumination_shift | illumination_and_palette_shift | spark rise, intensity decay, light direction and hue, anchor stability |
| T-W2-06 | Pool caustics | underwater_caustics | Physics-IQ Verified | global_illumination_shift | illumination_and_palette_shift | ridge displacement, band contrast, light direction and hue, anchor stability |
| T-W2-07 | Cooling basalt skin | lava_crust | ChronoMagic-Bench | global_illumination_shift | illumination_and_palette_shift | crust coverage, seam continuity, light direction and hue, anchor stability |
| T-W2-08 | Aurora over water | aurora_fjord | Physics-IQ Verified | global_illumination_shift | illumination_and_palette_shift | curtain travel, reflection correlation, light direction and hue, anchor stability |
| T-W2-09 | Window frost | frost_dendrites | ChronoMagic-Bench | global_illumination_shift | illumination_and_palette_shift | branch retention, tip advance, light direction and hue, anchor stability |
| T-W2-10 | Windblown sand | dune_ripples | Physics-IQ Verified | global_illumination_shift | illumination_and_palette_shift | crest drift, grain velocity, light direction and hue, anchor stability |

### W3

| Task ID | Title | Archetype | Primary literature source | V1 edit type | V2 edit type | Verification gates |
|---|---|---|---|---|---|---|
| T-W3-01 | Alpine elevation | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-02 | Coastal air speed | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-03 | Geothermal temperature | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-04 | Reef depth | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-05 | Reservoir storage | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-06 | Turbine output | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-07 | Desert traverse | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-08 | Ice core mass | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-09 | Forest rainfall | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |
| T-W3-10 | Harbor pressure | elevation_curve | TextVBench | unit_and_palette_conversion | color_and_value_update | formatted reading, curve tip, plate lock, outside SSIM > 0.99 |

### W4

| Task ID | Title | Archetype | Primary literature source | V1 edit type | V2 edit type | Verification gates |
|---|---|---|---|---|---|---|
| T-W4-01 | Silver polygon melt | polygon_melt | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-02 | Star collapse | star_to_octagon | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-03 | Closing aperture | ring_to_medallion | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-04 | Rounding monolith | monolith_to_pill | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-05 | Folding shield | chevron_to_shield | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-06 | Machined trefoil | trefoil_to_gear | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-07 | Twin fusion | twin_to_diamond | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-08 | Crystal droplet | crystal_to_teardrop | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-09 | Retracting cross | cross_to_triangle | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |
| T-W4-10 | Expanding waist | hourglass_to_octagon | ChronoMagic-Bench | non_rigid_target_morph | color_alteration | first/last mask IoU, target order and tint, intermediate motion, cut detection |

### W5

| Task ID | Title | Archetype | Primary literature source | V1 edit type | V2 edit type | Verification gates |
|---|---|---|---|---|---|---|
| T-W5-01 | Beaker pour | beaker_pour | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | stream connection and fill, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-02 | Burette titration | burette_titration | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | drop cadence and tint, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-03 | Crucible melt | crucible_melt | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | pool area and pellet loss, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-04 | Cylinder filling | cylinder_fill | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | meniscus rise, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-05 | Espresso extraction | espresso_shot | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | crema above coffee, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-06 | Sand transfer | hourglass_sand | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | opposed bulb volumes, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-07 | Gas collection | electrolysis_cell | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | bubble ascent and displacement, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-08 | Condenser drip | condenser_drip | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | drop arrivals and steps, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-09 | Oil sight glass | hydraulic_sightglass | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | oil level versus ticks, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |
| T-W5-10 | Solar collector | solar_condensate | PAI-Studio | card_text_and_color_swap | card_text_and_color_swap | downslope transport, readout sequence, card text and fill, rim seam, outside SSIM > 0.99 |

### W6

| Task ID | Title | Archetype | Primary literature source | V1 edit type | V2 edit type | Verification gates |
|---|---|---|---|---|---|---|
| T-W6-01 | Seven domino cascade | domino_chain | RigidBench | global_illumination_shift | material_and_parameter_shift | seven ordered onsets, sphere reversal, contact gaps, track continuity, depth order |
| T-W6-02 | Five ball cradle | newtons_cradle | Morpheus | global_illumination_shift | material_and_parameter_shift | single outgoing bob, bottom speed transfer, energy residual, track continuity, depth order |
| T-W6-03 | Ramp to sliding block | inclined_ramp | RigidBench | global_illumination_shift | material_and_parameter_shift | rolling acceleration, block onset, horizontal impulse, track continuity, depth order |
| T-W6-04 | Three diminishing rebounds | damped_bounce | Morpheus | global_illumination_shift | material_and_parameter_shift | three impacts, apex ratios, horizontal velocity, track continuity, depth order |
| T-W6-05 | Billiard relay | billiard_chain | Morpheus | global_illumination_shift | material_and_parameter_shift | three speed transfers, momentum residual, elastic energy, track continuity, depth order |
| T-W6-06 | Barrier clearance | projectile_barrier | RigidBench | global_illumination_shift | material_and_parameter_shift | positive wall clearance, pad impact, ballistic arcs, track continuity, depth order |
| T-W6-07 | Large angle pendulum | nonlinear_pendulum | Morpheus | global_illumination_shift | material_and_parameter_shift | length residual, nonlinear period, energy residual, track continuity, depth order |
| T-W6-08 | Uneven domino run | variable_dominoes | RigidBench | global_illumination_shift | material_and_parameter_shift | six ordered onsets, variable contact angles, sphere reversal, track continuity, depth order |
| T-W6-09 | Unequal mass impact | asymmetric_collision | Morpheus | global_illumination_shift | material_and_parameter_shift | momentum balance, relative separation speed, impact time, track continuity, depth order |
| T-W6-10 | Four descending treads | staircase_bounce | RigidBench | global_illumination_shift | material_and_parameter_shift | four distinct contacts, edge clearance, restitution ratio, track continuity, depth order |
