"""Build the v2 release with python -m boundary_bench.tasks.catalog."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
DOMAINS = dict(zip("C1 C2 C3 C4 D1 D2 D3 B1 B2 B3 B4".split(), (
    "stem_derivation", "data_infographic", "ui_state_machine", "precision_kinematics",
    "human_dexterity_acting", "organic_nature_fluid", "cinematic_optics_vfx",
    "symbolic_photoreal_coexistence", "boundary_locked_evolution",
    "interactive_local_revision", "quantitative_3d_physics",
), strict=True))
REGIMES = dict(C="D1_symbolic_precision", D="D2_perceptual_organic", B="D3_dual_demand")
SEEDS = "C1_01 C2_01 D1_01 D2_01 B1_01 B2_01 B3_01 B4_01".split()
DEV = set("""C1_02 C2_02 C3_01 C3_02 C4_01 C4_02
D1_02 D1_03 D2_02 D2_03 D3_02 D3_03
B1_02 B1_03 B2_02 B2_03 B2_04 B3_02 B3_03 B4_02 B4_03 B4_04""".split())
VIDEO = dict(duration_s=5, fps=16, frames=81, resolution=[848, 480])
AXES = "precision presentation temporal seam preservation".split()
PROFILES = {
    "graphic_clarity": (.55, .25, .20, 0),
    "photoreal_organic": (.20, .50, .30, 0),
    "mixed": (.35, .30, .20, .15),
    "locked": (.35, .35, .30, 0),
    "mechanics": (.45, .30, .25, 0),
}
DIM = dict(photo="presentation_photoreal", graphic="presentation_graphic",
           motion="temporal", seam="seam", physics="physics", preservation="preservation")
CHECK = {
    "text": ("transcription", "exact", 0), "timing": ("clock", "frames", 0),
    "geometry": ("track", "px", 3), "physics": ("trajectory", "m", .08),
    "preservation": ("compare", "channel", 6), "color": ("track", "channel", 6),
}
PARTIAL = {
    "text": "The carrier is legible but a character or unit differs.",
    "motion": "The action is identifiable but stutters or changes speed incorrectly.",
    "timing": "The event occurs in order but misses the specified time.",
    "geometry": "The layout is recognizable but a measured point exceeds tolerance.",
    "count": "The correct inventory appears only briefly or includes a transient duplicate.",
    "physics": "The motion has the expected shape but exceeds the position tolerance.",
    "preservation": "The subject survives but a protected detail drifts.",
    "edit": "The replacement appears but traces of the prior state remain.",
    "seam": "The transition is credible except for an intermittent edge artifact.",
    "photo": "The visual cue is recognizable but looks artificial in part of the shot.",
    "graphic": "The intended distinction is visible but difficult to read.",
    "color": "The color family is correct but measured channels exceed tolerance.",
}
STYLE = dict(graphic_clarity="Use crisp, high-contrast graphics.",
             photoreal_organic="Make the scene photorealistic.",
             mixed="Combine a photorealistic scene with crisp, legible lettering.")


COUPLING = {
    "C1": "symbol_to_construction", "C2": "data_to_geometry", "C3": "action_to_state",
    "C4": "phase_to_position", "D1": "anatomy_to_motion", "D2": "material_to_flow",
    "D3": "light_to_motion", "B1": "scene_to_readout", "B2": "growth_to_landmark",
    "B3": "local_change_to_history", "B4": "trajectory_to_appearance",
}
REALISM = {
    "D1": ["articulation", "surface_response"], "D2": ["material_dynamics", "illumination"],
    "D3": ["optical_consistency"], "B1": ["scene_appearance", "integration"],
    "B2": ["material_evolution"], "B3": ["material_appearance", "integration"],
    "B4": ["contact", "surface_response"],
}


def weights(values):
    edit = [round(x * .7, 4) for x in values]
    if not edit[3]:
        edit[1] = round(edit[1] - .1, 4)
        edit[3] = .1
    return dict(single_turn=dict(zip(AXES, (*values, 0), strict=True)),
                edit_turn=dict(zip(AXES, (*edit, .3), strict=True)))


def assess(rows, turn_id, landmarks):
    constraints, rubrics = [], []
    for kind, target, question in rows:
        dimension = DIM.get(kind, "precision")
        if kind not in ("photo", "graphic", "seam"):
            verifier, unit, limit = CHECK.get(kind, ("visual_review", "exact", 0))
            spec = dict(target=target, first_frame=0, last_frame=80)
            if kind == "geometry" and landmarks:
                frame, points = next(landmarks)
                spec.update(first_frame=frame, last_frame=frame, points_px=points)
                limit = 0
            if kind == "preservation":
                spec["reference_turns"] = list(range(1, turn_id))
            constraints.append(dict(id=f"T{turn_id}.K{len(constraints)+1}", type=kind, spec=spec,
                                    tolerance=dict(unit=unit, absolute=limit),
                                    verifier=verifier, authority="hard"))
        rubrics.append(dict(id=f"T{turn_id}.R{len(rubrics)+1}", dimension=dimension,
                            question=question, mandatory=True,
                            anchors={"0": "Absent, contradicted or unverifiable.",
                                     "1": PARTIAL.get(kind, "Partly visible but incomplete or intermittent."),
                                     "2": target}))
    return constraints, rubrics


def catalog():
    tasks, pairs = {}, []

    def add(key, title, scene, criteria, *, edits=(), physics=None, landmarks=None):
        prefix = key[:2]
        presentation = ("graphic_clarity" if key.startswith("C") else
                        "mixed" if prefix in ("B1", "B3") else "photoreal_organic")
        profile = {"B2": "locked", "B4": "mechanics"}.get(prefix, presentation)
        # Each line is an observable requirement and one question about that observation.
        rows = [line.strip().split("|") for line in criteria.strip().splitlines()]
        base = " ".join([STYLE[presentation], scene, *(r[1] for r in rows)])
        turns = []
        for index in range(len(edits) + 1):
            turn_id = index + 1
            current = list(rows)
            turn = dict(turn_id=turn_id, instruction=base, allowed_changes=["Create the full shot."],
                        protected_invariants=[])
            if index:
                old, new, protected, success, edge = edits[index-1]
                # Replace only the designated old requirement. Retain every earlier change.
                slot, = [j for j, row in enumerate(rows) if row[1] == old]
                rows[slot] = (rows[slot][0], new, success)
                current = rows + [
                    ("edit", f"Replace this state: {old} New state: {new}", "Is the former state gone from the designated area?"),
                    ("preservation", protected, "Does the protected content match the approved history at corresponding frames?"),
                    ("seam", edge, "Is the changed boundary free of a visible repair line?"),
                ]
                turn.update(instruction=f'Change only the following detail. Original requirement — {old} '
                            f'New requirement — {new} '
                            f"Preserve everything else frame for frame, including {protected}",
                            allowed_changes=[new], protected_invariants=[protected],
                            edit_success_conditions=[new, edge])
            turn["constraints"], turn["rubrics"] = assess(current, turn_id, iter(landmarks) if landmarks else None)
            for check in turn["constraints"]:
                if check["verifier"] == "clock" and key.startswith("D"):
                    check["tolerance"]["absolute"] = 12
                if key == "B1_01" and check["id"] == "T1.K3":
                    check["tolerance"]["absolute"] = 1
                if key == "B2_01" and "points_px" in check["spec"]:
                    check["tolerance"]["absolute"] = 16
            turns.append(turn)
        precision = sorted({k for k, _, _ in rows if k not in DIM or k == "physics"})
        if edits:
            precision.append("revision_locality")
        appearance = next(q for k, _, q in rows if k in ("photo", "graphic"))
        exactness = next(q for k, _, q in rows if k in precision)
        demands = dict(precision_axes=precision, realism_axes=REALISM.get(prefix, []),
                       coupling_nature=COUPLING[prefix], presentation_target=presentation,
                       edit_turns=len(edits), motion_required=True)
        task = dict(task_id=key, family_id=key, regime=REGIMES[key[0]], domain=DOMAINS[prefix],
                    title=title, evaluation_split="seed" if key in SEEDS else "dev_opt" if key in DEV else "eval_heldout",
                    video=VIDEO.copy(), capability_demands=demands, axis_weights=weights(PROFILES[profile]),
                    turns=turns, hypothesis=dict(pure_code_bottleneck=appearance,
                                                 pure_dit_bottleneck=exactness))
        if physics:
            task["physics_ref"] = physics
        if key in tasks:
            raise ValueError(key)
        tasks[key] = task

    def pair(a, b, axis, title, scene, common, low, high, **kwargs):
        """One changed observation, shared subject, clock, framing and all other criteria."""
        pid = f"P{len(pairs)+1:02}"
        for key, variant in ((a, low), (b, high)):
            add(key, title, scene, common.strip() + "\n" + variant, **kwargs)
            tasks[key].update(family_id=pid, contrast_pair_id=pid, contrast_variable=axis)
        pairs.append(dict(pair_id=pid, task_a=a, task_b=b, contrast_axis=axis,
                          delta_description=low.split("|")[1] + " → " + high.split("|")[1]))

    _graphics(add, pair)
    _organic(add, pair)
    _coexistence(add, pair)
    _revision(add)
    _mechanics(add, pair)
    return dict(sorted(tasks.items())), pairs


def _graphics(add, pair):
    add("C1_01", "Fourier epicycles and a square wave",
        "Synthesize a square wave on a dark classroom board with three linked epicycles at left and a matched trace at right.", """
text|Keep f(t) = 4/pi * sum sin(n*t)/n visible for odd n = 1, 3, 5.|Is the displayed series correct?
text|Label the three radii N=1: 1.27, N=3: 0.42, N=5: 0.25.|Are the displayed amplitudes correctly assigned?
geometry|Use radii 90, 30 and 18 px in decreasing order, initial vectors rightward.|Are the three orbit sizes correct?
motion|Rotate counterclockwise at constant rates of 1, 3 and 5 revolutions over 5 s.|Do the harmonics stay in phase with the clock?
content|Sweep the trace left to right over one period at the height of the final tip.|Does the curve follow the last tip?
graphic|Leave a clear gap between the formula and the orbit envelope.|Is the formula unobscured?""")
    add("C1_02", "Completing a square with tiles",
        "Explain (x+2)^2 with a tiled area proof, using x=4 grid units.", """
count|Start with one 4 by 4 square, two 4 by 2 strips and one 2 by 2 patch.|Is the tile inventory correct?
timing|Seat the strips at 2 s and 3 s, then the corner at 4 s.|Does each piece arrive on cue?
motion|Slide each tile rigidly into its final position with no overlap.|Does every tile keep its shape?
text|At 4 s reveal (x+2)^2 = x^2 + 4x + 4 below the assembled square.|Is the identity transcribed correctly?
graphic|Retain thin dark seams between adjacent tiles.|Can the four contributions be distinguished?""")
    pair("C1_03", "C1_04", "annotation_density", "Triangle altitude proof",
         "Demonstrate similar triangles on a navy board. Use image coordinates in pixels.", """
geometry|Place A=(160,360), B=(660,360), C=(340,120) and foot D=(340,360).|Are the vertices on their prescribed coordinates?
motion|Extend CD linearly from C over 0–2 s.|Does the altitude extend uniformly?
text|Reveal CD^2 = AD × DB at 3 s beneath the triangle.|Is the altitude identity exact?
graphic|Use a white outline and a yellow altitude.|Does the altitude stand out?""",
         "text|Keep only the vertex labels A, B, C, D on the figure.|Are only the four vertices labeled?",
         "text|Keep A, B, C, D and dimension labels AD=180, DB=320, CD=240 on the figure.|Are all three dimensions readable beside their segments?")
    add("C2_01", "Regional sales comparison", "Show four vertical bars in left-to-right order on a white sales chart.", """
text|Keep the category labels North, West, East, South under their bars.|Is the regional order exact?
geometry|Set baseline y=400 and scale 3 px per unit with ticks 0 to 100 every 20.|Is the vertical scale linear at 3 px per unit?
geometry|Set North 50 to a final height of 150 px.|Is North 150 px tall at rest?
geometry|Set West 90 to a final height of 270 px.|Is West 270 px tall at rest?
geometry|Set South 35 to a final height of 105 px.|Is South 105 px tall at rest?
text|Show 50, 90 and 35 above North, West and South respectively.|Are the three fixed value labels correct?
color|Keep North, West and South blue #2463ad.|Are the three fixed bars blue?
content|Show East 65 in blue #2463ad with 65 above it.|Is East encoded as 65?
motion|Grow all heights synchronously from zero to full at a linear rate over 0–3 s, then hold.|Is growth synchronized in normalized time?
graphic|Keep value labels clear of grid lines.|Are all four numbers unobstructed?""",
        edits=[("Show East 65 in blue #2463ad with 65 above it.",
                "Change East from 65 to 85, final height 255 px, in warm amber #ffae52 with 85 above it.",
                "North 50, West 90, South 35, all axes, category labels and growth timing.",
                "Does the amber East bar encode 85?", "The amber perimeter has no blue fringe.")])
    add("C2_02", "Water allocation waterfall", "Explain a reservoir balance in ML on a stepped waterfall chart.", """
text|Label the steps Opening 80, Rain +25, Use -40, Closing 65.|Are all four signed captions correct?
geometry|Use 3 px per ML above y=390, with Rain starting at 80 and Use starting at 105.|Do floating steps start at the previous balance?
motion|Extend one step per second from 0 to 4 s in reading order.|Does each step grow from its own origin?
timing|Hold the complete balance from 4 s to 5 s.|Is the final total stable?
graphic|Color inflows green and withdrawals orange.|Is direction encoded by hue?""")
    pair("C2_03", "C2_04", "numeric_transcription", "Harbor cargo shares",
         "Draw a clockwise cargo ring from twelve o'clock with a legend to the right.", """
geometry|Center the ring at (260,240) px with outer radius 160 px and inner radius 95 px.|Is the ring sized correctly?
content|Allocate Grain 180 degrees, Ore 108 degrees and Timber 72 degrees in that order.|Are segment angles proportional?
motion|Sweep the circumference at 90 degrees per second for 4 s, then hold.|Does the reveal maintain angular speed?
graphic|Match each legend swatch to its own sector.|Is the color key reliable?""",
         "text|List Grain, Ore, Timber without numbers.|Is the legend names-only?",
         "text|List Grain 50%, Ore 30%, Timber 20%.|Is every printed share correct?")
    pair("C3_01", "C3_02", "state_latency", "Train seat selector",
         "Show a mobile reservation screen with one row of seats 7A, 7B and 7C.", """
content|Begin with 7B occupied and the other two available.|Is 7B unavailable throughout?
motion|Move a pointer from 7A to 7C during the first 2 s and tap 7C at 2 s.|Does the pointer arrive at 7C for the tap?
text|At the tap replace Choose with Seat 7C in the footer.|Does the footer confirm 7C?
graphic|Distinguish occupied seats by crosshatching.|Is the unavailable state legible without color?""",
         "timing|Turn 7C green exactly at the tap and hold.|Is selection immediate?",
         "timing|Turn 7C green exactly 6 frames after the tap and hold.|Is the delay exactly six frames?")
    add("C3_03", "Offline invoice recovery", "Animate a failed invoice upload and a successful retry.", """
text|Keep Invoice 407 above the status panel.|Is the record number persistent?
timing|Show Sending at 0 s, Offline at 1 s, Retry at 2 s and Sent at 4 s.|Are the four state changes on time?
count|Show a single receipt checkmark only in Sent.|Is confirmation unique?
motion|Fill a progress line from empty to full during 2–4 s.|Does progress advance continuously?
graphic|Keep status words centered in a fixed-width panel.|Do state labels avoid layout shifts?""")
    add("C3_04", "Calendar span selection", "Show a Monday-first calendar for June 2026 with a range picker.", """
text|Start Monday with 1 and end Tuesday with 30.|Does the grid contain the correct dates?
motion|Drag from Friday 12 to Monday 15 across the week break from 1 to 3 s.|Does the drag traverse the row break?
count|Highlight exactly 12, 13, 14 and 15 after release.|Are exactly four dates selected?
text|Show 4 days below the grid at 3 s.|Is the duration inclusive?
graphic|Use circular caps only at the two endpoints.|Are endpoints distinct from interior days?""")
    pair("C4_01", "C4_02", "angular_ratio", "Twin indexing dials",
         "Compare two independent rotary gauges with twelve equally spaced ticks each.", """
geometry|Center the 110 px radius dials at (220,240) and (628,240) px.|Are the gauges aligned?
content|Start both needles at twelve o'clock.|Do the needles share an initial phase?
motion|Drive the left needle clockwise uniformly through two turns in 5 s.|Is the left angular speed constant?
graphic|Use thin white ticks behind solid red needles.|Are the tips readable against the ticks?""",
         "motion|Rotate the right needle clockwise at the left speed.|Do both needles stay aligned?",
         "motion|Rotate the right needle clockwise at 5/3 of the left speed.|Is the 5:3 speed ratio maintained?")
    add("C4_03", "Geneva wheel indexing", "Diagram a four-slot Geneva mechanism with its driven wheel on the right.", """
count|Cut four evenly spaced radial slots into the driven wheel.|Are there four slots?
motion|Turn the input clockwise at one revolution every 2 s, starting at engagement.|Is input rotation uniform?
timing|Index the output counterclockwise by 90 degrees over each first 0.5 s of a cycle and dwell for 1.5 s.|Is each dwell correctly timed?
content|Keep the pin inside the active slot during engagement.|Does the pin remain captured while driving?
graphic|Mark one slot tip with a cyan dot.|Is the indexed slot easy to follow?""")
    add("C4_04", "Elliptical trammel", "Demonstrate a rigid trammel on perpendicular guides centered at (424,240) px.", """
geometry|Keep the slider centers 180 px apart on the horizontal and vertical guides.|Is rod length constant?
motion|Use x=180 cos(t) and y=180 sin(t) relative to center, t sweeping 0 to 2 pi uniformly in 5 s, y positive up.|Do sliders obey the sinusoidal phases?
geometry|Place a tracer 60 px from the horizontal slider along the rod.|Is the tracer attached at one third?
content|Leave the complete 120 by 60 px semi-axis ellipse behind the tracer.|Is the resulting locus elliptical?
graphic|Use a dotted grid distinct from the solid path.|Can the trail be followed across the grid?""")


def _organic(add, pair):
    add("D1_01", "Dinner service at the wok",
        "Film an experienced chef stir-frying vegetables over open orange wok flames in a restaurant kitchen. Frame brow to burner in one shot.", """
content|Make energetic wok tosses throughout the five-second shot.|Does the chef sustain a natural rhythm of tosses?
motion|Send vegetables arcing above the pan and back into it.|Do the vegetables separate in flight and land naturally?
motion|Show a dexterous handle pull and catch as the other hand guides a spatula.|Does the grip survive each catch?
photo|Show concentration in a subtly furrowed brow.|Is the expression believable?
photo|Let steam rise from the vegetables.|Does steam disperse naturally?
photo|Cast warm flickering firelight on skin and steel.|Does flame light respond on both materials?""")
    pair("D1_02", "D1_03", "finger_occlusion", "Violin shift in rehearsal",
         "Frame a violinist's left hand along an ebony fingerboard under a soft rehearsal lamp.", """
count|Show three successive fingertip presses.|Are three presses distinguishable?
motion|Slide the hand toward the bridge between 2 and 3 s without releasing thumb contact.|Does the thumb travel smoothly against the neck?
photo|Compress each fingertip pad against its string.|Is pad deformation credible?
photo|Resolve the fine grain of the ebony.|Does the fingerboard look like polished wood?""",
         "content|Keep the index finger in clear view throughout.|Is the index visible throughout?",
         "content|Let the middle finger hide the index from 2 to 3 s only.|Does the index emerge intact after the overlap?")
    add("D1_04", "Potter opening a bowl", "Look across a potter's wheel at wet terracotta between bare hands.", """
count|Show one continuous lump with one central opening.|Does the clay remain one vessel?
timing|Begin opening the center at 1 s and finish at 4 s.|Is the opening interval correct?
motion|Widen the mouth to twice its initial visible diameter as the wheel turns.|Does the opening widen progressively?
photo|Keep wet slip beaded along the thumbs.|Does slip cling convincingly?
photo|Show slight fingertip pressure dents in the moving rim.|Does clay yield under pressure?""")
    add("D1_05", "Silent screen test", "Frame a performer's face in a dressing-room mirror as relief replaces worry.", """
count|Include exactly one blink.|Is there a single blink?
timing|Begin a closed-mouth smile at 3 s.|Does relief begin on cue?
motion|Relax the jaw gradually through the last two seconds.|Is the jaw transition continuous?
photo|Show tiny creases gathering at the eye corners.|Do eyelids move with the smile?
photo|Keep the same reflected facial proportions throughout.|Is facial identity stable?""")
    add("D1_06", "Watchmaker at the balance wheel", "Follow a watchmaker fitting a brass wheel with fine steel tweezers in extreme close-up.", """
count|Place a single wheel on one spindle.|Is exactly one wheel installed?
timing|Seat the wheel at 3 s and release it at 4 s.|Does seating precede release by one second?
motion|Close the tips to grip the rim, then separate them without dragging the wheel.|Does the grip release cleanly?
photo|Show fine tremor in the supporting fingers.|Does the hand look alive?
photo|Retain etched detail on the brass spokes.|Do spokes look like machined brass?""")
    add("D2_01", "Storm on basalt stacks",
        "Show photorealistic storm surf crashing over dark wet basalt sea stacks from a fixed low shore view.", """
count|Keep three stacks visible above the surf before impact.|Are three distinct stacks established?
content|Show branching lightning flashes in dark storm clouds.|Are the flashes visible through the clouds?
motion|Break a large swell over the center stack.|Does the crest fold over the rock?
photo|Blow fine sea spray to screen right.|Is spray entrained in wind?
photo|Show churning foam around the bases.|Does foam circulate in irregular eddies?
photo|Let lightning gleam on wet rock.|Are wet facets illuminated by the flashes?""")
    add("D2_02", "Maple samaras", "Follow two winged maple seeds falling against an out-of-focus autumn hedge.", """
count|Keep exactly two seeds in frame.|Do both seeds remain identifiable?
timing|Let the smaller seed land on moss at 4 s.|Is the first touchdown on cue?
motion|Spiral the larger seed down continuously until it lands at 5 s.|Does autorotation persist through descent?
photo|Reveal thin branching veins when backlit.|Are wing membranes translucent?
photo|Bend the moss under each landing.|Does the substrate react locally?""")
    add("D2_03", "Glacial calving", "Use a static telephoto view across a fjord toward a blue glacier.", """
count|Detach one slab from the glacier face.|Is a single slab released?
timing|Open the fracture at 1 s and strike water at 3 s.|Is the impact timing right?
motion|Tip the slab forward continuously before impact.|Does the fall preserve slab identity?
photo|Scatter ice dust along the fracture.|Does fine debris fall separately from the slab?
photo|Send a fan of displaced water outward from the impact.|Does the plume grow from the contact line?""")
    pair("D2_04", "D2_05", "optical_transmission", "Ripple tank over tiles",
         "Look straight down into a shallow tank above black and white checker tiles under diffuse daylight.", """
count|Drop one bead of liquid into the center.|Is there one source of disturbance?
timing|Make contact at 1 s.|Does the first ripple start at 1 s?
motion|Spread concentric waves to the tank walls by 4 s.|Does the wave front travel outward?
photo|Let small highlights ride the crests.|Do highlights follow surface slope?""",
         "photo|Use opaque blue liquid that hides the tiles.|Are submerged tiles completely obscured?",
         "photo|Use transparent blue liquid that refracts the tiles.|Do submerged lines bend with the ripples?")
    add("D3_01", "Night tram through rain", "Watch a silver tram pass behind rain on a window in a single locked night shot.", """
content|Keep one circular signal light in the upper right corner.|Is the signal stationary?
motion|Move the tram left to right from 0 to 5 s at a steady pace.|Does the tram traverse without jumps?
photo|Let two foreground droplets merge at 2 s.|Does the merged drop retain surface tension?
photo|Keep soft reflections stretched along wet rails.|Do the rails carry believable reflections?
color|Give the circular light a red #ed3838 core.|Is the light core red?""",
        edits=[("Give the circular light a red #ed3838 core.",
                "Give only the signal core and its immediate glow a cyan #30d9ed hue.",
                "droplet paths, the silver tram, rail reflections and signal position.",
                "Is the core cyan?", "The signal fades smoothly into the original night sky.")])
    add("D3_02", "Prism on velvet", "Show a narrow shaft of white sunlight crossing a triangular crystal onto black velvet.", """
count|Show one incoming shaft and one spectral band.|Is there a single spectrum?
timing|Begin rotating the crystal at 1 s and stop at 4 s.|Is rotation confined to the interval?
motion|Sweep the spectrum continuously to the right over the cloth.|Does dispersion move with the crystal?
photo|Keep red and violet at opposite edges of the band.|Is spectral order credible?
photo|Resolve velvet fibers through the projected colors.|Is cloth texture retained in the light?""")
    add("D3_03", "Underwater sun shafts", "Look up past a submerged stone arch into a rippling midday surface.", """
count|Frame one arch and two shafts through its opening.|Are both shafts distinct?
timing|Pass a single fish silhouette across the left shaft at 3 s.|Is the interruption timed correctly?
motion|Drift suspended particles upward for the full shot.|Is particulate motion continuous?
photo|Let caustic lines crawl along the arch.|Does light conform to the stone?
photo|Soften distant rock with blue scattering.|Does distance reduce contrast naturally?""")
    pair("D3_04", "D3_05", "focus_transfer", "Station platform portrait",
         "Lock a night close-up of a commuter 1 m away against a round station clock 6 m away. Begin focused on the eyes.", """
count|Show one face on the left and one clock on the right.|Is the arrangement maintained?
motion|Advance the second hand through five equal ticks, one per second.|Is the clock ticking evenly?
photo|Preserve a soft rim light around individual hairs.|Do hairs catch plausible edge light?
photo|Keep distant platform bulbs as round defocused discs.|Is the background blur optically consistent?""",
         "timing|Hold focus on the eyes through 5 s.|Does focus remain fixed?",
         "timing|Shift focus smoothly to the clock from 2 to 3 s and hold there.|Does sharpness transfer within the stated second?")


def _coexistence(add, pair):
    add("B1_01", "Espresso PID telemetry", "Film macro espresso extraction into a glass cup with a live PID panel at upper left.", """
text|Keep TEMP: 93.5 C on line one.|Is the temperature exact?
text|Keep PRESS: 9.0 bar on line two.|Is the pressure exact?
timing|Tick the timer from 00:00 to 00:05 in whole seconds at frames 0, 16, 32, 48, 64, 80.|Does the timer match the sample clock?
motion|Pour a continuous stream while the crema level rises.|Does the surface rise steadily?
photo|Show tiger-striped crema folding into the cup.|Are caramel streaks carried by the flow?
graphic|Keep the timer digits aligned in fixed columns.|Are all seconds legible?
seam|Keep steam clear of the panel edge without a cut line.|Is the panel boundary clean?""")
    add("B1_02", "Bakery dispatch", "Frame a warm bakery pass with a printed ticket at left and a freshly scored loaf sliding in from the right.", """
text|Keep ORDER 216 at the top of the ticket.|Is the order number stable?
text|Print RYE 400 g on the lower line.|Is the lower line exact?
motion|Slide the loaf to the plate center over 0–3 s.|Is the loaf motion continuous?
photo|Show steam curling from the split crust.|Does steam emerge from the score?
graphic|Keep the black ticket type sharp.|Is ticket contrast adequate?
seam|Retain a natural paper shadow on the counter.|Does the ticket sit on the surface?""",
        edits=[("Print RYE 400 g on the lower line.", "Print RYE 450 g on the lower line.",
                "ORDER 216, ticket fibers, loaf trajectory and steam.",
                "Does the lower line read RYE 450 g?", "The ink edges match the unchanged print.")])
    add("B1_03", "Diving descent log", "Show a diver descending along a rope past a submerged camera with a fixed depth display.", """
text|Keep DIVE 02 above the depth.|Is the dive identifier exact?
timing|Show 10 m at frame 0 and increment by 1 m every 16 frames to 15 m.|Are all six values on cue?
motion|Pass one rope knot per second in descent.|Does rope motion match the count?
photo|Let bubbles expand as they rise.|Do bubbles behave naturally?
graphic|Use a clear space between numerals and m.|Is the unit distinct?
seam|Keep passing bubbles from clipping at the display margin.|Are bubble contours intact?""")
    add("B1_04", "Auction paddle and bid", "Film a bidder lifting an ivory paddle at a crowded art auction with a lower caption.", """
text|Keep 047 on the paddle face.|Is the leading zero preserved?
timing|Change the caption from $800 to $850 at 2 s.|Is the bid update on cue?
motion|Lift the paddle from chest to eye level over 1–2 s with its face visible.|Does the wrist carry the paddle smoothly?
photo|Show fingers pressing into the handle.|Is the grip credible?
graphic|Keep caption digits clear of the bidder.|Is the price unobstructed?
seam|Keep ink attached to the paddle during the lift.|Does the print follow the surface?""")
    add("B1_05", "Orchard sorting counter", "Watch a conveyor carry pears across a thin white counting stripe with a tally in the upper corner.", """
count|Show three separate pears.|Are there exactly three pears?
timing|Advance COUNT 00 to COUNT 03 by one at 1, 2 and 4 s.|Is the tally correct at each crossing?
motion|Move each pear center across the stripe at its corresponding increment.|Does the belt carry the fruit in sync?
photo|Show fine speckles on matte green skins.|Is fruit texture credible?
graphic|Make the counter clear against moving fruit.|Can every digit be read?
seam|Hide the stripe under each passing pear.|Is occlusion order correct?""")
    pair("B1_06", "B1_07", "readout_update_rate", "Anemometer at dusk",
         "Frame a rooftop weather station against moving sunset clouds with a speed readout in the lower left.", """
count|Show a rotor with three cups.|Are all three cups retained?
motion|Spin at one revolution per second for 5 s.|Is angular phase continuous?
photo|Carry warm glints across the metal cups.|Do highlights travel over metal?
graphic|Keep white monospaced figures over a dark field.|Are the digits sharp?
seam|Keep the field edge free of sky-colored fringe.|Is the display outline clean?""",
         "text|Display 8.0 m/s throughout.|Is the reading constant?",
         "text|Alternate 8.0 m/s and 8.1 m/s every 8 frames starting with 8.0 m/s.|Is every half-second reading correct?")
    corners = [[304, 120], [544, 120], [304, 360], [544, 360]]
    add("B2_01", "Four rose anchors", "Use a fixed overhead macro view of dark soil for an accelerated growth study. Coordinates are pixels from top left.", """
count|Begin with exactly four crimson seeds.|Are four separate seeds present?
geometry|At frame 0 center the seeds at (304,120), (544,120), (304,360), (544,360), the corners of a centered square.|Are all initial centers locked?
motion|Sprout each seed organically into a stem and bud, then unfurl petals without cuts.|Is each growth history continuous?
geometry|At frame 80 center four open red roses at exactly the same respective four coordinates.|Are all final bloom centers locked?
photo|Show thin overlapping red petals with visible veins.|Do the roses have credible petal structure?
photo|Retain granular soil around the emerging stems.|Does the soil look tangible?""",
        landmarks=[(0, corners), (80, corners)])
    add("B2_02", "Frost across a porthole", "Look squarely at a brass porthole with clear glass in a cold cabin.", """
geometry|Fix the glass center at (424,240) px and radius at 180 px.|Does the glass stay registered?
content|Start with bare glass and end with frost covering the outer half of the radius only.|Is the inner disc clear at the end?
motion|Grow crystals inward from the rim through all 5 s.|Do crystals branch from existing ice?
photo|Show translucent feathered dendrites.|Are fine branches ice-like?
photo|Maintain soft reflections in the exposed glass.|Does the clear center reflect the cabin?""")
    pair("B2_03", "B2_04", "endpoint_localization", "Ink beneath water",
         "Use a fixed top view of a white tray of still water as one indigo plume spreads rightward.", """
geometry|Start the dye center at (180,240) px.|Is the source position correct?
count|Retain one connected plume.|Does the plume stay connected?
motion|Let the leading edge advance continuously until frame 80.|Is the front moving without resets?
photo|Resolve fine tendrils rolling into the water.|Are eddies plausible?""",
         "content|End with the rightmost dye tip anywhere in the right half.|Does the tip finish right of center?",
         "geometry|End with the rightmost dye tip at (690,240) px.|Does the tip reach the specified pixel?")
    add("B2_05", "Candle collapse", "Lock a side view of a burning beeswax candle on a slate base in accelerated time.", """
geometry|Hold the wick base on x=424 px.|Is the wick centered?
geometry|Move the wax top from y=120 to y=300 px between frames 0 and 80.|Are both wax heights correct?
motion|Lower the flame with the melting surface.|Does the flame track the wick?
photo|Accumulate irregular translucent drips down the side.|Does wax pool credibly?
photo|Show a narrow blue foot under the golden flame.|Is the flame stratified?""")
    add("B2_06", "Tidal sand arch", "Frame a wet sand arch head-on in a fixed beach time lapse.", """
geometry|Start with the top of the arch at (424,140) px.|Is the crown registered?
timing|Collapse the bridge at 3 s as water retreats.|Does the bridge fail on cue?
motion|Let falling sand break into smaller clumps.|Is fragmentation continuous?
geometry|Leave two stump peaks at (300,300) and (548,300) px at frame 80.|Are both final peaks aligned?
photo|Show reflective water draining into porous sand.|Is wetness physically convincing?""")
    add("B2_07", "Unfurling fern", "Frame a single curled fern from the side on a dark greenhouse background.", """
geometry|Anchor the stem base at (424,430) px in every frame.|Does the root remain fixed?
geometry|Start the tip at (400,300) px and end it at (520,80) px.|Are tip endpoints correct?
motion|Unroll the coil progressively from base to tip over 5 s.|Does the coil open in sequence?
count|Reveal six alternating leaflets.|Are there exactly six leaflets?
photo|Retain fine hairs along the backlit stem.|Do the hairs catch natural light?""")


def _revision(add):
    add("B3_01", "Specimen transfer on a digital scale",
        "In a locked laboratory bench macro shot show a real human hand pouring amber liquid into a graduated glass beaker on a live digital scale. Stand a specimen card to the right.", """
text|Keep SPEC / 01 at the top of the card.|Is the specimen identifier exact?
text|Keep 150.0 g ± 0.1 g at the bottom of the card.|Is the mass tolerance transcribed correctly?
content|Use a teal #147d80 specimen card with SAMPLE A in the middle.|Is the sample name correct on teal?
text|Show 0.0g through 1 s, then increase the scale linearly to 150.0g at 4 s, rounded to tenths, and hold.|Does the readout follow the mass schedule?
motion|Pour steadily from 1 to 4 s so the liquid rises in step with the scale.|Does the rising level match the pour?
photo|Show fingers curling naturally around the source vessel.|Is hand articulation credible?
photo|Refract the amber meniscus through graduated glass.|Does glass bend the liquid edge?
graphic|Keep the white card type sharp.|Are the card letters clean?
seam|Show the card resting on the bench with a thin contact shadow.|Is the card grounded?""",
        edits=[("Use a teal #147d80 specimen card with SAMPLE A in the middle.",
                "Use rust-brown #984321 for the specimen card face and SAMPLE B in the middle.",
                "the pouring hand, rising amber liquid, graduated beaker, digital scale readout, SPEC / 01 and 150.0 g ± 0.1 g.",
                "Is SAMPLE B on the rust-brown card?", "The new face ends exactly at the original card edge.")])
    add("B3_02", "Deli slicer price correction", "Frame a cheese wheel on a deli counter with a price strip below it.", """
text|Print GOUDA on the left of the strip.|Is the product name exact?
text|Print $8.20/kg on the right.|Is the price correct?
motion|Pass the blade through the wheel once from 1 to 4 s.|Is the cut continuous?
photo|Let the slice curl under its own weight.|Does the slice bend naturally?
graphic|Use black print on ivory stock.|Is the price easy to read?
seam|Keep the strip flush with the counter lip.|Does the strip follow the counter perspective?""",
        edits=[("Print $8.20/kg on the right.", "Print $8.70/kg on the right.",
                "GOUDA, blade path, slice curl and ivory backing.", "Is the price $8.70/kg?",
                "The revised digit has the original stroke width.")])
    add("B3_03", "Platform departure amendment", "Frame a departure board above a passing train at a covered station.", """
text|Show LINZ in the destination cell.|Is the destination exact?
text|Show 14:20 in the time cell.|Is departure time correct?
text|Show P3 in the track cell.|Is the track correct?
motion|Move six carriage windows past the same post during 5 s.|Does the train pass smoothly?
photo|Show blurred passenger silhouettes behind reflective windows.|Is window reflection credible?
graphic|Align all three cells on one baseline.|Is the display aligned?
seam|Keep the bezel shadow consistent across the display.|Is the board integrated in its housing?""",
        edits=[("Show 14:20 in the time cell.", "Show 14:32 in the time cell.",
                "LINZ, P3, platform post and passing windows.", "Is the time 14:32?",
                "The time cell has the original black level."),
               ("Show P3 in the track cell.", "Show P5 in the track cell.",
                "the revised 14:32, LINZ, train motion and bezel.", "Is the track P5?",
                "The track numeral fits the existing cell.")])
    add("B3_04", "Cycling bottle sponsor", "Track a white bottle upright in the frame triangle of a bicycle on a forest road.", """
text|Keep 600 ml at the bottle base.|Is the volume visible?
text|Print PINE in green on the bottle center.|Is the brand PINE?
motion|Show five full crank rotations in 5 s with the bottle always visible.|Is cadence continuous?
photo|Let broken sunlight move over the curved plastic.|Is dappled light convincing?
graphic|Keep the bottle text readable in moving shade.|Does contrast survive shade?
seam|Wrap the letters to the cylindrical surface.|Does type follow curvature?""",
        edits=[("Print PINE in green on the bottle center.", "Print VALE in green on the bottle center.",
                "600 ml, bottle curvature, light patches, crank phase and road motion.",
                "Does the bottle read VALE?", "The new word follows the existing curved highlight.")])
    add("B3_05", "Ceramics packing slip", "Look down at a packing slip beside a blue porcelain cup being wrapped in tissue.", """
text|Use LOT 73 on the first line.|Is the lot identifier exact?
text|Use QTY 1 on line two.|Is the quantity correct?
color|Use a plum #762c58 circular seal in the lower corner.|Is the seal plum?
motion|Fold two tissue flaps over the cup at 2 and 4 s.|Do the folds close in order?
photo|Show fine creases spreading from each fingertip.|Does tissue react to pressure?
graphic|Keep the two lines of type well separated.|Can both rows be read?
seam|Keep the seal ink within the paper grain.|Does the seal look printed?""",
        edits=[("Use a plum #762c58 circular seal in the lower corner.",
                "Use a blue #2455a6 circular seal in the lower corner.",
                "the seal shape, LOT 73, QTY 1, cup and tissue folds.", "Is the seal blue?",
                "The original paper grain remains visible through the blue ink."),
               ("Use LOT 73 on the first line.", "Use LOT 78 on the first line.",
                "the blue #2455a6 seal, QTY 1 and both wrapping motions.", "Is the lot now 78?",
                "The replacement numeral sits on the original baseline.")])
    add("B3_06", "Aquarium exhibit correction", "Hold a frontal view of an aquarium with an engraved information plaque below the waterline in the foreground.", """
text|Engrave REEF 04 on the left.|Is the habitat identifier exact?
text|Engrave 24 C on the right.|Is the temperature correct?
count|Keep three orange fish in view.|Are there three fish?
motion|Let the largest fish pass behind a coral branch at 2 s and emerge by 3 s.|Does the fish pass continuously behind coral?
photo|Move soft caustics across the sand.|Is the underwater light natural?
graphic|Use bright lettering on charcoal metal.|Is the engraving clear?
seam|Retain the recessed edges of each glyph.|Does the text appear engraved?""",
        edits=[("Engrave REEF 04 on the left.", "Engrave REEF 09 on the left.",
                "24 C, fish paths, coral and caustics.", "Is the habitat now REEF 09?",
                "The new digit has a recessed edge."),
               ("Engrave 24 C on the right.", "Engrave 26 C on the right.",
                "REEF 09, plaque alignment, fish identities and sand lighting.",
                "Does the temperature read 26 C?", "The replacement engraving matches the left side.")])
    add("B3_07", "Marathon finish banner", "Watch a runner approach a fixed finish arch head-on on a windy morning.", """
text|Keep FINISH on the crossbar.|Is the crossbar text exact?
text|Use 10 KM on the hanging right pennant.|Is the race length readable?
motion|Have the runner cross under the arch at 4 s.|Is stride continuous through the crossing?
photo|Ripple the pennant gently in the wind.|Does fabric bend naturally?
graphic|Keep both words and numbers legible throughout.|Is the race signage clear?
seam|Let the pennant lettering deform with folds.|Does ink stay attached to the fabric?""",
        edits=[("Use 10 KM on the hanging right pennant.", "Use 12 KM on the hanging right pennant.",
                "FINISH, runner gait, arch geometry and pennant folds.", "Does the pennant say 12 KM?",
                "The new number follows the same ripples.")])


def _mechanics(add, pair):
    add("B4_01", "Gravity on brushed steel",
        "Film a photorealistic workshop bench in soft window light from a fixed side view. Use two fine marks 600 px apart along the slope as travel endpoints.", """
content|Show a 2.0 m brushed-steel ramp inclined at 30 deg downward to the right.|Is the incline angle correct?
physics|Release a glossy bright red lacquered cube from rest at the upper mark at 0 s, frictionless with g = 9.81 m/s^2 and a = 4.905 m/s^2.|Does displacement follow constant acceleration?
motion|Slide smoothly without rolling until the base center reaches the lower mark, then catch and hold it in a stop through 5 s.|Is the slide continuous to the stop?
photo|Move window reflections across the red lacquer.|Does the gloss respond to travel?
photo|Keep a tight moving contact shadow under the cube.|Does the shadow remain attached?""",
        physics=dict(type="incline", theta_deg=30, mu=0.0, g=9.81, length_m=2.0))
    add("B4_02", "Brass pendulum", "Use a fixed face-on view of a brass bob on a taut thread against a walnut panel. Scale 200 px/m.", """
content|Set pivot at (424,70) px and thread length to 1.0 m measured to bob center.|Is the pivot fixed?
physics|Release from rest 20 degrees right of vertical at 0 s under g=9.81 m/s^2 with no damping.|Does angular position follow the pendulum law?
motion|Swing freely through 5 s without radial stretch.|Is the arc continuous?
photo|Show a small moving glint on the brass.|Does the metal reflect the room?
photo|Let the thread cast a faint shadow on the panel.|Does the shadow pivot naturally?""",
        physics=dict(type="pendulum", length_m=1., amplitude_deg=20, g=9.81))
    add("B4_03", "Clay ball flight", "Frame a side view across an indoor sports hall with scale 150 px/m and origin at (100,380) px.", """
content|Launch one clay ball from the origin at 1 s.|Is launch synchronized?
physics|Use horizontal velocity 4 m/s right and vertical velocity 4.905 m/s up with g=9.81 m/s^2 and no drag.|Is the trajectory ballistic?
motion|Land at launch height in a soft catch tray at 2 s and stay there.|Is touchdown continuous?
photo|Show powder lifting at impact.|Does dust respond to impact?
photo|Give the clay an uneven matte finish.|Is the surface believable?""",
        physics=dict(type="projectile", vx_m_s=4., vy_m_s=4.905, g=9.81))
    add("B4_04", "Air track collision", "Film two 0.2 m long carts in side view on a level frictionless air track at 180 px/m.", """
geometry|Start cart centers at x=120 and x=336 px on the same horizontal line.|Is the center spacing correct?
physics|At 0 s send the 1 kg left cart right at 1 m/s toward the stationary 2 kg cart with restitution 1.|Are velocities consistent with elastic impact?
motion|Show one contact at 1 s followed by smooth separation through 5 s.|Do carts separate without overlap?
photo|Resolve scuffs in the anodized rails.|Does the track look machined?
photo|Move the cart shadows along the track.|Do shadows follow their carts?""",
        physics=dict(type="collision", mass_a_kg=1., mass_b_kg=2., speed_m_s=1., restitution=1.))
    add("B4_05", "Drop tower release", "Look across a padded drop tower with scale 200 px/m in a fixed side view.", """
geometry|Hold the center of a chrome sphere at (424,90) px until 2 s.|Is the release position correct?
physics|Drop from rest through 1.5 m at 2 s with g=9.81 m/s^2 and no drag.|Does vertical displacement follow free fall?
motion|Catch without bounce in foam and hold to 5 s.|Is there one continuous descent?
photo|Reflect vertical rails in the sphere.|Is the curved reflection plausible?
photo|Compress the foam locally on impact.|Does the pad yield visibly?""",
        physics=dict(type="free_fall", height_m=1.5, g=9.81))
    pair("B4_06", "B4_07", "surface_reflectance", "Horizontal spring oscillator",
         "Use a fixed side view of a silver carriage on a horizontal laboratory rail in striped window light at 500 px/m.", """
geometry|Place equilibrium at (424,240) px.|Is the oscillation centered?
physics|Connect a 1 kg carriage to a spring of stiffness 16 N/m and release from rest 0.30 m right of equilibrium at 0 s without damping.|Does the carriage follow harmonic motion?
motion|Compress and extend the attached coil continuously for 5 s.|Does coil length track position?
photo|Show a moving shadow below the carriage.|Is the shadow grounded?""",
         "photo|Give the carriage a matte silver finish with diffuse shading.|Is the finish diffuse?",
         "photo|Give the carriage a mirror silver finish reflecting window stripes.|Are moving stripe reflections physically convincing?",
         physics=dict(type="spring", mass_kg=1., k_n_m=16., amplitude_m=.30))


def public(task):
    record = {k: task[k] for k in ("task_id", "title", "regime", "domain", "video")}
    record["turns"] = [{k: turn[k] for k in (
        "turn_id", "instruction", "allowed_changes", "protected_invariants"
    )} for turn in task["turns"]]
    return record


def seed_index(tasks):
    return [{"task_id": k, "title": tasks[k]["title"], "turn_count": len(tasks[k]["turns"])}
            for k in SEEDS]


def build_all():
    tasks, pairs = catalog()
    full, seed = ROOT / "full", ROOT / "seed"
    for path in (full, seed):
        path.mkdir(exist_ok=True)

    def save(path, obj):
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8", newline="\n")

    for key, task in tasks.items():
        save(full / f"{key}.json", task)
    save(full / "contrast_pairs.json", pairs)
    save(seed / "seed_index.json", seed_index(tasks))
    for path, keys in ((full, tasks), (seed, SEEDS)):
        lines = [json.dumps(public(tasks[k]), ensure_ascii=False, allow_nan=False) for k in keys]
        (path / "manifest_public.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build_all()
    print("Built 60 tasks, 10 contrast pairs and 2 public manifests.")

