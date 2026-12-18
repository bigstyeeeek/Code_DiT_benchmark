"""Run from the project root with python -m seed_bench.pilot --live."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

from dit_api import (
    DiTConfig,
    FalDiTClient,
    MiniMaxH3Client,
    MiniMaxH3Config,
    resolve_dit_backend,
)
from .render import OUT, SIZE, N, code, inputs, frame, task, decode, encode
from .render import task_id, ROOT, inputs_for_task, control_paths
from .metrics import measure, edit
from .vlm_judge import FRAME_INDICES, VLMJudge

REPORT = Path("outputs/seed_boundary_report")
MODELS = ("model_t2i","model_t2v","model_i2v_flf","model_v2v_control","model_v2v_inpaint")
MATRIX = [(i,w,v) for i in range(1,7) for w in ([1,2,i] if i>2 else [1,2])
          for v in range(2 if i in (1,3,5) else 1)]


FULL_OUT = Path("outputs/full")
FULL_REPORT = Path("outputs/full_boundary_report")
TASKS = tuple(f"T-W{w}-{j:02d}" for w in range(1,7) for j in range(1,11))


def matrix(suite="seed", tasks=None, versions=None):
    if suite not in ("seed","full") or versions not in (None,"pilot","all"):
        raise ValueError("Invalid suite or version schedule")
    if isinstance(tasks,str):
        tasks = [k.strip() for k in tasks.split(",")]
    selected = set(tasks or TASKS)
    if selected-set(TASKS) or (suite=="seed" and tasks and any(not k.endswith("-01") for k in tasks)):
        raise ValueError("Unknown task or task outside suite")
    all_versions = (versions or ("all" if suite=="full" else "pilot")) == "all"
    pairs = list(dict.fromkeys((i,w) for i,w,_ in MATRIX))
    return [(i if suite=="seed" else key,w,v)
            for key in TASKS if key in selected and (suite=="full" or key.endswith("-01"))
            for i,w in pairs if i==int(key[3])
            for v in range(3 if all_versions else (2 if i in (1,3,5) else 1))]


def _legacy(i,s):
    return isinstance(i,int) and s["version"]<2 and s["task_id"].endswith("-01")


def visible_spec(s):
    """Select visible targets, never internal provenance, masks or solution traces."""
    w = s["workflow"]
    keys = {
        1:"rows heading layout timing series series_colors",
        2:"subject light palette scene_layout timing",
        3:"panel_title start end unit decimals color",
        4:"start_shape end_shape sides start_color color center radius",
        5:"card card_header card_subtext color readout_start readout_end readout_unit readout_decimals",
        6:"material light scene_layout"
    }[w]
    result = {k:s[k] for k in keys.split() if k in s}
    description = s["brief"]
    if s["version"]:
        old = task(s["task_id"])
        if w in (2,4,5,6):
            for key in {2:["light"],4:["end_shape","color"],5:["card"],6:["light"]}[w]:
                description = description.replace(old[key].replace("_"," "),s[key].replace("_"," "))
        if w==6:
            description = description.replace("cool studio light",s["light"])
        result["requested_change"] = s["edit_summary"]
        if w==6:
            result["requested_change"] = ("Keep the same motion under "+s["light"] if s["version"]==1
                                          else "Use "+s["material"]+" and change the "+{
                "domino_chain":"approach speed", "variable_dominoes":"approach speed",
                "newtons_cradle":"release angle", "nonlinear_pendulum":"release angle",
                "inclined_ramp":"initial rolling speed", "staircase_bounce":"initial horizontal position",
                "damped_bounce":"horizontal speed", "projectile_barrier":"launch height reached",
                "billiard_chain":"incoming speed", "asymmetric_collision":"incoming speed"
            }[s["archetype"]]+".")
    if w==3:
        for key in ("start","end"):
            result[key] = round(s[key]*s["display_scale"]+s["display_offset"],s["decimals"])
    return dict(brief=description, **result)


def judge_spec(s):
    if not s["task_id"].endswith("-01") or s["version"]==2:
        return visible_spec(s)
    w = s["workflow"]
    base = ["rows","light","start end unit color","sides color","card color roi","light"][w-1]
    changes = ["row value color box","light","unit color box","sides color","card color box","light"][w-1]
    keys = "size fps frames brief "+base+(" "+changes if s["version"] else "")
    result = {k:s[k] for k in keys.split()}
    if w==3 and s["unit"]=="ft":
        result.update(start=round(s["start"]/.3048),end=round(s["end"]/.3048))
    return result


def generate(client,i,w,s):
    opts = dict(seed=s["seed"],enable_prompt_expansion=False)
    legacy = _legacy(i,s)
    controls = control_paths(s, OUT if legacy else FULL_OUT/"controls")
    if w == 2:
        if legacy:  # preserve the historical JSON field order
            detail = {k:s[k] for k in ("rows","light","start","end","unit","color","sides","card","roi") if k in s}
            if i==3 and s["unit"]=="ft":
                detail.update(start=7021,end=8136)
            brief = s["brief"]
        else:
            detail = visible_spec(s)
            brief = detail.pop("brief")
        return client.t2v(brief+" "+json.dumps(detail)+" 848x480 layout, locked camera.",
                          extra_args=opts)
    if w == 3:
        return client.t2i(s["plate_prompt"],image_size=dict(width=848,height=480),seed=s["seed"])
    if w == 4:
        brief = s["brief"] if legacy else visible_spec(s)["brief"]+" "+s["end_shape"]+" "+s["color"]
        return client.i2v_flf(brief,controls["first"],last_frame=controls["last"],extra_args=opts)
    if w == 5:
        return client.v2v_inpaint_roi(s["inpaint_prompt"],controls["roi"],controls["mask"],extra_args=opts)
    prompt = s["control_prompt"]+" "+s["light"]
    if not legacy:
        prompt += ", "+s["material"]
    return client.v2v_control_full(prompt,controls["depth"],extra_args=opts)


def compose(i,w,s,media,path):
    if w==3:
        with Image.open(media) as im:
            plate=im.convert("RGB").resize(SIZE)
        encode(path,(frame(i,j/80,s,plate) for j in range(N)))
        return
    clip=decode(media,(352,352) if w==5 else SIZE,normalize=True)
    def images():
        for j,a in enumerate(clip):
            im=Image.fromarray(a)
            if w==5:
                base=frame(i,j/80,s)
                base.paste(im,s["roi"])
                im=base
            yield im
    encode(path,images())


def reference(i,v=0):
    if task_id(i)[3] == "4":
        s = task(i,v)
        return [np.asarray(frame(i,t,s)) for t in (0,1)]


def evaluate(rows):
    for row in rows:
        if row["status"] != "ok":
            continue
        i,v,w = row["task"],row["version"],row["pipeline"]
        row.pop("before_anchor_lock",None)
        # Older exports may have pinned endpoints. Score the raw FLF download.
        clip = decode(row["call"]["local_path"],normalize=True) if w == 4 else decode(row["path"])
        s = task(i,v)
        row["metrics"] = measure(i,clip,s,reference(i,v))
        if v:
            base = next(r for r in rows if (r["task"],r["pipeline"],r["version"]) == (i,w,0))
            if base["status"] == "ok":
                row["metrics"].update(edit(i,decode(base["path"]),clip,s,row["metrics"]))


def visible_area(w, s=None):
    if isinstance(w,str):
        s = task(w)
        w = s["workflow"]
    if w == 1:
        return 0.
    if w == 3:
        mask = Image.new("L",SIZE,1)
        ImageDraw.Draw(mask).rounded_rectangle((s or task(3))["panel_box"],18,0)
        return float(np.asarray(mask).mean())
    if w == 5:
        x,y,r,b = (s or task(5))["roi"]
        return (r-x)*(b-y)/(SIZE[0]*SIZE[1])
    return 1.


def costs(rows,client):
    calls = [r["call"] for r in rows if r.get("call")]
    ids = {c["request_id"] for c in calls if not c["cache_hit"]}
    events = client.charges(ids)
    for c in calls:
        if not c["cache_hit"]:
            c.update(events.get(c["request_id"],{}))
            c["usd_cost"] = c["settled_usd"] if c["settled_usd"] is not None else c["estimated_usd"]
    pairs = []
    for i,w in sorted({(r["task"],r["pipeline"]) for r in rows}):
        group = sorted([r for r in rows if (r["task"],r["pipeline"]) == (i,w)],
                       key=lambda r:r["version"])
        amounts, seen = [], set()
        for r in group:
            if r["status"] != "ok":
                amounts.append(None)
                continue
            c = r.get("call",{})
            key = c.get("cache_key")
            quote = c.get("cache_savings_usd",0) if c.get("cache_hit") else c.get("estimated_usd",0)
            amounts.append(0. if key in seen else quote)
            seen.add(key)
            r.update(native_dit_pixel_ratio=c.get("native_pixels_frames",0)/(SIZE[0]*SIZE[1]*N),
                     visible_dit_area_ratio=visible_area(w,task(i,r["version"]) if w in (3,5) else None))
        pairs.append(dict(task=i,pipeline=w,cold_create_usd=amounts[0],
                          marginal_edit_usd=amounts[1] if len(group)>1 else None,
                          marginal_v2_usd=amounts[2] if len(group)>2 else None,
                          native_dit_pixel_ratio=group[0].get("native_dit_pixel_ratio"),
                          visible_dit_area_ratio=group[0].get("visible_dit_area_ratio")))
    pending = any(client.config.cache_dir.glob("*.pending"))
    billed = {c["request_id"]:c for c in calls if not c["cache_hit"]}
    complete = not pending and all(c["settled_usd"] is not None for c in billed.values())
    return dict(costs=pairs,unresolved_submission=pending,
                settled_usd=sum(c["settled_usd"] for c in billed.values()) if complete else None,
                estimated_usd=sum(c["estimated_usd"] for c in billed.values()),
                cache_hits=sum(c["cache_hit"] for c in calls),
                billing_status=client.status,live_prices=client.prices)


QUESTIONS = {
    1: ["Transcribe all labels and values at 10, 25, 40, 55 and 80. Compare with the data.",
        "Do the bars grow together, keeping their identities, widths and baseline?"],
    2: ["Is the surf photorealistic, with breaking foam interacting with basalt?",
        "Is branching lightning temporally plausible and consistent with the illumination?"],
    3: ["Read the elevation, separator and unit at five milestones. Verify the endpoints.",
        "Is the mountain scene photographic? Describe camera motion separately from curve growth."],
    4: ["Does a centered triangle continuously melt and resolidify into the requested polygon?",
        "Do reflections and highlights follow the liquid surface without cuts or texture popping?"],
    5: ["Read the sample card, tolerance and weight. Does the scale count smoothly from 0.0g to 150.0g?",
        "Does a connected stream visibly fill the beaker? Check the hand, rim, seams and flicker."],
    6: ["Count the standing dominoes. Track the same sphere through contact and rebound.",
        "Does each domino fall only after impact? Cite any penetration, disappearance or early motion."]
}


def prompts(rows):
    jobs = []
    for r in rows:
        if r["status"] != "ok":
            continue
        i,v = r["task"],r["version"]
        s = task(i,v)
        rubric = json.loads((ROOT/s["task_id"]/"rubric.json").read_text(encoding="utf-8"))
        job = dict(task=s["task_id"],clip=r["path"],version=v,spec=judge_spec(s),
                   questions=rubric["questions"].copy())
        if v:
            base = next((b for b in rows if b["task"] == i and b["pipeline"] == r["pipeline"]
                         and not b["version"] and b["status"] == "ok"),None)
            if base:
                job["before_clip"] = base["path"]
                job["questions"].append(rubric["edit_question"])
        jobs.append(job)
    return dict(instruction="Inspect all 81 frames. Answer each question independently using visible evidence. "
                "Use null when uncertain, 0 for failure, 1 for partial success and 2 for full success.",
                response_schema=dict(answers=[dict(question_index="integer",score="0|1|2|null",
                                     evidence_frames="integer[] (0-80)",observations="string")]),jobs=jobs)


def markdown(data):
    rows = data["runs"]
    good = [r for r in rows if r["status"]=="ok"]
    edits = [r["metrics"] for r in good if "edit_applied" in r.get("metrics", {})]
    lines = ["# Full boundary benchmark" if data.get("suite")=="full" else "# Seed boundary pilot","",
             f"{len(good)}/{len(rows)} clips evaluated. "
             f"{sum(m['edit_applied'] for m in edits)}/{len(edits)} edits passed the automated gates.",
             f"New requests {data['accepted_generations']}, cache hits {data['cache_hits']}. "
             f"Run estimate USD {data['estimated_usd']:.6f}. Settled USD {data['settled_usd']}.",
             "","## Delivered video diagnostics","",
             "|Task|Arm|V|Status|Measurements|Outside SSIM|Changed >10|Persistence|Edit passed|",
             "|---|---|---|---|---|---|---|---|---|"]
    keys = {1:["bar_count","bar_growth_ok","height_mae_px","chart_valid"],
            2:["spatial_autocorr","coherent_motion_ratio","chroma_richness","noise_flag"],
            3:["bg_is_static","curve_length_px","curve_growth_ok","curve_valid"],
            4:["start_shape_iou","end_shape_iou","boundary_jump_ratio","max_adjacent_jump_ratio",
               "interior_non_blank_ratio","transition_continuous","interior_texture"],
            5:["level_rise_px","stream_coverage","roi_dynamics_ok","rim_gradient_step_ratio",
               "rim_color_jump_rgb","rim_temporal_flicker","hard_seam"],
            6:["active_motion_coverage","causal_wave_monotonicity","post_impact_sphere_continuity",
               "non_blank_ratio","physics_ok"]}
    def fmt(value):
        if value is None:
            return "-"
        return f"{value:.6g}" if isinstance(value,float) else str(value)
    for r in rows:
        m = r.get("metrics",{})
        summary = ", ".join(f"{k}={fmt(m[k])}" for k in ["task_valid","strict_locality_ok","trajectory_iou","signal_match","transport_coverage"]+keys[int(task_id(r["task"])[3])] if k in m)
        cells = [r["task"],r["pipeline"],r["version"],r["status"],summary]
        cells.extend(m.get(k) for k in ("outside_ssim","outside_changed_pct_gt10",
                                        "temporal_persistence","edit_applied"))
        lines.append("|"+"|".join(map(fmt,cells))+"|")
    lines += ["","## Cold tariff estimates and V0 area per clip","",
              "|Task|Arm|Cold create USD|V1 USD|V2 USD|Native ratio|Visible ratio|",
              "|---|---|---|---|---|---|---|"]
    for pair in data["costs"]:
        lines.append("|"+"|".join(map(fmt,pair.values()))+"|")
    lines += ["","## Interpretation","",
              "The edit gate tests target evidence, persistence and locality. "
              "A card edit can pass even when the pour fails. See JSON for PSNR, p95 error and per-frame traces.",
              "W4 uses native unpinned endpoints. W6 measures visible motion in a fixed camera layout. "
              "Only the local simulator has numerical contact checks.",
              "Cold estimates include the original generation on cache hits. The run totals count only "
              "uncached requests. Native area includes reused media on each clip.",
              f"Exploratory thresholds. See the [semantic rubric]({manifest(data.get('suite')).name}).",
              "See [methods and limitations](../seed_bench/README.md)."]
    if "vlm_judge" in data:
        lines.extend(judge_markdown(data))
    return "\n".join(lines)+"\n"


def judge_markdown(data):
    summary = data["vlm_judge"]
    lines = ["", "## GPT VLM Judge Scores", "",
             f"{summary['judged']}/{summary['jobs']} clips judged with {summary['backend']} "
             f"`{summary['model']}`. Frames {', '.join(map(str, summary['frame_indices']))}.",
             f"VLM run cost USD {summary['usd_cost']} "
             f"(known subtotal USD {summary['known_usd_cost']:.6f}, "
             f"{summary['unknown_cost_jobs']} jobs with unknown cost, {summary['cache_hits']} cache hits).",
             "Means exclude null answers. Q3 assesses the requested edit when a before clip exists. "
             "Temporal observations are based on sampled frames.", "",
             "|Task|Arm|V|Q1|Q2|Q3|Mean (0–2)|Observations|",
             "|---|---|---|---|---|---|---|---|"]
    for row in data["runs"]:
        result = row.get("vlm_judge")
        if result is None:
            continue
        answers = result.get("answers", [])
        scores = ["null" if answer["score"] is None else str(answer["score"]) for answer in answers]
        scores.extend(["—"] * (3 - len(scores)))
        observations = " ".join(f"Q{a['question_index'] + 1} {a['observations']}" for a in answers)
        observations = " ".join(observations.split()).replace("|", "&#124;").replace("<", "&lt;")
        average = result.get("mean_score")
        cells = [row["task"], f"W{row['pipeline']}", f"V{row['version']}", *scores,
                 "—" if average is None else f"{average:.2f}", observations or result["status"]]
        lines.append("|" + "|".join(map(str, cells)) + "|")
    return lines


def report(suite):
    return FULL_REPORT if suite=="full" else REPORT


def manifest(suite):
    return report(suite).with_name(("full_" if suite=="full" else "")+"vlm_rubric_prompts.json")


def run_judge(suite="seed"):
    REPORT = report(suite)
    data = json.loads(REPORT.with_suffix(".json").read_text(encoding="utf-8"))
    rubric = json.loads(manifest(suite).read_text(encoding="utf-8"))
    jobs = rubric["jobs"]
    rows = {Path(row["path"]).resolve(): row for row in data["runs"] if row["status"] == "ok"}
    paths = [Path(job["clip"]).resolve() for job in jobs]
    if not jobs or len(paths) != len(set(paths)) or set(paths) != set(rows):
        raise ValueError("VLM manifest and successful report rows must match one-to-one")
    for job in jobs:
        for key in ("clip", "before_clip"):
            if job.get(key) and not Path(job[key]).is_file():
                raise FileNotFoundError(job[key])
    judge = VLMJudge.from_env()

    def score(job):
        try:
            return judge.judge(job)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            return dict(status=f"HTTP {status}" if status else type(exc).__name__,
                        backend=judge.backend, model=judge.model, usd_cost=None, cache_hit=False)

    first = score(jobs[0])
    print(f"VLM 1/{len(jobs)} {first['status']}", flush=True)
    results = [first]
    if judge.key and first["status"] not in ("HTTP 401", "HTTP 403"):
        with ThreadPoolExecutor(max_workers=4) as executor:
            for result in executor.map(score, jobs[1:]):
                results.append(result)
                print(f"VLM {len(results)}/{len(jobs)} {result['status']}", flush=True)
    else:
        results.extend(dict(status="pending", usd_cost=0.0, cache_hit=False) for _ in jobs[1:])
    for path, result in zip(paths, results):
        rows[path]["vlm_judge"] = result
    scores = [a["score"] for result in results for a in result.get("answers", []) if a["score"] is not None]
    costs = [result["usd_cost"] for result in results if result["usd_cost"] is not None]
    judged = sum(result["status"] == "ok" for result in results)
    data["vlm_judge"] = dict(backend=judge.backend, model=judge.model, jobs=len(jobs), judged=judged,
                             frame_indices=list(FRAME_INDICES),
                             scored_answers=len(scores), mean_score=mean(scores) if scores else None,
                             cache_hits=sum(result["cache_hit"] for result in results),
                             known_usd_cost=sum(costs), unknown_cost_jobs=len(results)-len(costs),
                             usd_cost=sum(costs) if len(costs) == len(results) else None)
    save(data, write_rubric=False)
    return judged == len(jobs)


def run(live=False, w6_only=False, suite="seed", tasks=None, versions=None, backend=None):
    deliveries = matrix(suite,tasks,versions)
    out = FULL_OUT if suite=="full" else OUT
    out.mkdir(parents=True,exist_ok=True)
    selected_backend = resolve_dit_backend(backend, ".env")
    if selected_backend == "minimax_h3":
        cfg = MiniMaxH3Config.from_env(".env") if live else MiniMaxH3Config(dry_run=True)
        live = live and not cfg.dry_run
        cfg.enable_cache = True
        client = MiniMaxH3Client(cfg)
    else:
        cfg=DiTConfig.from_env(".env") if live else DiTConfig(dry_run=True)
        for field in MODELS:
            setattr(cfg,field,getattr(DiTConfig,field))
        live=live and not cfg.dry_run
        cfg.enable_cache=True
        cfg.usd_budget=min(cfg.usd_budget,.25 if w6_only else 5.)
        client=FalDiTClient(cfg)
    if live:
        client.probe(sorted({getattr(cfg,k) for k in MODELS}))
    if suite=="seed":
        inputs()
    rows=[]
    denied=False
    for i,w,v in deliveries:
        path=out/f"{task_id(i)}_W{w}_V{v}.mp4"
        row=dict(task=i,pipeline=w,version=v,status="ok")
        rows.append(row)
        if w==1:
            code(i,v,path)
        else:
            cfg.dry_run=denied or not live or (w6_only and w!=6)
            s=task(i,v)
            if w>=4 and not _legacy(i,s):
                inputs_for_task(i,v,FULL_OUT/"controls")
            try:
                call=generate(client,i,w,s)
                if call.price_source=="dry":
                    row["status"]="blocked after 401" if denied else "offline"
                    continue
                row["call"]=asdict(call)
                compose(i,w,s,call.local_path,path)
            except Exception as exc:
                status=getattr(getattr(exc,"response",None),"status_code",None)
                row["status"]=f"HTTP {status}" if status else type(exc).__name__
                denied |= status==401
                print(i,w,v,row["status"],flush=True)
                continue
        row["path"]=path.as_posix()
    accounting = costs(rows,client)
    cold = sum((p["cold_create_usd"] or 0)+(p["marginal_edit_usd"] or 0)+(p["marginal_v2_usd"] or 0)
               for p in accounting["costs"]) if all(r["status"]=="ok" for r in rows) else None
    data=dict(suite=suite,backend=selected_backend,runs=rows,**accounting,
              model_settings={k:getattr(cfg,k) for k in MODELS},seed=73,
              output=dict(width=848,height=480,fps=16,frames=81),
              mode=("live-w6" if w6_only else "live") if live else "offline",cold_estimate_usd=cold,
              accepted_generations=sum(r.get("call",{}).get("dit_calls",0) for r in rows))
    evaluate(rows)
    save(data)
    print(sum(r["status"]=="ok" for r in rows),"of",len(rows),client.status)


def save(data, *, write_rubric=True):
    REPORT = report(data.get("suite"))
    if write_rubric:
        manifest(data.get("suite")).write_text(json.dumps(prompts(data["runs"]),indent=2),encoding="utf-8")
    REPORT.with_suffix(".json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    REPORT.with_suffix(".md").write_text(markdown(data),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--live",action="store_true")
    mode.add_argument("--live-w6",action="store_true")
    mode.add_argument("--evaluate",action="store_true")
    mode.add_argument("--judge",action="store_true")
    parser.add_argument("--suite",choices=["seed","full"],default="seed")
    parser.add_argument("--tasks",help="comma-separated T-Wn-nn identifiers")
    parser.add_argument("--versions",choices=["pilot","all"])
    parser.add_argument("--backend",choices=["fal","minimax_h3","h3"],default=None,
                        help="DiT backend override (default: DIT_BACKEND in .env or fal)")
    args=parser.parse_args()
    if (args.evaluate or args.judge) and (args.tasks or args.versions):
        parser.error("Evaluation and judging use the selected suite's entire saved manifest")
    if args.judge:
        raise SystemExit(0 if run_judge(args.suite) else 1)
    elif args.evaluate:
        data=json.loads(report(args.suite).with_suffix(".json").read_text(encoding="utf-8"))
        evaluate(data["runs"])
        save(data)
    else:
        run(args.live or args.live_w6,args.live_w6,args.suite,args.tasks,args.versions,args.backend)
