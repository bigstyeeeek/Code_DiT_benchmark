"""Public-instruction T2V baseline. No environment file loading or automatic fallback."""
import os
from pathlib import Path

from . import OUTPUT, selected, submit
from ..eval import CACHE
from ..eval.video_io import decode_video

WAN = "fal-ai/wan/v2.2-a14b/text-to-video/turbo"
H3 = "minimax-h3:/v1/video/t2v"


def make_client(backend, out, budget):
    from dit_api import DiTConfig, FalDiTClient, MiniMaxH3Client, MiniMaxH3Config
    paths = dict(cache_dir=CACHE/"dit", output_dir=Path(out),
                 trace_file=Path(out)/"traces"/"dit.jsonl", usd_budget=budget)
    if backend == "fal":
        return FalDiTClient(DiTConfig(fal_key=os.getenv("FAL_KEY", ""), model_t2v=WAN, **paths))
    if backend == "minimax_h3":
        return MiniMaxH3Client(MiniMaxH3Config(
            base_url=os.getenv("MINIMAX_H3_BASE_URL", "http://127.0.0.1:18090").rstrip("/"),
            api_key=os.getenv("MINIMAX_H3_API_KEY", os.getenv("H3_API_KEY", "")),
            model_t2v=H3, with_audio=False, contact_sheet=False, **paths))
    raise ValueError(backend)


def generate(client, prompt, backend, video):
    model = WAN if backend == "fal" else H3
    w, h = video["resolution"]
    count = round(video["duration_s"]*video["fps"])
    extra = ({"resolution": "720p"} if backend == "fal" else
             dict(width=w, height=h, frames=count, fps=video["fps"]))
    response = client.t2v(prompt, endpoint=model, extra_args=extra)
    # H3 aligns dimensions and frame counts internally. Only producers normalize.
    frames, _ = decode_video(response.local_path, (w, h), count, normalize=True)
    return frames, model, response.usd_cost


def run(out=OUTPUT, tasks=None, backend="minimax_h3", dry_run=False, split="seed"):
    manifest = selected(split, tasks)
    client = None if dry_run else make_client(backend, out, sum(len(t["turns"]) for t in manifest)*.05)
    records = []
    for task in manifest:
        prompts = []
        for turn in task["turns"]:
            n = turn["turn_id"]
            prompts.append(turn["instruction"])
            prompts.extend("Preserve "+x for x in turn.get("preserve", []))
            if dry_run:
                records.append(dict(task_id=task["task_id"], turn_id=n, model=WAN if backend=="fal" else H3,
                                    estimated_usd=.05 if backend=="fal" else 0.))
                continue
            frames, model, cost = generate(client, " ".join(prompts), backend, task["video"])
            records.append(submit(out, "pure_dit", task, n, frames, model=model, cost=cost,
                                  fraction=1., code=0))
    return records
