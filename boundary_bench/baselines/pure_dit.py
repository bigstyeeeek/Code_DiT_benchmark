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
        cfg = MiniMaxH3Config.from_env()
        cfg.base_url = os.getenv("MINIMAX_H3_BASE_URL", "http://127.0.0.1:18090").rstrip("/")
        cfg.api_key = os.getenv("MINIMAX_H3_API_KEY", os.getenv("H3_API_KEY", cfg.api_key))
        cfg.width = int(os.getenv("MINIMAX_H3_WIDTH", "640"))
        cfg.height = int(os.getenv("MINIMAX_H3_HEIGHT", "384"))
        cfg.frames = int(os.getenv("MINIMAX_H3_FRAMES", "39"))
        cfg.steps = int(os.getenv("MINIMAX_H3_STEPS", "12"))
        cfg.timeout_s = float(os.getenv("MINIMAX_H3_TIMEOUT", "600"))
        cfg.model_t2v = H3
        cfg.with_audio = False
        cfg.contact_sheet = False
        cfg.cache_dir = CACHE / "dit"
        cfg.output_dir = Path(out)
        cfg.trace_file = Path(out) / "traces" / "dit.jsonl"
        cfg.usd_budget = budget
        return MiniMaxH3Client(cfg)
    raise ValueError(backend)


def generate(client, prompt, backend, video):
    model = WAN if backend == "fal" else H3
    w, h = video["resolution"]
    count = round(video["duration_s"]*video["fps"])
    if backend == "fal":
        extra = {"resolution": "720p"}
    else:
        cfg = getattr(client, "config", None)
        gen_w = getattr(cfg, "width", 640) if cfg is not None else 640
        gen_h = getattr(cfg, "height", 384) if cfg is not None else 384
        gen_f = getattr(cfg, "frames", 39) if cfg is not None else 39
        extra = dict(width=gen_w, height=gen_h, frames=gen_f, fps=video["fps"])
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
