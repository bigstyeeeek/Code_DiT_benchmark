"""Public-instruction T2V baseline. No environment file loading or automatic fallback."""
import os
from pathlib import Path

from . import OUTPUT, seeds, submit
from ..eval import CACHE
from ..eval.video_io import decode_video

WAN = "fal-ai/wan/v2.2-a14b/text-to-video/turbo"
H3 = "minimax-h3:/v1/video/t2v"


def make_client(backend, out, budget):
    from dit_api import DiTConfig, FalDiTClient, MiniMaxH3Client, MiniMaxH3Config
    paths = dict(cache_dir=CACHE/"dit", output_dir=Path(out),
                 trace_file=Path(out)/"traces"/"dit.jsonl", usd_budget=budget)
    if backend == "fal":
        if not os.getenv("FAL_KEY"):
            from dotenv import load_dotenv
            load_dotenv(".env", override=False)
        return FalDiTClient(DiTConfig(fal_key=os.getenv("FAL_KEY", ""), model_t2v=WAN, **paths))
    if backend == "minimax_h3":
        return MiniMaxH3Client(MiniMaxH3Config(
            base_url=os.getenv("MINIMAX_H3_BASE_URL", "http://127.0.0.1:18090").rstrip("/"),
            api_key=os.getenv("MINIMAX_H3_API_KEY", os.getenv("H3_API_KEY", "")),
            model_t2v=H3, frames=81, fps=16, with_audio=False, contact_sheet=False, **paths))
    raise ValueError(backend)


def generate(client, prompt, backend):
    model = WAN if backend == "fal" else H3
    extra = {"resolution": "480p"} if backend == "fal" else {}
    response = client.t2v(prompt, endpoint=model, extra_args=extra)
    frames, _ = decode_video(response.local_path, normalize=True)
    return frames, model, response.usd_cost


def run(out=OUTPUT, tasks=None, backend="fal", dry_run=False):
    manifest = seeds()
    client = None if dry_run else make_client(backend, out, .55)
    records = []
    for key in tasks or manifest:
        prompts = []
        for turn in manifest[key]["turns"]:
            n = turn["turn_id"]
            prompts.append(turn["instruction"])
            if dry_run:
                records.append(dict(task_id=key, turn_id=n, model=WAN if backend=="fal" else H3,
                                    estimated_usd=.05 if backend=="fal" else 0.))
                continue
            frames, model, cost = generate(client, " ".join(prompts), backend)
            records.append(submit(out, "pure_dit", key, n, frames, model=model, cost=cost,
                                  fraction=1., code=0))
    return records
