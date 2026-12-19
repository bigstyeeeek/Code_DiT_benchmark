"""Procedural scenes plus a composited telemetry example and T2V fallback."""
from PIL import Image, ImageDraw

from . import OUTPUT, selected, submit
from .pure_code import render, font
from .pure_dit import generate, make_client, WAN, H3


def telemetry(frames, fps):
    for i, frame in enumerate(frames):
        image = Image.fromarray(frame)
        w, h = image.size
        d = ImageDraw.Draw(image, "RGBA")
        d.rounded_rectangle((w*.68, h*.05, w*.97, h*.29), 12, (5, 20, 35, 175))
        seconds = round(i/fps)
        d.multiline_text((w*.7, h*.07), f"TEMP: 93.5 C\nPRESS: 9.0 bar\n00:{seconds:02}",
                         font=font(max(8, h//22)), fill="white", spacing=10)
        yield image


def run(out=OUTPUT, tasks=None, dry_run=False, split="seed", backend="minimax_h3"):
    manifest = selected(split, tasks)
    records, client = [], None
    for task in manifest:
        key = task["task_id"]
        procedural = key in ("R1_01", "R1_05", "R3c_01", "R3d_01")
        prompts = []
        for turn in task["turns"]:
            n = turn["turn_id"]
            prompts.append(turn["instruction"])
            if dry_run:
                records.append(dict(task_id=key, turn_id=n,
                                    model=None if procedural else WAN if backend == "fal" else H3,
                                    estimated_usd=.05 if not procedural and backend == "fal" else 0.))
            elif procedural:
                records.append(submit(out, "hybrid_ref", task, n, render(task, n)))
            else:
                if client is None:
                    client = make_client(backend, out, sum(len(t["turns"]) for t in manifest)*.05)
                overlay = key == "R3a_01"
                prompt = " ".join(prompts)
                if overlay:
                    prompt = prompt.split("Cleanly overlaid")[0]+" Keep top right clear. No lettering."
                frames, model, cost = generate(client, prompt, backend, task["video"])
                images = telemetry(frames, task["video"]["fps"]) if overlay else frames
                records.append(submit(out, "hybrid_ref", task, n, images, model=model,
                                      cost=cost, fraction=1., code=int(overlay)))
    return records
