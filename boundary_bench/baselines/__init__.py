"""Generation reads only the selected public manifest."""
import json
from pathlib import Path

import numpy as np

from ..eval import OUTPUT
from ..tasks.catalog import load_public_manifest
from ..eval.video_io import decode_video, encode_video
from ..tasks.validate import validate_submission


def selected(split, tasks):
    manifest = {row["task_id"]: row for row in load_public_manifest(split)}
    keys = tasks or list(manifest)
    if len(set(keys)) != len(keys) or set(keys)-manifest.keys():
        raise ValueError("Invalid public task selection")
    return [manifest[k] for k in keys]


def submit(out, system, task, turn, frames, *, model=None, cost=0., fraction=0., code=1):
    key = task["task_id"]
    video = task["video"]
    folder = Path(out) / "submissions" / system
    path = folder / f"{key}_T{turn}.mp4"
    # Lossless YUV coding prevents rate-control changes outside surgical edits.
    encode_video(path, frames, tuple(video["resolution"]), video["fps"],
                 crf=0 if len(task["turns"]) > 1 and code else 14)
    reused = 0
    if turn > 1:
        video, _ = decode_video(path)
        prev, _ = decode_video(folder / f"{key}_T{turn-1}.mp4")
        reused = sum(np.array_equal(a, b) for a, b in zip(prev, video))
    # Schema requires a logical generation call even for a cached asset.
    ledger = dict(dit_calls=int(bool(model)), dit_pixel_fraction=fraction,
                  frames_reused_from_prev_turn=reused, code_exec_count=code,
                  retry_count=0, estimated_usd=cost, model_ids=[model] if model else [])
    record = dict(task_id=key, turn_id=turn, video_path=path.name, system_id=system,
                  paradigm_tag=system, compute_ledger=ledger)
    validate_submission(record)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2), "utf8")
    return record
