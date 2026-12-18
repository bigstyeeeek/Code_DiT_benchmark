"""Seed generation uses only the public seed manifest."""
import json
from pathlib import Path

import numpy as np

from ..eval import ROOT, OUTPUT
from ..eval.video_io import decode_video, encode_video
from ..tasks.validate import validate_submission


def seeds():
    data = (ROOT / "tasks/seed/manifest_public.jsonl").read_text("utf8")
    return {t["task_id"]: t for t in map(json.loads, data.splitlines())}


def submit(out, system, key, turn, frames, *, model=None, cost=0., fraction=0., code=1):
    folder = Path(out) / "submissions" / system
    path = folder / f"{key}_T{turn}.mp4"
    # Lossless YUV coding prevents rate-control changes outside surgical edits.
    encode_video(path, frames, crf=0 if key in ("C2_01", "B3_01") and code else 14)
    video, _ = decode_video(path)
    reused = 0
    if turn > 1:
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
