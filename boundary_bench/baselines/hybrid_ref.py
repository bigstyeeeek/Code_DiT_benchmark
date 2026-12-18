"""Limited seed composite reference. Only B1 incurs a new generation request."""
from PIL import Image

from . import OUTPUT, submit
from .pure_code import lab, pid
from .pure_dit import generate, make_client, WAN
from ..eval import ROOT
from ..eval.video_io import decode_video

POUR = ROOT.parent / "outputs/seed/T-W5-01_W5_V0.mp4"
ESPRESSO = ("Locked cinematic photoreal macro coffee extraction. Glass cup on the right, "
            "continuous espresso stream, rising crema folding in tiger stripes, gentle steam "
            "on the right. Keep upper left dark and empty. No text or readouts.")


def run(out=OUTPUT, tasks=None, dry_run=False, pour_path=POUR):
    tasks = tasks or ["B1_01", "B3_01"]
    records = []
    if "B3_01" in tasks:
        if not pour_path.exists():
            raise FileNotFoundError("B3 requires the local seed pour clip. No paid fallback.")
        if dry_run:
            records.extend(dict(task_id="B3_01", turn_id=n, estimated_usd=0.) for n in (1,2))
        else:
            source, _ = decode_video(pour_path)
            for n in (1,2):
                frames = (lab(i, n, source[round(min(48, max(0, i-16))*80/48)]) for i in range(81))
                records.append(submit(out, "hybrid_ref", "B3_01", n, frames,
                                      model="cached:T-W5-01_W5_V0", fraction=352*355/(848*480)))
    if "B1_01" in tasks:
        if dry_run:
            records.append(dict(task_id="B1_01", turn_id=1, model=WAN, estimated_usd=.05))
        else:
            source, model, cost = generate(make_client("fal", out, .06), ESPRESSO, "fal")
            frames = (pid(Image.fromarray(frame), i) for i, frame in enumerate(source))
            records.append(submit(out, "hybrid_ref", "B1_01", 1, frames, model=model,
                                  cost=cost, fraction=1.))
    return records
