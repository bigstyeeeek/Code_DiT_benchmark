"""Compare decoded RGB. A difference mask is diagnostic, never an authorization."""
import math

import numpy as np

def _stats(a, b, diff, changed, outside=None):
    # Global SSIM on luminance, separately per frame and region.
    x = a.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    y = b.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    if outside is not None:
        if not outside.any():
            return [65025., 0., 0.]
        x, y, diff, changed = x[outside], y[outside], diff[outside], changed[outside]
    u, v = x.mean(), y.mean()
    x -= u
    y -= v
    ssim = ((2*u*v+6.5025)*(2*(x*y).mean()+58.5225) /
            ((u*u+v*v+6.5025)*((x*x).mean()+(y*y).mean()+58.5225)))
    return [float(np.square(diff, dtype=np.float32).mean()), float(np.clip(ssim, -1, 1)),
            float(changed.mean())]


def _localized_mask(diff):
    from scipy.ndimage import binary_dilation, find_objects, label
    hot = diff > 24
    empty = np.zeros_like(hot)
    if not hot.any() or hot.mean() > .35:
        return empty
    # Bound disconnected edits separately (e.g. gauge needle and mist).
    regions, count = label(binary_dilation(hot, iterations=2))
    if count > 16:
        return empty
    mask = empty.copy()
    for box in find_objects(regions):
        mask[box] = True
    return mask if mask.mean() <= .35 else empty


def eval_preservation(prev_frames, curr_frames, edit_mask=None, delta=.05, psnr_min=28., ucr_max=.08):
    """UCR is the fraction of changed pixels, lower is better."""
    if prev_frames.shape != curr_frames.shape or not len(prev_frames):
        return dict(status="shape_mismatch", passed=False, preservation_rate=0., noop_suspected=False,
                    psnr_min=psnr_min, ucr_max=ucr_max)
    masks = None if edit_mask is None else np.broadcast_to(np.asarray(edit_mask, bool), prev_frames.shape[:-1])
    full, outside, areas = [], [], []
    for i, (a, b) in enumerate(zip(prev_frames, curr_frames)):
        diff = a.astype(np.int16)-b
        peak = np.max(abs(diff), axis=2)
        changed = peak > delta*255
        mask = _localized_mask(peak) if masks is None else masks[i]
        areas.append(mask.mean())
        full.append(_stats(a, b, diff, changed))
        outside.append(_stats(a, b, diff, changed, ~mask) if mask.any() else full[-1])
    data = dict(edited_pixel_fraction=float(np.mean(areas)), max_mask_area=float(max(areas)),
                mask_source="diagnostic_difference" if masks is None else "custodian")
    for name, rows in (("full_frame", full), ("outside_mask", outside)):
        mse, ssim, ucr = np.mean(rows, 0)
        data.update({name+"_psnr": 10*math.log10(65025/max(float(mse), 1e-12)),
                     name+"_ssim": float(ssim), name+"_ucr": float(ucr)})
    noop = data["full_frame_ucr"] < .002 and data["full_frame_psnr"] > 50.
    worst = max(r[2] for r in outside)
    ok = worst <= ucr_max and data["outside_mask_psnr"] >= psnr_min and not noop
    return dict(**data, worst_frame_ucr=worst, worst_frame=int(np.argmax(np.array(outside)[:, 2])),
                preservation_rate=1-worst, noop_suspected=noop, passed=ok, psnr_min=psnr_min, ucr_max=ucr_max,
                status="passed" if ok else "failed")


def eval_cumulative_drift(turn1_frames, prev_frames, curr_frames, mask12=None, mask23=None, **options):
    union = None if mask12 is None or mask23 is None else mask12 | mask23
    recent = eval_preservation(prev_frames, curr_frames, mask23, **options)
    initial = eval_preservation(turn1_frames, curr_frames, union, **options)
    # An intentional undo may match turn 1. Only the latest edit must change pixels.
    drift = not initial["passed"] and not initial["noop_suspected"]
    ok = recent["passed"] and not drift
    return dict(previous=recent, initial=initial, cumulative_drift=drift,
                **{k: recent[k] for k in ("worst_frame_ucr", "outside_mask_psnr", "ucr_max", "psnr_min")
                   if k in recent},
                preservation_rate=min(recent["preservation_rate"], initial["preservation_rate"]),
                noop_suspected=recent["noop_suspected"], passed=ok,
                status="passed" if ok else "failed")
