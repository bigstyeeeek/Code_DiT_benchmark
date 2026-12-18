"""Compare decoded RGB. A difference mask is diagnostic, never an authorization."""
import math

import numpy as np

from .trackers import bars, _components


def reference_mask(before, task):
    """Infer seed edit bounds from locked reference layout and public changes."""
    key = task["task_id"]
    mask = np.zeros(before.shape[1:3], bool)
    if key == "C2_01":
        found = bars(before[-1])
        if len(found) != 4:
            return None
        x, top, right, base = found[2]
        margin = round((base-top)*.21)
        top = base-round((base-top)*85/65)-margin
    elif key in ("B3_01", "B3_05", "D3_01"):
        frame = before[0].astype(np.int16)
        color = {"B3_01": [20, 125, 128], "B3_05": [118, 44, 88], "D3_01": [237, 56, 56]}[key]
        parts = _components(np.max(abs(frame-color), 2) < 20, 60)
        if key == "D3_01":
            h, w = mask.shape
            parts = [p for p in parts if p[1][0] > w/2 and p[1][1] < h/2]
        if not parts:
            return None
        x, top, right, base = parts[0][2]
        if key == "D3_01":
            glow = (right-x)//2
            x, top, right, base = x-glow, top-glow, right+glow, base+glow
    else:
        return None
    mask[max(top-2, 0):base+2, max(x-2, 0):right+2] = True
    return mask if 0 < mask.mean() < .4 else None


def _stats(a, b, diff, unchanged, outside=None):
    # Global SSIM on luminance, separately per frame and region.
    x = a.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    y = b.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    if outside is not None:
        if not outside.any():
            return [65025., 0., 0.]
        x, y, diff, unchanged = x[outside], y[outside], diff[outside], unchanged[outside]
    u, v = x.mean(), y.mean()
    x -= u
    y -= v
    ssim = ((2*u*v+6.5025)*(2*(x*y).mean()+58.5225) /
            ((u*u+v*v+6.5025)*((x*x).mean()+(y*y).mean()+58.5225)))
    return [float(np.square(diff, dtype=np.float32).mean()), float(np.clip(ssim, -1, 1)),
            float(unchanged.mean())]


def _localized_mask(diff):
    # A small contiguous high-contrast edit can be diagnosed without annotations.
    hot = diff > 24
    if not hot.any() or hot.mean() > .3:
        return np.zeros_like(hot)
    y, x = np.nonzero(hot)
    mask = np.zeros_like(hot)
    mask[max(0, y.min()-2):y.max()+3, max(0, x.min()-2):x.max()+3] = True
    if mask.mean() > .35:
        return np.zeros_like(hot)
    return mask


def eval_preservation(before_u8, after_u8, allowed_mask=None, tol=6):
    if before_u8.shape != after_u8.shape or not len(before_u8):
        raise ValueError("Need aligned frame pairs")
    masks = None if allowed_mask is None else np.broadcast_to(allowed_mask, before_u8.shape[:-1])
    full, outside, areas = [], [], []
    for i, (a, b) in enumerate(zip(before_u8, after_u8)):
        diff = a.astype(np.int16)-b
        peak = np.max(abs(diff), axis=2)
        same = peak <= tol
        mask = _localized_mask(peak) if masks is None else masks[i]
        areas.append(mask.mean())
        full.append(_stats(a, b, diff, same))
        outside.append(_stats(a, b, diff, same, ~mask))
    data = dict(edited_pixel_fraction=float(np.mean(areas)),
                mask_source="diagnostic_difference" if masks is None else "reference")
    for name, rows in (("full_frame", full), ("outside_mask", outside)):
        mse, ssim, ucr = np.mean(rows, 0)
        data.update({name+"_psnr": 10*math.log10(65025/max(float(mse), 1e-12)),
                     name+"_ssim": float(ssim), name+"_ucr": float(ucr)})
    changed = 1-data["full_frame_ucr"]
    worst = min(r[2] for r in outside)
    return dict(**data, worst_frame_ucr=worst, worst_frame=int(np.argmin(np.array(outside)[:, 2])),
                changed_fraction=changed, noop_suspected=changed < .002,
                passed=worst >= .99 and changed >= .002)


def eval_cumulative_drift(first_u8, second_u8, third_u8, mask12=None, mask23=None, tol=6):
    union = None if mask12 is None or mask23 is None else mask12 | mask23
    recent = eval_preservation(second_u8, third_u8, mask23, tol)
    initial = eval_preservation(first_u8, third_u8, union, tol)
    return dict(previous=recent, initial=initial,
                worst_frame_ucr=min(recent["worst_frame_ucr"], initial["worst_frame_ucr"]),
                cumulative_drift=initial["worst_frame_ucr"] < .99,
                noop_suspected=recent["noop_suspected"],
                passed=recent["passed"] and initial["worst_frame_ucr"] >= .99)
