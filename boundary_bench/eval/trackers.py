"""Conservative image-space measurements. No generator state is accepted."""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from . import physics_gt as gt


def result(name, passed, evidence, status=None, **metrics):
    return dict(id=name, passed=None if passed is None else bool(passed),
                status=status or ("unobservable" if passed is None else "passed" if passed else "failed"),
                evidence=evidence, metrics=metrics)


def eval_temporal_signals(frames_u8, motion_required=True):
    blank, diffs, changes, corr, colors = [], [], [], [], []
    prev = None
    run = longest = 0
    for i, frame in enumerate(frames_u8):
        a = frame.astype(np.int16)
        gray = a[::3, ::3].mean(axis=2)
        if gray.std() < 1.5 and np.max(np.ptp(a.reshape(-1, 3), axis=0)) < 12:
            blank.append(i)
        colors.append(np.ptp(a[::4, ::4], axis=2).mean()/255)
        corr.append(1-np.mean(np.diff(gray, axis=1)**2)/(2*gray.var()+1))
        if prev is not None:
            delta = np.abs(a-prev)
            diffs.append(delta.mean()/255)
            changes.append(np.mean(np.max(delta, axis=2) > 10))
            run = run+1 if changes[-1] < .0002 else 0
            longest = max(longest, run)
        prev = a
    d = np.array(diffs or [0.])
    frozen = float(np.mean(np.asarray(changes or [0.]) < .0002))
    flicker = float(np.abs(np.diff(d)).mean()) if len(d)>1 else 0.
    jump = float(d.max()/(np.median(d)+.001))
    return dict(blank_frame_ratio=len(blank)/len(frames_u8), blank_frames=blank,
                frozen_frame_ratio=frozen, max_static_run=longest,
                temporal_flicker_l1=flicker, motion_smoothness=float(1/(1+flicker/(.001+d.mean()))),
                max_jump_ratio=jump, worst_transition=int(d.argmax()+1),
                dynamic_pixel_fraction=float(np.mean(changes or [0.])),
                spatial_autocorr=float(np.mean(corr)), chroma_richness=float(np.mean(colors)),
                is_blank_or_corrupt=bool(blank),
                is_frozen_static=bool(motion_required and (frozen >= .93 or longest >= .88*len(d))),
                has_abrupt_jump=bool(d.max() > .13 and jump > 6))


def _components(mask, minimum=24):
    labels, _ = ndi.label(mask)
    parts = []
    for k, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        if (ys.stop-ys.start)*(xs.stop-xs.start) < minimum:
            continue
        y, x = np.nonzero(labels[ys, xs] == k)
        if len(x) >= minimum:
            parts.append((len(x), (float(xs.start+x.mean()), float(ys.start+y.mean())),
                          (xs.start, ys.start, xs.stop, ys.stop)))
    return sorted(parts, reverse=True)


def _red(frame):
    r, g, b = np.moveaxis(frame.astype(np.int16), 2, 0)
    return (r > 88) & (r-g > 48) & (r-b > 26) & (r > g*1.5)


def track_color_blob(frames_u8, color="red", min_area=30, tolerance=48, count=1):
    """Track largest isolated blobs. Return NaN on missing observations."""
    points = np.full((len(frames_u8), count, 2), np.nan)
    if color is None:
        bg = np.median(frames_u8[::8], axis=0).astype(np.int16)
    for i, frame in enumerate(frames_u8):
        if color is None:
            # Static holds can dominate a temporal median. Include isolated
            # foreground against a uniform surround, even during these holds.
            a = frame.astype(np.int16)
            edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
            if np.mean(edge.std(axis=0)) < 10:
                mask = np.max(abs(a-np.median(edge, axis=0).astype(np.int16)), axis=2) > 32
            else:
                mask = np.max(abs(a-bg), axis=2) > 32
        elif isinstance(color, str) and color == "red":
            mask = _red(frame)
        else:
            mask = np.max(np.abs(frame.astype(np.int16)-np.asarray(color)), axis=2) <= tolerance
        parts = _components(mask, min_area)
        if count == 2 and len(parts) == 1:
            # Two adjacent equal-length carts may share a component at contact.
            _, (cx, cy), (left, _, right, _) = parts[0]
            if abs(right-left-72) <= 4:
                points[i] = [(cx-18, cy), (cx+18, cy)]
                continue
        if len(parts) >= count:
            points[i] = sorted(p[1] for p in parts[:count])
    return points[:, 0] if count == 1 else points


def eval_anchor_points(frames_u8, frame_idx, points_px, tol_px):
    parts = _components(ndi.binary_closing(_red(frames_u8[frame_idx]), iterations=2))
    name = f"anchors.{frame_idx}"
    if not parts:
        return result(name, None, f"Frame {frame_idx}: no isolated red centers")
    pts = [p[1] for p in parts if p[0] >= max(24, parts[0][0]*.06)]
    if len(pts) != len(points_px):
        return result(name, False, f"Frame {frame_idx}: found {len(pts)} centers, expected {len(points_px)}")
    distances = np.linalg.norm(np.array(pts)[:, None]-points_px, axis=2)
    err = float(distances[linear_sum_assignment(distances)].max())
    return result(name, err <= tol_px, f"Frame {frame_idx}: max error {err:.2f} px, limit {tol_px} px",
                  centers=pts, max_error_px=err)


def _trajectory(kind, frames, ref, tol_m):
    ref = ref or dict(type=kind)
    t = np.arange(len(frames))/16
    pos = gt.solve(ref, t-{"projectile": 1, "free_fall": 2}.get(kind, 0))
    count = 2 if kind == "collision" else 1
    if kind == "incline":
        points = track_color_blob(frames)
    else:
        points = track_color_blob(frames, None, count=count)
        if not np.isfinite(points).all():
            red = track_color_blob(frames, count=count)
            if np.isfinite(red).all():
                points = red
    missing = np.where(~np.isfinite(points.reshape(len(points), -1)).all(axis=1))[0]
    if len(missing):
        return result(kind, None, f"Lost subject at frame {missing[0]}", missing_frames=missing.tolist())
    metrics = {}
    if kind == "incline":
        scale = 600/ref.get("length_m", 2.)
        theta = np.deg2rad(ref.get("theta_deg", 30))
        direction = np.array([np.cos(theta), np.sin(theta)])
        expected = points[0]+pos[:, None]*scale*direction
        moving = pos < ref.get("length_m", 2.)
        if moving.sum() >= 3:
            metrics["acceleration"] = gt.fit_acceleration(t[moving], (points[moving]-points[0])@direction/scale)
    elif kind == "pendulum":
        scale = 200
        expected = [424, 70]+scale*ref.get("length_m", 1.)*np.stack([np.sin(pos), np.cos(pos)], 1)
    elif kind == "projectile":
        scale = 150
        expected = [100, 380]+pos*[scale, -scale]
    elif kind == "collision":
        scale = 180
        expected = np.stack([120+scale*pos, np.full_like(pos, points[0, :, 1].mean())], 2)
    elif kind == "free_fall":
        scale = 200
        expected = np.stack([np.full_like(pos, 424), 90+scale*pos], 1)
    else:
        scale = 500
        expected = np.stack([424+scale*pos, np.full_like(pos, 240)], 1)
    errors = np.linalg.norm(expected-points, axis=-1).reshape(len(t), -1).max(axis=1)/scale
    worst = int(errors.argmax())
    return result(kind, errors.max() <= tol_m,
                  f"Frame {worst}: max error {errors.max():.4f} m, limit {tol_m} m",
                  worst_frame=worst, max_error_m=float(errors.max()), **metrics)


def eval_incline(frames_u8, physics_ref=None, tol_m=.08):
    return _trajectory("incline", frames_u8, physics_ref, tol_m)


def eval_pendulum(frames_u8, physics_ref=None, tol_m=.08):
    return _trajectory("pendulum", frames_u8, physics_ref, tol_m)


def eval_projectile(frames_u8, physics_ref=None, tol_m=.08):
    return _trajectory("projectile", frames_u8, physics_ref, tol_m)


def eval_collision(frames_u8, physics_ref=None, tol_m=.08):
    return _trajectory("collision", frames_u8, physics_ref, tol_m)


def eval_free_fall(frames_u8, physics_ref=None, tol_m=.08):
    return _trajectory("free_fall", frames_u8, physics_ref, tol_m)


def eval_spring(frames_u8, physics_ref=None, tol_m=.08):
    return _trajectory("spring", frames_u8, physics_ref, tol_m)


def bars(frame):
    a = frame.astype(np.int16)
    mask = (np.ptp(a, axis=2)>85) & (a.max(axis=2)>125)
    return sorted(box for area, _, box in _components(mask, 400)
                  if box[2]-box[0] >= 10 and box[3]-box[1] >= 25
                  and area > .92*(box[2]-box[0])*(box[3]-box[1]))


def eval_bar_chart_sanity(frames_u8, task, turn):
    name = "bar_chart"
    boxes = bars(frames_u8[-1])
    if (task["task_id"] != "C2_01" or len(boxes)<3 or
            np.ptp([box[3] for box in boxes])>4 or
            np.ptp([x2-x for x, _, x2, _ in boxes])>6):
        return result(name, None, "No unambiguous common-baseline colored bars")
    heights = np.array([bottom-top for _, top, _, bottom in boxes])
    tid = turn["turn_id"] if isinstance(turn, dict) else turn
    expected = np.array([50, 90, 65 if tid == 1 else 85, 35])
    ok = len(boxes)==4 and np.allclose(heights/heights.max(), expected/90, atol=.035)
    if ok:
        previous = np.zeros(4)
        for i in range(4, min(49, len(frames_u8)), 4):
            earlier = bars(frames_u8[i])
            if len(earlier)==4:
                h = np.array([bottom-top for _, top, _, bottom in earlier])
                if np.any(h > heights+4) or np.any(h < previous-4):
                    return result(name, False, f"Frame {i}: nonmonotonic bar growth")
                previous = h
    return result(name, ok, f"Final bar heights {heights.tolist()} px vs ratio {expected.tolist()}")
