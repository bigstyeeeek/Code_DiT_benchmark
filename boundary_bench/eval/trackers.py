"""Conservative image-space measurements. No generator state is accepted."""
import numpy as np
from scipy import ndimage as ndi

from . import physics_gt as gt


def result(name, passed, evidence, status=None, **metrics):
    return dict(id=name, passed=None if passed is None else bool(passed),
                status=status or ("unobservable" if passed is None else "passed" if passed else "failed"),
                evidence=evidence, metrics=metrics)


def eval_temporal_signals(frames_u8, fps=24, motion_required=True):
    if not len(frames_u8) or fps <= 0:
        raise ValueError("Missing frames or fps")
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
            changes.append(np.mean(np.max(delta, axis=2) > 6))
            run = run+1 if changes[-1] < .00005 else 0
            longest = max(longest, run)
        prev = a
    d = np.array(diffs or [0.])
    frozen = float(np.mean(np.asarray(changes or [0.]) < .00005))
    adj_static = frozen >= .95 or longest >= .90 * len(d)
    stride = max(1, min(len(frames_u8) // 4, round(fps * .5)))
    s_changes = []
    run = strided_longest = 0
    for i in range(stride, len(frames_u8)):
        delta = np.abs(frames_u8[i].astype(np.int16) - frames_u8[i-stride].astype(np.int16))
        s_changes.append(float(np.mean(np.max(delta, axis=2) > 8)))
        run = run+1 if s_changes[-1] < .00008 else 0
        strided_longest = max(strided_longest, run)
    strided_frozen = float(np.mean(np.asarray(s_changes or [0.]) < .00008))
    strided_static = strided_frozen >= .88 or strided_longest >= .85 * len(s_changes)
    flicker = float(np.abs(np.diff(d)).mean()) if len(d)>1 else 0.
    jump = float(d.max()/(np.median(d)+.001))
    return dict(blank_frame_ratio=len(blank)/len(frames_u8), blank_frames=blank,
                frozen_frame_ratio=frozen, max_static_run=longest,
                temporal_flicker_l1=flicker, motion_smoothness=float(1/(1+flicker/(.001+d.mean()))),
                max_jump_ratio=jump, worst_transition=int(d.argmax()+1), worst_time_s=float((d.argmax()+1)/fps),
                dynamic_pixel_fraction=float(np.mean(changes or [0.])),
                spatial_autocorr=float(np.mean(corr)), chroma_richness=float(np.mean(colors)),
                is_blank_or_corrupt=bool(blank),
                strided_frozen_ratio=strided_frozen, strided_max_static_run=strided_longest,
                strided_dynamic_pixel_fraction=float(np.mean(s_changes or [0.])),
                is_frozen_static=bool(motion_required and adj_static and strided_static),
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


def color_mask(frame, color):
    r, g, b = np.moveaxis(frame.astype(np.int16), 2, 0)
    if color == "red":
        return (r > 88) & (r-g > 48) & (r-b > 30) & (g < .38*r)
    if color == "blue":
        return (b > 85) & (b-g > 28) & (b-r > 40) & (r < .55*b)
    if color == "green":
        return (g > 70) & (g-r > 30) & (g-b > 22)
    if color == "yellow":
        return (r > 110) & (g >= .78*r) & (g-b > 45) & (r-b > 45)
    if color == "orange":
        return (r > 125) & (g >= .38*r) & (g < .78*r) & (g-b > 30)
    if color == "purple":
        return (r > 70) & (b > 85) & (r >= .55*b) & (r-g > 28) & (b-g > 28)
    if color == "white":
        return frame.min(2) > 205
    if color == "dark_on_light":
        return (r+g+b) < 315
    raise ValueError(color)


def track_color_blob(frames_u8, color="red", min_area=8, count=1):
    points = np.full((len(frames_u8), count, 2), np.nan)
    for i, frame in enumerate(frames_u8):
        parts = _components(color_mask(frame, color), min_area)
        if len(parts) >= count:
            points[i] = sorted(p[1] for p in parts[:count])
    return points[:, 0] if count == 1 else points


def _fit(name, observed, expected, tolerance, **metrics):
    # One uniform spatial scale and a translation. Time may not be rescaled.
    if len(observed) < 4 or not np.isfinite(observed).all():
        return result(name, None, "Incomplete subject track")
    x, y = expected-expected.mean(0), observed-observed.mean(0)
    if np.sum(x*x) < 1e-10 or np.ptp(y, axis=0).max() < 3:
        return result(name, False, "No measurable motion")
    scale = np.sum(x*y)/np.sum(x*x)
    error = float(np.sqrt(np.sum((y-scale*x)**2)/np.sum(y*y)))
    return result(name, scale > 0 and error <= tolerance, f"Relative path error {error:.4f}",
                  rmse_norm=error, pixels_per_m=float(scale), **metrics)


def _params(ref):
    return ref.get("params", ref) if ref else {}


def eval_incline(frames, physics_ref=None, fps=24, color="red", tol=.2):
    params = _params(physics_ref)
    t = np.arange(len(frames))/fps
    ref = gt.incline(**params, t=t)
    stop = min(len(t), int(np.ceil(ref["t_end"]*fps))+1)
    points = track_color_blob(frames[:stop], color)
    angle = np.deg2rad(params.get("theta_deg", 30))
    sign = -1 if len(points) and points[-1, 0] < points[0, 0] else 1
    expected = ref["s"][:stop, None]*[sign*np.cos(angle), np.sin(angle)]
    row = _fit("incline", points, expected, tol)
    if row["passed"] is not None and stop >= 5:
        distance = np.linalg.norm(points-points[0], axis=1)
        a = np.polyfit(t[:stop-1], distance[:-1], 2)[0]*2*ref["s"][stop-1]/max(distance[-1], 1)
        row["metrics"]["acceleration"] = float(a)
        if abs(a-ref["a"]) > tol*ref["a"]:
            return result("incline", False, f"Estimated acceleration {a:.3f} m/s^2", **row["metrics"])
    return row


def eval_projectile(frames, physics_ref=None, fps=24, color="red", tol=.08):
    t = np.arange(len(frames))/fps
    ref = gt.projectile(**_params(physics_ref), t=t)
    n = min(len(t), int(ref["t_end"]*fps)+1)
    points = track_color_blob(frames[:n], color)
    sign = -1 if n and points[-1, 0] < points[0, 0] else 1
    return _fit("projectile", points, np.column_stack((sign*ref["x"][:n], -ref["y"][:n])), tol)


def eval_pendulum(frames, physics_ref=None, fps=24, color="dark_on_light", tol=.12):
    from scipy.signal import find_peaks
    period = gt.pendulum(**_params(physics_ref), t=[0])["period"]
    x = track_color_blob(frames, color)[:, 0]
    if not np.isfinite(x).all():
        return result("pendulum", None, "Lost bob")
    peaks = [find_peaks(sign*x, prominence=.25*np.ptp(x))[0] for sign in (1, -1)]
    intervals = np.concatenate([np.diff(p) for p in peaks])/fps
    if not len(intervals):
        return result("pendulum", False, "No complete oscillation detected")
    actual = float(np.mean(intervals))
    return result("pendulum", abs(actual-period) <= tol*period, f"Period {actual:.3f} s", period=actual)


def eval_collision_1d(frames, physics_ref=None, fps=24, colors=("red", "blue"), tol=.2):
    params = _params(physics_ref)
    t = np.arange(len(frames))/fps
    ref = gt.elastic_collision_1d(**params, t=t)
    contact = ref["t_collision"]
    x = np.column_stack([track_color_blob(frames, c)[:, 0] for c in colors])
    visible = np.isfinite(x).all(1)
    pre = visible & (t < contact-.5/fps)
    post = visible & (t > contact+.5/fps) & (t <= contact+max(.3, contact))
    if min(pre.sum(), post.sum()) < 3:
        return result("elastic_collision_1d", None, "Insufficient contact observations")
    speed = np.polyfit(t[pre], x[pre, 0], 1)[0]
    if abs(speed) < 1:
        return result("elastic_collision_1d", False, "No approach")
    ratios = np.polyfit(t[post], x[post], 1)[0]/speed
    target = np.array([ref["v1_after"], ref["v2_after"]])/params.get("v1", 2.)
    # Both bodies share one coordinate system, including their initial separation.
    use = pre | post
    expected = np.column_stack((ref["x1"], ref["x2"]))[use]
    row = _fit("elastic_collision_1d", x[use].reshape(-1, 1)*np.sign(speed),
               expected.reshape(-1, 1), tol, ratios=ratios.tolist(), expected_ratios=target.tolist())
    if np.max(abs(ratios-target)) > tol:
        return result(row["id"], False, f"Velocity ratios {ratios} vs {target}", **row["metrics"])
    return row


def eval_bounce(frames, physics_ref=None, fps=24, color="green", tol=.15):
    t = np.arange(len(frames))/fps
    ref = gt.bounce(**_params(physics_ref), t=t)
    n = min(len(t), int(ref["first_drop_time"]*fps*2)+2)
    y = track_color_blob(frames[:n], color)[:, 1]
    if not n or not np.isfinite(y).all():
        return result("bounce", None, "Lost ball")
    impact = int(y.argmax())
    height = y[impact]-y[0]
    ratio = float((y[impact]-y[impact:].min())/max(height, 1))
    ok = (height > 3 and abs(t[impact]-ref["first_drop_time"]) <= max(1/fps, tol*ref["first_drop_time"])
          and abs(ratio-ref["rebound_ratio"]) <= tol*ref["rebound_ratio"])
    return result("bounce", ok, f"First rebound ratio {ratio:.3f}", rebound_ratio=ratio)


def eval_count_order_timing(frames, spec, fps=24):
    """Explicit color events, in order of first appearance."""
    colors = spec.get("colors", [])
    if not colors:
        return result("events", None, "Missing color cues")
    times = []
    for color in colors:
        found = [i for i, frame in enumerate(frames) if _components(color_mask(frame, color), 8)]
        if not found:
            return result("events", False, f"Missing {color}")
        times.append(found[0]/fps)
    ok = len(times) == spec.get("count", len(colors)) and all(b > a for a, b in zip(times, times[1:]))
    if "times_s" in spec:
        ok = ok and len(times) == len(spec["times_s"]) and np.allclose(
            times, spec["times_s"], atol=spec.get("tolerance_s", 1/fps))
    return result("events", ok, f"Observed onset seconds {times}", times_s=times)


def eval_waypoint_path(frames, spec, fps=24):
    """Waypoints are (seconds, normalized x, normalized y)."""
    if not spec.get("waypoints"):
        return result("waypoints", None, "Missing waypoints")
    xy = track_color_blob(frames, spec.get("color", "red"))/np.array(frames.shape[1:3][::-1])
    for t, x, y in spec["waypoints"]:
        i = round(t*fps)
        if not 0 <= i < len(xy) or not np.linalg.norm(xy[i]-[x, y]) <= spec.get("tolerance", .05):
            return result("waypoints", False, f"Miss at {t}s")
    return result("waypoints", True, "All sampled waypoints matched")
