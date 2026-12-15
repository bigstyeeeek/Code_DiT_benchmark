"""Exploratory, pixel-only diagnostics on the delivered 81-frame grid."""
import numpy as np
from PIL import ImageColor
from scipy import ndimage as nd


def gray(x):
    return x.astype(np.float32) @ np.array([.299, .587, .114], np.float32)


def chroma(rgb):
    """HSV-like normalized chromaticity, independent of overall brightness."""
    x = np.asarray(rgb, np.float32)
    lo = x.min(-1)
    span = x.max(-1)-lo
    return (x-lo[..., None])/np.maximum(1, span[..., None]), span


def matches(rgb, color):
    c, span = chroma(rgb)
    target, _ = chroma(ImageColor.getrgb(color))
    return (span > 42) & (abs(c-target).max(-1) < .24) & (rgb.max(-1) > 95)


def coherent_pairs(y):
    """Match moving 8x8 blocks to the previous frame on a quarter-scale grid."""
    h, w = (v//8*8 for v in y.shape[1:])
    if min(h, w) < 8:
        return np.zeros(len(y)-1), np.zeros(len(y)-1)
    a = y[:-1, :h, :w]
    b = y[1:, :h, :w]
    def error(x):
        return np.abs(x-b).reshape(len(b), h//8, 8, w//8, 8).mean((2, 4))
    zero = error(a)
    best = zero.copy()
    dx, dy = np.zeros_like(best), np.zeros_like(best)
    padded = np.pad(a, ((0,0), (2,2), (2,2)), mode="edge")
    for i, j in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(-1,1),(1,-1),
                 (2,0),(-2,0),(0,2),(0,-2)):
        err = error(padded[:, 2+i:2+i+h, 2+j:2+j+w])
        take = err < best
        dx[take], dy[take], best[take] = j, i, err[take]
    moving = zero > 2
    good = moving & (best < .76*zero)
    # At least one nearby block must support the same direction.
    def nearby(x):
        return nd.uniform_filter(x*good, (1,3,3), mode="constant")*9-x*good
    support = good & (dx*nearby(dx)+dy*nearby(dy) > .5)
    count = support.sum((1,2))
    return count/np.maximum(1, moving.sum((1,2))), count


def richness(video):
    # 1-pixel neighbours in the original image, sampled on a grid.
    rgb = video[:, ::4, ::4]
    y = gray(rgb)
    p = gray(video[:, :-1:4, :-1:4])
    def corr(other):
        q = gray(other)
        a = p-p.mean((1,2), keepdims=True)
        b = q-q.mean((1,2), keepdims=True)
        return ((a*b).mean((1,2))/np.maximum(1e-6, a.std((1,2))*b.std((1,2)))).mean()
    spatial = float((corr(video[:, 1::4, :-1:4])+corr(video[:, :-1:4, 1::4]))/2)
    # Suppress aliasing in the block matcher, especially on thin features.
    if video.shape[1]%4 == 0:
        y = (y+gray(video[:, 2::4, ::4]))*.5
    coherent, _ = coherent_pairs(y)
    chromatic = float(np.ptp(rgb, axis=3).mean()/255)
    return dict(spatial_autocorr=spatial, coherent_motion_ratio=float(coherent.mean()),
                chroma_richness=chromatic, noise_flag=spatial < .5,
                coherent_video=bool(spatial > .85 and coherent.mean() > .05 and chromatic > .025))


def components(mask, min_w, min_h):
    labels, _ = nd.label(mask)
    boxes = []
    for k, (ys, xs) in enumerate(nd.find_objects(labels), 1):
        if xs.stop-xs.start >= min_w and ys.stop-ys.start >= min_h:
            obj = labels[ys,xs] == k
            if obj.mean() > .65:
                boxes.append((xs.start, ys.start, xs.stop, ys.stop))
    return sorted(boxes)


def bars(a, s):
    counts, heights, valid = [], [], []
    expected = np.array([int(r["value"])*3 for r in s["rows"]])
    centers = np.array([160,336,512,688])
    for im in a:
        # Detect all prominent chromatic rectangles before testing hue or position.
        crop = im[:410]
        red,green,blue = crop.transpose(2,0,1)
        high = np.maximum(np.maximum(red,green),blue)
        low = np.minimum(np.minimum(red,green),blue)
        mask = (high-low > 55) & (high > 105)
        boxes = components(mask, 16, 3)
        counts.append(len(boxes))
        h = np.zeros(4, int)
        ok = np.zeros(4, bool)
        for x,y,r,b in boxes:
            j = abs(centers-(x+r)/2).argmin()
            if abs(centers[j]-(x+r)/2) > 10:
                continue
            h[j] = b-y
            ok[j] = (abs(r-x-96) <= 6 and abs(b-400) <= 4 and
                     matches(crop[y:b:2,x:r:2],s["rows"][j]["color"]).mean() > .8)
        heights.append(h)
        valid.append(ok)
    h = np.array(heights)
    delta = np.diff(h, axis=0)
    growth = ((h[0] <= 5) & (delta.min(0) >= -2) & ((delta>0).sum(0) >= 20)
              & (h[25] > h[10]) & (h[40] > h[25]) & (h[55] > h[40]))
    layout = np.array(valid)[3:].all(0)
    intact = growth & layout & (abs(h[-1]-expected) <= 5)
    count_ok = all(c == 4 for c in counts[3:])
    ratio = abs(h[-1]/max(1,h[-1].sum())-expected/expected.sum()).mean()
    return dict(bar_count=counts[-1], bar_count_ok=count_ok,
                bar_layout_ok=bool(layout.all()), bar_growth_ok=bool(growth.all()),
                heights_px=h[-1].tolist(), expected_px=expected.tolist(),
                height_mae_px=float(abs(h[-1]-expected).mean()), ratio_mae=float(ratio),
                bar_intact=intact.tolist(), bar_heights_by_frame=h.tolist(),
                chart_valid=bool(count_ok and intact.all() and ratio < .02))


def curve(a, s):
    tips, lengths, good, residuals = [], [], [], []
    for frame in a:
        mask = matches(frame[316:450,310:795], s["color"])
        xs = np.flatnonzero(mask.any(0))
        if not len(xs):
            tips.append(0)
            lengths.append(0.)
            good.append(False)
            continue
        # Polyline through column centroids, sampled every six pixels.
        y = (np.arange(len(mask)) @ mask[:,xs])/mask[:,xs].sum(0)
        q = np.clip((xs+310-331)/442,0,1)
        expected = 432-96*q+s["curve_amp_px"]*np.sin(10*np.pi*s["curve_wave_hz"]*q)
        residuals.append(float(np.median(abs(y+316-expected))))
        w = np.ptp(xs)+1
        rise = y[0]-y[-1]
        steps = np.diff(y[::6])
        length = float(np.hypot(6,steps).sum())
        tips.append(int(xs[-1]))
        lengths.append(length)
        good.append(bool(abs(xs[0]-21) < 10 and len(xs) >= .95*w
                         and mask.sum()/w < 14 and w > 28 and rise > .035*w
                         and 2 < w/max(1,np.ptp(y)) < 20 and (steps <= 2).mean() > .9
                         and .76*w < length < 1.28*w))
    delta = np.diff(tips)
    signal_error = max(residuals,default=480.)
    geom = all(good[10:]) and lengths[-1] > 400 and signal_error < 4
    tip_error = abs(np.asarray(tips)-(27+442*np.arange(len(a))/80))
    growth = (tip_error.max()<10 and tips[0] < 45 and tips[-1] >= 450 and delta.min() >= -2
              and delta.max() < 20 and (delta > 0).mean() >= .85)
    return dict(curve_signal_error_px=signal_error,curve_length_px=lengths[-1], curve_geometry_ok=geom,
                curve_growth_ok=bool(growth), curve_tip_by_frame=tips,
                curve_valid=bool(geom and growth))


def rim_stats(a, roi):
    x,y,r,b = roi
    # Along each normal, order four exterior then four interior samples.
    edges = [a[:,y:b,x-4:x+4], a[:,y:b,r-4:r+4][:,:,::-1],
             a[:,y-4:y+4,x:r].swapaxes(1,2), a[:,b-4:b+4,x:r][:,::-1].swapaxes(1,2)]
    band = np.concatenate(edges,1).astype(np.float32)
    jump = band[:,:,4:].mean(2)-band[:,:,:4].mean(2)
    grad = abs(np.diff(band,axis=2)).mean((0,1,3))
    ratio = (grad[3]+1)/(np.delete(grad,3).mean()+1)
    err = abs(jump).mean()
    return dict(rim_gradient_step_ratio=float(ratio), rim_color_jump_rgb=float(err),
                rim_temporal_flicker=float(abs(np.diff(jump,axis=0)).mean()),
                hard_seam=bool(ratio > 2 and err > 10))


def pour(a, s):
    x,y,r,b = s["roi"]
    roi = a[:,y:b,x:r]
    levels, streams = [], []
    # The beaker lies below the nozzle in the supplied inpainting crop.
    for im in roi:
        red,green,blue = im.astype(np.int16).transpose(2,0,1)
        # Thin yellow highlights and optically thick red liquid can belong to
        # the same stream. Find its broad surface independently of brightness.
        warm = (red > 25) & (red-blue > 22) & (red >= green-20)
        pool = warm[190:338,60:305]
        broad = pool.sum(1) >= 38
        runs = nd.find_objects(nd.label(nd.binary_closing(broad,iterations=3))[0])
        # A floating patch cannot establish a pool in the base of the vessel.
        top = min((sl.start for sl, in runs if sl.stop >= 122), default=len(pool))
        levels.append(len(pool)-top)
        # A stream must be narrow and vertically persistent, unlike the hand
        # and vessel above it. A small horizontal tolerance allows waviness.
        jet = warm[125:190,90:280]
        narrow = (jet.sum(1) >= 2) & (jet.sum(1) < 35)
        aligned = nd.maximum_filter1d(jet,13,axis=1)
        streams.append(float((aligned & narrow[:,None]).mean(0).max()))
    rise = np.median(levels[-6:])-np.median(levels[:6])
    rising = (rise > 25 and (np.diff(levels) >= -3).mean() > .9
              and (np.diff(levels) > 0).sum() >= 12)
    stream = float(np.mean(np.array(streams) > .55))
    return dict(liquid_level_px=levels, level_rise_px=float(rise), stream_coverage=stream,
                rising_level=bool(rising), roi_dynamics_ok=bool(rising and stream > .65),
                **rim_stats(a,s["roi"]))


def silhouette(im):
    img = im[::2,::2].astype(np.float32)
    border = np.concatenate((img[:6], img[-6:]))
    fg = abs(img-np.median(border,axis=(0,1))).max(2) > 38
    labels,n = nd.label(fg)
    if not n:
        return fg
    # Keep disconnected disks and intentional apertures.
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return sizes[labels] > 90


def iou(a,b):
    return float((a & b).sum()/max(1,(a | b).sum()))


def transition(a, ref):
    masks = [silhouette(im) for im in a]
    anchors = [silhouette(im) for im in ref]
    start,end = iou(masks[0],anchors[0]), iou(masks[-1],anchors[1])
    areas = [int(mask.sum()*4) for mask in masks[1:-1]]
    jumps = np.array([abs(x.astype(np.int16)-y).mean() for x,y in zip(a,a[1:])])
    scale = max(.01,np.median(jumps[1:-1]))
    boundary = max(jumps[0], jumps[-1])/scale
    adjacent = jumps.max()/scale
    progression = [iou(x,y) for x,y in zip(masks,masks[1:])]
    texture, contrast = [], []
    for im,mask in zip(a[1:-1],masks[1:-1]):
        inside = nd.binary_erosion(mask, iterations=3)
        y = gray(im[::2,::2])
        texture.append(abs(y-nd.gaussian_filter(y,1))[inside].mean() if inside.any() else 0)
        contrast.append(float(np.ptp(np.percentile(y[inside],[5,95]))) if inside.any() else 0)
    valid = float(np.mean(np.array(areas) > 1500))
    shape_motion = float(np.mean(np.array(progression) < .999))
    smooth = (valid == 1 and adjacent < 10 and min(progression) > .65
              and shape_motion >= .65 and (jumps > .05).mean() >= .8 and iou(masks[0],masks[-1]) < .9)
    return dict(start_shape_iou=start, end_shape_iou=end,
                endpoints_ok=min(start,end) > .85, boundary_jump_ratio=float(boundary),
                max_adjacent_jump_ratio=float(adjacent), min_foreground_area=min(areas),
                interior_non_blank_ratio=valid, shape_motion_coverage=shape_motion, min_adjacent_shape_iou=min(progression),
                interior_texture=float(np.mean(texture)), interior_specular_range=float(np.mean(contrast)),
                transition_continuous=bool(smooth))


def sphere_track(y):
    """Search for circular contrast in the left approach lane, independently per frame."""
    # Radial intensity differences on both sides of the contour reject a
    # straight tabletop edge. No texture or specific sphere colour required.
    phi = np.linspace(0,2*np.pi,32,endpoint=False)
    oy,ox = np.sin(phi),np.cos(phi)
    cy,cx = np.mgrid[259:361:3,40:251:3]
    locations, scores = [], []
    for im in y:
        def score(radius):
            def sample(r):
                return im[cy[...,None]+np.rint(r*oy).astype(int),
                          cx[...,None]+np.rint(r*ox).astype(int)]
            return np.minimum(abs(sample(radius-4)-sample(radius+4)),60).mean(2)
        response = np.maximum.reduce([score(r) for r in (28,31,34)])
        k = np.unravel_index(response.argmax(),response.shape)
        locations.append((cx[k],cy[k]))
        scores.append(response[k])
    return np.array(locations),np.array(scores)


def physics(a):
    y = gray(a)
    visible = (y.std((1,2)) > 4)
    _, count = coherent_pairs(y[:,::4,::4])
    centers, score = sphere_track(y)
    distance = np.linalg.norm(np.diff(centers,axis=0),axis=1)
    found = score > 20
    moving = (distance >= 2) & (distance < 18) & found[:-1] & found[1:]
    active = float(((count >= 2) | moving).mean())
    # Discover upright pieces from paired vertical edges in the upper
    # body band. The sphere and falling tips below it do not define zones.
    band = y[:,219:249]
    edges = abs(band[0,:,4:]-band[0,:,:-4]).mean(0) > 20
    zones = [sl for sl, in nd.find_objects(nd.label(nd.binary_closing(edges,np.ones(30)))[0])
             if 18 <= sl.stop-sl.start <= 44 and sl.start >= 16 and sl.stop+12 <= y.shape[2]]
    def first(mask):
        idx = np.flatnonzero(mask)
        return int(idx[0]) if len(idx) else None
    onsets = [first(np.r_[False, moving & (np.diff(centers[:,0]) > 0)])]
    premature = False
    for sl in zones:
        outgoing = y[:,175:264,sl.stop+2:sl.stop+12]
        change = (abs(outgoing-outgoing[0]) > 32).mean((1,2))
        onset = first(change > .09)
        if len(onsets) > 1 and onset is not None:
            incoming = y[:,175:264,sl.start-16:sl.start-5]
            approach = (abs(incoming-incoming[0]) > 32).mean((1,2))
            premature |= not (approach[max(0,onset-4):onset] > .05).any()
        onsets.append(onset)
    ordered = len(zones) == 7 and None not in onsets and min(np.diff(onsets)) > 0
    contact = False
    continuity = False
    if len(onsets) > 1 and onsets[1] is not None:
        t = onsets[1]
        before = centers[max(0,t-3):t+1,0]
        contact = bool(abs(before.max()+31-zones[0].start) < 17 and
                       centers[:t+1,0].max()-centers[0,0] > 30)
        after = centers[t:t+13,0]
        continuity = (contact and found.all() and distance.max() < 18 and
                      len(after) >= 8 and np.ptp(after) >= 8 and
                      (distance[t:t+12] > 0).mean() >= .3)
    wave = bool(ordered and contact and not premature)
    return dict(active_motion_coverage=active, non_blank_ratio=float(visible.mean()),
                causal_wave_monotonicity=wave, onset_frames=onsets,
                no_premature_motion=bool(ordered and not premature and contact),
                sphere_track_coverage=float(found.mean()),
                post_impact_sphere_continuity=bool(continuity),
                physics_ok=bool(active >= .5 and wave and continuity and visible.all()))


def measure(i, a, s, ref=None):
    from .diagnostics import chart_probes, natural, readout, tracks, transport, _glyphs
    if len(a) != 81:
        raise ValueError("Expected 81 delivered frames")
    i = s["workflow"]
    original = s["task_id"].endswith("-01")
    if i == 1:
        m = bars(a,s) if original else chart_probes(a,s)
        valid = m["chart_valid"]
    elif i == 2:
        m = natural(a,s,richness(a))
        valid = m["coherent_video"]
    elif i == 3:
        bg = a[:,:300:2,::2]
        drift = np.array([abs(x.astype(np.int16)-y).mean() for x,y in zip(bg,bg[1:])])
        drift_from_start = max(abs(im.astype(np.int16)-bg[0]).mean() for im in bg)
        m = dict(background=richness(a[:,:300]), bg_is_static=bool(drift.max()<1 and drift_from_start<1),
                 bg_max_adjacent_mae=float(drift.max()), bg_max_drift=float(drift_from_start),
                 **curve(a,s), **readout(a,s))
        title = _glyphs(a[:,330:368,48:311],[s["panel_title"]]*len(a),(16,20),18,"lm")
        m["panel_title_ok"] = bool(title.min()>.75)
        valid = m["curve_valid"] and m["bg_is_static"] and m["readout_ok"] and m["panel_title_ok"]
    elif i == 4:
        if ref is None:
            from .render import frame
            ref = [np.asarray(frame(i,t,s)) for t in (0,1)]
        m = transition(a,[ref[0],ref[-1]])
        mask = silhouette(a[-1])
        target = ImageColor.getrgb(s["color"])
        pixels = a[-1,::2,::2][mask]
        color = float((abs(pixels.astype(int)-target).max(1)<48).mean()) if pixels.size else 0.
        m.update(target_color_coverage=color,target_color_ok=color>.65)
        valid = m["endpoints_ok"] and m["transition_continuous"] and m["target_color_ok"]
    elif i == 5:
        x,y,r,b = s["roi"]
        evidence = pour(a,s) if original else dict(**transport(a,s),**rim_stats(a,s["roi"]))
        m = dict(roi=richness(a[:,y:b,x:r]),**evidence,**readout(a,s))
        for name,y,size in (("card_header",144,19),("card",222,38),("card_subtext",315,23)):
            score = _glyphs(a[:,y-31:y+31,485:795],[s[name]]*len(a),(155,31),size)
            m[name+"_ok"] = bool((score>.75).mean()>.96)
        valid = (m["roi_dynamics_ok"] and m["readout_ok"] and not m["hard_seam"]
                 and m["card_ok"] and m["card_header_ok"] and m["card_subtext_ok"])
    elif i == 6:
        m = physics(a) if original and s["version"]<2 else tracks(a,s)
        valid = m["physics_ok"]
    else:
        raise ValueError(i)
    return dict(m,task_valid=bool(valid))


def preservation(a,b,box):
    """RGB error and luminance SSIM on disjoint 8x8 exterior windows."""
    x,y,r,h = box
    outside = np.ones(a.shape[1:3],bool)
    outside[y:h,x:r] = False
    hist = np.zeros(256,np.int64)
    mse, ssim = [], []
    def blocks(x):
        return x.reshape(x.shape[0]//8,8,x.shape[1]//8,8).mean((1,3))
    valid = blocks(outside) == 1
    for u,v in zip(a,b):
        if (np.array_equal(u[:y],v[:y]) and np.array_equal(u[h:],v[h:])
                and np.array_equal(u[y:h,:x],v[y:h,:x]) and np.array_equal(u[y:h,r:],v[y:h,r:])):
            hist[0] += outside.sum()
            mse.append(0.)
            ssim.append(1.)
            continue
        diff = abs(u.astype(np.int16)-v)
        dr,dg,db = diff.transpose(2,0,1)
        peak = np.maximum(np.maximum(dr,dg),db)
        hist += np.bincount(peak[outside],minlength=256)
        mse.append(sum(np.square(c,dtype=np.float64)[outside].sum() for c in (dr,dg,db))/(3*outside.sum()))
        f,g = gray(u),gray(v)
        mu,nu = blocks(f),blocks(g)
        cov = blocks(f*g)-mu*nu
        var = blocks(f*f)+blocks(g*g)-mu*mu-nu*nu
        score = ((2*mu*nu+6.5025)*(2*cov+58.5225) /
                 ((mu*mu+nu*nu+6.5025)*(var+58.5225)))
        ssim.append(np.clip(score[valid],-1,1).mean())
    err = float(np.mean(mse))
    changed = float(hist[11:].sum()/hist.sum())
    similarity = float(np.mean(ssim))
    return dict(outside_psnr_db=float(10*np.log10(255**2/err)) if err else None,
                outside_identical=err==0, outside_ssim=similarity,
                outside_changed_pct_gt10=changed,
                outside_p95_err=int(np.searchsorted(hist.cumsum(),.95*hist.sum())),
                strict_locality_ok=similarity>.99, locality_ok=changed < .05 or similarity > .95)


def _global_edit(a,b,s,m):
    from .diagnostics import tracks
    from .render import task
    w = s["workflow"]
    if w == 4:
        first = iou(silhouette(a[0]),silhouette(b[0]))
        last = iou(silhouette(a[-1]),silhouette(b[-1]))
        def tint(image):
            pixels = image[::2,::2][silhouette(image)]
            return np.median(pixels,axis=0) if len(pixels) else np.zeros(3)
        shift = float(np.linalg.norm(tint(a[-1])-tint(b[-1])))
        changed = last < .98 if s["version"]==1 else last>.95 and shift>30
        return dict(initial_iou=first,paired_end_iou=last,endpoint_rgb_shift=shift,
                    edit_applied=bool(first>.9 and changed and m["task_valid"]))
    before,after = [clip[:,::4,::4].astype("f") for clip in (a,b)]
    if w == 2:
        illumination = np.linalg.norm((after-before).mean((1,2)),axis=1)
        p,q = gray(before),gray(after)
        p -= p.mean((1,2),keepdims=True)
        q -= q.mean((1,2),keepdims=True)
        corr = (p*q).mean((1,2))/np.maximum(1e-5,p.std((1,2))*q.std((1,2)))
        structural = float(np.median(corr))
        persistent = illumination>10
        result = dict(structural_correlation=structural)
        valid = m["coherent_video"] and structural>.55
    else:
        def objects(clip):
            bg = np.median(clip[:,:5,::4],axis=(1,2))
            fg = abs(clip-bg[:,None,None]).max(3)>24
            return fg & (fg.mean(0)<.98)
        left,right = objects(before),objects(after)
        def colors(fg,im):
            return (im*fg[...,None]).sum((1,2))/np.maximum(1,fg.sum((1,2))[:,None])
        persistent = np.linalg.norm(colors(left,before)-colors(right,after),axis=1)>18
        geometry = float((left & right).sum()/max(1,(left | right).sum()))
        result = dict(paired_geometry_iou=geometry)
        if s["version"]==1:
            # A one-cell tolerance on the quarter-scale contour absorbs
            # chroma-subsampling fringes. Retain raw overlap as a guard
            # against thickening or translating a small body.
            def supported(x,y):
                near = nd.maximum_filter(y,size=(1,3,3))
                return float((x & near).sum()/max(1,x.sum()))
            agreement = min(supported(left,right),supported(right,left))
            result["paired_contour_support"] = agreement
            valid = m["physics_ok"] and geometry>.75 and agreement>.94
        else:
            original = task(s["task_id"])
            old_fit = tracks(b,original)["trajectory_iou"]
            improvement = m["trajectory_iou"]-old_fit
            result.update(previous_rollout_iou=old_fit,rollout_fit_gain=improvement)
            valid = m["physics_ok"] and geometry<.99 and improvement>.02
    coverage = float(persistent.mean())
    return dict(**result,temporal_persistence=coverage,edit_applied=bool(valid and coverage>=.8))


def _chart_edit(a,b,s):
    # Look only where a changed stroke should be visible. This handles a
    # delayed reveal, a narrow line and late clock bits without counting
    # compression noise elsewhere in the edit box as a successful change.
    from .render import task, frame
    baseline = task(s["task_id"])
    x,y,r,h = s["box"]
    evidence = []
    for j,(old,new) in enumerate(zip(a,b)):
        source,target = [np.asarray(frame(1,j/80,spec))[y:h,x:r].astype(np.int16)
                         for spec in (baseline,s)]
        changed = abs(source-target).max(2)>45
        if changed.sum()<8:
            continue
        p,q = old[y:h,x:r][changed],new[y:h,x:r][changed]
        wanted = target[changed]
        err = abs(q-wanted).mean()
        evidence.append(err<42 and err+8<abs(p-wanted).mean())
    return np.array(evidence or [False])


def edit(i,a,b,s,m):
    if len(a) != 81 or a.shape != b.shape:
        raise ValueError("Edit requires a matched pair of 81-frame clips")
    i = s["workflow"]
    if i in (2,4,6):
        return _global_edit(a,b,s,m)
    results = preservation(a,b,s["box"])
    # Foreground glyph changes are necessary evidence of a text edit.
    # Exact transcription is reserved for the independent semantic rubric.
    if i == 1 and s["archetype"]!="vertical_bars":
        target = m["chart_valid"]
        persistent = _chart_edit(a,b,s)
    elif i == 1:
        j = next(k for k,r in enumerate(s["rows"]) if r["label"] == s["row"])
        from .render import task
        base = bars(a, task(1,0))
        old = np.array(base["bar_heights_by_frame"])
        new = np.array(m["bar_heights_by_frame"])
        unaffected = np.arange(4) != j
        preserved = bool(base["chart_valid"] and all(np.array(m["bar_intact"])[unaffected])
                         and abs(old[:,unaffected]-new[:,unaffected]).max() <= 3)
        results["unaffected_bars_intact"] = preserved
        target = m["chart_valid"] and preserved and abs(new[-1,j]-3*s["value"]) <= 3
        persistent = (new[:,j] > old[:,j]+1)
    elif i in (3,5):
        if i == 3:
            patch = np.s_[:,368:437,50:306]
            paint = np.s_[:,316:450:2,310:795:2]
            target = m["task_valid"]
        else:
            patch = np.s_[:,190:255,500:780]
            paint = np.s_[:,100:370:3,502:775:3]
            threshold = .65
            target = m["card_ok"] and m["card_header_ok"] and m["card_subtext_ok"] and m["readout_ok"]
        before,after = gray(a[patch]) > 170, gray(b[patch]) > 170
        changed = (before ^ after).sum((1,2)) > (100 if i==3 else 35)
        text = changed & (after.sum((1,2)) > 300)
        if i == 3:
            # A compressed salmon trace can share edge colors with amber.
            # Vote on stroke cores against both requested and original RGB.
            from .render import task
            original = ImageColor.getrgb(task(s["task_id"])["color"])
            wanted = ImageColor.getrgb(s["color"])
            def has_color(clip):
                samples = clip[paint].astype(np.float32)
                distance = np.square(samples-wanted).sum(3)
                better = distance < np.square(samples-original).sum(3)
                cores = distance < 55**2
                return (better & cores).sum((1,2)) > np.maximum(5,cores.sum((1,2))*.55)
        else:
            def has_color(clip):
                mask = abs(clip[paint].astype(np.int16)-ImageColor.getrgb(s["color"])).max(3)<18
                return mask.mean((1,2)) > threshold
        color,prior = has_color(b),has_color(a)
        persistent = text & color & ~prior
        results["text_change_coverage"] = float(text.mean())
    else:
        raise ValueError(i)
    coverage = float(persistent.mean())
    legacy = s["task_id"].endswith("-01") and s["version"]==1
    local = results["locality_ok"] if legacy else results["strict_locality_ok"]
    return dict(**results, temporal_persistence=coverage,
                edit_applied=bool(target and coverage >= .8 and local))
