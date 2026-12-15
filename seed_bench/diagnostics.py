"""Layout-specific evidence from delivered pixels, independent of generation route."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageColor

from .render import label


def _rgb(color):
    return np.array(ImageColor.getrgb(color),dtype=np.int16)


def _glyphs(images,strings,position,size,anchor="mm"):
    """Compare binary glyph footprints, allowing for compression around strokes."""
    scores = []
    for image,text in zip(images,strings):
        mask = Image.new("RGB",image.shape[1::-1])
        label(ImageDraw.Draw(mask),*position,text,size,anchor=anchor)
        expected = np.asarray(mask)[:,:,0]>155
        observed = image.min(2)>145
        scores.append((expected & observed).sum()/max(1,(expected | observed).sum()))
    return np.asarray(scores)


def readout(a,s):
    t = np.arange(len(a))/80
    if s["workflow"]==3:
        signal = t-s["curve_amp_px"]/96*np.sin(10*np.pi*t*s["curve_wave_hz"])
        values = s["start"]+(s["end"]-s["start"])*signal
        if s["task_id"]=="T-W3-01" and s["unit"]=="ft":
            values = values/.3048
        else:
            values = values*s["display_scale"]+s["display_offset"]
        strings = [f"{v:,.{s['decimals']}f}{s['unit']}" for v in values]
        region = a[:,367:433,46:317]
        score = _glyphs(region,strings,(18,33),38,"lm")
    else:
        values = s["readout_start"]+t*(s["readout_end"]-s["readout_start"])
        strings = [f"{v:.{s['readout_decimals']}f}{s['readout_unit']}" for v in values]
        region = a[:,379:450,66:414]
        # Mint digits are bright in green, but dark in red.
        green = np.repeat(region[:,:,:,1:2],3,axis=3)
        score = _glyphs(green,strings,(174,35),44)
    active = (region[:,:,:,1]>145).sum((1,2))
    return dict(readout_footprint_min=int(active.min()),readout_glyph_iou=float(score.mean()),
                readout_ok=bool(active.min()>120 and (score>.70).mean()>.96 and min(score[0],score[-1])>.70))


def chart_probes(a,s):
    """Test positive and negative geometry samples on the full frame clock."""
    kind,rows = s["archetype"],s["rows"]
    scores = []
    for f,image in enumerate(a):
        t = f/80
        checks = []
        def probe(x,y,color,wanted=True):
            x,y,wanted = np.broadcast_arrays(x,y,wanted)
            samples = image[np.rint(y).astype(int),np.rint(x).astype(int)]
            hit = np.max(abs(samples-_rgb(color)),axis=-1)<38
            checks.append(float(np.mean(hit==wanted)))
        for j,row in enumerate(rows):
            c = row.get("color")
            if kind=="horizontal_bars":
                u = np.clip((f-s["start_frames"][j])/s["duration_frames"],0,1)
                d = np.arange(2,s["max_width"],4)
                for off in (-15,0,15):
                    probe(s["origin_x"]+d,s["y_centers"][j]+off,c,d<round(int(row["value"])*5.2*u))
            elif kind=="dual_line":
                x0,y0,x1,y1 = s["plot_box"]
                x = np.arange(x0+2,x1-2,3)
                for series,c in zip(s["series"],s["series_colors"]):
                    y = np.interp(x,np.linspace(x0,x1,len(rows)),[y1-3*int(r[series]) for r in rows])
                    probe(x,y,c,x<=x0+(x1-x0)*t)
                break
            elif kind=="radial_gauges":
                angle = np.arange(2,360,4)
                x,y = s["centers"][j]
                probe(x+s["radius"]*np.sin(np.deg2rad(angle)),y-s["radius"]*np.cos(np.deg2rad(angle)),
                      c,angle<t*3.6*int(row["value"]))
                digit = _glyphs([image[y-38:y+38,x-68:x+68]],[f"{round(t*int(row['value']))}%"],(68,38),32)
                checks.append(float(digit[0]))
            elif kind=="gantt_timeline":
                x = np.arange(162,760,4)
                front = 160+600*t
                x = x[abs(x-front)>3]
                y = s["y_centers"][j]
                inside = (x>=160+6*int(row["start_pct"]))&(x<=160+6*int(row["end_pct"]))
                probe(x,y,c,inside & (x<=front))
                probe(x,y,s["inactive_color"],inside & (x>front))
                probe(int(front),100,"#eff8ff")
            elif kind=="kpi_cards":
                x,y,r,b = s["card_boxes"][j]
                d = np.arange(1,284,3)
                v = int(row["value"])*t
                probe(x+24+d,y+130,c,d<round(v*284/int(row["capacity"])))
                sample = image[y+48:y+109,x+10:x+252]
                # Convert the target hue to a binary stroke mask.
                mask = (abs(sample-_rgb(c)).max(2)<65).astype("B")*255
                checks.append(float(_glyphs([np.repeat(mask[:,:,None],3,2)],[str(round(v))],(14,31),38,"lm")[0]))
            elif kind=="waterfall_chart":
                x = s["centers"][j]
                y = np.arange(104,392,2)
                base = 390-3*int(row["base"])
                top = base-round(3*int(row["delta"])*np.clip(4*t-j,0,1))
                for off in (-40,0,40):
                    probe(x+off,y,c,(y>=min(base,top))&(y<max(base,top)))
                if 4*t>=j+1 and j<3:
                    probe(x+80,top,"#eff8ff")
            elif kind=="bubble_quadrant":
                y,x = np.mgrid[-62:63:3,-62:63:3]
                r = round(int(row["radius"])*t*t*(3-2*t))
                dist = np.hypot(x,y)
                keep = (dist>16)&(abs(dist-r)>1.5)
                probe(x[keep]+int(row["cx"]),y[keep]+int(row["cy"]),c,dist[keep]<r)
                if r>=19:
                    probe(int(row["cx"])+r-3,int(row["cy"]),c)
            elif kind=="orbital_clockwork":
                angle = (int(row["angle_deg"])+int(row["omega_deg_s"])*f/16)%360
                x,y = s["center"]
                probe(x+s["radii"][j]*math.sin(math.radians(angle)),
                      y-s["radii"][j]*math.cos(math.radians(angle)),c)
                x,y = s["badge_centers"][j]
                probe(x-57,y,row["badge_color"])
                checks.append(float(_glyphs([image[y-20:y+20,x-61:x+61]],[row["status"]],(61,20),18)[0]))
            elif kind=="logic_waveforms":
                x = np.arange(155,770,6)
                front = 150+620*t
                x = x[(abs(x-front)>4)&((x-150)%62>3)&((x-150)%62<59)]
                if len(x):
                    bits = np.array(list(row["bits"]),int)[(x-150)//62]
                    for bit in (0,1):
                        probe(x,s["y_centers"][j]+28*(1-2*bit),c,(bits==bit)&(x<front))
                probe(int(front),110,"#eff8ff")
            else:
                raise ValueError(kind)
        scores.append(min(checks))
    threshold = {"kpi_cards":.70,"radial_gauges":.78,"orbital_clockwork":.75}.get(kind,.94)
    ok = np.array(scores)>=threshold
    return dict(signal_match=float(np.mean(scores)),min_probe_score=float(min(scores)),
                failed_frames=np.flatnonzero(~ok).tolist(),chart_valid=bool(ok.mean()>.96 and ok[-1]))


def transport(a,s):
    kind = s["archetype"]
    x,y,r,b = s["vessel_box"]
    sx,sy = s["source_xy"]
    start,end = s["level_y"]
    # Estimate level by tracking the first sustained material band inside the walls.
    levels = []
    upper = []
    for im in a:
        if kind=="hourglass_sand":
            pool = im[sy+6:b,sx-6:sx+7]
            upper.append(int((abs(im[y:sy-5,x:r]-_rgb(s["liquid_color"])).max(2)<55).sum()))
            origin = sy+6
        elif kind=="electrolysis_cell":
            pool = np.hstack([im[y+4:260,k-22:k+23] for k in (sx-54,sx+54)])
            origin = y+4
        else:
            pool = im[y+4:b-2,x+7:r-7]
            origin = y+4
        if kind=="burette_titration":
            hit = pool[:,:,2]>100
        else:
            hit = abs(pool-_rgb(s["liquid_color"])).max(2)<54
        rows = np.flatnonzero(hit.mean(1)>(.68 if kind=="hourglass_sand" else .45))
        levels.append(int(origin+rows[0]) if len(rows) else start)
    q = np.arange(81)/80
    if s["drop_period_frames"]:
        q = np.floor(q*10)/10
    error = abs(np.array(levels)-(start+(end-start)*q))
    coverage = float((error<max(12,.22*abs(end-start))).mean())
    ok = coverage>.85 and (levels[-1]-levels[0])/(end-start)>.62
    if upper:
        ok &= upper[-1] < upper[0]*.1
    if s["drop_period_frames"]:
        shaft = a[:,sy+12:y-6,sx-8:sx+9]
        arrivals = (shaft[:,:,:,1]>160).sum((1,2))>5
        ok &= np.count_nonzero(np.diff(arrivals.astype(int))==1)>=8
    return dict(transport_coverage=coverage,level_rise_px=float(levels[0]-levels[-1]),
                liquid_level_px=levels,roi_dynamics_ok=bool(ok))


def natural(a,s,metrics):
    # Filter the dominant static color before looking for the authored process.
    rgb = a[:,::4,::4].astype("f")
    lum = rgb @ np.array([.299,.587,.114],dtype="f")
    kind = s["archetype"]
    activity = np.ptp(lum,axis=0)
    moving = np.max(abs(np.diff(lum,axis=0)),axis=(1,2))>7
    strength = abs(lum-lum[:,:1,:1])
    feature = strength>36
    area = feature.sum((1,2))
    area_delta = float(area[-1]-area[0])
    flow = float(moving.mean())
    extra = {}
    if kind=="storm_surf":
        sky = lum[:,:50].mean((1,2))
        flash = sky>np.median(sky)+10
        extra["flash_frames"] = np.flatnonzero(flash).tolist()
        ok = flash[24:33].any() and flash[59:65].any() and flash.mean()<.35 and activity[65:].mean()>20
    elif kind in ("frost_dendrites","orchid_bloom","ink_diffusion"):
        ok = area[-1]>area[0]*1.5 and area_delta>60 and area[60]>area[15]
        if kind=="ink_diffusion":
            ok &= feature[-1,68:].sum()>80
        if kind=="frost_dendrites":
            ok &= feature[-1,:45,120:].any()
    elif kind=="lava_crust":
        brightness = lum[:,:,28:184].mean((1,2))
        ok = brightness[0]>brightness[40]>brightness[-1]+8
    elif kind=="aurora_fjord":
        sky = lum[:,:56].mean(1)
        water = lum[:,80:].mean(1)
        corr = float(np.corrcoef(sky.ravel(),water.ravel())[0,1]) if water.std()*sky.std() else 0.
        extra["reflection_correlation"] = corr
        ok = corr>.45 and sky[-1].argmax()>sky[0].argmax()+50
    elif kind=="cloud_inversion":
        ok = lum[-1,65:93,120:158].mean()>lum[0,65:93,120:158].mean()+15
    elif kind=="ember_plume":
        ok = (activity[20:86]>40).sum()>300 and lum[:,98:104].mean()>lum[:,:20].mean()+10
    elif kind=="underwater_caustics":
        ok = activity.mean()>40 and activity[65:71,140:145].mean()<activity.mean()*.7
    else:
        ok = activity[40:].mean()>20 and activity[:12].mean()<5
    coherent = (metrics["spatial_autocorr"]>.6 and metrics["chroma_richness"]>.02
                and flow>.65 and ok)
    return dict(metrics,phenomenon=kind,phenomenon_motion_ok=bool(ok),active_motion_coverage=flow,
                feature_area_delta=area_delta,coherent_video=bool(coherent),**extra)


def tracks(a,s):
    """Score silhouette support at moving and empty projected locations.

    The prediction is the analytic union of sphere disks and projected boxes.
    No target RGB or depth frames are consulted.
    """
    from .w6_physics import basis, projected, simulate_task
    from scipy.spatial import ConvexHull
    centers = projected(s)
    p,cam = s["physics_params"],s["camera"]
    scale = cam["px_per_m"]
    states,_,_ = simulate_task(s)
    axes = basis(cam)[:2]
    # Subtract supports using the temporal foreground union. Far from the
    # moving objects an arbitrary static background must not earn track credit.
    samples = a[:,::3,::3].astype(np.int16)
    bg = np.median(samples[:,:6:2,::6],axis=(1,2)).astype(np.int16)
    observed = abs(samples-bg[:,None,None]).max(3)>24
    masks = []
    for frame,positions in enumerate(centers):
        mask = Image.new("1",(samples.shape[2],samples.shape[1]))
        draw = ImageDraw.Draw(mask)
        for j,(x,y) in enumerate(positions/3):
            if j and ("domino_size_m" in p or "block_size_m" in p):
                size = p.get("domino_size_m",p.get("block_size_m"))
                q = states[frame,j,4]
                c,sn = np.cos(q),np.sin(q)
                verts = (np.indices((2,2,2)).reshape(3,-1).T-.5)*size
                verts = verts @ [[c,-sn,0],[sn,c,0],[0,0,1]]
                pts = verts @ axes.T*[scale/3,-scale/3]+[x,y]
                draw.polygon([tuple(pt) for pt in pts[ConvexHull(pts).vertices]],1)
            else:
                r = p.get("radius_m",p.get("sphere_radius_m"))*scale/3
                draw.ellipse((x-r,y-r,x+r,y+r),1)
        masks.append(np.asarray(mask))
    masks = np.stack(masks)
    # A rail or tread can occupy part of the projected disk throughout the
    # sequence. Score the observable part, never credit that static surface.
    moving = masks.any(0) & ~masks.all(0) & (observed.mean(0)<.98)
    expected = masks[:,moving]
    actual = observed[:,moving]
    intersection = (actual & expected).sum(1)
    union = (actual | expected).sum(1)
    scores = intersection/np.maximum(1,union)
    active = (np.count_nonzero(np.diff(actual,axis=0),axis=1)>=2).mean()
    visible = (samples.std((1,2,3))>5).mean()
    ok = scores.mean()>.65 and np.percentile(scores,5)>.45 and active>.40 and visible==1
    return dict(trajectory_iou=float(scores.mean()),track_p05=float(np.percentile(scores,5)),
                active_motion_coverage=float(active),non_blank_ratio=float(visible),physics_ok=bool(ok))
