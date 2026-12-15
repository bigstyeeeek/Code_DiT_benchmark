import re
import csv
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor

SIZE = (848, 480)
N = 81
BG = "#0c1827"
WHITE = "#eff8ff"
MINT = "#43edcc"
ROOT = Path(__file__).parent / "tasks"
OUT = Path("outputs/seed")


def task_id(i):
    key = f"T-W{i}-01" if isinstance(i, int) else i
    if not isinstance(key, str) or not re.fullmatch(r"T-W[1-6]-(0[1-9]|10)", key):
        raise ValueError(f"Invalid task identifier {i!r}")
    return key


def task(i, v=0):
    if type(v) is not int or v not in (0, 1, 2):
        raise ValueError("Expected version 0, 1 or 2")
    folder = ROOT / task_id(i)

    def read(name):
        return (folder / name).read_text(encoding="utf-8")

    s = json.loads(read("spec.json"))
    patch = json.loads(read(f"delta_{v}.json")) if v else {}
    s.update(patch, version=v)
    if s["workflow"] == 1:
        with (folder / s["csv"]).open(encoding="utf-8", newline="") as f:
            s["rows"] = list(csv.DictReader(f))
        if patch:
            row, = [r for r in s["rows"] if r["label"] == patch["row"]]
            row.update({k: patch[k] for k in row.keys() & patch.keys()})
    raw = read("brief.md")
    s["brief"] = raw.split("\n\n", 1)[0].strip()
    s["full_brief"] = raw
    return s


def encode(path, images, size=SIZE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", "%dx%d" % size, "-r", "16",
                           "-i", "-", "-an", "-c:v", "libx264", "-threads", "4",
                           "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE) as p:
        count = 0
        for im in images:
            assert im.size == size and im.mode == "RGB"
            p.stdin.write(im.tobytes())
            count += 1
        p.stdin.close()
        if p.wait() or count != N:
            raise ValueError("Invalid encoding")


def decode(path, size=SIZE, normalize=False):
    vf = ["-vf", "scale=%d:%d" % size] if normalize else []
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), *vf,
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)
    if normalize:
        if len(frames) < 2:
            raise ValueError("Missing frames")
        return frames[np.linspace(0, len(frames)-1, N).round().astype(int)]
    assert len(frames) == N
    return frames


@lru_cache(None)
def font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def label(d, x, y, text, size=24, color=WHITE, anchor="mm"):
    d.text((x, y), text, fill=color, font=font(size), anchor=anchor)


def alpine():
    im = Image.new("RGB", SIZE)
    d = ImageDraw.Draw(im)
    for y in range(480):
        d.line((0,y,848,y), (41+y//2,86+y//3,130+y//5))
    rng = np.random.default_rng(1)
    for i in range(3):
        for x in range(-100, 1000, 140):
            y = int(rng.integers(48,140))+i*85
            d.polygon([(x-240,480),(x,y),(x+300,480)], (98-i*33,140-i*38,163-i*33))
            d.polygon([(x,y),(x+300,480),(x+80,480)], (50-i*20,95-i*32,132-i*36))
            if not i:
                d.polygon([(x,y),(x+49,y+65),(x+4,y+38),(x-28,y+52)], WHITE)
    return im


def ocean(t, warm):
    im = Image.new("RGB", SIZE, "#92553a" if warm else "#243853")
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(42)
    if abs(t-.35)<.04 or abs(t-.77)<.025:
        d.line([(607,0),(555,74),(583,66),(530,155),(546,149),(491,236)], WHITE, 5)
        d.line([(555,74),(507,86),(463,157)], WHITE, 2)
        im = Image.blend(im, Image.new("RGB", SIZE, WHITE), .26)
        d = ImageDraw.Draw(im)
    for j in range(16):
        xs = np.arange(0,859,6)
        ys = 213+j*19+13*np.sin(xs*.027-23*t+j)+6*np.sin(xs*.068+18*t+j)
        pts = list(zip(xs.tolist(),ys.tolist()))
        d.polygon(pts+[(858,540),(0,540)], (21,96-j*4,123-j*4))
        d.line(pts, "#89cdd6", 2)
        if j == 8:
            for x,y in [(130,252),(274,223),(385,292)]:
                d.polygon([(x-122,418),(x-47,y),(x+23,y-11),(x+99,420)], BG)
                d.polygon([(x-47,y),(x+23,y-11),(x+65,y+85)], "#293345")
    for vx,vy,off in rng.uniform(size=(420,3)):
        u=(t*3+off*.26)%1
        x=390-340*vx*u
        y=354-920*vy*u+925*u*u
        if y<376:
            d.ellipse((x,y,x+4,y+5),WHITE)
    return im


def logo(t, s):
    a = np.arange(360)*np.pi/180
    def radius(n):
        return 156*np.cos(np.pi/n)/np.cos(a%(2*np.pi/n)-np.pi/n)
    u = t*t*(3-2*t)
    r = radius(3)*(1-u)+radius(s["sides"])*u + np.sin(np.pi*t)*(
        21*np.sin(5*a+12*t)+10*np.cos(9*a-16*t))
    rgb = np.array(ImageColor.getrgb(WHITE))*(1-u)+np.array(ImageColor.getrgb(s["color"]))*u
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    d.polygon(list(zip(424+r*np.sin(a),240-r*np.cos(a))),tuple(map(round,rgb)))
    return im


def scale(t, s):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((480,80,799,399),22,s["color"])
    for y,txt,sz in [(144,"SPEC  /  01",19),(222,s["card"],38),(315,"150.0 g     ± 0.1 g",23)]:
        label(d,640,y,txt,sz)
    d.line((518,264,762,264),WHITE,2)
    d.rounded_rectangle((64,368,416,459),16,"#243a50")
    label(d,240,414,f"{150*t:.1f}g",44,MINT)
    d.rectangle((167,345-119*t,313,346),"#ef9638")
    d.line([(160,207),(166,348),(314,348),(320,207)],WHITE,5)
    for y in range(227,340,24):
        d.line((170,y,188,y),WHITE,2)
    d.line((242,105,240+4*np.sin(34*t),345-119*t),"#ffc363",8)
    d.polygon([(128,49),(245,102),(174,158),(88,110)],"#94b9d1")
    d.rounded_rectangle((65,66,147,116),19,"#d99974")
    return im


# SI units. Uniform slender rods with finite collision envelopes, hinged at
# the leading foot. D > (L + W)/2 rules out non-neighbour contact.
L, W, D, R, G = 2.24, .24, 1.26, .60, 9.81
PIVOTS = -3.2 + D*np.arange(7)
CONTACT = np.arcsin((D-W)/L)
INERTIA = L**2/3  # unit domino mass
BALL_MASS = .7
SPEED = 2.
START = -6.18
IMPACT = (PIVOTS[0]-W-R-START)/SPEED


def contact_limit(b, D=D, W=W, L=L):
    """Largest legal upstream angle and its derivative w.r.t. downstream b."""
    # Top front vertex on next rear face, then next lower rear vertex
    # on upstream front face after the two faces become parallel.
    c, s = np.cos(b), np.sin(b)
    u = (D*c-W)/L
    return (np.where(u >= 0, b+np.arcsin(u), np.arctan2(D-W*c, W*s)),
            np.where(u >= 0, 1-D*s/(L*np.sqrt(1-u*u)),
                     W*(W-D*c)/(D*D+W*W-2*D*W*c)))


def resolve(q, omega, pitches=None, W=W, L=L, INERTIA=INERTIA):
    n = len(q)
    if pitches is None:
        pitches = np.full(n-1, D)
    # Position projection eliminates integration drift of resting contacts.
    # Sweeping from the floor backwards keeps every earlier constraint valid.
    q[-1] = min(q[-1], np.pi/2)
    for j in range(n-2,-1,-1):
        q[j] = min(q[j], contact_limit(q[j+1], pitches[j], W, L)[0].item())
    limit, slope = contact_limit(q[1:], pitches, W, L)
    gap = np.r_[limit-q[:-1], np.pi/2-q[-1]]
    jac = (-np.eye(n)+np.diag(slope,1))[gap < 1e-11]
    # Plastic impacts. Solve J (omega + J.T impulse / I) = 0 jointly,
    # discarding tensile reactions so that separating bodies can detach.
    while len(jac):
        impulse = np.linalg.solve(jac @ jac.T, -INERTIA*(jac @ omega))
        if impulse.min() >= -1e-12:
            omega += jac.T @ impulse / INERTIA
            break
        jac = np.delete(jac, impulse.argmin(), axis=0)


@lru_cache(None)
def simulate():
    """Return dense [seconds, sphere x, seven angles] and exact onset times."""
    return chain_states(task(6)["physics_params"])


def chain_states(p):
    W, L, _ = p["domino_size_m"]
    n, pitches = p["count"], np.asarray(p["pitches_m"])
    G, R = p["gravity_m_s2"], p["sphere_radius_m"]
    START, SPEED = p["start_x_m"], p["speed_m_s"]
    BALL_MASS = p["sphere_mass_kg"]
    IMPACT = (p["first_pivot_x_m"]-W-R-START)/SPEED
    CONTACT = np.arcsin((pitches-W)/L)
    INERTIA = p["domino_mass_kg"]*L**2/3
    steps = p["substeps_per_frame"]
    q, omega = np.zeros(n), np.zeros(n)
    t, x, v = 0., START, SPEED
    events, states = [], [[t,x,*q]]
    # Midpoint drift with constant-acceleration substeps. Split the step
    # at each first impact, before applying any impulse to the next body.
    for step in range(1, 80*steps+1):
        end = step/(16*steps)
        while end-t > 1e-12:
            dt = end-t
            acc = 1.5*G/L*np.sin(q)
            hit = False
            if not events and end >= IMPACT:
                dt, hit = IMPACT-t, True
            elif 0 < len(events) < n:
                k = len(events)-1
                if q[k]+dt*(omega[k]+.5*dt*acc[k]) >= CONTACT[k]:
                    gap = CONTACT[k]-q[k]
                    dt = 2*gap/(omega[k]+np.sqrt(omega[k]**2+2*acc[k]*gap))
                    hit = True
            x += dt*v
            q += dt*(omega+.5*dt*acc)
            omega += dt*acc
            t += dt
            if hit:
                if not events:
                    # Rolling solid sphere: m_eff = m + I_sphere/R^2.
                    mass = 1.4*BALL_MASS
                    impulse = (1+p["restitution"])*v/(1/mass+R*R/INERTIA)
                    v -= impulse/mass
                    omega[0] += R*impulse/INERTIA
                events.append(t)
            resolve(q,omega,pitches,W,L,INERTIA)
            states.append([t,x,*q])
    return np.array(states), np.array(events)


def domino(t, depth=False, warm=False):
    """Orthographic ray casting with a shared nearest-surface Z buffer."""
    states,_ = simulate()
    _,x,*q = states[np.abs(states[:,0]-5*t).argmin()]
    # Camera basis, with positive z going away from the viewer.
    yaw,pitch = .29,.31
    c,s = np.cos(yaw),np.sin(yaw)
    right = np.array([c,0,-s])
    far = np.array([s,0,c])
    up = np.array([0,1,0])*np.cos(pitch)+far*np.sin(pitch)
    ray = np.cross(right,up)
    zbuf = np.full(SIZE[::-1],np.inf)
    rgb = np.empty((*SIZE[::-1],3),np.uint8)
    rgb[:] = ImageColor.getrgb(BG)
    palette = np.array([[155,79,52],[255,225,189],[232,155,83]] if warm
                       else [[57,121,151],[216,255,251],[101,207,203]])
    for j,angle in enumerate([*q,None]):
        ball = angle is None
        if ball:
            center = np.array([x,R,0.])
            pad = 34
        else:
            c,s = np.cos(angle),np.sin(angle)
            basis = np.array([[c,-s,0],[s,c,0],[0,0,1]])
            half = np.array([W/2,L/2,.50])
            center = [PIVOTS[j],0,0] + np.array([-W/2,L/2,0]) @ basis
            pad = 69
        cx,cy = 424+52*(right@center), 317-52*(up@center)
        roi = np.s_[max(0,int(cy)-pad):int(cy)+pad,max(0,int(cx)-pad):int(cx)+pad]
        yy,xx = np.ogrid[roi]
        u,v = (xx-cx)/52,(cy-yy)/52
        if ball:
            disc = R*R-u*u-v*v
            inside = disc >= 0
            near = -np.sqrt(np.maximum(0,disc))
            normal = (u[...,None]*right+v[...,None]*up+near[...,None]*ray)/R
            light = np.clip(.5+normal@[-.24,.43,-.38],.28,1.)
            # A material stripe makes rolling and reversal observable.
            phase = (x-START)/R
            light *= np.where(abs(normal@[np.cos(phase),-np.sin(phase),0])<.11,.65,1)
            color = light[...,None]*[253,166,68]
        else:
            origin = u[...,None]*(basis@right)+v[...,None]*(basis@up)
            direction = basis@ray
            direction[abs(direction)<1e-12] = 1e-12
            a,b = (-half-origin)/direction,(half-origin)/direction
            entry = np.minimum(a,b)
            near = entry.max(2)
            inside = near <= np.maximum(a,b).min(2)
            color = palette[entry.argmax(2)]
        z = near+ray@center
        visible = inside & (z < zbuf[roi])
        zbuf[roi][visible] = z[visible]
        rgb[roi][visible] = color[visible]
    if depth:
        val = np.where(np.isfinite(zbuf),np.clip(153-32*zbuf,32,255),12)
        rgb[:] = val[:,:,None]
    return Image.fromarray(rgb)


def frame(i, t, s, plate=None):
    i = s["workflow"]
    if not s["task_id"].endswith("-01"):
        from . import graphics
        if i == 1:
            return graphics.chart(t, s)
        if i == 2:
            from .phenomena import phenomenon
            return phenomenon(t, s)
        if i == 4:
            from .morph import morph
            return morph(t, s)
        if i == 5:
            return graphics.instrument(t, s)
    if i == 3 and plate is None:
        from .graphics import plate_for
        plate = plate_for(s["plate_theme"], s["plate_seed"])
    if i == 3 and (not s["task_id"].endswith("-01") or s["version"] == 2):
        from .graphics import hud
        return hud(t, s, plate)
    if i == 6 and (not s["task_id"].endswith("-01") or s["version"] == 2):
        from .w6_physics import render_physics
        return render_physics(t, s)
    if i == 2 and s["version"] == 2:
        from .phenomena import phenomenon
        return phenomenon(t, s)
    if i==2:
        return ocean(t,"amber" in s["light"])
    if i==4:
        return logo(t,s)
    if i==5:
        return scale(t,s)
    if i==6:
        return domino(t,warm="warm" in s["light"])
    im = plate.copy() if plate else Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    if i==1:
        label(d,84,48,"REGIONAL VOLUME",27,anchor="lm")
        for y in range(100,401,75):
            d.line((80,y,768,y),"#304357")
        for j,row in enumerate(s["rows"]):
            x = 160+176*j
            value = int(row["value"])
            h = round(3*value*min(t*1.4,1))
            if h:
                d.rectangle((x-48,400-h,x+47,399),row["color"])
            label(d,x,377-h,str(value))
            label(d,x,430,row["label"],21)
    if i==3:
        d.rounded_rectangle((32,304,815,463),18,BG)
        label(d,64,350,"ELEVATION",18,anchor="lm")
        m = s["start"]+(s["end"]-s["start"])*(t-7*np.sin(2*np.pi*t)/96)
        value = m if s["unit"]=="m" else m/.3048
        label(d,64,400,f'{value:,.0f}{s["unit"]}',38,anchor="lm")
        d.line((331,435,773,435),"#354657",2)
        pts = [(331+442*u,432-96*u+7*np.sin(2*np.pi*u)) for u in np.linspace(0,t,90)]
        d.line(pts,s["color"],5)
        x,y=pts[-1]
        d.ellipse((x-6,y-6,x+6,y+6),s["color"])
    return im


def inputs():
    OUT.mkdir(parents=True,exist_ok=True)
    for t,name in [(0,"first"),(1,"last")]:
        logo(t,task(4,0)).save(OUT/(name+".png"))
    encode(OUT/"depth.mp4",(domino(j/80,True) for j in range(N)))
    s=task(5,0)
    encode(OUT/"roi.mp4",(scale(j/80,s).crop(s["roi"]) for j in range(N)),(352,352))
    mask=Image.new("RGB",(352,352))
    ImageDraw.Draw(mask).rectangle((1,2,349,339),"white")
    encode(OUT/"mask.mp4",[mask]*N,(352,352))


def code(i,v,path):
    s=task(i,v)
    plate=alpine() if s['task_id']=='T-W3-01' else None
    encode(path,(frame(i,j/80,s,plate) for j in range(N)))


def simulate_task(spec):
    from .w6_physics import simulate_task as solve
    return solve(spec)


def depth_frame(t, s):
    if s["task_id"] == "T-W6-01" and s["version"] < 2:
        return domino(t, depth=True)
    from .w6_physics import render_physics
    return render_physics(t, s, depth=True)


def control_paths(s, directory=Path("outputs/full/controls")):
    names = {4: ("first.png", "last.png"), 5: ("roi.mp4", "mask.mp4"), 6: ("depth.mp4",)}
    prefix = f"{s['task_id']}_V{s['version']}_" if directory != OUT else ""
    return {name.split(".")[0]: Path(directory)/(prefix+name)
            for name in names.get(s["workflow"], ())}


def inputs_for_task(i, v=0, directory=Path("outputs/full/controls")):
    s = task(i, v)
    paths = control_paths(s, directory)
    if not paths:
        return paths
    Path(directory).mkdir(parents=True, exist_ok=True)
    if "first" in paths:
        for t, key in enumerate(("first", "last")):
            frame(i, t, s).save(paths[key])
    elif "depth" in paths:
        encode(paths["depth"], (depth_frame(j/80, s) for j in range(N)))
    else:
        x, y, r, b = s["roi"]
        size = (r-x, b-y)
        encode(paths["roi"], (frame(i, j/80, s).crop(s["roi"]) for j in range(N)), size)
        mask = Image.new("RGB", size)
        x, y, r, b = s["mask_box_local"]
        ImageDraw.Draw(mask).rectangle((x, y, r-1, b-1), "white")
        encode(paths["mask"], [mask]*N, size)
    return paths
