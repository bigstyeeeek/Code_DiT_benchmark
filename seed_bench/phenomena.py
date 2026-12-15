"""Seeded luminance fields with a separate lighting pass."""
import math

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter

from .render import SIZE, ocean

Y,X = np.mgrid[:240,:424].astype("f")*2


def phenomenon(t,s):
    a,p = s["archetype"],s["comparator"]
    rng = np.random.default_rng(p.get("seed",s["seed"]))
    if a == "storm_surf":
        # Use the exact legacy wave and flash realization for the third palette.
        im = ocean(t,False).convert("L").point(lambda v:min(255,2*v))
    elif a == "underwater_caustics":
        dx,dy = p["drift_px"]
        angle = t*p["cycles"]*2*np.pi
        k = 2*np.pi/p["cell_pitch_px"]
        u = k*(X-dx*t+p["warp_px"]*np.sin(k*Y+angle))
        v = k*(Y-dy*t+p["warp_px"]*np.sin(k*X-angle))
        field = 73+151*np.exp(-7*(np.sin(u)+np.cos(v))**2)+rng.uniform(0,20,X.shape)
        x,y,r = p["pebble"]
        field[(X-x)**2+(Y-y)**2 < r*r] *= .32
        im = Image.fromarray(field.astype("B")).resize(SIZE)
    elif a == "lava_crust":
        l,r = p["banks_x"]
        field = 188+39*np.sin(X*.12+np.sin(Y*.04)+t*6)
        coverage = np.interp(t,[0,1],p["coverage"])
        for i in range(p["islands"]):
            cx,cy = rng.uniform(l,r),rng.uniform(0,480)
            dist = np.hypot(X-cx+8*np.sin(Y*.12),Y-cy+4*np.sin(X*.2))
            field[dist < (20+coverage*100)*rng.uniform(.6,1.2)] = rng.integers(15,65)
        mid = (l+r)/2+18*np.sin(Y*.035)
        field[abs(X-mid)<p["seam_width_px"]/2] = 247
        field[(X<l)|(X>r)] = 8
        im = Image.fromarray(field.astype("B")).resize(SIZE)
    elif a == "dune_ripples":
        f = (X+.42*Y+14*np.sin(Y*.03)-p["crest_shift_px"]*t)*2*np.pi/p["pitch_px"]
        field = 119+72*np.sin(f)+19*np.sin(2*f)
        field[Y<p["horizon_y"]] = 230
        im = Image.fromarray(field.astype("B")).resize(SIZE)
        d = ImageDraw.Draw(im)
        x,y = p["rock"]
        d.polygon([(x-56,y+20),(x-24,y-39),(x+48,y+15)],6)
        for x,y in rng.uniform([0,140],[848,462],(p["grains"],2)):
            x = (x+t*p["grain_shift_px"])%848
            d.line((x,y,x+6,y-2),247,2)
    elif a == "aurora_fjord":
        water = p["waterline_y"]
        x = np.interp(t,[0,1],p["fold_x"])
        offset = np.where(Y>water,p["ripple_px"]*np.sin(.5*Y+t*20),0)
        ridge = p["ribbon_y"]+39*np.sin(.02*(X-x))+offset
        yy = np.where(Y<=water,Y,water-2*(Y-water))
        value = np.exp(-((yy-ridge)/63)**2-((X-x)/235)**2)
        field = 14+235*value*(.76+.24*np.cos(.18*X-t*6))*np.where(Y>water,p["reflection_gain"],1)
        field[(Y>water-70+48*np.sin(X*.013))&(Y<water)] = 1
        im = Image.fromarray(field.astype("B")).resize(SIZE)
    else:
        im = Image.new("L",SIZE,12)
        d = ImageDraw.Draw(im)
        if a == "cloud_inversion":
            sx,sy = p["saddle"]
            d.polygon([(0,430),tuple(p["peaks"][0]),(sx,sy),tuple(p["peaks"][1]),(848,430)],62)
            front = np.interp(t,[0,1],p["front_x"])
            for j in range(p["layers"]):
                for q in np.linspace(0,1,19):
                    x = front-540*q
                    y = sy+j*18+p["curl_px"]*math.sin(x*.022-t*9+j)+max(0,x-sx)*.28
                    d.ellipse((x-65,y-34,x+38,y+53),146+j*13)
            im = im.filter(ImageFilter.GaussianBlur(6))
        elif a == "ink_diffusion":
            x,y = p["source"]
            tip = y+14+t*(p["tip_y"]-y-14)
            spread = p["half_width_px"]*max(0,t-p["split_frame"]/80)/(.999-p["split_frame"]/80)
            for j in range(p["branches"]):
                sign = 1 if j%2 else -1
                shift = rng.uniform(.3,1)
                pts = [(x+sign*q*(spread*shift*q+12*math.sin(12*q+j+t*8)),
                        y+q*(tip-y)-q**4*shift*spread*.35) for q in np.linspace(0,1,45)]
                d.line(pts,110+9*j,5)
            w = 12+min(t,.32)*152
            d.ellipse((x-w,tip-24,x+w,tip+12),132)
            im = im.filter(ImageFilter.GaussianBlur(3))
        elif a == "orchid_bloom":
            x,y = p["center"]
            d.line((x,y,x,480),86,11)
            r = np.interp(t,[0,1],p["radius_px"])
            for j in range(p["segments"]):
                angle = j*2*np.pi/p["segments"]
                reach = r*(1-.18*math.sin(angle+t*3))
                pts = [(x+reach*math.sin(angle)*u+.31*r*math.cos(angle)*math.sin(q),
                        y-reach*math.cos(angle)*u+.31*r*math.sin(angle)*math.sin(q))
                       for q in np.linspace(0,2*np.pi,80) for u in [(1-math.cos(q))/2]]
                d.polygon(pts,112+17*j,outline=236,width=3)
                d.line((x,y,*pts[40]),207,2)
            lip = max(0,(80*t-p["lip_frame"])*1.1)
            d.ellipse((x-lip,y-lip,x+lip,y+lip),255)
        elif a == "ember_plume":
            l,top,r,b = p["source_box"]
            d.ellipse((l,top,r,b),146)
            for _ in range(p["particles"]):
                life = rng.uniform(*p["lifetime_frames"])
                q = (80*t/life+rng.random())%1
                x = rng.uniform(l,r)+p["drift_px"]*math.sin(q*7+life)
                y = top+15-p["rise_px"]*q
                d.line((x,y,x+3,y+15),int(252-180*q),4)
        elif a == "frost_dendrites":
            start,end = np.array(p["root"]),np.array(p["tip"])
            x,y = start
            d.ellipse((x-6,y-6,x+6,y+6),238)
            d.line([tuple(start),tuple(start+t*(end-start))],238,6)
            axis = math.atan2(*(end-start)[::-1])
            for j in range(p["branches"]):
                q = (j+1)/(p["branches"]+2)
                origin = start+q*(end-start)
                angle = axis+math.radians(p["branch_angle_deg"])*(-1)**j
                v = np.array([math.cos(angle),math.sin(angle)])*rng.uniform(46,132)
                if q < t:
                    for k in range(p["levels"]+1):
                        w = min(1,(t-q)*5)
                        if k == 0:
                            d.line([tuple(origin),tuple(origin+v*w)],191,4)
                        elif w > .2*k:
                            base = origin+.2*k*v
                            d.line([tuple(base),tuple(base+v[::-1]*(w-.2*k)*.62)],245,3)
        else:
            raise ValueError(a)
    colors = np.array([ImageColor.getrgb(c) for c in s["palette"]])
    # The light descriptor adjusts exposure without reseeding spatial features.
    gain = .93 if any(k in s["light"] for k in ("night","moon","dusk","twilight")) else 1
    lut = np.stack([np.interp(np.arange(256),[0,128,255],c) for c in colors.T],1)
    return Image.fromarray((lut*gain).astype("B")[np.asarray(im)])
