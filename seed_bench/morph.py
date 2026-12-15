"""Signed distances to rasterized anchor contours on a common pixel grid."""
from functools import lru_cache
import json
import numpy as np
from PIL import Image, ImageColor, ImageDraw
from scipy.ndimage import distance_transform_edt

from .render import SIZE


@lru_cache(32)
def field(shape, geometry, order, radius, center):
    g = json.loads(geometry)
    im = Image.new("1", SIZE)
    draw = ImageDraw.Draw(im)
    def xy(pair):
        return tuple(round(c+radius*p) for c,p in zip(center,pair))

    def box(extents, offset=(0,0)):
        return xy(np.subtract(offset,extents))+xy(np.add(offset,extents))

    if shape == "ring":
        for value, r in zip((1,0),g["radii"]):
            draw.ellipse(box((r,r)),value)
    elif shape == "twin_disks":
        for offset in g["centers"]:
            draw.ellipse(box([g["radius"]]*2,offset),1)
    elif "half_extents" in g:
        draw.rounded_rectangle(box(g["half_extents"]),round(radius*g.get("corner_radius",0)),1)
    elif shape == "cross":
        for rect in g["rectangle_half_extents"]:
            draw.rectangle(box(rect),1)
    else:
        if "vertices" in g:
            vertices = g["vertices"]
        elif "cubic_path" in g:
            p = np.array(g["cubic_path"])
            vertices = [(1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d
                        for i in range(0,len(p)-1,3)
                        for a,b,c,d in [p[i:i+4]] for t in np.linspace(0,1,65)]
        else:
            if "regular" in g:
                r = np.ones(g["regular"])
            elif shape == "gear":
                r = np.tile(g["tooth_radii"],order)
            elif shape == "trefoil":
                r = g["base_radius"]+g["amplitude"]*np.cos(np.arange(720)*np.pi/360*g["lobes"])
            else:
                r = np.tile(g["alternating_radii"],g["points"])
            angles = np.arange(len(r))*2*np.pi/len(r)
            vertices = zip(r*np.sin(angles),-r*np.cos(angles))
        draw.polygon([xy(p) for p in vertices],1)
    mask = np.asarray(im)
    return (distance_transform_edt(~mask)-distance_transform_edt(mask)).astype("f")


@lru_cache(2)
def polar(center):
    y,x = np.ogrid[:SIZE[1],:SIZE[0]]
    return np.arctan2(x-center[0],center[1]-y).astype("f")


def morph(t,s):
    center = tuple(s["center"])
    def distance(name):
        return field(name,json.dumps(s["shape_library"][name]),s["sides"] if name=="gear" else 0,
                     s["radius"],center)
    a,b = distance(s["start_shape"]),distance(s["end_shape"])
    u = t*t*(3-2*t)
    surface = a*(1-u)+b*u
    if 0 < t < 1:
        for fn,amp,n,phase in zip((np.sin,np.cos),s["wave_amplitudes_px"],
                                  s["wave_orders"],s["wave_phase_rad"]):
            surface -= amp*np.sin(np.pi*t)*fn(n*polar(center)+phase*t)
    start,end = [np.array(ImageColor.getrgb(s[k])) for k in ("start_color","color")]
    rgb = tuple(np.rint(start+(end-start)*u).astype(int))
    im = Image.new("RGB",SIZE,s["background"])
    im.paste(rgb,(0,0,*SIZE),Image.fromarray(surface<0))
    return im
