"""Small deterministic public-instruction renderers and a generic animated title fallback."""
from functools import lru_cache
from math import cos, sin, pi, tau
from textwrap import fill

from PIL import Image, ImageDraw, ImageFont

from . import OUTPUT, selected, submit


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def label(draw, xy, text, size=30):
    draw.multiline_text(xy, text, fill="#f2f6ff", font=font(size), anchor="mm", align="center")


def fourier(d, phase):
    label(d, (640, 68), "f(t) = 4/pi * sum sin(n*t)/n", 38)
    x, y = 252, 328
    for j, n in enumerate((1, 3, 5)):
        r = 132/n
        d.circle((x, y), r, outline="#729bb4", width=2)
        end = x+r*cos(n*phase), y-r*sin(n*phase)
        d.line([(x, y), end], "#ffe28c", 4)
        x, y = end
        left = 104+j*398
        d.rectangle((left, 566, left+300, 588), "#334458")
        d.rectangle((left, 566, left+300/n, 588), "#5ddddb")
        d.circle((left+150*(1+sin(n*phase))/n, 577), 7, "#fff7ce")
        label(d, (left+148, 632), f"N={n}: {4/pi/n:.2f}")
    wave = [(508+i, 328-sum(132/n*sin(n*(phase-i/56)) for n in (1, 3, 5))) for i in range(701)]
    d.line([(x, y), wave[0]], "#95b8ba", 2)
    d.line(wave, "#5ddddb", 4)


def gears(d, phase):
    def gear(x, y, teeth, angle, color):
        points = []
        for i in range(teeth*4):
            a = angle+tau*i/(teeth*4)
            r = teeth*6+(6 if i%4 < 2 else -6)
            points.append((x+r*cos(a), y+r*sin(a)))
        d.polygon(points, color, outline="#fff4d2", width=2)
        d.circle((x, y), 15, "#112842")
        d.line((x, y, x+r*.75*cos(angle), y+r*.75*sin(angle)), "#112842", 5)
    for i in range(0, 1281, 40):
        d.line((i, 0, i, 720), "#1b3d5e")
        d.line((0, i, 1280, i), "#1b3d5e")
    d.circle((640, 325), 262, "#a9c2ce")
    gear(640, 325, 40, 0, "#112842")
    gear(640, 325, 20, 3*phase, "#ecb362")
    for j in range(3):
        a = phase+j*tau/3
        gear(640+180*cos(a), 325+180*sin(a), 10, -3*phase+pi/10, "#6edace")
    label(d, (640, 657), "RATIO 3:1", 40)


def ramp(d, seconds):
    angle = pi/6
    def point(s, height):
        return (203+s*cos(angle)+height*sin(angle), 134+s*sin(angle)-height*cos(angle))
    def slab(lo, hi, bottom, top, color):
        d.polygon([point(lo, bottom), point(hi, bottom), point(hi, top), point(lo, top)], color)
    d.rectangle((0, 636, 1280, 720), "#886149")
    slab(0, 960, -24, 0, "#aab6c4")
    for i in range(21):
        d.line([point(48*i, 0), point(48*i, -15 if i%5 == 0 else -7)], "#445469", 2)
    pos = min(2., .5*4.905*seconds**2)*448
    slab(pos, pos+64, -20, 0, "#965358")
    slab(pos, pos+64, 0, 64, "#ed2836")
    slab(pos, pos+64, 57, 64, "#ff6456")


def gauge(d, seconds, turn):
    d.circle((445, 350), 248, "#be8d48")
    d.circle((445, 350), 223, "#1c2834")
    label(d, (445, 460), "PRESSURE 0-12 BAR", 24)
    for n in range(13):
        a = pi*(1+n/12)
        label(d, (445+186*cos(a), 350+186*sin(a)), str(n), 23)
        if n == (9 if turn == 1 else 11):
            d.line((445, 350, 445+163*cos(a), 350+163*sin(a)), "#fa4850", 10)
    d.rectangle((865, 492, 1025, 541), "#b0bfcb")
    for j in range(22):
        t = (j/22+seconds*.55)%1
        d.circle((940+33*sin(14*t+seconds), 470-320*t), 16+28*t,
                 "#e7edf3" if turn == 1 else "#62bafa")


def render_frame(task, turn, i):
    video = task["video"]
    t = i/video["fps"]
    phase = tau*i/max(1, round(video["duration_s"]*video["fps"])-1)
    im = Image.new("RGB", (1280, 720), "#11243a")
    d = ImageDraw.Draw(im)
    key = task["task_id"]
    if key == "R1_01":
        fourier(d, 4*phase)
    elif key == "R1_05":
        gears(d, phase)
    elif key == "R3d_01":
        ramp(d, t)
    elif key == "R3c_01":
        gauge(d, t, turn)
    else:
        label(d, (640, 330), fill(task["title"], 44), 38)
        d.line((160, 520, 1120, 520), "#516479", 4)
        d.circle((160+960*phase/tau, 520), 14, "#66eee1")
    return im if im.size == tuple(video["resolution"]) else im.resize(tuple(video["resolution"]))


def render(task, n):
    video = task["video"]
    return (render_frame(task, n, i) for i in range(round(video["duration_s"]*video["fps"])))


def run(out=OUTPUT, tasks=None, dry_run=False, split="seed"):
    records = []
    for task in selected(split, tasks):
        for turn in task["turns"]:
            n = turn["turn_id"]
            if dry_run:
                records.append(dict(task_id=task["task_id"], turn_id=n, estimated_usd=0.))
            else:
                records.append(submit(out, "pure_code", task, n, render(task, n)))
    return records
