"""Original 2D procedural seed illustrations, drawn at 2x resolution."""
from functools import lru_cache
from math import cos, sin, pi, sqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import OUTPUT, seeds, submit

SIZE = (848, 480)
INK = "#12243a"
WHITE = "#ffffff"
MINT = "#6be5cf"
GOLD = "#ffbc65"


@lru_cache(None)
def font(size, mono=False):
    for face in (("consolab.ttf", "DejaVuSansMono-Bold.ttf") if mono else
                 ("arialbd.ttf", "DejaVuSans-Bold.ttf")):
        try:
            return ImageFont.truetype(face, size*2)
        except OSError:
            pass
    return ImageFont.load_default(size=size*2)


def coords(points):
    return tuple(round(2*x) for x in points)


class Board:
    def __init__(self, bg):
        self.im = Image.new("RGB", (1696, 960), bg)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, size, fill=WHITE, anchor="mm", mono=False):
        self.d.text(coords((x, y)), s, font=font(size, mono), fill=fill, anchor=anchor)

    def box(self, bounds, fill, r=0):
        self.d.rounded_rectangle(coords(bounds), r*2, fill)

    def oval(self, x, y, rx, ry, color, edge=None, width=1):
        self.d.ellipse(coords((x-rx, y-ry, x+rx, y+ry)), color, edge, width*2)

    def line(self, pts, fill, width=1):
        self.d.line(coords(pts), fill, width*2, joint="curve")

    def poly(self, pts, fill):
        self.d.polygon(coords(pts), fill)

    def finish(self):
        return self.im.resize(SIZE, Image.Resampling.LANCZOS)


def fourier(i, turn):
    b = Board("#102335")
    b.text(40, 36, "SQUARE WAVE    /    ODD HARMONICS", 16, MINT, "lm")
    b.text(40, 78, "f(t) = 4/pi * sum sin(n*t)/n", 27, WHITE, "lm", True)
    b.text(805, 78, "n = 1, 3, 5", 20, GOLD, "rm", True)
    b.line([40, 111, 808, 111], "#476176")
    b.line([376, 268, 808, 268], "#5a7185")
    x, y = 186, 268
    trace = []
    for n, r, label, color, pos in [(1, 90, "1.27", MINT, 142),
                                    (3, 30, "0.42", GOLD, 424),
                                    (5, 18, "0.25", "#ff8890", 700)]:
        a = n*i*pi/40
        u, v = x+r*cos(a), y-r*sin(a)
        b.oval(x, y, r, r, None, color)
        b.line([x, y, u, v], color, 2)
        b.oval(x, y, 3, 3, WHITE)
        b.text(pos, 444, f"N={n}: {label}", 21, color, mono=True)
        x, y = u, v
    for j in range(5*i+1):
        trace.extend([380+j*1.06, 268-sum(90/n*sin(n*j*pi/200) for n in (1, 3, 5))])
    b.line([x, y, trace[-2], y], "#879ab0")
    if i:
        b.line(trace, WHITE, 3)
    for u in [x, trace[-2]]:
        b.oval(u, y, 4, 4, GOLD)
    return b.finish()


def sales(i, turn):
    b = Board(WHITE)
    b.text(52, 44, "Regional sales", 32, INK, "lm")
    b.text(796, 44, "UNITS", 16, "#546779", "rm")
    for tick in range(0, 101, 20):
        y = 400-3*tick
        b.text(72, y, str(tick), 17, INK, "rm")
        b.line([88, y, 800, y], "#dce3ed" if tick else INK)
    b.line([88, 100, 88, 400], INK)
    for x, name, value in zip([180, 356, 532, 708], ["North", "West", "East", "South"],
                              [50, 90, 85 if turn == 2 else 65, 35]):
        y = 400-3*value*min(i/48, 1)
        if i:
            b.box((x-45, y, x+44.5, 399.5), "#ffae52" if turn == 2 and name == "East" else "#2463ad")
        b.box((x-29, y-36, x+29, y-3), WHITE)
        b.text(x, y-20, str(value), 24, INK)
        b.text(x, 430, name, 21, INK)
    return b.finish()


def ramp(i, turn, constant=False):
    b = Board("#dbe5e6")
    for x in range(34, 848, 192):
        b.box((x, 0, x+172, 244), "#f5f4eb", 4)
        b.box((x, 112, x+172, 120), "#dae4e4")
    b.box((0, 388, 848, 480), "#98745b")
    b.box((0, 424, 848, 480), "#634737")
    b.poly([145, 104, 175, 120, 175, 409, 145, 409], "#586676")
    c = sqrt(3)/2
    def xy(s, h):
        return (158+s*c+h/2, 98+s/2-h*c)
    def slab(l, r, bottom, top, color):
        b.poly([*xy(l, bottom), *xy(r, bottom), *xy(r, top), *xy(l, top)], color)
    slab(-46, 637, -17, 0, "#556375")
    slab(-46, 637, -6, 0, "#a9b8c3")
    slab(-46, 637, -2, 0, WHITE)
    for s in (0, 600):
        slab(s-1, s+1, -21, 0, "#0e2437")
    slab(631, 640, -16, 43, "#334656")
    travel = min(600, 600*i/15 if constant else 150*4.905*(i/16)**2)
    slab(travel-33, travel+33, -4, 0, "#472e33")
    slab(travel-31, travel+31, 0, 62, "#981c26")
    slab(travel-30, travel+30, 3, 61, "#d62930")
    slab(travel-29, travel+29, 57, 61, "#ff7972")
    shine = travel-25+42*(travel/600)
    slab(shine, shine+7, 37, 57, "#ffaba0")
    slab(shine+9, shine+11, 37, 57, "#ffaba0")
    return b.finish()


@lru_cache(None)
def soil():
    rng = np.random.default_rng(315)
    a = rng.normal(0, 10, (480, 848, 1)) + [57, 43, 32]
    return Image.fromarray(a.clip(0, 255).astype("uint8")).resize((1696, 960))


def roses(i, turn):
    b = Board(INK)
    b.im.paste(soil())
    for j, (x, y) in enumerate([(304, 120), (544, 120), (304, 360), (544, 360)]):
        growth = min(1, i/36)
        bloom = max(0, (i-25)/55)
        cy = y-24*sin(pi*i/80)
        b.line([x, y, x+9*growth, (y+cy)/2, x, cy], "#799349", 4)
        for side in ((-1, 1) if i else ()):
            u, v = x+side*94*growth, y+side*39*growth
            b.poly([x, y, u-11*side, v-26, u, v, u-28*side, v+16], "#416334")
            b.line([x, y, u, v], "#91ae52")
        b.oval(x, cy, 10+growth*9, 13+growth*10, "#be1738")
        if i:
            for layer, col in enumerate(["#b11732", "#e53348", "#c31937", "#ee4051"]):
                radius = (10+64*bloom)*(.76**layer)
                for k in range(8):
                    a = k*pi/4+layer*.4+j+growth*.4
                    u, v = x+radius*.55*cos(a), cy+radius*.55*sin(a)
                    b.oval(u, v, radius*.5, radius*.5, col, "#ff7880")
                    b.line([u, v, u+radius*.39*cos(a+.18), v+radius*.39*sin(a+.18)], "#fa6164")
            b.oval(x, cy, 3+9*bloom, 3+9*bloom, "#91142b")
    return b.finish()


def pid(im, i):
    overlay = Image.new("RGBA", (568, 308))
    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle((0, 0, 567, 307), 30, (10, 23, 31, 222), "#617580", 2)
    for j, s in enumerate(["TEMP: 93.5 C", "PRESS: 9.0 bar", f"00:0{i//16}"]):
        d.text((40, 51+94*j), s, font=font(28 if j < 2 else 36, True),
               anchor="lm", fill=MINT if j == 2 else WHITE)
    im = im.copy()
    panel = overlay.resize((284, 154), Image.Resampling.LANCZOS)
    im.paste(panel, (26, 24), panel)
    return im


def coffee(i, turn):
    b = Board("#34251f")
    b.box((0, 394, 848, 480), "#715145")
    for x in (451, 615):
        for j in range(3):
            t = (i/42+j/3)%1
            b.oval(x+10*sin(t*8), 230-146*t, 3+t*6, 12, "#694c41")
    b.box((380, -10, 682, 66), "#a9a3a1", 26)
    b.box((493, 52, 566, 106), "#66656b", 10)
    b.oval(530, 104, 32, 6, "#322621")
    b.oval(530, 407, 154, 20, "#3a241b")
    b.oval(675, 308, 76, 61, None, "#e4d5bb", 12)
    b.box((390, 208, 669, 407), "#674d43", 31)
    b.box((398, 211, 661, 398), "#392923", 26)
    y = 368-112*i/80
    b.box((406, y, 653, 393), "#8a421c", 14)
    b.oval(530, y, 123, 18, "#df9753")
    for j in range(6):
        radius = 117*((i/16+j/6)%1)
        b.oval(531, y, radius, radius/8, None, "#a65622", 2)
    b.line([530, 105, 529+2*sin(i*.3), y], "#d18039", 9)
    b.oval(530, 208, 137, 17, None, "#ded8cc", 4)
    b.line([417, 233, 417, 368], "#ecd8bc", 5)
    return pid(b.finish(), i)


def lab(i, turn, background=None):
    b = Board("#172738")
    b.box((0, 351, 848, 480), "#596676")
    t = max(0, min(48, i-16))
    if background is None:
        b.box((162, 174, 372, 355), "#658591", 16)
        b.box((169, 176, 365, 349), "#213c50", 10)
        y = 345-132*t/48
        b.box((171, y, 363, 347), "#b56826")
        b.oval(267, y, 96, 6, "#ffb544")
        for j in range(7):
            b.line([164, 320-20*j, 201 if j%2 == 0 else 186, 320-20*j], WHITE, 2)
        b.oval(267, 174, 107, 8, None, "#c9f4f5", 3)
        u = min(1, i/16, (80-i)/16)
        x = 218+60*u
        b.poly([x, 95, x-100, 157-38*u, x-140, 23, x-55, 9], "#a0c8ce")
        b.poly([x-4, 94, x-98, 148-38*u, x-118, 81-42*u], "#cf782e")
        b.box((-5, 39, x-99, 98), "#ce8c60", 24)
        for j in range(4):
            b.box((x-151, 28+21*j, x-74-j*4, 48+21*j), "#efb58d", 10)
        if 16 <= i < 64:
            b.line([x-4, 92, x-4, y], GOLD, 6)
    else:
        crop = Image.fromarray(background).crop((64, 0, 416, 356))
        b.im.paste(crop.resize((704, 712)), (184, 0))
    b.box((72, 355, 464, 454), "#b6c6cd", 17)
    b.box((115, 367, 421, 443), "#0a2026", 10)
    tenths = (1500*t+24)//48
    b.text(268, 405, f"{tenths//10}.{tenths%10}g", 42, MINT, mono=True)
    b.oval(665, 405, 155, 9, "#374354")
    # An invariant rim contains resampling and 4:2:0 chroma support inside the card.
    b.box((510, 105, 809, 404), "#c1c9c9", 9)
    b.box((518, 113, 801, 396), "#147d80" if turn == 1 else "#984321", 5)
    b.text(660, 159, "SPEC / 01", 21)
    b.text(660, 244, "SAMPLE A" if turn == 1 else "SAMPLE B", 37)
    b.line([541, 289, 779, 289], WHITE, 2)
    b.text(660, 341, "150.0 g ± 0.1 g", 24)
    return b.finish()



def wok(i, turn):
    b = Board("#241f29")
    for x in range(0, 848, 74):
        b.box((x, 12, x+70, 310), "#413338")
    p = i*pi/16
    skin = (219+int(24*sin(p*3)), 139, 88)
    b.box((198, 165, 635, 480), "#d9d3c8", 74)
    b.poly([308, 172, 437, 254, 411, 330], "#ada7a4")
    b.oval(364, 94, 71, 89, skin)
    b.oval(360, 36, 81, 35, "#161722")
    for side in (-1, 1):
        x = 364+side*32
        b.line([x-17*side, 89, x+15*side, 81-3*cos(p)], "#472725", 5)
        b.oval(x, 100, 6, 4, INK)
    b.line([348, 144, 380, 144], "#7d4134", 3)
    for j in range(13):
        x = 288+j*33
        b.poly([x-23, 470, x+6*sin(i+j), 363+37*sin(i*.52+j), x+25, 470], "#fa6524")
        b.poly([x-12, 470, x, 403+17*cos(i+j), x+19, 470], GOLD)
    y = 326+19*sin(p)
    for j in range(4):
        t = (i/32+j*.25)%1
        b.oval(452+j*42+9*cos(9*t), y-208*t, 10+t*5, 24, "#a58c7a")
    b.line([342, y+21, 108, y-77], "#382928", 24)
    b.line([225, 355, 168, y-50], skin, 61)
    b.oval(165, y-53, 41, 35, skin)
    for k in range(4):
        b.line([141+k*14, y-75, 136+k*14, y-47], "#934c36", 3)
    b.line([510+40*cos(p), y+4, 720, 146+27*sin(p)], "#989895", 12)
    b.oval(510+40*cos(p), y, 34, 17, "#aeb3b5")
    b.line([596, 330, 689, 183+26*sin(p)], skin, 54)
    b.oval(689, 183+26*sin(p), 32, 37, skin)
    b.oval(479, y+16, 218, 85, "#292834")
    b.oval(479, y, 222, 39, "#121724", (220, int(145+43*sin(p*3)), 84), 5)
    for j in range(32):
        t = (i/27+j*.005)%1
        b.oval(372+j%9*26+49*(t-.5), y+12-4*t*(1-t)*(68+j%7*18),
               12, 7, ["#84ac4a", "#ff9638", "#dd4224", "#c4d868"][j%4])
    return b.finish()


def surf(i, turn):
    flash = i in (18, 19, 21, 58, 59, 60)
    b = Board("#a2baca" if flash else "#38475b")
    for j in range(12):
        b.oval(j*90-82+i*.7, 27+23*cos(j), 140, 62, "#253445")
    if flash:
        b.line([517, 0, 430, 88, 471, 82, 361, 222], WHITE, 4)
        b.line([460, 85, 516, 125, 492, 165], WHITE, 2)
    b.box((0, 244, 848, 480), "#1e4255")
    for x, y in [(131, 202), (409, 127), (673, 176)]:
        b.poly([x-86, 356, x-52, y, x+27, y-6, x+82, 352], "#132332")
        b.poly([x-52, y, x-24, y, x-29, 340, x-76, 340], "#cbdbe6" if flash else "#435669")
    for j in range(8):
        pts = []
        for x in range(-5, 856, 5):
            crest = max(0, 1-abs(x-406-2*(i-37))/200)*max(0, 1-abs(i-37)/16)
            y = 319+j*23+13*sin(x*.033+i*.32+j)+6*sin(x*.11-i*.45)-crest*213/(1+j)
            pts += [x, y]
        b.poly([*pts, 858, 490, -5, 490], ["#20465c", "#376778", "#1a3c50"][j%3])
        b.line(pts, "#cef0ec", 4)
    for j in range(145):
        t = (i/21+j*.067)%1
        h = 45+160*max(0, 1-abs(i-39)/13)
        b.oval(310+j%24*8+167*t, 321-4*t*(1-t)*h*(1+j%9/17), 3, 2, WHITE)
    return b.finish()


RENDER = dict(C1_01=fourier, C2_01=sales, D1_01=wok, D2_01=surf,
              B1_01=coffee, B2_01=roses, B3_01=lab, B4_01=ramp)


def run(out=OUTPUT, tasks=None):
    manifest = seeds()
    results = []
    for key in tasks or manifest:
        for turn in manifest[key]["turns"]:
            n = turn["turn_id"]
            frames = (RENDER[key](i, n) for i in range(81))
            results.append(submit(out, "pure_code", key, n, frames))
    return results
