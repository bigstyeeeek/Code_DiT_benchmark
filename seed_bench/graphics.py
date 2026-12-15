"""Fixed-layout graphics. Coordinates are inclusive only at the Pillow boundary."""
from functools import lru_cache
import math

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from .render import BG, SIZE, WHITE, alpine, label

TRACK = "#304357"


def mix(a, b, u):
    return tuple(round(x*(1-u)+y*u) for x,y in zip(ImageColor.getrgb(a), ImageColor.getrgb(b)))


def chart(t, s):
    im = Image.new("RGB", SIZE, s["background"])
    d = ImageDraw.Draw(im)
    a, rows = s["archetype"], s["rows"]
    f = round(t*80)
    if a == "dual_line":
        l, top, r, b = s["plot_box"]
        d.rectangle((l,top,r,b), outline=TRACK)
        for j, (name, color) in enumerate(zip(s["series"], s["series_colors"])):
            label(d, 180+160*j, 54, name, color=color)
            pts = [(l+(r-l)*k/(len(rows)-1), b-int(row[name])*(b-top)/100)
                   for k,row in enumerate(rows)]
            d.line(pts, color, s["stroke"])
            m = s["marker_radius"]
            for (x,y), row in zip(pts, rows):
                d.ellipse((x-m,y-m,x+m,y+m),color)
                label(d,x,418,row["label"],20)
        if t < 1:
            d.rectangle((1+int(l+(r-l)*t),top,r+m,b-1),BG)
        return im
    if a == "bubble_quadrant":
        l,top,r,b = s["plot_box"]
        x,y = s["axes"]
        d.rectangle((l,top,r,b),outline=TRACK)
        d.line((l,y,r,y),TRACK,2)
        d.line((x,top,x,b),TRACK,2)
    for k,row in enumerate(rows):
        name, c = row["label"], row["color"]
        value = int(row.get("value",0))
        if a == "horizontal_bars":
            y = s["y_centers"][k]
            x,h = s["origin_x"], s["height"]//2
            u = min(1,max(0,(f-s["start_frames"][k])/s["duration_frames"]))
            width = round(s["max_width"]*u*value/100)
            label(d,150,y,name,anchor="rm")
            d.rectangle((x,y-h,x+s["max_width"]-1,y+h-1),TRACK)
            if width:
                d.rectangle((x,y-h,x+width-1,y+h-1),c)
            label(d,720,y,f"{value}%",anchor="lm")
        elif a == "radial_gauges":
            x,y = s["centers"][k]
            r = s["radius"]+s["stroke"]//2
            box = (x-r,y-r,x+r,y+r)
            d.ellipse(box,outline=TRACK,width=s["stroke"])
            d.arc(box,s["start_angle_deg"],s["start_angle_deg"]+3.6*t*value,c,s["stroke"])
            label(d,x,y,f"{round(value*t)}%",32)
            label(d,x,370,name)
        elif a == "gantt_timeline":
            l,r = s["playhead_x"]
            head = l+(r-l)*t
            y,h = s["y_centers"][k],s["height"]//2
            x,end = [l+int(row[p])*(r-l)/100 for p in ("start_pct","end_pct")]
            label(d,140,y,name,anchor="rm")
            d.rectangle((x,y-h,end,y+h-1),s["inactive_color"])
            if head >= x:
                d.rectangle((x,y-h,min(head,end),y+h-1),c)
            d.line((head,s["playhead_y"][0],head,s["playhead_y"][1]),WHITE,2)
        elif a == "kpi_cards":
            x,y,r,b = s["card_boxes"][k]
            d.rounded_rectangle((x,y,r-1,b-1),16,mix(BG,c,.15))
            label(d,x+24,y+30,name,20,anchor="lm")
            label(d,x+24,y+79,str(round(t*value)),38,c,"lm")
            h = s["strip_height"]//2
            for fraction, paint in [(1,TRACK),(value*t/int(row["capacity"]),c)]:
                width = round(fraction*s["strip_width"])
                if width:
                    d.rectangle((x+24,y+130-h,x+23+width,y+129+h),paint)
        elif a == "waterfall_chart":
            x,h = s["centers"][k],s["width"]//2
            delta = int(row["delta"])
            base = s["baseline"]-s["scale"]*int(row["base"])
            u = min(1,max(0,f/s["stage_frames"]-k))
            y = base-round(s["scale"]*delta*u)
            if y != base:
                d.rectangle((x-h,min(base,y),x+h-1,max(base,y)-1),c)
            if u == 1 and k+1 < len(rows):
                d.line((x+h,y,s["centers"][k+1]-h,y),WHITE,2)
            label(d,x,68,f"{delta:+}")
            label(d,x,424,name)
        elif a == "bubble_quadrant":
            x,y = int(row["cx"]),int(row["cy"])
            r = round(int(row["radius"])*t*t*(3-2*t))
            if r:
                d.ellipse((x-r,y-r,x+r,y+r),c)
            label(d,x,y,name,18)
        elif a == "orbital_clockwork":
            cx,cy = s["center"]
            r,m = s["radii"][k],s["node_radius"]
            angle = (int(row["angle_deg"])+int(row["omega_deg_s"])*5*t)%360
            x = cx+r*math.sin(math.radians(angle))
            y = cy-r*math.cos(math.radians(angle))
            d.ellipse((cx-r,cy-r,cx+r,cy+r),outline=TRACK,width=2)
            d.ellipse((x-m,y-m,x+m,y+m),c)
            label(d,*s["hud_centers"][k],f"{name} {round(angle)%360}°",15,c)
            x,y = s["badge_centers"][k]
            w,h = [q//2 for q in s["badge_size"]]
            d.rounded_rectangle((x-w,y-h,x+w-1,y+h-1),10,row["badge_color"])
            label(d,x,y,row["status"],18)
        elif a == "logic_waveforms":
            l,r = s["sweep_x"]
            y,head = s["y_centers"][k],l+(r-l)*t
            label(d,124,y,name,anchor="rm")
            pitch = (r-l)/s["bit_count"]
            pts = []
            for j,bit in enumerate(row["bits"]):
                if l+j*pitch > head:
                    break
                level = y+s["level_offset"]*(1-2*int(bit))
                pts.extend([(l+j*pitch,level),(min(head,l+(j+1)*pitch),level)])
            d.line(pts,c,s["stroke"])
            d.line((head,90,head,420),WHITE,2)
        else:
            raise ValueError(a)
    return im


@lru_cache(12)
def plate_for(theme, seed):
    if theme == "alpine":
        return alpine()
    rng = np.random.default_rng(seed)
    sky, horizon, land = {
        "cliff": ("#1371aa","#dfedf5","#266583"), "geyser": ("#e49750","#ffe3a8","#3c7774"),
        "reef": ("#52bfc7","#14486c","#0c344f"), "dam": ("#809da9","#dce5df","#36687e"),
        "windfarm": ("#c36157","#ffbf76","#584653"), "mesa": ("#945053","#ffc379","#aa5936"),
        "glacier": ("#487698","#e7faff","#2f657c"), "rainforest": ("#476c63","#afc4a3","#173a32"),
        "harbor": ("#9f96ac","#ffccb5","#4d687f")
    }[theme]
    im = Image.new("RGB", SIZE)
    d = ImageDraw.Draw(im)
    for y in range(480):
        d.line((0,y,847,y),mix(sky,horizon,y/195) if y<195 else mix(land,BG,(y-195)/400))
    for _ in range(360):
        x,y = rng.integers([0,200],[848,340])
        d.line((x,y,x+rng.integers(5,50),y),mix(land,horizon,rng.random()*.35))
    if theme == "cliff":
        d.polygon([(0,58),(255,98),(294,215),(407,266),(0,300)],"#5a5048")
        d.line([(0,58),(255,98),(294,215),(407,266)],"#dbbc85",8)
    elif theme == "geyser":
        d.ellipse((66,173,770,319),land,outline="#ecc486",width=20)
        for i in range(25):
            x,y = 401+int(27*math.sin(i/4)),210-7*i
            d.ellipse((x-i-9,y-i,x+i+9,y+i+6),mix(horizon,WHITE,.4))
    elif theme == "reef":
        for x in range(32,848,33):
            d.line([(x,312),(x+12,265),(x,240+rng.integers(-30,20))],"#d67a72",9)
        d.arc((236,75,628,437),180,360,"#e18c76",47)
    elif theme == "dam":
        d.polygon([(104,149),(734,149),(619,304),(176,304)],"#9eaaaa")
        for x in range(210,641,72):
            d.line((x,156,x,304),"#4e6b7d",20)
        d.line((102,149,735,149),WHITE,7)
    elif theme == "windfarm":
        for x,y,r in [(211,126,68),(490,114,93),(690,170,40)]:
            d.line((x,y,x,244),WHITE,6)
            for a in (0,2.094,4.189):
                d.line((x,y,x+math.sin(a)*r,y-math.cos(a)*r),WHITE,5)
    elif theme == "mesa":
        d.polygon([(44,201),(199,149),(228,71),(489,71),(523,175),(717,210)],"#8e4133")
        d.polygon([(458,202),(475,202),(547,244),(471,311),(313,311),(501,244)],"#493e43")
    elif theme == "glacier":
        for x in range(-60,848,70):
            d.polygon([(x,250),(x+35,rng.integers(48,126)),(x+103,100),(x+76,255)],"#bde4f0")
        d.polygon([(392,98),(468,99),(426,177),(446,246),(395,178)],"#175975")
    elif theme == "rainforest":
        for _ in range(240):
            x,y = rng.integers([-60,-80],[848,223])
            d.ellipse((x,y,x+90,y+90),mix(land,horizon,rng.random()*.6))
        d.line([(303,0),(447,181),(465,325)],"#302924",39)
        d.line((447,181,560,0),"#302924",28)
    elif theme == "harbor":
        d.polygon([(576,223),(596,80),(628,80),(648,223)],WHITE)
        d.rectangle((590,57,634,83),"#ab4339")
        d.ellipse((602,61,622,81),"#ffdd71")
        d.polygon([(478,247),(606,208),(848,195),(848,263)],"#484452")
    return im


def hud(t, s, plate):
    im = (plate if plate is not None else plate_for(s["plate_theme"],s["plate_seed"])).copy()
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(s["panel_box"],18,s["panel_color"])
    label(d,*s["title_xy"],s["panel_title"],18,anchor="lm")
    q = np.linspace(0,t,90)
    r = q-s["curve_amp_px"]/96*np.sin(10*np.pi*s["curve_wave_hz"]*q)
    value = (s["start"]+(s["end"]-s["start"])*r[-1])*s["display_scale"]+s["display_offset"]
    label(d,*s["reading_xy"],f"{value:,.{s['decimals']}f}{s['unit']}",38,anchor="lm")
    x,y = s["curve_start"]
    end,top = s["curve_end"]
    d.line((x,435,end,435),"#354657",2)
    pts = list(zip(x+(end-x)*q,y+(top-y)*r))
    d.line(pts,s["color"],5)
    x,y = pts[-1]
    d.ellipse((x-6,y-6,x+6,y+6),s["color"])
    return im


def instrument(t, s):
    im = Image.new("RGB",SIZE,s["background"])
    d = ImageDraw.Draw(im)
    a = s["archetype"]
    x,y,r,b = s["card_box"]
    d.rounded_rectangle((x,y,r-1,b-1),22,s["color"])
    for key,y,sz in [("card_header",144,19),("card",222,38),("card_subtext",315,23)]:
        label(d,640,y,s[key],sz)
    d.line((518,264,762,264),WHITE,2)
    d.rounded_rectangle((64,368,416,459),16,"#243a50")
    value = s["readout_start"]+(s["readout_end"]-s["readout_start"])*t
    label(d,240,414,f"{value:.{s['readout_decimals']}f}{s['readout_unit']}",44,s["readout_color"])
    sx,sy = s["source_xy"]
    x,y,r,b = s["vessel_box"]
    c,jet = s["liquid_color"],s["stream_color"]
    u = math.floor(t*10)/10 if s["drop_period_frames"] else t
    start,end = s["level_y"]
    level = round(start+(end-start)*u)
    if a == "hourglass_sand":
        d.line([(x,y),(r,y),(sx+4,sy),(r,b),(x,b),(sx-4,sy),(x,y)],WHITE,4)
        # Similar triangles have area proportional to the square of their height.
        h = 102*math.sqrt(1-t)
        d.polygon([(sx,sy),(sx-.68*h,sy-h),(sx+.68*h,sy-h)],c)
        h = start-level
        d.polygon([(sx,level),(sx-.68*h,start),(sx+.68*h,start)],c)
        if t < 1:
            d.line((sx,sy,sx,level),jet,3)
    elif a == "electrolysis_cell":
        d.rectangle((x,268,r,b),c)
        for cx in (sx-54,sx+54):
            d.rectangle((cx-27,level,cx+27,300),c)
            d.line([(cx-29,304),(cx-29,y),(cx+29,y),(cx+29,304)],WHITE,3)
            d.line((cx,sy,cx,b),WHITE,8)
            for j in range(8):
                q = (t*4+j/8)%1
                xx,yy = cx+9*math.sin(q*13+j),sy-q*(sy-level)
                d.ellipse((xx-4,yy-4,xx+4,yy+4),outline=jet,width=2)
    else:
        if a == "burette_titration":
            c = mix("#63849b",c,u)
        d.rectangle((x+4,level,r-4,b-3),c)
        if a in ("burette_titration","condenser_drip"):
            d.line([(124,51),(sx,51),(sx,sy)],WHITE,7)
            if a == "condenser_drip":
                for yy in range(68,133,15):
                    d.ellipse((sx-28,yy,sx+28,yy+14),outline=jet,width=3)
            q = (round(t*80)%s["drop_period_frames"])/s["drop_period_frames"]
            yy = sy+(level-sy)*q*q
            d.ellipse((sx-5,yy,sx+5,yy+12),jet)
            if a == "burette_titration":
                d.line([(sx-22,153),(sx-22,173),(x,y)],WHITE,4)
                d.line([(sx+22,153),(sx+22,173),(r,y)],WHITE,4)
        elif a == "crucible_melt":
            for j in range(math.ceil(32*(1-t))):
                xx,yy = x+15+23*(j%8),level-13-23*(j//8)
                d.ellipse((xx-10,yy-10,xx+10,yy+10),"#aabacb",outline=jet)
        elif a == "solar_condensate":
            d.line((98,47,sx,sy),WHITE,5)
            for j in range(4):
                q = (t*3+j/4)%1
                xx = 98+(sx-98)*min(1,1.4*q)
                yy = 47+(sy-47)*min(1,1.4*q)+(level-sy)*max(0,(q-.715)/.285)**2
                d.ellipse((xx-6,yy,xx+6,yy+12),jet)
        else:
            if a == "hydraulic_sightglass":
                d.line((sx,sy,sx,359),jet,7)
            else:
                d.rectangle((sx-42,max(28,sy-31),sx+42,sy),"#657a8c")
                d.line((sx,sy,sx,level),jet,6)
            if a == "espresso_shot":
                d.rectangle((x+4,level,r-4,level+round(12*t)),jet)
            else:
                d.arc((x+5,level-5,r-5,level+5),0,180,jet,3)
                for yy in range(y+15,b,22):
                    d.line((x,yy,x+13,yy),WHITE,2)
        d.line([(x,y),(x,b),(r,b),(r,y)],WHITE,4)
    return im
