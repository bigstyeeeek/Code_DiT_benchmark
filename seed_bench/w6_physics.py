"""Planar SI dynamics embedded in the z=0 plane of a 3-D orthographic scene."""
from functools import lru_cache
import json
import math

import numpy as np
from PIL import Image, ImageColor
from scipy.special import ellipj, ellipk

from .render import SIZE, BG, chain_states, simulate, domino

TIME = np.arange(81)/16


def _pendulum(a, p, t, states, events, diag):
    length, angle = p["length_m"], p["theta0_rad"]
    rate = math.sqrt(p["gravity_m_s2"]/length)
    k = math.sin(angle/2)
    K = ellipk(k*k)
    # The Jacobi solution starts at a turning point. Fold each half-cycle
    # onto the opposite end bob for ideal instantaneous cradle transfers.
    sn,cn,_,_ = ellipj(K-rate*t,k*k)
    theta, omega = 2*np.arcsin(k*sn), -2*k*rate*cn
    if a == "newtons_cradle":
        pivots = p["pivot_x_m"]
        height = p["pivot_y_m"]
        events.extend(np.arange(K/rate,5,2*K/rate))
        idx = np.where(theta<0,0,len(pivots)-1)
    else:
        x,height,_ = p["pivot_m"]
        pivots = [x]
        events.extend(np.arange(2*K/rate,5,2*K/rate))
        idx = np.zeros(len(t),int)
    states[np.arange(len(t)),idx,4] = theta
    states[np.arange(len(t)),idx,5] = omega
    q,w = states[:,:,4],states[:,:,5]
    states[:,:,0] = pivots+length*np.sin(q)
    states[:,:,1] = height-length*np.cos(q)
    states[:,:,2] = length*w*np.cos(q)
    states[:,:,3] = length*w*np.sin(q)
    diag.update(period_s=4*K/rate,pivots_x=pivots,pivot_height=height)


def _flight(a,p,t,states,events,diag):
    x,y,_ = p["center0_m"]
    vx,vy,_ = p["velocity0_m_s"]
    radius,g,e = p["radius_m"],p["gravity_m_s2"],p["restitution"]
    step = p.get("step_drop_m",0)
    floor = p.get("floor_y_m",p.get("pad_y_m",p.get("lowest_y_m",0)))+step*(p.get("count",1)-1)
    states[:,0,0],states[:,0,2] = x+vx*t,vx
    if a == "projectile_barrier":
        half = p["wall_size_m"][0]/2+radius
        crossing = (p["wall_center_x_m"]+np.array([-half,half])-x)/vx
        # A conservative bound over the wall expanded by the sphere radius.
        diag["wall_clearance_m"] = min(y+vy*crossing-.5*g*crossing**2)-radius-p["wall_size_m"][1]
    start = 0.
    clearance = []
    while start <= 5:
        dt = t[t>=start]-start
        states[t>=start,0,1] = y+vy*dt-.5*g*dt**2
        states[t>=start,0,3] = vy-g*dt
        impact = (vy+math.sqrt(max(0,vy*vy+2*g*(y-floor-radius))))/g
        if step and start:
            edge = p["first_edge_x_m"]+len(events)*p["tread_width_m"]
            # Once the center passes a tread edge the closest feature is
            # the upper corner, then the vertical face. Minimize squared
            # center distance on this interval, including stationary points.
            dx = x+vx*start-edge
            lo,hi = -dx/vx,min(impact,5-start)
            if lo <= hi:
                roots = np.roots([.5*g*g,-1.5*vy*g,vx*vx+vy*vy-g*radius,
                                  vx*dx+vy*radius])
                times = [lo,hi]+[z.real for z in roots if abs(z.imag)<1e-9 and lo<z.real<hi]
                for u in times:
                    dy = max(0,radius+vy*u-.5*g*u*u)
                    clearance.append(math.hypot(dx+vx*u,dy)-radius)
        if start+impact > 5 or (step and len(events)==p["count"]):
            break
        start += impact
        events.append(start)
        vy = (g*impact-vy)*e
        y = floor+radius
        floor -= step
        if not step and vy < 1e-6:
            # Finite accumulation time for the geometric series of impacts.
            diag["rest_time_s"] = start+2*vy/(g*(1-e))
            states[t>=start,0,1] = y
            states[t>=start,0,3] = 0
            break
    diag["impact_x_m"] = x+vx*np.asarray(events)
    if step:
        diag["riser_clearance_m"] = min(clearance)


def _rail(p,t,states,events,diag):
    x = np.array(p["centers_x_m"],float)
    v = np.array(p["speeds_m_s"],float)
    mass = np.full(len(x),p["mass_kg"]) if "mass_kg" in p else np.array([p["m1"],p["m2"]])
    r = p["radius_m"]
    states[:,:,1] = r+p["track_y_m"]
    diag["masses_kg"] = mass
    start = 0.
    for j in range(len(x)):
        dt = t[t>=start,None]-start
        states[t>=start,:,0] = x+v*dt
        states[t>=start,:,2] = v
        if j == len(x)-1:
            break
        rel = v[j]-v[j+1]
        duration = (x[j+1]-x[j]-2*r)/rel
        x += v*duration
        start += duration
        events.append(start)
        impulse = (1+p["restitution"])*rel/(1/mass[j]+1/mass[j+1])
        v[j] -= impulse/mass[j]
        v[j+1] += impulse/mass[j+1]


def _ramp(p,t,states,events,diag):
    theta,L,R = p["incline_rad"],p["ramp_length_m"],p["radius_m"]
    x0,base = p["foot_x_m"],p["table_y_m"]
    block = p["block_center_x_m"]
    factor = 1+p["inertia_factor"]
    m,M = factor*p["sphere_mass_kg"],p["block_mass_kg"]
    a = p["gravity_m_s2"]*math.sin(theta)/factor
    v = p["speed_m_s"]
    speed = math.sqrt(v*v+2*a*L)
    foot = (speed-v)/a
    hit = foot+(block-p["block_size_m"][0]/2-R-x0)/speed
    impulse = (1+p["restitution"])*speed/(1/m+1/M)
    events.extend([foot,hit])
    remaining = L-v*t-.5*a*t*t
    dx = speed*(t-foot)-impulse/m*np.maximum(0,t-hit)
    states[:,0,0] = x0+np.where(t<foot,-remaining*np.cos(theta),dx)
    states[:,0,1] = base+R+np.maximum(0,remaining)*np.sin(theta)
    states[:,0,2] = np.where(t<foot,(v+a*t)*np.cos(theta),speed-impulse/m*(t>=hit))
    states[:,0,3] = np.where(t<foot,-(v+a*t)*np.sin(theta),0)
    states[:,0,4] = np.where(t<foot,L-remaining,L+dx)/R
    states[:,0,5] = np.hypot(states[:,0,2],states[:,0,3])/R
    states[:,1,0] = block+impulse/M*np.maximum(0,t-hit)
    states[:,1,1] = base+p["block_size_m"][1]/2
    states[:,1,2] = impulse/M*(t>=hit)
    diag.update(foot_speed_m_s=speed, impulse_ns=impulse)


@lru_cache(24)
def _solve(a, raw):
    p = json.loads(raw)
    n = p.get("count",1)
    if "domino" in a:
        n += 1
    elif a in ("inclined_ramp","asymmetric_collision"):
        n = 2
    elif a == "staircase_bounce":
        n = 1
    states = np.zeros((len(TIME),n,6))
    events,diag = [],{}
    if "domino" in a:
        dense,events = chain_states(p)
        width,length,_ = p["domino_size_m"]
        pivots = p["first_pivot_x_m"]+np.cumsum([0,*p["pitches_m"]])
        q = dense[np.searchsorted(dense[:,0],TIME),2:]
        x = np.interp(TIME,dense[:,0],dense[:,1])
        states[:,0,0],states[:,0,1] = x,p["sphere_radius_m"]
        states[:,0,4] = (x-x[0])/p["sphere_radius_m"]
        states[:,1:,0] = pivots+(.5*length*np.sin(q)-.5*width*np.cos(q))
        states[:,1:,1] = .5*length*np.cos(q)+.5*width*np.sin(q)
        states[:,1:,4] = q
        for k in (0,1,4):
            states[:,:,k+(2 if k<2 else 1)] = np.gradient(states[:,:,k],1/16,axis=0)
        diag.update(dense=dense,pivots_x=pivots,angles=q)
    elif a in ("newtons_cradle","nonlinear_pendulum"):
        _pendulum(a,p,TIME,states,events,diag)
    elif a in ("billiard_chain","asymmetric_collision"):
        _rail(p,TIME,states,events,diag)
    elif a == "inclined_ramp":
        _ramp(p,TIME,states,events,diag)
    else:
        _flight(a,p,TIME,states,events,diag)
    return states,np.asarray(events),diag


def simulate_task(spec):
    """Return [frame,body,(x,y,vx,vy,theta,omega)], event seconds and solver evidence.

    Domino velocity channels are frame differences. Dense contact states are in
    diagnostics['dense']. Angles are clockwise for rods and measured from
    downward vertical for pendulums. Treat cached trajectories as read-only.
    """
    if spec["workflow"] != 6:
        raise ValueError("A mechanics task is required")
    return _solve(spec["archetype"],json.dumps(spec["physics_params"],sort_keys=True))


def basis(camera):
    a,b = camera["yaw_rad"],camera["pitch_rad"]
    right = np.array([math.cos(a),0,-math.sin(a)])
    up = np.array([math.sin(a)*math.sin(b),math.cos(b),math.cos(a)*math.sin(b)])
    return np.array([right,up,np.cross(right,up)])


def projected(spec):
    camera = spec["camera"]
    states,_,_ = simulate_task(spec)
    xy = states[:,:,:2] @ basis(camera)[:2,:2].T
    return camera["origin_px"]+xy*np.array([1,-1])*camera["px_per_m"]


class Scene:
    """Intersect orthographic rays in a tight projected bounding rectangle."""
    def __init__(self,camera):
        self.axes = basis(camera)
        self.scale = camera["px_per_m"]
        self.center = camera["origin_px"]
        self.z = np.full(SIZE[::-1],np.inf)
        self.rgb = np.empty((*SIZE[::-1],3),np.uint8)
        self.rgb[:] = ImageColor.getrgb(BG)

    def body(self,xy,size,color,angle=0):
        pos = self.axes @ [*xy,0]
        cx = self.center[0]+self.scale*pos[0]
        cy = self.center[1]-self.scale*pos[1]
        c,s = math.cos(angle),math.sin(angle)
        rotation = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        basis = rotation @ self.axes.T
        sphere = np.isscalar(size)
        if sphere:
            w = h = self.scale*size+1
        else:
            half = np.array(size)*.5
            w,h = self.scale*(half @ abs(basis[:,:2]))+1
        if cx+w < 0 or cy+h < 0 or cx-w >= SIZE[0] or cy-h >= SIZE[1]:
            return
        roi = np.s_[max(0,int(cy-h)):min(SIZE[1],int(cy+h)+1),
                    max(0,int(cx-w)):min(SIZE[0],int(cx+w)+1)]
        yy,xx = np.ogrid[roi]
        u,v = (xx-cx)/self.scale,(cy-yy)/self.scale
        if sphere:
            disc = size**2-u*u-v*v
            near = -np.sqrt(np.maximum(disc,0))
            inside = disc>=0
            shade = np.clip(.58+(-.27*u+.41*v-.37*near)/size,.34,1)
            stripe = abs(basis[0,0]*u+basis[0,1]*v+basis[0,2]*near)<.085*size
            shade[stripe] *= .66
        else:
            origin = u[...,None]*basis[:,0]+v[...,None]*basis[:,1]
            ray = basis[:,2].copy()
            ray[abs(ray)<1e-12] = 1e-12
            lo,hi = (-half-origin)/ray,(half-origin)/ray
            entry = np.minimum(lo,hi)
            near = entry.max(2)
            inside = near <= np.maximum(lo,hi).min(2)
            shade = np.choose(entry.argmax(2),[.65,1.,.84])
        z = pos[2]+near
        visible = inside & (z < self.z[roi])
        self.z[roi][visible] = z[visible]
        self.rgb[roi][visible] = shade[visible,None]*color


@lru_cache(12)
def _supports(a,raw,camera,warm):
    p = json.loads(raw)
    scene = Scene(json.loads(camera))
    def box(x,y,dims,angle=0):
        scene.body((x,y),dims,[149,94,70] if warm else [76,114,136],angle)
    if a == "staircase_bounce":
        w = p["tread_width_m"]
        for j in range(p["count"]):
            h = (p["count"]-1-j)*p["step_drop_m"]+.4
            box(p["first_edge_x_m"]+(j+.5)*w,h/2-.4,[w,h,p["depth_m"]])
    elif a == "projectile_barrier":
        dims = p["wall_size_m"]
        box(p["wall_center_x_m"],dims[1]/2,dims)
        l,r = p["pad_x_m"]
        box((l+r)/2,p["pad_y_m"]-.1,[r-l,.2,1.5])
    elif a == "inclined_ramp":
        L,angle = p["ramp_length_m"],p["incline_rad"]
        x,R = p["foot_x_m"],p["radius_m"]
        box(x-L/2*np.cos(angle)-(R+.06)*np.sin(angle),
            R+L/2*np.sin(angle)-(R+.06)*np.cos(angle),[L,.12,1.4],angle)
        box(x+4.5,-.06,[10,.12,1.4])
    elif a not in ("newtons_cradle","nonlinear_pendulum") and "domino" not in a:
        box(0,-.09,[20,.18,1.25])
    return scene


def render_physics(t,s,depth=False):
    if s["task_id"]=="T-W6-01" and s["version"]<2:
        return domino(t,depth,"warm" in s["light"])
    a,p,camera = s["archetype"],s["physics_params"],s["camera"]
    states,_,diag = simulate_task(s)
    warm = "warm" in s["light"]
    still = _supports(a,json.dumps(p),json.dumps(camera),warm)
    scene = Scene(camera)
    scene.z[:] = still.z
    scene.rgb[:] = still.rgb
    palette = ([[244,156,94],[255,210,157]] if warm else
               [[82,132,255],[126,165,255]] if s["material"]=="satin cobalt" else
               [[152,226,238],[192,251,231]])
    for j,(x,y,vx,vy,q,omega) in enumerate(states[round(t*80)]):
        size = p.get("radius_m",p.get("sphere_radius_m"))
        if j and "domino" in a:
            size = p["domino_size_m"]
        elif j and a=="inclined_ramp":
            size = p["block_size_m"]
        if "pivot_height" in diag:
            px,py = diag["pivots_x"][j],diag["pivot_height"]
            scene.body(((x+px)/2,(y+py)/2),[.04,p["length_m"],.04],palette[1],-q)
            scene.body((px,py),.08,palette[0])
        scene.body((x,y),size,palette[j%2],q)
    if depth:
        mapped = np.clip(camera["depth_bias"]-camera["depth_gain"]*scene.z,*camera["depth_clip"])
        scene.rgb[:] = np.where(np.isfinite(scene.z),mapped,camera["background_depth"])[...,None]
    return Image.fromarray(scene.rgb)
