"""SI reference motion from release at t=0. Positive vertical coordinates point up."""
from math import cos, radians, sin, sqrt

import numpy as np


def _times(t, duration, fps):
    return np.arange(round(duration*fps)+1)/fps if t is None else np.maximum(0., np.asarray(t, float))


def incline(theta_deg=30, mu=0., g=9.81, length_m=2., *, t=None, fps=240):
    angle = radians(theta_deg)
    a = g*(sin(angle)-mu*cos(angle))
    end = sqrt(2*length_m/a) if a > 0 else float("inf")
    t = _times(t, end if a > 0 else 1, fps)
    return dict(t=t, a=a, acceleration=a, t_end=end, s=np.minimum(length_m, .5*max(0., a)*t**2))


def projectile(v0=6., angle_deg=45., g=9.81, h0=0., *, t=None, fps=240):
    vx, vy = v0*cos(radians(angle_deg)), v0*sin(radians(angle_deg))
    end = (vy+sqrt(vy**2+2*g*h0))/g
    t = _times(t, end, fps)
    u = np.minimum(t, end)
    return dict(t=t, vx=vx, vy=vy, t_end=end, apex=h0+max(vy, 0)**2/(2*g),
                range=vx*end, x=vx*u, y=np.maximum(0., h0+vy*u-.5*g*u**2))


def pendulum(length_m=1., theta0_deg=10., g=9.81, *, t=None, duration_s=10., fps=240, dt=.001):
    if dt <= 0 or not 0 < abs(theta0_deg) < 180:
        raise ValueError("Need positive step and oscillating pendulum")

    def accel(q):
        return -g/length_m*sin(q)

    def step(x, v, h):
        a = accel(x)
        v2, a2 = v+h*a/2, accel(x+h*v/2)
        v3, a3 = v+h*a2/2, accel(x+h*v2/2)
        v4, a4 = v+h*a3, accel(x+h*v3)
        return x+h*(v+2*v2+2*v3+v4)/6, v+h*(a+2*a2+2*a3+a4)/6

    times = _times(t, duration_s, fps)
    theta = np.empty_like(times)
    x, v, j = radians(theta0_deg), 0., 0
    crossings = []
    for k in [*np.argsort(times, axis=None), None]:
        while (len(crossings) < 2 if k is None else (j+1)*dt <= times.flat[k]):
            old = x
            x, v = step(x, v, dt)
            if old < 0 <= x:
                crossings.append((j-old/(x-old))*dt)
            j += 1
        if k is not None:
            theta.flat[k] = step(x, v, times.flat[k]-j*dt)[0]
    return dict(t=times, theta=theta, period=crossings[1]-crossings[0])


def elastic_collision_1d(m1=1., m2=1., v1=2., v2=0., x1=.2, x2=1.4, radius=.03,
                         *, t=None, duration_s=3., fps=240):
    contact = (x2-x1-2*radius)/(v1-v2)
    if contact < 0 or v1 <= v2:
        raise ValueError("Expected approaching bodies")
    t = _times(t, duration_s, fps)
    va = ((m1-m2)*v1+2*m2*v2)/(m1+m2)
    vb = ((m2-m1)*v2+2*m1*v1)/(m1+m2)
    after = np.maximum(t-contact, 0.)
    return dict(t=t, t_collision=contact, v1_after=va, v2_after=vb,
                x1=x1+v1*t+(va-v1)*after, x2=x2+v2*t+(vb-v2)*after)


def bounce(h0_m=1.8, e=.75, g=9.81, *, t=None, duration_s=5., fps=240):
    if not 0 <= e <= 1 or h0_m <= 0:
        raise ValueError("Invalid bounce")
    t = _times(t, duration_s, fps)
    drop = sqrt(2*h0_m/g)
    y = np.maximum(0., h0_m-.5*g*t**2)
    start, rise = drop, e*drop
    while start < t.max() and rise > 1e-8:
        u = np.clip(t-start, 0., 2*rise)
        y += g*u*(rise-.5*u)
        start += 2*rise
        rise *= e
    return dict(t=t, y=y, first_drop_time=drop, rebound_ratio=e**2)


def spring_mass(m=1., k=16., amplitude=.3, *, t=None, duration_s=5., fps=240):
    t = _times(t, duration_s, fps)
    omega = sqrt(k/m)
    return dict(t=t, x=amplitude*np.cos(omega*t), period=2*np.pi/omega)


SOLVERS = {f.__name__: f for f in (incline, projectile, pendulum, elastic_collision_1d, bounce, spring_mass)}


def solve(ref, t):
    return SOLVERS[ref["model"]](**ref["params"], t=t)
