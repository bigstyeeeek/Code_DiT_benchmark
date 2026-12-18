"""SI ground truth. Time is relative to release. Positive y is up for projectiles."""
from math import sin, radians
import numpy as np
from scipy.signal import find_peaks


def incline(t, theta_deg=30, mu=0., g=9.81, length_m=2.):
    a = g*(np.sin(np.deg2rad(theta_deg))-mu*np.cos(np.deg2rad(theta_deg)))
    return np.minimum(length_m, .5*a*np.maximum(t, 0)**2)


def pendulum(t, length_m=1., amplitude_deg=20, g=9.81, dt=1/1024):
    """Return angles in radians. Integrate residual fractional steps independently."""
    def step(x, v, h):
        def accel(q):
            return -g/length_m*sin(q)
        a = accel(x)
        v2, a2 = v+h*a/2, accel(x+h*v/2)
        v3, a3 = v+h*a2/2, accel(x+h*v2/2)
        v4, a4 = v+h*a3, accel(x+h*v3)
        return x+h*(v+2*v2+2*v3+v4)/6, v+h*(a+2*a2+2*a3+a4)/6

    times = np.maximum(t, 0.)
    x, v, j = radians(amplitude_deg), 0., 0
    out = np.empty_like(times)
    for k in np.argsort(times, axis=None):
        while (j+1)*dt <= times.flat[k]:
            x, v = step(x, v, dt)
            j += 1
        out.flat[k] = step(x, v, times.flat[k]-j*dt)[0]
    return out


def projectile(t, vx_m_s=4., vy_m_s=4.905, g=9.81):
    u = np.clip(t, 0, 2*vy_m_s/g)
    return np.stack([vx_m_s*u, vy_m_s*u-.5*g*u**2], axis=-1)


def collision(t, mass_a_kg=1., mass_b_kg=2., speed_m_s=1., restitution=1.,
              spacing=1.2, cart_length=.2):
    """Centers relative to initial A, including initial separation."""
    contact = (spacing-cart_length)/speed_m_s
    t = np.maximum(t, 0.)
    after = np.maximum(t-contact, 0.)
    vb = (1+restitution)*speed_m_s*mass_a_kg/(mass_a_kg+mass_b_kg)
    va = vb-restitution*speed_m_s
    return np.stack([speed_m_s*np.minimum(t, contact)+va*after, spacing+vb*after], axis=-1)


def free_fall(t, height_m=1.5, g=9.81):
    return np.minimum(height_m, .5*g*np.maximum(t, 0.)**2)


def spring(t, mass_kg=1., k_n_m=16., amplitude_m=.30):
    return amplitude_m*np.cos(np.sqrt(k_n_m/mass_kg)*np.maximum(t, 0.))


SOLVERS = {f.__name__: f for f in (incline, pendulum, projectile, collision, free_fall, spring)}


def solve(ref, t):
    return SOLVERS[ref["type"]](t, **{k: v for k, v in ref.items() if k != "type"})


def fit_acceleration(t, positions):
    return float(2*np.polyfit(t, positions, 2)[0])


def estimate_period(values, fps=16):
    a = np.asarray(values)
    peaks = find_peaks(a, prominence=.1*np.ptp(a))[0]
    if len(peaks) < 2:
        peaks = find_peaks(-a, prominence=.1*np.ptp(a))[0]
    return float(np.mean(np.diff(peaks))/fps) if len(peaks) >= 2 else None


def rel_error(actual, expected):
    return abs(actual-expected)/max(abs(expected), 1e-12)
