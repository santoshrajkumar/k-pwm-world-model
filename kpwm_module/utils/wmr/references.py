"""Reference poses (3, N) = x, y, theta for the TurtleBot3: one counterclockwise lap starting
at (0, 0) with heading 0."""
import numpy as np


def ellipse_reference(a, b, dt=0.02, nTraj=2510):
    """Ellipse with x half-width a and y half-height b, centred at (0, b)."""
    T = (nTraj - 1) * dt
    w0 = 2.0 * np.pi / T
    phi = w0 * np.arange(nTraj) * dt
    x, y = a * np.sin(phi), b * (1.0 - np.cos(phi))
    xd, yd = a * w0 * np.cos(phi), b * w0 * np.sin(phi)
    return np.vstack([x, y, np.arctan2(yd, xd)])


def circle_reference(r=0.45, dt=0.02, nTraj=2510):
    return ellipse_reference(r, r, dt, nTraj)


def flower_reference(k=3, R1=0.40, R2=0.09, dt=0.02, nTraj=2510):
    """k-lobe flower r = R1 + R2 cos(k phi), heading along the path tangent, moved to start at
    (0, 0) with heading 0."""
    T = (nTraj - 1) * dt
    w0 = 2.0 * np.pi / T
    phi = w0 * np.arange(nTraj) * dt
    r = R1 + R2 * np.cos(k * phi)
    rp = -k * R2 * np.sin(k * phi)
    c, s = np.cos(phi), np.sin(phi)
    x, y = r * c, r * s
    xd, yd = (rp * c - r * s) * w0, (rp * s + r * c) * w0
    heading = np.arctan2(yd, xd)
    h0 = heading[0]
    cr, sr = np.cos(-h0), np.sin(-h0)
    X, Y = x - x[0], y - y[0]
    return np.vstack([cr * X - sr * Y, sr * X + cr * Y, np.angle(np.exp(1j * (heading - h0)))])


def five_lobe_reference(R1=2.0, R2=0.5, v_scale=0.2, dt=0.02, nTraj=2510):
    """Five-lobe r = R1 + R2 cos(5 phi): the twist (v, omega) of the scaled polar curve is
    integrated on SE(2) (exact exponential, one constant twist per step) from (0, 0, 0)."""
    w0 = 2.0 * np.pi / round(1 / dt)
    phi = w0 * np.arange(nTraj - 1) * dt
    r, r1, r2 = R1 + R2 * np.cos(5 * phi), -5 * R2 * np.sin(5 * phi), -25 * R2 * np.cos(5 * phi)
    c, s = np.cos(phi), np.sin(phi)
    xd = v_scale * w0 * (r1 * c - r * s)
    yd = v_scale * w0 * (r1 * s + r * c)
    xdd = v_scale * w0 ** 2 * (r2 * c - 2 * r1 * s - r * c)
    ydd = v_scale * w0 ** 2 * (r2 * s + 2 * r1 * c - r * s)
    v = np.hypot(xd, yd)
    w = (ydd * xd - xdd * yd) / (xd ** 2 + yd ** 2)
    X = np.zeros((3, nTraj))
    for i in range(nTraj - 1):
        x, y, th = X[:, i]
        a, l = w[i] * dt, v[i] * dt
        sa, ca = (np.sin(a) / a, (1 - np.cos(a)) / a) if abs(a) > 1e-12 else (1.0, 0.0)
        dx, dy = l * sa, l * ca
        X[:, i + 1] = [x + np.cos(th) * dx - np.sin(th) * dy, y + np.sin(th) * dx + np.cos(th) * dy,
                       np.angle(np.exp(1j * (th + a)))]
    return X


REFERENCES = {
    "3-lobe": lambda: flower_reference(k=3, R1=0.40, R2=0.09),
    "Circle": lambda: circle_reference(r=0.45),
    "Five-lobe": lambda: five_lobe_reference(),
}
