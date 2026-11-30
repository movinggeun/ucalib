"""Camera models: projection, back-projection, numerical Jacobians.

A new model only needs project(th, P) and unproject(th, uv); the rest (Jacobians, gauge removal of the lens residual field,
estimator) works unchanged.
The parameter vector is always [fx, fy, cx, cy, distortion coefficients...].
"""
import numpy as np

BASE = ["fx", "fy", "cx", "cy"]


class CameraModel:
    name = "base"
    family = "base"
    ALL = []

    def __init__(self, dist_names):
        bad = [d for d in dist_names if d not in self.ALL]
        if bad:
            raise ValueError(f"{self.name}: unknown distortion coefficient {bad}")
        self.dist_names = [d for d in self.ALL if d in dist_names]  # fixed order
        self.param_names = BASE + self.dist_names

    @property
    def n(self):
        return len(self.param_names)

    def label(self):
        return f"{self.family}[{','.join(self.dist_names) or '-'}]"

    def dist_dict(self, th):
        d = {k: 0.0 for k in self.ALL}
        for i, nm in enumerate(self.dist_names):
            d[nm] = th[4 + i]
        return d

    def convert(self, th, other):
        """Convert to the parameters of a model of the same family with another set of distortion coefficients (missing ones are 0)."""
        d = self.dist_dict(th)
        return np.array(list(th[:4]) + [d[nm] for nm in other.dist_names], dtype=float)

    # ---- implemented by subclasses
    def project(self, th, P):
        raise NotImplementedError

    def unproject(self, th, uv):
        raise NotImplementedError

    # ---- common: numerical Jacobian (central differences)
    def _step(self, th, j):
        return 1e-6 * max(1.0, abs(th[j]))

    def jac_theta(self, th, P):
        out = np.empty((P.shape[0], 2, self.n))
        for j in range(self.n):
            h = self._step(th, j)
            tp, tm = th.copy(), th.copy()
            tp[j] += h
            tm[j] -= h
            out[:, :, j] = (self.project(tp, P) - self.project(tm, P)) / (2 * h)
        return out

    def jac_point(self, th, P):
        out = np.empty((P.shape[0], 2, 3))
        h = 1e-6 * np.maximum(np.linalg.norm(P, axis=1), 1e-3)
        for j in range(3):
            dP = np.zeros_like(P)
            dP[:, j] = h
            out[:, :, j] = (self.project(th, P + dP) - self.project(th, P - dP)) / (2 * h[:, None])
        return out


class Pinhole(CameraModel):
    """Pinhole + Brown-Conrady distortion (OpenCV convention: k1, k2, p1, p2, k3)."""

    name = "pinhole"
    family = "BC"
    ALL = ["k1", "k2", "p1", "p2", "k3"]

    def __init__(self, dist_names=("k1", "k2")):
        super().__init__(dist_names)

    def _distort(self, d, x, y):
        r2 = x * x + y * y
        rad = 1 + d["k1"] * r2 + d["k2"] * r2 * r2 + d["k3"] * r2 ** 3
        xd = x * rad + 2 * d["p1"] * x * y + d["p2"] * (r2 + 2 * x * x)
        yd = y * rad + d["p1"] * (r2 + 2 * y * y) + 2 * d["p2"] * x * y
        return xd, yd

    def project(self, th, P):
        x = P[:, 0] / P[:, 2]
        y = P[:, 1] / P[:, 2]
        xd, yd = self._distort(self.dist_dict(th), x, y)
        return np.stack([th[0] * xd + th[2], th[1] * yd + th[3]], axis=1)

    def unproject(self, th, uv, iters=30):
        d = self.dist_dict(th)
        xd = (uv[:, 0] - th[2]) / th[0]
        yd = (uv[:, 1] - th[3]) / th[1]
        x, y = xd.copy(), yd.copy()
        for _ in range(iters):  # Newton's method with the analytic 2x2 Jacobian
            r2 = x * x + y * y
            rad = 1 + d["k1"] * r2 + d["k2"] * r2 * r2 + d["k3"] * r2 ** 3
            g = d["k1"] + 2 * d["k2"] * r2 + 3 * d["k3"] * r2 * r2
            fx_, fy_ = self._distort(d, x, y)
            ex, ey = fx_ - xd, fy_ - yd
            a11 = rad + 2 * x * x * g + 2 * d["p1"] * y + 6 * d["p2"] * x
            a12 = 2 * x * y * g + 2 * d["p1"] * x + 2 * d["p2"] * y
            a22 = rad + 2 * y * y * g + 6 * d["p1"] * y + 2 * d["p2"] * x
            det = a11 * a22 - a12 * a12
            dx = (a22 * ex - a12 * ey) / det
            dy = (-a12 * ex + a11 * ey) / det
            x -= dx
            y -= dy
            if np.max(np.abs(dx)) < 1e-15 and np.max(np.abs(dy)) < 1e-15:
                break
        rays = np.stack([x, y, np.ones_like(x)], axis=1)
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def opencv_dist(self, th):
        d = self.dist_dict(th)
        return np.array([d["k1"], d["k2"], d["p1"], d["p2"], d["k3"]])


class KannalaBrandt(CameraModel):
    """Kannala-Brandt fisheye model (OpenCV fisheye convention: theta_d = theta(1 + k1 theta^2 + ...))."""

    name = "kb"
    family = "KB"
    ALL = ["k1", "k2", "k3", "k4"]

    def __init__(self, dist_names=("k1", "k2", "k3", "k4")):
        super().__init__(dist_names)

    def _td(self, d, t):
        t2 = t * t
        return t * (1 + d["k1"] * t2 + d["k2"] * t2 ** 2 + d["k3"] * t2 ** 3 + d["k4"] * t2 ** 4)

    def project(self, th, P):
        d = self.dist_dict(th)
        r = np.hypot(P[:, 0], P[:, 1])
        t = np.arctan2(r, P[:, 2])
        td = self._td(d, t)
        safe = r > 1e-12
        s = np.where(safe, td / np.where(safe, r, 1.0), 1.0 / P[:, 2])
        return np.stack([th[0] * P[:, 0] * s + th[2], th[1] * P[:, 1] * s + th[3]], axis=1)

    def unproject(self, th, uv, iters=30):
        d = self.dist_dict(th)
        xd = (uv[:, 0] - th[2]) / th[0]
        yd = (uv[:, 1] - th[3]) / th[1]
        td = np.hypot(xd, yd)
        t = td.copy()
        for _ in range(iters):
            t2 = t * t
            f = self._td(d, t) - td
            df = 1 + 3 * d["k1"] * t2 + 5 * d["k2"] * t2 ** 2 + 7 * d["k3"] * t2 ** 3 + 9 * d["k4"] * t2 ** 4
            step = f / df
            t -= step
            if np.max(np.abs(step)) < 1e-15:
                break
        safe = td > 1e-12
        ux = np.where(safe, xd / np.where(safe, td, 1.0), 0.0)
        uy = np.where(safe, yd / np.where(safe, td, 1.0), 0.0)
        return np.stack([np.sin(t) * ux, np.sin(t) * uy, np.cos(t)], axis=1)


# Model ladders (simple -> complex); coefficients are added in turn within each family (used by model_selection="ladder").
LADDERS = {
    "BC": [("k1",), ("k1", "k2"), ("k1", "k2", "p1", "p2"), ("k1", "k2", "p1", "p2", "k3")],
    "KB": [("k1",), ("k1", "k2"), ("k1", "k2", "k3"), ("k1", "k2", "k3", "k4")],
}


class ResidualCamera(CameraModel):
    """Ground-truth lens for simulation: the projection of a base model (e.g. BC, 5 coefficients) plus an image-space residual field F(uv) [px].

    Mimics a lens with a part that the parametric family cannot represent. Back-projection: fixed-point iteration uv_k+1 = uv - F(uv_k) (converges for a small smooth field)
    followed by the back-projection of the base model. Used only for rendering and for ground-truth comparison (mapping_error), not by the estimator.
    """

    def __init__(self, base, field_fn):
        self.base, self.field_fn = base, field_fn
        self.name, self.family, self.ALL = base.name, base.family, base.ALL
        self.dist_names, self.param_names = list(base.dist_names), list(base.param_names)

    def project(self, th, P):
        uv = self.base.project(th, P)
        return uv + self.field_fn(uv)

    def unproject(self, th, uv, iters=50):
        u = np.asarray(uv, float).copy()
        for _ in range(iters):
            u_new = uv - self.field_fn(u)
            if np.max(np.abs(u_new - u)) < 1e-12:
                u = u_new
                break
            u = u_new
        return self.base.unproject(th, u)


def make_camera(family, dist_names):
    if family == "BC":
        return Pinhole(dist_names)
    if family == "KB":
        return KannalaBrandt(dist_names)
    raise ValueError(family)


# ---------------------------------------------------------------- rotation tools
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rodrigues(rv):
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3) + skew(rv)
    K = skew(rv / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_rot(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th
