"""Image-fixed lens residual field (the part of the lens that the lens model does not represent). Not used by the paper's method.

The residual field is a polynomial vector field in image coordinates. The directions that overlap with the field produced by the
parameters of the current camera model and with the field produced by a rotation of the whole camera (absorbed by rotating all poses)
are removed, so that the residual field cannot take over the part of the parametric model. Each basis field has an RMS of 1 px over the image.
"""
import numpy as np


def _monomials(un, vn, deg):
    cols = []
    for d in range(deg + 1):
        for a in range(d + 1):
            cols.append(un ** a * vn ** (d - a))
    return np.stack(cols, axis=1)


class LensField:
    def __init__(self, cam, th, size, deg=4, grid=(41, 31), valid_fn=None):
        self.W, self.H = size
        self.deg = deg
        self.s = max(self.W, self.H) / 2.0
        self.c = np.array([self.W / 2.0, self.H / 2.0])
        uu, vv = np.meshgrid(np.linspace(0, self.W, grid[0]), np.linspace(0, self.H, grid[1]))
        uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
        if valid_fn is not None:
            uv = uv[valid_fn(uv)]
        rays = cam.unproject(th, uv)
        ok = rays[:, 2] > 0.05  # rays inside the field of view only
        uv, rays = uv[ok], rays[ok]
        self.grid_uv = uv
        G = [cam.jac_theta(th, rays).reshape(-1, cam.n)]
        Jp = cam.jac_point(th, rays)
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1.0
            G.append(np.einsum("nij,nj->ni", Jp, np.cross(e[None, :], rays)).reshape(-1, 1))
        G = np.hstack(G)
        B = self._raw(uv)  # (2n, 2m)
        C = G.T @ B
        _, sv, Vt = np.linalg.svd(C)
        r = int(np.sum(sv > sv[0] * 1e-10))
        Nn = Vt[r:].T
        rms = np.sqrt(np.mean((B @ Nn) ** 2, axis=0) * 2)  # RMS of the vector magnitude
        self.N = Nn / rms
        self.nz = self.N.shape[1]
        self.gauge_rank = r

    def _raw(self, uv):
        un = (uv[:, 0] - self.c[0]) / self.s
        vn = (uv[:, 1] - self.c[1]) / self.s
        M = _monomials(un, vn, self.deg)
        n, m = M.shape
        B = np.zeros((2 * n, 2 * m))
        B[0::2, :m] = M
        B[1::2, m:] = M
        return B

    def basis(self, uv):
        """(n, 2, nz): residual-field basis values [px] at each pixel position."""
        return (self._raw(uv) @ self.N).reshape(uv.shape[0], 2, self.nz)

    def field(self, uv, z):
        return self.basis(uv) @ z
