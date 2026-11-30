"""Corner detection and per-corner covariance.

The method of the paper uses detect(..., fallback=False) and the structure tensor M of a window around each detected
corner (structure_tensors, window_half); the covariance shape is M^-1 and its common scale is estimated from the residuals.
refine_parametric (blurred X-corner model fit) and CovModel are kept for earlier experiments and are not used by the
paper's method.
"""
import numpy as np
import cv2


def detect(img, pattern, method="sb", fallback=True):
    """Find the checkerboard corners. Returns (success, (N, 2) corners in row-major order).

    method="sb": SB detector (accuracy flag on; if it fails, once more with it off). fallback=True: if that also fails,
    the classical detector + cornerSubPix is tried. fallback=False: SB only (detected once, the definition of the proposed method).
    """
    if method == "sb":  # try the detector variants in turn (e.g. for strong fisheye distortion)
        base = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, c = cv2.findChessboardCornersSB(img, pattern, flags=base | cv2.CALIB_CB_ACCURACY)
        if not ok:
            ok, c = cv2.findChessboardCornersSB(img, pattern, flags=base)
        if not ok:
            if not fallback:
                return False, None
            return detect(img, pattern, method="classic")
    else:
        ok, c = cv2.findChessboardCorners(img, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
            c = cv2.cornerSubPix(img, c, (5, 5), (-1, -1), crit)
    if not ok:
        return False, None
    return True, c.reshape(-1, 2).astype(float)


def match_order(det, ref):
    """Flip the detection order if it is rotated by 180 deg relative to the ground truth (synthetic experiments)."""
    if np.linalg.norm(det[0] - ref[0]) > np.linalg.norm(det[-1] - ref[0]):
        return det[::-1].copy()
    return det


def estimate_noise(img):
    """Image noise standard deviation from flat regions (Immerkaer mask, edges excluded)."""
    f = img.astype(float)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=float)
    r = cv2.filter2D(f, -1, k)[1:-1, 1:-1]
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0)[1:-1, 1:-1]
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1)[1:-1, 1:-1]
    g = np.hypot(gx, gy)
    flat = g < np.percentile(g, 50)
    return float(np.sqrt(np.pi / 2) * np.mean(np.abs(r[flat])) / 6.0)


def grid_angles(corners, nx, ny):
    """Opening angle [deg] between the two grid directions at every corner (0-90, 90 = orthogonal)."""
    c = corners.reshape(ny, nx, 2)
    gx = np.gradient(c, axis=1)
    gy = np.gradient(c, axis=0)
    cos = np.abs(np.sum(gx * gy, axis=2)) / (np.linalg.norm(gx, axis=2) * np.linalg.norm(gy, axis=2) + 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos, 0, 1)))
    scale = 0.5 * (np.linalg.norm(gx, axis=2) + np.linalg.norm(gy, axis=2))  # square size [px]
    return ang.ravel(), scale.ravel()


def window_half(corners, nx, ny):
    """Window half-width: 0.35 x the median square spacing (distance between neighbouring corners) of the image, limited to 5-12 px."""
    _, cell = grid_angles(corners, nx, ny)
    return int(np.clip(round(0.35 * np.median(cell)), 5, 12))


def structure_tensors(img, corners, half=5):
    """Structure tensor (Gaussian weighted, sigma = half-width / 2, Scharr gradients) of the window around every corner, and the local contrast."""
    f = img.astype(float)
    gx = cv2.Scharr(f, cv2.CV_64F, 1, 0) / 32.0
    gy = cv2.Scharr(f, cv2.CV_64F, 0, 1) / 32.0
    H, W = f.shape
    sig = half / 2.0
    out = np.zeros((len(corners), 2, 2))
    contrast = np.zeros(len(corners))
    for i, (u, v) in enumerate(corners):
        u0, v0 = int(round(u)), int(round(v))
        x0, x1 = max(u0 - half, 0), min(u0 + half + 1, W)
        y0, y1 = max(v0 - half, 0), min(v0 + half + 1, H)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        w = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sig ** 2))
        a = gx[y0:y1, x0:x1]
        b = gy[y0:y1, x0:x1]
        out[i] = [[np.sum(w * a * a), np.sum(w * a * b)], [np.sum(w * a * b), np.sum(w * b * b)]]
        patch = f[y0:y1, x0:x1]
        contrast[i] = np.percentile(patch, 90) - np.percentile(patch, 10)
    return out, contrast


def corner_features(img, corners, nx, ny, half=5):
    M, C = structure_tensors(img, corners, half)
    ang, cell = grid_angles(corners, nx, ny)
    ev = np.linalg.eigvalsh(M)
    sharp = np.sqrt(np.maximum(ev[:, 0], 1e-12)) / np.maximum(C, 1.0)  # gradient in the weak direction, normalised by the contrast
    sigma_n = estimate_noise(img)
    return dict(M=M, contrast=C, angle=ang, cell=cell, sharp=sharp, sigma_n=sigma_n)


def forstner_cov(feat):
    Minv = np.linalg.inv(feat["M"] + 1e-9 * np.eye(2))
    s2 = np.asarray(feat["sigma_n"], float) ** 2
    if s2.ndim:
        s2 = s2[:, None, None]
    return s2 * Minv


def _erf(x):
    from scipy.special import erf

    return erf(x)


def refine_parametric(img, corners, nx, ny, half=None, iters=25, curvature=True):
    """Fit a blurred X-corner model to the window pixels and estimate the corner position and its covariance (earlier experiments).

    Model: I(p) = m + a * erf(d1/(sqrt2 s)) * erf(d2/(sqrt2 s)),
    d_k = n_k . r + c_k (t_k . r)^2 : signed distance to edge k through the corner.
    Edges curved by lens distortion are allowed through the curvature c_k.
    Nine parameters (cx, cy, t1, t2, s, m, a, c1, c2) are solved with LM.
    The covariance is the position block of residual variance * (J^T J)^-1, which reflects blur, opening angle, contrast,
    noise and model mismatch.
    """
    f = img.astype(float)
    H, W = f.shape
    K = len(corners)
    ang, cell = grid_angles(corners, nx, ny)
    if half is None:
        half = int(np.clip(round(0.35 * np.median(cell)), 5, 12))
    oy, ox = np.mgrid[-half : half + 1, -half : half + 1]
    ox, oy = ox.ravel().astype(float), oy.ravel().astype(float)
    n = ox.size
    u0 = np.clip(np.round(corners[:, 0]).astype(int), half, W - half - 1)
    v0 = np.clip(np.round(corners[:, 1]).astype(int), half, H - half - 1)
    X = u0[:, None] + ox[None, :]
    Y = v0[:, None] + oy[None, :]
    P = f[Y.astype(int), X.astype(int)]  # (K, n)
    npar = 9 if curvature else 7

    c = corners.reshape(ny, nx, 2)
    g1 = np.gradient(c, axis=1).reshape(-1, 2)
    g2 = np.gradient(c, axis=0).reshape(-1, 2)
    p = np.zeros((K, 9))
    p[:, 0], p[:, 1] = corners[:, 0], corners[:, 1]
    p[:, 2] = np.arctan2(g1[:, 1], g1[:, 0])
    p[:, 3] = np.arctan2(g2[:, 1], g2[:, 0])
    p[:, 4] = 1.2
    p[:, 5] = P.mean(axis=1)

    def parts(p):
        rx = X - p[:, 0:1]
        ry = Y - p[:, 1:2]
        out = []
        for k, ck in ((2, 7), (3, 8)):
            st, ct = np.sin(p[:, k : k + 1]), np.cos(p[:, k : k + 1])
            tr = ct * rx + st * ry
            nr = -st * rx + ct * ry
            d = nr + p[:, ck : ck + 1] * tr * tr
            out.append((st, ct, tr, nr, d))
        sg = p[:, 4:5]
        E = [_erf(o[4] / (np.sqrt(2) * sg)) for o in out]
        G = [np.sqrt(2 / np.pi) / sg * np.exp(-0.5 * (o[4] / sg) ** 2) for o in out]
        return rx, ry, out, E, G

    def residual(p):
        _, _, _, E, _ = parts(p)
        return P - (p[:, 5:6] + p[:, 6:7] * E[0] * E[1])

    def jacobian(p):
        rx, ry, out, E, G = parts(p)
        a = p[:, 6:7]
        df = [a * G[0] * E[1], a * E[0] * G[1]]
        J = np.zeros((K, n, 9))
        for i, (k, ck) in enumerate(((2, 7), (3, 8))):
            st, ct, tr, nr, d = out[i]
            cc = p[:, ck : ck + 1]
            J[:, :, 0] += df[i] * (st - 2 * cc * tr * ct)
            J[:, :, 1] += df[i] * (-ct - 2 * cc * tr * st)
            J[:, :, k] = df[i] * (-ct * rx - st * ry + 2 * cc * tr * nr)
            J[:, :, ck] = df[i] * tr * tr
            J[:, :, 4] += -df[i] * d / p[:, 4:5]
        J[:, :, 5] = 1.0
        J[:, :, 6] = E[0] * E[1]
        return J[:, :, :npar]

    _, _, _, E, _ = parts(p)
    B = E[0] * E[1]
    p[:, 6] = np.sum((P - p[:, 5:6]) * B, axis=1) / np.maximum(np.sum(B * B, axis=1), 1e-9)
    r = residual(p)
    cost = np.sum(r * r, axis=1)
    lam = np.full(K, 1e-3)
    for _ in range(iters):
        J = jacobian(p)
        JtJ = np.einsum("kni,knj->kij", J, J)
        g = np.einsum("kni,kn->ki", J, r)
        D = np.einsum("kii->ki", JtJ) + 1e-9
        A = JtJ + lam[:, None, None] * (D[:, :, None] * np.eye(npar)[None])
        step = np.linalg.solve(A, g[:, :, None])[:, :, 0]
        q = p.copy()
        q[:, :npar] += step
        q[:, 4] = np.clip(q[:, 4], 0.3, 6.0)
        if curvature:
            q[:, 7:9] = np.clip(q[:, 7:9], -0.05, 0.05)
        nr_ = residual(q)
        ncost = np.sum(nr_ * nr_, axis=1)
        better = ncost < cost
        p = np.where(better[:, None], q, p)
        r = np.where(better[:, None], nr_, r)
        cost = np.where(better, ncost, cost)
        lam = np.where(better, lam * 0.3, lam * 10)
    J = jacobian(p)
    JtJ = np.einsum("kni,knj->kij", J, J)
    s2 = cost / (n - npar)
    cov_full = s2[:, None, None] * np.linalg.inv(JtJ + 1e-12 * np.eye(npar))
    cov = cov_full[:, :2, :2]
    out = p[:, :2].copy()
    moved = np.linalg.norm(out - corners, axis=1)
    open_ang = np.degrees(np.abs(np.arcsin(np.clip(np.sin(p[:, 3] - p[:, 2]), -1, 1))))
    info = dict(blur=p[:, 4], amp=np.abs(p[:, 6]), res_std=np.sqrt(s2), open_angle=open_ang, half=half,
                moved=moved, curv=p[:, 7:9],
                ok=(moved < 2.0) & (p[:, 4] < 5.9) & np.all(np.isfinite(cov), axis=(1, 2)))
    return out, cov, info


class CornerCovModel:
    """Covariance model sigma_n^2 M^-1 multiplied by a feature-dependent correction factor kappa (earlier experiments).

    log kappa = a0 + a1 log(sin angle) + a2 log(sharp) + a3 log(cell)
    a is learned from simulations; before learning kappa = 1 (plain Forstner).
    """

    def __init__(self, coef=None):
        self.coef = np.zeros(4) if coef is None else np.asarray(coef, float)

    def design(self, feat):
        return np.stack(
            [np.ones_like(feat["angle"]), np.log(np.sin(np.radians(np.clip(feat["angle"], 5, 90)))),
             np.log(np.maximum(feat["sharp"], 1e-6)), np.log(np.maximum(feat["cell"], 1.0))], axis=1)

    def kappa(self, feat):
        return np.exp(self.design(feat) @ self.coef)

    def cov(self, feat):
        return forstner_cov(feat) * self.kappa(feat)[:, None, None]
