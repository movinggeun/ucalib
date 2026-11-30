"""Synthetic checkerboard image sets with known ground truth (the synthetic experiments of the paper).

The generator reproduces the paper's sets: a 12 x 9 corner board with 30 mm squares, a pinhole camera
(Brown-Conrady) or a fisheye camera (Kannala-Brandt), seven smooth bend shapes plus a flat board, bend magnitudes
given as peak-to-valley height (PV) about the best-fit plane, and the seeds used in the paper (set index k = 0..9).

    from ucalib.synthetic import generate_set
    s = generate_set("pinhole", "bowl", pv_mm=2.0, k=0)
    s["images"]        # list of uint8 images (15)
    s["corners_gt"]    # ground-truth corner positions per image [px]
    s["theta_gt"]      # ground-truth intrinsics (fx, fy, cx, cy, distortion...)

Rendering (ucalib.render): 16 stratified-jitter rays per pixel are back-projected with the ground-truth camera and
intersected with the bent board; the pattern colours are averaged, Gaussian blur and Gaussian noise drawn per image are
added and the image is quantised to 8 bits. Lens distortion enters through the back-projection of every sample.
"""
import numpy as np

from .board import Board
from .cameras import KannalaBrandt, Pinhole
from .corners import detect
from .render import RayCache, add_noise, render, shape_points
from .synth import sample_poses

BOARD = Board(12, 9, 0.03)
CAMERAS = {
    "pinhole": dict(family="BC", cam=Pinhole(("k1", "k2", "p1", "p2", "k3")), size=(1280, 960),
                    th=np.array([800.0, 802.0, 643.0, 476.0, -0.25, 0.08, 5e-4, -3e-4, -0.01]), circle=None, dist_scale=1.0),
    "fisheye": dict(family="KB", cam=KannalaBrandt(("k1", "k2", "k3", "k4")), size=(1024, 1024),
                    th=np.array([300.0, 301.0, 515.0, 508.0, 0.03, -0.01, 0.003, -0.0008]), circle=(512.0, 512.0, 470.0),
                    dist_scale=0.45),
}
# image quality: blur sigma range [px], noise sigma range [grey levels]; pose style
QUALITY = {"default": (0.8, 1.6, 1.5, 3.0, "diverse"),
           "lowq": (2.0, 3.0, 4.0, 8.0, "diverse"),       # stronger blur and noise (Table II)
           "fronto": (0.8, 1.6, 1.5, 3.0, "fronto")}      # near-frontal views only (Table II)
SHAPES = ["flat", "bowl", "cylinder", "saddle", "twist", "s_curve", "mix", "print"]
PV_REF = 2.0                    # print error is scaled with PV: at PV 2 mm aspect 0.1 %, shear 0.05 %
ASPECT, SHEAR = 1e-3, 5e-4

_X, _Y = BOARD.xy[:, 0], BOARD.xy[:, 1]
_CX, _CY = BOARD.center


def _plane_resid(w):
    A = np.c_[np.ones(len(w)), _X, _Y]
    return w - A @ np.linalg.lstsq(A, w, rcond=None)[0]


def _scaled_pv(f, pv_mm):
    r = _plane_resid(f(_X, _Y))
    k = pv_mm * 1e-3 / (r.max() - r.min())
    return lambda x, y: k * f(x, y)


def _detrended(f):
    """f minus its best-fit plane over the corner grid (a global tilt is a pose, not a bend)."""
    A = np.c_[np.ones(len(_X)), _X, _Y]
    c = np.linalg.lstsq(A, f(_X, _Y), rcond=None)[0]
    return lambda x, y: f(x, y) - (c[0] + c[1] * x + c[2] * y)


def _zero_w(x, y):
    return np.zeros_like(np.asarray(x, float))


def _zero_in(x, y):
    z = np.zeros_like(np.asarray(x, float))
    return z, z


def _print_in(x, y, k=1.0):
    """Print scale error: x +0.05 %, y -0.05 % (aspect 0.1 %), shear 0.05 %; k scales with PV / 2 mm."""
    dx, dy = x - _CX, y - _CY
    return k * (0.5 * ASPECT * dx + SHEAR * dy), k * (-0.5 * ASPECT * dy)


def _inext_in(w_fn, extra_in):
    """In-plane displacement of an inextensible sheet bent to the height field w_fn, plus extra_in (print error)."""
    b = BOARD.coeffs_from_shape(w_fn=w_fn)
    bend_in = BOARD.fast_inplane_fn(b)

    def inp(x, y):
        ux, uy = bend_in(x, y)
        ex, ey = extra_in(x, y)
        return ux + ex, uy + ey

    return inp


_CACHE = {}


def board_shape(name, pv_mm):
    """(w_fn, in_fn) of a synthetic board: w_fn(x, y) = height [m] at the physical position (x, y) [m],
    in_fn(x, y) = in-plane displacement (dx, dy) [m] (bend-induced shift of an inextensible sheet + print error)."""
    key = (name, float(pv_mm))
    if key in _CACHE:
        return _CACHE[key]
    k_print = pv_mm / PV_REF
    pin = lambda x, y: _print_in(x, y, k_print)  # noqa: E731
    w, inp = _zero_w, _zero_in
    if name == "bowl":
        w = _scaled_pv(lambda x, y: (x - _CX) ** 2 + (y - _CY) ** 2, pv_mm)
    elif name == "cylinder":
        w = _scaled_pv(lambda x, y: (x - _CX) ** 2 + 0 * y, pv_mm)
    elif name == "saddle":
        w = _scaled_pv(lambda x, y: (x - _CX) ** 2 - (y - _CY) ** 2, pv_mm)
    elif name == "twist":
        w = _scaled_pv(lambda x, y: (x - _CX) * (y - _CY), pv_mm)
    elif name == "s_curve":
        w = _scaled_pv(_detrended(lambda x, y: (x - _CX) ** 3 + 0 * y), pv_mm)
    elif name == "mix":
        rng = np.random.default_rng(77)
        bm = np.zeros(BOARD.nb)
        bm[: BOARD.n_out] = rng.normal(0, 1, BOARD.n_out) * np.r_[np.ones(3), 0.6 * np.ones(4), 0.35 * np.ones(5)]
        w_mix, _ = BOARD.fast_eval_fn(bm)
        w, inp = _scaled_pv(w_mix, pv_mm), pin
    elif name == "print":
        inp = pin
    elif name != "flat":
        raise ValueError(f"unknown shape {name!r}; choose from {SHAPES}")
    if w is not _zero_w:
        inp = _inext_in(w, inp)
    _CACHE[key] = (w, inp)
    return _CACHE[key]


_RAYS = {}


def generate_set(camera="pinhole", shape="bowl", pv_mm=2.0, k=0, quality="default", n_images=15, n_candidates=40):
    """One synthetic set of the paper: the first n_images views (out of n_candidates random poses) in which the SB
    detector finds the board. Returns images (uint8), ground-truth corners, poses, intrinsics and the render settings."""
    C = CAMERAS[camera]
    cam, th, size, circle = C["cam"], C["th"], C["size"], C["circle"]
    b0, b1, s0, s1, style = QUALITY[quality]
    if camera not in _RAYS:
        _RAYS[camera] = RayCache(cam, th, size, ss=4)
    rng = np.random.default_rng(9000 + k)
    cand = sample_poses(style, n_candidates, rng, cam, th, size, BOARD, None, dist_scale=C["dist_scale"], circle=circle)
    r2 = np.random.default_rng(9100 + k)
    blur, sig = r2.uniform(b0, b1, n_candidates), r2.uniform(s0, s1, n_candidates)
    shp = board_shape(shape, pv_mm)
    P = shape_points(BOARD, shp)
    out = dict(images=[], corners_gt=[], poses_gt=[], index=[], blur=[], noise=[])
    for i, (R, t) in enumerate(cand):
        if len(out["images"]) >= n_images:
            break
        img_f = render(_RAYS[camera], R, t, BOARD, None, blur=blur[i], return_float=True, surf_iter=None, shape=shp)
        img_f = np.round(img_f * 256.0) / 256.0
        img = add_noise(img_f, sig[i], np.random.default_rng((9200 + k) * 1000 + i))
        ok, _ = detect(img, (BOARD.nx, BOARD.ny), fallback=False)
        if not ok:
            continue
        out["images"].append(img)
        out["corners_gt"].append(cam.project(th, P @ R.T + t))
        out["poses_gt"].append((R, t))
        out["index"].append(i)
        out["blur"].append(float(blur[i]))
        out["noise"].append(float(sig[i]))
    out.update(camera=camera, family=C["family"], size=size, theta_gt=th.copy(), circle=circle, shape=shape, pv_mm=pv_mm,
               k=k, quality=quality, board=(BOARD.nx, BOARD.ny, BOARD.square), points_gt=P)
    return out
