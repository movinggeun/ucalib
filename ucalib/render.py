"""Rendering of synthetic checkerboard images with known ground truth.

For every pixel, rays are back-projected and intersected with the bent board, and the printed pattern colour at the
intersection is painted. Supersampling smooths the edges; optical blur and sensor noise are added and the image is
quantised to 8 bits. Pixel centres are at integer coordinates, as in OpenCV.
"""
import numpy as np
import cv2


class RayCache:
    """Supersampling rays computed once for rendering many images with the same camera.

    Stratified jitter: each pixel is divided into ss x ss cells and one sample is drawn at a random position in each cell.
    Regular-grid samples quantise the edge position in steps of 1/ss when an edge is parallel to a pixel axis, which gives
    corner biases of up to 0.1 px (seen in the fisheye experiments); jitter turns this error into random noise.
    """

    def __init__(self, cam, th, size, ss=4, seed=12345):
        W, H = size
        self.size, self.ss = size, ss
        rng = np.random.default_rng(seed)
        uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        rays = []
        for iv in range(ss):
            for iu in range(ss):
                ou = (iu + rng.uniform(0, 1, uu.shape)) / ss - 0.5
                ov = (iv + rng.uniform(0, 1, vv.shape)) / ss - 0.5
                uv = np.stack([(uu + ou).ravel(), (vv + ov).ravel()], axis=1)
                rays.append(cam.unproject(th, uv))
        self.rays = np.stack(rays, axis=0)  # (ss*ss, H*W, 3)


def render(cache, R, t, board, b, blur=1.0, noise=2.0, black=35.0, white=215.0, bg=128.0,
           margin=None, rng=None, return_float=False, surf_iter=2, shape=None):
    """shape: (w_fn, in_fn). If given, the board shape is defined by these functions instead of the polynomial coefficients b.
    w_fn(x, y) = out-of-plane height [m] at the physical position (x, y) [m]; in_fn(x, y) = in-plane displacement (dx, dy) [m] there.
    The ground-truth corners follow from the same definition through shape_points().

    surf_iter: number of fixed-point iterations for the intersection of a ray with the bent surface; None = until convergence (at most 60).

    The default 2 reproduces early experiments. Two iterations give a wrong intersection for large bends and oblique rays
    (estimated image RMS 0.002 px at 4 mm and 0.03 px at 10 mm for the pinhole, 0.12 px at 4 mm for the fisheye).
    The synthetic data of the paper use None.
    """
    W, H = cache.size
    sq = board.square
    margin = sq if margin is None else margin
    C = -R.T @ t  # camera centre in board coordinates
    if shape is None:
        bb = np.zeros(board.nb) if b is None else b
        w_fn, in_fn = board.fast_eval_fn(bb)
    else:
        w_fn, in_fn = shape
    lo_x, hi_x = -sq - margin - 0.01, board.nx * sq + margin + 0.01
    lo_y, hi_y = -sq - margin - 0.01, board.ny * sq + margin + 0.01
    acc = np.zeros(H * W)
    for rays in cache.rays:
        d = rays @ R  # ray directions in board coordinates
        dz = d[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s0 = -C[2] / dz
        x0 = C[0] + s0 * d[:, 0]
        y0 = C[1] + s0 * d[:, 1]
        cand = (np.abs(dz) > 1e-9) & (s0 > 0) & (x0 > lo_x) & (x0 < hi_x) & (y0 > lo_y) & (y0 < hi_y)
        idx = np.nonzero(cand)[0]
        val = np.full(H * W, bg)
        if idx.size:
            dd = d[idx]
            s = s0[idx]
            for _ in range(60 if surf_iter is None else surf_iter):
                # intersection with the bent surface: solve z = w(x, y) by fixed-point iteration
                x = C[0] + s * dd[:, 0]
                y = C[1] + s * dd[:, 1]
                s_new = (w_fn(x, y) - C[2]) / dd[:, 2]
                done = surf_iter is None and np.max(np.abs(s_new - s)) < 1e-12
                s = s_new
                if done:
                    break
            x = C[0] + s * dd[:, 0]
            y = C[1] + s * dd[:, 1]
            dx, dy = in_fn(x, y)
            px, py = x - dx, y - dy  # physical position -> printed pattern coordinate (definition of the in-plane displacement)
            inside = (px >= -sq) & (px < board.nx * sq) & (py >= -sq) & (py < board.ny * sq)
            on = (px >= -sq - margin) & (px < board.nx * sq + margin) & (py >= -sq - margin) & (py < board.ny * sq + margin)
            ix = np.floor(px / sq)
            iy = np.floor(py / sq)
            blk = inside & (np.mod(ix + iy, 2) == 0)
            hit = (s > 0) & on
            val[idx] = np.where(hit, np.where(blk, black, white), bg)
        acc += val
    img = (acc / cache.rays.shape[0]).reshape(H, W)
    if blur and blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if return_float:
        return img
    rng = np.random.default_rng() if rng is None else rng
    return add_noise(img, noise, rng)


def add_noise(img_float, noise, rng):
    noisy = img_float + rng.normal(0, noise, img_float.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def gt_corners(cam, th, R, t, board, b):
    P = board.points(b) @ R.T + t
    return cam.project(th, P)


def shape_points(board, shape, n_iter=8):
    """Physical 3-D positions of the printed corners of a board defined by shape (N x 3, board coordinates [m]).

    The renderer paints the printed coordinate p - d(p) at the physical position p, so the physical position of printed corner X
    solves p = X + d(p) (fixed-point iteration). The height is w(p) at that physical position.
    """
    w_fn, in_fn = shape
    X = board.xy
    x, y = X[:, 0].copy(), X[:, 1].copy()
    for _ in range(n_iter):
        dx, dy = in_fn(x, y)
        x, y = X[:, 0] + dx, X[:, 1] + dy
    return np.stack([x, y, w_fn(x, y)], axis=1)


def gt_corners_shape(cam, th, R, t, board, shape):
    return cam.project(th, shape_points(board, shape) @ R.T + t)
