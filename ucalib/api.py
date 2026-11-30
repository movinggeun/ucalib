"""High-level Python API: calibrate a camera from checkerboard images with the method of the paper.

    import ucalib
    result = ucalib.calibrate_images("shots/*.png", board=(12, 9), square_mm=30, family="BC")
    print(result["K"], result["D"])
    print(result["warnings"])

The method: corners are detected once with OpenCV findChessboardCornersSB; each corner gets the covariance shape
M^-1 of the structure tensor of a window around it; one bundle adjustment estimates the intrinsics, the board poses and
the board bend (12 polynomial bend modes + 2 print-scale modes, with the bend-induced in-plane shift of an inextensible
sheet) with Huber weights (k = 1); the corner scale sigma_c and the bend prior width sigma_b are re-estimated from the
residuals and the bend coefficients; all distortion coefficients of the chosen family are estimated.
"""
import glob
import os

import cv2
import numpy as np

from .board import Board
from .pipeline import calibrate, observe
from .report import opencv_export

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_images(pattern):
    """A folder, a glob pattern or a list of paths -> sorted list of image paths."""
    if isinstance(pattern, (list, tuple)):
        return list(pattern)
    pattern = os.path.expanduser(str(pattern))
    if os.path.isdir(pattern):
        return sorted(os.path.join(pattern, f) for f in os.listdir(pattern) if f.lower().endswith(IMAGE_EXT))
    return sorted(glob.glob(pattern))


def detect_corners(images, board, names=None, verbose=False):
    """Detect corners once per image and compute the per-corner covariance shape. Returns (observations, image size, used names).
    images: list of paths or of grayscale arrays."""
    obs, size, used = [], None, []
    for i, im in enumerate(images):
        name = names[i] if names is not None else (os.path.basename(im) if isinstance(im, str) else f"image_{i:03d}")
        img = cv2.imread(im, cv2.IMREAD_GRAYSCALE) if isinstance(im, str) else np.asarray(im)
        if img is None:
            if verbose:
                print(f"unreadable: {name}")
            continue
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if size is None:
            size = (img.shape[1], img.shape[0])
        elif (img.shape[1], img.shape[0]) != size:
            if verbose:
                print(f"skipped (different image size): {name}")
            continue
        o = observe(img, board, name=name, refine=False, corner_cov="tensor")
        if verbose:
            print(f"{'detected ' if o is not None else 'not found'}: {name}")
        if o is not None:
            obs.append(o)
            used.append(name)
    return obs, size, used


def calibrate_images(images, board=(12, 9), square_mm=30.0, family="BC", circle=None, use_board=True, verbose=False):
    """Calibrate from checkerboard images.

    images   : folder, glob pattern, list of paths or list of grayscale arrays
    board    : number of inner corners (columns, rows)
    square_mm: square size [mm]
    family   : "BC" (pinhole + Brown-Conrady k1, k2, p1, p2, k3) or "KB" (fisheye Kannala-Brandt k1..k4)
    circle   : (cx, cy, r) [px] valid image circle of a fisheye (optional)
    use_board: estimate the board bend (True, the proposed method) or assume a flat board (False)

    Returns a dict with K, D (OpenCV order), the intrinsics and their standard deviations, the estimated board bend,
    sigma_c, sigma_b, the per-image reprojection RMS, the warnings, and the internal problem object under "problem".
    """
    if isinstance(images, (str, os.PathLike)):
        images = list_images(images)
    bd = Board(int(board[0]), int(board[1]), float(square_mm) * 1e-3)
    obs, size, used = detect_corners(images, bd, verbose=verbose)
    if len(obs) < 4:
        raise ValueError(f"the board was found in {len(obs)} image(s); at least 4 are needed")
    valid_fn = None
    if circle is not None:
        cx, cy, r = (float(v) for v in circle)
        valid_fn = lambda uv: np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) < r  # noqa: E731
    res, prob = calibrate(obs, bd, size, family, use_board=use_board, valid_fn=valid_fn)
    ex = opencv_export(prob)
    out = dict(res)
    out.update(K=ex["K"], D=ex["D"], D_names=ex["D_names"], opencv_api=ex["api"], image_size=size, images_used=used,
               board_points_mm=(bd.points(prob.b) * 1e3).tolist() if prob.nb else None, problem=prob)
    return out
