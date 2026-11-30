"""End-to-end tests on synthetic data with known ground truth (run: python -m pytest tests -q).

Uses set 1 of the paper (pinhole, bowl, PV 2 mm, 15 views); the tests take a few minutes. The thresholds are loose bounds for a
working installation, not the values of the paper.
"""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ucalib.api import calibrate_images  # noqa: E402
from ucalib.diagnostics import mapping_error  # noqa: E402
from ucalib.synthetic import CAMERAS, generate_set  # noqa: E402


def board_region(s):
    """valid_fn of the board-region mapping error: union of the board regions of all images (as in the paper)."""
    W, H = s["size"]
    m = np.zeros((H, W), np.uint8)
    for gt in s["corners_gt"]:
        cv2.fillConvexPoly(m, cv2.convexHull(gt.astype(np.float32)).astype(np.int32), 1)
    return lambda uv: m[np.clip(uv[:, 1].round().astype(int), 0, H - 1), np.clip(uv[:, 0].round().astype(int), 0, W - 1)] > 0


@pytest.fixture(scope="module")
def bowl_set():
    return generate_set("pinhole", "bowl", pv_mm=2.0, k=0)   # set 1 of the paper, 15 views


def test_generator_is_deterministic():
    a = generate_set("pinhole", "flat", pv_mm=2.0, k=1, n_images=2)
    b = generate_set("pinhole", "flat", pv_mm=2.0, k=1, n_images=2)
    assert all(np.array_equal(x, y) for x, y in zip(a["images"], b["images"]))
    assert np.allclose(a["corners_gt"][0], b["corners_gt"][0])


def test_bent_board_pinhole(bowl_set):
    s = bowl_set
    r = calibrate_images(s["images"], board=(12, 9), square_mm=30, family="BC")
    prob = r["problem"]
    C = CAMERAS["pinhole"]
    e = mapping_error(prob.cam, prob.th, C["cam"], C["th"], C["size"], valid_fn=board_region(s))["rms"]
    assert e < 0.3, f"board-region mapping error {e:.3f} px"
    assert abs(prob.th[0] - C["th"][0]) < 2.0
    # the estimated bend has the magnitude of the true bend (PV 2 mm)
    z = np.array(r["board_points_mm"])[:, 2]
    A = np.c_[np.ones(len(z)), np.array(r["board_points_mm"])[:, :2]]
    zr = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
    assert 1.5 < np.ptp(zr) < 2.5, f"estimated PV {np.ptp(zr):.2f} mm"


def test_flat_board_assumption_is_worse(bowl_set):
    s = bowl_set
    C = CAMERAS["pinhole"]
    errs = {}
    for use_board in (True, False):
        r = calibrate_images(s["images"], board=(12, 9), square_mm=30, family="BC", use_board=use_board)
        p = r["problem"]
        errs[use_board] = mapping_error(p.cam, p.th, C["cam"], C["th"], C["size"], valid_fn=board_region(s))["rms"]
    assert errs[True] < errs[False]
