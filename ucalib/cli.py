"""Command-line calibration.

Examples:
  python -m ucalib.cli --images "shots/*.png" --board 12x9 --square 30 --family BC --out out
  python -m ucalib.cli --images fisheye_shots --board 12x9 --square 30 --family KB --circle 512,512,470 --out out_fe
"""
import argparse

import numpy as np

from .api import calibrate_images
from .nbp import describe, recommend
from .report import save


def main(argv=None):
    ap = argparse.ArgumentParser(description="Camera intrinsic calibration with board bend and per-corner uncertainty")
    ap.add_argument("--images", required=True, help="image folder or glob pattern")
    ap.add_argument("--board", default="12x9", help="inner corners, columns x rows (default 12x9)")
    ap.add_argument("--square", type=float, default=30.0, help="square size [mm] (default 30)")
    ap.add_argument("--family", choices=["BC", "KB"], default="BC", help="BC: pinhole + Brown-Conrady, KB: fisheye Kannala-Brandt")
    ap.add_argument("--circle", default=None, help="valid image circle of a fisheye, cx,cy,r [px]")
    ap.add_argument("--no-board", action="store_true", help="assume a flat board (no bend model)")
    ap.add_argument("--recommend", type=int, default=0, help="number of recommended next views (0 = none)")
    ap.add_argument("--out", default="ucalib_out", help="output folder (result.json, camera.yaml, report.md, figures)")
    a = ap.parse_args(argv)

    nx, ny = (int(v) for v in a.board.lower().split("x"))
    circle = tuple(float(v) for v in a.circle.split(",")) if a.circle else None
    r = calibrate_images(a.images, board=(nx, ny), square_mm=a.square, family=a.family, circle=circle,
                         use_board=not a.no_board, verbose=True)
    prob = r.pop("problem")
    recs = []
    if a.recommend:
        top, _ = recommend(prob, top=a.recommend, circle=circle)
        recs = [dict(text=describe(c, r["image_size"]), score=c["score"], eme_ratio=c["eme_ratio"]) for c in top]
    save(prob, {k: v for k, v in r.items() if k not in ("board_points_mm",)}, a.out, recs)
    K = np.array(r["K"])
    print(f"model {r['model']}, {r['n_images']} images, reprojection RMS {r['reproj_rms_px']:.4f} px")
    print(f"fx {K[0, 0]:.4f}  fy {K[1, 1]:.4f}  cx {K[0, 2]:.4f}  cy {K[1, 2]:.4f}")
    print("D (" + ", ".join(r["D_names"]) + ") = " + ", ".join(f"{v:.6g}" for v in r["D"]))
    print(f"sigma_c {r['s_c']:.3f}, sigma_b {r['s_b_mm']:.4f} mm; results in {a.out}/")
    for w in r["warnings"]:
        print("warning:", w)


if __name__ == "__main__":
    main()
