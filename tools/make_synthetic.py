"""Write synthetic checkerboard image sets with ground truth (the synthetic data of the paper).

Examples:
  python tools/make_synthetic.py --camera pinhole --shape bowl --pv 2 --sets 0 --out synthetic
  python tools/make_synthetic.py --camera fisheye --shape all --pv 2,10 --sets 0-9 --out synthetic
  python tools/make_synthetic.py --camera pinhole --shape bowl --pv 2 --quality lowq --sets 0 --out synthetic

Each set is written to <out>/<camera>_<shape>_pv<PV>[_<quality>]_set<k>/ with img_XX.png (8-bit) and ground_truth.json
(intrinsics, image size, poses, ground-truth corner positions, board points, blur and noise of every image).
The seeds are those of the paper, so set k is the paper's set number k+1.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ucalib.synthetic import QUALITY, SHAPES, generate_set  # noqa: E402


def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", choices=["pinhole", "fisheye"], default="pinhole")
    ap.add_argument("--shape", default="bowl", help="flat, bowl, cylinder, saddle, twist, s_curve, mix, print or all")
    ap.add_argument("--pv", default="2", help="bend magnitude PV [mm], comma separated (e.g. 2,10)")
    ap.add_argument("--sets", default="0", help="set indices, e.g. 0 or 0-9")
    ap.add_argument("--quality", choices=list(QUALITY), default="default")
    ap.add_argument("--images", type=int, default=15, help="images per set")
    ap.add_argument("--out", default="synthetic")
    a = ap.parse_args()
    shapes = SHAPES if a.shape == "all" else a.shape.split(",")
    for shape in shapes:
        for pv in (float(v) for v in a.pv.split(",")):
            for k in parse_range(a.sets):
                s = generate_set(a.camera, shape, pv, k, quality=a.quality, n_images=a.images)
                tag = f"{a.camera}_{shape}_pv{pv:g}" + ("" if a.quality == "default" else f"_{a.quality}") + f"_set{k}"
                d = os.path.join(a.out, tag)
                os.makedirs(d, exist_ok=True)
                for j, img in enumerate(s["images"]):
                    cv2.imwrite(os.path.join(d, f"img_{j:02d}.png"), img)
                gt = dict(camera=a.camera, family=s["family"], image_size=list(s["size"]), theta=s["theta_gt"].tolist(),
                          theta_names=["fx", "fy", "cx", "cy"] + (["k1", "k2", "p1", "p2", "k3"] if s["family"] == "BC" else ["k1", "k2", "k3", "k4"]),
                          circle=s["circle"], shape=shape, pv_mm=pv, set=k, quality=a.quality,
                          board=dict(inner_corners=list(s["board"][:2]), square_mm=s["board"][2] * 1e3),
                          board_points_m=s["points_gt"].tolist(),
                          views=[dict(file=f"img_{j:02d}.png", R=np.asarray(R).tolist(), t=np.asarray(t).tolist(),
                                      corners_px=c.tolist(), blur_px=b, noise_grey=n)
                                 for j, ((R, t), c, b, n) in enumerate(zip(s["poses_gt"], s["corners_gt"], s["blur"], s["noise"]))])
                with open(os.path.join(d, "ground_truth.json"), "w") as f:
                    json.dump(gt, f, indent=1)
                print(f"{d}: {len(s['images'])} images")


if __name__ == "__main__":
    main()
