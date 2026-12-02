# ucalib

Camera intrinsic calibration from checkerboard images that models the **board bend** and the **per-corner detection
uncertainty** together. Pinhole (Brown-Conrady) and fisheye (Kannala-Brandt) cameras.

This repository accompanies the paper *Camera Intrinsic Calibration with Joint Modeling of Board Bend and Corner
Uncertainty* (submitted to IEEE Transactions on Instrumentation and Measurement, Under review).

## What it does

1. Corners are detected **once** per image with OpenCV `findChessboardCornersSB`; the detected positions are used as they are.
2. Each corner gets a 2 x 2 covariance shape `M^-1`, the inverse structure tensor of a window around it
   (Scharr gradients, Gaussian weight, half-width 0.35 x the median square spacing, 5-12 px).
3. One bundle adjustment estimates the intrinsics, the board pose of every image and the board bend:
   * 12 polynomial bend modes (degree 2-4, orthogonal to the pose) and 2 print-scale modes (aspect, shear);
   * the in-plane shift that bending causes on an inextensible sheet is computed from the same coefficients (no new unknowns);
   * Huber weights (k = 1) on the covariance-weighted residuals;
   * a zero-mean Gaussian prior on the 14 bend coefficients.
4. After each convergence the corner scale `sigma_c` is re-set from the reprojection residuals and the prior width
   `sigma_b` from the estimated bend coefficients; neither is entered by the user.
5. All distortion coefficients of the chosen family are estimated (BC: k1, k2, p1, p2, k3; KB: k1..k4).
6. Warnings: a bend or print-scale coefficient with VIF > 10 (data-only information matrix), more than half of the views
   frontal (tilt < 5 deg), or an expected mapping error over the whole image above twice that over the board region.

## Install

```bash
pip install -e .            # numpy, scipy, opencv-python, matplotlib
pip install -e ".[gui]"     # + flask, for the browser GUI
```

## Use

**Command line**

```bash
python -m ucalib.cli --images "examples/pinhole_bowl_pv2_set0/*.png" --board 12x9 --square 30 --family BC --out out_pinhole
python -m ucalib.cli --images examples/fisheye_bowl_pv2_set0 --board 12x9 --square 30 --family KB --circle 512,512,470 --out out_fisheye
```

The output folder contains `result.json` (all estimates, standard deviations, warnings, parameter covariance),
`camera.yaml` (OpenCV FileStorage: `camera_matrix`, `distortion_coefficients`), `report.md` and figures.

**Python**

```python
import ucalib
r = ucalib.calibrate_images("examples/pinhole_bowl_pv2_set0", board=(12, 9), square_mm=30, family="BC")
print(r["K"], r["D"], r["warnings"])
```

**GUI (runs locally in the browser)**

```bash
python -m ucalib.gui              # starts a local server at http://127.0.0.1:8765 and opens it in the browser
python -m ucalib.gui --port 9000 --no-browser
```

`python -m ucalib.gui` starts a local web server (Flask, bound to 127.0.0.1) and opens the page
`ucalib/gui/static/index.html` in the default browser; the page calls the server, which runs the same Python
calibration as the command line. Nothing is sent outside the computer. The page offers an image-folder mode and a
live-camera mode (capture, pose guide for the next view); see [ucalib/gui/README.md](ucalib/gui/README.md).
A single executable can be built with PyInstaller (`tools/gui_entry.py`).

| Summary | Images |
| --- | --- |
| ![Summary tab: intrinsics with standard deviations, bend modes, warnings](docs/images/gui_summary.png) | ![Images tab: detected corners, covariance ellipses and residuals](docs/images/gui_images.png) |
| **Board bend** | **Uncertainty** |
| ![Board bend tab: estimated board shape](docs/images/gui_board_bend.png) | ![Uncertainty tab: mapping uncertainty over the image and normalized residuals](docs/images/gui_uncertainty.png) |

The screenshots show the example set `examples/pinhole_bowl_pv2_set0` (synthetic pinhole camera, bowl-shaped board, PV 2 mm).

## Synthetic data

`ucalib/synthetic.py` and `tools/make_synthetic.py` generate the synthetic image sets of the paper (same cameras,
board, shapes, bend magnitudes, poses, blur, noise and seeds):

```bash
python tools/make_synthetic.py --camera pinhole --shape bowl --pv 2 --sets 0 --out synthetic
python tools/make_synthetic.py --camera fisheye --shape all --pv 2,10 --sets 0-9 --out synthetic
python tools/make_synthetic.py --camera pinhole --shape bowl --pv 2 --quality lowq --sets 0-9 --out synthetic   # stronger blur and noise
python tools/make_synthetic.py --camera pinhole --shape bowl --pv 2 --quality fronto --sets 0-9 --out synthetic  # near-frontal views
```

Every set folder holds 15 PNG images and `ground_truth.json` (intrinsics, poses, corner positions, board points,
blur and noise per image). The renderer (`ucalib/render.py`) back-projects 16 stratified-jitter rays per pixel with
the ground-truth camera (distortion included), intersects them with the bent board, averages the pattern colours, adds
Gaussian blur (0.8-1.6 px) and Gaussian noise (1.5-3 grey levels) drawn per image, and quantises to 8 bits.
Shapes: `flat`, `bowl`, `cylinder`, `saddle`, `twist`, `s_curve`, `mix`, `print`; magnitude = peak-to-valley height
about the best-fit plane (PV); print error 0.1 % aspect and 0.05 % shear at PV 2 mm, scaled with PV.

## Tests

```bash
pip install -e ".[test]"
python -m pytest tests -q
```

## Repository layout

| Path | Content |
| --- | --- |
| `ucalib/api.py` | `calibrate_images`, `detect_corners` |
| `ucalib/pipeline.py` | `observe` (corner detection and covariance), `calibrate` (initialisation and bundle adjustment) |
| `ucalib/estimator.py` | observation model, Gauss-Newton/LM solver, Huber weights, scale re-estimation, covariance |
| `ucalib/board.py` | bend modes, print-scale modes, inextensible-sheet in-plane shift |
| `ucalib/cameras.py` | pinhole + Brown-Conrady, Kannala-Brandt |
| `ucalib/corners.py` | SB detection, structure tensor, window size |
| `ucalib/diagnostics.py` | VIF, warnings, expected mapping error, mapping error |
| `ucalib/nbp.py` | next-view recommendation (GUI live mode) |
| `ucalib/report.py` | result files and figures |
| `ucalib/render.py`, `ucalib/synth.py`, `ucalib/synthetic.py` | synthetic renderer, pose sampling, paper data sets |
| `ucalib/gui/` | browser GUI (Flask server + HTML/JS page) |
| `tools/` | synthetic data writer, printable board PDF (needs `reportlab`), GUI executable entry |
| `examples/` | one pinhole and one fisheye synthetic set (bowl, PV 2 mm) |

Options kept for experiments but not part of the paper's method: `calibrate(model_selection="ladder")`
(stepwise selection of distortion coefficients) and a finite `lr_thresh` (image-fixed lens residual field).

## Citation

To be added after publication.

## License

MIT (see `LICENSE`).
