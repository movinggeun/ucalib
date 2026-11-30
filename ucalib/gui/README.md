# ucalib GUI

A local, browser-based front end for uncertainty-aware camera calibration with a checkerboard.

```bash
pip install flask            # the only extra dependency (numpy, opencv-python, scipy, matplotlib are already required by ucalib)
python -m ucalib.gui         # starts http://127.0.0.1:8765 and opens it in your browser
python -m ucalib.gui --port 9000 --no-browser
```

## Workflow

1. **Images** – two modes:
   * *Image folder*: type a folder (or a glob pattern such as `C:\shots\*.png`) and press *Scan*, or upload files.
   * *Live camera*: give a device index (`0`), a stream URL (`rtsp://…`) or an image sequence (`shots/img_%03d.png`,
     useful for testing without a camera), press *Start camera* and capture views in the **Live** tab. Frames are saved
     as PNG in the chosen folder (default `~/ucalib_captures/<time>`); a frame is only saved when the board is detected
     at full resolution. After the first calibration the **pose guide** draws where the board should appear for the
     recommended next view (orange outline = move the board, green = aligned); *Auto-capture* saves a frame after the
     board has stayed aligned for one second. Capture, run again, and the guide updates. The next-pose recommendation
     exists only in this mode.
2. **Checkerboard** – number of inner corners (columns, rows) and the square size in mm.
3. **Camera model** – pinhole + Brown-Conrady (k1, k2, p1, p2, k3) or fisheye Kannala-Brandt (k1..k4). All distortion
   coefficients are estimated.
4. **Uncertainty model** – corner covariance used for the weights:
   * `M⁻¹` (proposed): inverse structure tensor of the image gradients in a window around the detected corner; its common
     scale σ_c is estimated from the reprojection residuals;
   * `identity`: every corner gets the same weight (reference).
   The board bend model (12 polynomial bend modes + 2 print-scale modes, with the in-plane shift of an inextensible
   sheet), the Huber weights (k = 1) and the estimation of σ_c and of the bend prior width σ_b are part of the method.
5. **Run calibration** – in live mode the captured frames are used; corners are detected once with `cv2.findChessboardCornersSB` (no refinement step); the log
   shows per-image detection, the model, σ_c, σ_b, the expected mapping error (EME) and warnings.

## Result tabs

| Tab | Content |
| --- | --- |
| Summary | intrinsics with 1σ standard deviations, bend-mode coefficients with their VIF, warnings, per-image RMS |
| Images | each image with detected corners, covariance ellipses (magnified) and reprojection residuals (magnified) |
| Board bend | estimated out-of-plane shape of the board |
| Uncertainty | 1σ mapping uncertainty over the image, and residuals normalized by the corner covariance (should follow a Rayleigh distribution if the covariance is right) |
| Residuals | reprojection residual field and corner coverage |
| Live (live mode only) | camera preview with detection, capture, pose guide for the recommended next view |
| Export | `result.json` (full result + parameter covariance), `camera.yaml` (OpenCV FileStorage: `camera_matrix`, `distortion_coefficients`), `report.md` |

## Pose guide

The next-pose recommendation follows Calibration Wizard (S. Peng and P. Sturm, "Calibration Wizard: A Guidance System for
Camera Calibration Based on Modelling Geometric and Corner Uncertainty", ICCV 2019): candidate poses are scored by the
predicted reduction of the trace of the intrinsic-parameter covariance after adding one image at that pose. Here the
covariance also contains the board bend modes and the corner covariances of the proposed estimator. The candidates are a
grid over tilt (0-45 deg), tilt axis, distance, image position and in-plane rotation (landscape/portrait).

## Notes

* Images must share one resolution; images in which the board is not found are skipped and listed in the log.
* At least 4 detected images are required; 12 or more views with tilts of 15–45° in different directions are recommended.
  A warning is shown when the board bend cannot be separated from the lens parameters (all views nearly fronto-parallel)
  or when the print aspect ratio cannot be separated from fx/fy (no portrait view).
* The server binds to localhost only. One calibration runs at a time; reloading the page reconnects to the running job.
* The same calibration is available from the command line: `python -m ucalib.cli --images "shots/*.png" --board 12x9 --square 0.03`.
