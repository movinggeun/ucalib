"""Result files of a calibration: result.json, camera.yaml (OpenCV FileStorage), report.md and figures."""
import json
import os

import numpy as np


def figures(prob, res, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}
    # 1) estimated board bend (height above the board plane)
    if prob.nb:
        xs = np.linspace(-prob.board.square, prob.board.nx * prob.board.square, 80)
        ys = np.linspace(-prob.board.square, prob.board.ny * prob.board.square, 60)
        X, Y = np.meshgrid(xs, ys)
        w = prob.board.eval_out(np.stack([X.ravel(), Y.ravel()], axis=1), prob.b).reshape(X.shape) * 1e3
        fig, ax = plt.subplots(figsize=(6, 4.2))
        im = ax.contourf(X * 1e3, Y * 1e3, w, 20, cmap="RdBu_r")
        fig.colorbar(im, ax=ax, label="height [mm]")
        ax.set_title("Estimated board bend (board coordinates)")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_aspect("equal")
        p = os.path.join(out_dir, "board_bend.png")
        fig.savefig(p, dpi=130, bbox_inches="tight")
        plt.close(fig)
        paths["board"] = p
    # 2) reprojection residuals of all images
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for i, o in enumerate(prob.obs):
        uv, _, _ = prob.predict(i)
        r = o.uv - uv
        ax.quiver(o.uv[:, 0], o.uv[:, 1], r[:, 0], -r[:, 1], angles="xy", scale_units="xy", scale=0.002, width=0.002,
                  color="0.3")
    ax.set_xlim(0, prob.size[0])
    ax.set_ylim(prob.size[1], 0)
    ax.set_title("Reprojection residuals (x500)")
    p = os.path.join(out_dir, "residuals.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths["residuals"] = p
    # 3) image coverage of the detected corners
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for o in prob.obs:
        ax.plot(o.uv[:, 0], o.uv[:, 1], ".", ms=2)
    ax.set_xlim(0, prob.size[0])
    ax.set_ylim(prob.size[1], 0)
    ax.set_title("Image coverage of the detected corners")
    p = os.path.join(out_dir, "coverage.png")
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    paths["coverage"] = p
    return paths


def markdown(res, recs=None):
    L = ["# Calibration report (ucalib)\n",
         f"- Model: **{res['model']}** ({res['n_images']} images, reprojection RMS {res['reproj_rms_px']:.4f} px)",
         f"- Corner covariance scale sigma_c {res['s_c']:.3f}; bend prior width sigma_b {res['s_b_mm']:.4f} mm",
         f"- Expected mapping error (EME) {res['mapping_unc']['eme_px']:.4f} px, maximum {res['mapping_unc']['max_ere_px']:.4f} px\n",
         "| Parameter | Value | Std |", "|---|---|---|"]
    for n, v, s in zip(res["param_names"], res["theta"], res["theta_sd"]):
        L.append(f"| {n} | {v:.6g} | {s:.3g} |")
    if res.get("board_names"):
        L += ["\n| Bend mode | Coefficient (RMS mm) | Std | VIF |", "|---|---|---|---|"]
        vif = res.get("separation", {}).get("vif", {})
        for n, v, s in zip(res["board_names"], res["b"], res["b_sd"]):
            L.append(f"| {n} | {v:+.4f} | {s:.4f} | {vif.get(n, float('nan')):.2f} |")
    if res["warnings"]:
        L.append("\n## Warnings")
        L += [f"- {w}" for w in res["warnings"]]
    if recs:
        L.append("\n## Recommended next views")
        L += [f"- {r['text']} (score {r['score']:.3f}, EME ratio {r['eme_ratio']:.3f})" for r in recs]
    return "\n".join(L) + "\n"


def opencv_export(prob):
    """K, D in OpenCV order and the covariance of the intrinsic parameters.

    BC: (k1, k2, p1, p2, k3) for cv2.undistort and related functions; KB: (k1, k2, k3, k4) for cv2.fisheye.
    Coefficients that the model does not contain are 0.
    """
    th = prob.th
    d = dict(zip(prob.cam.dist_names, th[4:]))
    if prob.cam.family == "BC":
        order, api = ("k1", "k2", "p1", "p2", "k3"), "cv2 (calibrateCamera, undistort, initUndistortRectifyMap)"
    else:
        order, api = ("k1", "k2", "k3", "k4"), "cv2.fisheye (undistortImage, initUndistortRectifyMap)"
    i_th = prob.layout()[0]
    C = prob.covariance()[0][np.ix_(i_th, i_th)]
    out = dict(api=api, image_size=[int(v) for v in prob.size],
               K=[[float(th[0]), 0.0, float(th[2])], [0.0, float(th[1]), float(th[3])], [0.0, 0.0, 1.0]],
               D=[float(d.get(n, 0.0)) for n in order], D_names=list(order),
               cov_param_names=list(prob.cam.param_names), cov=C.tolist())
    if prob.nz:
        out["note"] = f"the lens residual field (RMS {prob.lens_field_rms():.3f} px) is not contained in the OpenCV format"
    return out


def opencv_yaml(ex, family):
    K, D = np.array(ex["K"]), np.array(ex["D"])
    L = ["%YAML:1.0", "---", f"image_width: {ex['image_size'][0]}", f"image_height: {ex['image_size'][1]}",
         f"distortion_model: {'plumb_bob' if family == 'BC' else 'fisheye'}",
         "camera_matrix: !!opencv-matrix", "   rows: 3", "   cols: 3", "   dt: d",
         "   data: [ " + ", ".join(f"{v:.10g}" for v in K.ravel()) + " ]",
         "distortion_coefficients: !!opencv-matrix", "   rows: 1", f"   cols: {len(D)}", "   dt: d",
         "   data: [ " + ", ".join(f"{v:.10g}" for v in D) + " ]",
         f"# D order: {', '.join(ex['D_names'])}"]
    return "\n".join(L) + "\n"


def save(prob, res, out_dir, recs=None):
    os.makedirs(out_dir, exist_ok=True)
    clean = dict(res)
    clean["opencv"] = opencv_export(prob)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(clean, f, ensure_ascii=False, indent=1, default=float)
    with open(os.path.join(out_dir, "camera.yaml"), "w") as f:
        f.write(opencv_yaml(clean["opencv"], prob.cam.family))
    paths = figures(prob, res, out_dir)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(markdown(res, recs))
        ex = clean["opencv"]
        f.write("\n## Use in OpenCV\n")
        f.write(f"- API: {ex['api']}\n")
        f.write(f"- K = {np.round(np.array(ex['K']), 4).tolist()}\n")
        f.write(f"- D ({', '.join(ex['D_names'])}) = {[float(f'{v:.8g}') for v in ex['D']]}\n")
        f.write("- The covariance of the intrinsic parameters is in result.json under opencv.cov.\n")
        if "note" in ex:
            f.write(f"- Note: {ex['note']}\n")
    return paths
