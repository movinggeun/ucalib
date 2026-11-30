"""Calibration job used by the GUI: image loading, corner detection, calibration, figures and export.

Everything here is plain Python (no web framework), so it can also be driven from a script or a test.
"""
import glob
import io
import json
import os
import threading
import time

import cv2
import numpy as np

from ..board import Board
from ..nbp import recommend
from ..pipeline import calibrate, observe
from ..report import opencv_export

FAMILY_LABEL = {"BC": "Pinhole + Brown-Conrady (k1, k2, p1, p2, k3)", "KB": "Fisheye, Kannala-Brandt (k1, k2, k3, k4)"}
COV_LABEL = {"tensor": "structure tensor M^-1 (proposed)", "noise_tensor": "sigma_n^2 M^-1 (earlier variant)",
             "identity": "identity (same for all corners)"}


def list_images(pattern):
    """Expand a folder or a glob pattern into a sorted list of image files."""
    pattern = os.path.expanduser(pattern.strip())
    if os.path.isdir(pattern):
        files = []
        for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff", "PNG", "JPG", "JPEG"):
            files += glob.glob(os.path.join(pattern, f"*.{ext}"))
    else:
        files = glob.glob(pattern)
    return sorted(set(files))


def describe_pose(c, size):
    """Human-readable description of a recommended next pose (English)."""
    W, H = size
    u, v = c["target_uv"]
    hor = "left" if u < W * 0.4 else ("right" if u > W * 0.6 else "center")
    ver = "top" if v < H * 0.4 else ("bottom" if v > H * 0.6 else "center")
    where = "the image center" if hor == ver == "center" else f"the {ver} {hor}".replace("center ", "").replace(" center", "")
    if c["tilt"] == 0:
        how = "facing the camera"
    else:
        names = ["horizontal axis", "down-right diagonal", "vertical axis", "down-left diagonal"]
        how = f"tilted {c['tilt']:.0f} deg about the {names[int(round(c['axis'] / 45.0)) % 4]}"
    turn = ", rotated 90 deg in-plane (portrait)" if abs(c.get("roll", 0.0)) > 45 else ""
    return f"Board at {where}, {how}{turn}, {c['dist']:.2f} m away"


class CalibrationJob:
    """One calibration run. Call run() in a worker thread and poll status/progress/log."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.status, self.progress, self.message, self.error = "idle", 0.0, "", None
        self.log = []
        self.lock = threading.Lock()
        self.images = []       # dict(path, name, ok, n_corners)
        self.gray = []         # grayscale arrays of detected images (for overlays)
        self.obs, self.prob, self.res, self.size = [], None, None, None
        self.summary, self.recs, self.rec_cands = None, [], []
        self._fig_cache = {}
        self.t0 = None

    # ------------------------------------------------------------------ helpers
    def _log(self, msg):
        with self.lock:
            self.log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _set(self, status=None, progress=None, message=None):
        with self.lock:
            if status is not None:
                self.status = status
            if progress is not None:
                self.progress = float(progress)
            if message is not None:
                self.message = message

    def state(self):
        with self.lock:
            return dict(status=self.status, progress=self.progress, message=self.message, error=self.error,
                        log=self.log[-200:], n_images=len(self.images), n_detected=sum(1 for i in self.images if i["ok"]),
                        elapsed=(time.time() - self.t0) if self.t0 else 0.0)

    # ------------------------------------------------------------------ main
    def run(self):
        try:
            self.t0 = time.time()
            self._set("running", 0.0, "Loading images")
            cfg = self.cfg
            nx, ny = int(cfg["nx"]), int(cfg["ny"])
            board = Board(nx, ny, float(cfg["square_mm"]) * 1e-3)
            self.board = board
            files = cfg["files"]
            if len(files) == 0:
                raise ValueError("No images found. Check the folder or pattern.")
            self._log(f"{len(files)} image(s), board {nx} x {ny} inner corners, square {cfg['square_mm']} mm")
            self._log(f"Camera model: {FAMILY_LABEL[cfg['family']]}; corner covariance: {COV_LABEL[cfg['corner_cov']]}; "
                      f"board bend model: {'on' if cfg['use_board'] else 'off'}; lens model: "
                      f"{'all coefficients' if cfg['model_selection'] == 'full' else 'hierarchical selection'}")
            size = None
            for i, f in enumerate(files):
                self._set(progress=0.05 + 0.45 * i / len(files), message=f"Detecting corners {i + 1}/{len(files)}")
                img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    self.images.append(dict(path=f, name=os.path.basename(f), ok=False, n_corners=0, note="unreadable"))
                    self._log(f"skip (unreadable): {os.path.basename(f)}")
                    continue
                if size is None:
                    size = (img.shape[1], img.shape[0])
                elif (img.shape[1], img.shape[0]) != size:
                    self.images.append(dict(path=f, name=os.path.basename(f), ok=False, n_corners=0, note="size differs"))
                    self._log(f"skip (image size differs): {os.path.basename(f)}")
                    continue
                o = observe(img, board, name=os.path.basename(f), refine=False, corner_cov=cfg["corner_cov"])
                ok = o is not None
                self.images.append(dict(path=f, name=os.path.basename(f), ok=ok, n_corners=int(len(o.uv)) if ok else 0,
                                        note="" if ok else "board not found"))
                self._log(f"{'detected' if ok else 'not found'}: {os.path.basename(f)}")
                if ok:
                    self.obs.append(o)
                    self.gray.append(img)
            self.size = size
            if len(self.obs) < 4:
                raise ValueError(f"Only {len(self.obs)} image(s) with a detected board; at least 4 are needed.")
            valid_fn = None
            if cfg.get("circle"):
                cx, cy, r = (float(v) for v in cfg["circle"])
                valid_fn = lambda uv: np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) < r  # noqa: E731
            self._set(progress=0.55, message=f"Calibrating ({len(self.obs)} images)")
            t1 = time.time()
            res, prob = calibrate(self.obs, board, size, cfg["family"], use_board=bool(cfg["use_board"]), valid_fn=valid_fn,
                                  model_selection=cfg["model_selection"])
            self.res, self.prob = res, prob
            from .. import diagnostics as dg

            res["warnings"] = dg.warnings(prob, res.get("separation", {}), lang="en")
            self._log(f"calibration done in {time.time() - t1:.1f} s: model {res['model']}, reprojection RMS {res['reproj_rms_px']:.4f} px, "
                      f"s_c {res['s_c']:.3f}, s_b {res['s_b_mm']:.4f} mm, EME {res['mapping_unc']['eme_px']:.4f} px")
            for w in res["warnings"]:
                self._log("warning: " + w)
            if int(cfg.get("recommend", 0)) > 0:
                self._set(progress=0.9, message="Recommending next poses")
                try:
                    # objective "trace" (Calibration Wizard, Peng and Sturm, ICCV 2019): in the end-to-end test E11 it gave lower
                    # true error than the EME objective with SB corners, because EME favours peripheral board placement.
                    top, info = recommend(prob, top=int(cfg["recommend"]), circle=tuple(cfg["circle"]) if cfg.get("circle") else None,
                                          objective="trace")
                    self.rec_cands = top
                    self.recs = [dict(text=describe_pose(c, size), score=float(c["score"]), eme_ratio=float(c["eme_ratio"])) for c in top]
                except Exception as e:  # recommendation is optional; never fail the run because of it
                    self._log(f"next-pose recommendation skipped: {e}")
            self.summary = self._summary()
            self._set("done", 1.0, "Done")
            self._log(f"total time {time.time() - self.t0:.1f} s")
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self._log("error: " + self.error)
            self._set("error", message="Failed")

    # ------------------------------------------------------------------ summary for the page
    def _summary(self):
        res, prob = self.res, self.prob
        ex = opencv_export(prob)
        params = [dict(name=n, value=float(v), sd=float(s)) for n, v, s in zip(res["param_names"], res["theta"], res["theta_sd"])]
        vif = res.get("separation", {}).get("vif", {})
        bend = [dict(name=n, value=float(v), sd=float(s), vif=float(vif.get(n, float("nan"))))
                for n, v, s in zip(res.get("board_names", []), res.get("b", []), res.get("b_sd", []))]
        per_image = []
        for i, o in enumerate(prob.obs):
            uv, _, _ = prob.predict(i)
            r = o.uv - uv
            per_image.append(dict(name=o.name, n=int(len(o.uv)), rms=float(np.sqrt(np.mean(np.sum(r ** 2, axis=1)))),
                                  tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(prob.R[i][2, 2]))))),
                                  dist_m=float(np.linalg.norm(prob.t[i]))))
        return dict(
            model=res["model"], family=self.cfg["family"], n_images=int(res["n_images"]), image_size=list(self.size),
            reproj_rms_px=float(res["reproj_rms_px"]), s_c=float(res["s_c"]), s_b_mm=float(res["s_b_mm"]),
            s_L_px=float(res.get("s_L_px", 0.0)), lens_field_rms_px=float(res["lens_field_rms_px"]),
            lens_field_active=bool(prob.nz), eme_px=float(res["mapping_unc"]["eme_px"]), max_ere_px=float(res["mapping_unc"]["max_ere_px"]),
            params=params, bend=bend, hierarchy=res["hierarchy"], warnings=res["warnings"], opencv=ex,
            recommendations=self.recs, per_image=per_image, converged=bool(res.get("converged", False)),
            config=dict(self.cfg, files=None, n_files=len(self.cfg["files"])), bowl_sag_mm=float(self.board.bowl_sag_mm(prob.b)) if prob.nb else 0.0,
        )

    # ------------------------------------------------------------------ images with overlays
    def image_png(self, idx, ellipse_scale=30.0, resid_scale=100.0, max_width=1400):
        """Detected corners (dots), covariance ellipses (x ellipse_scale) and reprojection residuals (x resid_scale)."""
        o = self.obs[idx]
        img = cv2.cvtColor(self.gray[idx], cv2.COLOR_GRAY2BGR)
        uv_pred = self.prob.predict(idx)[0] if self.prob is not None else None
        s2c = self.prob.s2_c if self.prob is not None else 1.0
        for j, (u, v) in enumerate(o.uv):
            C = o.cov[j] * s2c
            w, V = np.linalg.eigh(C)
            w = np.sqrt(np.maximum(w, 0)) * ellipse_scale
            ang = float(np.degrees(np.arctan2(V[1, 1], V[0, 1])))
            cv2.ellipse(img, (int(round(u)), int(round(v))), (max(1, int(round(w[1]))), max(1, int(round(w[0])))), ang, 0, 360,
                        (0, 170, 255), 1, cv2.LINE_AA)
            cv2.circle(img, (int(round(u)), int(round(v))), 2, (60, 60, 230), -1, cv2.LINE_AA)
            if uv_pred is not None:
                d = (o.uv[j] - uv_pred[j]) * resid_scale
                cv2.arrowedLine(img, (int(round(u)), int(round(v))), (int(round(u + d[0])), int(round(v + d[1]))), (40, 200, 40), 1,
                                cv2.LINE_AA, tipLength=0.25)
        if img.shape[1] > max_width:
            f = max_width / img.shape[1]
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".png", img)[1].tobytes()

    def thumb_jpeg(self, idx, width=220):
        img = self.gray[idx]
        f = width / img.shape[1]
        small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    # ------------------------------------------------------------------ figures
    def figure_png(self, name):
        if name in self._fig_cache:
            return self._fig_cache[name]
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
        prob, board = self.prob, self.board
        fig = None
        if name == "board":
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            if prob.nb:
                xs = np.linspace(-board.square, board.nx * board.square, 90)
                ys = np.linspace(-board.square, board.ny * board.square, 70)
                XX, YY = np.meshgrid(xs, ys)
                w = board.eval_out(np.stack([XX.ravel(), YY.ravel()], axis=1), prob.b).reshape(XX.shape) * 1e3
                im = ax.contourf(XX * 1e3, YY * 1e3, w, 24, cmap="RdBu_r")
                fig.colorbar(im, ax=ax, label="Out-of-plane height [mm]")
                ax.plot(board.xy[:, 0] * 1e3, board.xy[:, 1] * 1e3, ".", color="k", ms=2)
                ax.set_title(f"Estimated board bend (height above the board plane)\nbend prior width {self.res['s_b_mm']:.3f} mm, bowl sag {board.bowl_sag_mm(prob.b):.3f} mm")
            else:
                ax.text(0.5, 0.5, "Board bend model is off (flat board assumed)", ha="center", va="center", transform=ax.transAxes)
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            ax.set_aspect("equal")
            ax.invert_yaxis()
        elif name == "residuals":
            fig, ax = plt.subplots(figsize=(6.8, 5.0))
            for i, o in enumerate(prob.obs):
                uv, _, _ = prob.predict(i)
                r = o.uv - uv
                ax.quiver(o.uv[:, 0], o.uv[:, 1], r[:, 0], -r[:, 1], angles="xy", scale_units="xy", scale=0.002, width=0.0018, color="0.25")
            ax.set_xlim(0, prob.size[0])
            ax.set_ylim(prob.size[1], 0)
            ax.set_aspect("equal")
            ax.set_title("Reprojection residuals, all images (x500)")
            ax.set_xlabel("u [px]")
            ax.set_ylabel("v [px]")
        elif name == "hist":
            fig, ax = plt.subplots(figsize=(6.4, 4.0))
            _, _, _, maha = prob.build(with_jac=False, weights=[np.ones(len(o.uv)) for o in prob.obs])
            m = np.concatenate(maha)
            hi = float(max(4.0, np.percentile(m, 99.5)))
            counts, edges, _ = ax.hist(np.clip(m, 0, hi), bins=50, range=(0, hi), color="#2a78d6", alpha=0.85, label="corners")
            x = np.linspace(0, hi, 300)
            bw = edges[1] - edges[0]
            ax.plot(x, len(m) * bw * x * np.exp(-x ** 2 / 2), color="k", lw=1.2, label="Rayleigh: expected if the covariance is right")
            ax.set_xlabel("Normalized residual |r| / sigma (Mahalanobis distance, covariance scaled by sigma_c)")
            ax.set_ylabel("Corners")
            ax.set_title(f"Residuals normalized by the corner covariance (median {np.median(m):.2f}, expected 1.18)")
            ax.legend(frameon=False)
        elif name == "mapping_unc":
            fig, ax = plt.subplots(figsize=(6.8, 5.0))
            U, V, sd = self._mapping_unc_grid()
            im = ax.pcolormesh(U, V, sd, shading="auto", cmap="viridis")
            fig.colorbar(im, ax=ax, label="Expected mapping error [px] (1 sigma)")
            for o in prob.obs:
                ax.plot(o.uv[:, 0], o.uv[:, 1], ".", color="w", ms=1.5, alpha=0.6)
            ax.plot([], [], ".", color="w", label="detected corners")
            ax.legend(loc="lower right", fontsize=8, facecolor="0.3", labelcolor="w", frameon=True)
            ax.set_xlim(0, prob.size[0])
            ax.set_ylim(prob.size[1], 0)
            ax.set_aspect("equal")
            ax.set_title(f"Mapping uncertainty (1 sigma) propagated from the covariance; EME {self.res['mapping_unc']['eme_px']:.3f} px", fontsize=9)
            ax.set_xlabel("u [px]")
            ax.set_ylabel("v [px]")
        elif name == "coverage":
            fig, ax = plt.subplots(figsize=(6.8, 5.0))
            for i, o in enumerate(prob.obs):
                ax.plot(o.uv[:, 0], o.uv[:, 1], ".", ms=2.5, label=o.name if i < 12 else None)
            ax.set_xlim(0, prob.size[0])
            ax.set_ylim(prob.size[1], 0)
            ax.set_aspect("equal")
            ax.set_title("Image area covered by detected corners")
            ax.set_xlabel("u [px]")
            ax.set_ylabel("v [px]")
        if fig is None:
            raise KeyError(name)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        self._fig_cache[name] = buf.getvalue()
        return self._fig_cache[name]

    def _mapping_unc_grid(self, grid=(41, 31)):
        """Per-pixel 1-sigma mapping uncertainty on a grid (same propagation as diagnostics.mapping_uncertainty)."""
        prob = self.prob
        C, N, J, g = prob.covariance()
        i_th, i_pose, i_b, i_z = prob.layout()
        idx = np.concatenate([i_th, i_z])
        Cq = C[np.ix_(idx, idx)]
        W, H = prob.size
        uu, vv = np.meshgrid(np.linspace(0, W, grid[0]), np.linspace(0, H, grid[1]))
        uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
        keep = np.ones(len(uv), bool)
        if prob.valid_fn is not None:
            keep &= prob.valid_fn(uv)
        rays = prob.cam.unproject(prob.th, uv)
        keep &= rays[:, 2] > 0.05
        sd = np.full(len(uv), np.nan)
        uvk, raysk = uv[keep], rays[keep]
        Jt = prob.cam.jac_theta(prob.th, raysk)
        if prob.nz:
            Jt = np.concatenate([Jt, prob.lf.basis(uvk)], axis=2)
        Jp = prob.cam.jac_point(prob.th, raysk)
        G = np.stack([np.einsum("nij,nj->ni", Jp, np.cross(np.eye(3)[k][None, :], raysk)) for k in range(3)], axis=2)
        Gf = G.reshape(-1, 3)
        Pg = np.eye(Gf.shape[0]) - Gf @ np.linalg.pinv(Gf)
        Jf = Pg @ Jt.reshape(-1, Jt.shape[2])
        var = np.einsum("ij,jk,ik->i", Jf, Cq, Jf).reshape(-1, 2).sum(axis=1)
        sd[keep] = np.sqrt(var)
        return uu, vv, sd.reshape(uu.shape)

    # ------------------------------------------------------------------ export
    def export(self, fmt):
        """Return (filename, bytes) for 'json', 'yaml' or 'md'."""
        s = self.summary
        if fmt == "json":
            out = dict(self.res)
            out["opencv"] = s["opencv"]
            out["recommendations"] = s["recommendations"]
            out["config"] = s["config"]
            return "ucalib_result.json", json.dumps(out, indent=1, default=float).encode()
        if fmt == "yaml":
            ex = s["opencv"]
            K, D = np.array(ex["K"]), np.array(ex["D"])
            L = ["%YAML:1.0", "---", f"image_width: {ex['image_size'][0]}", f"image_height: {ex['image_size'][1]}",
                 f"distortion_model: {'plumb_bob' if s['family'] == 'BC' else 'fisheye'}",
                 "camera_matrix: !!opencv-matrix", "   rows: 3", "   cols: 3", "   dt: d",
                 "   data: [ " + ", ".join(f"{v:.10g}" for v in K.ravel()) + " ]",
                 "distortion_coefficients: !!opencv-matrix", "   rows: 1", f"   cols: {len(D)}", "   dt: d",
                 "   data: [ " + ", ".join(f"{v:.10g}" for v in D) + " ]",
                 f"# D order: {', '.join(ex['D_names'])}; reprojection RMS {s['reproj_rms_px']:.5f} px; EME {s['eme_px']:.5f} px",
                 f"# parameter std: " + ", ".join(f"{p['name']} {p['sd']:.4g}" for p in s["params"])]
            return "ucalib_camera.yaml", ("\n".join(L) + "\n").encode()
        if fmt == "md":
            return "ucalib_report.md", self.markdown().encode()
        raise KeyError(fmt)

    def markdown(self):
        s = self.summary
        L = ["# Calibration report (ucalib)", "",
             f"- Images used: {s['n_images']} ({s['image_size'][0]} x {s['image_size'][1]} px); board {self.cfg['nx']} x {self.cfg['ny']} "
             f"inner corners, square {self.cfg['square_mm']} mm",
             f"- Camera model: {s['model']}; corner covariance: {COV_LABEL[self.cfg['corner_cov']]}; board bend model "
             f"{'on' if self.cfg['use_board'] else 'off'}",
             f"- Reprojection RMS {s['reproj_rms_px']:.4f} px; corner covariance scale sigma_c = {s['s_c']:.3f}; "
             f"bend prior width sigma_b = {s['s_b_mm']:.4f} mm",
             f"- Expected mapping error (EME) {s['eme_px']:.4f} px; maximum {s['max_ere_px']:.4f} px", "",
             "| Parameter | Value | Std |", "|---|---|---|"]
        L += [f"| {p['name']} | {p['value']:.6g} | {p['sd']:.3g} |" for p in s["params"]]
        if s["bend"]:
            L += ["", "| Bend mode | Coefficient (RMS mm) | Std | VIF |", "|---|---|---|---|"]
            L += [f"| {b['name']} | {b['value']:+.4f} | {b['sd']:.4f} | {b['vif']:.1f} |" for b in s["bend"]]
        if s["warnings"]:
            L += ["", "## Warnings", ""] + [f"- {w}" for w in s["warnings"]]
        if s["recommendations"]:
            L += ["", "## Recommended next poses", ""] + [f"- {r['text']} (expected EME ratio {r['eme_ratio']:.3f})" for r in s["recommendations"]]
        ex = s["opencv"]
        L += ["", "## Use in OpenCV", "", f"- API: {ex['api']}", f"- K = {np.round(np.array(ex['K']), 4).tolist()}",
              f"- D ({', '.join(ex['D_names'])}) = {[float(f'{v:.8g}') for v in ex['D']]}"]
        return "\n".join(L) + "\n"
