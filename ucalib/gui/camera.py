"""Live camera session for the GUI: preview with board detection, frame capture, and a pose guide.

The guide draws where the board should appear for a recommended next pose (computed from the current
calibration) and reports how far the detected board is from that target, so the user can align it and
capture (manually or automatically).
"""
import os
import threading
import time

import cv2
import numpy as np

from ..corners import detect
from ..synth import make_pose


def _parse_source(src):
    s = str(src).strip()
    return int(s) if s.isdigit() else s


class LiveCamera:
    def __init__(self, source, board_nx, board_ny, width=None, height=None, save_dir=None):
        self.source = _parse_source(source)
        self.nx, self.ny = int(board_nx), int(board_ny)
        self.cap = self._open(width, height)
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera source {source!r}")
        self.is_sequence = isinstance(self.source, str) and "%" in self.source
        self.save_dir = save_dir or os.path.join(os.path.expanduser("~"), "ucalib_captures", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.save_dir, exist_ok=True)
        self.width, self.height = width, height
        self.lock = threading.Lock()
        self.frame, self.frame_id, self.fps = None, 0, 0.0
        self.det = dict(ok=False, corners=None, frame_id=-1)
        self.guide = None          # dict(corners=(N,2), outline=(4,2), text=str)
        self.align = dict(rms=None, aligned=False)
        self.auto_capture, self._aligned_since, self._last_capture = False, None, 0.0
        self.align_thresh_px = 20.0
        self.captured = []         # dict(path, name, n_corners)
        self.running = True
        self.error = None
        threading.Thread(target=self._grab_loop, daemon=True).start()
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _open(self, width, height):
        src = self.source
        cap = cv2.VideoCapture(src, cv2.CAP_IMAGES) if isinstance(src, str) and "%" in src else cv2.VideoCapture(src)
        if cap.isOpened() and width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        return cap

    # ------------------------------------------------------------------ threads
    def _grab_loop(self):
        t_prev, n = time.time(), 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_sequence:  # loop an image sequence (used for testing without a camera)
                    self.cap.release()
                    self.cap = self._open(self.width, self.height)
                    time.sleep(0.05)
                    continue
                self.error = "Camera read failed"
                time.sleep(0.2)
                continue
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            with self.lock:
                self.frame, self.frame_id = frame, self.frame_id + 1
            n += 1
            if n >= 10:
                now = time.time()
                self.fps, t_prev, n = 10.0 / max(now - t_prev, 1e-6), now, 0
            if self.is_sequence:
                time.sleep(0.1)

    def _detect_loop(self):
        last = -1
        while self.running:
            with self.lock:
                frame, fid = self.frame, self.frame_id
            if frame is None or fid == last:
                time.sleep(0.03)
                continue
            last = fid
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            s = min(1.0, 800.0 / gray.shape[1])  # detect on a reduced image for speed
            small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
            ok, c = detect(small, (self.nx, self.ny), fallback=False)
            corners = (c / s) if ok else None
            self.det = dict(ok=bool(ok), corners=corners, frame_id=fid)
            self._update_alignment(corners)

    def _update_alignment(self, corners):
        g = self.guide
        if g is None or corners is None:
            self.align = dict(rms=None, aligned=False)
            self._aligned_since = None
            return
        tgt = g["corners"]
        rms = min(float(np.sqrt(np.mean(np.sum((corners - tgt) ** 2, axis=1)))),
                  float(np.sqrt(np.mean(np.sum((corners[::-1] - tgt) ** 2, axis=1)))))
        aligned = rms < self.align_thresh_px
        self.align = dict(rms=rms, aligned=aligned)
        now = time.time()
        if aligned:
            self._aligned_since = self._aligned_since or now
            if self.auto_capture and now - self._aligned_since > 1.0 and now - self._last_capture > 3.0:
                self.capture()
                self._aligned_since = None
        else:
            self._aligned_since = None

    # ------------------------------------------------------------------ guide
    def set_guide(self, prob, board, cand, text=""):
        """Project the board at the recommended pose with the current calibration to get the target corners."""
        R, t = make_pose(prob.cam, prob.th, board, cand["tilt"], cand["axis"], cand.get("roll", 0.0), cand["dist"], cand["target_uv"])
        P = board.points(prob.b if prob.nb else None) @ R.T + t
        uv = prob.cam.project(prob.th, P)
        grid = uv.reshape(self.ny, self.nx, 2)
        outline = np.array([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
        cell = float(np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2)))
        self.align_thresh_px = max(8.0, 0.35 * cell)
        self.guide = dict(corners=uv, outline=outline, text=text, cell=cell)

    def clear_guide(self):
        self.guide = None
        self.align = dict(rms=None, aligned=False)

    # ------------------------------------------------------------------ frames
    def capture(self, require_detection=True):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return dict(ok=False, note="no frame")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok, c = detect(gray, (self.nx, self.ny), fallback=False)
        if require_detection and not ok:
            return dict(ok=False, note="board not detected in the full-resolution frame")
        name = f"capture_{len(self.captured) + 1:03d}.png"
        path = os.path.join(self.save_dir, name)
        cv2.imwrite(path, gray)
        rec = dict(path=path, name=name, n_corners=int(len(c)) if ok else 0)
        self.captured.append(rec)
        self._last_capture = time.time()
        return dict(ok=True, **rec, n=len(self.captured))

    def thumb_jpeg(self, idx, width=200):
        img = cv2.imread(self.captured[idx]["path"], cv2.IMREAD_GRAYSCALE)
        f = width / img.shape[1]
        return cv2.imencode(".jpg", cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def preview_jpeg(self, width=960):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            img = np.full((360, 640, 3), 40, np.uint8)
            cv2.putText(img, "waiting for frames...", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            return cv2.imencode(".jpg", img)[1].tobytes()
        s = min(1.0, width / frame.shape[1])
        img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        det = self.det
        fresh = (self.frame_id - det["frame_id"]) <= 6  # do not draw a detection that belongs to a much older frame
        if det["ok"] and det["corners"] is not None and fresh:
            for u, v in det["corners"] * s:
                cv2.circle(img, (int(round(u)), int(round(v))), 3, (60, 220, 60), -1, cv2.LINE_AA)
        g = self.guide
        if g is not None:
            al = self.align
            col = (60, 220, 60) if al["aligned"] else (0, 165, 255)
            pts = (g["outline"] * s).round().astype(np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, col, 2, cv2.LINE_AA)
            for u, v in g["corners"] * s:
                cv2.circle(img, (int(round(u)), int(round(v))), 2, col, 1, cv2.LINE_AA)
            msg = "ALIGNED - capture" if al["aligned"] else (f"move the board: {al['rms']:.0f} px off" if al["rms"] is not None else "board not detected")
            cv2.putText(img, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
        else:
            msg = "board detected" if (det["ok"] and fresh) else "board not detected"
            cv2.putText(img, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, msg, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (60, 220, 60) if (det["ok"] and fresh) else (0, 0, 230), 2, cv2.LINE_AA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()

    def stream(self, fps=12):
        """MJPEG generator for <img src="/api/camera/stream">."""
        period = 1.0 / fps
        while self.running:
            t0 = time.time()
            jpg = self.preview_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            time.sleep(max(0.0, period - (time.time() - t0)))

    def state(self):
        return dict(running=self.running, source=str(self.source), fps=round(self.fps, 1), detected=bool(self.det["ok"]),
                    n_captured=len(self.captured), captured=self.captured, save_dir=self.save_dir, error=self.error,
                    guide=None if self.guide is None else self.guide["text"], align_rms=self.align["rms"], aligned=self.align["aligned"],
                    auto_capture=self.auto_capture, frame_size=None if self.frame is None else [int(self.frame.shape[1]), int(self.frame.shape[0])])

    def close(self):
        self.running = False
        time.sleep(0.15)
        try:
            self.cap.release()
        except Exception:
            pass
