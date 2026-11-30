"""Local HTTP server for the ucalib GUI (Flask). One calibration job at a time.

Endpoints (JSON unless noted):
  GET  /                      the page
  POST /api/list_images       {"pattern": "<folder or glob>"} -> {"files": [...]}
  POST /api/upload            multipart files -> {"files": [...]} (saved in a temporary folder)
  POST /api/run               configuration -> {"ok": true}; 409 if a job is running
  GET  /api/status            progress and log of the current job
  GET  /api/result            summary of the finished job
  GET  /api/image/<i>         PNG of detected image i with overlays (query: ellipse, resid)
  GET  /api/thumb/<i>         JPEG thumbnail
  GET  /api/figure/<name>     PNG figure: board, residuals, hist, mapping_unc, coverage
  GET  /api/export/<fmt>      download: json, yaml, md
  Live camera: POST /api/camera/start|stop|capture|guide|auto, GET /api/camera/state|stream|frame|thumb/<i>
"""
import os
import tempfile
import threading

from flask import Flask, Response, jsonify, request, send_from_directory

from .camera import LiveCamera
from .job import CalibrationJob, list_images

STATIC = os.path.join(os.path.dirname(__file__), "static")
app = Flask(__name__, static_folder=STATIC, static_url_path="/static")
STATE = {"job": None, "thread": None, "upload_dir": None, "camera": None}


def current():
    return STATE["job"]


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.post("/api/list_images")
def api_list_images():
    pattern = (request.get_json(force=True) or {}).get("pattern", "")
    files = list_images(pattern) if pattern else []
    return jsonify(files=files)


@app.post("/api/upload")
def api_upload():
    if STATE["upload_dir"] is None:
        STATE["upload_dir"] = tempfile.mkdtemp(prefix="ucalib_gui_")
    saved = []
    for f in request.files.getlist("files"):
        name = os.path.basename(f.filename or "image.png")
        path = os.path.join(STATE["upload_dir"], name)
        f.save(path)
        saved.append(path)
    return jsonify(files=sorted(saved), folder=STATE["upload_dir"])


@app.post("/api/run")
def api_run():
    job = current()
    if job is not None and job.status == "running":
        return jsonify(error="A calibration is already running."), 409
    cfg = request.get_json(force=True) or {}
    cam = STATE["camera"]
    if cfg.get("mode") == "live":
        if cam is None:
            return jsonify(error="Start the camera and capture images first."), 400
        files = [c["path"] for c in cam.captured]
        cfg["recommend"] = max(int(cfg.get("recommend", 5)), 1)  # next-pose guidance is a live-mode feature
    else:
        files = cfg.get("files") or list_images(cfg.get("pattern", ""))
        cfg["recommend"] = 0
    circle = cfg.get("circle")
    if circle:
        try:
            circle = [float(v) for v in str(circle).replace(";", ",").split(",")]
            assert len(circle) == 3
        except Exception:
            return jsonify(error="Valid circle must be 'cx,cy,r' in pixels."), 400
    else:
        circle = None
    try:
        cfg = dict(files=files, nx=int(cfg["nx"]), ny=int(cfg["ny"]), square_mm=float(cfg["square_mm"]),
                   family=str(cfg.get("family", "BC")), corner_cov=str(cfg.get("corner_cov", "tensor")),
                   use_board=bool(cfg.get("use_board", True)), model_selection=str(cfg.get("model_selection", "full")),
                   recommend=int(cfg.get("recommend", 3)), circle=circle)
    except (KeyError, ValueError) as e:
        return jsonify(error=f"Bad configuration: {e}"), 400
    if cfg["family"] not in ("BC", "KB") or cfg["corner_cov"] not in ("noise_tensor", "tensor", "identity") \
            or cfg["model_selection"] not in ("full", "ladder"):
        return jsonify(error="Bad configuration value."), 400
    job = CalibrationJob(cfg)
    STATE["job"] = job
    th = threading.Thread(target=job.run, daemon=True)
    STATE["thread"] = th
    th.start()
    return jsonify(ok=True, n_files=len(files))


@app.get("/api/status")
def api_status():
    job = current()
    if job is None:
        return jsonify(status="idle", progress=0.0, message="", log=[], images=[])
    st = job.state()
    st["images"] = job.images
    return jsonify(st)


@app.get("/api/result")
def api_result():
    job = current()
    if job is None or job.status != "done":
        return jsonify(error="No finished calibration."), 404
    return jsonify(job.summary)


@app.get("/api/image/<int:i>")
def api_image(i):
    job = current()
    if job is None or job.prob is None or i >= len(job.obs):
        return jsonify(error="No such image."), 404
    ell = float(request.args.get("ellipse", 30))
    res = float(request.args.get("resid", 100))
    return Response(job.image_png(i, ellipse_scale=ell, resid_scale=res), mimetype="image/png")


@app.get("/api/thumb/<int:i>")
def api_thumb(i):
    job = current()
    if job is None or i >= len(job.gray):
        return jsonify(error="No such image."), 404
    return Response(job.thumb_jpeg(i), mimetype="image/jpeg")


@app.get("/api/figure/<name>")
def api_figure(name):
    job = current()
    if job is None or job.status != "done":
        return jsonify(error="No finished calibration."), 404
    try:
        return Response(job.figure_png(name), mimetype="image/png")
    except KeyError:
        return jsonify(error="Unknown figure."), 404


@app.get("/api/export/<fmt>")
def api_export(fmt):
    job = current()
    if job is None or job.status != "done":
        return jsonify(error="No finished calibration."), 404
    try:
        fname, data = job.export(fmt)
    except KeyError:
        return jsonify(error="Unknown format."), 404
    mime = {"json": "application/json", "yaml": "text/yaml", "md": "text/markdown"}[fmt]
    return Response(data, mimetype=mime, headers={"Content-Disposition": f"attachment; filename={fname}"})


# ---------------------------------------------------------------- live camera
@app.post("/api/camera/start")
def api_camera_start():
    d = request.get_json(force=True) or {}
    cam = STATE["camera"]
    if cam is not None:
        cam.close()
        STATE["camera"] = None
    try:
        cam = LiveCamera(d.get("source", "0"), int(d.get("nx", 12)), int(d.get("ny", 9)),
                         width=int(d["width"]) if d.get("width") else None, height=int(d["height"]) if d.get("height") else None,
                         save_dir=(d.get("save_dir") or None))
    except Exception as e:
        return jsonify(error=f"{type(e).__name__}: {e}"), 400
    STATE["camera"] = cam
    return jsonify(cam.state())


@app.post("/api/camera/stop")
def api_camera_stop():
    cam = STATE["camera"]
    if cam is not None:
        cam.close()
    STATE["camera"] = None
    return jsonify(ok=True)


@app.get("/api/camera/state")
def api_camera_state():
    cam = STATE["camera"]
    return jsonify(cam.state() if cam is not None else dict(running=False, n_captured=0, captured=[]))


@app.get("/api/camera/stream")
def api_camera_stream():
    cam = STATE["camera"]
    if cam is None:
        return jsonify(error="Camera not started."), 404
    return Response(cam.stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/camera/frame")
def api_camera_frame():
    cam = STATE["camera"]
    if cam is None:
        return jsonify(error="Camera not started."), 404
    return Response(cam.preview_jpeg(), mimetype="image/jpeg")


@app.post("/api/camera/capture")
def api_camera_capture():
    cam = STATE["camera"]
    if cam is None:
        return jsonify(error="Camera not started."), 404
    d = request.get_json(silent=True) or {}
    return jsonify(cam.capture(require_detection=bool(d.get("require_detection", True))))


@app.get("/api/camera/thumb/<int:i>")
def api_camera_thumb(i):
    cam = STATE["camera"]
    if cam is None or i >= len(cam.captured):
        return jsonify(error="No such capture."), 404
    return Response(cam.thumb_jpeg(i), mimetype="image/jpeg")


@app.post("/api/camera/guide")
def api_camera_guide():
    """Show the recommended pose number `index` (from the finished calibration) as a guide; null clears it."""
    cam, job = STATE["camera"], current()
    if cam is None:
        return jsonify(error="Camera not started."), 404
    d = request.get_json(force=True) or {}
    idx = d.get("index")
    if idx is None:
        cam.clear_guide()
        return jsonify(ok=True, guide=None)
    if job is None or job.status != "done" or not job.rec_cands:
        return jsonify(error="Run a calibration first; the recommendations come from its result."), 400
    idx = int(idx)
    if idx < 0 or idx >= len(job.rec_cands):
        return jsonify(error="No such recommendation."), 400
    cam.set_guide(job.prob, job.board, job.rec_cands[idx], text=job.recs[idx]["text"])
    return jsonify(ok=True, guide=job.recs[idx]["text"])


@app.post("/api/camera/auto")
def api_camera_auto():
    cam = STATE["camera"]
    if cam is None:
        return jsonify(error="Camera not started."), 404
    cam.auto_capture = bool((request.get_json(force=True) or {}).get("enabled", False))
    return jsonify(ok=True, auto_capture=cam.auto_capture)


def serve(host="127.0.0.1", port=8765, open_browser=True):
    if open_browser:
        import webbrowser

        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    app.run(host=host, port=port, debug=False, threaded=True)
