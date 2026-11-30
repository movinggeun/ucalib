"""Pose sampling for synthetic experiments."""
import numpy as np

from .cameras import rodrigues


def rot_board(axis_deg, tilt_deg, roll_deg):
    a = np.radians(axis_deg)
    ax = np.array([np.cos(a), np.sin(a), 0.0])
    return rodrigues(ax * np.radians(tilt_deg)) @ rodrigues(np.array([0, 0, np.radians(roll_deg)]))


def make_pose(cam, th, board, tilt, axis, roll, dist, uv_target):
    """Place the board so that its centre lies in the direction of pixel uv_target at distance dist (tilt relative to the optical axis)."""
    R = rot_board(axis, tilt, roll)
    ray = cam.unproject(th, np.atleast_2d(np.asarray(uv_target, float)))[0]
    cb = np.array([board.center[0], board.center[1], 0.0])
    t = dist * ray - R @ cb
    return R, t


def visible(cam, th, size, board, R, t, b=None, margin_cells=1.3, circle=None):
    P = board.points(b) @ R.T + t
    if np.any(P[:, 2] < 0.05):
        return False
    uv = cam.project(th, P)
    c = uv.reshape(board.ny, board.nx, 2)
    cell = np.median(np.linalg.norm(np.diff(c, axis=1), axis=2))
    m = margin_cells * cell
    W, H = size
    ok = np.all((uv[:, 0] > m) & (uv[:, 0] < W - m) & (uv[:, 1] > m) & (uv[:, 1] < H - m))
    if circle is not None:
        cx, cy, rad = circle
        ok = ok and np.all(np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) < rad - m)
    return bool(ok and cell > 8)


STYLES = {
    # (tilt range, distance range, fraction of the image used for the target pixel, in-plane rotation range)
    "diverse": dict(tilt=(15, 45), dist=(0.45, 0.9), spread=0.75, roll=30),
    "fronto": dict(tilt=None, dist=(0.45, 0.9), spread=0.75, roll=30),
    "covcal": dict(tilt=(0, 60), dist=(0.35, 1.0), spread=0.85, roll=45),
}


def sample_poses(style, n, rng, cam, th, size, board, b=None, dist_scale=1.0, circle=None, max_try=20000):
    st = STYLES[style]
    W, H = size
    poses = []
    tries = 0
    while len(poses) < n:
        tries += 1
        if tries > max_try:
            raise RuntimeError(f"pose sampling failed: {style}")
        if st["tilt"] is None:
            tilt = abs(rng.normal(0, 1.0))
        else:
            tilt = rng.uniform(*st["tilt"])
        axis = rng.uniform(0, 360)
        roll = rng.uniform(-st["roll"], st["roll"])
        dist = rng.uniform(*st["dist"]) * dist_scale
        sp = st["spread"]
        uv = (W / 2 + rng.uniform(-sp, sp) * W / 2, H / 2 + rng.uniform(-sp, sp) * H / 2)
        R, t = make_pose(cam, th, board, tilt, axis, roll, dist, uv)
        if visible(cam, th, size, board, R, t, b, circle=circle):
            poses.append((R, t))
    return poses
