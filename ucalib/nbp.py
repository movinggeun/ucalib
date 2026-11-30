"""Next-view recommendation.

For each candidate pose, the gain in information on the shared parameters (intrinsics, bend, residual field) from adding one image
at that pose is computed from the current solution (the new pose is eliminated by the Schur complement). The score is a weighted mean of two terms:
  1) relative reduction of the squared mapping uncertainty (EME^2): the idea of adding information with the next pose follows Peng and Sturm 2019,
     but the covariance contains the board bend and the per-corner covariances, so the reduced uncertainty is valid for a bent board.
  2) mean relative reduction of the bend-mode variances: an additional term when the board shape itself is of interest (w_board > 0).
The default is w_board = 0.

"""
import numpy as np

from .cameras import skew
from .diagnostics import _schur
from .estimator import safe_inv
from .synth import make_pose, visible


def _grid_H(prob, grid=(25, 19)):
    W, H = prob.size
    uu, vv = np.meshgrid(np.linspace(0, W, grid[0]), np.linspace(0, H, grid[1]))
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    if prob.valid_fn is not None:
        uv = uv[prob.valid_fn(uv)]
    rays = prob.cam.unproject(prob.th, uv)
    ok = rays[:, 2] > 0.05
    uv, rays = uv[ok], rays[ok]
    Jt = prob.cam.jac_theta(prob.th, rays)
    if prob.nz:
        Jt = np.concatenate([Jt, prob.lf.basis(uv)], axis=2)
    Jp = prob.cam.jac_point(prob.th, rays)
    G = np.stack([np.einsum("nij,nj->ni", Jp, np.cross(np.eye(3)[k][None, :], rays)) for k in range(3)], axis=2)
    Gf = G.reshape(-1, 3)
    Jf = Jt.reshape(-1, Jt.shape[2])
    Jf = Jf - Gf @ np.linalg.lstsq(Gf, Jf, rcond=None)[0]  # remove the rotation gauge
    return Jf.T @ Jf / len(uv)


def _candidate_rows(prob, R, t, sigma):
    """Whitened Jacobian of one candidate image (shared-parameter columns, 6 columns of the new pose)."""
    Pb = prob.board.points(prob.b if prob.nb else None)
    Pc = Pb @ R.T + t
    uv = prob.cam.project(prob.th, Pc)
    n = len(Pc)
    k, nb, nz = prob.k, prob.nb, prob.nz
    Js = np.zeros((n, 2, k + nb + nz))
    Js[:, :, :k] = prob.cam.jac_theta(prob.th, Pc)
    Jp = prob.cam.jac_point(prob.th, Pc)
    if nb:
        Js[:, :, k : k + nb] = np.einsum("nij,jk,nkl->nil", Jp, R, prob.board.dP)
    if nz:
        Js[:, :, k + nb :] = prob.lf.basis(uv)
    Jo = np.zeros((n, 2, 6))
    Jo[:, :, :3] = -np.einsum("nij,njk->nik", Jp, np.stack([skew(p) for p in (Pc - t)]))
    Jo[:, :, 3:] = Jp
    return Js.reshape(2 * n, -1) / sigma, Jo.reshape(2 * n, 6) / sigma


def recommend(prob, top=5, w_board=0.0, tilts=(0, 15, 30, 45), axes=8, dists=(0.8, 1.0, 1.25), spread=0.6,
              circle=None, rolls=(0.0, 90.0), objective="eme"):
    """Score candidate poses (tilt, tilt axis, distance, image position, in-plane rotation) and return them in increasing order.

    Candidates rotated 90 deg in-plane (portrait board) are needed to separate the print aspect ratio (aspect mode) from the pixel
    aspect ratio (fx/fy); if the board is always landscape, both produce the same pixel shift.
    objective: "eme" (default) = ratio of the image-wide mapping uncertainty EME^2. "trace" = ratio of the trace of the intrinsic covariance
               (the quantity used by the guidance of Peng and Sturm 2019; it adds parameters of different units with equal weight).
    """
    C, N, J, g = prob.covariance()
    i_th, i_pose, i_b, i_z = prob.layout()
    shared = np.concatenate([i_th, i_b, i_z])
    S_cur = _schur(N, shared, i_pose)
    Sigma_cur = safe_inv(S_cur)
    k, nb = len(i_th), len(i_b)
    q_idx = np.concatenate([np.arange(k), np.arange(k + nb, len(shared))])
    Hm = _grid_H(prob)
    eme2_cur = float(np.trace(Sigma_cur[np.ix_(q_idx, q_idx)] @ Hm))
    vb_cur = np.diag(Sigma_cur)[k : k + nb] if nb else None
    sig = np.median([np.sqrt(np.trace(o.cov, axis1=1, axis2=2).mean() / 2) for o in prob.obs]) * np.sqrt(prob.s2_c)
    d0 = float(np.median([np.linalg.norm(t) for t in prob.t]))
    W, H = prob.size
    out = []
    for tilt in tilts:
        for ai in range(axes if tilt else 1):
            axis = 360.0 * ai / axes
            for ds in dists:
                for roll in rolls:
                    for gx in (-1, 0, 1):
                        for gy in (-1, 0, 1):
                            uv = (W / 2 + gx * spread * W / 2, H / 2 + gy * spread * H / 2)
                            R, t = make_pose(prob.cam, prob.th, prob.board, tilt, axis, roll, d0 * ds, uv)
                            if not visible(prob.cam, prob.th, prob.size, prob.board, R, t, circle=circle):
                                continue
                            Js, Jo = _candidate_rows(prob, R, t, sig)
                            A = Js.T @ Js - Js.T @ Jo @ np.linalg.solve(Jo.T @ Jo, Jo.T @ Js)
                            Sig = safe_inv(S_cur + A)
                            eme2 = float(np.trace(Sig[np.ix_(q_idx, q_idx)] @ Hm))
                            score = eme2 / eme2_cur
                            if objective == "trace":
                                score = float(np.trace(Sig[:k, :k]) / np.trace(Sigma_cur[:k, :k]))
                            rb = None
                            if nb:
                                rb = float(np.mean(np.diag(Sig)[k : k + nb] / vb_cur))
                                score = (score + w_board * rb) / (1 + w_board)
                            out.append(dict(tilt=tilt, axis=axis, roll=roll, dist=d0 * ds, target_uv=uv, score=score,
                                            eme_ratio=float(np.sqrt(eme2 / eme2_cur)), board_var_ratio=rb, R=R, t=t))
    out.sort(key=lambda d: d["score"])
    return out[:top], dict(eme_cur_px=float(np.sqrt(eme2_cur)), n_candidates=len(out))


def describe(c, size):
    """Human-readable description of a recommended next view."""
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
