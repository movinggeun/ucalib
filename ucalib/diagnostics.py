"""Diagnostics: separation of bend and lens, warnings, mapping uncertainty (EME, maxERE), mapping error against a reference camera."""
import numpy as np


def _schur(F, keep, elim):
    keep, elim = np.asarray(keep), np.asarray(elim)
    Fkk = F[np.ix_(keep, keep)]
    if elim.size == 0:
        return Fkk
    Fke = F[np.ix_(keep, elim)]
    from .estimator import safe_inv

    return Fkk - Fke @ safe_inv(F[np.ix_(elim, elim)]) @ Fke.T


def _inv_sqrt(A, rtol=1e-12):
    w, V = np.linalg.eigh((A + A.T) / 2)
    keep = w > rtol * max(w.max(), 1e-300)
    return (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].T


def separation(prob):
    """VIF of every board mode and canonical correlation between board and lens, from the data-only information (prior excluded)."""
    if not prob.nb:
        return dict(vif={}, rho=None)
    r, J, g, _ = prob.build()
    Jd = J[g == 0]
    s = np.linalg.norm(Jd, axis=0)
    s[s == 0] = 1.0
    F = (Jd / s).T @ (Jd / s)
    i_th, i_pose, i_b, i_z = prob.layout()
    q = np.concatenate([i_th, i_b, i_z])
    Fq = _schur(F, q, i_pose)
    k, nb = len(i_th), len(i_b)
    lb = np.arange(k, k + nb)
    lens = np.concatenate([np.arange(k), np.arange(k + nb, len(q))])
    vif = {}
    for j, name in enumerate(prob.board.names):
        p = k + j
        known = _schur(Fq, [p], lb[lb != p])[0, 0]
        free = _schur(Fq, [p], np.setdiff1d(np.arange(len(q)), [p]))[0, 0]
        vif[name] = float(known / max(free, 1e-300))
    M = _inv_sqrt(Fq[np.ix_(lb, lb)]) @ Fq[np.ix_(lb, lens)] @ _inv_sqrt(Fq[np.ix_(lens, lens)])
    rho = float(np.linalg.svd(M, compute_uv=False)[0])
    return dict(vif=vif, rho=rho)


def tilts_deg(prob):
    return [float(np.degrees(np.arccos(min(1.0, abs(R[2, 2]))))) for R in prob.R]


def coverage_ratio(prob, grid=(33, 25)):
    """Ratio of the EME over the whole image to the EME over the board region (union of the convex hulls of the observed corners). Near 1 = the board covered the image evenly."""
    import cv2

    W, H = prob.size
    m = np.zeros((H, W), np.uint8)
    for o in prob.obs:
        cv2.fillConvexPoly(m, cv2.convexHull(np.asarray(o.uv, np.float32)).astype(np.int32), 1)
    f_in = lambda uv: m[np.clip(uv[:, 1].round().astype(int), 0, H - 1), np.clip(uv[:, 0].round().astype(int), 0, W - 1)] > 0  # noqa: E731
    old = prob.valid_fn
    try:
        prob.valid_fn = None
        full = mapping_uncertainty(prob, grid)["eme_px"]
        prob.valid_fn = f_in
        cov = mapping_uncertainty(prob, grid)["eme_px"]
    finally:
        prob.valid_fn = old
    return float(full / max(cov, 1e-12)), float(m.mean())


def warnings(prob, sep, vif_limit=10.0, lang="en", coverage_limit=2.0):
    """Warnings about the image set (English; lang is kept for compatibility).

    Separation: more than half of the views frontal (tilt < 5 deg), or a bend or print-scale coefficient whose VIF,
    computed from the information matrix without the prior term, exceeds vif_limit.
    Coverage: the expected mapping error over the whole image exceeds coverage_limit times that over the board region.
    """
    out = []
    tl = np.array(tilts_deg(prob))
    try:
        cr, frac = coverage_ratio(prob)
    except Exception:
        cr, frac = 1.0, 1.0
    bad = {k: v for k, v in sep.get("vif", {}).items() if v > vif_limit}
    inplane = {k: v for k, v in bad.items() if k in ("aspect", "shear")}
    outplane = {k: v for k, v in bad.items() if k not in inplane}
    fmt = lambda d: ", ".join(f"{k}({v:.0f})" for k, v in sorted(d.items(), key=lambda x: -x[1])[:4])  # noqa: E731
    if np.mean(tl < 5) > 0.5:
        out.append(f"{np.sum(tl < 5)} of {len(tl)} images are fronto-parallel (tilt below 5 deg). Such views cannot separate "
                   "board bend from lens distortion.")
    if outplane:
        out.append(f"Board bend modes are poorly separated from the lens parameters (VIF): {fmt(outplane)}. "
                   "Add views tilted by 10 deg or more in different directions.")
    if inplane:
        out.append(f"The print aspect ratio or shear of the board is poorly separated from the camera parameters (VIF): {fmt(inplane)}. "
                   "Add views with the board rotated 90 deg in-plane (portrait); if the board is always landscape, the print "
                   "aspect ratio and the pixel aspect ratio (fx/fy) cannot be told apart.")
    if cr > coverage_limit:
        out.append(f"The board covers {100 * frac:.0f} % of the image; the expected mapping error over the whole image is {cr:.1f}x "
                   "that over the covered region. Add views with the board near the image borders and corners.")
    if prob.nz:
        out.append(f"A lens residual field was accepted (RMS {prob.lens_field_rms():.3f} px over the image): the parametric lens model "
                   "alone leaves this much systematic error. Use the field, or a richer lens model, for the final mapping.")
    return out


def mapping_uncertainty(prob, grid=(33, 25)):
    """Pixel uncertainty from the covariance of the intrinsics (and residual field, if any) propagated over the image; camera-rotation gauge removed."""
    C, N, J, g = prob.covariance()
    i_th, i_pose, i_b, i_z = prob.layout()
    idx = np.concatenate([i_th, i_z])
    Cq = C[np.ix_(idx, idx)]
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
    Pg = np.eye(Gf.shape[0]) - Gf @ np.linalg.pinv(Gf)  # projection removing the rotation gauge
    Jf = Pg @ Jt.reshape(-1, Jt.shape[2])
    var = np.einsum("ij,jk,ik->i", Jf, Cq, Jf).reshape(-1, 2).sum(axis=1)
    return dict(eme_px=float(np.sqrt(np.mean(var))), max_ere_px=float(np.sqrt(var.max())))


def mapping_error(cam_est, th_est, cam_gt, th_gt, size, z_field=None, grid=(65, 49), valid_fn=None):
    """Mapping error against a reference: rays of the estimated model at pixels uv, aligned by the best rotation, reprojected with the reference camera."""
    W, H = size
    uu, vv = np.meshgrid(np.linspace(0, W - 1, grid[0]), np.linspace(0, H - 1, grid[1]))
    uv = np.stack([uu.ravel(), vv.ravel()], axis=1)
    if valid_fn is not None:
        uv = uv[valid_fn(uv)]
    uv_model = uv.copy()
    if z_field is not None:  # with a residual field: subtract the field at the observed pixel, then back-project the model pixel
        uv_model = uv - z_field(uv)
    r_est = cam_est.unproject(th_est, uv_model)
    r_gt = cam_gt.unproject(th_gt, uv)
    with np.errstate(all="ignore"):  # points whose back-projection does not converge (non-monotonic distortion) are dropped
        rt_est = np.linalg.norm(cam_est.project(th_est, r_est) - uv_model, axis=1)
        rt_gt = np.linalg.norm(cam_gt.project(th_gt, r_gt) - uv, axis=1)
    ok = (r_est[:, 2] > 0.05) & (r_gt[:, 2] > 0.05) & (rt_est < 1e-3) & (rt_gt < 1e-3)
    r_est, r_gt, uv = r_est[ok], r_gt[ok], uv[ok]
    Hm = r_est.T @ r_gt
    U, S, Vt = np.linalg.svd(Hm)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rb = Vt.T @ D @ U.T
    uv2 = cam_gt.project(th_gt, r_est @ Rb.T)
    e = np.linalg.norm(uv2 - uv, axis=1)
    return dict(rms=float(np.sqrt(np.mean(e ** 2))), max=float(e.max()))
