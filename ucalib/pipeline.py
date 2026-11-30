"""Calibration pipeline: image -> corners and covariances -> initialisation -> bundle adjustment -> result and diagnostics."""
import json
import os

import numpy as np

from . import diagnostics as dg
from .cameras import LADDERS, make_camera
from .corners import detect, estimate_noise, refine_parametric, structure_tensors, window_half
from .estimator import Observation, Problem, init_from_opencv

_COEF = os.path.join(os.path.dirname(__file__), "corner_cov.json")


def corner_cov_params():
    if os.path.exists(_COEF):
        return json.load(open(_COEF))["lock"]
    return dict(kappa=1.10, f0=4.8e-5, f1=2.2e-5)  # values learned in an earlier experiment (cov_model="fit" only)


def observe(img, board, method="param", name="", ref=None, cov_model="st", refine=False, corner_cov="tensor"):
    """Corners and per-corner covariances of one image. None if the board is not found.

    ref (ground-truth corners, synthetic experiments) aligns the detection order with the ground truth. On real data the order of
    the detector defines the board coordinates (it only needs to be consistent over the images).
    refine=False (default, the proposed method): SB detection once (no fallback to the classical detector), the positions are used
               as they are, and the covariance is computed in a window centred on each of them; corner_cov="tensor" gives M^-1.
               The window half-width is 0.35 x the median square spacing (5-12 px). No corner is discarded.
    refine=True (earlier experiments): the SB positions are refined by an X-corner model fit and the covariance is computed there.
    cov_model (refine=True only): "st" = structure tensor covariance sigma_n^2 M^-1;
               "fit" = fitted covariance + floor learned from simulations (kappa, f0, f1).
    """
    ok, c = detect(img, (board.nx, board.ny), fallback=refine)
    if not ok:
        return None
    if ref is not None and np.linalg.norm(c[0] - ref[0]) > np.linalg.norm(c[-1] - ref[0]):
        c = c[::-1].copy()
    if not refine:
        # corner_cov: "tensor" = M^-1 only (proposed since 2026-11-12: covariance shape, common scale from the residuals),
        #             "noise_tensor" = sigma_n^2 M^-1 (earlier proposed form, per-image noise scale; no significant effect),
        #             "identity" = the same unit covariance for every corner (no structure tensor).
        if corner_cov == "identity":
            cov = np.tile(np.eye(2), (len(c), 1, 1))
        else:
            M, _ = structure_tensors(img, c, half=window_half(c, board.nx, board.ny))
            cov = np.linalg.inv(M + 1e-9 * np.eye(2))
            if corner_cov == "noise_tensor":
                cov = estimate_noise(img) ** 2 * cov
        return Observation(c, cov, np.arange(board.N), name)
    if method == "param":
        cp, S, info = refine_parametric(img, c, board.nx, board.ny)
        if cov_model == "st":
            M, _ = structure_tensors(img, cp, half=int(info["half"]))  # same window half-width as the fit
            cov = estimate_noise(img) ** 2 * np.linalg.inv(M + 1e-9 * np.eye(2))
        else:
            lk = corner_cov_params()
            cov = lk["kappa"] * S + (lk["f0"] + lk["f1"] / info["blur"] ** 2)[:, None, None] * np.eye(2)[None]
        keep = info["ok"]
        return Observation(cp[keep], cov[keep], np.arange(board.N)[keep], name)
    # SB positions + isotropic 0.1 px (for comparison)
    return Observation(c, np.tile(np.eye(2) * 0.1 ** 2, (len(c), 1, 1)), None, name)


def _huber_weights(prob, s2c):
    """Per-corner Huber weights at the solution of prob (same threshold as in the estimation); all 1 if robust weighting is off."""
    old = prob.s2_c
    prob.s2_c = s2c
    _, _, _, maha = prob.build(with_jac=False, weights=[np.ones(len(o.uv)) for o in prob.obs])
    prob.s2_c = old
    k = prob.robust
    if not k:
        return [np.ones(len(m)) for m in maha]
    return [np.where(m <= k, 1.0, k / np.maximum(m, 1e-12)) for m in maha]


def _corner_sse(prob, s2c, weights=None):
    """Sum of squared corner residuals with the given weights (all 1 if None)."""
    old = prob.s2_c
    prob.s2_c = s2c
    w = weights if weights is not None else [np.ones(len(o.uv)) for o in prob.obs]
    r, _, g, _ = prob.build(with_jac=False, weights=w)
    prob.s2_c = old
    return float(r[g == 0] @ r[g == 0])


def calibrate(obs, board, size, family="BC", use_board=True, hierarchy=True, lens_deg=4, lr_thresh=np.inf,
              rms_thresh=0.02, alpha=1e-3, fixed_model=None, valid_fn=None, verbose=False, lr_weights="huber",
              corner_scale="vce", bend_prior_sd=None, model_selection="full", robust=1.0, inplane_prior=None):
    """Calibrate: initialisation with a flat board and equal weights, then the bundle adjustment of the paper.

    The paper's method is the default: model_selection="full" (all distortion coefficients), lr_thresh=inf (no lens residual
    field), robust=1.0 (Huber k = 1), corner_scale="vce" (sigma_c from the residuals), bend_prior_sd=None (sigma_b from the coefficients).

    Options kept for experiments (model_selection="ladder", finite lr_thresh); at every step of the ladder:
    1) nested likelihood-ratio test against the top (most complex) model: the step is taken if the added coefficients are
       significant statistically (chi-square, level alpha) and practically (image-wide mapping difference > rms_thresh px).
       Comparing only with the next step misses higher-order coefficients that cancel each other (e.g. k3, k4 of KB).
       The corner residual sums of squares use the Huber weights of the top model for both models (lr_weights="huber").
       Estimating with Huber weights but testing without them can make the likelihood ratio negative because of a few
       down-weighted corners. "none" = earlier variant.
    2) lens residual field test: even if the next step is not significant, the step is taken if an image-fixed residual field has
       a likelihood ratio > lr_thresh and an RMS > rms_thresh px (at the end of the ladder the field is kept in the result).
    The ladder stops when neither is significant.
    corner_scale: "vce" (default) = the common scale s_c of the corner covariances is estimated from the residuals of the data.
                  "fixed" = s_c = 1 (the corner covariances are taken at their absolute size).
    bend_prior_sd: None (default) = sigma_b estimated from the bend coefficients. A number [mm] fixes sigma_b (diagnostics).
    model_selection: "full" (default) = the most complex model (BC 5 coefficients, KB 4 coefficients) from the start.
                     "ladder" = climb the model ladder above.
    robust: Huber threshold k (on the normalised residual, default 1.0). None = no robust weighting (ablation).
    inplane_prior: None (default) = the print-scale modes (aspect, shear) share the prior width sigma_b with the bend modes.
                   "vce" = separate prior width estimated, a number [mm] = fixed (experiments; see estimator.Problem).
    """
    est = ("c", "b", "L") if corner_scale == "vce" else ("b", "L")
    if bend_prior_sd is not None:
        est = tuple(e for e in est if e != "b")
    from scipy.stats import chi2

    ladder = LADDERS[family]
    if model_selection == "full":
        ladder = [LADDERS[family][-1]]
    if fixed_model is not None:
        ladder = [tuple(fixed_model)]
        hierarchy = False
    full_cam = make_camera(family, LADDERS[family][-1])
    th_full, poses0, rms0 = init_from_opencv(full_cam, board, obs, size, family)
    steps, chosen, prev = [], None, None

    def new_problem(cam, th, poses, use_lens, src=None):
        kw = {} if bend_prior_sd is None else dict(s2_b0=float(bend_prior_sd) ** 2)
        if inplane_prior is not None:
            kw["inplane_prior"] = inplane_prior
        p = Problem(cam, board, obs, size, th, poses, use_board=use_board, use_lens=use_lens, lens_deg=lens_deg,
                    valid_fn=valid_fn, robust=robust, **kw)
        if src is not None and use_board and src.nb:
            p.b, p.s2_b = src.b.copy(), src.s2_b
            if p.s2_in is not None and getattr(src, "s2_in", None) is not None:
                p.s2_in = src.s2_in
        return p

    top_cam = make_camera(family, ladder[-1])
    p_top = None
    w_top = None
    if hierarchy:
        p_top = new_problem(top_cam, full_cam.convert(th_full, top_cam), poses0, False)
        p_top.solve(estimate=est)
        if lr_weights == "huber":
            w_top = _huber_weights(p_top, p_top.s2_c)
    for idx, names in enumerate(ladder):
        cam = make_camera(family, names)
        if prev is None:
            th0, ps = full_cam.convert(th_full, cam), poses0
        else:
            th0, ps = prev.cam.convert(prev.th, cam), list(zip(prev.R, prev.t))
        if hierarchy and idx == len(ladder) - 1:
            p0 = p_top
        else:
            p0 = new_problem(cam, th0, ps, False, prev)
            p0.solve(estimate=est)
        step = dict(model=cam.label())
        if not hierarchy:
            chosen = p0
            step["chosen"] = True
            steps.append(step)
            break
        if idx + 1 < len(ladder):
            lr_n = _corner_sse(p0, p_top.s2_c, w_top) - _corner_sse(p_top, p_top.s2_c, w_top)
            dk = top_cam.n - cam.n
            md = dg.mapping_error(cam, p0.th, top_cam, p_top.th, size, valid_fn=valid_fn)["rms"]
            nsig = bool(lr_n > chi2.ppf(1 - alpha, dk) and md > rms_thresh)
            step.update(vs=top_cam.label(), lr_top=float(lr_n), dk=int(dk), map_diff_px=float(md), nested_sig=nsig)
            if verbose:
                print(f"  {cam.label():24s} vs {top_cam.label():24s} nested LR {lr_n:10.2f} (df {dk})  mapping diff {md:.4f}px  significant {nsig}")
            if nsig:
                steps.append(step)
                prev = p0
                continue
        if lr_thresh == np.inf:   # lens residual field disabled (paper method): the field test cannot pass, skip its solve
            chosen = p0
            step["chosen"] = True
            steps.append(step)
            break
        pl = new_problem(cam, p0.th, list(zip(p0.R, p0.t)), True, p0)
        pl.solve(estimate=est)
        frms = pl.lens_field_rms()
        lr_f = float(2 * (pl.loglik() - p0.loglik()))
        fsig = bool(lr_f > lr_thresh and frms > rms_thresh)
        step.update(lr_field=lr_f, field_rms_px=frms, s_L_px=float(np.sqrt(pl.s2_L)), field_sig=fsig)
        if verbose:
            print(f"  {cam.label():24s} residual field LR {lr_f:10.2f}  field RMS {frms:.4f}px  significant {fsig}")
        steps.append(step)
        if fsig and idx + 1 < len(ladder):
            prev = p0
            continue
        if fsig:  # residual field still significant at the end of the ladder: last model + residual field
            chosen = pl
            step["note"] = "lens residual field significant even for the most complex model: field kept in the result"
        else:
            chosen = p0
        step["chosen"] = True
        break
    res = chosen.summary()
    sep = dg.separation(chosen) if use_board else dict(vif={}, rho=None)
    res.update(dict(family=family, init_rms_px=rms0, hierarchy=steps, separation=sep,
                    tilts_deg=dg.tilts_deg(chosen), warnings=dg.warnings(chosen, sep)))
    res["mapping_unc"] = dg.mapping_uncertainty(chosen)
    return res, chosen
