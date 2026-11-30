"""Estimator based on bundle adjustment.

Observation model (image i, corner j):
    u_ij = pi(theta, R_i P_j(b) + t_i) + L(pi(.)) z + e_ij,   e_ij ~ N(0, s2_c * Sigma_ij)
    b ~ N(0, s2_b I)   : bend attached to the board (mode coefficients, RMS mm)
    z ~ N(0, s2_L I)   : image-fixed lens residual field (basis coefficients, RMS px; not used by the paper's method)
Levels:
    detection noise Sigma_ij (corner covariance shape) -> board shape b (and residual field z) -> variance components
    (s2_c, s2_b, s2_L) estimated from the data (VCE).
"""
import numpy as np


def _fe_flags():
    import cv2

    g = lambda n: getattr(cv2.fisheye, n, None) or getattr(cv2, n)
    return g("CALIB_RECOMPUTE_EXTRINSIC") | g("CALIB_FIX_SKEW") | g("CALIB_USE_INTRINSIC_GUESS")

from .cameras import rodrigues, skew
from .lensfield import LensField


def huber_consistency(k):
    """E[w(m) m^2] / E[m^2] for m ~ chi_2 and the Huber weight w = min(1, k/m): the factor by which Huber weighting shrinks the
    expected weighted squared residual of Gaussian noise. 1 when no robust weighting."""
    if not k:
        return 1.0
    from scipy.special import erfc

    return float(1.0 - np.exp(-k * k / 2.0) + 0.5 * k * np.sqrt(np.pi / 2.0) * erfc(k / np.sqrt(2.0)))


def safe_inv(N, floor=1e-14):
    """Inverse with a floor on the eigenvalues after column normalisation.

    A pseudo-inverse (small eigenvalues cut to zero) sets the variance of nearly degenerate directions to zero and
    underestimates the uncertainty when the parameters are not identifiable (e.g. frontal views). With a floor, the variance
    in those directions comes out very large.
    """
    d = np.sqrt(np.clip(np.diag(N), 1e-300, None))
    Ns = N / d[:, None] / d[None, :]
    w, V = np.linalg.eigh((Ns + Ns.T) / 2)
    w = np.maximum(w, floor * max(w.max(), 1e-300))
    return ((V / w) @ V.T) / d[:, None] / d[None, :]


class Observation:
    def __init__(self, uv, cov, ids=None, name=""):
        self.uv = np.asarray(uv, float)
        self.cov = np.asarray(cov, float)
        self.ids = np.arange(len(uv)) if ids is None else np.asarray(ids)
        self.name = name


class Problem:
    def __init__(self, cam, board, obs, size, th0, poses0, use_board=True, use_lens=True, lens_deg=4,
                 robust=1.0, s2_b0=0.3 ** 2, s2_L0=0.05 ** 2, valid_fn=None, fix=(), s2_c0=None, inplane_prior=None):
        self.cam, self.board, self.obs, self.size = cam, board, obs, size
        self.th = np.array(th0, float)
        self.R = [np.array(R, float) for R, _ in poses0]
        self.t = [np.array(t, float) for _, t in poses0]
        self.use_board, self.use_lens = use_board, use_lens
        self.lens_deg, self.robust, self.valid_fn = lens_deg, robust, valid_fn
        self.nb = board.nb if use_board else 0
        self.b = np.zeros(self.nb)
        self.s2_c, self.s2_b, self.s2_L = 1.0, s2_b0, s2_L0
        # prior width of the print-scale modes (aspect, shear). None (default) = shared s2_b with the bend modes (N(0, s_b^2 I_14) of the paper).
        # "vce" = separate variance component s2_in for the print-scale modes, a number [mm] = fixed at that value (experiments).
        # Background: the aspect mode nearly coincides with the aspect ratio of the focal lengths, so a shared prior that widens on a
        # bent board loosens the print-scale modes as well.
        self.in_idx = np.arange(board.n_out, board.nb) if (use_board and getattr(board, "inplane", False)) else np.arange(0)
        self.s2_in, self.s2_in_fixed = None, False
        if inplane_prior is not None and len(self.in_idx):
            self.s2_in = float(s2_b0) if inplane_prior == "vce" else float(inplane_prior) ** 2
            self.s2_in_fixed = inplane_prior != "vce"
        self.fix = set(fix)  # names of intrinsic parameters to keep fixed
        self.lf = None
        self.z = np.zeros(0)
        if use_lens:
            self._rebuild_lens()
        # inverse square root of the corner covariances (whitening matrices)
        self.Lw = []
        for o in obs:
            Si = np.linalg.inv(o.cov)
            self.Lw.append(np.linalg.cholesky(Si).transpose(0, 2, 1))  # L^T L = Sigma^-1
        self.history = []
        # start value of the corner scale. None (default): set from the residuals at the first call of solve() (_start_scale),
        # so that the computation does not depend on the overall size of the corner covariances (absorbed by s_c).
        # Earlier experiments started at 1 (environment variable UCALIB_SC_INIT1=1 or s2_c0=1.0).
        import os as _os
        self.s2_c_auto = s2_c0 is None and _os.environ.get("UCALIB_SC_INIT1") != "1"
        if s2_c0 is not None:
            self.s2_c = float(s2_c0)
        self._sc_started = False

    def _start_scale(self):
        """Start value of the corner scale: from the median of the squared covariance-normalised residual distances m^2 at the current solution.

        For a 2-D normal distribution the median of m^2 is 2 ln 2 * s_c^2; the median is not pulled by a few large errors.
        """
        old = self.s2_c
        self.s2_c = 1.0
        _, _, _, maha = self.build(with_jac=False, weights=[np.ones(len(o.uv)) for o in self.obs])
        m2 = np.concatenate(maha) ** 2
        v = float(np.median(m2) / (2.0 * np.log(2.0)))
        self.s2_c = v if np.isfinite(v) and v > 0 else old

    # ------------------------------------------------------------ layout
    @property
    def k(self):
        return self.cam.n

    @property
    def nz(self):
        return len(self.z)

    def layout(self):
        n_img = len(self.obs)
        i_th = np.arange(self.k)
        i_pose = self.k + np.arange(6 * n_img)
        i_b = self.k + 6 * n_img + np.arange(self.nb)
        i_z = self.k + 6 * n_img + self.nb + np.arange(self.nz)
        return i_th, i_pose, i_b, i_z

    def _rebuild_lens(self):
        old_lf, z_old = self.lf, (self.z if self.lf is not None else None)
        self.lf = LensField(self.cam, self.th, self.size, deg=self.lens_deg, valid_fn=self.valid_fn)
        if old_lf is not None and z_old is not None and len(z_old):  # carry the same field over to the new basis
            field_old = old_lf.field(self.lf.grid_uv, z_old)
            B = self.lf.basis(self.lf.grid_uv).reshape(-1, self.lf.nz)
            self.z = np.linalg.lstsq(B, field_old.ravel(), rcond=None)[0]
        else:
            self.z = np.zeros(self.lf.nz)

    # ------------------------------------------------------------ prediction
    def predict(self, i, th=None, R=None, t=None, b=None, z=None):
        th = self.th if th is None else th
        R = self.R[i] if R is None else R
        t = self.t[i] if t is None else t
        b = self.b if b is None else b
        o = self.obs[i]
        Pb = self.board.points(b if self.nb else None)[o.ids]
        Pc = Pb @ R.T + t
        uv = self.cam.project(th, Pc)
        if self.use_lens and self.nz:
            uv = uv + self.lf.field(uv, self.z if z is None else z)
        return uv, Pc, Pb

    # ------------------------------------------------------------ residuals and Jacobian
    def build(self, with_jac=True, weights=None):
        i_th, i_pose, i_b, i_z = self.layout()
        npar = self.k + 6 * len(self.obs) + self.nb + self.nz
        rows_r, rows_J, groups = [], [], []
        sc = 1.0 / np.sqrt(self.s2_c)
        maha = []
        for i, o in enumerate(self.obs):
            uv, Pc, Pb = self.predict(i)
            res = o.uv - uv  # (n,2)
            wr = np.einsum("nij,nj->ni", self.Lw[i], res) * sc
            m = np.linalg.norm(wr, axis=1)
            maha.append(m)
            if weights is not None:
                w = weights[i]
            elif self.robust:
                w = np.where(m <= self.robust, 1.0, self.robust / np.maximum(m, 1e-12))
            else:
                w = np.ones_like(m)
            sw = np.sqrt(w)
            rows_r.append((wr * sw[:, None]).ravel())
            groups.append(np.zeros(2 * len(res), int))
            if not with_jac:
                continue
            n = len(res)
            J = np.zeros((n, 2, npar))
            Jth = self.cam.jac_theta(self.th, Pc)
            Jp = self.cam.jac_point(self.th, Pc)
            J[:, :, i_th] = Jth
            c0 = self.k + 6 * i
            RPb = Pc - self.t[i]  # left-multiplied rotation perturbation: dPc = -[R Pb]x dw
            J[:, :, c0 : c0 + 3] = -np.einsum("nij,njk->nik", Jp, np.stack([skew(p) for p in RPb]))
            J[:, :, c0 + 3 : c0 + 6] = Jp
            if self.nb:
                dPb = self.board.jac_points(self.b)[o.ids] if hasattr(self.board, "jac_points") else self.board.dP[o.ids]  # (n,3,nb)
                J[:, :, i_b] = np.einsum("nij,jk,nkl->nil", Jp, self.R[i], dPb)
            if self.nz:
                J[:, :, i_z] = self.lf.basis(uv)
            Jw = np.einsum("nij,njk->nik", self.Lw[i], J) * sc * sw[:, None, None]
            for name in self.fix:
                Jw[:, :, self.cam.param_names.index(name)] = 0.0
            rows_J.append(Jw.reshape(2 * n, npar))
        # prior (pseudo-observations)
        if self.nb:
            if self.s2_in is None:
                sd_b = np.sqrt(self.s2_b)
            else:   # separate prior width for the print-scale modes
                sd_b = np.full(self.nb, np.sqrt(self.s2_b))
                sd_b[self.in_idx] = np.sqrt(self.s2_in)
            rows_r.append(-self.b / sd_b)
            groups.append(np.full(self.nb, 1))
            if with_jac:
                Jb = np.zeros((self.nb, npar))
                Jb[:, i_b] = np.eye(self.nb) / sd_b
                rows_J.append(Jb)
        if self.nz:
            rows_r.append(-self.z / np.sqrt(self.s2_L))
            groups.append(np.full(self.nz, 2))
            if with_jac:
                Jz = np.zeros((self.nz, npar))
                Jz[:, i_z] = np.eye(self.nz) / np.sqrt(self.s2_L)
                rows_J.append(Jz)
        r = np.concatenate(rows_r)
        g = np.concatenate(groups)
        J = np.vstack(rows_J) if with_jac else None
        return r, J, g, maha

    def apply(self, d):
        i_th, i_pose, i_b, i_z = self.layout()
        self.th = self.th + d[i_th]
        for i in range(len(self.obs)):
            c0 = self.k + 6 * i
            self.R[i] = rodrigues(d[c0 : c0 + 3]) @ self.R[i]
            self.t[i] = self.t[i] + d[c0 + 3 : c0 + 6]
        if self.nb:
            self.b = self.b + d[i_b]
        if self.nz:
            self.z = self.z + d[i_z]

    def snapshot(self):
        return (self.th.copy(), [R.copy() for R in self.R], [t.copy() for t in self.t], self.b.copy(), self.z.copy())

    def restore(self, s):
        self.th, self.R, self.t, self.b, self.z = s[0].copy(), [R.copy() for R in s[1]], [t.copy() for t in s[2]], s[3].copy(), s[4].copy()

    # ------------------------------------------------------------ Gauss-Newton (LM)
    def gn(self, max_iter=50, tol=1e-10, verbose=False):
        lam = 1e-4
        r, J, g, _ = self.build()
        cost = r @ r
        for it in range(max_iter):
            N = J.T @ J
            rhs = J.T @ r
            D = np.diag(N).copy()
            D[D <= 0] = 1.0
            improved = False
            for _ in range(12):
                try:
                    d = np.linalg.solve(N + lam * np.diag(D), rhs)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                snap = self.snapshot()
                self.apply(d)
                r2, _, _, _ = self.build(with_jac=False)
                c2 = r2 @ r2
                if c2 < cost:
                    improved = True
                    break
                self.restore(snap)
                lam *= 10
            if not improved:
                break
            rel = (cost - c2) / max(cost, 1e-300)
            cost = c2
            lam = max(lam * 0.2, 1e-9)
            r, J, g, _ = self.build()
            if verbose:
                print(f"    gn {it}: cost {cost:.6g} rel {rel:.2e}")
            if rel < tol:
                break
        return cost

    # ------------------------------------------------------------ variance component estimation (VCE)
    def solve(self, max_outer=40, tol=1e-3, verbose=False, estimate=("c", "b", "L")):
        if self.s2_c_auto and not self._sc_started and "c" in estimate:
            self._start_scale()
        self._sc_started = True
        for outer in range(max_outer):
            if self.use_lens and outer > 0:
                self._rebuild_lens()
            self.gn()
            r, J, g, maha = self.build()
            N = J.T @ J
            Ninv = safe_inv(N)
            old = (self.s2_c, self.s2_b, self.s2_L)
            # corners: Forstner update s2 <- s2 * Omega / redundancy
            mc = g == 0
            Jc = J[mc]
            red_c = mc.sum() - np.einsum("ij,ji->", Ninv, Jc.T @ Jc)
            if "c" in estimate:
                # With Huber weights the weighted residual sum of squares is reduced by a factor c(k) < 1 even for normal noise (2-D residual size m ~ chi_2:
                # E[w(m) m^2]/E[m^2] = 1 - exp(-k^2/2) + (k/2) sqrt(pi/2) erfc(k/sqrt 2)); dividing by it makes the scale estimate consistent.
                # c = 0.994 at k = 3 but 0.592 at k = 1; without the correction s2_c would converge to 0.38 times its value for normal noise.
                self.s2_c = self.s2_c * float(r[mc] @ r[mc]) / max(red_c, 1.0) / huber_consistency(self.robust)
            i_th, i_pose, i_b, i_z = self.layout()
            def upd(x, idx, s2):
                # MacKay/Forstner update s2 = |x|^2 / gamma, gamma = number of well-determined effective parameters.
                # if gamma is too small, the EM update is used instead (always positive, slower but stable).
                tr = np.trace(Ninv[np.ix_(idx, idx)])
                gam = len(idx) - tr / s2
                if gam > 0.5:
                    v = (x @ x) / gam
                else:
                    v = (x @ x + tr) / len(idx)
                return float(np.clip(v, 1e-12, 1e4)), float(gam)

            old_in = self.s2_in
            if self.nb and "b" in estimate:
                if self.s2_in is None:
                    self.s2_b, self.gamma_b = upd(self.b, i_b, self.s2_b)
                else:
                    out_idx = np.setdiff1d(np.arange(self.nb), self.in_idx)
                    self.s2_b, self.gamma_b = upd(self.b[out_idx], i_b[out_idx], self.s2_b)
                    if not self.s2_in_fixed:
                        self.s2_in, self.gamma_in = upd(self.b[self.in_idx], i_b[self.in_idx], self.s2_in)
            if self.nz and "L" in estimate:
                self.s2_L, self.gamma_L = upd(self.z, i_z, self.s2_L)
            # convergence: relative change, or for very small components the absolute change of the standard deviation
            chs = [abs(self.s2_c / old[0] - 1)]
            pairs = [(self.s2_b, old[1], 1e-3), (self.s2_L, old[2], 1e-3)]
            if self.s2_in is not None and not self.s2_in_fixed:
                pairs.append((self.s2_in, old_in, 1e-3))
            for new_, old_, floor in pairs:
                if np.sqrt(max(new_, old_)) < floor:
                    chs.append(abs(np.sqrt(new_) - np.sqrt(old_)) / 1e-4 * tol)
                else:
                    chs.append(abs(new_ / old_ - 1))
            ch = max(chs)
            self.history.append(dict(outer=outer, s2_c=self.s2_c, s2_b=self.s2_b, s2_L=self.s2_L, red_c=float(red_c)))
            if verbose:
                print(f"  outer {outer}: s_c {np.sqrt(self.s2_c):.4f}  s_b {np.sqrt(self.s2_b):.4f} mm  "
                      f"s_L {np.sqrt(self.s2_L):.4f} px  change {ch:.2e}")
            if ch < tol:
                self.converged = True
                break
        else:
            self.converged = False
        self.gn()
        return self.summary()

    # ------------------------------------------------------------ results
    def covariance(self):
        r, J, g, _ = self.build()
        N = J.T @ J
        return safe_inv(N), N, J, g

    def loglik(self, weights=None):
        """Linearised marginal likelihood (Laplace), for comparing models with the same fixed effects (intrinsics, poses).
        weights: per-corner weights (e.g. the Huber weights of the model compared with) given equally to both models. None = all 1."""
        r, J, g, _ = self.build(weights=weights if weights is not None else [np.ones(len(o.uv)) for o in self.obs])
        N = J.T @ J
        sign, logdet = np.linalg.slogdet(N)
        n_c = int(np.sum(g == 0))
        ll = -0.5 * (r @ r) - 0.5 * logdet
        ll -= 0.5 * n_c * np.log(self.s2_c)
        ll -= 0.5 * sum(np.sum(np.log(np.linalg.det(o.cov))) for o in self.obs)
        if self.nb:
            if self.s2_in is None:
                ll -= 0.5 * self.nb * np.log(self.s2_b)
            else:
                n_in = len(self.in_idx)
                ll -= 0.5 * (self.nb - n_in) * np.log(self.s2_b) + 0.5 * n_in * np.log(self.s2_in)
        if self.nz:
            ll -= 0.5 * self.nz * np.log(self.s2_L)
        return float(ll)

    def lens_field_rms(self):
        if not self.nz:
            return 0.0
        f = self.lf.field(self.lf.grid_uv, self.z)
        return float(np.sqrt(np.mean(np.sum(f ** 2, axis=1))))

    def summary(self):
        C, N, J, g = self.covariance()
        i_th, i_pose, i_b, i_z = self.layout()
        rms = []
        for i, o in enumerate(self.obs):
            uv, _, _ = self.predict(i)
            rms.append(np.sum((o.uv - uv) ** 2, axis=1))
        rms = float(np.sqrt(np.mean(np.concatenate(rms))))
        return dict(
            model=self.cam.label(), param_names=self.cam.param_names, theta=self.th.tolist(),
            theta_sd=np.sqrt(np.diag(C)[i_th]).tolist(),
            board_names=self.board.names if self.nb else [], b=self.b.tolist(),
            b_sd=np.sqrt(np.diag(C)[i_b]).tolist() if self.nb else [],
            s_c=float(np.sqrt(self.s2_c)), s_b_mm=float(np.sqrt(self.s2_b)) if self.nb else 0.0,
            s_in_mm=float(np.sqrt(self.s2_in)) if self.s2_in is not None else None,
            s_L_px=float(np.sqrt(self.s2_L)) if self.nz else 0.0, lens_field_rms_px=self.lens_field_rms(),
            reproj_rms_px=rms, converged=bool(getattr(self, "converged", False)), n_images=len(self.obs),
        )


def init_from_opencv(cam, board, obs, size, family):
    """Initial values (intrinsics, poses) from OpenCV."""
    import cv2

    objp = [board.object_points()[o.ids] for o in obs]
    imgp = [o.uv.astype(np.float32).reshape(-1, 1, 2) for o in obs]
    if family == "BC":
        flags = 0
        names = cam.dist_names
        if "k3" not in names:
            flags |= cv2.CALIB_FIX_K3
        if "p1" not in names:
            flags |= cv2.CALIB_ZERO_TANGENT_DIST
        if "k2" not in names:
            flags |= cv2.CALIB_FIX_K2
        rms, K, D, rv, tv = cv2.calibrateCamera(objp, imgp, size, None, None, flags=flags)
        D = D.ravel()
        full = dict(k1=D[0], k2=D[1], p1=D[2], p2=D[3], k3=D[4] if len(D) > 4 else 0.0)
        th = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]] + [full[n] for n in names])
        poses = [(cv2.Rodrigues(r)[0], t.ravel()) for r, t in zip(rv, tv)]
        return th, poses, float(rms)
    # KB fisheye: cv2.fisheye.calibrate does not work in this OpenCV build, so the model-independent initialisation is used
    return init_generic(cam, board, obs, size)


def _pose_from_homography(xy, xn):
    import cv2

    Hm, _ = cv2.findHomography(xy.astype(np.float64), xn.astype(np.float64), 0)
    if Hm is None:
        return None
    h1, h2, h3 = Hm[:, 0], Hm[:, 1], Hm[:, 2]
    lam = 2.0 / (np.linalg.norm(h1) + np.linalg.norm(h2))
    if h3[2] * lam < 0:
        lam = -lam
    r1, r2 = lam * h1, lam * h2
    R = np.stack([r1, r2, np.cross(r1, r2)], axis=1)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return R, lam * h3


def init_generic(cam, board, obs, size, n_grid=25):
    """Model-independent initialisation: principal point at the image centre, zero distortion, 1-D search of the focal length;
    the corners are turned into rays, a plane homography gives the poses, and a flat-board bundle adjustment follows."""
    W, H = size
    f_nom = (min(W, H) / 2.0) / (np.pi / 2) if cam.family == "KB" else max(W, H)
    best = None
    for f in f_nom * np.exp(np.linspace(np.log(0.5), np.log(2.0), n_grid)):
        th = np.zeros(cam.n)
        th[:4] = [f, f, W / 2.0, H / 2.0]
        poses, cost = [], 0.0
        for o in obs:
            rays = cam.unproject(th, o.uv)
            m = rays[:, 2] > 0.2
            if m.sum() < 8:
                poses = None
                break
            xn = rays[m, :2] / rays[m, 2:3]
            ph = _pose_from_homography(board.xy[o.ids][m], xn)
            if ph is None:
                poses = None
                break
            R, t = ph
            P = board.points()[o.ids] @ R.T + t
            if np.any(P[:, 2] <= 0):
                poses = None
                break
            cost += np.sum((cam.project(th, P) - o.uv) ** 2)
            poses.append((R, t))
        if poses is not None and (best is None or cost < best[0]):
            best = (cost, th.copy(), poses)
    if best is None:
        raise RuntimeError("initialisation failed")
    _, th, poses = best
    prob = Problem(cam, board, [Observation(o.uv, np.tile(np.eye(2), (len(o.uv), 1, 1)), o.ids) for o in obs],
                   size, th, poses, use_board=False, use_lens=False, robust=None)
    prob.gn(max_iter=100)
    rms = 0.0
    for i, o in enumerate(obs):
        uv, _, _ = prob.predict(i)
        rms += np.sum((uv - o.uv) ** 2)
    rms = float(np.sqrt(rms / sum(len(o.uv) for o in obs)))
    return prob.th.copy(), list(zip(prob.R, prob.t)), rms
