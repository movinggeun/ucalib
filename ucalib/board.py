"""Checkerboard geometry and the board bend model.

Board coordinates follow the OpenCV convention: the first corner is the origin, x along the columns, y along the rows, row-major order.
The bend is an error field attached to the board.
- Out-of-plane bend: polynomial modes (bowl, 2 saddles, 4 of degree 3, 5 of degree 4). Degrees 0 and 1 cannot be
  distinguished from the pose (gauge) and are removed by orthogonalisation.
- In-plane print error: aspect-ratio difference (aspect) and shear. Translation, rotation and
  isotropic scale are absorbed by the pose and the distance (gauge) and are removed.
The modes are orthogonal on the corner grid and normalised so that a coefficient of 1 is an RMS displacement of 1 mm.
"""
import numpy as np

OUT_NAMES = {
    2: ["bowl", "saddle_pm", "saddle_xy"],
    3: ["x3", "x2y", "xy2", "y3"],
    4: ["x4", "x3y", "x2y2", "xy3", "y4"],
}


def _out_monomials(xn, yn, deg):
    cols = [np.ones_like(xn), xn, yn, xn ** 2 + yn ** 2, xn ** 2 - yn ** 2, xn * yn]
    if deg >= 3:
        cols += [xn ** 3, xn ** 2 * yn, xn * yn ** 2, yn ** 3]
    if deg >= 4:
        cols += [xn ** 4, xn ** 3 * yn, xn ** 2 * yn ** 2, xn * yn ** 3, yn ** 4]
    return np.stack(cols, axis=1)


def _in_fields(xn, yn):
    """Candidate in-plane fields (2N x 6): 2 translations, rotation, isotropic scale, aspect, shear."""
    z, o = np.zeros_like(xn), np.ones_like(xn)
    cols = [(o, z), (z, o), (-yn, xn), (xn, yn), (xn, -yn), (yn, xn)]
    return np.stack([np.stack(c, axis=1).ravel() for c in cols], axis=1)


def _out_monomials_grad(xn, yn, deg):
    """Partial derivatives of _out_monomials with respect to (x~, y~). (G, 15, 2)"""
    z, o = np.zeros_like(xn), np.ones_like(xn)
    gx = [z, o, z, 2 * xn, 2 * xn, yn]
    gy = [z, z, o, 2 * yn, -2 * yn, xn]
    if deg >= 3:
        gx += [3 * xn ** 2, 2 * xn * yn, yn ** 2, z]
        gy += [z, xn ** 2, 2 * xn * yn, 3 * yn ** 2]
    if deg >= 4:
        gx += [4 * xn ** 3, 3 * xn ** 2 * yn, 2 * xn * yn ** 2, yn ** 3, z]
        gy += [z, xn ** 3, 2 * xn ** 2 * yn, 3 * xn * yn ** 2, 4 * yn ** 3]
    return np.stack([np.stack(gx, axis=1), np.stack(gy, axis=1)], axis=2)


def _poly_basis(xn, yn, deg):
    """All monomials of (x~, y~) up to degree deg and their partial derivatives. (G, K), (G, K), (G, K)"""
    cols, dx, dy = [], [], []
    for d in range(deg + 1):
        for j in range(d + 1):
            i = d - j
            cols.append(xn ** i * yn ** j)
            dx.append(i * xn ** max(i - 1, 0) * yn ** j if i > 0 else np.zeros_like(xn))
            dy.append(j * xn ** i * yn ** max(j - 1, 0) if j > 0 else np.zeros_like(xn))
    return np.stack(cols, 1), np.stack(dx, 1), np.stack(dy, 1)


class Board:
    def __init__(self, nx, ny, square, deg_out=4, inplane=True, inextensible=True):
        """inextensible=True (default): the board is an inextensible sheet, and the in-plane displacement caused by the out-of-plane bend
        (sideways shift of the corners) is computed from the mode coefficients (no new unknowns). False: corners move out of plane only."""
        self.nx, self.ny, self.square = nx, ny, float(square)
        jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
        self.xy = np.stack([jj.ravel() * square, ii.ravel() * square], axis=1).astype(float)
        self.N = nx * ny
        self.center = self.xy.mean(axis=0)
        d = self.xy - self.center
        self.scale = float(np.sqrt((d ** 2).sum(axis=1).max()))  # half-diagonal length
        self.deg_out = deg_out
        self.inplane = inplane

        # out-of-plane modes: QR with the gauge (1, x, y) first, the rest orthogonalised in turn
        V = _out_monomials(d[:, 0] / self.scale, d[:, 1] / self.scale, deg_out)
        Q, R = np.linalg.qr(V)
        sgn = np.sign(np.diag(R))
        Q, R = Q * sgn, R * sgn[:, None]
        rms_scale = 1e-3 * np.sqrt(self.N)  # unit vector -> RMS 1 mm
        self._C_out = np.linalg.inv(R)[:, 3:] * rms_scale  # monomial coefficients -> modes
        self.B_out = Q[:, 3:] * rms_scale  # (N, n_out) [m]
        self.out_names = sum([OUT_NAMES[k] for k in range(2, deg_out + 1)], [])

        if inplane:
            Vi = _in_fields(d[:, 0] / self.scale, d[:, 1] / self.scale)
            Qi, Ri = np.linalg.qr(Vi)
            sgn = np.sign(np.diag(Ri))
            Qi, Ri = Qi * sgn, Ri * sgn[:, None]
            self._C_in = np.linalg.inv(Ri)[:, 4:] * 1e-3 * np.sqrt(self.N)
            self.B_in = (Qi[:, 4:] * 1e-3 * np.sqrt(self.N)).reshape(self.N, 2, 2)
            self.in_names = ["aspect", "shear"]
        else:
            self._C_in = np.zeros((6, 0))
            self.B_in = np.zeros((self.N, 2, 0))
            self.in_names = []
        self.names = self.out_names + self.in_names
        self.n_out = len(self.out_names)
        self.nb = len(self.names)

        # derivative of the board points with respect to the coefficients (linear part is constant)
        D = np.zeros((self.N, 3, self.nb))
        D[:, 2, : self.n_out] = self.B_out
        D[:, :2, self.n_out :] = self.B_in
        self.dP = D
        self.inextensible = inextensible
        self.U2 = None
        if inextensible:
            self._build_inextensible()

    # ---- inextensible sheet: in-plane displacement caused by the out-of-plane bend
    def _build_inextensible(self, deg_u=7, grid=48):
        """For the height field z = sum_p b_p phi_p, find the in-plane displacement u that minimises the integral of the squared membrane
        strain (von Karman) eps = sym(grad u) + 1/2 grad z grad z^T. Since z is linear in b, u = sum_pq b_p b_q U_pq, and the field U_pq of every
        mode pair (p, q) is solved once on a grid over the board and stored as polynomial coefficients (evaluable anywhere). Developable shapes
        such as a cylinder give zero strain and preserve arc lengths (corner distances); shapes that require stretching, such as a bowl or a
        saddle, give the least-stretching displacement. Units: b = mode coefficients (RMS 1 mm = 1), U_pq in m. The isotropic scale component is
        physical and kept; only the translation and rotation seen on the corner grid (gauge shared with the pose) are removed."""
        s = self.scale
        hx, hy = 0.5 * self.square, 0.5 * self.square  # the sheet extends half a square beyond the corner grid
        gx = np.linspace(-hx, (self.nx - 1) * self.square + hx, grid)
        gy = np.linspace(-hy, (self.ny - 1) * self.square + hy, grid)
        GX, GY = np.meshgrid(gx, gy)
        xn, yn = (GX.ravel() - self.center[0]) / s, (GY.ravel() - self.center[1]) / s
        G = len(xn)
        # physical gradients of the modes (G, n_out, 2): d phi_p / dx = (1/s) dM/dx~ C_out
        Mg = _out_monomials_grad(xn, yn, self.deg_out)  # (G, 15, 2)
        gphi = np.einsum("gmk,mp->gpk", Mg, self._C_out) / s
        # in-plane displacement basis (two components) and strain operator A: coefficients -> [eps_xx, eps_yy, sqrt2 eps_xy] (3G, 2K)
        Pb, Px, Py = _poly_basis(xn, yn, deg_u)
        K = Px.shape[1]
        A = np.zeros((3 * G, 2 * K))
        A[0:G, :K] = Px / s
        A[G:2 * G, K:] = Py / s
        A[2 * G:, :K] = Py / s / np.sqrt(2)
        A[2 * G:, K:] = Px / s / np.sqrt(2)
        n = self.n_out
        pairs = [(p, q) for p in range(n) for q in range(p, n)]
        Lrhs = np.zeros((3 * G, len(pairs)))
        for k, (p, q) in enumerate(pairs):
            ax, ay = gphi[:, p, 0], gphi[:, p, 1]
            bx, by = gphi[:, q, 0], gphi[:, q, 1]
            exx, eyy, exy = ax * bx, ay * by, 0.5 * (ax * by + ay * bx)  # sym(grad phi_p grad phi_q^T)
            # u = sum_{p,q} b_p b_q U_pq (sum over all ordered pairs) and U_pq = U_qp, so each ordered pair carries 1/2 sym(...)
            Lrhs[:, k] = -0.5 * np.concatenate([exx, eyy, np.sqrt(2) * exy])
        C, *_ = np.linalg.lstsq(A, Lrhs, rcond=None)  # (2K, pairs)
            # remove the translation and rotation components on the corner grid from the polynomial coefficients (terms 1, x~, y~ of the basis)
        d = (self.xy - self.center) / s
        Pc, _, _ = _poly_basis(d[:, 0], d[:, 1], deg_u)
        gauge = np.stack([np.stack([np.ones(self.N), np.zeros(self.N)], 1).ravel(),
                          np.stack([np.zeros(self.N), np.ones(self.N)], 1).ravel(),
                          np.stack([-d[:, 1], d[:, 0]], 1).ravel()], 1)
        idx_1, idx_x, idx_y = 0, 1, 2  # _poly_basis order: 1, x~, y~, ...
        for k in range(len(pairs)):
            v = np.stack([Pc @ C[:K, k], Pc @ C[K:, k]], 1).ravel()
            g = np.linalg.lstsq(gauge, v, rcond=None)[0]
            C[idx_1, k] -= g[0]
            C[K + idx_1, k] -= g[1]
            C[idx_y, k] += g[2]       # y~ term of u_x: -(-y~) g2
            C[K + idx_x, k] -= g[2]   # x~ term of u_y
        self._inext = dict(C=C, K=K, deg_u=deg_u, pairs=pairs)
        # for the exact (finite strain) solution: basis derivatives and mode gradients on a coarse grid, corner basis, gauge basis
        ge = max(grid // 2, 24)
        gx2, gy2 = np.linspace(gx[0], gx[-1], ge), np.linspace(gy[0], gy[-1], ge)
        GX2, GY2 = np.meshgrid(gx2, gy2)
        xn2, yn2 = (GX2.ravel() - self.center[0]) / s, (GY2.ravel() - self.center[1]) / s
        _, Px2, Py2 = _poly_basis(xn2, yn2, deg_u)
        Mg2 = _out_monomials_grad(xn2, yn2, self.deg_out)
        self._inext.update(Ux=Px2 / s, Uy=Py2 / s, gphi=np.einsum("gmk,mp->gpk", Mg2, self._C_out) / s, Pc=Pc, gauge=gauge,
                           idx=(idx_1, idx_x, idx_y), cache_key=None, cache=None)
        U2 = np.zeros((n, n, self.N, 2))
        for k, (p, q) in enumerate(pairs):
            v = np.stack([Pc @ C[:K, k], Pc @ C[K:, k]], 1)
            U2[p, q] = v
            U2[q, p] = v
        self.U2 = U2
        self._inext_fit_rms = float(np.sqrt(np.mean((A @ C - Lrhs) ** 2)))

    def _inext_solve(self, b, exact=True, iters=4):
        """Polynomial coefficients c (2K,) of the in-plane displacement for the out-of-plane coefficients b_out, and dc/db_out (2K, 12).
        exact=False: second-order (von Karman) approximation u = sum b_p b_q U_pq (closed form). exact=True (default): minimise the sum of squares
        of the finite Green-Lagrange strain E = 1/2[(I + grad u)^T (I + grad u) + grad z grad z^T - I] by Gauss-Newton from the second-order solution.
        For bends with large slopes (board wrapped on a drum, slope 0.8) the second-order approximation overestimates the displacement by 3 %.
        The derivative follows from the implicit function theorem. Repeated calls with the same b reuse the result."""
        I = self._inext
        bo = np.asarray(b[: self.n_out], float)
        key = (bo.tobytes(), bool(exact))
        if I["cache_key"] == key:
            return I["cache"]
        K = I["K"]
        coef = np.array([bo[p] * bo[q] * (1.0 if p == q else 2.0) for (p, q) in I["pairs"]])
        c = I["C"] @ coef                                   # second-order solution
        # dc/db (second-order solution): c = C coef, d coef_k / d b_r
        dcoef = np.zeros((len(I["pairs"]), self.n_out))
        for k, (p, q) in enumerate(I["pairs"]):
            if p == q:
                dcoef[k, p] = 2 * bo[p]
            else:
                dcoef[k, p] += 2 * bo[q]
                dcoef[k, q] += 2 * bo[p]
        Jc_b = I["C"] @ dcoef                                # (2K, 12)
        if exact and np.any(bo != 0):
            Ux, Uy, gphi = I["Ux"], I["Uy"], I["gphi"]
            zx, zy = gphi[:, :, 0] @ bo, gphi[:, :, 1] @ bo   # (G,)
            G = len(zx)

            def resid_jac(c):
                cx, cy = c[:K], c[K:]
                uxx, uxy, uyx, uyy = Ux @ cx, Uy @ cx, Ux @ cy, Uy @ cy
                Exx = 0.5 * ((1 + uxx) ** 2 + uyx ** 2 + zx ** 2 - 1)
                Eyy = 0.5 * (uxy ** 2 + (1 + uyy) ** 2 + zy ** 2 - 1)
                Exy = 0.5 * ((1 + uxx) * uxy + uyx * (1 + uyy) + zx * zy)
                r = np.concatenate([Exx, Eyy, np.sqrt(2) * Exy])
                J = np.zeros((3 * G, 2 * K))
                J[:G, :K] = (1 + uxx)[:, None] * Ux
                J[:G, K:] = uyx[:, None] * Ux
                J[G:2 * G, :K] = uxy[:, None] * Uy
                J[G:2 * G, K:] = (1 + uyy)[:, None] * Uy
                J[2 * G:, :K] = np.sqrt(2) * 0.5 * (uxy[:, None] * Ux + (1 + uxx)[:, None] * Uy)
                J[2 * G:, K:] = np.sqrt(2) * 0.5 * ((1 + uyy)[:, None] * Ux + uyx[:, None] * Uy)
                return r, J

            c_quad, r0 = c.copy(), resid_jac(c)[0]
            for _ in range(iters):
                r, J = resid_jac(c)
                step = np.linalg.lstsq(J, -r, rcond=None)[0]
                c = c + step
                if not np.all(np.isfinite(c)) or np.abs(step).max() < 1e-12:
                    break
            r, J = resid_jac(c)
            if not np.all(np.isfinite(c)) or r @ r > r0 @ r0:
                # for non-physical bends with slopes above 1 (cannot be an inextensible sheet) the second-order solution is kept
                I["cache_key"], I["cache"] = key, (c_quad, Jc_b)
                return c_quad, Jc_b
            # implicit differentiation (differentiate the first-order condition J^T r = 0 with respect to b): (J^T J + sum_i r_i d2r_i/dc2) dc = -J^T dr/db db.
            # dr/db_p = [zx phi_px, zy phi_py, sqrt2/2 (zx phi_py + zy phi_px)]; r is quadratic in c, so its second derivative is constant.
            Jb = np.concatenate([zx[:, None] * gphi[:, :, 0], zy[:, None] * gphi[:, :, 1],
                                 np.sqrt(2) * 0.5 * (zx[:, None] * gphi[:, :, 1] + zy[:, None] * gphi[:, :, 0])], axis=0)
            Exx, Eyy, rxy = r[:G], r[G:2 * G], r[2 * G:]
            H = J.T @ J
            H[:K, :K] += (Ux * Exx[:, None]).T @ Ux + (Uy * Eyy[:, None]).T @ Uy
            H[K:, K:] += (Ux * Exx[:, None]).T @ Ux + (Uy * Eyy[:, None]).T @ Uy
            cross = (Uy * rxy[:, None]).T @ Ux   # r_xy = sqrt2 E_xy, d2 r_xy/dcx2 = sqrt2/2 (Uy^T Ux + Ux^T Uy)
            H[:K, :K] += np.sqrt(2) * 0.5 * (cross + cross.T)
            H[K:, K:] += np.sqrt(2) * 0.5 * (cross + cross.T)
            # the gauge (2 translations, 1 rotation) is the null space of H; solve with the constraint of zero gauge component on the corner grid (KKT).
            Pc, gauge = I["Pc"], I["gauge"]
            i1, ix, iy = I["idx"]
            Pfull = np.zeros((2 * self.N, 2 * K))
            Pfull[0::2, :K] = Pc
            Pfull[1::2, K:] = Pc
            Cg = gauge.T @ Pfull                              # (3, 2K)
            KKT = np.block([[H, Cg.T], [Cg, np.zeros((3, 3))]])
            rhs = np.vstack([-(J.T @ Jb), np.zeros((3, self.n_out))])
            Jc_b = np.linalg.solve(KKT, rhs)[: 2 * K]

            def degauge(cc):
                v = np.stack([Pc @ cc[:K], Pc @ cc[K:]], 1).ravel()
                g = np.linalg.lstsq(gauge, v, rcond=None)[0]
                cc = cc.copy()
                cc[i1] -= g[0]
                cc[K + i1] -= g[1]
                cc[iy] += g[2]
                cc[K + ix] -= g[2]
                return cc

            c = degauge(c)
            Jc_b = np.stack([degauge(Jc_b[:, r_]) for r_ in range(self.n_out)], 1)
        I["cache_key"], I["cache"] = key, (c, Jc_b)
        return c, Jc_b

    def inplane_from_bend(self, b):
        """In-plane displacement (N, 2) [m] of the corners caused by the out-of-plane coefficients (inextensible sheet)."""
        if self.U2 is None:
            return np.zeros((self.N, 2))
        c, _ = self._inext_solve(b)
        K, Pc = self._inext["K"], self._inext["Pc"]
        return np.stack([Pc @ c[:K], Pc @ c[K:]], 1)

    def inplane_poly(self, b):
        """Two 2-D polynomial coefficient arrays (deg_u+1, deg_u+1) (u_x, u_y) [m] in normalised coordinates (x~, y~), numpy polyval2d format."""
        I = self._inext
        c, _ = self._inext_solve(b)
        deg, K = I["deg_u"], I["K"]
        cx, cy = np.zeros((deg + 1, deg + 1)), np.zeros((deg + 1, deg + 1))
        k = 0
        for d in range(deg + 1):
            for j in range(d + 1):
                i = d - j
                cx[i, j], cy[i, j] = c[k], c[K + k]
                k += 1
        return cx, cy

    def fast_inplane_fn(self, b, step=0.5e-3, margin=None):
        """in_fn(x, y) -> (dx, dy) [m]: bend-induced in-plane displacement at any physical position (rendering).
        The polynomial is evaluated once on a grid (spacing step) around the board (margin, default 2 squares) and interpolated bilinearly (error below 1e-6 mm)."""
        if self.U2 is None:
            return lambda x, y: (np.zeros_like(np.asarray(x, float)), np.zeros_like(np.asarray(x, float)))
        from numpy.polynomial.polynomial import polyval2d
        cx, cy = self.inplane_poly(b)
        c0, c1, sc = self.center[0], self.center[1], self.scale
        margin = 2 * self.square if margin is None else margin
        x_lo, x_hi = -margin, (self.nx - 1) * self.square + margin
        y_lo, y_hi = -margin, (self.ny - 1) * self.square + margin
        gx = np.arange(x_lo, x_hi + step, step)
        gy = np.arange(y_lo, y_hi + step, step)
        GX, GY = np.meshgrid(gx, gy)
        xn, yn = (GX - c0) / sc, (GY - c1) / sc
        UX, UY = polyval2d(xn, yn, cx), polyval2d(xn, yn, cy)
        nxg, nyg = len(gx), len(gy)

        def in_fn(x, y):
            xq, yq = np.asarray(x, float), np.asarray(y, float)
            bad = ~(np.isfinite(xq) & np.isfinite(yq))   # NaN/inf positions (diverged rays in the renderer) pass through as NaN
            fx = np.clip(np.nan_to_num((xq - x_lo) / step, nan=0.0, posinf=0.0, neginf=0.0), 0, nxg - 1.000001)
            fy = np.clip(np.nan_to_num((yq - y_lo) / step, nan=0.0, posinf=0.0, neginf=0.0), 0, nyg - 1.000001)
            i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
            tx, ty = fx - i0, fy - j0
            w00, w10, w01, w11 = (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty
            ux = w00 * UX[j0, i0] + w10 * UX[j0, i0 + 1] + w01 * UX[j0 + 1, i0] + w11 * UX[j0 + 1, i0 + 1]
            uy = w00 * UY[j0, i0] + w10 * UY[j0, i0 + 1] + w01 * UY[j0 + 1, i0] + w11 * UY[j0 + 1, i0 + 1]
            if np.any(bad):
                ux, uy = np.where(bad, np.nan, ux), np.where(bad, np.nan, uy)
            return ux, uy

        return in_fn

    def inplane_from_bend_at(self, xy, b):
        """The same in-plane displacement (M, 2) [m] at arbitrary physical positions xy [m] (M, 2) (rendering and ground truth)."""
        xy = np.atleast_2d(np.asarray(xy, float))
        if self.U2 is None:
            return np.zeros_like(xy)
        from numpy.polynomial.polynomial import polyval2d
        cx, cy = self.inplane_poly(b)
        d = (xy - self.center) / self.scale
        return np.stack([polyval2d(d[:, 0], d[:, 1], cx), polyval2d(d[:, 0], d[:, 1], cy)], 1)

    def points(self, b=None):
        P = np.zeros((self.N, 3))
        P[:, :2] = self.xy
        if b is not None and len(b):
            P += self.dP @ b
            if self.U2 is not None:
                P[:, :2] += self.inplane_from_bend(b)
        return P

    def jac_points(self, b=None):
        """Derivative of the corner positions with respect to the coefficients b (N, 3, nb). For an inextensible sheet the derivative of the second-order term is added."""
        if self.U2 is None or b is None or not len(b):
            return self.dP
        J = self.dP.copy()
        _, Jc_b = self._inext_solve(b)
        K, Pc = self._inext["K"], self._inext["Pc"]
        J[:, 0, : self.n_out] += Pc @ Jc_b[:K]
        J[:, 1, : self.n_out] += Pc @ Jc_b[K:]
        return J

    # ---- evaluation of the bend at arbitrary positions (rendering and ground-truth comparison)
    def eval_out(self, xy, b):
        d = (np.atleast_2d(xy) - self.center) / self.scale
        M = _out_monomials(d[:, 0], d[:, 1], self.deg_out)
        return M @ (self._C_out @ b[: self.n_out])

    def eval_in(self, xy, b):
        if not self.inplane:
            return np.zeros_like(np.atleast_2d(xy), dtype=float)
        d = (np.atleast_2d(xy) - self.center) / self.scale
        n = d.shape[0]
        out = np.zeros((n, 2))
        z, o = np.zeros(n), np.ones(n)
        cols = [(o, z), (z, o), (-d[:, 1], d[:, 0]), (d[:, 0], d[:, 1]), (d[:, 0], -d[:, 1]), (d[:, 1], d[:, 0])]
        coef = self._C_in @ b[self.n_out :]
        for c, (fx, fy) in zip(coef, cols):
            out[:, 0] += c * fx
            out[:, 1] += c * fy
        return out

    # ---- fast evaluation for rendering: monomial coefficients built once, summed with array operations
    def fast_eval_fn(self, b):
        c_out = self._C_out @ b[: self.n_out]
        c_in = self._C_in @ b[self.n_out :] if self.inplane else np.zeros(6)
        cx, cy, s = self.center[0], self.center[1], self.scale
        deg = self.deg_out

        def w_fn(x, y):
            xn, yn = (x - cx) / s, (y - cy) / s
            x2, y2, xy = xn * xn, yn * yn, xn * yn
            w = c_out[0] + c_out[1] * xn + c_out[2] * yn + c_out[3] * (x2 + y2) + c_out[4] * (x2 - y2) + c_out[5] * xy
            if deg >= 3:
                w = w + xn * (c_out[6] * x2 + c_out[7] * xy) + yn * (c_out[8] * xy + c_out[9] * y2)
            if deg >= 4:
                w = w + x2 * (c_out[10] * x2 + c_out[11] * xy + c_out[12] * y2) + y2 * (c_out[13] * xy + c_out[14] * y2)
            return w

        def in_fn(x, y):
            xn, yn = (x - cx) / s, (y - cy) / s
            dx = c_in[0] - c_in[2] * yn + (c_in[3] + c_in[4]) * xn + c_in[5] * yn
            dy = c_in[1] + c_in[2] * xn + (c_in[3] - c_in[4]) * yn + c_in[5] * xn
            return dx, dy

        return w_fn, in_fn

    # ---- project a physically defined bend onto the mode coefficients
    def coeffs_from_shape(self, w_fn=None, inplane_fn=None):
        """Project w_fn(x, y) -> out-of-plane displacement [m] and inplane_fn(x, y) -> (N,2) in-plane displacement [m] onto the mode coefficients."""
        b = np.zeros(self.nb)
        if w_fn is not None:
            w = w_fn(self.xy[:, 0], self.xy[:, 1])
            b[: self.n_out] = np.linalg.lstsq(self.B_out, w, rcond=None)[0]
        if inplane_fn is not None and self.inplane:
            u = inplane_fn(self.xy[:, 0], self.xy[:, 1]).ravel()
            b[self.n_out :] = np.linalg.lstsq(self.B_in.reshape(-1, 2), u, rcond=None)[0]
        return b

    def bowl_sag_mm(self, b):
        """Height difference [mm] between the board centre and the farthest corner for the bowl mode alone."""
        bb = np.zeros(self.nb)
        bb[0] = b[0]
        w = self.B_out @ bb[: self.n_out]
        d2 = ((self.xy - self.center) ** 2).sum(axis=1)
        return float((w[np.argmax(d2)] - w[np.argmin(d2)]) * 1e3)

    def object_points(self):
        return np.hstack([self.xy, np.zeros((self.N, 1))]).astype(np.float32)
