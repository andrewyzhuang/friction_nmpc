"""
nmpc_solver.py
Friction-Adaptive Nonlinear Model Predictive Control (NMPC) formulated via
direct multiple shooting in CasADi and solved with IPOPT (Section II.C).
"""

import time
import numpy as np
import casadi as ca

from params import VehicleParams, NMPCParams
from vehicle_dynamics import build_frenet_dynamics_ca, ReferencePath


class FrictionAdaptiveNMPC:
    """
    Solves the OCP (Eq. 26-37) at each control step t_k:
      - States x_j in R^8: [vx, vy, r, e_y, e_psi, s, delta, Fx_cmd]
      - Inputs u_j in R^2: [ddelta, dFx_cmd]
      - Slacks eps_j in R^3: [eps_beta, eps_r, eps_e] >= 0 (for j = 1..N)
    """

    def __init__(self, vp: VehicleParams, np_cfg: NMPCParams):
        self.vp = vp
        self.cfg = np_cfg
        self.nx = 8
        self.nu = 2
        self.ns = 4
        self.N = np_cfg.N

        self._build_integrator()
        self._build_nlp()

        # Warm-start buffers
        self.prev_w = None
        self.prev_lam_x = None
        self.prev_lam_g = None
        self.prev_s_traj = None

    def _build_integrator(self):
        """Constructs F_int(x_j, u_j; p_j) via casadi.integrator() (Eq. 25)."""
        f_dyn = build_frenet_dynamics_ca(self.vp, self.cfg)
        x = ca.SX.sym("x", self.nx)
        u = ca.SX.sym("u", self.nu)
        p = ca.SX.sym("p", 2)  # [mu_hat, kappa_ref]
        p_int = ca.vertcat(u, p)

        dae = {"x": x, "p": p_int, "ode": f_dyn(x, u, p)}
        opts = {}
        if self.cfg.integrator_type == "rk":
            opts["number_of_finite_elements"] = self.cfg.rk_substeps
            self.F_int = ca.integrator("F_int", "rk", dae, 0.0, self.cfg.dt, opts)
        else:
            opts["abstol"] = 1e-6
            opts["reltol"] = 1e-6
            self.F_int = ca.integrator("F_int", "cvodes", dae, 0.0, self.cfg.dt, opts)

    def _build_nlp(self):
        """Assembles the parametric NLP (Eq. 26-37) and compiles the IPOPT solver."""
        vp, cfg, N = self.vp, self.cfg, self.N

        # Decision variables (MX for integrator graph compatibility)
        X = [ca.MX.sym(f"X_{j}", self.nx) for j in range(N + 1)]
        U = [ca.MX.sym(f"U_{j}", self.nu) for j in range(N)]
        E = [ca.MX.sym(f"E_{j}", self.ns) for j in range(1, N + 1)]  # slacks for j=1..N

        # Runtime parameters: [x0 (8), mu_hat (1), v_ref (1), kappa_ref_0..N-1 (N)]
        P_x0 = ca.MX.sym("P_x0", self.nx)
        P_mu = ca.MX.sym("P_mu", 1)
        P_vref = ca.MX.sym("P_vref", 1)
        P_kappa = ca.MX.sym("P_kappa", N)
        P = ca.vertcat(P_x0, P_mu, P_vref, P_kappa)

        # Rear-axle brush-model sideslip limit beta_max(mu_hat)
        beta_max = cfg.eta_beta * ca.atan(3.0 * P_mu * vp.Fz_r_stat / vp.Ca_r)
        # Front-axle slip-angle limit tan_af_max(mu_hat) to prevent Dugoff snowplow steering
        tan_af_max = ca.fmax(cfg.tan_af_floor, cfg.eta_af * 3.0 * P_mu * vp.Fz_f_stat / vp.Ca_f)

        W = np.array(cfg.W, dtype=float)
        W_N = np.array(cfg.W_N, dtype=float)
        z1 = np.array(cfg.z1, dtype=float)
        Z2 = np.array(cfg.Z2, dtype=float)

        J = 0
        g = []
        lbg = []
        ubg = []

        # Initial condition constraint x_0 = x_hat(t_k) (Eq. 27)
        g.append(X[0] - P_x0)
        lbg.extend([0.0] * self.nx)
        ubg.extend([0.0] * self.nx)

        for j in range(N):
            xj = X[j]
            uj = U[j]
            ej_next = E[j]  # corresponds to epsilon_{j+1}

            # Stage tracking cost: h(x_j, u_j) = [e_y, e_psi, vx, beta, delta, u1, u2]
            beta_j = xj[1] / (xj[0] + 1e-6)
            h_err = ca.vertcat(
                xj[3],          # e_y - 0
                xj[4],          # e_psi - 0
                xj[0] - P_vref, # v_x - v_ref
                beta_j,         # beta - 0
                xj[6],          # delta - 0
                uj[0],          # ddelta - 0
                uj[1],          # dFx_cmd - 0
            )
            J += ca.sum1(W * (h_err ** 2))

            # Linear-quadratic slack penalties (Eq. 26)
            J += ca.sum1(z1 * ej_next + Z2 * (ej_next ** 2))

            # Multiple-shooting dynamics continuity (Eq. 28)
            p_stage = ca.vertcat(uj, P_mu, P_kappa[j])
            x_next_pred = self.F_int(x0=xj, p=p_stage)["xf"]
            g.append(X[j + 1] - x_next_pred)
            lbg.extend([0.0] * self.nx)
            ubg.extend([0.0] * self.nx)

            # Friction-adaptive safe driving envelope at stage j+1 (Eq. 34-36)
            xn = X[j + 1]
            vx_n, vy_n, r_n, ey_n = xn[0], xn[1], xn[2], xn[3]
            eps_beta, eps_r, eps_e, eps_af = ej_next[0], ej_next[1], ej_next[2], ej_next[3]

            # (34) |vy| <= vx * (beta_max(mu) + eps_beta)
            g.append(vy_n - vx_n * (beta_max + eps_beta))
            lbg.append(-ca.inf)
            ubg.append(0.0)
            g.append(-vy_n - vx_n * (beta_max + eps_beta))
            lbg.append(-ca.inf)
            ubg.append(0.0)

            # (35) |r * vx| <= eta_r * mu * g + vx * eps_r
            g.append(r_n * vx_n - (cfg.eta_r * P_mu * vp.g + vx_n * eps_r))
            lbg.append(-ca.inf)
            ubg.append(0.0)
            g.append(-r_n * vx_n - (cfg.eta_r * P_mu * vp.g + vx_n * eps_r))
            lbg.append(-ca.inf)
            ubg.append(0.0)

            # (36) ey_min - eps_e <= ey <= ey_max + eps_e
            g.append(ey_n - eps_e - cfg.ey_max)
            lbg.append(-ca.inf)
            ubg.append(0.0)
            g.append(cfg.ey_min - eps_e - ey_n)
            lbg.append(-ca.inf)
            ubg.append(0.0)

            # (36b) Front slip-angle envelope |vyf| <= vxf * (tan_af_max(mu) + eps_af)
            delta_n = xn[6]
            cd_n = ca.cos(delta_n)
            sd_n = ca.sin(delta_n)
            vxf_n = vx_n * cd_n + (vy_n + vp.lf * r_n) * sd_n
            vyf_n = vx_n * sd_n - (vy_n + vp.lf * r_n) * cd_n
            g.append(vyf_n - vxf_n * (tan_af_max + eps_af))
            lbg.append(-ca.inf)
            ubg.append(0.0)
            g.append(-vyf_n - vxf_n * (tan_af_max + eps_af))
            lbg.append(-ca.inf)
            ubg.append(0.0)

        # Terminal cost on h_N(x_N) = [e_y, e_psi, v_x, beta, delta]
        xN = X[N]
        beta_N = xN[1] / (xN[0] + 1e-6)
        hN_err = ca.vertcat(xN[3], xN[4], xN[0] - P_vref, beta_N, xN[6])
        J += ca.sum1(W_N * (hN_err ** 2))

        # Flatten decision vector w = [X_0..X_N, U_0..U_{N-1}, E_1..E_N]
        w_list = X + U + E
        w = ca.vertcat(*w_list)

        # Variable bounds (Eq. 29-33, 37)
        # Note: state bounds start at j=1 so noise in x0 cannot cause artificial infeasibility
        lbx_x0 = [-ca.inf] * self.nx
        ubx_x0 = [ca.inf] * self.nx

        lbx_xj = [cfg.v_min, -15.0, -3.0, -10.0, -np.pi, -ca.inf, cfg.delta_min, cfg.Fx_min]
        ubx_xj = [50.0,       15.0,  3.0,  10.0,  np.pi,  ca.inf, cfg.delta_max, cfg.Fx_max]

        lbx_u = [cfg.ddelta_min, cfg.dFx_min]
        ubx_u = [cfg.ddelta_max, cfg.dFx_max]

        lbx_e = [0.0, 0.0, 0.0, 0.0]
        ubx_e = [ca.inf, ca.inf, ca.inf, ca.inf]

        self.lbx = np.array(lbx_x0 + lbx_xj * N + lbx_u * N + lbx_e * N, dtype=float)
        self.ubx = np.array(ubx_x0 + ubx_xj * N + ubx_u * N + ubx_e * N, dtype=float)
        self.lbg = np.array(lbg, dtype=float)
        self.ubg = np.array(ubg, dtype=float)

        # Index slices for warm-starting & solution extraction
        self.idx_X_end = (N + 1) * self.nx
        self.idx_U_end = self.idx_X_end + N * self.nu
        self.nw = self.idx_U_end + N * self.ns

        nlp = {"x": w, "f": J, "g": ca.vertcat(*g), "p": P}
        ipopt_opts = {
            "print_time": False,
            "ipopt.print_level": cfg.ipopt_print_level,
            "ipopt.max_iter": cfg.ipopt_max_iter,
            "ipopt.tol": cfg.ipopt_tol,
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.hessian_approximation": cfg.hessian_approx,
            "ipopt.sb": "yes",
        }
        self.solver = ca.nlpsol("nmpc_solver", "ipopt", nlp, ipopt_opts)

    def reset(self):
        self.prev_w = None
        self.prev_lam_x = None
        self.prev_lam_g = None
        self.prev_s_traj = None

    def _build_initial_guess(self, x0: np.ndarray) -> np.ndarray:
        """Time-shifted warm-start (Section II.C.3), duplicating the final stage."""
        N = self.N
        if self.prev_w is None:
            X_init = np.tile(x0, (N + 1, 1))
            for j in range(1, N + 1):
                X_init[j, 5] = x0[5] + max(x0[0], self.cfg.v_min) * j * self.cfg.dt
            U_init = np.zeros((N, self.nu))
            E_init = np.zeros((N, self.ns))
        else:
            X_prev = self.prev_w[:self.idx_X_end].reshape(N + 1, self.nx)
            U_prev = self.prev_w[self.idx_X_end:self.idx_U_end].reshape(N, self.nu)
            E_prev = self.prev_w[self.idx_U_end:].reshape(N, self.ns)

            X_init = np.vstack([X_prev[1:], X_prev[-1:]])
            X_init[0] = x0
            U_init = np.vstack([U_prev[1:], U_prev[-1:]])
            E_init = np.vstack([E_prev[1:], E_prev[-1:]])

        return np.concatenate([X_init.ravel(), U_init.ravel(), E_init.ravel()])

    def solve(
        self, x0: np.ndarray, mu_hat: float, v_ref: float, path: ReferencePath
    ) -> dict:
        """
        Solves the NMPC problem for current state x0 and estimated friction mu_hat.
        Returns optimal next-step commands (delta_1*, Fx_cmd_1*) and diagnostics.
        """
        N = self.N

        # Pre-interpolate stage curvatures from shifted prior station trajectory
        if self.prev_s_traj is not None:
            s_pred = np.concatenate([self.prev_s_traj[1:], [self.prev_s_traj[-1] + x0[0] * self.cfg.dt]])
        else:
            s_pred = x0[5] + max(x0[0], self.cfg.v_min) * self.cfg.dt * np.arange(N)

        kappa_seq = np.array([path.curvature(float(s_j)) for s_j in s_pred], dtype=float)
        p_val = np.concatenate([x0, [mu_hat, v_ref], kappa_seq])
        w0 = self._build_initial_guess(x0)

        kwargs = {
            "x0": w0,
            "lbx": self.lbx,
            "ubx": self.ubx,
            "lbg": self.lbg,
            "ubg": self.ubg,
            "p": p_val,
        }
        if self.prev_lam_x is not None and self.prev_lam_g is not None:
            kwargs["lam_x0"] = self.prev_lam_x
            kwargs["lam_g0"] = self.prev_lam_g

        t0 = time.perf_counter()
        sol = self.solver(**kwargs)
        solve_time_ms = (time.perf_counter() - t0) * 1e3

        stats = self.solver.stats()
        success = stats.get("success", False) or stats.get("return_status", "") in (
            "Solve_Succeeded",
            "Solved_To_Acceptable_Level",
        )

        w_opt = np.array(sol["x"]).ravel()
        self.prev_w = w_opt
        self.prev_lam_x = np.array(sol["lam_x"]).ravel()
        self.prev_lam_g = np.array(sol["lam_g"]).ravel()

        X_opt = w_opt[:self.idx_X_end].reshape(N + 1, self.nx)
        U_opt = w_opt[self.idx_X_end:self.idx_U_end].reshape(N, self.nu)
        E_opt = w_opt[self.idx_U_end:].reshape(N, self.ns)
        self.prev_s_traj = X_opt[:N, 5].copy()

        # Optimal actuator setpoints at stage j = 1 (Section II.C.3)
        delta_cmd = float(X_opt[1, 6])
        Fx_cmd = float(X_opt[1, 7])

        return {
            "delta_cmd": delta_cmd,
            "Fx_cmd": Fx_cmd,
            "u0": U_opt[0],
            "X_opt": X_opt,
            "E_opt": E_opt,
            "solve_time_ms": solve_time_ms,
            "success": success,
            "status": stats.get("return_status", "Unknown"),
        }