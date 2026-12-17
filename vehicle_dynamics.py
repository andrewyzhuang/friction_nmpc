"""
vehicle_dynamics.py
Dugoff combined-slip tire equations, 8-state Frenet bicycle dynamics (CasADi),
and reference path geometry for Scenarios 1 and 2.
"""

import numpy as np
import casadi as ca
from params import VehicleParams, NMPCParams


# =============================================================================
# 1. NumPy Dugoff & Kinematics Helpers (Used by Estimator & Diagnostics)
# =============================================================================

def axle_normal_loads_np(ax: float, vp: VehicleParams) -> tuple[float, float]:
    """Dynamic axle normal loads with longitudinal load transfer (Eq. 1)."""
    Fz_f = vp.m * (vp.g * vp.lr - ax * vp.h_cg) / vp.L
    Fz_r = vp.m * (vp.g * vp.lf + ax * vp.h_cg) / vp.L
    return max(Fz_f, 100.0), max(Fz_r, 100.0)


def axle_slip_tangents_np(
    vx: float, vy: float, r: float, delta: float, vp: VehicleParams, v_eps: float = 0.5
) -> tuple[float, float]:
    """Direct slip-angle tangents tan(alpha_f), tan(alpha_r) (Eq. 4)."""
    cd = np.cos(delta)
    sd = np.sin(delta)
    vxf = vx * cd + (vy + vp.lf * r) * sd
    vyf = vx * sd - (vy + vp.lf * r) * cd
    tan_af = vyf / max(abs(vxf), v_eps) * (1.0 if vxf >= 0 else -1.0)
    tan_ar = (vp.lr * r - vy) / max(abs(vx), v_eps) * (1.0 if vx >= 0 else -1.0)
    return float(tan_af), float(tan_ar)


def effective_slip_ratio_np(
    omega_bar: float, vx_wheel: float, vp: VehicleParams, v_eps: float = 0.5, eps_kappa: float = 0.05
) -> float:
    """Effective axle longitudinal slip ratio kappa_i (Eq. 5)."""
    v_wheel_rot = vp.Re * max(omega_bar, 0.0)
    denom = max(v_wheel_rot, vx_wheel, v_eps)
    kappa = (v_wheel_rot - vx_wheel) / denom
    return float(np.clip(kappa, -1.0 + eps_kappa, 1.0))


def dugoff_theoretical_slips_np(kappa: float, tan_alpha: float) -> tuple[float, float]:
    """Brush-model consistent theoretical slips (sigma_x, sigma_y) (Eq. 6)."""
    if kappa >= 0.0:
        sigma_x = kappa
        sigma_y = (1.0 - kappa) * tan_alpha
    else:
        denom = 1.0 + kappa
        sigma_x = kappa / denom
        sigma_y = tan_alpha / denom
    return float(sigma_x), float(sigma_y)


def dugoff_forces_np(
    kappa: float, tan_alpha: float, Fz: float, mu: float, Cx: float, Ca: float
) -> tuple[float, float, float, float]:
    """Full Dugoff axle tire forces (Eq. 7-9). Returns (Fx, Fy, F_lin, lam_D)."""
    sx, sy = dugoff_theoretical_slips_np(kappa, tan_alpha)
    F_lin = float(np.hypot(Cx * sx, Ca * sy))
    if F_lin < 1e-6:
        return 0.0, 0.0, 0.0, 1e6
    lam_D = (mu * Fz) / (2.0 * F_lin)
    f_lam = lam_D * (2.0 - lam_D) if lam_D < 1.0 else 1.0
    Fx = Cx * sx * f_lam
    Fy = Ca * sy * f_lam
    return float(Fx), float(Fy), F_lin, float(lam_D)


# =============================================================================
# 2. CasADi Smooth Symbolic Dynamics (Used by Friction-Adaptive NMPC)
# =============================================================================

def smooth_min_1(lam: ca.SX, rho: float) -> ca.SX:
    """
    Overflow-safe C^infinity log-sum-exp soft minimum of min(lam, 1.0):
      softmin(lam, 1) = -(1/rho) * log(exp(-rho*lam) + exp(-rho))
    """
    return ca.if_else(
        lam > 1.0,
        1.0 - (1.0 / rho) * ca.log(1.0 + ca.exp(-rho * (lam - 1.0))),
        lam - (1.0 / rho) * ca.log(1.0 + ca.exp(-rho * (1.0 - lam))),
    )


def pure_lateral_dugoff_ca(
    tan_alpha: ca.SX, mu: ca.SX, Fz: ca.SX, Ca: float, np_cfg: NMPCParams
) -> ca.SX:
    """C^2-smooth pure-lateral Dugoff force F_y^{pure} (kappa = 0 in Eq. 6-9)."""
    F_lin = ca.sqrt((Ca * tan_alpha) ** 2 + np_cfg.eps_flin ** 2)
    lam_D = (mu * Fz) / (2.0 * F_lin)
    lam_eff = smooth_min_1(lam_D, np_cfg.softmin_rho)
    f_lam = lam_eff * (2.0 - lam_eff)
    return Ca * tan_alpha * f_lam


def build_frenet_dynamics_ca(vp: VehicleParams, np_cfg: NMPCParams) -> ca.Function:
    """
    Builds the continuous-time 8-state Frenet bicycle model (Eq. 21-24):
      x = [vx, vy, r, e_y, e_psi, s, delta, Fx_cmd]^T
      u = [ddelta, dFx_cmd]^T
      p = [mu_hat, kappa_ref]^T
    """
    x = ca.SX.sym("x", 8)
    u = ca.SX.sym("u", 2)
    p = ca.SX.sym("p", 2)

    vx, vy, r, ey, epsi, s, delta, Fx_cmd = [x[i] for i in range(8)]
    ddelta, dFx_cmd = u[0], u[1]
    mu_hat, kappa_ref = p[0], p[1]

    # Resistive forces: aerodynamic drag + rolling resistance
    F_res = 0.5 * vp.rho_air * vp.Cd * vp.Af * (vx ** 2) + vp.Cr * vp.m * vp.g

    # Friction-bounded longitudinal acceleration for algebraic-loop-free load transfer
    ax_pred = mu_hat * vp.g * ca.tanh((Fx_cmd - F_res) / (vp.m * mu_hat * vp.g + 1e-6))
    Fz_f = vp.m * (vp.g * vp.lr - ax_pred * vp.h_cg) / vp.L
    Fz_r = vp.m * (vp.g * vp.lf + ax_pred * vp.h_cg) / vp.L

    # Smooth drive/brake longitudinal force allocation (RWD drive, 4-wheel brake)
    w_drive = 0.5 * (1.0 + ca.tanh(Fx_cmd / np_cfg.fx_blend))
    gamma_f = (1.0 - w_drive) * vp.gamma_brake_f
    gamma_r = w_drive * 1.0 + (1.0 - w_drive) * vp.gamma_brake_r

    Fx_max_f = mu_hat * Fz_f
    Fx_max_r = mu_hat * Fz_r
    Fx_f = Fx_max_f * ca.tanh((gamma_f * Fx_cmd) / (Fx_max_f + 1e-6))
    Fx_r = Fx_max_r * ca.tanh((gamma_r * Fx_cmd) / (Fx_max_r + 1e-6))

    # Direct slip-angle tangents (Eq. 4)
    cd = ca.cos(delta)
    sd = ca.sin(delta)
    vxf = vx * cd + (vy + vp.lf * r) * sd
    tan_af = (vx * sd - (vy + vp.lf * r) * cd) / (vxf + 1e-6)
    tan_ar = (vp.lr * r - vy) / (vx + 1e-6)

    # Pure-lateral Dugoff force + smooth friction-circle derating (Eq. 24)
    Fy_f_pure = pure_lateral_dugoff_ca(tan_af, mu_hat, Fz_f, vp.Ca_f, np_cfg)
    Fy_r_pure = pure_lateral_dugoff_ca(tan_ar, mu_hat, Fz_r, vp.Ca_r, np_cfg)

    derate_f = ca.sqrt(1.0 - (1.0 - np_cfg.eps_fc) * (Fx_f / (Fx_max_f + 1e-6)) ** 2)
    derate_r = ca.sqrt(1.0 - (1.0 - np_cfg.eps_fc) * (Fx_r / (Fx_max_r + 1e-6)) ** 2)

    Fy_f = Fy_f_pure * derate_f
    Fy_r = Fy_r_pure * derate_r

    # Continuous-time planar & Frenet ODEs (Eq. 23)
    dvx = (Fx_f * cd - Fy_f * sd + Fx_r - F_res) / vp.m + vy * r
    dvy = (Fx_f * sd + Fy_f * cd + Fy_r) / vp.m - vx * r
    dr = (vp.lf * (Fx_f * sd + Fy_f * cd) - vp.lr * Fy_r) / vp.Iz

    s_dot = (vx * ca.cos(epsi) - vy * ca.sin(epsi)) / (1.0 - kappa_ref * ey)
    dey = vx * ca.sin(epsi) + vy * ca.cos(epsi)
    depsi = r - kappa_ref * s_dot

    xdot = ca.vertcat(dvx, dvy, dr, dey, depsi, s_dot, ddelta, dFx_cmd)
    return ca.Function("f_frenet", [x, u, p], [xdot], ["x", "u", "p"], ["xdot"])


# =============================================================================
# 3. Reference Paths (Scenario 1: Constant-Radius Circle, Scenario 2: DLC)
# =============================================================================

class ReferencePath:
    """Base class for parameterized reference paths with Frenet projection."""

    def curvature(self, s: float) -> float:
        raise NotImplementedError

    def pose(self, s: float) -> tuple[float, float, float]:
        """Returns (X, Y, psi) at arc-length s."""
        raise NotImplementedError

    def global_to_frenet(self, X: float, Y: float, psi: float, s_hint: float) -> tuple[float, float, float]:
        """Returns (s, e_y, e_psi) given global pose and previous station hint."""
        raise NotImplementedError


class ConstantRadiusPath(ReferencePath):
    """
    Scenario 1: Left-hand constant-radius circle centered at (0, R).
    Starts at (0, 0) with heading psi = 0.
    """

    def __init__(self, radius: float = 45.0):
        self.R = float(radius)

    def curvature(self, s: float) -> float:
        return 1.0 / self.R

    def pose(self, s: float) -> tuple[float, float, float]:
        theta = s / self.R
        X = self.R * np.sin(theta)
        Y = self.R * (1.0 - np.cos(theta))
        psi = theta
        return float(X), float(Y), float(psi)

    def global_to_frenet(self, X: float, Y: float, psi: float, s_hint: float) -> tuple[float, float, float]:
        # Vector from circle center (0, R) to vehicle (X, Y)
        dx = X
        dy = Y - self.R
        dist = np.hypot(dx, dy)
        # Angle measured counter-clockwise from bottom (0, -R)
        theta_raw = np.arctan2(dx, -dy)
        # Unwrap near s_hint / R
        theta_hint = s_hint / self.R
        theta = theta_hint + np.arctan2(np.sin(theta_raw - theta_hint), np.cos(theta_raw - theta_hint))
        s = self.R * theta
        # Left of path (toward center) is positive e_y
        e_y = self.R - dist
        e_psi = np.arctan2(np.sin(psi - theta), np.cos(psi - theta))
        return float(s), float(e_y), float(e_psi)


class DoubleLaneChangePath(ReferencePath):
    """
    Scenario 2: Straight-line low-slip cruise followed by a smooth C^2
    double-lane-change (DLC) evasion maneuver parameterized by arc length.
    """

    def __init__(self, dlc_start: float = 75.0, dlc_length: float = 70.0, dlc_width: float = 3.5):
        self.x_max = 350.0
        xs = np.linspace(0.0, self.x_max, 7001)
        # Smooth double-lane-change profile using two opposing tanh ramps
        # Ramp 1 (left shift) centered at dlc_start + 0.25*L
        # Ramp 2 (return right) centered at dlc_start + 0.75*L
        z1 = (xs - (dlc_start + 0.22 * dlc_length)) / (0.09 * dlc_length)
        z2 = (xs - (dlc_start + 0.72 * dlc_length)) / (0.09 * dlc_length)
        ys = 0.5 * dlc_width * (np.tanh(z1) - np.tanh(z2))

        dx = np.gradient(xs)
        dy = np.gradient(ys)
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)

        ds = np.hypot(dx, dy)
        self.s_grid = np.concatenate([[0.0], np.cumsum(0.5 * (ds[:-1] + ds[1:]))])
        self.X_grid = xs
        self.Y_grid = ys
        self.psi_grid = np.arctan2(dy, dx)
        self.kappa_grid = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)

    def curvature(self, s: float) -> float:
        return float(np.interp(s, self.s_grid, self.kappa_grid))

    def pose(self, s: float) -> tuple[float, float, float]:
        X = float(np.interp(s, self.s_grid, self.X_grid))
        Y = float(np.interp(s, self.s_grid, self.Y_grid))
        psi = float(np.interp(s, self.s_grid, self.psi_grid))
        return X, Y, psi

    def global_to_frenet(self, X: float, Y: float, psi: float, s_hint: float) -> tuple[float, float, float]:
        # Local window search around s_hint for fast, unambiguous projection
        idx_hint = int(np.searchsorted(self.s_grid, s_hint))
        lo = max(0, idx_hint - 200)
        hi = min(len(self.s_grid), idx_hint + 400)
        d2 = (self.X_grid[lo:hi] - X) ** 2 + (self.Y_grid[lo:hi] - Y) ** 2
        idx = lo + int(np.argmin(d2))

        s_ref = self.s_grid[idx]
        X_ref, Y_ref, psi_ref = self.X_grid[idx], self.Y_grid[idx], self.psi_grid[idx]
        dx, dy = X - X_ref, Y - Y_ref

        # Refine station s along tangent and compute signed lateral offset e_y
        ds_corr = dx * np.cos(psi_ref) + dy * np.sin(psi_ref)
        s = float(np.clip(s_ref + ds_corr, 0.0, self.s_grid[-1]))
        e_y = float(-dx * np.sin(psi_ref) + dy * np.cos(psi_ref))
        e_psi = float(np.arctan2(np.sin(psi - psi_ref), np.cos(psi - psi_ref)))
        return s, e_y, e_psi