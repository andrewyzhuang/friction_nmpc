"""
estimator.py
Slip-Gated Variable Forgetting Factor RLS (VFF-RLS) Dugoff tire-road
friction estimator (Section II.B), plus baseline estimator wrappers.
"""

from dataclasses import dataclass
import numpy as np

from params import VehicleParams, EstimatorParams
from vehicle_dynamics import (
    axle_normal_loads_np,
    axle_slip_tangents_np,
    effective_slip_ratio_np,
    dugoff_theoretical_slips_np,
)


@dataclass
class SensorMeasurement:
    """Chassis and wheel signals passed to the estimator at step t_k."""
    vx: float
    vy: float
    r: float
    ax: float
    ay: float
    delta: float
    # Wheel angular velocities [FL, FR, RL, RR] in rad/s
    omega_w: np.ndarray
    # Net wheel drive/brake torques [FL, FR, RL, RR] in N*m
    torque_w: np.ndarray
    # Ground-truth friction (only used by 'oracle' baseline and logging)
    mu_true: float = 0.85


@dataclass
class EstimatorOutput:
    mu_hat: float
    P: float
    lam_ff: float
    gate_f: int
    gate_r: int
    f_meas_f: float
    f_meas_r: float
    s_slip_f: float
    s_slip_r: float


class LowPassFilter:
    """First-order low-pass filter."""

    def __init__(self, dt: float, cutoff_hz: float, shape=()):
        self.dt = dt
        tau = 1.0 / (2.0 * np.pi * cutoff_hz)
        self.alpha = dt / (tau + dt)
        self.initialized = False
        self.x_filt = np.zeros(shape, dtype=float)

    def reset(self):
        self.initialized = False
        self.x_filt = np.zeros_like(self.x_filt)

    def update(self, x):
        x_arr = np.asarray(x, dtype=float)
        if not self.initialized:
            self.x_filt = x_arr.copy()
            self.initialized = True
            return self.x_filt.copy()
        self.x_filt = (1.0 - self.alpha) * self.x_filt + self.alpha * x_arr
        return self.x_filt.copy()


class LowPassDifferentiator:
    """First-order low-pass filtered differentiator."""

    def __init__(self, dt: float, cutoff_hz: float, shape=()):
        self.dt = dt
        tau = 1.0 / (2.0 * np.pi * cutoff_hz)
        self.alpha = dt / (tau + dt)
        self.prev_x = None
        self.dx_filt = np.zeros(shape, dtype=float)

    def reset(self):
        self.prev_x = None
        self.dx_filt = np.zeros_like(self.dx_filt)

    def update(self, x):
        x_arr = np.asarray(x, dtype=float)
        if self.prev_x is None:
            self.prev_x = x_arr.copy()
            return np.zeros_like(x_arr)
        raw_dx = (x_arr - self.prev_x) / self.dt
        self.dx_filt = (1.0 - self.alpha) * self.dx_filt + self.alpha * raw_dx
        self.prev_x = x_arr.copy()
        return self.dx_filt.copy()


class SlipGatedVFFRLSEstimator:
    """
    Implements Section II.B:
      - mode='proposed'    : Slip-Gated VFF-RLS with distance-based upward relaxation
      - mode='ungated_rls' : Un-gated fixed-forgetting RLS baseline
      - mode='fixed'       : Fixed dry-road friction (mu_hat = 0.85)
      - mode='oracle'      : Ground-truth mu_true
    """

    def __init__(self, vp: VehicleParams, ep: EstimatorParams, mode: str = "proposed"):
        if mode not in ("proposed", "ungated_rls", "fixed", "oracle"):
            raise ValueError(f"Unsupported estimator mode: {mode}")
        self.vp = vp
        self.ep = ep
        self.mode = mode

        self.r_diff = LowPassDifferentiator(ep.dt, ep.lpf_cutoff_hz, shape=())
        self.omega_diff = LowPassDifferentiator(ep.dt, ep.lpf_cutoff_hz, shape=(4,))
        self.ax_lpf = LowPassFilter(ep.dt, ep.lpf_cutoff_hz, shape=())
        self.ay_lpf = LowPassFilter(ep.dt, ep.lpf_cutoff_hz, shape=())
        self.kin_lpf = LowPassFilter(ep.dt, ep.lpf_cutoff_hz, shape=(4,))
        self.omega_lpf = LowPassFilter(ep.dt, ep.lpf_cutoff_hz, shape=(4,))
        self.torque_lpf = LowPassFilter(ep.dt, ep.lpf_cutoff_hz, shape=(4,))
        self.reset()

    def reset(self):
        self.mu_hat = float(self.ep.mu_init)
        self.P = float(self.ep.P_init)
        self.lam_ff = float(self.ep.lam_max)
        self.r_diff.reset()
        self.omega_diff.reset()
        self.ax_lpf.reset()
        self.ay_lpf.reset()
        self.kin_lpf.reset()
        self.omega_lpf.reset()
        self.torque_lpf.reset()

    def update(self, meas: SensorMeasurement) -> EstimatorOutput:
        vp, ep = self.vp, self.ep

        # Handle non-adaptive baselines directly
        if self.mode == "fixed":
            return EstimatorOutput(ep.mu_init, self.P, 1.0, 0, 0, 1.0, 1.0, 0.0, 0.0)
        if self.mode == "oracle":
            self.mu_hat = float(meas.mu_true)
            return EstimatorOutput(self.mu_hat, self.P, 1.0, 0, 0, 1.0, 1.0, 0.0, 0.0)

        # ---------------------------------------------------------------------
        # 1. Force and Load Reconstruction (Section II.B.1, Eq. 1-5)
        # ---------------------------------------------------------------------
        first_step = self.r_diff.prev_x is None
        r_dot = float(self.r_diff.update(meas.r))
        omega_dot = self.omega_diff.update(meas.omega_w)
        ax_filt = float(self.ax_lpf.update(meas.ax))
        ay_filt = float(self.ay_lpf.update(meas.ay))
        vx_f, vy_f, r_f, delta_f = self.kin_lpf.update(
            [meas.vx, meas.vy, meas.r, meas.delta]
        )
        omega_filt = self.omega_lpf.update(meas.omega_w)
        torque_filt = self.torque_lpf.update(meas.torque_w)

        if first_step:
            return EstimatorOutput(
                mu_hat=self.mu_hat,
                P=self.P,
                lam_ff=1.0,
                gate_f=0,
                gate_r=0,
                f_meas_f=1.0,
                f_meas_r=1.0,
                s_slip_f=0.0,
                s_slip_r=0.0,
            )

        # Dynamic axle normal loads (Eq. 1)
        Fz_f, Fz_r = axle_normal_loads_np(ax_filt, vp)

        # Wheel longitudinal forces from rotational dynamics: I_w * omega_dot = T_w - R_e * F_{x,w}
        Fx_wheels = (torque_filt - vp.Iw * omega_dot) / vp.Re
        Fx_f_meas = float(Fx_wheels[0] + Fx_wheels[1])
        Fx_r_meas = float(Fx_wheels[2] + Fx_wheels[3])

        # Planar rigid-body equilibrium for axle lateral forces (Eq. 2-3)
        cd = np.cos(delta_f)
        td = np.tan(delta_f)
        Fy_f_meas = (vp.m * ay_filt * vp.lr + vp.Iz * r_dot) / (vp.L * cd) - Fx_f_meas * td
        Fy_r_meas = (vp.m * ay_filt * vp.lf - vp.Iz * r_dot) / vp.L

        F_tot_f = float(np.hypot(Fx_f_meas, Fy_f_meas))
        F_tot_r = float(np.hypot(Fx_r_meas, Fy_r_meas))

        # Direct axle slip-angle tangents (Eq. 4)
        tan_af, tan_ar = axle_slip_tangents_np(
            vx_f, vy_f, r_f, delta_f, vp, v_eps=ep.v_eps
        )

        # Effective axle longitudinal slip ratios (Eq. 5)
        vxf = vx_f * cd + (vy_f + vp.lf * r_f) * np.sin(delta_f)
        vxr = vx_f
        omega_f_bar = 0.5 * (omega_filt[0] + omega_filt[1])
        omega_r_bar = 0.5 * (omega_filt[2] + omega_filt[3])
        kappa_f = effective_slip_ratio_np(omega_f_bar, vxf, vp, ep.v_eps, ep.eps_kappa)
        kappa_r = effective_slip_ratio_np(omega_r_bar, vxr, vp, ep.v_eps, ep.eps_kappa)

        # ---------------------------------------------------------------------
        # 2. Dugoff Theoretical Slips & Linear Combined Force (Eq. 6-8)
        # ---------------------------------------------------------------------
        sx_f, sy_f = dugoff_theoretical_slips_np(kappa_f, tan_af)
        sx_r, sy_r = dugoff_theoretical_slips_np(kappa_r, tan_ar)

        F_lin_f = float(np.hypot(vp.Cx_f * sx_f, vp.Ca_f * sy_f))
        F_lin_r = float(np.hypot(vp.Cx_r * sx_r, vp.Ca_r * sy_r))

        lam_prior_f = (self.mu_hat * Fz_f) / (2.0 * max(F_lin_f, 1e-6))
        lam_prior_r = (self.mu_hat * Fz_r) / (2.0 * max(F_lin_r, 1e-6))

        # mu-independent saturation ratio & combined slip (Eq. 17)
        f_meas_f = F_tot_f / max(F_lin_f, ep.F_eps)
        f_meas_r = F_tot_r / max(F_lin_r, ep.F_eps)
        s_slip_f = float(np.hypot(kappa_f, tan_af))
        s_slip_r = float(np.hypot(kappa_r, tan_ar))

        # ---------------------------------------------------------------------
        # 3. Excitation Gating (Section II.B.4, Eq. 17)
        # ---------------------------------------------------------------------
        if self.mode == "ungated_rls":
            # Baseline (iii): un-gated fixed-forgetting RLS (always active when moving)
            gate_f = int(vx_f >= ep.v_min)
            gate_r = int(vx_f >= ep.v_min)
        else:
            gate_f = int(
                (vx_f >= ep.v_min)
                and (s_slip_f >= ep.s_min)
                and (
                    (f_meas_f < ep.gamma_sat)
                    or (lam_prior_f < ep.lam_gate)
                    or (s_slip_f >= ep.s_th)
                )
            )
            gate_r = int(
                (vx_f >= ep.v_min)
                and (s_slip_r >= ep.s_min)
                and (
                    (f_meas_r < ep.gamma_sat)
                    or (lam_prior_r < ep.lam_gate)
                    or (s_slip_r >= ep.s_th)
                )
            )

        # ---------------------------------------------------------------------
        # 4. Normalized Quasi-Linearized Regression & VFF-RLS Update (Eq. 10-16)
        #    y_bar_i = F_tot_i / Fz_i,  phi_bar_i = 1 - 0.5 * min(lam_D_i, 1)
        # ---------------------------------------------------------------------
        y_list = []
        phi_list = []
        if gate_f:
            lam_eff_f = min(lam_prior_f, 1.0)
            y_list.append(F_tot_f / Fz_f)
            phi_list.append(1.0 - 0.5 * lam_eff_f)
        if gate_r:
            lam_eff_r = min(lam_prior_r, 1.0)
            y_list.append(F_tot_r / Fz_r)
            phi_list.append(1.0 - 0.5 * lam_eff_r)

        n_a = len(y_list)
        if n_a > 0:
            y_k = np.array(y_list, dtype=float)
            phi_k = np.array(phi_list, dtype=float)

            # Dimensionless innovation residual (Eq. 12)
            e_k = y_k - phi_k * self.mu_hat

            # Forgetting factor (Eq. 16 for proposed, fixed for baseline)
            if self.mode == "ungated_rls":
                lam_ff = ep.fixed_rls_lam
            else:
                mse_norm = float(np.dot(e_k, e_k)) / (n_a * (ep.sigma_e ** 2))
                lam_ff = ep.lam_min + (ep.lam_max - ep.lam_min) * np.exp(-mse_norm)
            self.lam_ff = float(lam_ff)

            # Scalar-covariance RLS gain & update (Eq. 13-15)
            phi_norm2 = float(np.dot(phi_k, phi_k))
            K_k = (self.P * phi_k) / (self.lam_ff + self.P * phi_norm2)
            mu_new = self.mu_hat + float(np.dot(K_k, e_k))
            self.mu_hat = float(np.clip(mu_new, ep.mu_min, ep.mu_max))

            P_new = (1.0 / self.lam_ff) * (1.0 - float(np.dot(K_k, phi_k))) * self.P
            if self.mode == "proposed":
                self.P = float(np.clip(P_new, ep.P_min, ep.P_max))
            else:
                self.P = float(np.clip(P_new, ep.P_min, 1e3))
        else:
            # -----------------------------------------------------------------
            # 5. Distance-Based Upward Relaxation when Unexcited (Eq. 18-20)
            # -----------------------------------------------------------------
            self.lam_ff = 1.0
            if self.mode == "proposed":
                alpha_rec = 1.0 - np.exp(-max(vx_f, 0.0) * ep.dt / ep.d_rec)
                self.mu_hat += alpha_rec * max(ep.mu_nom - self.mu_hat, 0.0)
                self.P += alpha_rec * max(ep.P_rec - self.P, 0.0)
                self.P = float(np.clip(self.P, ep.P_min, ep.P_max))

        return EstimatorOutput(
            mu_hat=self.mu_hat,
            P=self.P,
            lam_ff=self.lam_ff,
            gate_f=gate_f,
            gate_r=gate_r,
            f_meas_f=f_meas_f,
            f_meas_r=f_meas_r,
            s_slip_f=s_slip_f,
            s_slip_r=s_slip_r,
        )