"""
params.py
Configuration dataclasses for the BMW E90 vehicle, Slip-Gated VFF-RLS
Dugoff estimator, Friction-Adaptive NMPC, and simulation scenarios.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class VehicleParams:
    """BMW E90 nominal single-track parameters."""
    m: float = 1909.0          # Total vehicle mass [kg]
    Iz: float = 3864.0         # Yaw moment of inertia [kg*m^2]
    lf: float = 1.4116         # CG to front axle distance [m]
    lr: float = 1.3529         # CG to rear axle distance [m]
    h_cg: float = 0.4949       # CG height [m]
    g: float = 9.81            # Gravity [m/s^2]

    # Wheel & tire nominal parameters (per-axle stiffnesses for single-track model)
    Re: float = 0.3137         # Effective tire rolling radius [m]
    Iw: float = 1.3839         # Single wheel rotational inertia [kg*m^2]
    Cx_f: float = 322599.2     # Front axle longitudinal stiffness [N]
    Cx_r: float = 294798.2     # Rear axle longitudinal stiffness [N]
    Ca_f: float = 195000.0     # Front axle cornering stiffness [N/rad]
    Ca_r: float = 208000.0     # Rear axle cornering stiffness [N/rad]

    # Ratio of TMeasy peak tire adhesion to terrain friction: mu_eff = tmeasy_mu_scale * mu_terrain
    # Verify with the E90_TMeasyTire.json calibration snippet (~1.25 for mu_0 = 0.80, Fy_max/Fz ~= 1.0)
    tmeasy_mu_scale: float = 1.15

    # Aerodynamics & rolling resistance
    rho_air: float = 1.225     # Air density [kg/m^3]
    Cd: float = 0.30           # Drag coefficient [-]
    Af: float = 2.20           # Frontal area [m^2]
    Cr: float = 0.012          # Rolling resistance coefficient [-]

    # Drive/brake force distribution (RWD propulsion, 4-wheel braking)
    gamma_brake_f: float = 0.5003
    gamma_brake_r: float = 0.4997

    # Low-level actuator mapping limits (for PyChrono BMW E90 interface)
    max_steer_rad: float = 0.517       # Front road-wheel angle at steering = 1.0 [rad]
    max_drive_force: float = 9740.7    # Max longitudinal drive force at throttle = 1.0 [N]
    max_brake_force: float = 17712.0   # Max longitudinal brake force at braking = 1.0 [N]

    @property
    def L(self) -> float:
        return self.lf + self.lr

    @property
    def Fz_f_stat(self) -> float:
        return self.m * self.g * self.lr / self.L

    @property
    def Fz_r_stat(self) -> float:
        return self.m * self.g * self.lf / self.L


@dataclass
class EstimatorParams:
    """Normalized Slip-Gated VFF-RLS Dugoff friction estimator parameters (Section II.B)."""
    dt: float = 0.025          # Sampling period [s] (40 Hz; exact 2x NMPC rate)
    mu_init: float = 0.85      # Initial dry-road friction prior [-]
    mu_min: float = 0.10       # Lower physical clamp [-]
    mu_max: float = 1.20       # Upper physical clamp [-]

    # Normalized (dimensionless) VFF-RLS forgetting & covariance parameters
    lam_min: float = 0.86      # Minimum forgetting factor (fast drop tracking)
    lam_max: float = 0.99      # Maximum forgetting factor (steady-state noise filtering)
    sigma_e: float = 0.14      # Dimensionless innovation scale (in mu units) [-]
    P_init: float = 0.12       # Initial scalar covariance [-]
    P_min: float = 2e-3        # Covariance lower bound [-] (strictly < P_inf ~= 0.008)
    P_max: float = 2.0         # Covariance upper bound [-]

    # Excitation gate thresholds (Eq. 17)
    v_min: float = 3.0         # Minimum longitudinal velocity [m/s]
    s_min: float = 0.032       # Minimum combined slip to condition f_meas [-]
    s_th: float = 0.100         # High-slip unconditional gate threshold [-]
    gamma_sat: float = 0.65    # Force shortfall saturation ratio threshold [-]
    lam_gate: float = 0.72     # Predicted Dugoff lambda gate threshold (strictly < 1.0) [-]
    F_eps: float = 250.0       # Small force floor for f_meas [N]
    v_eps: float = 0.5         # Velocity floor for slip ratio [m/s]
    eps_kappa: float = 0.05    # Lockup singularity margin [-]

    # Linear-regime distance-based upward relaxation (Eq. 18-20)
    mu_nom: float = 0.85       # Nominal dry-road prior [-]
    d_rec: float = 500.0       # Recovery distance constant [m]
    P_rec: float = 0.10        # Readiness covariance during recovery [-]

    # Low-pass derivative filter cutoff frequency [Hz] for r_dot and omega_dot
    lpf_cutoff_hz: float = 4.5

    # Fixed forgetting factor used for the un-gated baseline (Section II.D.3)
    fixed_rls_lam: float = 0.97


@dataclass
class NMPCParams:
    """Friction-Adaptive CasADi/IPOPT NMPC parameters (Section II.C)."""
    dt: float = 0.05           # Control & discretization step [s] (20 Hz)
    N: int = 32                # Prediction horizon steps (1.6 s preview)
    integrator_type: str = "rk"  # 'rk' (RK4) or 'cvodes'
    rk_substeps: int = 2       # Integration substeps per shooting interval

    # Smoothness parameters for IPOPT (C^2 Dugoff & friction circle)
    softmin_rho: float = 20.0  # Log-sum-exp sharpness for min(lambda_D, 1)
    eps_fc: float = 0.02       # Friction-circle differentiability margin (Eq. 24)
    eps_flin: float = 10.0     # Small force regularization for F_lin [N]
    fx_blend: float = 150.0    # Smooth drive/brake split transition [N]

    # Actuator & state limits (Eq. 29-33)
    delta_min: float = -0.35       # [rad] (~20 deg road-wheel limit)
    delta_max: float = 0.35        # [rad]
    ddelta_min: float = -0.80      # [rad/s]
    ddelta_max: float = 0.80       # [rad/s]
    Fx_min: float = -12000.0       # [N]
    Fx_max: float = 6000.0         # [N]
    dFx_min: float = -25000.0      # [N/s]
    dFx_max: float = 15000.0       # [N/s]
    v_min: float = 1.0             # [m/s]

    # Safe driving envelope parameters (Eq. 34-36 + front slip protection)
    eta_beta: float = 0.85         # Rear sideslip envelope safety factor (0, 1]
    eta_r: float = 0.90            # Yaw-rate envelope safety factor (0, 1]
    eta_af: float = 1.10           # Front brush-model slip-angle multiplier
    tan_af_floor: float = 0.105    # Floor on max front slip tangent (~6.0 deg)
    ey_min: float = -2.2           # Corridor lower bound [m]
    ey_max: float = 2.2            # Corridor upper bound [m]

    # Stage weights W on h = [e_y, e_psi, v_x, beta, delta, u1 (ddelta), u2 (dFx)]
    # Strictly prioritized: slacks >> lateral/heading >> speed & regularization
    W: Tuple[float, ...] = (45.0, 70.0, 0.5, 15.0, 4.0, 12.0, 1e-7)
    # Terminal weights W_N on h_N = [e_y, e_psi, v_x, beta, delta]
    W_N: Tuple[float, ...] = (90.0, 140.0, 1.0, 30.0, 8.0)

    # Soft-constraint slack weights z1 (linear) and Z2 (quadratic)
    # for [eps_beta, eps_r, eps_e, eps_af]
    z1: Tuple[float, ...] = (500.0, 500.0, 400.0, 400.0)
    Z2: Tuple[float, ...] = (1e5, 1e5, 8e4, 5e4)

    # IPOPT solver options
    ipopt_max_iter: int = 80
    ipopt_tol: float = 1e-4
    ipopt_print_level: int = 0
    hessian_approx: str = "exact"  # 'exact' or 'limited-memory'


@dataclass
class ScenarioConfig:
    """Parameters defining each benchmark scenario (Section II.D.3)."""
    name: str
    duration: float
    v_ref: float
    mu_high: float        # Target effective peak adhesion (dry)
    mu_low: float         # Target effective peak adhesion (ice/snow)
    # Scenario 1 (Mid-Corner Friction Drop & Recovery)
    corner_radius: float = 45.0
    ice_start_s: float = 50.0
    ice_end_s: Optional[float] = None
    # Scenario 2 (Low-Slip Cruise to DLC)
    dlc_start_s: float = 60.0
    dlc_length: float = 70.0
    dlc_width: float = 3.5


def get_scenario_config(scenario_id: int) -> ScenarioConfig:
    if scenario_id == 1:
        return ScenarioConfig(
            name="scenario1_mid_corner_drop",
            duration=14.0,
            v_ref=15.0,      # a_y_req = 16^2 / 45 = 5.69 m/s^2 (0.58g: easy on 0.85, >2x limit on 0.25)
            mu_high=0.85,
            mu_low=0.35,
            corner_radius=45.0,
            ice_start_s=40.0,
            ice_end_s=80.0,
        )
    elif scenario_id == 2:
        return ScenarioConfig(
            name="scenario2_cruise_to_dlc",
            duration=14.0,
            v_ref=20.0,      # a_y_peak ~= 7.4 m/s^2 (0.75g: doable on 0.85, >2.5x limit on 0.28)
            mu_high=0.85,
            mu_low=0.25,
            dlc_start_s=80.0,
            dlc_length=80.0,
            dlc_width=3.5,
        )
    raise ValueError(f"Unknown scenario_id: {scenario_id}. Choose 1 or 2.")