"""
calibrate_tire_and_vehicle.py
Open-loop PyChrono BMW E90 identification script (Section II.D.2 Step 1):
  1. Extracts exact vehicle mass, inertia, CG geometry, wheel radius, and steer ratio.
  2. Runs a Slowly Increasing Steer (SIS) ramp on dry asphalt (mu=0.85) to fit
     Dugoff cornering stiffnesses (Ca_f, Ca_r) and locate the saturation knee.
  3. Runs straight-line acceleration + progressive braking on dry asphalt (mu=0.85)
     to fit Dugoff longitudinal stiffnesses (Cx_f, Cx_r) and brake split ratios.
  4. Computes recommended EstimatorParams gate thresholds and sigma_e.
  5. Prints a summary diff table + copy-pasteable params.py update snippet.

Usage:
    python calibrate_tire_and_vehicle.py --mu 0.85 --outdir results
"""

import argparse
import os
import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

import pychrono as chrono
import pychrono.vehicle as veh

from params import VehicleParams, EstimatorParams
from estimator import LowPassFilter, LowPassDifferentiator
from vehicle_dynamics import (
    axle_normal_loads_np,
    axle_slip_tangents_np,
    effective_slip_ratio_np,
    dugoff_forces_np,
)

# PyChrono 8.x / 9.x compatibility
ChVec3 = getattr(chrono, "ChVector3d", getattr(chrono, "ChVectorD", None))
ChQuat = getattr(chrono, "ChQuaterniond", getattr(chrono, "ChQuaternionD", None))
ChCoordsys = getattr(chrono, "ChCoordsysd", getattr(chrono, "ChCoordsysD", None))


# =============================================================================
# 1. Helper: Fresh Open-Loop PyChrono BMW E90 Plant on Flat RigidTerrain
# =============================================================================

def create_open_loop_bmw(v_init: float, mu_surface: float, sim_step: float = 0.002):
    veh.SetVehicleDataPath(chrono.GetChronoDataPath() + 'vehicle/')

    bmw = veh.BMW_E90()
    bmw.SetContactMethod(chrono.ChContactMethod_NSC)
    bmw.SetChassisFixed(False)
    bmw.SetInitPosition(ChCoordsys(ChVec3(0.0, 0.0, 0.35), ChQuat(1.0, 0.0, 0.0, 0.0)))
    bmw.SetInitFwdVel(v_init)
    bmw.SetTireType(veh.TireModelType_TMEASY)
    bmw.SetTireStepSize(sim_step)
    bmw.Initialize()

    bmw.SetChassisVisualizationType(chrono.VisualizationType_NONE)
    bmw.SetSuspensionVisualizationType(chrono.VisualizationType_NONE)
    bmw.SetSteeringVisualizationType(chrono.VisualizationType_NONE)
    bmw.SetWheelVisualizationType(chrono.VisualizationType_NONE)
    bmw.SetTireVisualizationType(chrono.VisualizationType_NONE)

    terrain = veh.RigidTerrain(bmw.GetSystem())
    patch_mat = chrono.ChContactMaterialNSC()
    patch_mat.SetFriction(mu_surface)
    patch_mat.SetRestitution(0.01)
    terrain.AddPatch(
        patch_mat,
        ChCoordsys(ChVec3(200.0, 0.0, 0.0), ChQuat(1.0, 0.0, 0.0, 0.0)),
        1200.0,
        1200.0,
    )
    terrain.Initialize()
    return bmw, terrain


def _extract_inertia_component(J, idx: int, axis_attr: str, default: float) -> float:
    """Extracts a diagonal inertia component from a ChMatrix33d or ChVector3d."""
    if hasattr(J, axis_attr):
        return float(getattr(J, axis_attr))
    if hasattr(J, "getitem"):
        return float(J.getitem(idx, idx))
    try:
        return float(J[idx, idx])
    except Exception:
        return default


def extract_vehicle_geometry(bmw) -> dict:
    """Queries mass, yaw inertia, axle distances, CG height, tire radius, and wheel inertia."""
    vehicle = bmw.GetVehicle()
    chassis = vehicle.GetChassis()
    m = float(vehicle.GetMass())

    try:
        Iz = _extract_inertia_component(vehicle.GetInertia(), 2, "z", 0.0)
        if Iz == 0.0:
            Iz = float(vehicle.GetChassisBody().GetInertiaXX().z)
    except Exception:
        Iz = float(vehicle.GetChassisBody().GetInertiaXX().z)

    # Local COM position in vehicle reference frame
    com_loc = (
        vehicle.GetCOMFrame().GetPos()
        if hasattr(vehicle, "GetCOMFrame")
        else chassis.GetCOMFrame().GetPos()
    )

    # Convert GLOBAL spindle positions into the chassis LOCAL frame
    tf = vehicle.GetTransform()
    p_fl = tf.TransformPointParentToLocal(vehicle.GetSpindlePos(0, veh.LEFT))
    p_fr = tf.TransformPointParentToLocal(vehicle.GetSpindlePos(0, veh.RIGHT))
    p_rl = tf.TransformPointParentToLocal(vehicle.GetSpindlePos(1, veh.LEFT))
    p_rr = tf.TransformPointParentToLocal(vehicle.GetSpindlePos(1, veh.RIGHT))

    x_f = 0.5 * (p_fl.x + p_fr.x)
    x_r = 0.5 * (p_rl.x + p_rr.x)
    lf = float(abs(x_f - com_loc.x))
    lr = float(abs(com_loc.x - x_r))
    h_cg = float(com_loc.z)

    tire_fl = vehicle.GetTire(0, veh.LEFT)
    Re = float(tire_fl.GetRadius()) if hasattr(tire_fl, "GetRadius") else float(p_fl.z)

    wheel_fl = vehicle.GetWheel(0, veh.LEFT)
    Iw = _extract_inertia_component(wheel_fl.GetInertia(), 1, "y", 1.2) if hasattr(wheel_fl, "GetInertia") else 1.2

    return {"m": m, "Iz": Iz, "lf": lf, "lr": lr, "h_cg": h_cg, "Re": Re, "Iw": Iw}


def read_signals(bmw, terrain):
    """Reads body-frame chassis kinematics and wheel speeds/torques."""
    vehicle = bmw.GetVehicle()
    chassis = vehicle.GetChassis()

    # Rotate global velocity into chassis local frame (+X fwd, +Y left, +Z up)
    v_glob = chassis.GetPointVelocity(ChVec3(0.0, 0.0, 0.0))
    v_loc = chassis.GetRot().RotateBack(v_glob)

    # GetPointAcceleration is already in the chassis local frame
    a_loc = chassis.GetPointAcceleration(ChVec3(0.0, 0.0, 0.0))
    body = chassis.GetBody()
    w_loc = body.GetAngVelLocal() if hasattr(body, "GetAngVelLocal") else body.GetWvel_loc()

    delta = 0.5 * (
        float(vehicle.GetSteeringAngle(0, veh.LEFT))
        + float(vehicle.GetSteeringAngle(0, veh.RIGHT))
    )

    axles_sides = [(0, veh.LEFT), (0, veh.RIGHT), (1, veh.LEFT), (1, veh.RIGHT)]
    omega_w = np.zeros(4)
    torque_w = np.zeros(4)
    driveline = vehicle.GetDriveline()

    for idx, (axle, side) in enumerate(axles_sides):
        # ChWheel::GetState().omega is guaranteed positive for forward rolling
        wheel = vehicle.GetWheel(axle, side)
        if wheel is not None and hasattr(wheel, "GetState"):
            omega_w[idx] = float(wheel.GetState().omega)
        else:
            omega_w[idx] = abs(float(vehicle.GetSpindleOmega(axle, side)))

        t_drive = 0.0
        if driveline is not None and hasattr(driveline, "GetSpindleTorque"):
            try:
                t_drive = float(driveline.GetSpindleTorque(axle, side))
            except Exception:
                t_drive = 0.0
        brake = vehicle.GetBrake(axle, side)
        t_brake = (
            float(brake.GetBrakeTorque())
            if (brake is not None and hasattr(brake, "GetBrakeTorque"))
            else 0.0
        )
        torque_w[idx] = t_drive - np.sign(omega_w[idx]) * abs(t_brake)

    return {
        "vx": float(v_loc.x),
        "vy": float(v_loc.y),
        "r": float(w_loc.z),
        "ax": float(a_loc.x),
        "ay": float(a_loc.y),
        "delta": delta,
        "omega_w": omega_w,
        "torque_w": torque_w,
    }


def reconstruct_axle_data(sig, r_dot: float, omega_dot: np.ndarray, vp: VehicleParams, ep: EstimatorParams):
    """Reconstructs axle loads, forces, and slips using the exact estimator equations (Eq. 1-5)."""
    Fz_f, Fz_r = axle_normal_loads_np(sig["ax"], vp)

    Fx_w = (sig["torque_w"] - vp.Iw * omega_dot) / vp.Re
    Fx_f = float(Fx_w[0] + Fx_w[1])
    Fx_r = float(Fx_w[2] + Fx_w[3])

    cd = np.cos(sig["delta"])
    td = np.tan(sig["delta"])
    Fy_f = (vp.m * sig["ay"] * vp.lr + vp.Iz * r_dot) / (vp.L * cd) - Fx_f * td
    Fy_r = (vp.m * sig["ay"] * vp.lf - vp.Iz * r_dot) / vp.L

    tan_af, tan_ar = axle_slip_tangents_np(
        sig["vx"], sig["vy"], sig["r"], sig["delta"], vp, v_eps=ep.v_eps
    )
    vxf = sig["vx"] * cd + (sig["vy"] + vp.lf * sig["r"]) * np.sin(sig["delta"])
    omega_f_bar = 0.5 * (sig["omega_w"][0] + sig["omega_w"][1])
    omega_r_bar = 0.5 * (sig["omega_w"][2] + sig["omega_w"][3])
    kappa_f = effective_slip_ratio_np(omega_f_bar, vxf, vp, ep.v_eps, ep.eps_kappa)
    kappa_r = effective_slip_ratio_np(omega_r_bar, sig["vx"], vp, ep.v_eps, ep.eps_kappa)

    return {
        "Fz_f": Fz_f, "Fz_r": Fz_r,
        "Fx_f": Fx_f, "Fx_r": Fx_r,
        "Fy_f": Fy_f, "Fy_r": Fy_r,
        "tan_af": tan_af, "tan_ar": tan_ar,
        "kappa_f": kappa_f, "kappa_r": kappa_r,
    }

def measure_peak_adhesion(mu_terrain: float, v0: float = 20.0, dump_plots: bool = False):
    vp = VehicleParams()
    sim_step = 0.002
    veh.SetVehicleDataPath(chrono.GetChronoDataPath() + "vehicle/")

    bmw = veh.BMW_E90()
    bmw.SetContactMethod(chrono.ChContactMethod_NSC)
    bmw.SetChassisFixed(False)
    bmw.SetInitPosition(ChCoordsys(ChVec3(0.0, 0.0, 0.35), ChQuat(1.0, 0.0, 0.0, 0.0)))
    bmw.SetInitFwdVel(v0)
    omega0 = v0 / vp.Re
    bmw.SetInitWheelAngVel([omega0] * 4)
    bmw.SetTireType(veh.TireModelType_TMEASY)
    bmw.SetTireStepSize(sim_step)
    bmw.Initialize()

    vehicle = bmw.GetVehicle()
    system = bmw.GetSystem()

    # Optional: dump analytical TMeasy curve files directly from the C++ tire class
    if dump_plots:
        try:
            veh.CastToChTMeasyTire(vehicle.GetTire(0, veh.LEFT)).WritePlots("e90_tmeasy_front", "E90_Front")
            veh.CastToChTMeasyTire(vehicle.GetTire(1, veh.LEFT)).WritePlots("e90_tmeasy_rear", "E90_Rear")
            print("Exported TMeasy curve plots: e90_tmeasy_front*, e90_tmeasy_rear*")
        except Exception as e:
            print(f"(Optional WritePlots skipped: {e})")

    terrain = veh.RigidTerrain(system)
    mat = chrono.ChContactMaterialNSC()
    mat.SetFriction(mu_terrain)
    mat.SetRestitution(0.01)
    terrain.AddPatch(mat, ChCoordsys(ChVec3(100.0, 100.0, 0.0), ChQuat(1.0, 0.0, 0.0, 0.0)), 500.0, 500.0)
    terrain.Initialize()

    inp = veh.DriverInputs()
    t = 0.0
    chassis = vehicle.GetChassis()

    # 1. Short straight settle (0.5 s)
    for _ in range(int(0.5 / sim_step)):
        inp.m_steering = 0.0
        inp.m_throttle = 0.25
        inp.m_braking = 0.0
        terrain.Synchronize(t)
        bmw.Synchronize(t, inp, terrain)
        terrain.Advance(sim_step)
        bmw.Advance(sim_step)
        t += sim_step

    # 2. Coasting ramp-steer sweep (3.5 s, zero throttle/brake => pure lateral grip)
    dt_log = 0.02
    n_sub = int(round(dt_log / sim_step))
    n_log = int(round(3.5 / dt_log))

    ay_lpf = LowPassFilter(dt_log, 6.0)
    ax_lpf = LowPassFilter(dt_log, 6.0)
    r_diff = LowPassDifferentiator(dt_log, 6.0)

    ay_g_hist, mu_f_hist, mu_r_hist = [], [], []
    for k in range(n_log):
        frac = k / max(n_log - 1, 1)
        inp.m_steering = 0.55 * frac  # ramps 0 -> ~16 deg road wheel
        inp.m_throttle = 0.0
        inp.m_braking = 0.0

        ax_sum, ay_sum = 0.0, 0.0
        for _ in range(n_sub):
            terrain.Synchronize(t)
            bmw.Synchronize(t, inp, terrain)
            terrain.Advance(sim_step)
            bmw.Advance(sim_step)
            t += sim_step
            com_loc = vehicle.GetCOMFrame().GetPos()
            a_loc = chassis.GetPointAcceleration(com_loc)
            ax_sum += float(a_loc.x)
            ay_sum += float(a_loc.y)

        ax = float(ax_lpf.update(ax_sum / n_sub))
        ay = float(ay_lpf.update(ay_sum / n_sub))
        w_loc = chassis.GetBody().GetAngVelLocal() if hasattr(chassis.GetBody(), "GetAngVelLocal") else chassis.GetBody().GetWvel_loc()
        r_dot = float(r_diff.update(float(w_loc.z)))

        delta = 0.5 * (float(vehicle.GetSteeringAngle(0, veh.LEFT)) + float(vehicle.GetSteeringAngle(0, veh.RIGHT)))
        Fz_f = vp.m * (vp.g * vp.lr - ax * vp.h_cg) / vp.L
        Fz_r = vp.m * (vp.g * vp.lf + ax * vp.h_cg) / vp.L
        Fy_f = (vp.m * ay * vp.lr + vp.Iz * r_dot) / (vp.L * np.cos(delta))
        Fy_r = (vp.m * ay * vp.lf - vp.Iz * r_dot) / vp.L

        ay_g_hist.append(abs(ay) / vp.g)
        mu_f_hist.append(abs(Fy_f) / Fz_f)
        mu_r_hist.append(abs(Fy_r) / Fz_r)

    # Use 99th percentile to ignore any single-step contact chatter
    mu_veh = float(np.percentile(ay_g_hist, 99))
    mu_f = float(np.percentile(mu_f_hist, 99))
    mu_r = float(np.percentile(mu_r_hist, 99))
    scale = mu_veh / mu_terrain
    print(
        f"mu_terrain={mu_terrain:.2f} -> peak |ay|/g={mu_veh:.3f} "
        f"(front={mu_f:.3f}, rear={mu_r:.3f}) | tmeasy_mu_scale={scale:.3f}"
    )
    return scale


# =============================================================================
# 2. Open-Loop Maneuver 1: Slowly Increasing Steer (SIS) Ramp -> Fit Ca_f, Ca_r
# =============================================================================

def run_sis_maneuver(vp: VehicleParams, ep: EstimatorParams, mu_surface: float = 0.85):
    """Constant-speed slowly increasing steer ramp to excite linear through saturated lateral slip."""
    sim_step = 0.002
    dt = ep.dt
    v_target = 15.0
    duration = 10.0

    bmw, terrain = create_open_loop_bmw(v_init=v_target, mu_surface=mu_surface, sim_step=sim_step)

    # Measure static geometry & max steering angle after brief settle
    inputs = veh.DriverInputs()
    inputs.m_steering = 0.0
    inputs.m_throttle = 0.0
    inputs.m_braking = 0.0
    t = 0.0
    for _ in range(int(round(0.4 / sim_step))):
        terrain.Synchronize(t)
        bmw.Synchronize(t, inputs, terrain)
        terrain.Advance(sim_step)
        bmw.Advance(sim_step)
        t += sim_step

    geom = extract_vehicle_geometry(bmw)
    # Update vp with exact PyChrono mass/geometry before force reconstruction
    for k, v in geom.items():
        setattr(vp, k, v)

    r_diff = LowPassDifferentiator(dt, ep.lpf_cutoff_hz, shape=())
    w_diff = LowPassDifferentiator(dt, ep.lpf_cutoff_hz, shape=(4,))

    records = []
    n_outer = int(round(duration / dt))
    n_inner = int(round(dt / sim_step))

    for k in range(n_outer):
        t_man = k * dt
        # Hold straight for 0.5s, then ramp steering from 0 -> 0.85
        steer_cmd = 0.0 if t_man < 0.5 else min(0.85, 0.85 * (t_man - 0.5) / (duration - 1.5))

        sig = read_signals(bmw, terrain)
        # Simple speed-hold throttle controller
        v_err = v_target - sig["vx"]
        inputs.m_steering = float(steer_cmd)
        inputs.m_throttle = float(np.clip(0.18 + 0.12 * v_err, 0.0, 0.75))
        inputs.m_braking = 0.0

        for _ in range(n_inner):
            terrain.Synchronize(t)
            bmw.Synchronize(t, inputs, terrain)
            terrain.Advance(sim_step)
            bmw.Advance(sim_step)
            t += sim_step

        sig = read_signals(bmw, terrain)
        r_dot = float(r_diff.update(sig["r"]))
        w_dot = w_diff.update(sig["omega_w"])

        if t_man >= 0.6 and sig["vx"] >= 8.0:
            rec = reconstruct_axle_data(sig, r_dot, w_dot, vp, ep)
            rec["t"] = t_man
            rec["steer_cmd"] = steer_cmd
            rec["delta"] = sig["delta"]
            rec["vx"] = sig["vx"]
            records.append(rec)

    # Estimate max_steer_rad from the highest steering command reached
    valid_steer = [r for r in records if r["steer_cmd"] > 0.2]
    if valid_steer:
        ratios = [abs(r["delta"]) / r["steer_cmd"] for r in valid_steer]
        geom["max_steer_rad"] = float(np.median(ratios))

    return geom, records


# =============================================================================
# 3. Open-Loop Maneuver 2: Straight-Line Accel + Braking -> Fit Cx_f, Cx_r
# =============================================================================

def run_longitudinal_maneuver(vp: VehicleParams, ep: EstimatorParams, mu_surface: float = 0.85):
    """Straight-line full-throttle acceleration followed by progressive braking ramp."""
    sim_step = 0.002
    dt = ep.dt
    duration = 8.5

    bmw, terrain = create_open_loop_bmw(v_init=8.0, mu_surface=mu_surface, sim_step=sim_step)
    inputs = veh.DriverInputs()
    inputs.m_steering = 0.0

    r_diff = LowPassDifferentiator(dt, ep.lpf_cutoff_hz, shape=())
    w_diff = LowPassDifferentiator(dt, ep.lpf_cutoff_hz, shape=(4,))

    records = []
    t = 0.0
    n_outer = int(round(duration / dt))
    n_inner = int(round(dt / sim_step))

    for k in range(n_outer):
        t_man = k * dt
        if t_man < 0.4:
            throttle, braking = 0.0, 0.0
        elif t_man < 3.4:
            # Ramp throttle 0 -> 1.0 to excite positive rear slip
            throttle = min(1.0, (t_man - 0.4) / 2.2)
            braking = 0.0
        elif t_man < 3.8:
            throttle, braking = 0.0, 0.0
        else:
            # Progressive braking 0 -> 1.0 to excite negative front & rear slip
            throttle = 0.0
            braking = min(1.0, (t_man - 3.8) / 3.2)

        inputs.m_steering = 0.0
        inputs.m_throttle = float(throttle)
        inputs.m_braking = float(braking)

        for _ in range(n_inner):
            terrain.Synchronize(t)
            bmw.Synchronize(t, inputs, terrain)
            terrain.Advance(sim_step)
            bmw.Advance(sim_step)
            t += sim_step

        sig = read_signals(bmw, terrain)
        r_dot = float(r_diff.update(sig["r"]))
        w_dot = w_diff.update(sig["omega_w"])

        if t_man >= 0.5 and sig["vx"] >= 4.0:
            rec = reconstruct_axle_data(sig, r_dot, w_dot, vp, ep)
            rec["t"] = t_man
            rec["throttle"] = throttle
            rec["braking"] = braking
            rec["vx"] = sig["vx"]
            records.append(rec)

        if t_man > 4.0 and sig["vx"] < 3.0:
            break

    return records


# =============================================================================
# 4. Dugoff Stiffness Fitting & Estimator Threshold Calibration
# =============================================================================

def fit_cornering_stiffness(records, axle: str, mu_true: float, Cx_nom: float, Ca_init: float):
    """Nonlinear least-squares fit of Ca_i to reconstructed Dugoff Fy_i."""
    tan_a = np.array([r[f"tan_a{axle}"] for r in records])
    kappa = np.array([r[f"kappa_{axle}"] for r in records])
    Fz = np.array([r[f"Fz_{axle}"] for r in records])
    Fy_meas = np.array([r[f"Fy_{axle}"] for r in records])

    # Keep well-conditioned slip range (avoid near-zero noise and extreme spinout)
    mask = (np.abs(tan_a) > 0.01) & (np.abs(tan_a) < 0.35)
    tan_a, kappa, Fz, Fy_meas = tan_a[mask], kappa[mask], Fz[mask], Fy_meas[mask]

    def residuals(theta):
        Ca = theta[0]
        Fy_pred = np.array([
            dugoff_forces_np(k, ta, fz, mu_true, Cx_nom, Ca)[1]
            for k, ta, fz in zip(kappa, tan_a, Fz)
        ])
        return Fy_pred - Fy_meas

    res = least_squares(residuals, x0=[Ca_init], bounds=([2e4], [4e5]), loss="soft_l1", f_scale=400.0)
    Ca_opt = float(res.x[0])
    Fy_pred = np.array([
        dugoff_forces_np(k, ta, fz, mu_true, Cx_nom, Ca_opt)[1]
        for k, ta, fz in zip(kappa, tan_a, Fz)
    ])
    rmse = float(np.sqrt(np.mean((Fy_pred - Fy_meas) ** 2)))
    ss_res = np.sum((Fy_meas - Fy_pred) ** 2)
    ss_tot = np.sum((Fy_meas - np.mean(Fy_meas)) ** 2) + 1e-9
    r2 = float(1.0 - ss_res / ss_tot)
    return Ca_opt, rmse, r2, (tan_a, Fy_meas, Fy_pred)


def fit_longitudinal_stiffness(records, axle: str, mu_true: float, Ca_fit: float, Cx_init: float):
    """Nonlinear least-squares fit of Cx_i to reconstructed Dugoff Fx_i."""
    tan_a = np.array([r[f"tan_a{axle}"] for r in records])
    kappa = np.array([r[f"kappa_{axle}"] for r in records])
    Fz = np.array([r[f"Fz_{axle}"] for r in records])
    Fx_meas = np.array([r[f"Fx_{axle}"] for r in records])

    mask = (np.abs(kappa) > 0.008) & (np.abs(kappa) < 0.40)
    tan_a, kappa, Fz, Fx_meas = tan_a[mask], kappa[mask], Fz[mask], Fx_meas[mask]

    def residuals(theta):
        Cx = theta[0]
        Fx_pred = np.array([
            dugoff_forces_np(k, ta, fz, mu_true, Cx, Ca_fit)[0]
            for k, ta, fz in zip(kappa, tan_a, Fz)
        ])
        return Fx_pred - Fx_meas

    res = least_squares(residuals, x0=[Cx_init], bounds=([3e4], [5e5]), loss="soft_l1", f_scale=500.0)
    Cx_opt = float(res.x[0])
    Fx_pred = np.array([
        dugoff_forces_np(k, ta, fz, mu_true, Cx_opt, Ca_fit)[0]
        for k, ta, fz in zip(kappa, tan_a, Fz)
    ])
    rmse = float(np.sqrt(np.mean((Fx_pred - Fx_meas) ** 2)))
    ss_res = np.sum((Fx_meas - Fx_pred) ** 2)
    ss_tot = np.sum((Fx_meas - np.mean(Fx_meas)) ** 2) + 1e-9
    r2 = float(1.0 - ss_res / ss_tot)
    return Cx_opt, rmse, r2, (kappa, Fx_meas, Fx_pred)


def calibrate_estimator_thresholds(sis_records, vp: VehicleParams, mu_true: float):
    """
    Computes empirical saturation ratio f_meas, combined slip s_slip, and
    innovation noise scale sigma_e (Eq. 10-17) from the SIS maneuver.
    """
    s_all, f_all, lam_all, res_active = [], [], [], []

    for r in sis_records:
        for axle, Cx, Ca in [("f", vp.Cx_f, vp.Ca_f), ("r", vp.Cx_r, vp.Ca_r)]:
            kappa = r[f"kappa_{axle}"]
            tan_a = r[f"tan_a{axle}"]
            Fz = r[f"Fz_{axle}"]
            F_tot = float(np.hypot(r[f"Fx_{axle}"], r[f"Fy_{axle}"]))
            _, _, F_lin, lam_D = dugoff_forces_np(kappa, tan_a, Fz, mu_true, Cx, Ca)
            s_slip = float(np.hypot(kappa, tan_a))

            if F_lin > 250.0:
                f_meas = F_tot / F_lin
                s_all.append(s_slip)
                f_all.append(f_meas)
                lam_all.append(lam_D)

                # Quasi-linear regression residual in the nonlinear regime (Eq. 10-12)
                if lam_D < 1.0:
                    phi = Fz * (1.0 - 0.5 * lam_D)
                    res_active.append(F_tot - phi * mu_true)

    s_all = np.array(s_all)
    f_all = np.array(f_all)
    lam_all = np.array(lam_all)

    # Locate linear-to-nonlinear knee (where lam_D crosses 1.0)
    knee_mask = (lam_all >= 0.85) & (lam_all <= 1.10)
    knee_s = float(np.median(s_all[knee_mask])) if np.any(knee_mask) else 0.055
    knee_f = float(np.percentile(f_all[knee_mask], 35)) if np.any(knee_mask) else 0.88

    # High-slip unconditional threshold (where lam_D <= 0.65)
    sat_mask = lam_all <= 0.65
    s_th = float(np.percentile(s_all[sat_mask], 25)) if np.any(sat_mask) else max(0.08, 1.4 * knee_s)

    # Innovation scale sigma_e from empirical RMS residual in active regime
    sigma_e = float(np.sqrt(np.mean(np.square(res_active)))) if len(res_active) > 10 else 650.0

    est_updates = {
        "s_min": round(float(np.clip(0.45 * knee_s, 0.015, 0.04)), 4),
        "s_th": round(float(np.clip(s_th, 0.06, 0.14)), 4),
        "gamma_sat": round(float(np.clip(knee_f, 0.80, 0.92)), 3),
        "lam_gate": 1.05,
        "sigma_e": round(float(np.clip(sigma_e, 250.0, 1500.0)), 1),
    }
    return est_updates, (s_all, f_all, lam_all)


# =============================================================================
# 5. Diagnostic Plot & Parameter Printout
# =============================================================================

def plot_fit_diagnostics(lat_f, lat_r, lon_f, lon_r, gate_data, outdir: str, show: bool):
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    def _plot_curve(ax, x, y_m, y_p, xlabel, ylabel, title):
        order = np.argsort(x)
        ax.scatter(x, y_m, s=8, alpha=0.45, label="Reconstructed (PyChrono)")
        ax.plot(x[order], y_p[order], "r-", lw=2.0, label="Fitted Dugoff")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    _plot_curve(axes[0, 0], *lat_f, "$\\tan(\\alpha_f)$", "$F_{y,f}$ [N]", "Front Lateral Fit ($C_{\\alpha,f}$)")
    _plot_curve(axes[0, 1], *lat_r, "$\\tan(\\alpha_r)$", "$F_{y,r}$ [N]", "Rear Lateral Fit ($C_{\\alpha,r}$)")
    _plot_curve(axes[1, 0], *lon_f, "$\\kappa_f$", "$F_{x,f}$ [N]", "Front Longitudinal Fit ($C_{x,f}$)")
    _plot_curve(axes[1, 1], *lon_r, "$\\kappa_r$", "$F_{x,r}$ [N]", "Rear Longitudinal Fit ($C_{x,r}$)")

    s_all, f_all, lam_all = gate_data
    sc = axes[0, 2].scatter(s_all, f_all, c=np.clip(lam_all, 0, 2.0), s=10, cmap="viridis", alpha=0.7)
    plt.colorbar(sc, ax=axes[0, 2], label="$\\lambda_D$")
    axes[0, 2].axhline(0.88, color="r", ls="--", lw=1.2, label="Nominal $\\gamma_{sat}$")
    axes[0, 2].set_xlabel("Combined Slip $s_{slip}$ [-]")
    axes[0, 2].set_ylabel("$f_{meas} = F_{tot} / F_{lin}$")
    axes[0, 2].set_ylim(0.2, 1.3)
    axes[0, 2].set_title("Saturation Knee & Excitation Gate")
    axes[0, 2].legend(fontsize=8)
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 2].axis("off")
    fig.tight_layout()
    out_path = os.path.join(outdir, "tire_fit_diagnostics.png")
    fig.savefig(out_path, dpi=200)
    print(f"Saved diagnostic plot to: {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Open-Loop BMW E90 Dugoff Tire & Vehicle Calibration")
    parser.add_argument("--mu", type=float, default=0.85, help="Ground-truth dry asphalt friction")
    parser.add_argument("--outdir", type=str, default="results", help="Output directory for fit plots")
    parser.add_argument("--no-show", action="store_true", help="Save plot without displaying window")
    args = parser.parse_args()

    vp_default = VehicleParams()
    vp_fit = VehicleParams()
    ep_default = EstimatorParams()

    print(f"[1/3] Running SIS ramp on BMW E90 (mu={args.mu:.2f})...")
    geom, sis_records = run_sis_maneuver(vp_fit, ep_default, mu_surface=args.mu)

    print(f"[2/3] Running straight-line accel/brake maneuver (mu={args.mu:.2f})...")
    lon_records = run_longitudinal_maneuver(vp_fit, ep_default, mu_surface=args.mu)

    print("[3/3] Fitting Dugoff stiffnesses (Ca_f, Ca_r, Cx_f, Cx_r) & gate thresholds...")
    # Pass 1: Lateral stiffnesses using nominal Cx
    Ca_f, rmse_yf, r2_yf, lat_f = fit_cornering_stiffness(
        sis_records, "f", args.mu, vp_fit.Cx_f, vp_fit.Ca_f
    )
    Ca_r, rmse_yr, r2_yr, lat_r = fit_cornering_stiffness(
        sis_records, "r", args.mu, vp_fit.Cx_r, vp_fit.Ca_r
    )

    # Pass 2: Longitudinal stiffnesses using fitted Ca
    Cx_f, rmse_xf, r2_xf, lon_f = fit_longitudinal_stiffness(
        lon_records, "f", args.mu, Ca_f, vp_fit.Cx_f
    )
    Cx_r, rmse_xr, r2_xr, lon_r = fit_longitudinal_stiffness(
        lon_records, "r", args.mu, Ca_r, vp_fit.Cx_r
    )

    # Pass 3: Refine Ca with fitted Cx (combined-slip consistency)
    Ca_f, rmse_yf, r2_yf, lat_f = fit_cornering_stiffness(sis_records, "f", args.mu, Cx_f, Ca_f)
    Ca_r, rmse_yr, r2_yr, lat_r = fit_cornering_stiffness(sis_records, "r", args.mu, Cx_r, Ca_r)

    vp_fit.Ca_f, vp_fit.Ca_r = Ca_f, Ca_r
    vp_fit.Cx_f, vp_fit.Cx_r = Cx_f, Cx_r

    # Extract brake split and peak longitudinal forces from maneuver 2
    brake_recs = [r for r in lon_records if r["braking"] > 0.35 and (r["Fx_f"] + r["Fx_r"]) < -2000.0]
    if brake_recs:
        bf_ratios = [r["Fx_f"] / (r["Fx_f"] + r["Fx_r"]) for r in brake_recs]
        vp_fit.gamma_brake_f = float(np.clip(np.median(bf_ratios), 0.50, 0.80))
        vp_fit.gamma_brake_r = round(1.0 - vp_fit.gamma_brake_f, 4)

    drive_recs = [r for r in lon_records if r["throttle"] > 0.8]
    if drive_recs:
        vp_fit.max_drive_force = float(np.percentile([r["Fx_f"] + r["Fx_r"] for r in drive_recs], 95))
    if brake_recs:
        vp_fit.max_brake_force = float(np.percentile([-(r["Fx_f"] + r["Fx_r"]) for r in brake_recs], 95))
    if "max_steer_rad" in geom:
        vp_fit.max_steer_rad = geom["max_steer_rad"]

    # Calibrate excitation gate & sigma_e
    est_updates, gate_data = calibrate_estimator_thresholds(sis_records, vp_fit, args.mu)

    # -------------------------------------------------------------------------
    # Print Fit Quality & Diff Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("DUGOFF TIRE FIT QUALITY (Dry Asphalt, mu = %.2f)" % args.mu)
    print("=" * 78)
    print(f"  Front Lateral  (Ca_f = {Ca_f:9.1f} N/rad) | RMSE = {rmse_yf:6.1f} N | R^2 = {r2_yf:.4f}")
    print(f"  Rear  Lateral  (Ca_r = {Ca_r:9.1f} N/rad) | RMSE = {rmse_yr:6.1f} N | R^2 = {r2_yr:.4f}")
    print(f"  Front Longit.  (Cx_f = {Cx_f:9.1f} N    ) | RMSE = {rmse_xf:6.1f} N | R^2 = {r2_xf:.4f}")
    print(f"  Rear  Longit.  (Cx_r = {Cx_r:9.1f} N    ) | RMSE = {rmse_xr:6.1f} N | R^2 = {r2_xr:.4f}")

    vp_fields = [
        "m", "Iz", "lf", "lr", "h_cg", "Re", "Iw",
        "Cx_f", "Cx_r", "Ca_f", "Ca_r",
        "gamma_brake_f", "gamma_brake_r",
        "max_steer_rad", "max_drive_force", "max_brake_force",
    ]
    print("\n" + "=" * 78)
    print("PARAMETERS TO UPDATE IN params.py")
    print("=" * 78)
    print(f"{'Parameter':<20} | {'Current Default':>15} | {'Fitted Value':>15}")
    print("-" * 78)
    for f in vp_fields:
        print(f"VehicleParams.{f:<6} | {getattr(vp_default, f):15.4f} | {getattr(vp_fit, f):15.4f}")
    for k, v in est_updates.items():
        print(f"Estimator.{k:<10} | {getattr(ep_default, k):15.4f} | {v:15.4f}")

    # Copy-pasteable Python block
    print("\n--- Copy into params.py -> VehicleParams ---")
    for f in vp_fields:
        val = getattr(vp_fit, f)
        print(f"    {f}: float = {val:.4f}" if val < 10.0 else f"    {f}: float = {val:.1f}")

    print("\n--- Copy into params.py -> EstimatorParams ---")
    for k, v in est_updates.items():
        print(f"    {k}: float = {v}")
    print("=" * 78 + "\n")

    plot_fit_diagnostics(lat_f, lat_r, lon_f, lon_r, gate_data, args.outdir, show=not args.no_show)

    s1 = measure_peak_adhesion(0.25, dump_plots=True)
    s2 = measure_peak_adhesion(0.40)
    s3 = measure_peak_adhesion(0.80)
    print(f"\nRecommended VehicleParams.tmeasy_mu_scale = {np.mean([s1, s2, s3]):.3f}")


if __name__ == "__main__":
    main()