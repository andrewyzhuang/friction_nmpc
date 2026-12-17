"""
simulation.py
PyChrono BMW E90 multibody co-simulation pairing the Slip-Gated VFF-RLS
Dugoff estimator with the CasADi/IPOPT Friction-Adaptive NMPC across
Scenarios 1 and 2 (Section II.D.3).

Usage:
    python simulation.py --scenario 1 --modes proposed fixed oracle ungated_rls
    python simulation.py --scenario 2 --modes all
"""

import argparse
import os
from typing import Optional
import numpy as np

import pychrono as chrono
import pychrono.vehicle as veh

from params import VehicleParams, EstimatorParams, NMPCParams, get_scenario_config
from vehicle_dynamics import ConstantRadiusPath, DoubleLaneChangePath, ReferencePath
from estimator import SlipGatedVFFRLSEstimator, SensorMeasurement
from nmpc_solver import FrictionAdaptiveNMPC
from plotting import compute_metrics, print_metrics_table, plot_scenario_results

# Compatibility shim for PyChrono 8.x (ChVectorD) vs 9.x (ChVector3d)
ChVec3 = getattr(chrono, "ChVector3d", getattr(chrono, "ChVectorD", None))
ChQuat = getattr(chrono, "ChQuaterniond", getattr(chrono, "ChQuaternionD", None))
ChCoordsys = getattr(chrono, "ChCoordsysd", getattr(chrono, "ChCoordsysD", None))


# =============================================================================
# 1. Spatially Varying Terrain Friction Functors
# =============================================================================

class SpatiallyVaryingFlatTerrain(veh.ChTerrain):
    """Flat z=0 ChTerrain subclass with spatially varying friction coefficient."""

    def __init__(self, mu_fn):
        super().__init__()
        self._mu_fn = mu_fn

    def GetHeight(self, loc):
        return 0.0

    def GetPoint(self, loc):
        return ChVec3(loc.x, loc.y, 0.0)

    def GetNormal(self, loc):
        return ChVec3(0.0, 0.0, 1.0)

    def GetCoefficientFriction(self, loc):
        return float(self._mu_fn(loc))


def make_scenario1_mu_fn(
    path: ConstantRadiusPath,
    ice_start_s: float,
    ice_end_s: Optional[float],
    mu_high: float,
    mu_low: float,
):
    """Dry asphalt (mu_high) with an ice patch (mu_low) on [ice_start_s, ice_end_s)."""
    ice_start_theta = ice_start_s / path.R
    ice_end_theta = (ice_end_s / path.R) if ice_end_s is not None else float("inf")

    def _mu_fn(loc):
        dx = loc.x
        dy = loc.y - path.R
        theta = np.arctan2(dx, -dy)
        if theta < -0.5:
            theta += 2.0 * np.pi
        in_ice = (theta >= ice_start_theta) and (theta < ice_end_theta)
        return float(mu_low if in_ice else mu_high)

    return _mu_fn


# =============================================================================
# 2. PyChrono BMW E90 Plant Interface
# =============================================================================

class PyChronoBMWE90Plant:
    """Encapsulates the PyChrono BMW E90 multibody vehicle and RigidTerrain."""

    def __init__(self, scenario_id: int, path: ReferencePath, vp: VehicleParams):
        self.vp = vp
        self.cfg = get_scenario_config(scenario_id)
        self.path = path
        self.sim_step = 0.002  # 500 Hz multibody integration step

        # Ensure Chrono vehicle data path is set
        veh.SetVehicleDataPath(chrono.GetChronoDataPath() + 'vehicle/')

        # Initialize BMW E90 on a short straight lead-in so suspension & driveline
        # settle at v_ref near (0, 0) before closed-loop control begins.
        settle_time = 1.0
        init_loc = ChVec3(-0.95 * self.cfg.v_ref, 0.0, 0.35)
        init_rot = ChQuat(1.0, 0.0, 0.0, 0.0)

        self.bmw = veh.BMW_E90()
        self.bmw.SetContactMethod(chrono.ChContactMethod_NSC)
        self.bmw.SetChassisFixed(False)
        self.bmw.SetInitPosition(ChCoordsys(init_loc, init_rot))
        self.bmw.SetInitFwdVel(self.cfg.v_ref)
        omega0 = self.cfg.v_ref / self.vp.Re
        self.bmw.SetInitWheelAngVel([omega0, omega0, omega0, omega0])
        self.bmw.SetTireType(veh.TireModelType_TMEASY)
        self.bmw.SetTireStepSize(self.sim_step)
        self.bmw.Initialize()

        self.bmw.SetChassisVisualizationType(chrono.VisualizationType_NONE)
        self.bmw.SetSuspensionVisualizationType(chrono.VisualizationType_NONE)
        self.bmw.SetSteeringVisualizationType(chrono.VisualizationType_NONE)
        self.bmw.SetWheelVisualizationType(chrono.VisualizationType_NONE)
        self.bmw.SetTireVisualizationType(chrono.VisualizationType_NONE)

        self.vehicle = self.bmw.GetVehicle()
        self.system = self.bmw.GetSystem()

        # Build flat terrain: ChTerrain subclass for Scenario 1 (spatial mu drop),
        # uniform RigidTerrain patch for Scenario 2.
        mu_high_terr = self.cfg.mu_high / self.vp.tmeasy_mu_scale
        mu_low_terr = self.cfg.mu_low / self.vp.tmeasy_mu_scale

        if scenario_id == 1:
            mu_fn = make_scenario1_mu_fn(
                path, self.cfg.ice_start_s, self.cfg.ice_end_s, mu_high_terr, mu_low_terr
            )
            self.terrain = SpatiallyVaryingFlatTerrain(mu_fn)
        else:
            self.terrain = veh.RigidTerrain(self.system)
            patch_mat = chrono.ChContactMaterialNSC()
            patch_mat.SetFriction(mu_low_terr)
            patch_mat.SetRestitution(0.01)
            patch = self.terrain.AddPatch(
                patch_mat,
                ChCoordsys(ChVec3(100.0, 50.0, 0.0), ChQuat(1.0, 0.0, 0.0, 0.0)),
                600.0,
                600.0,
            )
            patch.SetColor(chrono.ChColor(0.8, 0.8, 0.5))
            self.terrain.Initialize()

        # Low-level driver inputs struct
        self.driver_inputs = veh.DriverInputs()
        self.driver_inputs.m_steering = 0.0
        self.driver_inputs.m_throttle = 0.0
        self.driver_inputs.m_braking = 0.0

        self.time = 0.0
        self._last_ax_avg = 0.0
        self._last_ay_avg = 0.0

        # Settle suspension, tire contact, and driveline before t=0
        n_settle = int(round(settle_time / self.sim_step))
        ax_sum, ay_sum = 0.0, 0.0
        for _ in range(n_settle):
            chassis = self.vehicle.GetChassis()
            com_loc = self.vehicle.GetCOMFrame().GetPos()
            v_glob = chassis.GetPointVelocity(com_loc)
            v_loc = chassis.GetRot().RotateBack(v_glob)
            v_err = self.cfg.v_ref - float(v_loc.x)
            self.driver_inputs.m_steering = 0.0
            self.driver_inputs.m_throttle = float(np.clip(0.35 + 0.40 * v_err, 0.0, 1.0))
            self.driver_inputs.m_braking = 0.0
            self.terrain.Synchronize(self.time)
            self.bmw.Synchronize(self.time, self.driver_inputs, self.terrain)
            self.terrain.Advance(self.sim_step)
            self.bmw.Advance(self.sim_step)
            self.time += self.sim_step
            a_loc = chassis.GetPointAcceleration(com_loc)
            ax_sum += float(a_loc.x)
            ay_sum += float(a_loc.y)
        if n_settle > 0:
            self._last_ax_avg = ax_sum / n_settle
            self._last_ay_avg = ay_sum / n_settle

        self.time = 0.0
        self.driver_inputs.m_steering = 0.0
        self.driver_inputs.m_throttle = 0.0
        self.driver_inputs.m_braking = 0.0

    def apply_commands(self, delta_cmd: float, Fx_cmd: float):
        """Maps NMPC (delta_1*, Fx_cmd_1*) to normalized PyChrono DriverInputs."""
        self.driver_inputs.m_steering = float(np.clip(delta_cmd / self.vp.max_steer_rad, -1.0, 1.0))
        if Fx_cmd >= 0.0:
            self.driver_inputs.m_throttle = float(np.clip(Fx_cmd / self.vp.max_drive_force, 0.0, 1.0))
            self.driver_inputs.m_braking = 0.0
        else:
            self.driver_inputs.m_throttle = 0.0
            self.driver_inputs.m_braking = float(np.clip(-Fx_cmd / self.vp.max_brake_force, 0.0, 1.0))

    def step(self, duration: float):
        """Advances the multibody plant by `duration` seconds."""
        n_steps = int(round(duration / self.sim_step))
        chassis = self.vehicle.GetChassis()
        ax_sum, ay_sum = 0.0, 0.0
        for _ in range(n_steps):
            self.terrain.Synchronize(self.time)
            self.bmw.Synchronize(self.time, self.driver_inputs, self.terrain)
            self.terrain.Advance(self.sim_step)
            self.bmw.Advance(self.sim_step)
            self.time += self.sim_step
            com_loc = self.vehicle.GetCOMFrame().GetPos()
            a_loc = chassis.GetPointAcceleration(com_loc)
            ax_sum += float(a_loc.x)
            ay_sum += float(a_loc.y)
        if n_steps > 0:
            self._last_ax_avg = ax_sum / n_steps
            self._last_ay_avg = ay_sum / n_steps

    def _query_wheel_signals(self) -> tuple[np.ndarray, np.ndarray]:
        """Extracts wheel angular speeds [FL, FR, RL, RR] and net torques."""
        axles_sides = [
            (0, veh.LEFT),
            (0, veh.RIGHT),
            (1, veh.LEFT),
            (1, veh.RIGHT),
        ]
        omega_w = np.zeros(4, dtype=float)
        torque_w = np.zeros(4, dtype=float)
        driveline = self.vehicle.GetDriveline()

        for idx, (axle, side) in enumerate(axles_sides):
            omega_w[idx] = float(self.vehicle.GetWheel(axle, side).GetState().omega)

            # Drive torque from driveline subsystem
            t_drive = 0.0
            if driveline is not None and hasattr(driveline, "GetSpindleTorque"):
                try:
                    t_drive = float(driveline.GetSpindleTorque(axle, side))
                except Exception:
                    t_drive = 0.0

            # Brake torque opposing wheel rotation
            t_brake = 0.0
            brake = self.vehicle.GetBrake(axle, side)
            if brake is not None and hasattr(brake, "GetBrakeTorque"):
                t_brake = float(brake.GetBrakeTorque())
            t_brake_signed = -np.sign(omega_w[idx]) * abs(t_brake)

            torque_w[idx] = t_drive + t_brake_signed

        return omega_w, torque_w

    def get_state_and_measurement(self) -> tuple[dict, SensorMeasurement]:
        """Reads chassis kinematics, wheel signals, and ground-truth terrain mu."""
        chassis = self.vehicle.GetChassis()
        rot = self.vehicle.GetRot()
        com_loc = self.vehicle.GetCOMFrame().GetPos()
        pos = rot.Rotate(com_loc) + self.vehicle.GetPos()

        # Heading (yaw angle) from chassis rotation
        # Chrono vehicle frame: +X forward, +Y left, +Z up
        eul = rot.GetCardanAnglesXYZ()
        psi = float(eul.z)

        # Velocities and accelerations at the vehicle CG expressed in vehicle local frame
        v_global = chassis.GetPointVelocity(com_loc)
        v_local = rot.RotateBack(v_global)
        w_local = chassis.GetBody().GetAngVelLocal() if hasattr(chassis.GetBody(), "GetAngVelLocal") else chassis.GetBody().GetWvel_loc()

        vx = float(v_local.x)
        vy = float(v_local.y)
        r = float(w_local.z)
        ax = float(self._last_ax_avg)
        ay = float(self._last_ay_avg)

        # Mean front road-wheel steering angle
        delta_fl = float(self.vehicle.GetSteeringAngle(0, veh.LEFT))
        delta_fr = float(self.vehicle.GetSteeringAngle(0, veh.RIGHT))
        delta = 0.5 * (delta_fl + delta_fr)

        omega_w, torque_w = self._query_wheel_signals()
        mu_true = float(self.vp.tmeasy_mu_scale * self.terrain.GetCoefficientFriction(pos))

        state = {
            "X": float(pos.x),
            "Y": float(pos.y),
            "psi": psi,
            "vx": vx,
            "vy": vy,
            "r": r,
            "delta": delta,
            "mu_true": mu_true,
        }
        meas = SensorMeasurement(
            vx=vx,
            vy=vy,
            r=r,
            ax=ax,
            ay=ay,
            delta=delta,
            omega_w=omega_w,
            torque_w=torque_w,
            mu_true=mu_true,
        )
        return state, meas


# =============================================================================
# 3. Closed-Loop Simulation Runner
# =============================================================================

def run_single_simulation(scenario_id: int, mode: str) -> dict:
    """Runs one closed-loop benchmark trial and returns the logged time series."""
    vp = VehicleParams()
    ep = EstimatorParams()
    np_cfg = NMPCParams()
    sc = get_scenario_config(scenario_id)

    if scenario_id == 1:
        path = ConstantRadiusPath(radius=sc.corner_radius)
    else:
        path = DoubleLaneChangePath(sc.dlc_start_s, sc.dlc_length, sc.dlc_width)

    plant = PyChronoBMWE90Plant(scenario_id, path, vp)
    estimator = SlipGatedVFFRLSEstimator(vp, ep, mode=mode)
    nmpc = FrictionAdaptiveNMPC(vp, np_cfg)

    n_est_per_mpc = max(1, int(round(np_cfg.dt / ep.dt)))
    total_steps = int(round(sc.duration / ep.dt))

    # Logging buffers
    log = {
        "scenario_id": scenario_id,
        "mode": mode,
        "t": [],
        "X": [],
        "Y": [],
        "psi": [],
        "s": [],
        "e_y": [],
        "e_psi": [],
        "vx": [],
        "vy": [],
        "r": [],
        "beta": [],
        "delta": [],
        "delta_cmd": [],
        "Fx_cmd": [],
        "mu_true": [],
        "mu_hat": [],
        "P": [],
        "lam_ff": [],
        "gate_f": [],
        "gate_r": [],
        "solve_time_ms": [],
    }

    s_hint = 0.0
    delta_cmd = 0.0
    Fx_cmd = 0.0
    last_solve_ms = 0.0

    print(f"[Scenario {scenario_id} | {mode:11s}] Starting {sc.duration:.1f}s co-simulation...")

    for k in range(total_steps):
        state, meas = plant.get_state_and_measurement()
        s, e_y, e_psi = path.global_to_frenet(state["X"], state["Y"], state["psi"], s_hint)
        s_hint = s

        # Update friction estimator at estimator rate (1 / ep.dt)
        est_out = estimator.update(meas)

        # Solve Friction-Adaptive NMPC at control rate (1 / np_cfg.dt)
        if k % n_est_per_mpc == 0:
            x0 = np.array([
                max(state["vx"], np_cfg.v_min),
                state["vy"],
                state["r"],
                e_y,
                e_psi,
                s,
                state["delta"],
                Fx_cmd,
            ], dtype=float)
            sol = nmpc.solve(x0=x0, mu_hat=est_out.mu_hat, v_ref=sc.v_ref, path=path)
            delta_cmd = sol["delta_cmd"]
            Fx_cmd = sol["Fx_cmd"]
            last_solve_ms = sol["solve_time_ms"]

        # Apply commands and advance PyChrono plant
        plant.apply_commands(delta_cmd, Fx_cmd)
        plant.step(ep.dt)

        # Log step
        beta = np.arctan2(state["vy"], max(state["vx"], 0.5))
        log["t"].append(plant.time)
        log["X"].append(state["X"])
        log["Y"].append(state["Y"])
        log["psi"].append(state["psi"])
        log["s"].append(s)
        log["e_y"].append(e_y)
        log["e_psi"].append(e_psi)
        log["vx"].append(state["vx"])
        log["vy"].append(state["vy"])
        log["r"].append(state["r"])
        log["beta"].append(beta)
        log["delta"].append(state["delta"])
        log["delta_cmd"].append(delta_cmd)
        log["Fx_cmd"].append(Fx_cmd)
        log["mu_true"].append(state["mu_true"])
        log["mu_hat"].append(est_out.mu_hat)
        log["P"].append(est_out.P)
        log["lam_ff"].append(est_out.lam_ff)
        log["gate_f"].append(est_out.gate_f)
        log["gate_r"].append(est_out.gate_r)
        if k % n_est_per_mpc == 0:
            log["solve_time_ms"].append(last_solve_ms)

        # Early termination safety guard on extreme spin-out / lane departure
        if abs(e_y) > 12.0 or state["vx"] < 1.0:
            print(f"  -> Terminated early at t={plant.time:.2f}s (e_y={e_y:.2f}m, vx={state['vx']:.2f}m/s)")
            break

    # Convert lists to NumPy arrays
    for key in list(log.keys()):
        if isinstance(log[key], list):
            log[key] = np.array(log[key], dtype=float)

    return log


def main():
    parser = argparse.ArgumentParser(description="ME 568 Adaptive NMPC + VFF-RLS PyChrono Simulation")
    parser.add_argument("--scenario", type=int, default=1, choices=[1, 2], help="Scenario 1 or 2")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["proposed", "fixed", "oracle", "ungated_rls"],
        help="Controller modes to run ('all' or subset of proposed, fixed, oracle, ungated_rls)",
    )
    parser.add_argument("--outdir", type=str, default="results", help="Directory for logs and plots")
    parser.add_argument("--no-show", action="store_true", help="Save figures without interactive display")
    args = parser.parse_args()

    modes = ["proposed", "fixed", "oracle", "ungated_rls"] if "all" in args.modes else args.modes
    os.makedirs(args.outdir, exist_ok=True)

    vp = VehicleParams()
    np_cfg = NMPCParams()
    sc = get_scenario_config(args.scenario)
    path = (
        ConstantRadiusPath(sc.corner_radius)
        if args.scenario == 1
        else DoubleLaneChangePath(sc.dlc_start_s, sc.dlc_length, sc.dlc_width)
    )

    results = {}
    metrics_dict = {}
    for mode in modes:
        log = run_single_simulation(args.scenario, mode)
        results[mode] = log
        metrics_dict[mode] = compute_metrics(log, vp, np_cfg, sc)
        np.savez(os.path.join(args.outdir, f"{sc.name}_{mode}.npz"), **log)

    print_metrics_table(sc.name, metrics_dict)
    plot_scenario_results(
        sc, path, results, vp, np_cfg, outdir=args.outdir, show=not args.no_show
    )


if __name__ == "__main__":
    main()