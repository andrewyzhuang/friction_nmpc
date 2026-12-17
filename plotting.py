"""
plotting.py
Evaluation metrics computation, formatted benchmark table printing,
and comparative Matplotlib plots (Section II.D.3).
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from params import VehicleParams, NMPCParams, ScenarioConfig
from vehicle_dynamics import ReferencePath
from typing import Optional


def compute_metrics(log: dict, vp: VehicleParams, np_cfg: NMPCParams,sc: Optional[ScenarioConfig] = None,) -> dict:
    """Computes all quantitative evaluation metrics from Section II.D.3."""
    t = log["t"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    mu_true = log["mu_true"]
    mu_hat = log["mu_hat"]
    e_y = log["e_y"]
    e_psi_deg = np.rad2deg(log["e_psi"])
    beta = log["beta"]
    r = log["r"]
    vx = log["vx"]
    solve_ms = log["solve_time_ms"]

    # 1. Friction RMSE
    mu_rmse = float(np.sqrt(np.mean((mu_hat - mu_true) ** 2)))

    # 2. 90% response / settling time after friction drop (Scenario 1) or DLC onset (Scenario 2)
    drop_indices = np.where(np.diff(mu_true) < -0.1)[0]
    if len(drop_indices) > 0:
        idx_pre = int(drop_indices[0])
        idx_start = idx_pre + 1
    elif sc is not None:
        dlc_indices = np.where(log["s"] >= sc.dlc_start_s)[0]
        idx_pre = int(dlc_indices[0]) if len(dlc_indices) > 0 else 0
        idx_start = idx_pre
    else:
        idx_pre, idx_start = 0, 0

    mu_pre = mu_hat[idx_pre]
    mu_target = mu_true[idx_start]
    step_mag = abs(mu_pre - mu_target)
    if step_mag > 0.05:
        tol_90 = 0.10 * step_mag
        err_after = np.abs(mu_hat[idx_start:] - mu_target)
        # First index where |mu_hat - mu_target| enters within 10% of the step
        # and stays within a 15% band over the next 0.25 s
        win = max(1, int(round(0.25 / dt)))
        t_settle_90 = float("nan")
        for i in range(len(err_after)):
            if err_after[i] <= tol_90:
                end = min(len(err_after), i + win)
                if np.all(err_after[i:end] <= 0.15 * step_mag):
                    t_settle_90 = float(t[idx_start + i] - t[idx_pre])
                    break
    else:
        t_settle_90 = 0.0

    # 3. Tracking errors
    rms_ey = float(np.sqrt(np.mean(e_y ** 2)))
    peak_ey = float(np.max(np.abs(e_y)))
    rms_epsi_deg = float(np.sqrt(np.mean(e_psi_deg ** 2)))
    peak_epsi_deg = float(np.max(np.abs(e_psi_deg)))

    # 4. Stability & ground-truth envelope violation duration
    peak_beta_deg = float(np.max(np.abs(np.rad2deg(beta))))
    peak_r_deg = float(np.max(np.abs(np.rad2deg(r))))

    beta_lim_true = np_cfg.eta_beta * np.arctan(3.0 * mu_true * vp.Fz_r_stat / vp.Ca_r)
    r_lim_true = (np_cfg.eta_r * mu_true * vp.g) / np.maximum(vx, 1.0)
    violated = (np.abs(beta) > beta_lim_true) | (np.abs(r) > r_lim_true)
    env_viol_s = float(np.sum(violated) * dt)

    # 5. IPOPT solve times
    mean_solve_ms = float(np.mean(solve_ms)) if len(solve_ms) > 0 else 0.0
    p95_solve_ms = float(np.percentile(solve_ms, 95)) if len(solve_ms) > 0 else 0.0

    return {
        "mu_settle_90_s": t_settle_90,
        "mu_rmse": mu_rmse,
        "rms_ey_m": rms_ey,
        "peak_ey_m": peak_ey,
        "rms_epsi_deg": rms_epsi_deg,
        "peak_epsi_deg": peak_epsi_deg,
        "peak_beta_deg": peak_beta_deg,
        "peak_r_deg_s": peak_r_deg,
        "env_viol_s": env_viol_s,
        "mean_solve_ms": mean_solve_ms,
        "p95_solve_ms": p95_solve_ms,
    }


def print_metrics_table(scenario_name: str, metrics_dict: dict):
    """Prints a clean ASCII summary table of all benchmark metrics."""
    print("\n" + "=" * 112)
    print(f"BENCHMARK RESULTS: {scenario_name}")
    print("=" * 112)
    header = (
        f"{'Mode':<13} | {'t90(s)':>6} | {'muRMSE':>6} | {'RMS ey':>6} | {'Pk ey':>6} | "
        f"{'RMS epsi':>8} | {'Pk epsi':>7} | {'Pk |b|':>6} | {'Pk |r|':>6} | "
        f"{'Viol(s)':>7} | {'Mean/P95 ms':>12}"
    )
    print(header)
    print("-" * 112)
    for mode, m in metrics_dict.items():
        t90_str = f"{m['mu_settle_90_s']:6.2f}" if not np.isnan(m["mu_settle_90_s"]) else "   N/A"
        print(
            f"{mode:<13} | {t90_str} | {m['mu_rmse']:6.3f} | {m['rms_ey_m']:6.3f} | {m['peak_ey_m']:6.3f} | "
            f"{m['rms_epsi_deg']:8.2f} | {m['peak_epsi_deg']:7.2f} | {m['peak_beta_deg']:6.2f} | "
            f"{m['peak_r_deg_s']:6.1f} | {m['env_viol_s']:7.2f} | "
            f"{m['mean_solve_ms']:5.1f}/{m['p95_solve_ms']:5.1f}"
        )
    print("=" * 112 + "\n")


def plot_scenario_results(
    sc: ScenarioConfig,
    path: ReferencePath,
    results: dict,
    vp: VehicleParams,
    np_cfg: NMPCParams,
    outdir: str = "results",
    show: bool = True,
):
    """Generates three multi-panel figures comparing all controller modes."""
    colors = {
        "proposed": "#1f77b4",
        "oracle": "#2ca02c",
        "fixed": "#d62728",
        "ungated_rls": "#ff7f0e",
    }
    labels = {
        "proposed": "Proposed (Slip-Gated VFF-RLS + NMPC)",
        "oracle": "Oracle NMPC (True mu)",
        "fixed": "Fixed-mu NMPC (mu=0.85)",
        "ungated_rls": "Un-gated Fixed-RLS + NMPC",
    }

    # -------------------------------------------------------------------------
    # Figure 1: Friction Estimation Diagnostics (mu_hat, lambda_ff, P, Gates)
    # -------------------------------------------------------------------------
    fig1, axes1 = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ref_mode = "oracle" if "oracle" in results else next(iter(results.keys()))
    axes1[0].plot(results[ref_mode]["t"], results[ref_mode]["mu_true"], "k--", lw=2.0, label="True $\\mu$")

    for mode, log in results.items():
        c = colors.get(mode, None)
        axes1[0].plot(log["t"], log["mu_hat"], lw=1.8, color=c, label=labels.get(mode, mode))
        if mode in ("proposed", "ungated_rls"):
            axes1[1].plot(log["t"], log["lam_ff"], lw=1.5, color=c, label=labels.get(mode, mode))
            axes1[2].semilogy(log["t"], log["P"], lw=1.5, color=c, label=labels.get(mode, mode))

    if "proposed" in results:
        t_p = results["proposed"]["t"]
        active = (results["proposed"]["gate_f"] > 0.5) | (results["proposed"]["gate_r"] > 0.5)
        axes1[0].fill_between(t_p, 0.0, 1.25, where=active, color="gray", alpha=0.12, label="Gate Active (Proposed)")

    axes1[0].set_ylabel("Friction $\\mu$ [-]")
    axes1[0].set_ylim(0.05, 1.15)
    axes1[0].legend(loc="best", fontsize=8)
    axes1[0].grid(True, alpha=0.3)
    axes1[0].set_title(f"{sc.name}: Online Friction Estimation & Covariance Behavior")

    axes1[1].set_ylabel("Forgetting $\\lambda_{ff}$ [-]")
    axes1[1].set_ylim(0.88, 1.02)
    axes1[1].legend(loc="best", fontsize=8)
    axes1[1].grid(True, alpha=0.3)

    axes1[2].set_ylabel("Covariance $P_k$")
    axes1[2].set_xlabel("Time [s]")
    axes1[2].legend(loc="best", fontsize=8)
    axes1[2].grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(outdir, f"{sc.name}_estimation.png"), dpi=200)

    # -------------------------------------------------------------------------
    # Figure 2: Global Path, Tracking Errors, and Control Commands
    # -------------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 8))

    # Reference path geometry
    s_max = max(float(np.max(log["s"])) for log in results.values())
    s_vals = np.linspace(0.0, s_max, 500)
    ref_xy = np.array([path.pose(s)[:2] for s in s_vals])
    axes2[0, 0].plot(ref_xy[:, 0], ref_xy[:, 1], "k--", lw=1.5, label="Reference Path")

    for mode, log in results.items():
        c = colors.get(mode, None)
        lbl = labels.get(mode, mode)
        axes2[0, 0].plot(log["X"], log["Y"], lw=1.8, color=c, label=lbl)
        axes2[0, 1].plot(log["t"], log["e_y"], lw=1.8, color=c, label=lbl)
        axes2[1, 0].plot(log["t"], np.rad2deg(log["delta"]), lw=1.6, color=c, label=lbl)
        axes2[1, 1].plot(log["t"], log["vx"], lw=1.6, color=c, label=lbl)

    axes2[0, 0].set_title("Global Trajectory")
    axes2[0, 0].set_xlabel("X [m]")
    axes2[0, 0].set_ylabel("Y [m]")
    axes2[0, 0].axis("equal")
    axes2[0, 0].legend(fontsize=7)
    axes2[0, 0].grid(True, alpha=0.3)

    axes2[0, 1].axhline(np_cfg.ey_max, color="k", ls=":", lw=1.0)
    axes2[0, 1].axhline(np_cfg.ey_min, color="k", ls=":", lw=1.0)
    axes2[0, 1].set_title("Lateral Tracking Error $e_y$")
    axes2[0, 1].set_xlabel("Time [s]")
    axes2[0, 1].set_ylabel("$e_y$ [m]")
    axes2[0, 1].grid(True, alpha=0.3)

    axes2[1, 0].set_title("Front Steering Angle $\\delta$")
    axes2[1, 0].set_xlabel("Time [s]")
    axes2[1, 0].set_ylabel("$\\delta$ [deg]")
    axes2[1, 0].grid(True, alpha=0.3)

    axes2[1, 1].axhline(sc.v_ref, color="k", ls="--", lw=1.0, label="$v_{ref}$")
    axes2[1, 1].set_title("Longitudinal Velocity $v_x$")
    axes2[1, 1].set_xlabel("Time [s]")
    axes2[1, 1].set_ylabel("$v_x$ [m/s]")
    axes2[1, 1].grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(outdir, f"{sc.name}_tracking.png"), dpi=200)

    # -------------------------------------------------------------------------
    # Figure 3: Stability Envelopes (|beta|, |r|) and IPOPT Solve Times
    # -------------------------------------------------------------------------
    fig3, axes3 = plt.subplots(3, 1, figsize=(10, 8))

    # Plot ground-truth safe envelope bounds using reference trajectory time
    t_ref = results[ref_mode]["t"]
    mu_ref = results[ref_mode]["mu_true"]
    vx_ref = np.maximum(results[ref_mode]["vx"], 1.0)
    beta_bound_deg = np.rad2deg(np_cfg.eta_beta * np.arctan(3.0 * mu_ref * vp.Fz_r_stat / vp.Ca_r))
    r_bound_deg = np.rad2deg((np_cfg.eta_r * mu_ref * vp.g) / vx_ref)

    axes3[0].plot(t_ref, beta_bound_deg, "k--", lw=1.5, label="True $\\beta_{max}(\\mu)$")
    axes3[1].plot(t_ref, r_bound_deg, "k--", lw=1.5, label="True $r_{max}(\\mu)$")

    for mode, log in results.items():
        c = colors.get(mode, None)
        lbl = labels.get(mode, mode)
        axes3[0].plot(log["t"], np.abs(np.rad2deg(log["beta"])), lw=1.7, color=c, label=lbl)
        axes3[1].plot(log["t"], np.abs(np.rad2deg(log["r"])), lw=1.7, color=c, label=lbl)
        axes3[2].plot(log["solve_time_ms"], lw=1.3, color=c, label=lbl)

    axes3[0].set_ylabel("$|\\beta|$ [deg]")
    axes3[0].set_title(f"{sc.name}: Stability Envelopes & Solver Timing")
    axes3[0].legend(loc="best", fontsize=8)
    axes3[0].grid(True, alpha=0.3)

    axes3[1].set_ylabel("$|r|$ [deg/s]")
    axes3[1].set_xlabel("Time [s]")
    axes3[1].grid(True, alpha=0.3)

    axes3[2].set_ylabel("IPOPT Solve [ms]")
    axes3[2].set_xlabel("MPC Control Step")
    axes3[2].axhline(np_cfg.dt * 1e3, color="k", ls=":", lw=1.0, label=f"$\\Delta t = {np_cfg.dt*1e3:.0f}$ ms")
    axes3[2].legend(loc="best", fontsize=8)
    axes3[2].grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3.savefig(os.path.join(outdir, f"{sc.name}_stability_solver.png"), dpi=200)

    if show:
        plt.show()
    else:
        plt.close("all")