# Adaptive Nonlinear Model Predictive Control for Uncertain Tire-Road Friction

Closed-loop estimation and control framework pairing a **slip-gated Variable Forgetting Factor Recursive Least Squares (VFF-RLS) Dugoff friction estimator** with a **friction-adaptive Nonlinear Model Predictive Controller (NMPC)**, validated in **PyChrono** multibody co-simulation on a **BMW E90** vehicle model.

Developed for **ME 568: Vehicle Control Systems (Fall 2026)**, Department of Robotics, University of Michigan — Andrew Huang.

---

## Overview

Vehicles operating across changing road surfaces face a trade-off between instability (when assuming dry-road grip on wet/icy pavement) and excessive conservatism (when using fixed low-friction bounds). This repository implements and benchmarks an effect-based online friction estimation and limit-handling control pipeline:

- **Slip-Gated VFF-RLS Dugoff Estimator (40 Hz)** — Reconstructs axle normal loads, tire forces, and slips from chassis/wheel signals; casts the combined-slip Dugoff tire model into a normal-load-normalized scalar regression for $\mu$; adapts the forgetting factor to normalized innovation residuals; gates updates during unobservable low-slip driving to avoid drift and covariance windup; and applies slow distance-based upward relaxation to recover after exiting low-$\mu$ patches.
- **Friction-Adaptive CasADi/IPOPT NMPC (20 Hz)** — Formulates an 8-state Frenet bicycle optimal control problem with rate-based actuator inputs, a $C^2$-smooth pure-lateral Dugoff tire model with friction-circle derating, and soft friction-adaptive sideslip, yaw-rate, road-corridor, and front-slip-angle stability envelopes solved via direct multiple shooting.
- **PyChrono BMW E90 Co-Simulation (500 Hz)** — Evaluates the closed-loop framework against three baselines across two maneuvers using PyChrono's 3D multibody BMW E90 plant with nonlinear TMeasy tires and spatially varying terrain friction.

### Headline Results

- **Scenario 1 (Mid-Corner Friction Drop & Recovery, $\mu: 0.85 \rightarrow 0.35 \rightarrow 0.85$):**
  - **56.7%** reduction in RMS lateral tracking error ($2.135$ vs. $4.926\text{ m}$) and **56.6%** reduction in peak sideslip angle ($5.07^\circ$ vs. $11.67^\circ$) vs. fixed-$\mu$ NMPC.
  - **41.0%** faster 90% drop settling time ($0.98$ vs. $1.66\text{ s}$) and **29.1%** lower $\mu$-RMSE ($0.112$ vs. $0.158$) vs. un-gated fixed-forgetting RLS.
- **Scenario 2 (Low-$\mu$ Cruise to Emergency DLC, $\mu = 0.25$, $\hat{\mu}_0 = 0.85$):**
  - **75.7%** reduction in RMS lateral tracking error ($0.554$ vs. $2.284\text{ m}$) and **81.3%** reduction in peak sideslip angle ($1.10^\circ$ vs. $5.88^\circ$) vs. fixed-$\mu$ NMPC.
  - **46.0%** lower $\mu$-RMSE ($0.074$ vs. $0.137$) vs. un-gated fixed-forgetting RLS, closely matching ground-truth oracle performance.

---

## Architecture

```mermaid
flowchart LR
    subgraph Plant["PyChrono BMW E90 Plant (500 Hz)"]
        P["3D Multibody Chassis & Suspension<br/>TMeasy Tires & Terrain Friction"]
    end

    subgraph Est["Slip-Gated VFF-RLS Estimator (40 Hz)"]
        E1["Matched 1st-Order LPF (4.5 Hz)<br/>Load, Force & Slip Reconstruction"]
        E2["Excitation Gate & Distance<br/>Upward Relaxation"]
        E3["Normalized Dugoff VFF-RLS<br/>Scalar Covariance Update"]
        E1 --> E2 --> E3
    end

    subgraph Ctrl["Friction-Adaptive NMPC (20 Hz)"]
        C1["8-State Frenet Bicycle Model<br/>Smooth Dugoff + Friction Circle"]
        C2["Direct Multiple Shooting (N = 32)<br/>Soft Safe-Driving Envelopes"]
        C3["CasADi / IPOPT<br/>Warm-Started NLP Solver"]
        C1 --> C2 --> C3
    end

    P -->|"vx, vy, r, ax, ay, δ, ωw, Tw"| E1
    P -->|"Frenet & chassis state x̂(tk)"| C2
    E3 -->|"Online estimate μ̂k"| C1
    E3 -->|"Online estimate μ̂k"| C2
    C3 -->|"Optimal δ1*, Fx,cmd,1*<br/>(steer, throttle, brake)"| P
```

---

## Methodology Summary

### 1. Slip-Gated VFF-RLS Dugoff Friction Estimator ([`estimator.py`](estimator.py))

All measured chassis and wheel signals pass through matched first-order low-pass filters ($f_c = 4.5\text{ Hz}$) for phase alignment, with yaw acceleration $\dot{r}$ and wheel accelerations $\dot{\omega}_w$ computed via low-pass-filtered differentiation.

- **Load, force, and slip reconstruction:** Single-track axle normal loads include longitudinal load transfer; net axle lateral forces come from planar rigid-body equilibrium; net axle longitudinal forces come from wheel rotational dynamics $I_w \dot{\omega}_w = T_w - R_e F_{x,w}$. Slip-angle tangents $\tan \alpha_i$ and brush-model-consistent effective slips $(\kappa_i, \sigma_{x,i}, \sigma_{y,i})$ are computed without inverse trigonometry.
- **Normalized quasi-linear regression:** In the nonlinear Dugoff regime ($\lambda_{D,i} < 1$), dividing combined force magnitude by $F_{z,i}$ yields $\bar{y}_{i,k} = F_{\text{tot},i,k}^{\text{meas}} / F_{z,i,k} \approx \bar{\phi}_{i,k} \mu_k$, where the regressor is evaluated at the clamped prior $\bar{\phi}_{i,k} = 1 - \frac{1}{2}\min(\hat{\lambda}_{D,i,k-1}, 1) \in [0.5, 1.0]$. Normalizing by $F_{z,i,k}$ keeps $\|\bar{\phi}_k\|_2^2 \sim \mathcal{O}(1)$ and invariant to vehicle mass and load transfer.
- **Scalar VFF-RLS update:** Uses a scalar covariance $P_k \in [P_{\min}, P_{\max}]$ (no matrix inversion) with innovation-driven variable forgetting:
  $$\lambda_{\text{ff},k} = \lambda_{\min} + (\lambda_{\max} - \lambda_{\min}) \exp\!\left(-\frac{\|\bar{\mathbf{e}}_k\|_2^2}{n_a \sigma_e^2}\right)$$
  Here $n_a \in \{1, 2\}$ is the number of active axles. Steady-state noise keeps $\lambda_{\text{ff},k} \to \lambda_{\max}$, while an abrupt friction drop drives $\lambda_{\text{ff},k} \to \lambda_{\min}$ for rapid tracking.
- **Excitation gating & distance-based recovery:** Axle $i$ enters the update only when $v_x \ge v_{\min}$, combined slip $s_{\text{slip},i} \ge s_{\min}$, and at least one saturation condition holds ($f_i^{\text{meas}} < \gamma_{\text{sat}}$, $\hat{\lambda}_{D,i,k-1} < \lambda_{\text{gate}}$, or $s_{\text{slip},i} \ge s_{\text{th}}$). When both axles are inactive, $\hat{\mu}_k$ and $P_k$ relax slowly with distance traveled ($d_{\text{rec}} = 500\text{ m}$) toward $(\mu_{\text{nom}}, P_{\text{rec}})$ to avoid permanent conservatism while preventing stationary drift.

### 2. Friction-Adaptive NMPC ([`nmpc_solver.py`](nmpc_solver.py), [`vehicle_dynamics.py`](vehicle_dynamics.py))

- **Prediction model:** Continuous-time 8-state Frenet bicycle model augmented with actuator states and rate inputs:
  $$\mathbf{x} = \begin{bmatrix} v_x & v_y & r & e_y & e_\psi & s & \delta & F_{x,\text{cmd}} \end{bmatrix}^\top \in \mathbb{R}^8, \qquad \mathbf{u} = \begin{bmatrix} \dot{\delta} & \dot{F}_{x,\text{cmd}} \end{bmatrix}^\top \in \mathbb{R}^2$$
  Longitudinal load transfer uses a friction-bounded predicted acceleration to avoid algebraic loops. $F_{x,\text{cmd}}$ is allocated via smooth drive/brake splits (RWD propulsion, four-wheel braking), and lateral forces combine a $C^2$-smooth (log-sum-exp) pure-lateral Dugoff curve with a differentiable friction-circle derating factor.
- **Optimal control problem:** Discretized via direct multiple shooting with RK4 integration ($M = 2$ substeps per $\Delta t = 50\text{ ms}$ stage, horizon $N = 32$, $1.6\text{ s}$ preview) and solved with **CasADi / IPOPT** using exact sparse automatic differentiation and time-shifted primal–dual warm starts.
- **Soft friction-adaptive envelopes:** Four nonnegative slacks $\boldsymbol{\epsilon}_j = [\epsilon_{\beta,j}, \epsilon_{r,j}, \epsilon_{e,j}, \epsilon_{\alpha,j}]^\top \ge 0$ with linear–quadratic penalties maintain feasibility across sudden $\mu$ drops while enforcing:
  1. Rear-axle brush-model sideslip limit: $|v_{y,j}| \le v_{x,j}(\beta_{\max}(\hat{\mu}_k) + \epsilon_{\beta,j})$
  2. Yaw-rate friction limit: $|r_j v_{x,j}| \le \eta_r \hat{\mu}_k g + v_{x,j}\epsilon_{r,j}$
  3. Road corridor bounds: $e_{y,\min} - \epsilon_{e,j} \le e_{y,j} \le e_{y,\max} + \epsilon_{e,j}$
  4. Front slip-angle limit (preventing snowplow understeer): $|v_{y,f,j}| \le v_{x,f,j}(\tan\alpha_{f,\max}(\hat{\mu}_k) + \epsilon_{\alpha,j})$

State and envelope constraints start at stage $j = 1$ so measurement noise in $\hat{\mathbf{x}}(t_k)$ cannot trigger artificial infeasibility.

### 3. Controller Modes Benchmarked

| Mode Flag | Description |
| :--- | :--- |
| `proposed` | Slip-gated VFF-RLS estimator + friction-adaptive NMPC |
| `fixed` | Fixed dry-road friction prior ($\hat{\mu} = 0.85$) + NMPC |
| `oracle` | Ground-truth effective peak friction $\mu_{\text{true}}$ + NMPC |
| `ungated_rls` | Un-gated fixed-forgetting RLS ($\lambda_{\text{ff}} = 0.97$) + NMPC |

---

## Repository Structure

```text
friction_nmpc/
├── params.py              # Dataclasses for vehicle, estimator, NMPC, and scenario configs
├── vehicle_dynamics.py    # Dugoff tire helpers (NumPy), smooth Frenet ODE (CasADi), reference paths
├── estimator.py           # Matched LPF/differentiators, SlipGatedVFFRLSEstimator & baseline modes
├── nmpc_solver.py         # FrictionAdaptiveNMPC (CasADi direct multiple shooting + IPOPT)
├── simulation.py          # PyChrono BMW E90 plant wrapper, terrain friction functors, CLI runner
├── calibration.py         # Open-loop BMW E90 geometry/tire ID, Dugoff fits, TMeasy mu-scale check
├── plotting.py            # Benchmark metric computation, ASCII summary table, Matplotlib plots
└── results/               # Saved .npz time-series logs and generated benchmark/calibration figures
    ├── scenario1_mid_corner_drop_*.npz
    ├── scenario1_mid_corner_drop_{estimation,tracking,stability_solver}.png
    ├── scenario2_cruise_to_dlc_*.npz
    ├── scenario2_cruise_to_dlc_{estimation,tracking,stability_solver}.png
    └── tire_fit_diagnostics.png
```

---

## Dependencies & Setup

- **Python** 3.9+
- **Core packages:** `numpy`, `scipy`, `matplotlib`
- **Optimization:** `casadi` (with bundled IPOPT)
- **Multibody plant:** `pychrono` with `pychrono.vehicle` (includes a compatibility shim in [`simulation.py`](simulation.py) and [`calibration.py`](calibration.py) for PyChrono 8.x `ChVectorD` and 9.x `ChVector3d` bindings)

Example installation using Conda (recommended for PyChrono):

```bash
conda create -n friction_nmpc python=3.10 -y
conda activate friction_nmpc
conda install -c projectchrono pychrono -y
pip install casadi numpy scipy matplotlib
```

---

## Usage

### Run Closed-Loop Benchmarks

[`simulation.py`](simulation.py) runs PyChrono co-simulations, saves `.npz` logs and three multi-panel figures to `--outdir`, and prints a formatted ASCII benchmark table.

```bash
# Scenario 1: Mid-corner friction drop & recovery (all four modes)
python simulation.py --scenario 1 --modes all --outdir results --no-show

# Scenario 2: Low-mu cruise to emergency DLC (all four modes)
python simulation.py --scenario 2 --modes all --outdir results --no-show

# Run a subset of controller modes interactively
python simulation.py --scenario 1 --modes proposed oracle
```

**CLI Flags (`simulation.py`):**

- `--scenario {1,2}`: Benchmark scenario (`1` = mid-corner drop, `2` = low-$\mu$ cruise to DLC; default: `1`).
- `--modes ...`: `all` or any subset of `proposed fixed oracle ungated_rls` (default: all four).
- `--outdir PATH`: Output directory for `.npz` logs and `.png` plots (default: `results`).
- `--no-show`: Save figures without opening interactive Matplotlib windows.

### Open-Loop Tire & Vehicle Calibration

[`calibration.py`](calibration.py) extracts BMW E90 mass/inertia/geometry, runs Slowly Increasing Steer (SIS) and straight-line accel/brake maneuvers in PyChrono, fits Dugoff axle stiffnesses $(C_{x,i}, C_{\alpha,i})$ and brake split ratios, estimates gate thresholds, measures the TMeasy peak-adhesion ratio (`tmeasy_mu_scale`), and saves `results/tire_fit_diagnostics.png`.

```bash
python calibration.py --mu 0.85 --outdir results --no-show
```

**CLI Flags (`calibration.py`):**

- `--mu FLOAT`: Ground-truth dry asphalt terrain friction for identification (default: `0.85`).
- `--outdir PATH`: Output directory for diagnostic plot (default: `results`).
- `--no-show`: Save plot without opening an interactive window.

---

## Key Parameters ([`params.py`](params.py))

| Group | Parameter | Value | Description |
| :--- | :--- | :--- | :--- |
| **Vehicle (BMW E90)** | `m`, `Iz` | `1909 kg`, `3864 kg·m²` | Total mass and yaw inertia |
| | `lf`, `lr`, `h_cg` | `1.4116`, `1.3529`, `0.4949 m` | Axle distances from CG and CG height |
| | `Re`, `Iw` | `0.3137 m`, `1.3839 kg·m²` | Effective tire radius and wheel inertia |
| | `Cx_f`, `Cx_r` | `322.6 kN`, `294.8 kN` | Dugoff axle longitudinal stiffnesses |
| | `Ca_f`, `Ca_r` | `195.0 kN/rad`, `208.0 kN/rad` | Dugoff axle cornering stiffnesses |
| | `tmeasy_mu_scale` | `1.15` | TMeasy peak adhesion / terrain $\mu$ ratio |
| **VFF-RLS Estimator** | `dt`, `lpf_cutoff_hz` | `0.025 s` (40 Hz), `4.5 Hz` | Sampling period and matched LPF cutoff |
| | `lam_min`, `lam_max` | `0.86`, `0.99` | Adaptive forgetting factor bounds |
| | `sigma_e` | `0.14` | Dimensionless innovation scale |
| | `P_init`, `[P_min, P_max]` | `0.12`, `[2e-3, 2.0]` | Initial covariance and clamping bounds |
| | `gamma_sat`, `lam_gate` | `0.65`, `0.72` | Force shortfall and $\lambda_D$ gate thresholds |
| | `s_min`, `s_th` | `0.032`, `0.100` | Combined-slip gate thresholds |
| | `mu_nom`, `d_rec`, `P_rec` | `0.85`, `500 m`, `0.10` | Distance-based upward recovery parameters |
| | `[mu_min, mu_max]` | `[0.10, 1.20]` | Friction estimate clamps |
| | `fixed_rls_lam` | `0.97` | Fixed forgetting factor for `ungated_rls` baseline |
| **Adaptive NMPC** | `dt`, `N` | `0.05 s` (20 Hz), `32` (`1.6 s`) | Control step and prediction horizon |
| | `delta_max`, `ddelta_max` | `0.35 rad`, `0.80 rad/s` | Steering angle and rate limits |
| | `Fx_min`, `Fx_max` | `-12000 N`, `6000 N` | Longitudinal force command bounds |
| | `ey_min`, `ey_max` | `-2.2 m`, `2.2 m` | Soft road corridor limits |
| | `eta_beta`, `eta_r`, `eta_af` | `0.85`, `0.90`, `1.10` | Sideslip, yaw-rate, and front-slip envelope factors |
| | `W` (diag.) | `(45, 70, 0.5, 15, 4, 12, 1e-7)` | Stage weights on `[ey, epsi, vx, beta, delta, ddelta, dFx]` |
| | `W_N` (diag.) | `(90, 140, 1, 30, 8)` | Terminal weights on `[ey, epsi, vx, beta, delta]` |
| | `z1` | `(500, 500, 400, 400)` | Linear slack penalties `[eps_beta, eps_r, eps_e, eps_af]` |
| | `Z2` | `(1e5, 1e5, 8e4, 5e4)` | Quadratic slack penalties |

---

## Benchmark Scenarios & Results

Two 14 s benchmarks are configured in [`params.py`](params.py):

1. **Scenario 1 — Mid-Corner Friction Drop and Recovery:** Constant-radius left turn ($R = 45\text{ m}$) at $v_{\text{ref}} = 15\text{ m/s}$, transitioning from dry asphalt ($\mu = 0.85$) onto a wet patch ($\mu = 0.35$ for $s \in [40, 80]\text{ m}$) and returning to dry asphalt.
2. **Scenario 2 — Low-$\mu$ Cruise to Emergency DLC:** Straight-line cruising at $v_{\text{ref}} = 20\text{ m/s}$ on uniform low-$\mu$ terrain ($\mu = 0.25$) initialized with a dry prior ($\hat{\mu}_0 = 0.85$), followed by an $80\text{ m} \times 3.5\text{ m}$ smooth $C^2$ double-lane-change starting at $s = 80\text{ m}$.

### Quantitative Summary

| Mode | $t_{90}$ [s] | $\mu$ RMSE [-] | RMS $e_y$ [m] | Peak $e_y$ [m] | RMS $e_\psi$ [deg] | Peak $e_\psi$ [deg] | Peak $\|\beta\|$ [deg] | Peak $\|r\|$ [deg/s] | Viol. [s] | Solve Mean / P95 [ms] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scenario 1: Mid-Corner Friction Drop & Recovery** | | | | | | | | | | |
| **Proposed (Slip-Gated VFF-RLS)** | **0.98** | **0.112** | **2.135** | **5.219** | **8.47** | **30.16** | **5.07** | **42.4** | **2.64** | **333.8 / 609.5** |
| Fixed-$\mu$ ($\hat{\mu} = 0.85$) | N/A | 0.271 | 4.926 | 11.034 | 22.17 | 61.56 | 11.67 | 49.4 | 5.30 | 527.8 / 1628.4 |
| Oracle (True $\mu$) | 0.02 | 0.000 | 1.857 | 4.522 | 7.54 | 26.41 | 4.99 | 44.9 | 0.29 | 313.3 / 578.1 |
| Un-gated Fixed-RLS | 1.66 | 0.158 | 2.280 | 5.730 | 11.09 | 37.49 | 6.95 | 48.8 | 2.50 | 358.4 / 618.6 |
| **Scenario 2: Low-$\mu$ Cruise to Emergency DLC** | | | | | | | | | | |
| **Proposed (Slip-Gated VFF-RLS)** | **0.00** | **0.074** | **0.554** | **2.005** | **2.80** | **8.10** | **1.10** | **7.9** | **1.34** | **399.8 / 700.9** |
| Fixed-$\mu$ ($\hat{\mu} = 0.85$) | N/A | 0.600 | 2.284 | 5.329 | 5.34 | 12.50 | 5.88 | 10.4 | 3.38 | 441.4 / 753.6 |
| Oracle (True $\mu$) | 0.00 | 0.000 | 0.721 | 2.517 | 3.34 | 10.32 | 0.95 | 8.1 | 0.50 | 423.0 / 786.9 |
| Un-gated Fixed-RLS | N/A | 0.137 | 0.735 | 1.841 | 3.44 | 11.46 | 0.88 | 9.0 | 0.17 | 562.6 / 856.2 |

> *Notes:* $t_{90}$ is measured from friction-drop onset (Scenario 1) or DLC onset (Scenario 2). Adding the VFF-RLS estimator introduces negligible IPOPT overhead compared to oracle NMPC, whereas poorly matched friction priors degrade NLP conditioning (Scenario 1 fixed-$\mu$ P95 spikes to $1628.4\text{ ms}$; Scenario 2 un-gated RLS mean rises $28.9\%$ to $562.6\text{ ms}$).

### Scenario 1 Plots

![Scenario 1 Friction Estimation](results/scenario1_mid_corner_drop_estimation.png)
![Scenario 1 Closed-Loop Tracking](results/scenario1_mid_corner_drop_tracking.png)
![Scenario 1 Stability Envelopes and Solver Timing](results/scenario1_mid_corner_drop_stability_solver.png)

### Scenario 2 Plots

![Scenario 2 Friction Estimation](results/scenario2_cruise_to_dlc_estimation.png)
![Scenario 2 Closed-Loop Tracking](results/scenario2_cruise_to_dlc_tracking.png)
![Scenario 2 Stability Envelopes and Solver Timing](results/scenario2_cruise_to_dlc_stability_solver.png)

### Tire Calibration Diagnostics

![Dugoff Tire Fit Diagnostics](results/tire_fit_diagnostics.png)

---

## Limitations & Future Work

As analyzed in the project report, key current limitations and planned extensions are:

1. **Real-Time Embedded Deployment:** Python CasADi/IPOPT mean solve times ($334$–$400\text{ ms}$) exceed the $50\text{ ms}$ control interval ($6$–$11\times$). Code-generating the same OCP in C/C++ with an SQP-RTI solver (e.g., `acados` with HPIPM) and Gauss–Newton Hessians targets sub-$10\text{ ms}$ real-time 20 Hz execution.
2. **State Availability (`v_y` Observer):** The estimator currently assumes lateral velocity $v_y$ and axle wheel torques are available. Coupling the VFF-RLS estimator with an IMU/GPS or tire-model-based sideslip observer will remove ground-truth $v_y$ dependence.
3. **Learning-Based Friction Estimation:** Exploring data-driven / hybrid estimators to reduce single-track Dugoff vs. four-wheel TMeasy plant–model mismatch (e.g., transient undershoot during pure RWD longitudinal acceleration) and the recovery-distance ($d_{\text{rec}}$) trade-off on extended low-$\mu$ roads.
4. **Effect-Based Detection Lag:** Because friction is unobservable in the linear tire regime ($\lambda_{D,i} \ge 1$), estimation can only react once saturation begins—making soft NMPC stability constraints essential during the brief settling window.

---

## References

- **Project Report:** A. Huang, *"Adaptive Nonlinear Model Predictive Control for Uncertain Tire-Road Friction,"* ME 568: Vehicle Control Systems, Fall 2026, University of Michigan.
- J. Funke, M. Brown, S. M. Erlien, and J. C. Gerdes, *"Collision avoidance and stabilization for autonomous vehicles in emergency scenarios,"* IEEE Trans. Control Syst. Technol., vol. 25, no. 4, pp. 1204–1216, 2017.
- M. Brown, J. Funke, S. Erlien, and J. C. Gerdes, *"Safe driving envelopes for path tracking in autonomous vehicles,"* Control Eng. Pract., vol. 61, pp. 307–316, 2017.
- Y. Nie, Y. Hua, M. Zhang, and X. Zhang, *"Intelligent vehicle trajectory tracking control based on VFF-RLS road friction coefficient estimation,"* Electronics, vol. 11, no. 19, p. 3119, 2022.
- K. Berntorp, R. Quirynen, T. Uno, and S. Di Cairano, *"Trajectory tracking for autonomous vehicles on varying road surfaces by friction-adaptive nonlinear model predictive control,"* Veh. Syst. Dyn., vol. 58, no. 5, pp. 705–725, 2020.
- J. A. E. Andersson, J. Gillis, G. Horn, J. B. Rawlings, and M. Diehl, *"CasADi: a software framework for nonlinear optimization and optimal control,"* Math. Program. Comput., vol. 11, no. 1, pp. 1–36, 2019.
- A. Wächter and L. T. Biegler, *"On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming,"* Math. Program., vol. 106, no. 1, pp. 25–57, 2006.
