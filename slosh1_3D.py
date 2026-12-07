"""
3D Single-Mode Slosh Model — 1 Slosh Mode (Open-Loop)
======================================================
The box follows the reference trajectory with the front facing forwards
(yaw aligned with velocity direction, like a bus).

Internal slosh dynamics: single Cartesian spring-pendulum driven by box motion.
  - Position: r1 (3D, body frame), constrained to sphere |r1| = l1
  - Velocity:  v1 (3D, body frame)
  - Model:     Lagrange-multiplier pendulum (HTML Section 6 derivation)
  - Damping:   tangential viscous damping, preserves constraint

Equations of motion (Section 6, fuel_slosh_reference.html):
  a_eff  = R^T(q_o)(g - a_box) - alpha×r1 - 2*omega×v1 - omega×(omega×r1)
  lambda = -(r1·a_eff + |v1|²) / l1²
  v_tang = v1 - (r1·v1 / l1²) r1
  a_damp = -2*zeta*omega_n * v_tang
  ddot_r1 = a_eff + lambda*r1 + a_damp

No MPC / ACADOS — box trajectory prescribed, slosh integrated with RK4.
Constraint drift corrected at every step by re-projecting onto sphere.

State vector (43 states):
  [p_o(3), q_o(4), v_o(3), ω_o(3), q_i(12), w_i(12), r1(3), v1(3)]

Controller: controller_slosh.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rsci
from controller_slosh import system_config, Cuavs_Load_Controller
from figure_setup import apply_thesis_style
from params_slosh import (
    PENDULUM_LENGTH, DAMPING_ZETA, R_PERTURB_1S,
    TOTAL_TIME_SIM, T_HORIZON, N_NODES, TRAJ_NUM, REF_TRAJ_FILE,
    USE_RESONANT_TRAJ, A_MAX_RESONANT, Z_0_RESONANT, OMEGA_RATIO,
    FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_LEGEND, FONT_SIZE_SUBTITLE,
)
apply_thesis_style(font_size_title=FONT_SIZE_TITLE, font_size_label=FONT_SIZE_LABEL,
                   font_size_legend=FONT_SIZE_LEGEND, font_size_subtitle=FONT_SIZE_SUBTITLE)


class Cuavs_Load_1Slosh(Cuavs_Load_Controller):
    """
    Open-loop single Cartesian pendulum slosh (Lagrange multiplier).

    Box follows reference trajectory (yaw-facing-forward).
    Slosh mass m1 driven by box accelerations — no feedback control.
    Constraint |r1| = l1 enforced at every RK4 step.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        l1 = PENDULUM_LENGTH
        self.marble_p0 = [R_PERTURB_1S, 0.0, -np.sqrt(max(l1**2 - R_PERTURB_1S**2, 1e-10))]

    def config_ocp(self):
        pass   # open-loop — no ACADOS solver

    def run_simulation(self, ref_traj, stride=1):
        """
        Prescribe box motion from ref_traj.
        Integrate Lagrange-multiplier pendulum EOM with RK4.
        Returns (real_traj, control_u) matching the standard format.
        """
        pos_ref = np.array(ref_traj["pos"])
        vel_ref = np.array(ref_traj["vel"])
        n_T     = pos_ref.shape[0]
        dt      = self.dt
        g_w     = np.array([0., 0., -9.81])
        l1      = PENDULUM_LENGTH
        omega_n = np.sqrt(9.81 / l1)

        # ── Finite differences ────────────────────────────────────────────────
        def _diff(arr):
            d = np.zeros_like(arr)
            d[1:-1] = (arr[2:] - arr[:-2]) / (2 * dt)
            d[0]    = (arr[1]  - arr[0])   / dt
            d[-1]   = (arr[-1] - arr[-2])  / dt
            return d

        a_ref = _diff(vel_ref)   # box linear acceleration (world frame)

        # ── Yaw-facing-forwards orientation ───────────────────────────────────
        def _yaw_quat(vel):
            speed = np.linalg.norm(vel[:2])
            if speed < 0.02:
                return np.array([1., 0., 0., 0.])
            yaw = np.arctan2(vel[1], vel[0])
            q   = Rsci.from_euler('z', yaw).as_quat()   # scipy [qx,qy,qz,qw]
            return np.array([q[3], q[0], q[1], q[2]])   # → [qw,qx,qy,qz]

        quat_ref  = np.array([_yaw_quat(vel_ref[t]) for t in range(n_T)])
        yaw       = np.unwrap(np.arctan2(vel_ref[:, 1], vel_ref[:, 0]))
        yaw_rate  = _diff(yaw)
        omega_ref = np.column_stack([np.zeros((n_T, 2)), yaw_rate])   # [0, 0, ψ̇]
        alpha_ref = _diff(omega_ref)                                    # [0, 0, ψ̈]

        # ── Cable equilibrium (hanging straight down, no dynamics) ────────────
        qi_ref   = np.tile([0., 0., 1.] * self.n, (n_T, 1))
        wi_zeros = np.zeros(3 * self.n)

        # ── Lagrange-multiplier pendulum EOM in body frame ────────────────────
        # Implements HTML Section 6 (fuel_slosh_reference.html):
        #   a_eff  = R^T(q_o)(g−a_o) − α×r1 − ω×(ω×r1) − 2ω×v1        [Eq. 6.5]
        #   λ      = −(r1·a_eff + |v1|²) / l1²                          [Eq. 6.10]
        #   v_tang = v1 − (r1·v1/l1²) r1                                [Eq. 6.11]
        #   a_damp = −2ζω_n v_tang                                       [Eq. 6.12]
        #   ṙ1 = v1,   v̇1 = a_eff + λ·r1 + a_damp                      [Eq. 6.13-14]
        def slosh_derivs(r1, v1, t_idx):
            q_o  = quat_ref[t_idx]
            w_o  = omega_ref[t_idx]
            a_o  = a_ref[t_idx]
            al_o = alpha_ref[t_idx]
            R_o  = Rsci.from_quat([q_o[1], q_o[2], q_o[3], q_o[0]]).as_matrix()

            # Eq. 6.5: effective acceleration in body frame (4 kinematic terms)
            a_eff = (R_o.T @ (g_w - a_o)
                     - np.cross(al_o, r1)
                     - np.cross(w_o, np.cross(w_o, r1))
                     - 2.0 * np.cross(w_o, v1))

            # Eq. 6.10: Lagrange multiplier (rod tension per unit mass)
            lam = -(np.dot(r1, a_eff) + np.dot(v1, v1)) / l1**2

            # Eq. 6.11-6.12: tangential damping (preserves constraint)
            v_tang = v1 - (np.dot(r1, v1) / l1**2) * r1
            a_damp = -2.0 * DAMPING_ZETA * omega_n * v_tang

            dr = v1.copy()
            dv = a_eff + lam * r1 + a_damp
            return dr, dv

        # ── RK4 with constraint re-projection ─────────────────────────────────
        def rk4_step(r1, v1, t_idx):
            t2 = min(t_idx + 1, n_T - 1)
            dr1, dv1 = slosh_derivs(r1, v1, t_idx)
            dr2, dv2 = slosh_derivs(r1 + .5*dt*dr1, v1 + .5*dt*dv1, t2)
            dr3, dv3 = slosh_derivs(r1 + .5*dt*dr2, v1 + .5*dt*dv2, t2)
            dr4, dv4 = slosh_derivs(r1 +    dt*dr3, v1 +    dt*dv3, t2)
            r_new = r1 + (dt / 6.) * (dr1 + 2*dr2 + 2*dr3 + dr4)
            v_new = v1 + (dt / 6.) * (dv1 + 2*dv2 + 2*dv3 + dv4)
            # Re-project onto sphere to suppress drift in |r1|
            rn = np.linalg.norm(r_new)
            if rn > 1e-10:
                r_new = r_new * (l1 / rn)
            v_new = v_new - (np.dot(r_new, v_new) / l1**2) * r_new
            return r_new, v_new

        # ── Integrate ─────────────────────────────────────────────────────────
        r1 = np.array(self.marble_p0, dtype=float)
        v1 = np.zeros(3)

        print("Starting open-loop 1-slosh pendulum simulation (RK4)...")
        print(f"  l1 = {l1:.3f} m,  ω_n = {omega_n:.3f} rad/s,  T = {2*np.pi/omega_n:.3f} s,  ζ = {DAMPING_ZETA:.2f}")
        print(f"  Initial r1 = [{r1[0]:.4f}, {r1[1]:.4f}, {r1[2]:.4f}] m,  |r1| = {np.linalg.norm(r1):.5f} m")

        real_traj = []
        for t in range(n_T):
            real_traj.append(np.concatenate([
                pos_ref[t], quat_ref[t], vel_ref[t], omega_ref[t],
                qi_ref[t],  wi_zeros,
                r1, v1
            ]))
            r1, v1 = rk4_step(r1, v1, t)

        real_traj = np.array(real_traj)
        control_u = np.zeros((n_T, self.n * 4))
        wi = 37   # index of r1 in state
        print(f"Done.  Slosh range:"
              f"  x=[{real_traj[:, wi  ].min():.3f}, {real_traj[:, wi  ].max():.3f}]"
              f"  y=[{real_traj[:, wi+1].min():.3f}, {real_traj[:, wi+1].max():.3f}]"
              f"  z=[{real_traj[:, wi+2].min():.3f}, {real_traj[:, wi+2].max():.3f}] m"
              f"  |r| drift={abs(np.linalg.norm(real_traj[-1, wi:wi+3]) - l1):.2e} m")
        return real_traj, control_u


def make_resonant_traj(total_time, dt, omega_n, a_max=2.0, z_0=1.0):
    """
    Custom trajectory: sinusoidal x-acceleration at the pendulum natural frequency,
    amplitude growing linearly from 0 to a_max over the simulation.
    y stays at 0, z stays at z_0.

    x acceleration:  a_x(t) = a_max * (t/T) * sin(omega_n * t)
    x velocity:      integrated numerically
    x position:      integrated numerically
    """
    n_T   = int(total_time / dt) + 1
    t_arr = np.linspace(0, total_time, n_T)

    a_x = a_max * (t_arr / total_time) * np.sin(omega_n * t_arr)

    # Integrate acceleration → velocity → position
    v_x = np.zeros(n_T)
    p_x = np.zeros(n_T)
    for k in range(1, n_T):
        v_x[k] = v_x[k-1] + a_x[k-1] * dt
        p_x[k] = p_x[k-1] + v_x[k-1] * dt

    pos = np.column_stack([p_x, np.zeros(n_T), np.full(n_T, z_0)])
    vel = np.column_stack([v_x, np.zeros(n_T), np.zeros(n_T)])
    return {"pos": pos, "vel": vel}


if __name__ == "__main__":
    import os
    PICTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures")
    os.makedirs(PICTURES_DIR, exist_ok=True)
    _pic = lambda name: os.path.join(PICTURES_DIR, name)

    from controller_slosh import get_ref_traj
    from env_config import visualize_environment

    sys_config = system_config(t_horizon=T_HORIZON, n_nodes=N_NODES,
                               total_time_sim=TOTAL_TIME_SIM)

    # ── Choose trajectory (set USE_RESONANT_TRAJ in params_slosh.py) ──────────
    if USE_RESONANT_TRAJ:
        omega_n_traj = OMEGA_RATIO * np.sqrt(9.81 / PENDULUM_LENGTH)
        ref_traj = make_resonant_traj(
            total_time=TOTAL_TIME_SIM,
            dt=sys_config.dt,
            omega_n=omega_n_traj,
            a_max=A_MAX_RESONANT,
            z_0=Z_0_RESONANT,
        )
        print(f"Resonant trajectory: ω_n = {omega_n_traj:.3f} rad/s,  "
              f"a_max = {A_MAX_RESONANT} m/s²,  ratio = {OMEGA_RATIO}")
    else:
        ref_traj = get_ref_traj(sys_config, traj_num=TRAJ_NUM, filename=REF_TRAJ_FILE)
        print(f"MPC trajectory: {REF_TRAJ_FILE}")

    controller = Cuavs_Load_1Slosh(
        sys_config=sys_config,
        t_horizon=T_HORIZON,
        n_nodes=N_NODES,
        total_time_sim=TOTAL_TIME_SIM,
    )

    sim_results, sim_u = controller.run_simulation(ref_traj)

    sim_data_file = "data/simulation_3d_1slosh.npz"
    np.savez_compressed(sim_data_file, sim_results=sim_results, sim_u=sim_u)
    sim_data = np.load(sim_data_file)

    # ── Shared time axis & derived quantities ─────────────────────────────────
    dt_sim  = sys_config.dt
    t_arr   = np.arange(len(sim_results)) * dt_sim
    wi      = 37
    r_hist  = sim_results[:, wi:wi+3]          # body-frame slosh position [x,y,z]
    v_hist  = sim_results[:, wi+3:wi+6]        # body-frame slosh velocity
    r_norms = np.linalg.norm(r_hist, axis=1)

    # Pendulum angles from body-frame r1
    theta_hist = np.degrees(np.arccos(
        np.clip(-r_hist[:, 2] / np.maximum(r_norms, 1e-10), -1, 1)))   # 0 = hanging
    phi_hist   = np.degrees(np.arctan2(r_hist[:, 1], r_hist[:, 0]))    # azimuth

    pos_ref_arr = np.array(ref_traj["pos"])
    vel_ref_arr = np.array(ref_traj["vel"])
    n_T = len(pos_ref_arr)

    def _diff(arr):
        d = np.zeros_like(arr)
        d[1:-1] = (arr[2:] - arr[:-2]) / (2 * dt_sim)
        d[0]    = (arr[1]  - arr[0])   / dt_sim
        d[-1]   = (arr[-1] - arr[-2])  / dt_sim
        return d
    a_ref_arr = _diff(vel_ref_arr)
    t_ref     = np.arange(n_T) * dt_sim

    # ── Figure 1: 3D trajectory plot (obstacle course included) ────────────────
    # if_plot_env=True draws the env boundary + obstacles; set False if it crowds
    # a resonant/custom-trajectory view that doesn't fit the MPC-sized box.
    ani = visualize_environment(sys_config, sim_data=sim_data, ref_traj=ref_traj,
                                point_down=False, plot_marble=True, if_plot_env=True)
    plt.savefig(_pic("1slosh_snapshot.png"), dpi=100, bbox_inches='tight')
    print("Saved snapshot → pictures/1slosh_snapshot.png")

    # ── Figure 2: Box trajectory & acceleration (driving input) ───────────────
    fig2, axes2 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    fig2.suptitle("Box Reference Trajectory — Position & Acceleration", fontsize=12)

    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        axes2[0].plot(t_ref, pos_ref_arr[:, k], col, label=f'$p_{lbl}$')
    axes2[0].set_ylabel('position  [m]'); axes2[0].legend(fontsize=9); axes2[0].grid(True)

    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        axes2[1].plot(t_ref, vel_ref_arr[:, k], col, label=f'$v_{lbl}$')
    axes2[1].set_ylabel('velocity  [m/s]'); axes2[1].legend(fontsize=9); axes2[1].grid(True)

    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        axes2[2].plot(t_ref, a_ref_arr[:, k], col, label=f'$a_{lbl}$')
    axes2[2].set_xlabel('time  [s]')
    axes2[2].set_ylabel('acceleration  [m/s²]'); axes2[2].legend(fontsize=9); axes2[2].grid(True)

    fig2.tight_layout()
    plt.savefig(_pic("1slosh_boxtraj.png"), dpi=100, bbox_inches='tight')
    print("Saved box trajectory → pictures/1slosh_boxtraj.png")

    # ── Figure 3: Slosh displacement in body frame ────────────────────────────
    fig3, axes3 = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    fig3.suptitle(
        f"1-Slosh Pendulum — Body-Frame Position  "
        f"(l₁ = {PENDULUM_LENGTH:.3f} m,  ω_n = {np.sqrt(9.81/PENDULUM_LENGTH):.2f} rad/s,  ζ = {DAMPING_ZETA:.2f})",
        fontsize=12)

    axes3[0].plot(t_arr, r_hist[:, 0], 'b')
    axes3[0].axhline(0, color='b', ls='--', alpha=0.4, label='equilibrium')
    axes3[0].set_ylabel('$r_{1,x}$  [m]'); axes3[0].legend(fontsize=9); axes3[0].grid(True)

    axes3[1].plot(t_arr, r_hist[:, 1], 'g')
    axes3[1].axhline(0, color='g', ls='--', alpha=0.4)
    axes3[1].set_ylabel('$r_{1,y}$  [m]'); axes3[1].grid(True)

    axes3[2].plot(t_arr, r_hist[:, 2], 'r')
    axes3[2].axhline(-PENDULUM_LENGTH, color='r', ls='--', alpha=0.5,
                     label=f'equil.  z = −{PENDULUM_LENGTH:.3f} m')
    axes3[2].set_ylabel('$r_{1,z}$  [m]'); axes3[2].legend(fontsize=9); axes3[2].grid(True)

    axes3[3].plot(t_arr, r_norms, 'k', label='$|\\mathbf{r}_1|$')
    axes3[3].axhline(PENDULUM_LENGTH, color='k', ls='--', alpha=0.5,
                     label=f'constraint  $l_1$ = {PENDULUM_LENGTH:.3f} m')
    axes3[3].set_xlabel('time  [s]')
    axes3[3].set_ylabel('$|r_1|$  [m]'); axes3[3].legend(fontsize=9); axes3[3].grid(True)

    fig3.tight_layout()
    plt.savefig(_pic("1slosh_dynamics.png"), dpi=100, bbox_inches='tight')
    print("Saved slosh dynamics → pictures/1slosh_dynamics.png")

    # ── Figure 4: Pendulum angles ─────────────────────────────────────────────
    fig4, axes4 = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    fig4.suptitle("1-Slosh Pendulum Angles  (0° = hanging straight down)", fontsize=12)

    axes4[0].plot(t_arr, theta_hist, 'b')
    axes4[0].set_ylabel('polar angle  θ  [°]'); axes4[0].grid(True)
    axes4[0].axhline(0, color='b', ls='--', alpha=0.4, label='equilibrium θ=0')
    axes4[0].legend(fontsize=9)

    axes4[1].plot(t_arr, phi_hist, 'm')
    axes4[1].set_ylabel('azimuth  φ  [°]'); axes4[1].grid(True)
    axes4[1].set_xlabel('time  [s]')

    fig4.tight_layout()
    plt.savefig(_pic("1slosh_angles.png"), dpi=100, bbox_inches='tight')
    print("Saved pendulum angles → pictures/1slosh_angles.png")

    # ── Figure 5: Box CoG vs slosh mass world-frame position ──────────────────
    # World-frame slosh position: p_slosh = p_box + R(q_o) @ r_1
    p_box   = sim_results[:, 0:3]
    q_arr   = sim_results[:, 3:7]   # [qw, qx, qy, qz]

    p_slosh = np.zeros_like(p_box)
    for k in range(len(sim_results)):
        qw, qx, qy, qz = q_arr[k]
        R_o = Rsci.from_quat([qx, qy, qz, qw]).as_matrix()   # scipy wants [x,y,z,w]
        p_slosh[k] = p_box[k] + R_o @ r_hist[k]

    fig5, axes5 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    fig5.suptitle("Box CoG vs Slosh Mass — World-Frame Position", fontsize=12)

    labels = ['x', 'y', 'z']
    colors_box   = ['#1f77b4', '#2ca02c', '#d62728']
    colors_slosh = ['#aec7e8', '#98df8a', '#ff9896']

    for k in range(3):
        axes5[k].plot(t_arr, p_box[:, k],   color=colors_box[k],   lw=1.8,
                      label=f'box CoG $p_{labels[k]}$')
        axes5[k].plot(t_arr, p_slosh[:, k], color=colors_slosh[k], lw=1.2, ls='--',
                      label=f'slosh mass $p_{{s,{labels[k]}}}$')
        axes5[k].set_ylabel(f'{labels[k]}  [m]')
        axes5[k].legend(fontsize=9, loc='upper right')
        axes5[k].grid(True)

    axes5[2].set_xlabel('time  [s]')
    fig5.tight_layout()
    plt.savefig(_pic("1slosh_worldpos.png"), dpi=100, bbox_inches='tight')
    print("Saved world positions → pictures/1slosh_worldpos.png")

    plt.show(block=True)
