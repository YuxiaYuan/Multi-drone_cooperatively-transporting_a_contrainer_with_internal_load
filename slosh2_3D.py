import os
import numpy as np
import matplotlib.pyplot as plt
from figure_setup import apply_thesis_style
from scipy.spatial.transform import Rotation as Rsci
from controller_slosh import system_config, Cuavs_Load_Controller
from params_slosh import (
    N_SLOSH, FILL_LEVEL, TANK_GEOMETRY, TANK_ASPECT_Y_OVER_X,
    DAMPING_ZETA, R_PERTURB_FRAC_2S,
    TOTAL_TIME_SIM, T_HORIZON, N_NODES, TRAJ_NUM, REF_TRAJ_FILE,
    USE_RESONANT_TRAJ, A_MAX_RESONANT, Z_0_RESONANT, OMEGA_RATIO,
    RESONANT_DC_ACCEL, RESONANT_DC_DIRECTION_DEG,
    MPC_SLOSH_OVERLAY, MPC_OVERLAY_AMPLITUDE, MPC_OVERLAY_OMEGA_RATIO,
    OPENLOOP_PREFIX, OPENLOOP_TITLES,
    FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_LABEL_Y, FONT_SIZE_TICK, FONT_SIZE_LEGEND, FONT_SIZE_SUBTITLE,
)
apply_thesis_style(font_size_title=FONT_SIZE_TITLE, font_size_label=FONT_SIZE_LABEL,
                   font_size_label_y=FONT_SIZE_LABEL_Y, font_size_tick=FONT_SIZE_TICK,
                   font_size_legend=FONT_SIZE_LEGEND, font_size_subtitle=FONT_SIZE_SUBTITLE)


def add_resonant_overlay(ref_traj, dt, omega_n, amplitude=0.04, omega_ratio=1.0):
    pos = np.array(ref_traj["pos"])
    vel = np.array(ref_traj["vel"])
    n_T = len(pos)
    t_arr = np.arange(n_T) * dt
    omega = omega_ratio * omega_n
    A = amplitude
    pos_overlay = np.column_stack([A * np.sin(omega * t_arr),
                                    A * np.cos(omega * t_arr),
                                    np.zeros(n_T)])
    vel_overlay = np.column_stack([ omega * A * np.cos(omega * t_arr),
                                   -omega * A * np.sin(omega * t_arr),
                                    np.zeros(n_T)])
    return {"pos": pos + pos_overlay, "vel": vel + vel_overlay}


def make_resonant_traj_3d(total_time, dt, omega_n, a_max=2.0, z_0=1.0,
                          swirl=True, dc_accel=0.0, dc_direction_deg=45.0):
    n_T   = int(total_time / dt) + 1
    t_arr = np.linspace(0, total_time, n_T)

    env   = a_max * (t_arr / total_time)
    a_x_osc = env * np.sin(omega_n * t_arr)
    a_y_osc = env * np.cos(omega_n * t_arr) if swirl else np.zeros(n_T)

    th       = np.deg2rad(dc_direction_deg)
    a_x_dc   = dc_accel * np.cos(th)
    a_y_dc   = dc_accel * np.sin(th)

    a_x = a_x_osc + a_x_dc
    a_y = a_y_osc + a_y_dc

    v_x, p_x = np.zeros(n_T), np.zeros(n_T)
    v_y, p_y = np.zeros(n_T), np.zeros(n_T)
    for k in range(1, n_T):
        v_x[k] = v_x[k-1] + a_x[k-1] * dt
        p_x[k] = p_x[k-1] + v_x[k-1] * dt
        v_y[k] = v_y[k-1] + a_y[k-1] * dt
        p_y[k] = p_y[k-1] + v_y[k-1] * dt

    pos = np.column_stack([p_x, p_y, np.full(n_T, z_0)])
    vel = np.column_stack([v_x, v_y, np.zeros(n_T)])
    return {"pos": pos, "vel": vel}


_CYL_XI = [1.841, 5.331, 8.536, 11.706, 14.864]


def compute_slosh_parameters(n_modes, fill_level, tank_dim, m_fluid,
                             tank_geometry='rectangular',
                             tank_height=None, g=9.81):
    if tank_height is None:
        tank_height = tank_dim if tank_geometry == 'rectangular' \
            else 2.0 * tank_dim

    a   = tank_dim
    H_L = np.clip(fill_level, 0.05, 0.95) * tank_height

    masses, omega_sq_list = [], []

    if tank_geometry == 'rectangular':
        for n in range(1, n_modes + 1):
            kk   = 2 * n - 1
            arg  = kk * np.pi * H_L / a
            w2   = kk * np.pi * g / a * np.tanh(arg)
            m_n  = m_fluid * 8.0 * np.tanh(arg) / (kk**3 * np.pi**3 * (H_L / a))
            masses.append(m_n)
            omega_sq_list.append(w2)

    elif tank_geometry == 'cylindrical':
        if n_modes > len(_CYL_XI):
            raise ValueError(
                f"Only {len(_CYL_XI)} cylindrical roots tabulated; "
                f"requested {n_modes}.")
        d = 2.0 * a
        for n in range(1, n_modes + 1):
            xi   = _CYL_XI[n - 1]
            w2   = (g * xi / a) * np.tanh(xi * H_L / a)
            m_n  = m_fluid * (d * np.tanh(2.0 * xi * H_L / d)
                              / (xi * (xi**2 - 1.0) * H_L))
            masses.append(m_n)
            omega_sq_list.append(w2)

    else:
        raise ValueError(
            f"Unknown tank_geometry {tank_geometry!r}; "
            f"expected 'rectangular' or 'cylindrical'.")

    m_fixed = max(0.0, m_fluid - sum(masses))
    return masses, omega_sq_list, m_fixed


def build_pendulum_set(n_modes, fill_level, sys_config,
                       tank_geometry='rectangular',
                       tank_aspect_y_over_x=1.0, g=9.81):
    m_fluid = sys_config.mm
    pendulums = []

    if tank_geometry == 'cylindrical':
        a_radius = sys_config.w
        m_n, w2_n, m_fixed = compute_slosh_parameters(
            n_modes, fill_level, a_radius, m_fluid, tank_geometry='cylindrical')
        for k in range(n_modes):
            pendulums.append({
                'l': g / w2_n[k], 'omega_n': np.sqrt(w2_n[k]),
                'm': m_n[k], 'axis': 'xy',
                'mode': k + 1, 'tag': f'mode {k+1} (xy)',
            })
        return pendulums, m_fixed

    a_full = 2.0 * sys_config.w
    b_full = a_full * tank_aspect_y_over_x

    symmetric = abs(tank_aspect_y_over_x - 1.0) < 1e-9
    m_x, w2_x, m_fixed_x = compute_slosh_parameters(
        n_modes, fill_level, a_full, m_fluid, tank_geometry='rectangular')

    if symmetric:
        for k in range(n_modes):
            pendulums.append({
                'l': g / w2_x[k], 'omega_n': np.sqrt(w2_x[k]),
                'm': m_x[k], 'axis': 'xy',
                'mode': k + 1, 'tag': f'mode {k+1} (xy)',
            })
        return pendulums, m_fixed_x

    m_y, w2_y, _ = compute_slosh_parameters(
        n_modes, fill_level, b_full, m_fluid, tank_geometry='rectangular')

    for k in range(n_modes):
        pendulums.append({
            'l': g / w2_x[k], 'omega_n': np.sqrt(w2_x[k]),
            'm': m_x[k], 'axis': 'x',
            'mode': k + 1, 'tag': f'mode {k+1}-x',
        })
        pendulums.append({
            'l': g / w2_y[k], 'omega_n': np.sqrt(w2_y[k]),
            'm': m_y[k], 'axis': 'y',
            'mode': k + 1, 'tag': f'mode {k+1}-y',
        })
    m_fixed = max(0.0, m_fluid - sum(m_x) - sum(m_y))
    return pendulums, m_fixed


def _axis_project(r, v, axis, l_k):
    if axis == 'x':
        r = np.array([r[0], 0.0, r[2]])
        v = np.array([v[0], 0.0, v[2]])
    elif axis == 'y':
        r = np.array([0.0, r[1], r[2]])
        v = np.array([0.0, v[1], v[2]])
    rn = np.linalg.norm(r)
    if rn > 1e-10:
        r = r * (l_k / rn)
    v = v - (np.dot(r, v) / l_k**2) * r
    return r, v


class Cuavs_Load_2Slosh(Cuavs_Load_Controller):

    def __init__(self, n_slosh=N_SLOSH, fill_level=FILL_LEVEL, *args, **kwargs):
        self.N_modes    = n_slosh
        self.fill_level = fill_level
        super().__init__(*args, **kwargs)

        self.pendulums, self.m_fixed = build_pendulum_set(
            n_slosh, fill_level, self.sys_config,
            tank_geometry=TANK_GEOMETRY,
            tank_aspect_y_over_x=TANK_ASPECT_Y_OVER_X,
        )
        self.N_s = len(self.pendulums)

        self.marble_p0 = []
        for k, p in enumerate(self.pendulums):
            l_k = p['l']
            r_perturb = l_k * R_PERTURB_FRAC_2S
            sign      = 1.0 if k % 2 == 0 else -1.0
            if p['axis'] == 'xy':
                rx, ry = sign * r_perturb * np.cos(np.pi / 6), \
                                r_perturb * np.sin(np.pi / 6)
            elif p['axis'] == 'x':
                rx, ry = sign * r_perturb, 0.0
            else:
                rx, ry = 0.0, sign * r_perturb
            r_z = -np.sqrt(max(l_k**2 - rx**2 - ry**2, 1e-10))
            self.marble_p0 += [rx, ry, r_z]

    def config_ocp(self):
        pass

    def run_simulation(self, ref_traj, stride=1):
        pos_ref = np.array(ref_traj["pos"])
        vel_ref = np.array(ref_traj["vel"])
        n_T     = pos_ref.shape[0]
        dt      = self.dt
        g_w     = np.array([0., 0., -9.81])
        N_s     = self.N_s
        g       = 9.81

        pendulums = self.pendulums
        l_k_list  = [p['l']        for p in pendulums]
        omega_n   = [p['omega_n']  for p in pendulums]
        m_k       = [p['m']        for p in pendulums]
        axis_list = [p['axis']     for p in pendulums]

        symmetric = all(ax == 'xy' for ax in axis_list)
        geom_tag  = (TANK_GEOMETRY + (' (square, spherical pendulums)' if symmetric
                                       and TANK_GEOMETRY == 'rectangular' else '')
                                   + (' (non-square, axis-locked pendulums)'
                                       if not symmetric else ''))
        print(f"Slosh pendulums (Dodge {geom_tag}, fill={self.fill_level:.0%}):  "
              f"{N_s} total ({self.N_modes} modes)")
        for k, p in enumerate(pendulums):
            print(f"  {p['tag']:>10s}: m={p['m']:.4f} kg  "
                  f"l={p['l']:.4f} m  ω_n={p['omega_n']:.3f} rad/s  "
                  f"T={2*np.pi/p['omega_n']:.3f} s")
        print(f"  fixed mass: m_0={self.m_fixed:.4f} kg")

        def _diff(arr):
            d = np.zeros_like(arr)
            d[1:-1] = (arr[2:] - arr[:-2]) / (2 * dt)
            d[0]    = (arr[1]  - arr[0])   / dt
            d[-1]   = (arr[-1] - arr[-2])  / dt
            return d

        a_ref = _diff(vel_ref)

        def _yaw_quat(vel):
            speed = np.linalg.norm(vel[:2])
            if speed < 0.02:
                return np.array([1., 0., 0., 0.])
            yaw = np.arctan2(vel[1], vel[0])
            q   = Rsci.from_euler('z', yaw).as_quat()
            return np.array([q[3], q[0], q[1], q[2]])

        quat_ref  = np.array([_yaw_quat(vel_ref[t]) for t in range(n_T)])
        yaw       = np.unwrap(np.arctan2(vel_ref[:, 1], vel_ref[:, 0]))
        yaw_rate  = _diff(yaw)
        omega_ref = np.column_stack([np.zeros((n_T, 2)), yaw_rate])
        alpha_ref = _diff(omega_ref)

        qi_ref   = np.tile([0., 0., 1.] * self.n, (n_T, 1))
        wi_zeros = np.zeros(3 * self.n)

        def slosh_derivs(r_list, v_list, t_idx):
            q_o  = quat_ref[t_idx]
            w_o  = omega_ref[t_idx]
            a_o  = a_ref[t_idx]
            al_o = alpha_ref[t_idx]
            R_o  = Rsci.from_quat([q_o[1], q_o[2], q_o[3], q_o[0]]).as_matrix()

            dr_list, dv_list = [], []
            for k in range(N_s):
                r_k  = r_list[k]
                v_k  = v_list[k]
                l_k  = l_k_list[k]
                wn_k = omega_n[k]

                a_eff = (R_o.T @ (g_w - a_o)
                         - np.cross(al_o, r_k)
                         - np.cross(w_o, np.cross(w_o, r_k))
                         - 2.0 * np.cross(w_o, v_k))

                lam = -(np.dot(r_k, a_eff) + np.dot(v_k, v_k)) / l_k**2

                v_tang = v_k - (np.dot(r_k, v_k) / l_k**2) * r_k
                a_damp = -2.0 * DAMPING_ZETA * wn_k * v_tang

                dr_list.append(v_k.copy())
                dv_list.append(a_eff + lam * r_k + a_damp)
            return dr_list, dv_list

        def rk4_step(r_list, v_list, t_idx):
            t2 = min(t_idx + 1, n_T - 1)
            dr1, dv1 = slosh_derivs(r_list, v_list, t_idx)
            r2 = [r_list[k] + .5*dt*dr1[k] for k in range(N_s)]
            v2 = [v_list[k] + .5*dt*dv1[k] for k in range(N_s)]
            dr2, dv2 = slosh_derivs(r2, v2, t2)
            r3 = [r_list[k] + .5*dt*dr2[k] for k in range(N_s)]
            v3 = [v_list[k] + .5*dt*dv2[k] for k in range(N_s)]
            dr3, dv3 = slosh_derivs(r3, v3, t2)
            r4 = [r_list[k] +    dt*dr3[k] for k in range(N_s)]
            v4 = [v_list[k] +    dt*dv3[k] for k in range(N_s)]
            dr4, dv4 = slosh_derivs(r4, v4, t2)
            r_new = [r_list[k] + (dt/6.)*(dr1[k]+2*dr2[k]+2*dr3[k]+dr4[k]) for k in range(N_s)]
            v_new = [v_list[k] + (dt/6.)*(dv1[k]+2*dv2[k]+2*dv3[k]+dv4[k]) for k in range(N_s)]
            for k in range(N_s):
                r_new[k], v_new[k] = _axis_project(
                    r_new[k], v_new[k], axis_list[k], l_k_list[k])
            return r_new, v_new

        marble_p0 = np.array(self.marble_p0, dtype=float).reshape(N_s, 3)
        r_list = [marble_p0[k].copy() for k in range(N_s)]
        v_list = [np.zeros(3)         for k in range(N_s)]

        print(f"Starting open-loop slosh simulation (RK4), {N_s} pendulums...")
        for k in range(N_s):
            print(f"  {pendulums[k]['tag']:>10s} init: r=[{r_list[k][0]:.4f}, "
                  f"{r_list[k][1]:.4f}, {r_list[k][2]:.4f}] "
                  f"|r|={np.linalg.norm(r_list[k]):.5f} m  l={l_k_list[k]:.5f} m")

        real_traj = []
        for t in range(n_T):
            marble_pos = np.concatenate(r_list)
            marble_vel = np.concatenate(v_list)
            real_traj.append(np.concatenate([
                pos_ref[t], quat_ref[t], vel_ref[t], omega_ref[t],
                qi_ref[t],  wi_zeros,
                marble_pos, marble_vel
            ]))
            r_list, v_list = rk4_step(r_list, v_list, t)

        real_traj = np.array(real_traj)
        control_u = np.zeros((n_T, self.n * 4))
        print("Done.")
        for k in range(N_s):
            wi = 37 + k * 3
            print(f"  {pendulums[k]['tag']:>10s} range: "
                  f"x=[{real_traj[:, wi  ].min():.3f},{real_traj[:, wi  ].max():.3f}]  "
                  f"y=[{real_traj[:, wi+1].min():.3f},{real_traj[:, wi+1].max():.3f}]  "
                  f"z=[{real_traj[:, wi+2].min():.3f},{real_traj[:, wi+2].max():.3f}] m")
        return real_traj, control_u


if __name__ == "__main__":
    import os

    try:
        from params_slosh import CONTROLLER_TYPE as _CONTROLLER_TYPE
    except ImportError:
        _CONTROLLER_TYPE = 'openloop'

    if _CONTROLLER_TYPE == 'lyapunov':
        print(f"[slosh2_3D] CONTROLLER_TYPE='lyapunov' → "
              f"dispatching to slosh_lyapunov2_3D.main()")
        from Scripts.python_scripts.slosh_lyapunov2_3D import main as _lyap_main
        _lyap_main()
        import sys as _sys
        _sys.exit(0)

    PICTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(PICTURES_DIR, exist_ok=True)
    _pic = lambda name: os.path.join(PICTURES_DIR, name)

    from controller_slosh import get_ref_traj
    from env_config import visualize_environment

    sys_config = system_config(t_horizon=T_HORIZON, n_nodes=N_NODES,
                               total_time_sim=TOTAL_TIME_SIM)

    if USE_RESONANT_TRAJ:
        tank_dim_pre = (2.0 * sys_config.w
                        if TANK_GEOMETRY == 'rectangular'
                        else sys_config.w)
        _, omega_sq_pre, _ = compute_slosh_parameters(
            N_SLOSH, FILL_LEVEL, tank_dim_pre, sys_config.mm,
            tank_geometry=TANK_GEOMETRY)
        omega_n_traj = OMEGA_RATIO * np.sqrt(omega_sq_pre[0])
        ref_traj = make_resonant_traj_3d(
            total_time=TOTAL_TIME_SIM,
            dt=sys_config.dt,
            omega_n=omega_n_traj,
            a_max=A_MAX_RESONANT,
            z_0=Z_0_RESONANT,
            swirl=True,
            dc_accel=RESONANT_DC_ACCEL,
            dc_direction_deg=RESONANT_DC_DIRECTION_DEG,
        )
        print(f"Resonant trajectory (swirl): ω_drive = {omega_n_traj:.3f} rad/s,  "
              f"a_osc = {A_MAX_RESONANT} m/s²,  ratio = {OMEGA_RATIO},  "
              f"DC drift = {RESONANT_DC_ACCEL} m/s² @ {RESONANT_DC_DIRECTION_DEG}°  "
              f"(v_drift after {TOTAL_TIME_SIM} s ≈ "
              f"{RESONANT_DC_ACCEL * TOTAL_TIME_SIM:.2f} m/s)")
    else:
        from slosh_smooth_3D import make_smooth_accelerating_trajectory
        ref_traj = make_smooth_accelerating_trajectory(
            total_time=TOTAL_TIME_SIM,
            dt=sys_config.dt,
            R_loop=6.0,
            z_0=0.5, z_end=8.0,
            omega_start=0.10, omega_end=0.40,
            super_omega=None, super_amp=0.0,
        )
        ref_traj = {'pos': np.array(ref_traj['pos']),
                    'vel': np.array(ref_traj['vel'])}
        print("Smooth analytical figure-8 trajectory (no MPC overlay)")
        print(f"  R_loop=6.0 m, z 0.5→8.0 m, ω_phase 0.10→0.40 rad/s "
              f"over {TOTAL_TIME_SIM}s")

    controller = Cuavs_Load_2Slosh(
        n_slosh=N_SLOSH,
        fill_level=FILL_LEVEL,
        sys_config=sys_config,
        t_horizon=T_HORIZON,
        n_nodes=N_NODES,
        total_time_sim=TOTAL_TIME_SIM,
    )

    sim_results, sim_u = controller.run_simulation(ref_traj)

    pendulums  = controller.pendulums
    N_pend     = len(pendulums)
    l_k_diag   = [p['l']       for p in pendulums]
    m_k_diag   = [p['m']       for p in pendulums]
    tag_diag   = [p['tag']     for p in pendulums]
    axis_diag  = [p['axis']    for p in pendulums]

    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(DATA_DIR, exist_ok=True)
    sim_data_file = os.path.join(DATA_DIR, "simulation_3d_2slosh.npz")
    np.savez_compressed(sim_data_file, sim_results=sim_results, sim_u=sim_u)
    sim_data = np.load(sim_data_file)

    ani = visualize_environment(sys_config, sim_data=sim_data, ref_traj=ref_traj,
                                point_down=False, plot_marble=True, if_plot_env=True)
    plt.savefig(_pic("2slosh_snapshot_env.png"), dpi=100, bbox_inches='tight')
    print("Saved wide snapshot (with env) -> figures/2slosh_snapshot_env.png")

    ani2 = visualize_environment(sys_config, sim_data=sim_data, ref_traj=ref_traj,
                                 point_down=False, plot_marble=True, if_plot_env=False)
    plt.savefig(_pic("2slosh_snapshot.png"), dpi=100, bbox_inches='tight')
    print("Saved close-up snapshot          -> figures/2slosh_snapshot.png")

    dt_sim = sys_config.dt
    t_arr  = np.arange(len(sim_results)) * dt_sim
    colors = ['b', 'green', 'purple', 'brown', 'teal', 'olive']
# Figure 1 in thesis
    fig2, axes = plt.subplots(N_pend * 2, 1, figsize=(13, 3.5 * N_pend + 1), sharex=True)
    for k in range(N_pend):
        wi = 37 + k * 3
        r_hist = sim_results[:, wi:wi+3]
        c = colors[k % len(colors)]; base = k * 2
        axes[base+0].plot(t_arr, r_hist[:, 0], c)
        axes[base+0].set_ylabel(f'$r_{{{k+1},x}}$ [m]', fontsize=FONT_SIZE_LABEL_Y); axes[base+0].grid(True)
        axes[base+1].plot(t_arr, r_hist[:, 1], c)
        axes[base+1].set_ylabel(f'$r_{{{k+1},y}}$ [m]', fontsize=FONT_SIZE_LABEL_Y); axes[base+1].grid(True)
    axes[-1].set_xlabel('time [s]')
    fig2.tight_layout()
    plt.savefig(_pic(f"{OPENLOOP_PREFIX}1.png"), dpi=100, bbox_inches='tight')
    print(f"Saved {OPENLOOP_PREFIX}1 (slosh amplitude)")

    pos_ref_arr = np.array(ref_traj["pos"])
    vel_ref_arr = np.array(ref_traj["vel"])
    n_T_ref = len(pos_ref_arr); t_ref = np.arange(n_T_ref) * dt_sim

    def _diff(a):
        d = np.zeros_like(a)
        d[1:-1] = (a[2:] - a[:-2]) / (2 * dt_sim)
        d[0]    = (a[1]  - a[0])   / dt_sim
        d[-1]   = (a[-1] - a[-2])  / dt_sim
        return d
    a_ref_arr = _diff(vel_ref_arr)
# Figure 4 in thesis
    fig3, ax3 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        ax3[0].plot(t_ref, pos_ref_arr[:, k], col, label=f'$p_{lbl}$')
        ax3[1].plot(t_ref, vel_ref_arr[:, k], col, label=f'$v_{lbl}$')
        ax3[2].plot(t_ref, a_ref_arr[:, k],   col, label=f'$a_{lbl}$')
    for axk, ylab in zip(ax3, ['pos. [m]', 'vel. [m/s]', 'accel. [m/s$^2$]']):
        axk.set_ylabel(ylab); axk.legend(fontsize=FONT_SIZE_LEGEND, loc='upper left', ncol=3); axk.grid(True)
    ax3[-1].set_xlabel('time [s]')
    fig3.tight_layout()
    plt.savefig(_pic(f"{OPENLOOP_PREFIX}4.png"), dpi=100, bbox_inches='tight')
    print(f"Saved {OPENLOOP_PREFIX}4 (box trajectory)")

    fig4, ax4 = plt.subplots(1, N_pend, figsize=(6 * N_pend, 6))
    if N_pend == 1: ax4 = [ax4]
    fig4.suptitle("Slosh Mass Trajectory - Top-Down View (body x-y plane)", fontsize=FONT_SIZE_SUBTITLE)
    for k in range(N_pend):
        wi = 37 + k * 3; rh = sim_results[:, wi:wi+3]; lk = l_k_diag[k]
        ax4[k].plot(rh[:, 0], rh[:, 1], colors[k % len(colors)], alpha=0.6, lw=0.8)
        ax4[k].plot(rh[0, 0], rh[0, 1], 'go', markersize=8, label='start')
        ax4[k].plot(rh[-1, 0], rh[-1, 1], 'r^', markersize=8, label='end')
        circ = plt.Circle((0, 0), lk, color='k', ls='--', fill=False, alpha=0.3,
                          label=f'|r|={lk:.3f} m')
        ax4[k].add_patch(circ)
        ax4[k].set_xlabel(f'{tag_diag[k]} r_x [m]')
        ax4[k].set_ylabel(f'{tag_diag[k]} r_y [m]')
        ax4[k].set_title(f"{tag_diag[k]} (axis={axis_diag[k]})", fontsize=FONT_SIZE_TITLE)
        ax4[k].set_aspect('equal'); ax4[k].grid(True); ax4[k].legend(fontsize=FONT_SIZE_LEGEND)
    fig4.tight_layout()
    plt.savefig(_pic("2slosh_topdown.png"), dpi=100, bbox_inches='tight')
    print("Saved top-down -> figures/2slosh_topdown.png")
# Figure 2 in thesis
    fig5, ax5 = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    a_box_mag = np.linalg.norm(a_ref_arr[:len(t_arr)], axis=1)
    ax5[0].plot(t_arr, a_box_mag, 'k', label=r'$|a_{\mathrm{box}}|$')
    ax5[0].set_ylabel(r'$|a|$ [m/s$^2$]'); ax5[0].grid(True)
    for k in range(N_pend):
        wi = 37 + k * 3; rh = sim_results[:, wi:wi+3]
        r_horiz = np.linalg.norm(rh[:, :2], axis=1)
        ax5[1].plot(t_arr, r_horiz, colors[k % len(colors)], label=f'{tag_diag[k]}')
    ax5[1].set_ylabel(r'$|r_h|$ [m]'); ax5[1].set_xlabel('time [s]')
    ax5[1].grid(True); ax5[1].legend(fontsize=FONT_SIZE_LEGEND, ncol=2, loc='upper center')
    fig5.tight_layout()
    plt.savefig(_pic(f"{OPENLOOP_PREFIX}2.png"), dpi=100, bbox_inches='tight')
    print(f"Saved {OPENLOOP_PREFIX}2 (slosh response)")
# Figure 3 in thesis
    fig6, ax6 = plt.subplots(N_pend, 1, figsize=(13, 8), sharex=True)
    if N_pend == 1: ax6 = [ax6]
    for k in range(N_pend):
        wi = 37 + k * 3
        sig = sim_results[:, wi + (1 if axis_diag[k] == 'y' else 0)]
        sig = sig - sig.mean()
        N_fft = len(sig)
        freqs = np.fft.rfftfreq(N_fft, d=dt_sim)
        amp = np.abs(np.fft.rfft(sig)) * 2.0 / N_fft
        ax6[k].plot(freqs, amp, colors[k % len(colors)])
        f_n = np.sqrt(9.81 / l_k_diag[k]) / (2.0 * np.pi)
        ax6[k].axvline(f_n, color='k', ls='--', alpha=0.4,
                       label=f'{tag_diag[k]}: $f_n$={f_n:.3f} Hz')
        ax6[k].set_xlim(0, max(3.0, 3.0 * f_n))
        ax6[k].set_ylabel(f'$|\\mathrm{{FFT}}|_{{{k+1}}}$')
        ax6[k].legend(fontsize=FONT_SIZE_LEGEND, loc='upper right'); ax6[k].grid(True)
    ax6[-1].set_xlabel('frequency [Hz]')
    fig6.tight_layout()
    plt.savefig(_pic(f"{OPENLOOP_PREFIX}3.png"), dpi=100, bbox_inches='tight')
    print(f"Saved {OPENLOOP_PREFIX}3 (FFT)")

    plt.show()
