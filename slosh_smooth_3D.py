import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg') if os.environ.get('DISPLAY', '') == '' else None
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rsci

# Make sure we can import params_slosh whether run from project root or from
# python_scripts directly.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from params_slosh import (
    N_SLOSH, FILL_LEVEL, TANK_GEOMETRY, TANK_ASPECT_Y_OVER_X,
    DAMPING_ZETA, R_PERTURB_FRAC_2S, PENDULUM_LENGTH, R_PERTURB_1S,
    TOTAL_TIME_SIM, T_HORIZON, N_NODES,
    SHOW_ANIMATION, SAVE_FIGURES,
    FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_LEGEND, FONT_SIZE_SUBTITLE,
)
from figure_setup import apply_thesis_style
from paper_plot_style import RAL_STYLE
apply_thesis_style(font_size_title=FONT_SIZE_TITLE, font_size_label=FONT_SIZE_LABEL,
                   font_size_legend=FONT_SIZE_LEGEND, font_size_subtitle=FONT_SIZE_SUBTITLE)

PICTURES_DIR = os.path.join(_THIS_DIR, "pictures")
os.makedirs(PICTURES_DIR, exist_ok=True)
_pic = lambda name: os.path.join(PICTURES_DIR, name)

g = 9.81
dt_sim = T_HORIZON / N_NODES   # 0.05 s with defaults

## smooth analytical trajectory: figure-8 with linearly growing traverse speed
def make_smooth_accelerating_trajectory(total_time, dt, R_loop=3.0, z_0=1.0,
                                         z_end=None,
                                         omega_start=0.10, omega_end=0.50,
                                         super_omega=None,
                                         super_amp=0.0,
                                         coast_fraction=0.0):
    """
    Smooth figure-8 trajectory that ACCELERATES along the path.

    The path is a Lissajous figure-8 (x = R sin(theta), y = R sin(theta)cos(theta))
    parameterised by a phase theta(t) that itself accelerates: theta(t) starts
    at angular rate omega_start and ramps linearly to omega_end over the sim.
    Because theta itself accelerates, the box also accelerates along the path
    (non-constant velocity along the figure-8).

    coast_fraction : float in [0, 1)
        Fraction of total path (in theta) to fly at constant speed.
        E.g. coast_fraction=1/3 means the last third of the path (by arc
        length proxy theta) coasts at the speed reached at the 2/3 mark.
        theta_ddot is forced to zero in the coast phase, so centripetal
        acceleration is constant (no tangential component) and the slosh
        can ring down cleanly.

    An optional fast sinusoidal "super_omega" wobble is added on top to push
    slosh modes (e.g. at the slosh natural frequency).  Set super_amp=0 to
    disable.
    """
    n_T = int(total_time / dt) + 1
    t = np.linspace(0.0, total_time, n_T)

    # Linearly-ramping phase rate: theta_dot(t) = omega_start + slope*t
    slope = (omega_end - omega_start) / total_time
    theta_ramp  = omega_start * t + 0.5 * slope * t ** 2
    theta_dot_ramp   = omega_start + slope * t
    theta_ddot_ramp  = np.full(n_T, slope)

    if coast_fraction > 0.0:
        # Total phase at end of full ramp
        theta_total = theta_ramp[-1]
        theta_switch = (1.0 - coast_fraction) * theta_total

        # Time index where we hit theta_switch
        i_sw = int(np.searchsorted(theta_ramp, theta_switch))
        i_sw = max(1, min(i_sw, n_T - 1))

        omega_sw   = theta_dot_ramp[i_sw]   # constant speed in coast phase
        t_sw       = t[i_sw]
        theta_sw   = theta_ramp[i_sw]

        theta     = theta_ramp.copy()
        theta_dot = theta_dot_ramp.copy()
        theta_ddot = theta_ddot_ramp.copy()

        # Override coast phase with constant speed
        coast = t >= t_sw
        theta[coast]      = theta_sw + omega_sw * (t[coast] - t_sw)
        theta_dot[coast]  = omega_sw
        theta_ddot[coast] = 0.0

        print(f"[trajectory] coast starts at t={t_sw:.1f}s "
              f"(theta={theta_sw:.2f} rad, omega={omega_sw:.3f} rad/s); "
              f"theta_switch={theta_switch:.2f}/{theta_total:.2f} rad")
    else:
        theta      = theta_ramp
        theta_dot  = theta_dot_ramp
        theta_ddot = theta_ddot_ramp

    sin_t = np.sin(theta);  cos_t = np.cos(theta)

    # Figure-8 path (Lissajous 1:2 in body x-y)
    x = R_loop * sin_t
    y = R_loop * sin_t * cos_t
    # Linear climb in z if z_end is given; otherwise stay at z_0.
    if z_end is None or abs(z_end - z_0) < 1e-9:
        z = np.full(n_T, z_0)
        vz_arr = np.zeros(n_T)
        az_arr = np.zeros(n_T)
    else:
        z = z_0 + (z_end - z_0) * (t / total_time)
        vz_arr = np.full(n_T, (z_end - z_0) / total_time)
        az_arr = np.zeros(n_T)   # linear ramp has zero acceleration in z

    # Analytical velocities & accelerations via chain rule on theta(t)
    # dx/dt = R cos(theta) * theta_dot
    dx_dth = R_loop * cos_t
    dy_dth = R_loop * (cos_t ** 2 - sin_t ** 2)   # = R cos(2 theta)
    d2x_dth2 = -R_loop * sin_t
    d2y_dth2 = -4 * R_loop * sin_t * cos_t        # = -2 R sin(2 theta)

    vx = dx_dth * theta_dot
    vy = dy_dth * theta_dot
    vz = vz_arr
    ax = d2x_dth2 * theta_dot ** 2 + dx_dth * theta_ddot
    ay = d2y_dth2 * theta_dot ** 2 + dy_dth * theta_ddot
    az = az_arr

    # Optional resonant overlay at super_omega (drives slosh)
    if super_amp > 0 and super_omega is not None and super_omega > 0:
        w = super_omega
        x  +=  super_amp * np.sin(w * t)
        y  +=  super_amp * np.cos(w * t)
        vx +=  w * super_amp * np.cos(w * t)
        vy += -w * super_amp * np.sin(w * t)
        ax += -w * w * super_amp * np.sin(w * t)
        ay += -w * w * super_amp * np.cos(w * t)

    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, az])
    return {"pos": pos, "vel": vel, "acc": acc, "theta": theta,
            "theta_dot": theta_dot}


## Dodge equivalent-mechanical-model parameters (inlined, no controller imports)
_CYL_XI = [1.841, 5.331, 8.536, 11.706, 14.864]

def compute_slosh_parameters(n_modes, fill_level, tank_dim, m_fluid,
                              tank_geometry='rectangular', tank_height=None):
    """Same formulas as slosh2_3D.py but standalone."""
    if tank_height is None:
        tank_height = tank_dim if tank_geometry == 'rectangular' \
            else 2.0 * tank_dim
    a = tank_dim
    H_L = np.clip(fill_level, 0.05, 0.95) * tank_height
    masses, omega_sq = [], []
    if tank_geometry == 'rectangular':
        for n in range(1, n_modes + 1):
            kk = 2 * n - 1
            arg = kk * np.pi * H_L / a
            w2 = kk * np.pi * g / a * np.tanh(arg)
            m_n = m_fluid * 8.0 * np.tanh(arg) / (kk**3 * np.pi**3 * (H_L / a))
            masses.append(m_n); omega_sq.append(w2)
    elif tank_geometry == 'cylindrical':
        d_diam = 2.0 * a
        for n in range(1, n_modes + 1):
            xi = _CYL_XI[n - 1]
            w2 = (g * xi / a) * np.tanh(xi * H_L / a)
            m_n = m_fluid * (d_diam * np.tanh(2.0 * xi * H_L / d_diam)
                              / (xi * (xi**2 - 1.0) * H_L))
            masses.append(m_n); omega_sq.append(w2)
    else:
        raise ValueError(tank_geometry)
    m_fixed = max(0.0, m_fluid - sum(masses))
    return masses, omega_sq, m_fixed


def build_pendulum_set(n_modes, fill_level, box_half_width=0.5, m_fluid=1.0,
                       tank_geometry='rectangular', aspect_y_over_x=1.0):
    pendulums = []
    if tank_geometry == 'cylindrical':
        m_n, w2_n, m0 = compute_slosh_parameters(
            n_modes, fill_level, box_half_width, m_fluid, 'cylindrical')
        for k in range(n_modes):
            pendulums.append(dict(l=g/w2_n[k], omega_n=np.sqrt(w2_n[k]),
                                  m=m_n[k], axis='xy', mode=k+1,
                                  tag=f'mode {k+1} (xy)'))
        return pendulums, m0
    # rectangular
    a_full = 2.0 * box_half_width
    b_full = a_full * aspect_y_over_x
    sym = abs(aspect_y_over_x - 1.0) < 1e-9
    m_x, w2_x, m0x = compute_slosh_parameters(
        n_modes, fill_level, a_full, m_fluid, 'rectangular')
    if sym:
        for k in range(n_modes):
            pendulums.append(dict(l=g/w2_x[k], omega_n=np.sqrt(w2_x[k]),
                                  m=m_x[k], axis='xy', mode=k+1,
                                  tag=f'mode {k+1} (xy)'))
        return pendulums, m0x
    m_y, w2_y, _ = compute_slosh_parameters(
        n_modes, fill_level, b_full, m_fluid, 'rectangular')
    for k in range(n_modes):
        pendulums.append(dict(l=g/w2_x[k], omega_n=np.sqrt(w2_x[k]),
                              m=m_x[k], axis='x', mode=k+1,
                              tag=f'mode {k+1}-x'))
        pendulums.append(dict(l=g/w2_y[k], omega_n=np.sqrt(w2_y[k]),
                              m=m_y[k], axis='y', mode=k+1,
                              tag=f'mode {k+1}-y'))
    return pendulums, max(0.0, m_fluid - sum(m_x) - sum(m_y))


def _axis_project(r, v, axis, l):
    if axis == 'x':
        r = np.array([r[0], 0.0, r[2]]); v = np.array([v[0], 0.0, v[2]])
    elif axis == 'y':
        r = np.array([0.0, r[1], r[2]]); v = np.array([0.0, v[1], v[2]])
    rn = np.linalg.norm(r)
    if rn > 1e-10: r = r * (l / rn)
    v = v - (np.dot(r, v) / l**2) * r
    return r, v


## slosh dynamics integrator
def integrate_slosh(ref_traj, pendulums, dt, damping_zeta=0.02,
                    perturb_frac=0.30):
    """
    Drive the pendulums from the box trajectory.  Box assumed level (no roll
    or pitch) with yaw aligned to velocity direction.  Pendulums live in body
    frame with the constraint |r_k| = l_k enforced after each step.
    """
    pos = np.array(ref_traj['pos'])
    vel = np.array(ref_traj['vel'])
    n_T = len(pos)

    # Acceleration (use analytical if available, else finite-diff)
    if 'acc' in ref_traj:
        acc = np.array(ref_traj['acc'])
    else:
        acc = np.zeros_like(vel)
        acc[1:-1] = (vel[2:] - vel[:-2]) / (2 * dt)
        acc[0] = (vel[1] - vel[0]) / dt
        acc[-1] = (vel[-1] - vel[-2]) / dt

    # Container holds a fixed orientation throughout the flight (no yaw-facing-
    # forward, no rotation).  This keeps the box visually stationary in
    # attitude and removes the Coriolis/Euler coupling from the slosh EOM.
    # Quaternion is identity for all t; omega and alpha are exactly zero.
    quat  = np.tile(np.array([1., 0., 0., 0.]), (n_T, 1))
    omega = np.zeros((n_T, 3))
    alpha = np.zeros((n_T, 3))

    g_w = np.array([0., 0., -9.81])
    N_p = len(pendulums)

    # Initial conditions: each pendulum perturbed along its axis
    r_list = []; v_list = []
    for k, p in enumerate(pendulums):
        l_k = p['l']
        rp = l_k * perturb_frac
        sign = 1.0 if k % 2 == 0 else -1.0
        if p['axis'] == 'xy':
            rx = sign * rp * np.cos(np.pi/6)
            ry = rp * np.sin(np.pi/6)
        elif p['axis'] == 'x':
            rx, ry = sign * rp, 0.0
        else:  # y
            rx, ry = 0.0, sign * rp
        rz = -np.sqrt(max(l_k**2 - rx**2 - ry**2, 1e-10))
        r_list.append(np.array([rx, ry, rz]))
        v_list.append(np.zeros(3))

    def derivs(r_list, v_list, t_idx):
        q = quat[t_idx]
        w = omega[t_idx]; al = alpha[t_idx]; a_o = acc[t_idx]
        R = Rsci.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        dr_list, dv_list = [], []
        for k, p in enumerate(pendulums):
            r = r_list[k]; v = v_list[k]
            l_k = p['l']; wn = p['omega_n']
            a_eff = (R.T @ (g_w - a_o)
                     - np.cross(al, r)
                     - np.cross(w, np.cross(w, r))
                     - 2.0 * np.cross(w, v))
            lam = -(np.dot(r, a_eff) + np.dot(v, v)) / l_k**2
            v_tang = v - (np.dot(r, v) / l_k**2) * r
            a_damp = -2.0 * damping_zeta * wn * v_tang
            dr_list.append(v.copy())
            dv_list.append(a_eff + lam * r + a_damp)
        return dr_list, dv_list

    history_r = np.zeros((n_T, N_p, 3))
    history_v = np.zeros((n_T, N_p, 3))
    for t_idx in range(n_T):
        for k in range(N_p):
            history_r[t_idx, k] = r_list[k]
            history_v[t_idx, k] = v_list[k]
        t2 = min(t_idx + 1, n_T - 1)
        dr1, dv1 = derivs(r_list, v_list, t_idx)
        r2 = [r_list[k] + .5*dt*dr1[k] for k in range(N_p)]
        v2 = [v_list[k] + .5*dt*dv1[k] for k in range(N_p)]
        dr2, dv2 = derivs(r2, v2, t2)
        r3 = [r_list[k] + .5*dt*dr2[k] for k in range(N_p)]
        v3 = [v_list[k] + .5*dt*dv2[k] for k in range(N_p)]
        dr3, dv3 = derivs(r3, v3, t2)
        r4 = [r_list[k] + dt*dr3[k] for k in range(N_p)]
        v4 = [v_list[k] + dt*dv3[k] for k in range(N_p)]
        dr4, dv4 = derivs(r4, v4, t2)
        r_new = [r_list[k] + (dt/6)*(dr1[k]+2*dr2[k]+2*dr3[k]+dr4[k]) for k in range(N_p)]
        v_new = [v_list[k] + (dt/6)*(dv1[k]+2*dv2[k]+2*dv3[k]+dv4[k]) for k in range(N_p)]
        for k in range(N_p):
            r_new[k], v_new[k] = _axis_project(r_new[k], v_new[k],
                                                pendulums[k]['axis'],
                                                pendulums[k]['l'])
        r_list, v_list = r_new, v_new
    return history_r, history_v, dict(quat=quat, omega=omega, alpha=alpha,
                                       acc=acc)


## plotting
def plot_all(ref_traj, pendulums, hist_r, hist_v, aux, dt, prefix):
    pos = ref_traj['pos']; vel = ref_traj['vel']; acc = aux['acc']
    n_T = len(pos)
    t = np.arange(n_T) * dt
    N_p = len(pendulums)
    colors = ['k', 'green', 'purple', 'brown', 'teal', 'olive']
    tags = [p['tag'] for p in pendulums]
    l_k_diag = [p['l'] for p in pendulums]

    # Fig 1: 3D path of the box, with pendulum world-frame trails
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], 'r-', lw=1.2, alpha=0.8,
            label='Box path')
    ax.plot(pos[0, 0], pos[0, 1], pos[0, 2], 'go', markersize=10, label='start')
    ax.plot(pos[-1, 0], pos[-1, 1], pos[-1, 2], 'r^', markersize=10, label='end')
    # Pendulum world position = box pos + R(yaw) @ body_r
    for k, p in enumerate(pendulums):
        r_b = hist_r[:, k]
        # Build R(yaw) per step
        yaw = np.arctan2(vel[:, 1], vel[:, 0])
        cy = np.cos(yaw); sy = np.sin(yaw)
        rw_x = pos[:, 0] + cy * r_b[:, 0] - sy * r_b[:, 1]
        rw_y = pos[:, 1] + sy * r_b[:, 0] + cy * r_b[:, 1]
        rw_z = pos[:, 2] + r_b[:, 2]
        c = colors[k % len(colors)]
        ax.plot(rw_x, rw_y, rw_z, color=c, lw=0.8, alpha=0.6,
                label=f'{tags[k]} trail')
    # Font sizes tuned for 2-column A4 layout (figures rendered ~8 cm wide)
    TITLE_FS  = FONT_SIZE_SUBTITLE   # thesis-sized, from params_slosh
    LABEL_FS  = FONT_SIZE_LABEL
    TICK_FS   = FONT_SIZE_LABEL
    LEGEND_FS = FONT_SIZE_LEGEND

    ax.set_xlabel('x [m]', fontsize=LABEL_FS)
    ax.set_ylabel('y [m]', fontsize=LABEL_FS)
    ax.set_zlabel('z [m]', fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.set_title(f'{prefix}: figure-8 path', fontsize=TITLE_FS)
    ax.legend(fontsize=LEGEND_FS)
    fig.tight_layout()
    plt.savefig(_pic(f'{prefix}_path3d.png'), dpi=110, bbox_inches='tight')
    print(f'Saved {prefix}_path3d.png')

    # Fig 2: Box position, velocity, acceleration
    fig2, ax2 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    fig2.suptitle(f'{prefix}: box trajectory', fontsize=TITLE_FS)
    for k, (lbl, col) in enumerate(zip('xyz', 'bgr')):
        ax2[0].plot(t, pos[:, k], col, label=f'p_{lbl}')
        ax2[1].plot(t, vel[:, k], col, label=f'v_{lbl}')
        ax2[2].plot(t, acc[:, k], col, label=f'a_{lbl}')
    speed = np.linalg.norm(vel, axis=1)
    ax2[1].plot(t, speed, 'k--', alpha=0.5, label='|v|')
    accmag = np.linalg.norm(acc, axis=1)
    ax2[2].plot(t, accmag, 'k--', alpha=0.5, label='|a|')
    for axk, lab in zip(ax2, ['pos [m]', 'vel [m/s]', 'acc [m/s^2]']):
        axk.set_ylabel(lab, fontsize=LABEL_FS)
        axk.tick_params(labelsize=TICK_FS)
        axk.grid(True)
        axk.legend(fontsize=LEGEND_FS, ncol=2)
    ax2[-1].set_xlabel('time [s]', fontsize=LABEL_FS)
    fig2.tight_layout()
    plt.savefig(_pic(f'{prefix}_box_drive.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}_box_drive.png')

    # Fig 3: per-pendulum body-frame components
    fig3, axes = plt.subplots(N_p * 3, 1, figsize=(13, 3 * N_p + 4),
                              sharex=True)
    if N_p * 3 == 1: axes = [axes]
    fig3.suptitle(f'{prefix}: pendulum motion', fontsize=TITLE_FS)
    for k, p in enumerate(pendulums):
        c = colors[k % len(colors)]
        rh = hist_r[:, k]
        axes[3*k].plot(t, rh[:, 0], c)
        axes[3*k].set_ylabel(f'{tags[k]} r_x', fontsize=LABEL_FS)
        axes[3*k].tick_params(labelsize=TICK_FS); axes[3*k].grid(True)
        axes[3*k].set_title(
            f'{tags[k]}: l={p["l"]:.3f} m, '
            f'w_n={p["omega_n"]:.2f} rad/s, axis={p["axis"]}',
            fontsize=LEGEND_FS)
        axes[3*k+1].plot(t, rh[:, 1], c)
        axes[3*k+1].set_ylabel(f'{tags[k]} r_y', fontsize=LABEL_FS)
        axes[3*k+1].tick_params(labelsize=TICK_FS); axes[3*k+1].grid(True)
        axes[3*k+2].plot(t, np.linalg.norm(rh[:, :2], axis=1), c,
                          label='|r_horiz|')
        axes[3*k+2].axhline(p['l'], color=c, ls='--', alpha=0.4)
        axes[3*k+2].set_ylabel(f'{tags[k]} |r_h|', fontsize=LABEL_FS)
        axes[3*k+2].tick_params(labelsize=TICK_FS); axes[3*k+2].grid(True)
        axes[3*k+2].legend(fontsize=LEGEND_FS)
    axes[-1].set_xlabel('time [s]', fontsize=LABEL_FS)
    fig3.tight_layout()
    plt.savefig(_pic(f'{prefix}_dynamics.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}_dynamics.png')

    # Fig 4: response vs box speed
    fig4, ax4 = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    fig4.suptitle(f'{prefix}: slosh response', fontsize=TITLE_FS)
    ax4[0].plot(t, speed, 'k', label='|v|')
    ax4[0].plot(t, accmag, 'r', label='|a|')
    ax4[0].set_ylabel('|v|, |a| [m/s, m/s^2]', fontsize=LABEL_FS)
    ax4[0].tick_params(labelsize=TICK_FS); ax4[0].grid(True)
    ax4[0].legend(fontsize=LEGEND_FS)
    for k, p in enumerate(pendulums):
        c = colors[k % len(colors)]
        r_horiz = np.linalg.norm(hist_r[:, k, :2], axis=1)
        ax4[1].plot(t, r_horiz, c, label=f'{tags[k]}')
    ax4[1].set_ylabel('|r_horiz| [m]', fontsize=LABEL_FS)
    ax4[1].set_xlabel('time [s]', fontsize=LABEL_FS)
    ax4[1].tick_params(labelsize=TICK_FS); ax4[1].grid(True)
    ax4[1].legend(fontsize=LEGEND_FS)
    fig4.tight_layout()
    plt.savefig(_pic(f'{prefix}_response.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}_response.png')

    # Fig 5: FFT
    fig5, ax5 = plt.subplots(N_p, 1, figsize=(13, 3 * N_p + 1), sharex=True)
    if N_p == 1: ax5 = [ax5]
    fig5.suptitle(f'{prefix}: slosh FFT', fontsize=TITLE_FS)
    for k, p in enumerate(pendulums):
        c = colors[k % len(colors)]
        col = 1 if p['axis'] == 'y' else 0
        sig = hist_r[:, k, col] - hist_r[:, k, col].mean()
        freqs = np.fft.rfftfreq(len(sig), d=dt)
        amp = np.abs(np.fft.rfft(sig)) * 2.0 / len(sig)
        ax5[k].plot(freqs, amp, c)
        f_n = p['omega_n'] / (2 * np.pi)
        ax5[k].axvline(f_n, color='k', ls='--', alpha=0.4,
                        label=f'{tags[k]}: f_n={f_n:.3f} Hz')
        ax5[k].set_xlim(0, max(3.0, 3.0 * f_n))
        ax5[k].set_ylabel(f'|R[f]| {tags[k]}', fontsize=LABEL_FS)
        ax5[k].tick_params(labelsize=TICK_FS); ax5[k].grid(True)
        ax5[k].legend(fontsize=LEGEND_FS)
    ax5[-1].set_xlabel('frequency [Hz]', fontsize=LABEL_FS)
    fig5.tight_layout()
    plt.savefig(_pic(f'{prefix}_fft.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}_fft.png')


def plot_case2_paper(ref_traj, pendulums, hist_r, hist_v, aux, dt, *,
                     baseline_r=None, baseline_v=None, style=RAL_STYLE,
                     output_dir="paper_revision/figures", show=False):
    """Create a compact RAL figure for the two-mode slosh case.

    ``hist_r`` and ``hist_v`` are the controlled response.  Supplying an
    uncontrolled or internal-state-unaware response through ``baseline_r``
    and ``baseline_v`` adds dashed comparison curves, which are strongly
    recommended for a suppression claim.
    """
    pos = np.asarray(ref_traj["pos"], dtype=float)
    acc = np.asarray(aux["acc"], dtype=float)
    hist_r = np.asarray(hist_r, dtype=float)
    hist_v = np.asarray(hist_v, dtype=float)
    n = min(len(pos), len(acc), len(hist_r), len(hist_v))
    if n < 2 or hist_r.ndim != 3 or hist_r.shape[2] != 3:
        raise ValueError("Slosh histories must have shape (N, n_modes, 3)")
    if hist_r.shape[1] != len(pendulums):
        raise ValueError("Pendulum metadata and history mode counts differ")
    time = np.arange(n) * float(dt)
    pos, acc, hist_r, hist_v = pos[:n], acc[:n], hist_r[:n], hist_v[:n]

    def modal_signals(r_values, v_values):
        horizontal = np.linalg.norm(r_values[:, :, :2], axis=2)
        tilt = np.rad2deg(np.arctan2(horizontal, -r_values[:, :, 2]))
        lengths_sq = np.sum(r_values * r_values, axis=2)
        radial_projection = (
            np.sum(r_values * v_values, axis=2)
            / np.maximum(lengths_sq, 1e-12)
        )[:, :, None] * r_values
        tangential_speed = np.linalg.norm(v_values - radial_projection, axis=2)
        return tilt, tangential_speed

    tilt, tangential_speed = modal_signals(hist_r, hist_v)
    baseline_tilt = baseline_speed = None
    if (baseline_r is None) != (baseline_v is None):
        raise ValueError("baseline_r and baseline_v must be supplied together")
    if baseline_r is not None:
        baseline_r = np.asarray(baseline_r, dtype=float)[:n]
        baseline_v = np.asarray(baseline_v, dtype=float)[:n]
        if baseline_r.shape != hist_r.shape or baseline_v.shape != hist_v.shape:
            raise ValueError("Baseline and controlled histories must match")
        baseline_tilt, baseline_speed = modal_signals(baseline_r, baseline_v)

    fig, axes = plt.subplots(
        2, 2, figsize=style.double_column_size, constrained_layout=True
    )
    axes = axes.ravel()

    axes[0].plot(pos[:, 0], pos[:, 1], color=style.colors[0],
                 linewidth=style.line_width, label="payload reference")
    axes[0].scatter(pos[0, 0], pos[0, 1], color=style.colors[2],
                    s=18, marker="o", label="initial")
    style.format_axis(axes[0], xlabel=r"$p_x$ [m]", ylabel=r"$p_y$ [m]",
                      legend=True)
    axes[0].set_aspect("equal", adjustable="datalim")

    axes[1].plot(time, np.linalg.norm(acc[:, :2], axis=1),
                 color=style.colors[5], linewidth=style.line_width,
                 label=r"$\|a_{o,xy}\|$")
    style.format_axis(axes[1], ylabel="Horizontal acceleration [m/s²]",
                      legend=True)

    for mode, pendulum in enumerate(pendulums):
        color = style.colors[mode]
        tag = f"mode {mode + 1}"
        axes[2].plot(time, tilt[:, mode], color=color,
                     linewidth=style.line_width,
                     linestyle=style.line_styles[mode], label=tag)
        axes[3].plot(time, tangential_speed[:, mode], color=color,
                     linewidth=style.line_width,
                     linestyle=style.line_styles[mode], label=tag)
        if baseline_tilt is not None:
            axes[2].plot(time, baseline_tilt[:, mode], color=color,
                         linewidth=style.reference_width, linestyle="--",
                         alpha=0.8, label=f"{tag} baseline")
            axes[3].plot(time, baseline_speed[:, mode], color=color,
                         linewidth=style.reference_width, linestyle="--",
                         alpha=0.8, label=f"{tag} baseline")
    style.format_axis(axes[2], xlabel="Time [s]", ylabel="Modal tilt [deg]",
                      legend=True, legend_kwargs={"ncol": 2})
    style.format_axis(axes[3], xlabel="Time [s]",
                      ylabel="Tangential modal speed [m/s]", legend=True,
                      legend_kwargs={"ncol": 2})
    style.label_panels(axes)

    if output_dir is not None:
        style.save(fig, os.path.join(output_dir, "case2_slosh_suppression"))
    if show:
        plt.show()
    return {"figure": fig, "tilt_deg": tilt,
            "tangential_speed": tangential_speed,
            "baseline_tilt_deg": baseline_tilt,
            "baseline_tangential_speed": baseline_speed}


## main
if __name__ == "__main__":
    print(f'N_SLOSH={N_SLOSH}, FILL={FILL_LEVEL}, geometry={TANK_GEOMETRY}, '
          f'aspect_y/x={TANK_ASPECT_Y_OVER_X}, zeta={DAMPING_ZETA}')

    pendulums, m0 = build_pendulum_set(
        N_SLOSH, FILL_LEVEL, box_half_width=0.5, m_fluid=1.0,
        tank_geometry=TANK_GEOMETRY, aspect_y_over_x=TANK_ASPECT_Y_OVER_X)
    print(f'Built {len(pendulums)} pendulums:')
    for p in pendulums:
        print(f'  {p["tag"]:<14s}  l={p["l"]:.4f} m  '
              f'w_n={p["omega_n"]:.3f} rad/s  '
              f'T={2*np.pi/p["omega_n"]:.3f} s  '
              f'm={p["m"]:.4f} kg  axis={p["axis"]}')
    print(f'  m_fixed = {m0:.4f} kg')

    # Drive the smooth figure-8 at a phase rate that ramps from omega_start
    # to omega_end so the box ACCELERATES along the path.
    # No high-frequency overlay - trajectory stays genuinely smooth.
    # R_loop matches the obstacle-course scale (figure-8 spans ~12 m in x).
    ref_traj = make_smooth_accelerating_trajectory(
        total_time=TOTAL_TIME_SIM, dt=dt_sim,
        R_loop=6.0,
        z_0=0.5, z_end=8.0,     # box climbs from z=0.5 m to z=8 m over the run
        omega_start=0.10, omega_end=0.40,
        super_omega=None, super_amp=0.0,
    )
    pos = ref_traj['pos']; vel = ref_traj['vel']; acc = ref_traj['acc']
    print(f'\nTrajectory: {len(pos)} steps at dt={dt_sim}s = {len(pos)*dt_sim:.1f}s')
    print(f'  speed:    start={np.linalg.norm(vel[0]):.2f}, '
          f'mid={np.linalg.norm(vel[len(vel)//2]):.2f}, '
          f'end={np.linalg.norm(vel[-1]):.2f} m/s')
    print(f'  |a| max:  {np.linalg.norm(acc,axis=1).max():.2f} m/s^2')

    hist_r, hist_v, aux = integrate_slosh(
        ref_traj, pendulums, dt_sim,
        damping_zeta=DAMPING_ZETA,
        perturb_frac=R_PERTURB_FRAC_2S if N_SLOSH > 1 else R_PERTURB_1S/PENDULUM_LENGTH)

    print('\nSlosh response summary:')
    for k, p in enumerate(pendulums):
        rh = np.linalg.norm(hist_r[:, k, :2], axis=1)
        # Late-time amplitude (last 25%)
        late = rh[3*len(rh)//4:]
        print(f'  {p["tag"]:<14s}  |r_h| max={rh.max():.4f}  '
              f'late mean={late.mean():.4f}  late std={late.std():.4f} m')

    prefix = f'slosh_smooth_N{N_SLOSH}'

    if SAVE_FIGURES:
        plot_all(ref_traj, pendulums, hist_r, hist_v, aux, dt_sim, prefix)
        plot_case2_paper(
            ref_traj, pendulums, hist_r, hist_v, aux, dt_sim,
            output_dir=os.path.join(_THIS_DIR, "paper_revision", "figures"),
        )
        print(f'\nDiagnostic PNGs saved to {PICTURES_DIR}/')
    else:
        print('\n[SAVE_FIGURES=False] Skipped diagnostic PNGs.')

    if SHOW_ANIMATION:
        try:
            from env_config import visualize_environment, setup_the_world
        except Exception as e:
            print(f'\n[SHOW_ANIMATION=True] but env_config import failed: {e}')
            print('Skipping the obstacle-course animation.')
        else:
            class _SysCfgStub:
                pass
            sysc = _SysCfgStub()
            sysc.env     = setup_the_world()
            sysc.n       = 4
            sysc.w, sysc.d, sysc.h = 0.5, 0.5, 0.5
            sysc.load_E  = [sysc.w, sysc.d, sysc.h]
            sysc.ri_B    = np.array([[ 0.5,  0.5, 0.0],
                                      [-0.5,  0.5, 0.0],
                                      [-0.5, -0.5, 0.0],
                                      [ 0.5, -0.5, 0.0]])
            sysc.l_i     = np.array([1.0, 1.0, 1.0, 1.0])
            sysc.dt      = dt_sim
            sysc.mm      = 1.0

            n_T = len(ref_traj['pos'])
            N_p = len(pendulums)
            n_drones = sysc.n
            quat_arr   = aux['quat']
            omega_arr  = aux['omega']
            qi_default = np.tile([0., 0., 1.] * n_drones, (n_T, 1))
            wi_default = np.zeros((n_T, 3 * n_drones))
            marble_pos_arr = hist_r.reshape(n_T, 3 * N_p)
            marble_vel_arr = hist_v.reshape(n_T, 3 * N_p)

            sim_results = np.concatenate([
                np.asarray(ref_traj['pos']),
                quat_arr,
                np.asarray(ref_traj['vel']),
                omega_arr,
                qi_default,
                wi_default,
                marble_pos_arr,
                marble_vel_arr,
            ], axis=1)
            sim_u = np.zeros((n_T, n_drones * 4))
            sim_data = {"sim_results": sim_results, "sim_u": sim_u}

            print(f'\n[SHOW_ANIMATION=True] Building obstacle-course view '
                  f'(state cols={sim_results.shape[1]}, {N_p} pendulums)...')

            ani1 = visualize_environment(sysc, sim_data=sim_data,
                                          ref_traj=ref_traj,
                                          point_down=False, plot_marble=True,
                                          if_plot_env=True)
            plt.savefig(_pic(f'{prefix}_snapshot_env.png'),
                        dpi=100, bbox_inches='tight')
            print(f'  Saved {prefix}_snapshot_env.png')

            ani2 = visualize_environment(sysc, sim_data=sim_data,
                                          ref_traj=ref_traj,
                                          point_down=False, plot_marble=True,
                                          if_plot_env=False)
            plt.savefig(_pic(f'{prefix}_snapshot.png'),
                        dpi=100, bbox_inches='tight')
            print(f'  Saved {prefix}_snapshot.png')

            try:
                plt.show()
            except Exception:
                pass
            plt.close('all')

    print('\nDone.')
