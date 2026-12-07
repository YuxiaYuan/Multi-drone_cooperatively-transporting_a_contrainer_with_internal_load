import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree

import sys as _sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in _sys.path:
    _sys.path.insert(0, _THIS_DIR)
from figure_setup import apply_thesis_style
apply_thesis_style()

a       = 0.5
H_tank  = 1.0
h_fill  = 0.5
rho_0   = 2.0
gravity = 9.81

N_x    = 30
N_y    = 15
dx     = 2*a / N_x
h_sph  = 1.3 * dx
m_part = rho_0 * dx**2

c_s        = 20.0
gamma_eos  = 7.0
B_eos      = c_s**2 * rho_0 / gamma_eos
P_bg       = 0.05 * B_eos
alpha_visc = 0.15
beta_visc  = 0.0

T_end    = 40.0
t_force  = 20.0
dt       = 4.0e-4
n_steps  = int(T_end / dt)
FPS_PLAYBACK = 20
save_every   = max(1, int((1.0 / FPS_PLAYBACK) / dt))

def _dodge_mode(n):
    k = 2*n - 1
    omega_n_sq = np.pi * k * (gravity / a) * np.tanh(np.pi * k * h_fill / a)
    omega_n = np.sqrt(omega_n_sq)
    l_n     = gravity / omega_n_sq
    H_n     = h_fill/2.0 - a/(k*np.pi) * np.tanh(k*np.pi*h_fill/(2.0*a))
    mass_fr = (8.0 * np.tanh(k * np.pi * h_fill / a)
               / (k**3 * np.pi**3 * (h_fill / a)))
    return omega_n, l_n, H_n, mass_fr

DODGE_MODES     = [_dodge_mode(1), _dodge_mode(2)]
MASS_FRAC_M1    = DODGE_MODES[0][3]
MASS_FRAC_M2    = DODGE_MODES[1][3]
MASS_FRAC_FIXED = 1.0 - MASS_FRAC_M1 - MASS_FRAC_M2

COL_M0 = '#3a5f80'
COL_M1 = '#c0392b'
COL_M2 = '#27ae60'

M_struct = 12.0
damp_box = 18.0
k_cable  = 40.0
pivot_y  = H_tank / 2.0

omega1_dodge = DODGE_MODES[0][0]
f_force      = omega1_dodge / (2 * np.pi)
A_force      = 0.035

r0_wall   = 0.6 * dx
k_wall    = 5.0e3
wall_visc = 5.0

_sigma2D = 10.0 / (7.0 * np.pi * h_sph**2)

def W_kernel(r):
    q = r / h_sph
    out = np.zeros_like(q)
    m1 = q < 1.0
    m2 = (q >= 1.0) & (q < 2.0)
    out[m1] = _sigma2D * (1.0 - 1.5*q[m1]**2 + 0.75*q[m1]**3)
    out[m2] = _sigma2D * 0.25 * (2.0 - q[m2])**3
    return out

def grad_W(dr_vec, r):
    q = r / h_sph
    factor = np.zeros_like(q)
    m1 = (q > 1e-8) & (q < 1.0)
    m2 = (q >= 1.0) & (q < 2.0)
    factor[m1] = _sigma2D / h_sph * (-3.0*q[m1] + 2.25*q[m1]**2)
    factor[m2] = _sigma2D / h_sph * (-0.75 * (2.0 - q[m2])**2)
    safe_r = np.where(r > 1e-8, r, 1.0)
    return (factor / safe_r)[:, None] * dr_vec

def init_particles():
    xs = np.linspace(-a + dx/2, a - dx/2, N_x)
    ys = np.linspace(dx/2, h_fill - dx/2, N_y)
    X, Y = np.meshgrid(xs, ys)
    pos = np.column_stack([X.ravel(), Y.ravel()])
    vel = np.zeros_like(pos)
    return pos, vel

def assign_mass_labels(pos_initial):
    N = len(pos_initial)
    order = np.argsort(pos_initial[:, 1])
    labels = np.zeros(N, dtype=int)
    n0 = int(round(MASS_FRAC_FIXED * N))
    n1 = int(round(MASS_FRAC_M1   * N))
    labels[order[:n0]] = 0
    labels[order[n0:n0 + n1]] = 1
    labels[order[n0 + n1:]] = 2
    return labels

def x_box(t):
    if t <= t_force:
        return A_force * np.sin(2 * np.pi * f_force * t)
    return A_force * np.sin(2 * np.pi * f_force * t_force)

def v_box(t):
    if t <= t_force:
        return 2*np.pi*f_force*A_force * np.cos(2*np.pi*f_force*t)
    return 0.0

def world_to_body(pos, xc, theta):
    rel = pos - np.array([xc, pivot_y])
    c, s = np.cos(theta), np.sin(theta)
    bx =  c*rel[:, 0] + s*rel[:, 1]
    by = -s*rel[:, 0] + c*rel[:, 1]
    return np.column_stack([bx, by])

def compute_density(pos, tree):
    N = len(pos)
    rho = np.full(N, rho_0)
    pairs = tree.query_ball_point(pos, r=2.0 * h_sph)
    for i, neigh in enumerate(pairs):
        if not neigh:
            continue
        dr = pos[i] - pos[neigh]
        r = np.linalg.norm(dr, axis=1)
        rho[i] = np.sum(m_part * W_kernel(r))
    return rho

def equation_of_state(rho):
    return B_eos * ((rho / rho_0)**gamma_eos - 1.0) + P_bg

def compute_forces(pos, vel, rho, P, tree, t, theta_box, slosh_idx):
    N = len(pos)
    acc = np.zeros_like(pos)
    acc[slosh_idx, 1] = -gravity

    pairs = tree.query_ball_point(pos, r=2.0 * h_sph)
    for i in slosh_idx:
        neigh_all = pairs[i]
        neigh = [j for j in neigh_all if j != i]
        if not neigh:
            continue
        dr = pos[i] - pos[neigh]
        r = np.linalg.norm(dr, axis=1)
        dv = vel[i] - vel[neigh]
        rho_j = rho[neigh]
        P_j   = P[neigh]
        gW = grad_W(dr, r)
        coeff_p = -m_part * (P[i] / rho[i]**2 + P_j / rho_j**2)
        f_pressure = (coeff_p[:, None] * gW).sum(axis=0)
        rij_dot_vij = np.sum(dr * dv, axis=1)
        mask = rij_dot_vij < 0
        Pi_ij = np.zeros_like(r)
        if np.any(mask):
            rho_bar = 0.5 * (rho[i] + rho_j[mask])
            mu_ij = h_sph * rij_dot_vij[mask] / (r[mask]**2 + 0.01*h_sph**2)
            Pi_ij[mask] = (-alpha_visc * c_s * mu_ij
                           + beta_visc * mu_ij**2) / rho_bar
        coeff_v = -m_part * Pi_ij
        f_visc = (coeff_v[:, None] * gW).sum(axis=0)
        acc[i] += f_pressure + f_visc

    xc = x_box(t)
    pos_b = world_to_body(pos, xc, theta_box)
    c_t = np.cos(theta_box); s_t = np.sin(theta_box)
    vx_b =  c_t*vel[:, 0] + s_t*vel[:, 1]
    vy_b = -s_t*vel[:, 0] + c_t*vel[:, 1]
    dist_L = pos_b[:, 0] + a
    dist_R = a - pos_b[:, 0]
    dist_B = pos_b[:, 1] + pivot_y
    dist_T = (H_tank - pivot_y) - pos_b[:, 1]
    fx_b = np.zeros(N); fy_b = np.zeros(N)
    for d, sign, axis, vcomp in [
            (dist_L, +1, 'x', vx_b),
            (dist_R, -1, 'x', vx_b),
            (dist_B, +1, 'y', vy_b),
            (dist_T, -1, 'y', vy_b)]:
        mask = (d > 0) & (d < r0_wall)
        if np.any(mask):
            f_LJ = k_wall * ((r0_wall/d[mask])**4 - (r0_wall/d[mask])**2)
            f_LJ = np.maximum(f_LJ, 0.0)
            v_in = -sign * vcomp[mask]
            f_damp = wall_visc * np.maximum(v_in, 0.0)
            f_tot = f_LJ + f_damp
            if axis == 'x':
                fx_b[mask] += sign * f_tot
            else:
                fy_b[mask] += sign * f_tot
    fx_w = c_t*fx_b - s_t*fy_b
    fy_w = s_t*fx_b + c_t*fy_b
    acc[slosh_idx, 0] += fx_w[slosh_idx]
    acc[slosh_idx, 1] += fy_w[slosh_idx]
    rel = pos - np.array([xc, pivot_y])
    box_torque = m_part * np.sum(
        rel[slosh_idx, 1] * fx_w[slosh_idx]
        - rel[slosh_idx, 0] * fy_w[slosh_idx])
    return acc, box_torque

def simulate():
    pos, vel = init_particles()
    N = len(pos)
    labels0  = assign_mass_labels(pos)
    is_rigid = labels0 == 0
    is_slosh = ~is_rigid
    n_rigid  = int(is_rigid.sum())
    n_slosh  = int(is_slosh.sum())
    pos_body_fixed = pos.copy()
    pos_body_fixed[:, 1] -= pivot_y
    m_0_mass = m_part * n_rigid
    I_m0 = m_part * np.sum(
        pos_body_fixed[is_rigid, 0]**2 + pos_body_fixed[is_rigid, 1]**2)
    I_struct = M_struct * (4*a*a + H_tank*H_tank) / 12.0
    I_box = I_struct + I_m0
    slosh_idx = np.where(is_slosh)[0].tolist()

    print(f"SPH simulation: N = {N} particles")
    print(f"  m_0 (rigid w/ box):  n={n_rigid}, mass={m_0_mass:.1f} kg, "
          f"I_m0={I_m0:.3f} kg.m^2")
    print(f"  m_1+m_2 (SPH slosh): n={n_slosh}, mass={m_part*n_slosh:.1f} kg")
    print(f"  dt={dt:.2e} s, T_end={T_end} s, n_steps={n_steps}")
    print(f"  Dodge mode-1:  f_1={f_force:.3f} Hz, omega_1={omega1_dodge:.3f} "
          f"rad/s, l_1={DODGE_MODES[0][1]:.3f} m, H_1={DODGE_MODES[0][2]:.3f} m")
    print(f"  Forcing:  A={A_force} m, t_force={t_force} s, resonant at f_1")
    print(f"  Box:      M_struct={M_struct} kg, I_total={I_box:.3f} kg.m^2, "
          f"damp={damp_box} N.m.s/rad, k_cable={k_cable} N.m/rad")

    snapshots, height_L, height_R, height_t = [], [], [], []
    box_pos, box_theta = [], []
    theta_box = 0.0
    omega_box = 0.0

    tree = cKDTree(pos)
    rho  = compute_density(pos, tree)
    P    = equation_of_state(rho)
    acc, box_torque = compute_forces(pos, vel, rho, P, tree, 0.0, theta_box,
                                      slosh_idx)
    snapshots.append((0.0, pos.copy(), theta_box, x_box(0.0)))

    next_print = 1.0
    theta_clamp = np.pi * 35.0 / 180.0

    for step in range(n_steps):
        t = step * dt

        vel[is_slosh] += 0.5 * dt * acc[is_slosh]
        pos[is_slosh] += dt * vel[is_slosh]

        if t > t_force:
            alpha_box = (box_torque
                          - k_cable  * theta_box
                          - damp_box * omega_box) / I_box
            omega_box += alpha_box * dt
            theta_box += omega_box * dt
            if abs(theta_box) >= theta_clamp:
                theta_box = float(np.clip(theta_box,
                                          -theta_clamp, theta_clamp))
                omega_box = 0.0

        xc_new = x_box(t + dt)
        c_t = np.cos(theta_box); s_t = np.sin(theta_box)
        bx = pos_body_fixed[is_rigid, 0]
        by = pos_body_fixed[is_rigid, 1]
        wx = c_t*bx - s_t*by + xc_new
        wy = s_t*bx + c_t*by + pivot_y
        pos[is_rigid, 0] = wx
        pos[is_rigid, 1] = wy
        v_tr = v_box(t + dt)
        rel_x = wx - xc_new
        rel_y = wy - pivot_y
        vel[is_rigid, 0] = v_tr - omega_box * rel_y
        vel[is_rigid, 1] =        omega_box * rel_x

        tree = cKDTree(pos)
        rho  = compute_density(pos, tree)
        P    = equation_of_state(rho)
        acc, box_torque = compute_forces(pos, vel, rho, P, tree, t+dt,
                                          theta_box, slosh_idx)
        vel[is_slosh] += 0.5 * dt * acc[is_slosh]

        if (step + 1) % save_every == 0:
            snapshots.append(((step + 1)*dt, pos.copy(),
                              theta_box, x_box(t + dt)))

        pos_b = world_to_body(pos, x_box(t), theta_box)
        left_band  = is_slosh & (pos_b[:, 0] < -0.7*a) & (pos_b[:, 0] > -a)
        right_band = is_slosh & (pos_b[:, 0] >  0.7*a) & (pos_b[:, 0] <  a)
        height_L.append(pos_b[left_band, 1].max() + pivot_y
                        if left_band.any() else np.nan)
        height_R.append(pos_b[right_band, 1].max() + pivot_y
                        if right_band.any() else np.nan)
        height_t.append(t + dt)
        box_pos.append(x_box(t))
        box_theta.append(theta_box)

        if t >= next_print:
            v_max_a = np.linalg.norm(vel[is_slosh], axis=1).max()
            print(f"  t={t:5.2f}s  rho_max={rho.max():6.1f}  "
                  f"v_max(slosh)={v_max_a:5.2f} m/s  "
                  f"theta_box={np.degrees(theta_box):+6.2f}deg  "
                  f"omega_box={np.degrees(omega_box):+6.2f}deg/s")
            next_print += 1.0

    return (snapshots, np.array(height_t), np.array(height_L),
            np.array(height_R), np.array(box_pos), np.array(box_theta))

def estimate_mode_amplitudes(pos, xc, theta_box, is_slosh):
    pos_b = world_to_body(pos, xc, theta_box)
    h_baseline = h_fill - pivot_y
    band_L = is_slosh & (pos_b[:, 0] > -a)     & (pos_b[:, 0] < -0.6*a)
    band_R = is_slosh & (pos_b[:, 0] >  0.6*a) & (pos_b[:, 0] <  a)
    band_C = is_slosh & (pos_b[:, 0] > -0.15*a) & (pos_b[:, 0] < 0.15*a)
    h_L = pos_b[band_L, 1].max() if band_L.any() else h_baseline
    h_R = pos_b[band_R, 1].max() if band_R.any() else h_baseline
    h_C = pos_b[band_C, 1].max() if band_C.any() else h_baseline
    xi_1 = 0.5 * (h_R - h_L)
    xi_2 = h_C - 0.5*(h_L + h_R)
    return xi_1, xi_2

def draw_container(ax, theta=0.0, xc=0.0):
    corners = np.array([
        [-a, -pivot_y], [a, -pivot_y], [a, H_tank - pivot_y],
        [-a, H_tank - pivot_y], [-a, -pivot_y]])
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    world = corners @ R.T + np.array([xc, pivot_y])
    ax.plot(world[:, 0], world[:, 1], color='black', lw=2, zorder=1)

def plot_snapshot(ax, t, pos, title=None, particle_size=18,
                   theta=0.0, xc=None):
    if xc is None:
        xc = x_box(t)
    draw_container(ax, theta=theta, xc=xc)
    ax.scatter(pos[:, 0], pos[:, 1], s=particle_size, c='#2471a3',
               alpha=0.9, edgecolors='none', zorder=2)
    ax.set_xlim(-a - 0.25, a + 0.25)
    ax.set_ylim(-0.15, H_tank + 0.05)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]', fontsize=14)
    ax.set_ylabel('y [m]', fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=14)

def plot_colored_snapshot(ax, t, pos, labels, title=None, particle_size=22,
                           show_pendulum=True, theta=0.0, xc=None):
    if xc is None:
        xc = x_box(t)
    draw_container(ax, theta=theta, xc=xc)
    pct = [MASS_FRAC_FIXED*100, MASS_FRAC_M1*100, MASS_FRAC_M2*100]
    for lbl, col, name in [
            (0, COL_M0, f'm_0 (rigid, {pct[0]:.1f}%)'),
            (1, COL_M1, f'm_1 (mode 1, {pct[1]:.1f}%)'),
            (2, COL_M2, f'm_2 (mode 2, {pct[2]:.2f}%)')]:
        mask = labels == lbl
        if mask.any():
            ax.scatter(pos[mask, 0], pos[mask, 1], s=particle_size, c=col,
                       alpha=0.92, edgecolors='none', zorder=2, label=name)
    if show_pendulum:
        is_slosh_m = labels != 0
        xi_1, xi_2 = estimate_mode_amplitudes(pos, xc, theta, is_slosh_m)
        _, l_1, H_1, _ = DODGE_MODES[0]
        _, l_2, H_2, _ = DODGE_MODES[1]
        theta_p1 = np.clip(xi_1/l_1, -np.pi/3, np.pi/3) if abs(l_1) > 1e-6 else 0.0
        theta_p2 = np.clip(xi_2/l_2, -np.pi/3, np.pi/3) if abs(l_2) > 1e-6 else 0.0
        p1b = np.array([0.0, H_1 - pivot_y])
        p2b = np.array([0.0, H_2 - pivot_y])
        m1b = p1b + np.array([ l_1*np.sin(theta_p1), -l_1*np.cos(theta_p1)])
        m2b = p2b + np.array([ l_2*np.sin(theta_p2), -l_2*np.cos(theta_p2)])
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        ctr = np.array([xc, pivot_y])
        def _b2w(p): return ctr + R @ p
        p1w, p2w = _b2w(p1b), _b2w(p2b)
        m1w, m2w = _b2w(m1b), _b2w(m2b)
        ax.plot([p1w[0], m1w[0]], [p1w[1], m1w[1]],
                color=COL_M1, lw=2.2, alpha=0.9, zorder=4)
        ax.plot([p2w[0], m2w[0]], [p2w[1], m2w[1]],
                color=COL_M2, lw=2.2, alpha=0.9, zorder=4)
        ax.plot(p1w[0], p1w[1], marker='v', ms=10, color=COL_M1,
                markeredgecolor='black', zorder=5)
        ax.plot(p2w[0], p2w[1], marker='v', ms=10, color=COL_M2,
                markeredgecolor='black', zorder=5)
        ax.plot(m1w[0], m1w[1], marker='o', ms=18, color=COL_M1,
                markeredgecolor='black', mew=1.2, zorder=5,
                label='m_1 pendulum')
        ax.plot(m2w[0], m2w[1], marker='o', ms=10, color=COL_M2,
                markeredgecolor='black', mew=1.2, zorder=5,
                label='m_2 pendulum')
    ax.set_xlim(-a - 0.25, a + 0.25)
    ax.set_ylim(-0.15, H_tank + 0.05)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]', fontsize=14)
    ax.set_ylabel('y [m]', fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title, fontsize=14)
    if show_pendulum:
        ax.legend(loc='upper right', fontsize=10, framealpha=0.92, ncol=1)

def _make_regime_gif(snapshots, labels, window, outpath, title_prefix):
    t_lo, t_hi = window
    frames = [s for s in snapshots if t_lo <= s[0] <= t_hi]
    if len(frames) < 2:
        print(f"  [skip {outpath}: only {len(frames)} frames]")
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    def update(idx):
        ax.clear()
        ti, pi, theta_i, xc_i = frames[idx]
        ttl = (f"{title_prefix}\nt = {ti:.2f} s, "
               f"tilt = {np.degrees(theta_i):+.1f} deg")
        plot_colored_snapshot(ax, ti, pi, labels, title=ttl,
                               particle_size=22, show_pendulum=True,
                               theta=theta_i, xc=xc_i)
        return []
    interval_ms = int(1000.0 / FPS_PLAYBACK)
    ani = FuncAnimation(fig, update, frames=len(frames), blit=False,
                        interval=interval_ms)
    ani.save(outpath, writer=PillowWriter(fps=FPS_PLAYBACK))
    plt.close(fig)
    print(f"Saved  -> {outpath}  ({len(frames)} frames)")

def save_all_figures(snapshots, height_t, height_L, height_R, box_pos,
                      box_theta, outdir):
    os.makedirs(outdir, exist_ok=True)
    _pic = lambda n: os.path.join(outdir, n)
    def _unpack(s):
        return (s[0], s[1],
                (s[2] if len(s) > 2 else 0.0),
                (s[3] if len(s) > 3 else None))

    t0, pos0, theta0, xc0 = _unpack(snapshots[0])
    labels = assign_mass_labels(pos0)

    fig, ax = plt.subplots(figsize=(8, 7))
    plot_snapshot(ax, t0, pos0, title=f"Initial state, t = {t0:.2f} s",
                  theta=theta0, xc=xc0)
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_initial.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_initial.png')}")

    fig, ax = plt.subplots(figsize=(8, 7))
    plot_colored_snapshot(ax, t0, pos0, labels,
                           title=f"Initial state with mechanical analogy, "
                                 f"t = {t0:.2f} s",
                           show_pendulum=True, theta=theta0, xc=xc0)
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_initial_modes.png"), dpi=150,
                bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_initial_modes.png')}")

    diffs = [abs(np.nanmax(s[1][:, 1]) - np.nanmin(s[1][:, 1]))
             for s in snapshots]
    pk_idx = int(np.argmax(diffs[1:])) + 1
    t_pk, pos_pk, theta_pk, xc_pk = _unpack(snapshots[pk_idx])

    fig, ax = plt.subplots(figsize=(8, 7))
    plot_snapshot(ax, t_pk, pos_pk, title=f"Peak slosh, t = {t_pk:.2f} s",
                  theta=theta_pk, xc=xc_pk)
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_peak.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_peak.png')}")

    fig, ax = plt.subplots(figsize=(8, 7))
    plot_colored_snapshot(ax, t_pk, pos_pk, labels,
                           title=f"Peak slosh with mechanical analogy, "
                                 f"t = {t_pk:.2f} s",
                           show_pendulum=True, theta=theta_pk, xc=xc_pk)
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_peak_modes.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_peak_modes.png')}")

    pick_t = [0.5, t_force * 0.5, t_force + 3.0, T_end - 1.0]
    fig, axes = plt.subplots(1, 4, figsize=(26, 7))
    for ax, t_target in zip(axes, pick_t):
        i = int(np.argmin([abs(s[0] - t_target) for s in snapshots]))
        ti, pi, theta_i, xc_i = _unpack(snapshots[i])
        plot_snapshot(ax, ti, pi, title=f"t = {ti:.2f} s",
                      particle_size=18, theta=theta_i, xc=xc_i)
    fig.suptitle("SPH slosh simulation - selected time snapshots",
                 fontsize=18, y=1.02)
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_snapshots.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_snapshots.png')}")

    fig, axes = plt.subplots(1, 4, figsize=(26, 7))
    for ax, t_target in zip(axes, pick_t):
        i = int(np.argmin([abs(s[0] - t_target) for s in snapshots]))
        ti, pi, theta_i, xc_i = _unpack(snapshots[i])
        plot_colored_snapshot(ax, ti, pi, labels, title=f"t = {ti:.2f} s",
                               particle_size=18, show_pendulum=True,
                               theta=theta_i, xc=xc_i)
    fig.suptitle("SPH slosh + mechanical analogy - selected time snapshots",
                 fontsize=18, y=1.02)
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_snapshots_modes.png"), dpi=150,
                bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_snapshots_modes.png')}")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(height_t, height_L, color='#2471a3', lw=1.6, label='left wall')
    ax.plot(height_t, height_R, color='#c0392b', lw=1.6, label='right wall')
    ax.axvline(t_force, color='gray', ls='--', alpha=0.7, lw=1.5,
               label=f'forcing ends (t = {t_force} s)')
    ax.axhline(h_fill, color='k', ls=':', alpha=0.5, lw=1.3,
               label=f'rest level h = {h_fill} m')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('free-surface height [m]')
    ax.set_title("Free-surface height at left and right walls (body frame)")
    ax.grid(True, alpha=0.4)
    ax.legend(loc='best')
    fig.tight_layout()
    fig.savefig(_pic("fluid_sim_height.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved  -> {_pic('fluid_sim_height.png')}")

    mask = (height_t > t_force) & ~np.isnan(height_L) & ~np.isnan(height_R)
    if mask.sum() > 64:
        sig = (height_L[mask] - height_R[mask])
        sig = sig - np.nanmean(sig)
        N_fft = len(sig)
        dt_sig = height_t[mask][1] - height_t[mask][0]
        freqs = np.fft.rfftfreq(N_fft, d=dt_sig)
        spec = np.abs(np.fft.rfft(sig * np.hanning(N_fft)))
        f2 = DODGE_MODES[1][0] / (2*np.pi)
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(freqs, spec, color='#2471a3', lw=1.8)
        ax.axvline(f_force, color='#c0392b', ls='--', lw=2.0,
                   label=f'Dodge mode-1: f1 = {f_force:.3f} Hz')
        ax.axvline(f2, color='#27ae60', ls='--', lw=2.0,
                   label=f'Dodge mode-2: f2 = {f2:.3f} Hz')
        ax.set_xlim(0, 5)
        ax.set_xlabel('frequency [Hz]')
        ax.set_ylabel('|F(h_L - h_R)|')
        ax.set_title("Free-surface oscillation spectrum (ring-down)")
        ax.grid(True, alpha=0.4)
        ax.legend(loc='best')
        fig.tight_layout()
        fig.savefig(_pic("fluid_sim_fft.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved  -> {_pic('fluid_sim_fft.png')}")

    if box_theta is not None and len(box_theta) == len(height_t):
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(height_t, np.degrees(box_theta), color='#8e44ad', lw=2.0,
                label='box tilt theta_box(t)')
        ax.axvline(t_force, color='gray', ls='--', alpha=0.7, lw=1.5,
                   label=f'forcing ends, box released (t = {t_force} s)')
        ax.axhline(0, color='k', ls=':', alpha=0.4, lw=1.2)
        ax.set_xlabel('time [s]')
        ax.set_ylabel('theta_box [deg]')
        ax.set_title("Container tilt angle driven by inertial slosh torque")
        ax.grid(True, alpha=0.4)
        ax.legend(loc='best')
        fig.tight_layout()
        fig.savefig(_pic("fluid_sim_box_tilt.png"), dpi=150,
                    bbox_inches='tight')
        plt.close(fig)
        print(f"Saved  -> {_pic('fluid_sim_box_tilt.png')}")

    regimes = [
        ('natural',  (0.0, min(5.0, T_end)),
                     "Natural slosh build-up (resonant forcing)"),
        ('forced',   (max(0.0, t_force - 5.0), min(t_force, T_end)),
                     "Forced resonant slosh (peak excitation)"),
        ('inertial', (min(t_force, T_end - 0.1), T_end),
                     "Post-release: box tilts under slosh torque"),
    ]
    print(f"\nBuilding 3 regime GIFs at {FPS_PLAYBACK} fps (real-time)...")
    for name, window, title in regimes:
        _make_regime_gif(snapshots, labels, window,
                          outpath=_pic(f"fluid_sim_anim_{name}.gif"),
                          title_prefix=title)

if __name__ == "__main__":
    (snapshots, height_t, height_L, height_R, box_pos,
     box_theta) = simulate()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "pictures")
    save_all_figures(snapshots, height_t, height_L, height_R, box_pos,
                     box_theta, out_dir)
    print("Done.")
