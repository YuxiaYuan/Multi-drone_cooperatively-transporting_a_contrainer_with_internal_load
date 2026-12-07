import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg') if os.environ.get('DISPLAY', '') == '' else None
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rsci

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from figure_setup import apply_thesis_style
from params_slosh import (
    N_SLOSH, FILL_LEVEL, TANK_GEOMETRY, TANK_ASPECT_Y_OVER_X,
    DAMPING_ZETA, R_PERTURB_FRAC_2S,
    TOTAL_TIME_SIM, T_HORIZON, N_NODES,
    SHOW_ANIMATION, SAVE_FIGURES, MAKE_FORCE_FILE,
    LYAP_KP, LYAP_KD, LYAP_KQ, LYAP_KW,
    LYAP_KS_TRANS, LYAP_KS_ROT,
    LYAP_MBOX, LYAP_JBOX_DIAG,
    CLOSEDLOOP_PREFIX, CLOSEDLOOP_TITLES,
    FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_LABEL_Y, FONT_SIZE_TICK, FONT_SIZE_LEGEND, FONT_SIZE_SUBTITLE,
)
apply_thesis_style(font_size_title=FONT_SIZE_TITLE, font_size_label=FONT_SIZE_LABEL,
                   font_size_label_y=FONT_SIZE_LABEL_Y, font_size_tick=FONT_SIZE_TICK,
                   font_size_legend=FONT_SIZE_LEGEND, font_size_subtitle=FONT_SIZE_SUBTITLE)
from slosh_smooth_3D import (
    make_smooth_accelerating_trajectory,
    compute_slosh_parameters,
    build_pendulum_set,
    integrate_slosh as integrate_slosh_openloop,
    _axis_project,
)

PICTURES_DIR = os.path.join(_THIS_DIR, "figures")
os.makedirs(PICTURES_DIR, exist_ok=True)
_pic = lambda name: os.path.join(PICTURES_DIR, name)

g_world = np.array([0., 0., -9.81])
dt_sim = T_HORIZON / N_NODES
N_SUBSTEPS = 5


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q):
    n = np.linalg.norm(q)
    return q / n if n > 0 else np.array([1., 0., 0., 0.])


def quat_to_rotmat(q):
    return Rsci.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def quat_integrate(q, omega_body, dt):
    wq = np.array([0., omega_body[0], omega_body[1], omega_body[2]])
    qdot = 0.5 * quat_mul(q, wq)
    return quat_normalize(q + qdot * dt)


def tilt_angle_deg(q):
    R = quat_to_rotmat(q)
    cz = np.clip(R[2, 2], -1.0, 1.0)
    return np.degrees(np.arccos(cz))


def _facing_quat_series(v_xy, eps=0.02):
    n = v_xy.shape[0]
    speed = np.linalg.norm(v_xy[:, :2], axis=1)
    psi = np.where(speed > eps, np.arctan2(v_xy[:, 1], v_xy[:, 0]), 0.0)
    half = 0.5 * psi
    return np.column_stack([np.cos(half), np.zeros(n), np.zeros(n), np.sin(half)])


def compute_pivot_heights(pendulums, fill_level, box_half_width=0.5,
                          tank_geometry='rectangular'):
    a_full = 2.0 * box_half_width
    tank_height = a_full if tank_geometry == 'rectangular' else 2.0 * a_full
    h_L = float(np.clip(fill_level, 0.05, 0.95)) * tank_height
    z_com = 0.5 * h_L
    h_list = []
    for k, p in enumerate(pendulums):
        n = p.get('mode', k + 1)
        kk = 2 * n - 1
        H_n = 0.5 * h_L - (a_full / (kk * np.pi)) * np.tanh(
            kk * np.pi * h_L / (2.0 * a_full))
        h_list.append(H_n - z_com)
    return h_list


class LyapunovSloshController:

    def __init__(self, pendulums, m_box, m_fixed, J_box,
                 Kp=LYAP_KP, Kd=LYAP_KD, Kq=LYAP_KQ, Kw=LYAP_KW,
                 Ks_trans=LYAP_KS_TRANS, Ks_rot=LYAP_KS_ROT,
                 Kslosh=None):
        self.pendulums = pendulums
        self.N_p = len(pendulums)
        self.m_box = m_box
        self.m_fixed = m_fixed
        self.J_box = np.asarray(J_box)
        if self.J_box.shape == (3,):
            self.J_box = np.diag(self.J_box)
        self.m_slosh = sum(p['m'] for p in pendulums)
        self.m_total = m_box + m_fixed + self.m_slosh
        self.Kp, self.Kd = Kp, Kd
        self.Kq, self.Kw = Kq, Kw
        if Kslosh is not None:
            Ks_trans = Kslosh
        self.Ks_trans = Ks_trans
        self.Ks_rot = Ks_rot
        self.Kslosh = Ks_trans

    def compute_control(self, p_o, v_o, q_o, w_o, r_list, v_list,
                        p_des, v_des, a_des,
                        q_des=None, w_des=None):
        if q_des is None: q_des = np.array([1., 0., 0., 0.])
        if w_des is None: w_des = np.zeros(3)

        R_o = quat_to_rotmat(q_o)

        e_p = p_des - p_o
        e_v = v_des - v_o
        a_cmd = a_des + self.Kp * e_p + self.Kd * e_v

        slosh_vh_body = np.zeros(3)
        for k, p_k in enumerate(self.pendulums):
            v_k = v_list[k]
            slosh_vh_body += p_k['m'] * np.array([v_k[0], v_k[1], 0.0])
        F_damp = self.Ks_trans * (R_o @ slosh_vh_body)

        F_world = (self.m_total * a_cmd
                   - self.m_total * g_world
                   + F_damp)

        q_err = quat_mul(quat_inv(q_des), q_o)
        if q_err[0] < 0:
            q_err = -q_err
        e_q = -q_err[1:]
        e_w = w_des - w_o
        M_pd = (self.J_box @ (self.Kq * e_q + self.Kw * e_w)
                + np.cross(w_o, self.J_box @ w_o))

        M_damp = np.zeros(3)
        for k, p_k in enumerate(self.pendulums):
            v_k = v_list[k]
            h_k = p_k.get('h', 0.0)
            M_damp += self.Ks_rot * p_k['m'] * h_k * np.array(
                [-v_k[1], v_k[0], 0.0])
        M_body = M_pd + M_damp

        return F_world, M_body, F_damp, M_damp

    def lyapunov(self, p_o, v_o, q_o, w_o, r_list, v_list,
                 p_des, v_des, q_des=None, w_des=None):
        if q_des is None: q_des = np.array([1., 0., 0., 0.])
        if w_des is None: w_des = np.zeros(3)
        e_p = p_des - p_o
        e_v = v_des - v_o
        q_err = quat_mul(quat_inv(q_des), q_o)
        if q_err[0] < 0: q_err = -q_err
        e_q_vec = q_err[1:]
        e_w = w_des - w_o
        V = 0.5 * (self.Kp * (e_p @ e_p) + self.Kd * (e_v @ e_v)
                   + self.Kq * (e_q_vec @ e_q_vec) + self.Kw * (e_w @ e_w))
        for k, p_k in enumerate(self.pendulums):
            m_k = p_k['m']; wn = p_k['omega_n']; l_k = p_k['l']
            r_eq = np.array([0., 0., -l_k])
            dr = r_list[k] - r_eq
            V += 0.5 * m_k * (v_list[k] @ v_list[k])
            V += 0.5 * m_k * wn**2 * (dr @ dr)
        return V


def _coupled_accel(p_o, v_o, q_o, w_o, r_list, v_list, F_world, M_body,
                   pendulums, m_b, J_box):
    R_o = quat_to_rotmat(q_o)
    A = np.zeros((6, 6))
    rhs = np.zeros(6)
    A[0:3, 0:3] = m_b * np.eye(3)
    A[3:6, 3:6] = J_box.copy()
    rhs[0:3] = F_world + m_b * g_world
    rhs[3:6] = M_body - np.cross(w_o, J_box @ w_o)

    lam0_list, w_list, c_list, b_list = [], [], [], []
    for k, pk in enumerate(pendulums):
        r_k = r_list[k]; u_k = v_list[k]
        l_k = pk['l']; m_k = pk['m']; h_k = pk.get('h', 0.0)
        d_k = np.array([0.0, 0.0, h_k])
        rho_k = d_k + r_k
        w_k = R_o @ r_k
        c_k = np.cross(d_k, r_k)
        b_k = (R_o.T @ g_world
               - np.cross(w_o, np.cross(w_o, rho_k))
               - 2.0 * np.cross(w_o, u_k))
        lam0_m = -(r_k @ b_k + u_k @ u_k) / l_k**2
        lam0_list.append(lam0_m); w_list.append(w_k)
        c_list.append(c_k); b_list.append(b_k)
        s = m_k / l_k**2
        A[0:3, 0:3] += s * np.outer(w_k, w_k)
        A[0:3, 3:6] += s * np.outer(w_k, c_k)
        A[3:6, 0:3] += -s * np.outer(c_k, w_k)
        A[3:6, 3:6] += -s * np.outer(c_k, c_k)
        rhs[0:3] += -m_k * lam0_m * w_k
        rhs[3:6] += m_k * lam0_m * c_k

    sol = np.linalg.solve(A, rhs)
    a_o = sol[0:3]; alpha = sol[3:6]
    lam_m_list = []
    for k in range(len(pendulums)):
        l_k = pendulums[k]['l']
        lam_m = lam0_list[k] + (w_list[k] @ a_o + c_list[k] @ alpha) / l_k**2
        lam_m_list.append(lam_m)
    return a_o, alpha, lam_m_list


def _plant_deriv(state, F_world, M_body, pendulums, m_b, J_box, damping_zeta):
    N_p = len(pendulums)
    p_o = state[0:3]; v_o = state[3:6]; q_o = state[6:10]; w_o = state[10:13]
    r_list = [state[13 + 6*k: 16 + 6*k] for k in range(N_p)]
    v_list = [state[16 + 6*k: 19 + 6*k] for k in range(N_p)]

    a_o, alpha, lam_m_list = _coupled_accel(
        p_o, v_o, q_o, w_o, r_list, v_list, F_world, M_body,
        pendulums, m_b, J_box)
    R_o = quat_to_rotmat(q_o)

    ds = np.zeros_like(state)
    ds[0:3] = v_o
    ds[3:6] = a_o
    ds[6:10] = 0.5 * quat_mul(q_o, np.array([0., w_o[0], w_o[1], w_o[2]]))
    ds[10:13] = alpha
    for k, pk in enumerate(pendulums):
        r_k = r_list[k]; u_k = v_list[k]
        l_k = pk['l']; wn = pk['omega_n']; h_k = pk.get('h', 0.0)
        d_k = np.array([0.0, 0.0, h_k]); rho_k = d_k + r_k
        a_eff = (R_o.T @ g_world
                 - np.cross(alpha, rho_k)
                 - np.cross(w_o, np.cross(w_o, rho_k))
                 - 2.0 * np.cross(w_o, u_k)
                 - R_o.T @ a_o)
        v_tang = u_k - (r_k @ u_k / l_k**2) * r_k
        a_damp = -2.0 * damping_zeta * wn * v_tang
        rddot = a_eff + lam_m_list[k] * r_k + a_damp
        ds[13 + 6*k: 16 + 6*k] = u_k
        ds[16 + 6*k: 19 + 6*k] = rddot
    return ds


def _project_state(state, pendulums):
    state[6:10] = quat_normalize(state[6:10])
    for k, pk in enumerate(pendulums):
        r_k = state[13 + 6*k: 16 + 6*k]
        u_k = state[16 + 6*k: 19 + 6*k]
        r_k, u_k = _axis_project(r_k, u_k, pk['axis'], pk['l'])
        state[13 + 6*k: 16 + 6*k] = r_k
        state[16 + 6*k: 19 + 6*k] = u_k
    return state


def run_closed_loop(controller, ref_traj, pendulums, dt,
                    damping_zeta=DAMPING_ZETA,
                    perturb_frac=R_PERTURB_FRAC_2S,
                    n_substeps=N_SUBSTEPS):
    pos_ref = np.asarray(ref_traj['pos'])
    vel_ref = np.asarray(ref_traj['vel'])
    acc_ref = np.asarray(ref_traj['acc'])
    n_T = len(pos_ref)
    N_p = len(pendulums)
    m_b = controller.m_box + controller.m_fixed
    J_box = controller.J_box

    p_o = pos_ref[0].copy()
    v_o = vel_ref[0].copy()
    q_o = np.array([1., 0., 0., 0.])
    w_o = np.zeros(3)

    r_list, v_list = [], []
    for k, p in enumerate(pendulums):
        l_k = p['l']
        rp = l_k * perturb_frac
        sign = 1.0 if k % 2 == 0 else -1.0
        if p['axis'] == 'xy':
            rx = sign * rp * np.cos(np.pi / 6)
            ry = rp * np.sin(np.pi / 6)
        elif p['axis'] == 'x':
            rx, ry = sign * rp, 0.0
        else:
            rx, ry = 0.0, sign * rp
        rz = -np.sqrt(max(l_k**2 - rx**2 - ry**2, 1e-10))
        r_list.append(np.array([rx, ry, rz]))
        v_list.append(np.zeros(3))

    state = np.zeros(13 + 6 * N_p)
    state[0:3] = p_o; state[3:6] = v_o; state[6:10] = q_o; state[10:13] = w_o
    for k in range(N_p):
        state[13 + 6*k: 16 + 6*k] = r_list[k]
        state[16 + 6*k: 19 + 6*k] = v_list[k]

    hist_p = np.zeros((n_T, 3)); hist_v = np.zeros((n_T, 3))
    hist_q = np.zeros((n_T, 4)); hist_w = np.zeros((n_T, 3))
    hist_r = np.zeros((n_T, N_p, 3)); hist_rv = np.zeros((n_T, N_p, 3))
    hist_F = np.zeros((n_T, 3)); hist_M = np.zeros((n_T, 3))
    hist_a = np.zeros((n_T, 3)); hist_alpha = np.zeros((n_T, 3))
    hist_V = np.zeros(n_T); hist_Fslosh = np.zeros((n_T, 3))
    hist_Mslosh = np.zeros((n_T, 3)); hist_tilt = np.zeros(n_T)

    print(f"Lyapunov closed-loop simulation ({N_p} pendulums, dt={dt}s, "
          f"{n_substeps} substeps, {n_T} steps)")
    print(f"  gains: Kp={controller.Kp}, Kd={controller.Kd}, "
          f"Kq={controller.Kq}, Kw={controller.Kw}, "
          f"Ks_trans={controller.Ks_trans}, Ks_rot={controller.Ks_rot}")
    print(f"  m_total={controller.m_total:.3f} kg "
          f"(m_box={controller.m_box}, m_fixed={controller.m_fixed:.3f}, "
          f"m_slosh={controller.m_slosh:.3f})")
    print(f"  pivot heights h_k = "
          f"{[round(p.get('h', 0.0), 4) for p in pendulums]} m")

    dts = dt / n_substeps
    for t in range(n_T):
        p_o = state[0:3]; v_o = state[3:6]; q_o = state[6:10]; w_o = state[10:13]
        r_list = [state[13 + 6*k: 16 + 6*k] for k in range(N_p)]
        v_list = [state[16 + 6*k: 19 + 6*k] for k in range(N_p)]

        hist_p[t] = p_o; hist_v[t] = v_o; hist_q[t] = q_o; hist_w[t] = w_o
        for k in range(N_p):
            hist_r[t, k] = r_list[k]; hist_rv[t, k] = v_list[k]
        hist_tilt[t] = tilt_angle_deg(q_o)

        F_world, M_body, F_damp, M_damp = controller.compute_control(
            p_o, v_o, q_o, w_o, r_list, v_list,
            pos_ref[t], vel_ref[t], acc_ref[t])
        hist_F[t] = F_world; hist_M[t] = M_body
        hist_Fslosh[t] = F_damp; hist_Mslosh[t] = M_damp
        hist_V[t] = controller.lyapunov(
            p_o, v_o, q_o, w_o, r_list, v_list, pos_ref[t], vel_ref[t])
        a_o0, alpha0, _ = _coupled_accel(
            p_o, v_o, q_o, w_o, r_list, v_list, F_world, M_body,
            pendulums, m_b, J_box)
        hist_a[t] = a_o0; hist_alpha[t] = alpha0

        for _ in range(n_substeps):
            k1 = _plant_deriv(state, F_world, M_body, pendulums, m_b, J_box,
                              damping_zeta)
            k2 = _plant_deriv(state + 0.5*dts*k1, F_world, M_body, pendulums,
                              m_b, J_box, damping_zeta)
            k3 = _plant_deriv(state + 0.5*dts*k2, F_world, M_body, pendulums,
                              m_b, J_box, damping_zeta)
            k4 = _plant_deriv(state + dts*k3, F_world, M_body, pendulums,
                              m_b, J_box, damping_zeta)
            state = state + (dts / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            state = _project_state(state, pendulums)

    return dict(p=hist_p, v=hist_v, q=hist_q, w=hist_w,
                r=hist_r, rv=hist_rv,
                F=hist_F, M=hist_M, Fslosh=hist_Fslosh, Mslosh=hist_Mslosh,
                a=hist_a, alpha=hist_alpha, V=hist_V, tilt=hist_tilt)


def export_force_torque_csv(hist, dt, out_path):
    n_T = len(hist['F'])
    t_arr = np.arange(n_T) * dt
    rows = np.column_stack([t_arr, hist['F'], hist['M']])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savetxt(out_path, rows, delimiter=',', header='t,Fx,Fy,Fz,Tx,Ty,Tz',
               comments='', fmt='%.6f')
    return out_path


def fit_exponential_decay(t, y, t_window=4.0):
    mask = (t >= 0.5) & (t <= t_window)
    if mask.sum() < 10: return None
    tw = t[mask]; yw = np.abs(y[mask])
    peaks_t, peaks_y = [], []
    for i in range(1, len(yw) - 1):
        if yw[i] >= yw[i-1] and yw[i] >= yw[i+1] and yw[i] > 1e-6:
            peaks_t.append(tw[i]); peaks_y.append(yw[i])
    if len(peaks_t) < 2:
        yw_safe = np.maximum(yw, 1e-9)
        try:
            slope, _ = np.polyfit(tw, np.log(yw_safe), 1)
            return -slope if slope < 0 else None
        except Exception:
            return None
    try:
        slope, _ = np.polyfit(np.array(peaks_t), np.log(np.array(peaks_y)), 1)
        return -slope if slope < 0 else None
    except Exception:
        return None


def theoretical_zeta_eff(pendulum, m_total, K_s, zeta_base):
    return zeta_base + K_s * pendulum['m'] / (2.0 * m_total * pendulum['omega_n'])


def plot_results(ref, pendulums, hist, dt, prefix='2slosh_lyap',
                 hist_openloop=None, m_total=None, K_s=None, zeta_base=None):
    pos_ref = ref['pos']; vel_ref = ref['vel']; acc_ref = ref['acc']
    n_T = len(pos_ref)
    t = np.arange(n_T) * dt
    N_p = len(pendulums)
    colors = ['k', 'green', 'purple', 'brown', 'teal', 'olive']
    tags = [p['tag'] for p in pendulums]

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(pos_ref[:, 0], pos_ref[:, 1], pos_ref[:, 2], 'r--', lw=1.0,
            alpha=0.6, label='reference')
    ax.plot(hist['p'][:, 0], hist['p'][:, 1], hist['p'][:, 2], 'b-', lw=1.2,
            label='actual (Lyap closed-loop)')
    ax.plot(hist['p'][0, 0], hist['p'][0, 1], hist['p'][0, 2], 'go',
            markersize=10, label='start')
    ax.plot(hist['p'][-1, 0], hist['p'][-1, 1], hist['p'][-1, 2], 'r^',
            markersize=10, label='end')
    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]'); ax.set_zlabel('z [m]')
    ax.set_title(f'{prefix}: closed-loop figure-8 tracking')
    ax.legend(fontsize=FONT_SIZE_LEGEND); fig.tight_layout()
    plt.savefig(_pic(f'{prefix}_path3d.png'), dpi=110, bbox_inches='tight')
    print(f'Saved {prefix}_path3d.png')
# Figure 1 in thesis
    fig2, ax2 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for k, (lbl, col) in enumerate(zip('xyz', 'bgr')):
        ax2[0].plot(t, pos_ref[:, k], col + '--', alpha=0.5, label=f'$p_{lbl}$ ref')
        ax2[0].plot(t, hist['p'][:, k], col, label=f'$p_{lbl}$')
        ax2[1].plot(t, vel_ref[:, k], col + '--', alpha=0.5, label=f'$v_{lbl}$ ref')
        ax2[1].plot(t, hist['v'][:, k], col, label=f'$v_{lbl}$')
        ax2[2].plot(t, hist['a'][:, k], col, label=f'$a_{lbl}$')
    for axk, lab in zip(ax2, ['pos. [m]', 'vel. [m/s]', 'accel. [m/s$^2$]']):
        axk.set_ylabel(lab); axk.grid(True)
    ax2[-1].set_xlabel('time [s]'); fig2.tight_layout()
    plt.savefig(_pic(f'{prefix}1.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}1 (tracking)')
# Figure 2 in thesis
    fig3, ax3 = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    e_p = pos_ref - hist['p']; e_v = vel_ref - hist['v']
    for k, (lbl, col) in enumerate(zip('xyz', 'bgr')):
        ax3[0].plot(t, e_p[:, k], col, label=f'$e_{{p,{lbl}}}$')
        ax3[1].plot(t, e_v[:, k], col, label=f'$e_{{v,{lbl}}}$')
    ax3[0].set_ylabel('$e_p$ [m]'); ax3[0].grid(True); ax3[0].legend(fontsize=FONT_SIZE_LEGEND, loc='upper center', ncol=3)
    ax3[1].set_ylabel('$e_v$ [m/s]'); ax3[1].grid(True); ax3[1].legend(fontsize=FONT_SIZE_LEGEND, loc='upper center', ncol=3)
    ax3[1].set_xlabel('time [s]'); fig3.tight_layout()
    plt.savefig(_pic(f'{prefix}2.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}2 (errors)')
# Figure 3 in thesis
    fig4, ax4 = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    accmag = np.linalg.norm(hist['a'], axis=1)
    ax4[0].plot(t, accmag, 'r-', lw=1.4)
    ax4[0].set_ylabel(r'$|a|$ [m/s$^2$]'); ax4[0].grid(True)
    for k in range(N_p):
        c = colors[k % len(colors)]
        rh = np.linalg.norm(hist['r'][:, k, :2], axis=1)
        ax4[1].plot(t, rh, c, label=tags[k])
    ax4[1].set_ylabel(r'$|r|$ [m]'); ax4[1].set_xlabel('time [s]')
    ax4[1].grid(True); ax4[1].legend(fontsize=FONT_SIZE_LEGEND, ncol=2, loc='upper center')
    fig4.tight_layout()
    plt.savefig(_pic(f'{prefix}3.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}3 (slosh response)')
# Figure 6 in thesis
    fig5, ax5 = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for k, (lbl, col) in enumerate(zip('xyz', 'bgr')):
        ax5[0].plot(t, hist['F'][:, k], col, label=f'$F_{lbl}$ [N]')
        ax5[1].plot(t, hist['M'][:, k], col, label=f'$M_{lbl}$ [N m]')
        ax5[2].plot(t, hist['Fslosh'][:, k], col, label=f'$F_{{\\mathrm{{damp}},{lbl}}}$ [N]')
    for axk, lab in zip(ax5, ['$F$ [N]', '$M$ [N m]', '$F_d$ [N]']):
        axk.set_ylabel(lab); axk.grid(True)
    ax5[0].legend(fontsize=FONT_SIZE_LEGEND, ncol=3)
    ax5[1].legend(fontsize=FONT_SIZE_LEGEND, ncol=3)
    ax5[2].legend(fontsize=FONT_SIZE_LEGEND, ncol=3, loc='upper center')
    ax5[-1].set_xlabel('time [s]'); fig5.tight_layout()
    plt.savefig(_pic(f'{prefix}6.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}6 (control)')
# Figure 5 in thesis
    fig6, ax6 = plt.subplots(1, 1, figsize=(13, 6.5))
    ax6.semilogy(t, np.maximum(hist['V'], 1e-12), 'b-', lw=1.2,
                 label='$V_{\\mathrm{total}}$ (tracking + slosh energy)')
    if 'V_slosh' in hist:
        ax6.semilogy(t, np.maximum(hist['V_slosh'], 1e-12), 'r-', lw=1.4,
                     label='$V_{\\mathrm{slosh}}$ (slosh KE + PE only)')
        if 'V_slosh_ol' in hist:
            ax6.semilogy(t, np.maximum(hist['V_slosh_ol'], 1e-12), color='gray',
                         ls='--', lw=1.2, label='$V_{\\mathrm{slosh}}$ open-loop')
    ax6.set_xlabel('time [s]'); ax6.set_ylabel('V(t)')
    ax6.grid(True, which='both', alpha=0.4); fig6.tight_layout()
    plt.savefig(_pic(f'{prefix}5.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}5 (Lyapunov function V(t))')

    p_body = hist['p']
    slosh_world = np.zeros((n_T, N_p, 3))
    for tt in range(n_T):
        R_t = quat_to_rotmat(hist['q'][tt])
        for k in range(N_p):
            slosh_world[tt, k] = p_body[tt] + R_t @ hist['r'][tt, k]
    fig7, ax7 = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig7.suptitle(f'{prefix}: body CoM vs slosh CoM (world frame)')
    ax7[0].plot(t, p_body[:, 0], 'r-', lw=2.0, label='body CoM (x)', alpha=0.85)
    for k in range(N_p):
        c = colors[k % len(colors)]
        ax7[0].plot(t, slosh_world[:, k, 0], c, lw=0.9, alpha=0.85,
                    label=f'slosh CoM {tags[k]} (x)')
    ax7[0].set_ylabel('x [m]'); ax7[0].grid(True)
    ax7[0].legend(fontsize=FONT_SIZE_LEGEND, ncol=2, loc='upper left')
    ax7[1].plot(t, p_body[:, 1], 'r-', lw=2.0, label='body CoM (y)', alpha=0.85)
    for k in range(N_p):
        c = colors[k % len(colors)]
        ax7[1].plot(t, slosh_world[:, k, 1], c, lw=0.9, alpha=0.85,
                    label=f'slosh CoM {tags[k]} (y)')
    ax7[1].set_ylabel('y [m]'); ax7[1].set_xlabel('time [s]')
    ax7[1].grid(True); ax7[1].legend(fontsize=FONT_SIZE_LEGEND, ncol=2, loc='upper left')
    fig7.tight_layout()
    plt.savefig(_pic(f'{prefix}_body_vs_slosh_xy.png'), dpi=100,
                bbox_inches='tight')
    print(f'Saved {prefix}_body_vs_slosh_xy.png')

    fig8, ax8 = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig8.suptitle(f'{prefix}: slosh offset in body frame')
    for k in range(N_p):
        c = colors[k % len(colors)]
        ax8[0].plot(t, hist['r'][:, k, 0], c, lw=1.0,
                    label=f'{tags[k]}: r_x^body (l={pendulums[k]["l"]:.3f} m)')
        ax8[1].plot(t, hist['r'][:, k, 1], c, lw=1.0, label=f'{tags[k]}: r_y^body')
    ax8[0].set_ylabel('r_x [m]')
    ax8[1].set_ylabel('r_y [m]'); ax8[1].set_xlabel('time [s]')
    for axk in ax8:
        axk.grid(True); axk.legend(fontsize=FONT_SIZE_LEGEND, loc='upper left')
        axk.axhline(0., color='k', lw=0.5, alpha=0.3)
    fig8.tight_layout()
    plt.savefig(_pic(f'{prefix}_slosh_bodyframe.png'), dpi=100,
                bbox_inches='tight')
    print(f'Saved {prefix}_slosh_bodyframe.png')
# Figure 4 in thesis
    if hist_openloop is not None:
        fig9, ax9 = plt.subplots(N_p, 1, figsize=(13, 8), sharex=True)
        if N_p == 1: ax9 = [ax9]
        t_early_end = min(8.0, t[-1])
        for k in range(N_p):
            c = colors[k % len(colors)]
            r_h_cl = np.linalg.norm(hist['r'][:, k, :2], axis=1)
            r_h_ol = np.linalg.norm(hist_openloop['r'][:, k, :2], axis=1)
            ax9[k].axvspan(0, t_early_end, alpha=0.32, color='gold',
                           label='_transient window_')
            ax9[k].plot(t, r_h_ol, color='gray', lw=1.0, alpha=0.85,
                        label='open-loop $|r_h|$')
            ax9[k].plot(t, r_h_cl, color=c, lw=1.4,
                        label='closed-loop $|r_h|$')
            ax9[k].set_ylabel(f'$|r_h|_{{{k+1}}}$ [m]')
            ax9[k].grid(True)
        ax9[-1].set_xlabel('time [s]'); fig9.tight_layout()
        plt.savefig(_pic(f'{prefix}4.png'), dpi=100,
                    bbox_inches='tight')
        print(f'Saved {prefix}4 (efficacy vs open loop)')

    fig10, ax10 = plt.subplots(1, 1, figsize=(14, 4))
    total_dist = np.zeros(n_T)
    for k in range(N_p):
        c = colors[k % len(colors)]
        rh = np.linalg.norm(hist['r'][:, k, :2], axis=1)
        ax10.plot(t, rh, c, lw=1.1, label=f'{tags[k]} |r_horiz|')
        total_dist += rh
    if hist_openloop is not None:
        ol_total = np.zeros(n_T)
        for k in range(N_p):
            ol_total += np.linalg.norm(hist_openloop['r'][:, k, :2], axis=1)
        ax10.plot(t, ol_total, color='gray', ls='--', lw=1.0, alpha=0.85,
                  label='open-loop Sum|r_horiz|')
    ax10.plot(t, total_dist, color='k', lw=1.4, label='closed-loop Sum|r_horiz|')
    ax10.axhline(np.mean(total_dist), color='k', ls=':', lw=0.8, alpha=0.6,
                 label=f'mean (CL) = {np.mean(total_dist):.4f} m')
    if hist_openloop is not None:
        ax10.axhline(np.mean(ol_total), color='gray', ls=':', lw=0.8, alpha=0.6,
                     label=f'mean (OL) = {np.mean(ol_total):.4f} m')
    ax10.set_xlabel('time [s]')
    ax10.set_ylabel('slosh dist [m]')
    ax10.set_title(f'{prefix}: total slosh-to-body horizontal distance')
    ax10.grid(True); ax10.legend(fontsize=FONT_SIZE_LEGEND, ncol=2, loc='upper left')
    fig10.tight_layout()
    plt.savefig(_pic(f'{prefix}_distance_metric.png'), dpi=100,
                bbox_inches='tight')
    print(f'Saved {prefix}_distance_metric.png')

    fig11, ax11 = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig11.suptitle(f'{prefix}: box attitude driven by slosh reaction torque',
                   fontsize=FONT_SIZE_SUBTITLE)
    ax11[0].plot(t, hist['tilt'], 'b-', lw=1.4,
                 label='box tilt angle from vertical [deg]')
    t_early_end = min(8.0, t[-1])
    ax11[0].axvspan(0, t_early_end, alpha=0.10, color='yellow',
                    label='initial transient')
    ax11[0].set_ylabel('tilt [deg]'); ax11[0].grid(True)
    ax11[0].legend(fontsize=FONT_SIZE_LEGEND, loc='upper left')
    for k, (lbl, col) in enumerate(zip('xyz', 'bgr')):
        ax11[1].plot(t, np.degrees(hist['w'][:, k]), col,
                     label=f'omega_{lbl} [deg/s]')
    ax11[1].set_ylabel('rate [deg/s]'); ax11[1].set_xlabel('time [s]')
    ax11[1].grid(True); ax11[1].legend(fontsize=FONT_SIZE_LEGEND, ncol=3)
    fig11.tight_layout()
    plt.savefig(_pic(f'{prefix}_attitude.png'), dpi=100, bbox_inches='tight')
    print(f'Saved {prefix}_attitude.png')


def main():
    print('=' * 70)
    print(' slosh_lyapunov2_3D  Reyhanoglu Lyapunov controller')
    print('=' * 70)
    print(f' N_SLOSH={N_SLOSH}, FILL={FILL_LEVEL}, geometry={TANK_GEOMETRY}')

    try:
        from params_slosh import FLUID_MASS_KG as _M_FLUID
    except ImportError:
        _M_FLUID = 1.0
    print(f' Using fluid mass m_fluid = {_M_FLUID} kg')
    pendulums, m_fixed = build_pendulum_set(
        N_SLOSH, FILL_LEVEL, box_half_width=0.5, m_fluid=_M_FLUID,
        tank_geometry=TANK_GEOMETRY, aspect_y_over_x=TANK_ASPECT_Y_OVER_X)

    h_list = compute_pivot_heights(pendulums, FILL_LEVEL, box_half_width=0.5,
                                   tank_geometry=TANK_GEOMETRY)
    for p, h in zip(pendulums, h_list):
        p['h'] = h

    print(f' Built {len(pendulums)} pendulums:')
    for p in pendulums:
        print(f'   {p["tag"]:<14s}  l={p["l"]:.4f} m  '
              f'omega_n={p["omega_n"]:.3f} rad/s  '
              f'T={2*np.pi/p["omega_n"]:.3f} s  m={p["m"]:.4f} kg  '
              f'h_pivot={p["h"]:+.4f} m')
    print(f'   m_fixed = {m_fixed:.4f} kg')

    ref_traj = make_smooth_accelerating_trajectory(
        total_time=TOTAL_TIME_SIM, dt=dt_sim,
        R_loop=6.0, z_0=0.5, z_end=8.0,
        omega_start=0.10, omega_end=0.40,
        super_omega=None, super_amp=0.0)

    controller = LyapunovSloshController(
        pendulums=pendulums, m_box=LYAP_MBOX, m_fixed=m_fixed,
        J_box=np.diag(LYAP_JBOX_DIAG))

    print('\n--- Running CLOSED-LOOP (Lyapunov controller) ---')
    hist = run_closed_loop(controller, ref_traj, pendulums, dt_sim,
                           damping_zeta=DAMPING_ZETA,
                           perturb_frac=R_PERTURB_FRAC_2S)

    print('\n--- Running OPEN-LOOP (no controller) on same reference ---')
    hist_r_ol, hist_v_ol, aux_ol = integrate_slosh_openloop(
        ref_traj, pendulums, dt_sim,
        damping_zeta=DAMPING_ZETA, perturb_frac=R_PERTURB_FRAC_2S)
    hist_openloop = dict(r=hist_r_ol, rv=hist_v_ol)

    t_arr = np.arange(len(hist['p'])) * dt_sim
    e_p = ref_traj['pos'] - hist['p']
    rms_pos = np.sqrt((e_p**2).sum(axis=1).mean())
    max_pos = np.linalg.norm(e_p, axis=1).max()

    print('\n' + '=' * 70)
    print(' VALIDATION REPORT  Reyhanoglu Lyapunov controller')
    print('=' * 70)
    print('\n [1/5] Position tracking (closed-loop body vs reference)')
    print(f'       RMS error : {rms_pos:.4f} m')
    print(f'       Max error : {max_pos:.4f} m')

    print('\n [2/5] Box attitude (slosh-induced tilt that the controller suppresses)')
    t_early_end = min(8.0, t_arr[-1])
    early_mask = t_arr <= t_early_end
    tilt = hist['tilt']
    print(f'       peak tilt (transient 0..{t_early_end:.0f}s) : '
          f'{tilt[early_mask].max():.3f} deg')
    print(f'       peak tilt (full run)            : {tilt.max():.3f} deg')
    print(f'       settled tilt (last 25%)         : '
          f'{tilt[3*len(tilt)//4:].mean():.3f} deg')

    print('\n [3/5] Slosh-to-body horizontal distance |r_horiz|')
    print(f'       {"mode":<14s} {"mean CL":>10s} {"mean OL":>10s}'
          f' {"reduction":>11s} '
          f'{"early CL":>10s} {"early OL":>10s} {"early red":>11s}')
    print(f'       {"-"*14:14s} {"-"*10:>10s} {"-"*10:>10s} {"-"*11:>11s} '
          f'{"-"*10:>10s} {"-"*10:>10s} {"-"*11:>11s}')
    total_cl = 0.0; total_ol = 0.0
    total_cl_early = 0.0; total_ol_early = 0.0
    per_mode_stats = []
    for k, p in enumerate(pendulums):
        rh_cl = np.linalg.norm(hist['r'][:, k, :2], axis=1)
        rh_ol = np.linalg.norm(hist_openloop['r'][:, k, :2], axis=1)
        mean_cl = rh_cl.mean(); mean_ol = rh_ol.mean()
        late_cl = rh_cl[3*len(rh_cl)//4:].mean()
        late_ol = rh_ol[3*len(rh_ol)//4:].mean()
        early_cl = rh_cl[early_mask].mean()
        early_ol = rh_ol[early_mask].mean()
        red_full = 100. * (1. - mean_cl / mean_ol) if mean_ol > 1e-9 else 0.
        red_early = 100. * (1. - early_cl / early_ol) if early_ol > 1e-9 else 0.
        per_mode_stats.append(dict(tag=p['tag'], late_cl=late_cl, late_ol=late_ol))
        print(f'       {p["tag"]:<14s} '
              f'{mean_cl:>10.5f} {mean_ol:>10.5f} {red_full:>10.1f}% '
              f'{early_cl:>10.5f} {early_ol:>10.5f} {red_early:>10.1f}%')
        total_cl += mean_cl; total_ol += mean_ol
        total_cl_early += early_cl; total_ol_early += early_ol
    print(f'       {"-"*14:14s} {"-"*10:>10s} {"-"*10:>10s} {"-"*11:>11s} '
          f'{"-"*10:>10s} {"-"*10:>10s} {"-"*11:>11s}')
    tot_red = 100. * (1. - total_cl / total_ol) if total_ol > 1e-9 else 0.
    tot_red_early = (100. * (1. - total_cl_early / total_ol_early)
                     if total_ol_early > 1e-9 else 0.)
    print(f'       {"TOTAL":<14s} {total_cl:>10.5f} {total_ol:>10.5f}'
          f' {tot_red:>10.1f}% '
          f'{total_cl_early:>10.5f} {total_ol_early:>10.5f}'
          f' {tot_red_early:>10.1f}%')
    print()
    print(f'       => AVERAGE slosh-to-body distance (full {TOTAL_TIME_SIM:.0f}s): '
          f'CL={total_cl:.5f} m  OL={total_ol:.5f} m  ({tot_red:+.1f}%)')
    print(f'       => AVERAGE during TRANSIENT (0..{t_early_end:.0f}s): '
          f'CL={total_cl_early:.5f} m  OL={total_ol_early:.5f} m  '
          f'({tot_red_early:+.1f}%)')

    print('\n [4/5] Effective damping ratio zeta_eff per slosh mode')
    print(f'       {"mode":<14s} {"zeta_ol":>10s} {"zeta_th":>10s}'
          f' {"sigma_meas":>12s} {"sigma_th":>12s}')
    print(f'       {"-"*14:14s} {"-"*10:>10s} {"-"*10:>10s} {"-"*12:>12s}'
          f' {"-"*12:>12s}')
    for k, p in enumerate(pendulums):
        wn = p['omega_n']
        z_th = theoretical_zeta_eff(p, controller.m_total,
                                    controller.Ks_trans, DAMPING_ZETA)
        sig_th = z_th * wn
        rh_cl = np.linalg.norm(hist['r'][:, k, :2], axis=1)
        sig_meas = fit_exponential_decay(t_arr, rh_cl, t_window=8.0)
        sig_meas_str = (f'{sig_meas:.4f}' if sig_meas is not None
                        else '   n/a   ')
        print(f'       {p["tag"]:<14s} {DAMPING_ZETA:>10.4f} '
              f'{z_th:>10.4f} {sig_meas_str:>12s} {sig_th:>12.4f}')

    print('\n [5/5] Lyapunov function V_slosh(t) (slosh KE + PE)')
    n_T_v = len(hist['V'])
    V_slosh = np.zeros(n_T_v); V_slosh_ol = np.zeros(n_T_v)
    for ti in range(n_T_v):
        Vs = 0.0; Vo = 0.0
        for k, p_k in enumerate(pendulums):
            m_k = p_k['m']; wn = p_k['omega_n']; l_k = p_k['l']
            r_eq = np.array([0., 0., -l_k])
            dr = hist['r'][ti, k] - r_eq
            Vs += 0.5 * m_k * (hist['rv'][ti, k] @ hist['rv'][ti, k])
            Vs += 0.5 * m_k * wn**2 * (dr @ dr)
            dro = hist_openloop['r'][ti, k] - r_eq
            Vo += 0.5 * m_k * (hist_openloop['rv'][ti, k] @ hist_openloop['rv'][ti, k])
            Vo += 0.5 * m_k * wn**2 * (dro @ dro)
        V_slosh[ti] = Vs; V_slosh_ol[ti] = Vo
    hist['V_slosh'] = V_slosh; hist['V_slosh_ol'] = V_slosh_ol
    e_cl = V_slosh[early_mask].mean(); e_ol = V_slosh_ol[early_mask].mean()
    print(f'       V_slosh transient mean: CL={e_cl:.4e}  OL={e_ol:.4e}  '
          f'({100*(1-e_cl/e_ol) if e_ol>0 else 0:+.1f}% vs OL)')
    print(f'       V_slosh(0)={V_slosh[0]:.4e}  '
          f'min={V_slosh.min():.4e}  end={V_slosh[-1]:.4e}')
    print('       (V_slosh is the part the Reyhanoglu injection damps; the '
          'late-time floor is')
    print('        the forced response to the accelerating figure-8.)')

    print('\n' + '=' * 70 + '\n')

    if SAVE_FIGURES:
        plot_results(ref_traj, pendulums, hist, dt_sim,
                     prefix=CLOSEDLOOP_PREFIX,
                     hist_openloop=hist_openloop,
                     m_total=controller.m_total,
                     K_s=controller.Ks_trans, zeta_base=DAMPING_ZETA)
        print(f' Diagnostic PNGs saved to {PICTURES_DIR}/')
    else:
        print(' [SAVE_FIGURES=False] Skipped PNGs.')

    if MAKE_FORCE_FILE:
        force_csv = os.path.join(_THIS_DIR, '..', 'data',
                                 f'{CLOSEDLOOP_PREFIX}_force_torque.csv')
        export_force_torque_csv(hist, dt_sim, force_csv)
        print(f' Saved force/torque CSV -> {os.path.abspath(force_csv)}')
        print('   Feed it into the liquid simulator with:')
        print('   python liquid_container_sim.py --csv '
              f'{os.path.abspath(force_csv)} --output results/{CLOSEDLOOP_PREFIX}_from_2slosh.npz')
    else:
        print(' [MAKE_FORCE_FILE=False] Skipped force/torque CSV export.')

    n_T = len(hist['p'])
    n_drones = 4
    qi_default = np.tile([0., 0., 1.] * n_drones, (n_T, 1))
    wi_default = np.zeros((n_T, 3 * n_drones))
    marble_pos = hist['r'].reshape(n_T, -1)
    marble_vel = hist['rv'].reshape(n_T, -1)
    quat_draw = _facing_quat_series(hist['v'])
    sim_results = np.concatenate([
        hist['p'], quat_draw, hist['v'], hist['w'],
        qi_default, wi_default, marble_pos, marble_vel,
    ], axis=1)
    sim_u = np.zeros((n_T, n_drones * 4))
    data_file = os.path.join(_THIS_DIR, '..', 'data',
                             'simulation_3d_2slosh_lyap.npz')
    os.makedirs(os.path.dirname(data_file), exist_ok=True)
    np.savez_compressed(data_file, sim_results=sim_results, sim_u=sim_u)
    print(f' Saved trajectory  -> {data_file}')

    if SHOW_ANIMATION:
        try:
            from env_config import visualize_environment, setup_the_world
        except Exception as e:
            print(f'\n [SHOW_ANIMATION] env_config import failed: {e}')
        else:
            class _Stub: pass
            sysc = _Stub()
            sysc.env = setup_the_world()
            sysc.n = n_drones
            sysc.w, sysc.d, sysc.h = 0.5, 0.5, 0.5
            sysc.load_E = [sysc.w, sysc.d, sysc.h]
            sysc.ri_B = np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0],
                                  [-0.5, -0.5, 0.0], [0.5, -0.5, 0.0]])
            sysc.l_i = np.array([1., 1., 1., 1.])
            sysc.dt = dt_sim; sysc.mm = 1.0
            sim_data = {'sim_results': sim_results, 'sim_u': sim_u}
            print(' Building obstacle-course view...')
            try:
                ani = visualize_environment(sysc, sim_data=sim_data, ref_traj=ref_traj,
                                      point_down=False, plot_marble=True,
                                      if_plot_env=True)
                plt.savefig(_pic(f'2slosh_lyap_N{N_SLOSH}_snapshot_env.png'),
                            dpi=100, bbox_inches='tight')
                print(f' Saved 2slosh_lyap_N{N_SLOSH}_snapshot_env.png')
            except Exception as e:
                print(f' Visualizer failed: {e}')

            try:
                ani2 = visualize_environment(sysc, sim_data=sim_data, ref_traj=ref_traj,
                                      point_down=False, plot_marble=True,
                                      if_plot_env=False)
                plt.savefig(_pic(f'2slosh_lyap_N{N_SLOSH}_snapshot.png'),
                            dpi=100, bbox_inches='tight')
                print(f' Saved 2slosh_lyap_N{N_SLOSH}_snapshot.png')
            except Exception as e:
                print(f' Visualizer failed: {e}')

    print('\n Done.')
    plt.show()


if __name__ == '__main__':
    main()