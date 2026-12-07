"""
3D Marble Model -- Single Spherical Pendulum (ACADOS MPC)
=========================================================
Based on: Navabi & Reyhanoglu (Acta Astronautica, 2019)

The pendulum is modelled as a Cartesian spring-mass in the body frame:
  - State: p_s (3D body-frame position), v_s (3D body-frame velocity)
  - Restoring acceleration: -ω_n² · p_s  (equivalent to pendulum for small angles)
  - No spherical coordinate singularities → ACADOS-friendly

This is mathematically equivalent to the single-mode spring (Reyhanoglu 2012) /
liquid model but uses a FIXED pendulum length (PENDULUM_LENGTH) rather than
potential-flow parameters from fill level.  One mode: all fluid mass in one pendulum.

State vector:
  x = [p_o(3), q_o(4), v_o(3), w_o_B(3), q_i(12), w_i(12), p_s(3), v_s(3)]
  Total: 13 + 24 + 6 = 43 states

Controller: controller_slosh.py (separate from controller_freemass.py)
ACADOS model: cuavs_slosh_pendulum_v1  →  c_generated_code_slosh_pendulum_v1
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import casadi as cs
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
from cuavs_utils import skew_symmetric, unit_quat, q_to_rot_mat, hat, unit_vec
from env_config import setup_the_world

from controller_slosh import system_config, Cuavs_Load_Controller


# ── Pendulum parameters ────────────────────────────────────────────────────────
PENDULUM_LENGTH = 0.50   # [m] fixed arm length  →  ω_n = sqrt(g/l) ≈ 4.43 rad/s


# ── Feedforward tilt helper ────────────────────────────────────────────────────
def _tilt_quat_from_accel(a_ref, max_tilt_deg=25.0):
    """Quaternion [w,x,y,z] aligning box floor with effective gravity."""
    g_world = np.array([0., 0., -9.81])
    g_eff   = g_world - np.asarray(a_ref, dtype=float)
    g_mag   = np.linalg.norm(g_eff)
    up      = -g_eff / (g_mag + 1e-8)

    cos_tilt     = float(np.clip(up[2], -1., 1.))
    tilt_rad     = np.arccos(cos_tilt)
    max_tilt_rad = np.deg2rad(max_tilt_deg)
    if tilt_rad > max_tilt_rad:
        horizontal = np.array([up[0], up[1], 0.])
        h_norm = np.linalg.norm(horizontal)
        if h_norm > 1e-8:
            horizontal /= h_norm
            up = (np.cos(max_tilt_rad) * np.array([0., 0., 1.])
                  + np.sin(max_tilt_rad) * horizontal)

    ez    = np.array([0., 0., 1.])
    cross = np.cross(ez, up)
    s     = np.linalg.norm(cross)
    dot   = float(np.dot(ez, up))
    if s < 1e-8:
        return np.array([1., 0., 0., 0.]) if dot > 0 else np.array([0., 1., 0., 0.])
    axis  = cross / s
    angle = np.arctan2(s, dot)
    return np.array([np.cos(angle / 2.), *(np.sin(angle / 2.) * axis)])


# ─────────────────────────────────────────────────────────────────────────────
# Single-pendulum ACADOS controller
# ─────────────────────────────────────────────────────────────────────────────
class Cuavs_Load_Controller_Pendulum(Cuavs_Load_Controller):
    """
    Single Cartesian spring-pendulum slosh model.

    Equivalent to Cuavs_Load_Controller_Liquid with N_s=1 but using a fixed
    physical pendulum length (PENDULUM_LENGTH) instead of Dodge potential-flow
    parameters.  All fluid mass participates in the single pendulum mode.

    Unique ACADOS model/code dir → no compile conflict with spring or liquid.
    """

    _MODEL_NAME = "cuavs_slosh_pendulum_v1"
    _CODE_DIR   = "c_generated_code_slosh_pendulum_v1"

    def __init__(self, *args, **kwargs):
        self.N_s = 1
        super().__init__(*args, **kwargs)
        # Small offset so initial mass matrix is non-degenerate
        self.marble_p0 = [0.05, 0.05, 0.0]

    def config_ocp(self):
        N_s      = 1
        N_drones = self.sys_config.n
        l_m      = PENDULUM_LENGTH
        omega_sq = [9.81 / l_m]           # ω_n² = g / l
        m_k      = [self.sys_config.mm]   # all fluid mass in single pendulum
        m_total  = self.sys_config.mo + m_k[0]

        # ── state variables ──────────────────────────────────────────────────
        p_o   = cs.SX.sym('p_o',   3)
        q_o   = cs.SX.sym('q_o',   4)
        v_o   = cs.SX.sym('v_o',   3)
        w_o_B = cs.SX.sym('w_o_B', 3)
        q_i   = [cs.SX.sym(f'q_i_{i}', 3) for i in range(N_drones)]
        w_i   = [cs.SX.sym(f'w_i_{i}', 3) for i in range(N_drones)]
        R_o   = q_to_rot_mat(q_o)

        p_s = [cs.SX.sym('p_s0', 3)]
        v_s = [cs.SX.sym('v_s0', 3)]

        x = cs.vertcat(p_o, q_o, v_o, w_o_B, *q_i, *w_i, *p_s, *v_s)

        # ── control variables ────────────────────────────────────────────────
        F_i = [cs.SX.sym(f'F_{i}', 3) for i in range(N_drones)]
        f_i = [cs.SX.sym(f'f_t_{i}', 1) for i in range(N_drones)]
        u   = cs.vertcat(*F_i, *f_i)

        nx  = x.size1()
        nu  = u.size1()
        n_p = nx + nu + nu
        p   = cs.SX.sym('p', n_p)

        # ── physical parameters ──────────────────────────────────────────────
        m_o      = self.sys_config.mo
        J_o      = cs.SX(self.sys_config.Jo_mat)
        m_d      = self.sys_config.mdi
        l_list   = self.sys_config.l_i
        r_B_list = self.sys_config.ri_B
        g_sym    = cs.vertcat(0, 0, -9.81)
        I3       = cs.SX.eye(3)

        # ── inertia (single particle) ────────────────────────────────────────
        r, v, mk = p_s[0], v_s[0], m_k[0]
        J_total = J_o + mk * cs.vertcat(
            cs.horzcat( r[1]**2+r[2]**2, -r[0]*r[1],        -r[0]*r[2]),
            cs.horzcat(-r[1]*r[0],         r[0]**2+r[2]**2, -r[1]*r[2]),
            cs.horzcat(-r[2]*r[0],        -r[2]*r[1],         r[0]**2+r[1]**2)
        )
        J_dot_total = mk * cs.vertcat(
            cs.horzcat( 2*(r[1]*v[1]+r[2]*v[2]),  -(r[0]*v[1]+r[1]*v[0]),  -(r[0]*v[2]+r[2]*v[0])),
            cs.horzcat(-(r[1]*v[0]+r[0]*v[1]),     2*(r[0]*v[0]+r[2]*v[2]), -(r[1]*v[2]+r[2]*v[1])),
            cs.horzcat(-(r[2]*v[0]+r[0]*v[2]),    -(r[2]*v[1]+r[1]*v[2]),   2*(r[0]*v[0]+r[1]*v[1]))
        )

        # ── mass matrix (6+3)×(6+3) ──────────────────────────────────────────
        M = cs.vertcat(
            cs.horzcat(m_total * I3,      cs.SX.zeros(3, 3), mk * R_o),
            cs.horzcat(cs.SX.zeros(3, 3), J_total,           mk * hat(p_s[0])),
            cs.horzcat(R_o.T,             -hat(p_s[0]),       I3)
        )

        # ── cable forces ─────────────────────────────────────────────────────
        F_l   = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit    = unit_vec(q_i[i])
            tension_vec = f_i[i] * q_i_unit
            F_l   += tension_vec
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec)

        # ── RHS ──────────────────────────────────────────────────────────────
        nonlin_trans = mk * R_o @ (
            2 * cs.cross(w_o_B, v_s[0]) + cs.cross(w_o_B, cs.cross(w_o_B, p_s[0]))
        )
        ang_mom = mk * cs.cross(p_s[0], v_s[0])

        b_force  = F_l + m_total * g_sym - nonlin_trans
        b_torque = (tau_l
                    - cs.cross(w_o_B, J_total @ w_o_B)
                    - J_dot_total @ w_o_B
                    - cs.cross(w_o_B, ang_mom))

        # Spring restoring force: equivalent to spherical pendulum at small angles
        b_marble = (R_o.T @ g_sym
                    - (cs.cross(w_o_B, cs.cross(w_o_B, p_s[0])) + 2 * cs.cross(w_o_B, v_s[0]))
                    - omega_sq[0] * p_s[0])

        b = cs.vertcat(b_force, b_torque, b_marble)

        accels    = cs.solve(M, b)
        a_o       = accels[0:3]
        alpha_o_B = accels[3:6]
        a_m       = accels[6:9]

        quat_dot = 0.5 * cs.mtimes(skew_symmetric(w_o_B), q_o)

        # ── wall contact (same spring-damper as FreeMass) ────────────────────
        k_w = self.sys_config.k_wall
        d_w = self.sys_config.d_wall
        ep  = self.sys_config.eps
        hw  = self.sys_config.w
        hd  = self.sys_config.d
        hh  = self.sys_config.h

        def soft_pos(val):
            return 0.5 * (cs.sqrt(val**2 + ep**2) + val)

        def wall_force(pos, vel, half_width):
            act_p = 0.5 * (1 + cs.tanh(( pos - half_width) / ep))
            act_n = 0.5 * (1 + cs.tanh((-half_width - pos) / ep))
            f_sp  = -k_w * soft_pos(pos - half_width) + k_w * soft_pos(-half_width - pos)
            f_dm  = -(act_p + act_n) * d_w * vel
            return f_sp + f_dm

        a_m_adj = a_m + cs.vertcat(
            wall_force(p_s[0][0], v_s[0][0], hw),
            wall_force(p_s[0][1], v_s[0][1], hd),
            wall_force(p_s[0][2], v_s[0][2], hh)
        ) / mk

        # ── cable kinematics ─────────────────────────────────────────────────
        tension_f       = []
        inter_dis_terms = []
        obs_terms       = []
        pos_di_list     = []
        s_samples       = [0.0, 0.3, 0.6, 1.0]
        qi_d, wi_d      = [], []

        for i in range(N_drones):
            q_i_unit = unit_vec(q_i[i])
            l_i      = l_list[i]
            r_i_B    = cs.SX(r_B_list[i])
            md_i     = m_d[i]
            qi_d.append(cs.cross(w_i[i], q_i_unit))
            wi_d.append(-cs.cross(q_i_unit, F_i[i]) / (md_i * l_i))
            a_a_i = a_o + R_o @ (cs.cross(alpha_o_B, r_i_B) +
                                   cs.cross(w_o_B, cs.cross(w_o_B, r_i_B)))
            radial_balance = (cs.dot(q_i_unit, F_i[i] + md_i * g_sym) +
                              md_i * l_i * cs.sumsqr(w_i[i]) -
                              md_i * cs.dot(q_i_unit, a_a_i))
            tension_f.append(f_i[i] - radial_balance)
            pos_ai = p_o + R_o.T @ r_i_B
            pos_di = pos_ai + l_i * q_i_unit
            pos_di_list.append(pos_di)
            for s in s_samples:
                p_leg = pos_ai + s * l_i * q_i_unit
                obs_terms.extend(cs.vertsplit(self.env.get_all_distances(p_leg)))
            for k in range(i + 1, N_drones):
                q_k_unit = unit_vec(q_i[k])
                l_k      = l_list[k]
                r_k_B    = cs.SX(r_B_list[k])
                pos_ak   = p_o + R_o.T @ r_k_B
                pos_dk   = pos_ak + l_k * q_k_unit
                pos_di_h = pos_ai + 0.5 * l_i * q_i_unit
                pos_dk_h = pos_ak + 0.5 * l_k * q_k_unit
                inter_dis_terms.extend([
                    cs.norm_2(pos_di - pos_dk),   cs.norm_2(pos_di - pos_dk_h),
                    cs.norm_2(pos_di - pos_ak),   cs.norm_2(pos_di_h - pos_dk_h),
                    cs.norm_2(pos_di_h - pos_ak),
                ])

        # ── full state derivative ─────────────────────────────────────────────
        dot_states  = [v_o, quat_dot, a_o, alpha_o_B]
        dot_states += qi_d + wi_d
        dot_states += [v_s[0], a_m_adj]

        f_expl = cs.vertcat(*dot_states)

        # ── ACADOS model ──────────────────────────────────────────────────────
        model             = AcadosModel()
        x_dot             = cs.SX.sym('x_dot', f_expl.shape)
        model.xdot        = x_dot
        model.f_expl_expr = f_expl
        model.f_impl_expr = x_dot - f_expl
        model.x           = x
        model.u           = u
        model.p           = p
        model.name        = self._MODEL_NAME

        ocp = AcadosOcp()
        ocp.model                    = model
        ocp.dims.N                   = self.N
        ocp.code_export_directory    = self._CODE_DIR
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf        = self.T
        ocp.parameter_values = np.hstack([np.zeros(3), [1, 0, 0, 0], np.zeros(n_p - 7)])

        # ── cost ──────────────────────────────────────────────────────────────
        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        x_ref_sym = model.p[:nx]
        u_ref_sym = model.p[nx: nx + nu]
        u_pre_sym = model.p[nx + nu: nx + nu + nu]

        state_error   = x_ref_sym - x
        control_error = u_ref_sym - u
        delta_u       = u_pre_sym - u

        running_cost = state_error.T   @ np.diag(self.q_diagonal) @ state_error
        control_cost = control_error.T @ np.diag(self.r_cost)     @ control_error
        smooth_u     = 0.5 * cs.dot(delta_u, delta_u)

        model.cost_expr_ext_cost   = running_cost + control_cost + smooth_u
        model.cost_expr_ext_cost_e = running_cost

        x_ref_np    = np.zeros(nx)
        x_ref_np[3] = 1   # qw = 1 (upright)
        for _i in range(N_drones):
            x_ref_np[13 + _i * 3 + 2] = 1   # qi_z = 1 (cable down)

        ocp.cost.yref        = np.concatenate((x_ref_np, np.zeros(nu)))
        ocp.cost.yref_e      = x_ref_np
        ocp.constraints.x0   = x_ref_np

        # ── inequality constraints ────────────────────────────────────────────
        if not self.obs_avoid:
            obs_terms = []

        flip_upright      = 1 - 2 * (q_o[1]**2 + q_o[2]**2)
        hard_orient_terms = [flip_upright]
        order_terms       = []
        for _i in range(N_drones):
            _k  = (_i + 1) % N_drones
            d_i = pos_di_list[_i] - p_o
            d_k = pos_di_list[_k] - p_o
            order_terms.append(d_i[0] * d_k[1] - d_i[1] * d_k[0])
        orient_terms = [flip_upright]

        h_inq_len = (len(inter_dis_terms) + len(obs_terms) + len(hard_orient_terms)
                     + len(tension_f) + len(orient_terms) + len(order_terms))
        lh_inq = np.zeros(h_inq_len)
        uh_inq = np.zeros(h_inq_len)

        idx_s, idx_e = 0, len(inter_dis_terms)
        lh_inq[idx_s:idx_e] = self.inter_min_dis;   uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(obs_terms)
        lh_inq[idx_s:idx_e] = self.obs_min_dis;     uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(hard_orient_terms)
        lh_inq[idx_s:idx_e] = np.cos(np.pi / 4);   uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(tension_f)
        lh_inq[idx_s:idx_e] = -1e-3;                uh_inq[idx_s:idx_e] = 1e-3
        idx_s = idx_e; idx_e += len(orient_terms)
        lh_inq[idx_s:idx_e] = np.cos(np.pi / 6);   uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(order_terms)
        lh_inq[idx_s:idx_e] = 0.01;                 uh_inq[idx_s:idx_e] = 1e6

        _all_h = (inter_dis_terms + obs_terms + hard_orient_terms
                  + tension_f + orient_terms + order_terms)
        h_inq  = cs.vertcat(*_all_h) if _all_h else cs.vertcat(cs.SX())

        lb_wi     = np.tile(self.wi_min, self.n)
        ub_wi     = np.tile(self.wi_max, self.n)
        hw_arr    = np.array([hw, hd, hh])   # N_s=1
        pos_m_expr = model.x[self.wi_e : self.wi_e + 3]
        h_state   = cs.vertcat(model.x[self.wi_s : self.wi_e], pos_m_expr)
        ocp.model.con_h_expr = cs.vertcat(h_inq, h_state)
        ocp.constraints.lh   = np.concatenate([lh_inq, lb_wi, -hw_arr])
        ocp.constraints.uh   = np.concatenate([uh_inq, ub_wi,  hw_arr])

        noslack  = len(inter_dis_terms) + len(obs_terms) + len(hard_orient_terms)
        n_wi     = self.wi_e - self.wi_s
        slack    = n_wi + len(tension_f) + len(orient_terms) + len(order_terms) + 3
        ns_total = noslack + slack
        ocp.constraints.idxsh = np.arange(noslack, ns_total)
        ocp.constraints.lsh   = np.zeros(slack)
        ocp.constraints.ush   = np.zeros(slack)
        Z_base = np.concatenate([1e6 * np.ones(n_wi + len(tension_f) + len(orient_terms)),
                                  1e4 * np.ones(len(order_terms)), 1e7 * np.ones(3)])
        z_base = np.concatenate([1e3 * np.ones(n_wi + len(tension_f) + len(orient_terms)),
                                  1e2 * np.ones(len(order_terms)), 1e4 * np.ones(3)])
        ocp.cost.Zl = Z_base;  ocp.cost.Zu = Z_base
        ocp.cost.zl = z_base;  ocp.cost.zu = z_base

        ubu = np.concatenate(([self.Fi_max] * 3 * self.n, [self.fi_max] * self.n))
        lbu = np.concatenate(([self.Fi_min] * 3 * self.n, [self.fi_min] * self.n))
        ocp.constraints.lbu   = lbu
        ocp.constraints.ubu   = ubu
        ocp.constraints.idxbu = np.arange(nu)

        # ── solver options ────────────────────────────────────────────────────
        ocp.solver_options.qp_solver        = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.nlp_solver_type  = 'SQP_RTI'
        ocp.solver_options.hessian_approx   = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type  = 'ERK'
        ocp.solver_options.ext_fun_compile_flags = '-O0'
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)

    def run_simulation(self, ref_traj, stride=1):
        """Feedforward tilt + zero marble refs (slosh suppression target)."""
        vel_ref = np.array(ref_traj["vel"])
        n_T     = vel_ref.shape[0]

        tilt_quat = np.tile([1., 0., 0., 0.], (n_T, 1))
        for t in range(n_T - 1):
            a_ref        = (vel_ref[t + 1] - vel_ref[t]) / self.dt
            tilt_quat[t] = _tilt_quat_from_accel(a_ref)
        tilt_quat[-1] = tilt_quat[-2]

        ref_traj_mod          = dict(ref_traj)
        ref_traj_mod["quat"]  = tilt_quat
        ref_traj_mod["pos_m"] = np.zeros((n_T, 3))   # target: pendulum at rest at centre
        ref_traj_mod["vel_m"] = np.zeros((n_T, 3))
        return super().run_simulation(ref_traj_mod, stride=stride)


def get_gains_pendulum():
    """Cost weights for single Cartesian spring-pendulum, N_s=1."""
    n = 4
    R_pos   = np.array([200, 200, 500]) * 20
    R_quat  = np.array([2000, 2000, 2000, 2000])
    R_vel   = np.array([100, 100, 200])
    R_omega = np.array([50, 50, 50])
    R_qi    = np.array([100, 100, 100] * n)
    R_wi    = np.array([50, 50, 50] * n)
    # Penalise deviation from centre (slosh suppression)
    R_pos_m = np.array([2000, 2000, 1000])
    R_vel_m = np.array([200,  200,  100])
    Q_Fi    = 0.01 * np.ones(n * 3)
    Q_fi    = 0.01 * np.ones(n)
    Q = np.hstack([R_pos, R_quat, R_vel, R_omega, R_qi, R_wi, R_pos_m, R_vel_m])
    R = np.hstack([Q_Fi, Q_fi])
    return Q, R


if __name__ == "__main__":
    from controller_slosh import get_ref_traj
    from env_config import visualize_environment

    t_horizon      = 1
    n_nodes        = 20
    total_time_sim = 60
    traj_num       = 0

    controller_Q, controller_R = get_gains_pendulum()
    sys_config = system_config(t_horizon=t_horizon, n_nodes=n_nodes,
                               total_time_sim=total_time_sim)

    ref_traj_file = "data/ref_traj_point_up_ax.npz"
    ref_traj = get_ref_traj(sys_config, traj_num=traj_num, filename=ref_traj_file)

    controller = Cuavs_Load_Controller_Pendulum(
        sys_config=sys_config,
        t_horizon=t_horizon,
        n_nodes=n_nodes,
        total_time_sim=total_time_sim,
        q_cost=controller_Q,
        r_cost=controller_R
    )

    sim_results, sim_u = controller.run_simulation(ref_traj)

    sim_data_file = "data/simulation_3d_pendulum.npz"
    np.savez_compressed(sim_data_file, sim_results=sim_results, sim_u=sim_u)
    sim_data = np.load(sim_data_file)

    ani = visualize_environment(sys_config, sim_data=sim_data, ref_traj=ref_traj,
                                point_down=False, plot_marble=True, if_plot_env=True)
    plt.savefig("data/pendulum_snapshot.png", dpi=100, bbox_inches='tight')
    print("Saved snapshot → data/pendulum_snapshot.png")
    plt.show()
    input("Press Enter to exit...")
