import os
import numpy as np
import timeit
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import casadi as cs
from cuavs_utils import quaternion_to_euler, skew_symmetric, unit_quat, q_to_rot_mat, hat, unit_vec, createTrajectory
from env_config import setup_the_world, visualize_environment

class system_config:
    def __init__(self, t_horizon=1, n_nodes=20, total_time_sim=60):
        self.total_time = total_time_sim
        self.T = t_horizon
        self.N = n_nodes
        self.dt = self.T / self.N
        self.env = setup_the_world()

        self.max_thrust = 40
        self.min_thrust = -40

        self.n = 3
        self.Jd = np.array([.03, .03, .06])
        self.Jd_mat = np.diag(self.Jd)
        self.md = 1.0
        self.pos_d = np.zeros((3,))
        self.vel_d = np.zeros((3,))
        self.quat_d = np.array([1., 0., 0., 0.])
        self.R_d = q_to_rot_mat(self.quat_d)
        self.omega_d = np.zeros((3,))
        self.drone = np.hstack([self.pos_d, self.vel_d])
        self.drone_x = 6
        self.drone_state_num = 2

        self.drone_u = np.zeros((3,))
        self.drone_u_noise = self.drone_u
        self.ri_B = np.array([
            [ 0.5,  0.5, 0.0],
            [-0.5,  0.5, 0.0],
            [-0.5, -0.5, 0.0],
            [ 0.5, -0.5, 0.0]
        ])
        self.w, self.d, self.h = [0.5, 0.5, 0.5]


        self.load_E = [0.5, 0.5, 0.5]
        self.n = self.ri_B.shape[0]
        self.Jdi = np.tile(self.Jd, self.n)
        self.Jdi_mat = np.tile(self.Jd_mat, self.n)
        self.mdi = np.tile([self.md], self.n)
        self.g_vec = np.array([0.0, 0.0, -9.81])

        self.drone_i = np.tile(self.drone, self.n)

        self.drone_ui = np.zeros((3*self.n,))
        self.drone_ui_noise = self.drone_ui

        self.l_i = np.array([1.0, 1.0, 1.0, 1.0])

        self.Jo = np.array([.03, .03, .06])
        self.Jo_mat = np.diag(self.Jo)
        self.mo = 1.0

        self.pos_l = np.zeros((3,))
        self.vel_l = np.zeros((3,))
        self.quat_l = np.array([1., 0., 0., 0.])
        self.R_l = q_to_rot_mat(self.quat_l)
        self.omega_l = np.zeros((3,))

        self.load_x = 13
        self.load_state_num = 4

        self.control_FM = 6
        self.Fd = np.zeros((3,))
        self.Md = np.zeros((3,))
        self.max_Fd = self.max_thrust * self.n
        self.min_Fd = self.min_thrust * self.n
        self.max_Md = 4
        self.min_Md = -4

        try:
            from params_slosh import FLUID_MASS_KG as _FLUID_MASS_KG
            self.mm = _FLUID_MASS_KG
        except ImportError:
            self.mm = 0.1


        self.k_wall = 500
        self.d_wall = 2 * cs.sqrt(self.mm * self.k_wall) * 1.0
        self.eps = 0.005

class Cuavs_Load_Controller:
    def __init__(self, sys_config, t_horizon=1, n_nodes=20, total_time_sim=60,
                 q_cost=None, r_cost=None, solver_options=None):
        self.sys_config = sys_config
        self.total_time = total_time_sim
        self.T = t_horizon
        self.N = n_nodes
        self.dt = self.T / self.N
        self.idx_offset = 3
        self.cable_nu = 3 * self.sys_config.n
        self.dim = 3
        self.deriv_dim = 4

        self.n = self.sys_config.n
        self.l_i = self.sys_config.l_i
        self.ri_B = self.sys_config.ri_B
        self.dis_a1a2 = np.linalg.norm(self.ri_B[0]- self.ri_B[1])
        self.dis_a1a3 = np.linalg.norm(self.ri_B[0]- self.ri_B[2])
        self.dis_a2a3 = np.linalg.norm(self.ri_B[1]- self.ri_B[2])
        if self.n >= 4:
            self.dis_a1a4 = np.linalg.norm(self.ri_B[0]- self.ri_B[3])
            self.dis_a2a4 = np.linalg.norm(self.ri_B[1]- self.ri_B[3])
            self.dis_a3a4 = np.linalg.norm(self.ri_B[2]- self.ri_B[3])

        self.qi = cs.MX.sym('qi', 3*self.n)
        self.qi_s = 13
        self.qi_e = self.qi_s + 3*self.n
        self.wi = cs.MX.sym('wi', 3*self.n)
        self.wi_s = self.qi_e
        self.wi_e = self.wi_s + 3*self.n
        self.wi_d = cs.MX.sym('wi_d', 3*self.n)
        self.wi_d_s = self.wi_e
        self.wi_d_e = self.wi_d_s + 3*self.n
        self.wi_dd = cs.MX.sym('wi_dd', 3*self.n)
        self.wi_dd_s = self.wi_d_e
        self.wi_dd_e = self.wi_dd_s + 3*self.n

        self.cable_nx = 3 * self.n * self.deriv_dim
        self.sys_config_nx = 13
        self.system_nx = self.sys_config_nx + self.cable_nx
        self.cable_state_num = self.deriv_dim
        self.sys_config_state_num = 4
        self.system_state_num = self.sys_config_state_num + self.cable_state_num

        self.cable_x = cs.vertcat(self.qi, self.wi, self.wi_d, self.wi_dd)
        self.control_u = cs.MX.sym('wi_ddd', self.cable_nu)
        self.control_u_noiseless = np.zeros((self.cable_nu,))
        self.x_predict = None
        self.u_predict = None

        self.qi_max  =  np.array([1e3, 1e3, 1e3])
        self.qi_min  =  np.array([-1e3, -1e3, -1e-3])
        self.wi_max  =  np.array([10, 10, 10])
        self.wi_min  =  np.array([-10, -10, -10])
        self.wi_d_max  =  np.array([20, 20, 20])
        self.wi_d_min  =  np.array([-20, -20, -8])
        self.wi_dd_max  =  np.array([50, 50, 50])
        self.wi_dd_min  =  np.array([-50, -50, -50])
        self.max_widdd = 1
        self.max_input_widdd = self.sys_config.max_thrust
        self.min_input_widdd = self.sys_config.max_thrust

        self.Fi_max  = self.sys_config.max_thrust
        self.Fi_min  = self.sys_config.min_thrust
        self.fi_max  =  self.Fi_max * 3
        self.fi_min  =  2.5
        self.inter_min_dis = 0.6
        self.obs_min_dis = 0.2

        self.obs_avoid = True
        self.external_cost =  True
        self.cable_x_ref = np.hstack([[0,0,1] * self.n + list(np.zeros(self.cable_nx - 3 * self.n))])
        self.control_u_ref = np.zeros(self.cable_nu)

        if q_cost is None:
            self.q_diagonal = np.array([1e-1]*self.cable_nx)
        else:
            self.q_diagonal = q_cost
        if r_cost is None:
            self.r_cost = np.array([1e-3]*self.cable_nu)
        else:
            self.r_cost = r_cost
        self.solver_options = solver_options if solver_options is not None else {}
        self.marble_p0 = [0.3, 0.3]
        self.env = setup_the_world()
        self.config_ocp()

    def get_state(self, stacked=False):
        if not stacked:
            return [self.qi, self.wi, self.wi_d, self.wi_dd]
        if stacked:
            return [*self.qi[: self.n * 3],
                    *self.wi[: self.n * 3],
                    *self.wi_d[: self.n * 3],
                    *self.wi_dd[: self.n * 3]]

    def update_cable(self, u, dt):


        for i, u_i in enumerate(u):
            self.control_u_noiseless[i] = max(min(u_i, self.max_input_widdd), self.min_input_widdd)

        self.u = self.control_u_noiseless

        x = self.get_state(stacked=False)

        k1 = self.kinematics_cable_q(x, self.u)
        x_aux = [x[i] + dt / 2 * k1[i] for i in range(self.cable_state_num)]
        k2 = self.kinematics_cable_q(x_aux, self.u)
        x_aux = [x[i] + dt / 2 * k2[i] for i in range(self.cable_state_num)]
        k3 = self.kinematics_cable_q(x_aux, self.u)
        x_aux = [x[i] + dt * k3[i] for i in range(self.cable_state_num)]
        k4 = self.kinematics_cable_q(x_aux, self.u)
        x = [x[i] + dt * (1.0 / 6.0 * k1[i] + 2.0 / 6.0 * k2[i] + 2.0 / 6.0 * k3[i] + 1.0 / 6.0 * k4[i]) for i in
            range(self.cable_state_num)]
        x = self.normalize_qi(self, x)

        self.qi, self.wi, self.wi_d, self.wi_dd = x


    def normalize_qi(self, x_state):
        x_norm = x_state.copy()
        for i in range(self.sys_config.n):
            x_norm[0][i*3: i*3+3] = unit_vec(x_norm[0][i*3: i*3+3])
        return x_norm

    def kinematics_cable_q(self, state, u):
        wi_ddd = u[0:3*self.n].reshape(self.n*3,)
        wi_dd = state[3].reshape(self.n*3,)
        wi_d = state[2].reshape(self.n*3,)
        wi = state[1].reshape(self.n*3,)
        qi = state[0].reshape(self.n*3,)

        qi_d = np.zeros(3*self.n)
        for i in range(self.n):
            wi_ = wi[i*3: i*3 + 3].reshape(3,)
            qi_ = unit_vec(qi[i*3: i*3 + 3]).reshape(3,)
            qi_d[i*3: i*3 + 3] = np.cross(wi_, qi_).reshape(3,)
        qi_d = qi_d.reshape(self.n*3,)

        return qi_d, wi_d, wi_dd, wi_ddd

    def config_ocp(self):

        N_drones = self.sys_config.n
        p_o = cs.SX.sym('p_o', 3)
        q_o = cs.SX.sym('q_o', 4)
        v_o = cs.SX.sym('v_o', 3)
        w_o_B = cs.SX.sym('w_o_B', 3)
        q_i = [cs.SX.sym(f'q_i_{i}', 3) for i in range(N_drones)]
        w_i = [cs.SX.sym(f'w_i_{i}', 3) for i in range(N_drones)]
        R_o = q_to_rot_mat(q_o)
        p_mx = cs.SX.sym('p_mx', 1)
        p_my = cs.SX.sym('p_my', 1)
        v_mx = cs.SX.sym('v_mx', 1)
        v_my = cs.SX.sym('v_my', 1)

        x = cs.vertcat(p_o, q_o, v_o, w_o_B, *q_i, *w_i, p_mx, p_my, v_mx, v_my)

        F_i = [cs.SX.sym(f'F_{i}', 3) for i in range(N_drones)]
        f_i = [cs.SX.sym(f'f_t_{i}', 1) for i in range(N_drones)]
        u = cs.vertcat(*F_i, *f_i)

        nx = x.size1()
        nu = u.size1()
        n_p = nx + nu + nu
        ny = nx + nu
        p = cs.SX.sym('p', n_p)

        m_o = self.sys_config.mo
        J_o_diag = self.sys_config.Jo_mat
        m_d = self.sys_config.mdi
        l_list = self.sys_config.l_i
        r_B_list = self.sys_config.ri_B
        g = cs.vertcat(0, 0, -9.81)
        J_o = cs.SX(J_o_diag)
        m_m = self.sys_config.mm
        r_m = cs.vertcat(p_mx, p_my, 0)
        v_m = cs.vertcat(v_mx, v_my, 0)

        m_total = m_o + m_m
        J_m = m_m * cs.vertcat(
                                cs.horzcat(r_m[1]**2 + r_m[2]**2, -r_m[0]*r_m[1],          -r_m[0]*r_m[2]),
                                cs.horzcat(-r_m[1]*r_m[0],         r_m[0]**2 + r_m[2]**2,  -r_m[1]*r_m[2]),
                                cs.horzcat(-r_m[2]*r_m[0],        -r_m[2]*r_m[1],          r_m[0]**2 + r_m[1]**2)
                            )
        J_total = J_o + J_m
        J_dot = m_m * cs.vertcat(
            cs.horzcat(2*(r_m[1]*v_m[1] + r_m[2]*v_m[2]), -(r_m[0]*v_m[1] + r_m[1]*v_m[0]), -(r_m[0]*v_m[2] + r_m[2]*v_m[0])),
            cs.horzcat(-(r_m[1]*v_m[0] + r_m[0]*v_m[1]), 2*(r_m[0]*v_m[0] + r_m[2]*v_m[2]), -(r_m[1]*v_m[2] + r_m[2]*v_m[1])),
            cs.horzcat(-(r_m[2]*v_m[0] + r_m[0]*v_m[2]), -(r_m[2]*v_m[1] + r_m[1]*v_m[2]), 2*(r_m[0]*v_m[0] + r_m[1]*v_m[1]))
        )

        I3 = cs.SX.eye(3)
        M11 = m_total * I3
        M12 = cs.SX.zeros(3, 3)
        M13 = m_m * R_o

        M21 = cs.SX.zeros(3, 3)
        M22 = J_total
        M23 = m_m * hat(r_m)

        M31 = R_o.T
        M32 = -hat(r_m)
        M33 = I3

        M = cs.vertcat(
            cs.horzcat(M11, M12, M13),
            cs.horzcat(M21, M22, M23),
            cs.horzcat(M31, M32, M33)
        )

        F_l = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit = unit_vec(q_i[i])
            tension_vec_W = f_i[i] * q_i_unit
            F_l += tension_vec_W
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec_W)

        b_force = F_l + m_total * g - m_m * R_o @ (
            2 * cs.cross(w_o_B, v_m) + cs.cross(w_o_B, cs.cross(w_o_B, r_m))
        )

        b_torque = (tau_l
                    - cs.cross(w_o_B, J_total @ w_o_B)
                    - J_dot @ w_o_B
                    - cs.cross(w_o_B, m_m * cs.cross(r_m, v_m)))

        b_marble = R_o.T @ g - (
            cs.cross(w_o_B, cs.cross(w_o_B, r_m)) + 2 * cs.cross(w_o_B, v_m)
        )

        b = cs.vertcat(b_force, b_torque, b_marble)

        accels = cs.solve(M, b)
        a_o = accels[0:3]
        alpha_o_B = accels[3:6]
        a_m = accels[6:9]
        quat_dot = 1 / 2 * cs.mtimes(skew_symmetric(w_o_B), q_o)
        if 0:
                right_wall_active = 0.5 * (1 + cs.tanh((r_m[0] - self.sys_config.w) / self.sys_config.eps))
                left_wall_active  = 0.5 * (1 + cs.tanh((-self.sys_config.w - r_m[0]) / self.sys_config.eps))
                def soft_pos(x): return 0.5 * (cs.sqrt(x**2 + self.sys_config.eps**2) + x)

                f_spring_x = -self.sys_config.k_wall * soft_pos(r_m[0] - self.sys_config.w) + \
                            self.sys_config.k_wall * soft_pos(-self.sys_config.w - r_m[0])

                f_damping_x = -(right_wall_active + left_wall_active) * self.sys_config.d_wall * v_m[0]

                f_wall_x = f_spring_x + f_damping_x

                right_wall_active = 0.5 * (1 + cs.tanh((r_m[1] - self.sys_config.d) / self.sys_config.eps))
                left_wall_active  = 0.5 * (1 + cs.tanh((-self.sys_config.d - r_m[1]) / self.sys_config.eps))

                f_spring_y = -self.sys_config.k_wall * soft_pos(r_m[1] - self.sys_config.d) + \
                            self.sys_config.k_wall * soft_pos(-self.sys_config.d - r_m[1])

                f_damping_y = -(right_wall_active + left_wall_active) * self.sys_config.d_wall * v_m[1]

                f_wall_y = f_spring_y + f_damping_y


        s_samples = [0.0, 0.3, 0.6, 1.0]
        inter_dis_terms = []
        dis_com = []
        obs_terms = []
        tension_f = []
        pos_di_list = []

        qi_d = []
        wi_d = []
        wi_dd = []
        for i in range(N_drones):
            q_i_unit = unit_vec(q_i[i])
            l_i = l_list[i]
            r_i_B = cs.SX(r_B_list[i])
            md_i = m_d[i]
            dot_q_i = cs.cross(w_i[i], q_i_unit)
            dot_w_i = -cs.cross(q_i_unit, F_i[i]) / (md_i * l_i)
            qi_d.append(dot_q_i)
            wi_d.append(dot_w_i)

            a_a_i = a_o + R_o @ (cs.cross(alpha_o_B, r_i_B) +
                                cs.cross(w_o_B, cs.cross(w_o_B, r_i_B)))

            radial_force_balance = (cs.dot(q_i_unit, F_i[i] + md_i*g) +
                                    md_i * l_i * cs.sumsqr(w_i[i]) -
                                    md_i * cs.dot(q_i_unit, a_a_i))

            tension_f.append(f_i[i] - radial_force_balance)

            pos_ai = p_o + R_o.T @ r_i_B
            pos_di = pos_ai + l_i * q_i_unit
            pos_di_list.append(pos_di)
            for s in s_samples:
                p_leg = pos_ai + s * l_i * q_i_unit
                dist_drone_env = self.env.get_all_distances(p_leg)
                dist_list = cs.vertsplit(dist_drone_env)
                obs_terms.extend(dist_list)
            for k in range(i + 1, N_drones):
                q_k_unit = unit_vec(q_i[k])
                l_k = l_list[k]
                r_k_B = cs.SX(r_B_list[k])
                pos_ak = p_o + R_o.T @ r_k_B
                pos_dk = pos_ak + l_k * q_k_unit
                dis_diff = cs.norm_2(pos_di - pos_dk) - cs.norm_2(r_i_B - r_k_B)
                pos_di_half = pos_ai + 0.5 * l_i * q_i_unit
                pos_dk_half = pos_ak + 0.5 * l_k * q_k_unit
                dis_diff = cs.norm_2(pos_di_half - pos_dk_half) - cs.norm_2(r_i_B - r_k_B)
                safe_dis = cs.norm_2(pos_di - pos_dk)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.norm_2(pos_di - pos_dk_half)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.norm_2(pos_di - pos_ak)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.norm_2(pos_di_half - pos_dk_half)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.norm_2(pos_di_half - pos_ak)
                inter_dis_terms.append(safe_dis)


        dot_states = [v_o, quat_dot, a_o, alpha_o_B]
        dot_states += qi_d + wi_d
        dot_states += [v_m[0]] + [v_m[1]] + [a_m[0]] + [a_m[1]]


        f_expl = cs.vertcat(*dot_states)
        model = AcadosModel()
        x_dot = cs.SX.sym('x_dot', f_expl.shape)
        model.xdot = x_dot
        model.f_expl_expr = f_expl
        model.f_impl_expr = x_dot - f_expl

        model.x = x
        model.u = u
        model.p = p
        model.name = "cuavs_marble_nmpc"

        ocp = AcadosOcp()
        ocp.model = model
        ocp.dims.N = self.N
        ocp.code_export_directory = 'c_generated_code'
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = self.T
        ocp.parameter_values = np.hstack([np.zeros(3), [1,0,0,0], np.zeros(n_p - 7)])


        if not self.obs_avoid:
            obs_terms = []

        flip_upright = 1 - 2 * (q_o[1]**2 + q_o[2]**2)

        hard_orient_terms = [flip_upright]

        order_terms = []
        for _i in range(N_drones):
            _k  = (_i + 1) % N_drones
            d_i = pos_di_list[_i] - p_o
            d_k = pos_di_list[_k] - p_o
            order_terms.append(d_i[0] * d_k[1] - d_i[1] * d_k[0])

        orient_terms = [flip_upright]

        h_inq_len = (len(inter_dis_terms) + len(dis_com) + len(obs_terms)
                     + len(hard_orient_terms) + len(order_terms)
                     + len(tension_f) + len(orient_terms))
        lh_inq = np.zeros(h_inq_len)
        uh_inq = np.zeros(h_inq_len)

        idx_s = 0
        idx_e = len(inter_dis_terms)
        lh_inq[idx_s: idx_e] = self.inter_min_dis
        uh_inq[idx_s: idx_e] = 1e6

        idx_s = idx_e
        idx_e = idx_e + len(dis_com)
        lh_inq[idx_s: idx_e] = -2e-1
        uh_inq[idx_s: idx_e] = 1e6

        idx_s = idx_e
        idx_e = idx_e + len(obs_terms)
        lh_inq[idx_s: idx_e] = self.obs_min_dis
        uh_inq[idx_s: idx_e] = 1e6

        idx_s = idx_e
        idx_e = idx_e + len(hard_orient_terms)
        lh_inq[idx_s: idx_e] = np.cos(np.pi / 4)
        uh_inq[idx_s: idx_e] = 1e6

        idx_s = idx_e
        idx_e = idx_e + len(order_terms)
        lh_inq[idx_s: idx_e] = 0.01
        uh_inq[idx_s: idx_e] = 1e6

        idx_s = idx_e
        idx_e = idx_e + len(tension_f)
        lh_inq[idx_s: idx_e] = -1e-3
        uh_inq[idx_s: idx_e] =  1e-3

        idx_s = idx_e
        idx_e = idx_e + len(orient_terms)
        lh_inq[idx_s: idx_e] = np.cos(np.pi / 6)
        uh_inq[idx_s: idx_e] = 1e6

        _all_h = inter_dis_terms + dis_com + obs_terms + hard_orient_terms + order_terms + tension_f + orient_terms
        h_inq = cs.vertcat(*_all_h) if _all_h else cs.vertcat(cs.SX())

        lb_qi = np.tile(self.qi_min, self.n)
        ub_qi =  np.tile(self.qi_max, self.n)
        lb_wi = np.tile(self.wi_min, self.n)
        ub_wi =  np.tile(self.wi_max, self.n)

        lb_pos_m = np.tile([-self.sys_config.w, -self.sys_config.d], 1)
        ub_pos_m = np.tile([ self.sys_config.w,  self.sys_config.d], 1)


        lb_wi_d = np.tile(self.wi_d_min, self.n)
        ub_wi_d = np.tile(self.wi_d_max, self.n)


        start = self.wi_s
        end   = self.wi_e + 2
        h_state = model.x[start:end]
        ocp.model.con_h_expr = cs.vertcat(h_inq, h_state)
        ocp.constraints.lh = np.concatenate([lh_inq, lb_wi, lb_pos_m])
        ocp.constraints.uh = np.concatenate([uh_inq, ub_wi, ub_pos_m])

        noslack = len(inter_dis_terms) + len(dis_com) + len(obs_terms) + len(hard_orient_terms) + len(order_terms)
        slack = end - start + len(tension_f) + len(orient_terms)
        ns_total = noslack + slack
        ocp.constraints.idxsh = np.arange(noslack, ns_total)
        ocp.constraints.lsh = np.zeros(slack)
        ocp.constraints.ush = np.zeros(slack)

        Zl_arr = 1e6 * np.ones(slack)
        Zu_arr = 1e6 * np.ones(slack)
        zl_arr = 1e3 * np.ones(slack)
        zu_arr = 1e3 * np.ones(slack)
        ocp.cost.Zl = Zl_arr
        ocp.cost.Zu = Zu_arr
        ocp.cost.zl = zl_arr
        ocp.cost.zu = zu_arr

        if self.external_cost:
            ocp.cost.cost_type = 'EXTERNAL'
            ocp.cost.cost_type_e = 'EXTERNAL'

            u = model.u
            x = model.x
            x_ref, u_ref = model.p[:nx], model.p[nx: nx+nu]
            u_pre = model.p[nx+nu: nx+nu+nu]

            delta_u = u_pre - u

            state_error = (x_ref - x)
            control_error = (u_ref - u)
            running_cost = state_error.T @ np.diag(self.q_diagonal) @ state_error
            control_cost = control_error.T @ np.diag(self.r_cost) @ control_error
            minimize_diff = 0.5 * cs.dot(delta_u, delta_u)

            diff_F = 0
            for i in range(N_drones):
                fi = f_i[i]
                qi = q_i[i]
                Fl = cs.mtimes(fi, qi)
                F_total = cs.mtimes(fi, cs.fabs(qi))
                diff_F += cs.sumsqr(Fl - F_total)
            minimize_diff_F = 0.5 * cs.dot(diff_F, diff_F)
            obs_cost = 0

            L = running_cost + control_cost + obs_cost + minimize_diff
            Le = running_cost

            model.cost_expr_ext_cost = L
            model.cost_expr_ext_cost_e = Le
        else:
            ocp.cost.cost_type = 'LINEAR_LS'
            ocp.cost.cost_type_e = 'LINEAR_LS'

            ocp.cost.W = np.diag(np.concatenate((self.q_diagonal, self.r_cost)))
            ocp.cost.W_e = np.diag(self.q_diagonal)
            terminal_cost = 1
            ocp.cost.W_e *= terminal_cost

            ocp.cost.Vx = np.zeros((ny, nx))
            ocp.cost.Vx[:nx, :nx] = np.eye(nx)
            ocp.cost.Vu = np.zeros((ny, nu))
            ocp.cost.Vu[-nu:, -nu:] = np.eye(nu)

            ocp.cost.Vx_e = np.eye(nx)


        x_ref = np.zeros(nx)
        x_ref[3] = 1
        for _i in range(N_drones):
            x_ref[13 + _i * 3 + 2] = 1
        ocp.cost.yref = np.concatenate((x_ref, np.zeros(nu)))
        ocp.cost.yref_e = x_ref

        ocp.constraints.x0 = x_ref

        ubu = np.concatenate(([self.Fi_max, self.Fi_max, self.Fi_max] * self.n, [self.fi_max] * self.n))
        lbu = np.concatenate(([self.Fi_min, self.Fi_min, self.Fi_min] * self.n, [self.fi_min] * self.n))

        ocp.constraints.lbu = lbu
        ocp.constraints.ubu = ubu
        ocp.constraints.idxbu = np.arange(nu)


        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)

    def run_simulation(self, ref_traj, stride=1):
        n_steps = int(self.total_time / self.dt )
        real_traj = []
        control_u = []
        obs_terms = []
        inter_dis_terms = []
        if_test_init = False

        pos_ref   = np.array(ref_traj["pos"])
        quat_ref  = np.array(ref_traj["quat"])
        vel_ref   = np.array(ref_traj["vel"])
        omega_ref = np.array(ref_traj["omega"])
        qi_ref    = np.array(ref_traj["qi"]).reshape(-1, 3 * self.sys_config.n)
        ti_ref    = np.array(ref_traj["ti"]).reshape(-1, self.sys_config.n)
        wi_ref    = np.zeros_like(qi_ref) * 1e-6

        pos_m_ref = np.array(ref_traj["pos_m"])
        vel_m_ref = np.array(ref_traj["vel_m"])
        extra = len(self.marble_p0) - pos_m_ref.shape[1]
        if extra > 0:
            pos_m_ref = np.hstack([pos_m_ref, np.zeros((pos_m_ref.shape[0], extra))])
            vel_m_ref = np.hstack([vel_m_ref, np.zeros((vel_m_ref.shape[0], extra))])


        load_path = np.hstack([pos_ref, quat_ref, vel_ref, omega_ref])
        s_samples = [0.0, 0.5, 1.0]
        p_0 = pos_ref[0, :].flatten()
        q_0 = quat_ref[0, :].flatten()
        q_i_o = np.array([0, 0, 1] * self.n)
        w_i_0 = np.zeros(3 * self.n)

        p_m0 = np.array(self.marble_p0)
        v_m0 = np.zeros(len(p_m0))

        x_init = np.concatenate([p_0, q_0, np.zeros(3), np.zeros(3), q_i_o, w_i_0, p_m0, v_m0])
        real_traj.append(x_init)
        f0 = np.mean(ti_ref[0, :])
        md = np.mean(self.sys_config.mdi)
        thrust_vectors = np.array([0, 0, md*9.81 + f0] * self.n)
        tensions = np.array([f0] * self.n)
        hover_ref = np.concatenate([thrust_vectors, tensions])

        time_record = []
        print("Starting Simulation...")
        for st in range(n_steps):
            i_end = min(st + self.N * stride + 1, n_steps)
            ref_pos = pos_ref    [st:i_end : stride, :].copy()
            ref_quat = quat_ref  [st:i_end : stride, :].copy()
            ref_vel = vel_ref    [st:i_end : stride, :].copy()
            ref_omega = omega_ref[st:i_end : stride, :].copy()
            ref_qi = qi_ref      [st:i_end : stride, :].copy()
            ref_wi = wi_ref      [st:i_end : stride, :].copy()
            ref_pos_m = pos_m_ref[st:i_end : stride, :].copy()
            ref_vel_m = vel_m_ref[st:i_end : stride, :].copy()

            n_available = ref_pos.shape[0]
            if n_available < self.N  + 1:
                if  abs(ref_pos[0, 0] - x_init[0]) > 0.1 or abs(ref_pos[0, 1] - x_init[1]) > 0.1:
                    print(f"Warning:current time is: {st*self.dt}\n \
                           Ref pos: {ref_pos[0, :2]}, \n \
                           Cur pos: {x_init[:2]}")
                    here = 0
                pad_len = self.N - n_available + 1
                ref_pos = np.vstack([ref_pos, np.tile(ref_pos[-1], (pad_len, 1))])
                ref_quat = np.vstack([ref_quat, np.tile([1, 0, 0, 0], (pad_len, 1))])
                ref_vel = np.vstack([ref_vel, np.zeros((pad_len, 3))])
                ref_omega = np.vstack([ref_omega, np.zeros((pad_len, 3))])
                single_step_pad = np.tile([0, 0, 1], self.n)
                full_padding = np.tile(single_step_pad, (pad_len, 1))
                ref_qi = np.vstack([ref_qi, full_padding])
                single_step_pad = np.tile([0, 0, 0], self.n)
                full_padding = np.tile(single_step_pad, (pad_len, 1))
                ref_wi = np.vstack([ref_wi, full_padding])

                ref_pos_m = np.vstack([ref_pos_m, np.tile(ref_pos_m[-1], (pad_len, 1))])
                ref_vel_m = np.vstack([ref_vel_m, np.tile(ref_vel_m[-1], (pad_len, 1))])

            state_goal = np.hstack([ref_pos, ref_quat, ref_vel, ref_omega,
                                    ref_qi, ref_wi, ref_pos_m, ref_vel_m])
            self.acados_occable_planner.set(0, "lbx", x_init)
            self.acados_occable_planner.set(0, "ubx", x_init)
            if if_test_init:
                self.test_constraints(x_init, hover_ref)

            if self.x_predict is not None:
                for i in range(self.N):
                    self.acados_occable_planner.set(i, 'x', self.x_predict[i+1])
                    u_guess = self.u_predict[i+1] if i < self.N-1 else self.u_predict[self.N-1]
                    self.acados_occable_planner.set(i, 'u', u_guess)
                    if not self.external_cost:
                        y_ref = np.hstack([state_goal[i,:], u_guess])
                        self.acados_occable_planner.set(i, 'yref', y_ref)
                    else:
                        u_pre = self.u_predict[0]
                        y_ref = np.hstack([state_goal[i,:], u_guess, u_pre])
                        self.acados_occable_planner.set(i, 'p', y_ref)
                self.acados_occable_planner.set(self.N, 'x', self.x_predict[self.N])
                if not self.external_cost:
                    y_refN = x_init
                    self.acados_occable_planner.set(self.N, 'yref', y_refN)
                else:
                    u_guess = self.u_predict[self.N-1]
                    u_pre = self.u_predict[0]
                    y_refN = np.hstack([x_init, u_guess, u_pre])
                    self.acados_occable_planner.set(self.N, 'p', y_refN)

            else:
                for i in range(self.N):
                    self.acados_occable_planner.set(i, 'x', x_init)
                    self.acados_occable_planner.set(i, 'u', hover_ref)
                    if not self.external_cost:
                        y_ref = np.hstack([state_goal[i,:], hover_ref])
                        self.acados_occable_planner.set(i, 'yref', y_ref)
                    else:
                        y_ref = np.hstack([state_goal[i,:], hover_ref, hover_ref])
                        self.acados_occable_planner.set(i, 'p', y_ref)

                self.acados_occable_planner.set(self.N, 'x', x_init)
                if not self.external_cost:
                    y_refN = x_init
                    self.acados_occable_planner.set(self.N, 'yref', y_refN)
                else:
                    y_refN = np.hstack([x_init, hover_ref, hover_ref])
                    self.acados_occable_planner.set(self.N, 'p', y_refN)
            start = timeit.default_timer()
            status = self.acados_occable_planner.solve()
            time_record.append(timeit.default_timer() - start)


            x_candidate = self.acados_occable_planner.get(1, "x")
            if not np.any(np.isnan(x_candidate)) and not np.any(np.isinf(x_candidate)):
                x_init = x_candidate
                if status not in (0, 2):
                    print(f"Warning: solver status {status} at t={st*self.dt:.3f}s (suboptimal, continuing)")
                    self.x_predict = None
            else:
                print(f"Warning: NaN state (status {status}) at t={st*self.dt:.3f}s -- holding state")
                self.x_predict = None
            load_x = 13
            x_init[3:7] = unit_quat(x_init[3:7])
            for _qi_idx in range(self.n):
                x_init[load_x + _qi_idx*3: load_x + _qi_idx*3 + 3] = unit_vec(
                    x_init[load_x + _qi_idx*3: load_x + _qi_idx*3 + 3])
            u_curr = self.acados_occable_planner.get(0, "u")

            self.check_collision(st, x_init)
            w_opt_acados = np.ndarray((self.N, len(hover_ref)))
            x_opt_acados = np.ndarray((self.N + 1, len(x_init)))
            x_opt_acados[0, :] = self.acados_occable_planner.get(0, "x")

            for i in range(self.N):
                w_opt_acados[i, :] = self.acados_occable_planner.get(i, "u")
                x_opt_acados[i + 1, :] = self.acados_occable_planner.get(i + 1, "x")
                x_opt_acados[i + 1, 3:7] = unit_quat(x_opt_acados[i + 1, 3:7])
                for _qi_idx in range(self.n):
                    x_opt_acados[i + 1, load_x + _qi_idx*3: load_x + _qi_idx*3 + 3] = unit_vec(
                        x_opt_acados[i + 1, load_x + _qi_idx*3: load_x + _qi_idx*3 + 3])

            self.x_predict = x_opt_acados.copy()
            self.u_predict = w_opt_acados.copy()

            control_u.append(u_curr)
            real_traj.append(x_init)

        print("Finished Simulation...")
        print("average estimation time is {:.5f}".format(np.array(time_record).mean()))
        print("max estimation time is {:.5f}".format(np.array(time_record).max()))
        print("min estimation time is {:.5f}".format(np.array(time_record).min()))
        control_u.append(u_curr)

        real_traj = np.array(real_traj)
        control_u = np.array(control_u)

        return real_traj, control_u

    def check_collision(self, st, state):


        p_o = state[0:3]
        R_o   = q_to_rot_mat(state[3:7])
        qi       = state[13: 13 + 3*self.n].reshape(-1, 3)
        s_samples = [0, 0.3, 0.6, 1]
        drone_pos = np.zeros((3, 3))
        obs_terms = []
        inter_dis_terms = []
        for i in range(self.n):
            r_i_B = np.array(self.sys_config.ri_B[i,:])
            l_i = self.sys_config.l_i[i]

            qi_ = unit_vec(qi[i])
            pos_ai = p_o + R_o.T @ r_i_B
            pos_di = pos_ai + l_i * qi_
            for s in s_samples:
                p_leg = pos_ai + s * l_i * qi_
                dist_drone_env = self.env.get_all_distances(p_leg)
                obs_terms.extend(dist_drone_env)
            for k in range(i + 1, self.n):
                q_k_ = unit_vec(qi[k])
                l_k = self.sys_config.l_i[k]
                r_k_B = np.array(self.sys_config.ri_B[k,:])
                pos_ak = p_o + R_o.T @ r_k_B
                pos_dk = pos_ak + l_k * q_k_
                dis_diff = np.linalg.norm(pos_di - pos_dk) - np.linalg.norm(r_i_B - r_k_B)
                pos_di_half = pos_ai + 0.5 * l_i * qi_
                pos_dk_half = pos_ak + 0.5 * l_k * q_k_
                dis_diff = np.linalg.norm(pos_di_half - pos_dk_half) - np.linalg.norm(r_i_B - r_k_B)
                safe_dis = np.linalg.norm(pos_di - pos_dk)
                inter_dis_terms.append(safe_dis)
                safe_dis = np.linalg.norm(pos_di_half - pos_dk_half)
                inter_dis_terms.append(safe_dis)
                safe_dis = np.linalg.norm(pos_di_half - r_k_B)
                inter_dis_terms.append(safe_dis)
                safe_dis = np.linalg.norm(pos_dk_half - r_i_B)
                inter_dis_terms.append(safe_dis)


    def test_constraints(self, init_x, init_u):

        p_o   = init_x[0: 3]
        q_o   = init_x[3: 7]
        R_o = q_to_rot_mat(q_o)
        v_o   = init_x[7: 10]
        w_o_B = init_x[10: 13]
        q_i   = init_x[13: 13 + 3*self.n]
        w_i   = init_x[13 + 3*self.n: 13 + 6*self.n]

        F_drones   = init_u[:self.n*3]
        f_i = init_u[self.n*3:]
        F_total_W  = np.zeros(3,)
        M_total_B  = np.zeros(3,)
        g = np.array([0, 0, -9.81])
        F_total_W = np.zeros(3)
        M_total_B = np.zeros(3)

        q_units = []
        for i in range(self.n):
            q_u = unit_vec(q_i[i*3: i*3 +3])
            q_units.append(q_u)

            tension_vec_W = f_i[i] * q_u
            F_total_W += tension_vec_W

            r_i_B = np.array(self.ri_B[i])
            M_total_B += np.cross(r_i_B, R_o.T @ tension_vec_W)

        a_o = F_total_W / self.sys_config.mo + g

        Jo = self.sys_config.Jo_mat
        alpha_o_B = np.linalg.inv(Jo) @ (M_total_B - np.cross(w_o_B, Jo @ w_o_B))

        tension_constraints = []

        for i in range(self.n):
            q_u = q_units[i]
            w_i_ = w_i[i*3 : i*3+3]
            F_drone_i = F_drones[i*3 : i*3+3]
            r_i_B = np.array(self.ri_B[i])
            md_i = self.sys_config.mdi[i]
            l_i = self.l_i[i]

            accel_rot = np.cross(alpha_o_B, r_i_B) + np.cross(w_o_B, np.cross(w_o_B, r_i_B))
            a_a_i = a_o + R_o @ accel_rot

            ext_projected = np.dot(q_u, F_drone_i + md_i * g)
            centripetal = md_i * l_i * np.sum(w_i_**2)
            inertial_coupling = md_i * np.dot(q_u, a_a_i)

            radial_force_balance = ext_projected + centripetal - inertial_coupling
            tension_constraints.append(f_i[i] - radial_force_balance)
        print(f"radial_force_balance is {radial_force_balance}")
        print(f"tension_constraints is {tension_constraints}")
        return np.array(tension_constraints)
    def vilize_planner_results(self, control_u, cable_x, load_path):


        qis, wis, dwis, ddwis, path_drone, path_pa, theta, phi = self.get_cable_trajectory(control_u, cable_x, load_path)
        self.visualize_results(load_path, load_path, qis, wis, dwis, ddwis, [], path_drone, path_pa, theta, phi)

    def inverse_cable_trajectory(self, qis, wis, dwis, ddwis):
        n_steps = qis.shape[0]
        cable_x = []
        ddd_theta_phi = []
        for i in range(self.n):
            qi   = qis[i*3   : i*3+3]
            wi   = wis[i*3   : i*3+3]
            dwi  = dwis[i*3  : i*3+3]
            ddwi = ddwis[i*3 : i*3+3]
            theta, phi, d_theta, d_phi, dd_theta, dd_phi, ddd_theta, ddd_phi  = \
                    self.inverse_kinematics_swapped(qi, wi, dwi, ddwi)

            cable_x.append([theta, phi, d_theta, d_phi, dd_theta, dd_phi])
            ddd_theta_phi.append([ddd_theta, ddd_phi])

        cable_x = np.array(cable_x).reshape(-1,)
        return  self.normalize_angles(cable_x), np.array(ddd_theta_phi)

    def get_drone_trajectory(self, cable_x):
        cable_x = np.array(cable_x)
        n_steps = cable_x.shape[0]-1
        r_attach = self.ri_B
        l_cable = self.l_i
        theta = []
        phi = []
        euler = []
        path_drone = []
        path_pa = []
        dis_d2o = []
        dis_a2o = []
        for t in range(n_steps):
            path_pa_ = []
            path_drone_ = []
            theta_ = []
            phi_ = []
            quat_ = cable_x[t, 3:7]
            load_R = q_to_rot_mat(np.array(quat_))
            euler_ = quaternion_to_euler(quat_)
            pa = cable_x[t, 0:3]
            for i in range(self.n):
                qi = unit_vec(cable_x[t, 13 + i*3: 13 + i*3 +3])
                phii = np.arccos(np.clip(qi[2], -1.0, 1.0))
                thetai = np.arctan2(qi[1], qi[0])
                pa_i = pa + load_R @ r_attach[i]
                p_drone_i = pa_i + l_cable[i] * qi
                dist_drone_env_ = self.env.get_all_distances(p_drone_i)
                dist_load_env_ = self.env.get_all_distances(pa_i)

                theta_.extend([thetai])
                phi_.extend([phii])
                path_drone_.extend(p_drone_i)
                path_pa_.extend(pa_i)

            theta.append(theta_)
            phi.append(phi_)
            euler.append(euler_)
            path_drone.append(path_drone_)
            path_pa.append(path_pa_)
            dis_d2o.append(dist_drone_env_)
            dis_a2o.append(dist_load_env_)
        return  np.array(path_drone), np.array(path_pa), np.array(theta), np.array(phi), \
                np.array(euler), np.array(dis_d2o), np.array(dis_a2o)

    def get_cable_trajectory_q(self, cable_x, load_path):
        cable_x = np.array(cable_x)
        load_path = np.array(load_path)
        n_steps = cable_x.shape[0]-1
        r_attach = self.ri_B
        l_cable = self.l_i
        theta = []
        phi = []
        path_drone = []
        path_pa = []
        for t in range(n_steps):
            path_pa_ = []
            path_drone_ = []
            theta_ = []
            phi_ = []
            for i in range(self.n):
                qi = unit_vec(cable_x[t, i*3: i*3 +3])
                phii = np.arccos(np.clip(qi[2], -1.0, 1.0))
                thetai = np.arctan2(qi[1], qi[0])
                pa = load_path[t, 0:3]
                qw, qx, qy, qz = load_path[t, 3], load_path[t, 4], load_path[t, 5], load_path[t, 6]
                load_R = q_to_rot_mat(np.array([qw, qx, qy, qz]))
                pa_i = pa + load_R @ r_attach[i]
                p_drone_i = pa_i - l_cable[i] * qi
                dist_drone_env = self.env.get_all_distances(p_drone_i)
                dist_load_env = self.env.get_all_distances(pa_i)

                theta_.extend([thetai])
                phi_.extend([phii])
                path_drone_.extend(p_drone_i)
                path_pa_.extend(pa_i)

            theta.append(theta_)
            phi.append(phi_)
            path_drone.append(path_drone_)
            path_pa.append(path_pa_)
        return  np.array(path_drone), np.array(path_pa), np.array(theta), np.array(phi)

    def get_cable_trajectory(self, control_u, cable_x, load_path):
        control_u = np.array(control_u)
        cable_x = np.array(cable_x)
        load_path = np.array(load_path)
        n_steps = cable_x.shape[0]-1
        r_attach = self.ri_B
        l_cable = self.l_i
        theta = []
        phi = []
        qis = []
        wis = []
        dwis = []
        ddwis = []
        path_drone = []
        path_pa = []
        for t in range(n_steps):
            theta_ = []
            phi_ = []
            qis_ = []
            wis_ = []
            dwis_ = []
            ddwis_ = []
            path_drone_ = []
            path_pa_ = []
            for i in range(self.n):
                th   = cable_x[t, i*6]
                ph   = cable_x[t, i*6+1]
                dth  = cable_x[t, i*6+2]
                dph  = cable_x[t, i*6+3]
                ddth = cable_x[t, i*6+4]
                ddph = cable_x[t, i*6+5]

                dddth = control_u[t, i*2]
                dddph = control_u[t, i*2+1]
                qi, wi, dwi, ddwi = self.forward_kinematics_swapped(th, ph, dth, dph, ddth, ddph, dddth, dddph)
                pa = load_path[t, 0:3]
                qw, qx, qy, qz = load_path[t, 3], load_path[t, 4], load_path[t, 5], load_path[t, 6]
                load_R = q_to_rot_mat(np.array([qw, qx, qy, qz]))
                pa_i = pa + load_R @ r_attach[i]
                p_drone_i = pa_i - l_cable[i] * qi
                dist_drone_env = self.env.get_all_distances(p_drone_i)
                dist_load_env = self.env.get_all_distances(pa_i)

                theta_.extend([th])
                phi_.extend([ph])
                qis_.extend(qi)
                wis_.extend(wi)
                dwis_.extend(dwi)
                ddwis_.extend(ddwi)
                path_drone_.extend(p_drone_i)
                path_pa_.extend(pa_i)

            theta.append(theta_)
            phi.append(phi_)
            qis.append(qis_)
            wis.append(wis_)
            dwis.append(dwis_)
            ddwis.append(ddwis_)
            path_drone.append(path_drone_)
            path_pa.append(path_pa_)
        return  np.array(qis), np.array(wis), np.array(dwis), np.array(ddwis), np.array(path_drone), np.array(path_pa), np.array(theta), np.array(phi)


    def run_cable_planner(self, reference=None, x_curr=None, u_goal=None, dt=0.05):
        if x_curr is None:
            x_curr = np.array([0, self.phi_init, 0, 0, 0, 0] * 3)
        if u_goal is None:
            u_goal = np.zeros((self.N + 1, self.n * 3))
        x_init = np.stack(x_curr)
        self.acados_occable_planner.set(0, "lbx", x_init)
        self.acados_occable_planner.set(0, "ubx", x_init)

        load_path_planner = reference[:, 0:13]
        state_goal        = reference[:, 13: 13 +  self.cable_nx]


        if self.x_predict is not None:
            for i in range(self.N):
                self.acados_occable_planner.set(i, 'x', self.x_predict[i+1])
                u_guess = self.u_predict[i+1] if i < self.N-1 else self.u_predict[self.N-1]
                self.acados_occable_planner.set(i, 'u', u_guess)
                if not self.external_cost:
                        y_ref = np.hstack([state_goal[i,:], u_guess])
                        self.acados_occable_planner.set(i, 'yref', y_ref)

                lp_u= np.hstack([load_path_planner[i], self.u_predict[i]])
                self.acados_occable_planner.set(i, "p", lp_u)
            self.acados_occable_planner.set(self.N, 'x', self.x_predict[self.N])
            lp_u_terminal = np.hstack([load_path_planner[self.N-1], u_guess])
            self.acados_occable_planner.set(self.N, "p", lp_u_terminal)
            if not self.external_cost:
                y_refN = np.array(state_goal[self.N,:])
                self.acados_occable_planner.set(self.N, 'yref', y_refN)

        else:
            for i in range(self.N):
                self.acados_occable_planner.set(i, 'x', x_init)
                self.acados_occable_planner.set(i, 'u', np.zeros(self.cable_nu))
                if not self.external_cost:
                    y_ref = np.hstack([state_goal[i,:], u_goal[i, :]])
                    self.acados_occable_planner.set(i, 'yref', y_ref)

                lp_u= np.hstack([load_path_planner[i], np.zeros(self.cable_nu)])
                self.acados_occable_planner.set(i, "p", lp_u)
            self.acados_occable_planner.set(self.N, 'x', x_init)
            if not self.external_cost:
                y_refN = np.hstack([state_goal[self.N,:]])
                self.acados_occable_planner.set(self.N, 'yref', y_refN)

        self.acados_occable_planner.solve()
        status = self.acados_occable_planner.get_status()
        if status != 0:
            print(f"Solver failed with status {status}. Resetting solver...")

        x_init = self.acados_occable_planner.get(1, "x")
        x_init[0:3] = unit_vec(x_init[0:3])
        x_init[3:6] = unit_vec(x_init[3:6])
        x_init[6:9] = unit_vec(x_init[6:9])
        u_curr = self.acados_occable_planner.get(0, "u")
        w_opt_acados = np.ndarray((self.N, self.cable_nu))
        x_opt_acados = np.ndarray((self.N + 1, len(x_init)))
        x_opt_acados[0, :] = self.acados_occable_planner.get(0, "x")

        theta = np.ndarray((self.N + 1, self.n))
        phi = np.ndarray((self.N + 1, self.n))
        theta[0, 0] = np.arctan2(x_opt_acados[0, 0:3][1], x_opt_acados[0, 0:3][0])
        theta[0, 1] = np.arctan2(x_opt_acados[0, 3:6][1], x_opt_acados[0, 3:6][0])
        theta[0, 2] = np.arctan2(x_opt_acados[0, 6:9][1], x_opt_acados[0, 6:9][0])
        phi[0, 0] = np.arccos(np.clip(x_opt_acados[0, 0:3][2], -1.0, 1.0))
        phi[0, 1] = np.arccos(np.clip(x_opt_acados[0, 3:6][2], -1.0, 1.0))
        phi[0, 2] = np.arccos(np.clip(x_opt_acados[0, 6:9][2], -1.0, 1.0))

        for i in range(self.N):
            w_opt_acados[i, :] = self.acados_occable_planner.get(i, "u")
            x_opt_acados[i + 1, :] = self.acados_occable_planner.get(i + 1, "x")
            x_opt_acados[i + 1, 0:3] = unit_vec(x_opt_acados[i + 1, 0:3])
            x_opt_acados[i + 1, 3:6] = unit_vec(x_opt_acados[i + 1, 3:6])
            x_opt_acados[i + 1, 6:9] = unit_vec(x_opt_acados[i + 1, 6:9])
            theta[i+1, 0] = np.arctan2(x_opt_acados[i + 1, 0:3][1], x_opt_acados[i + 1, 0:3][0])
            theta[i+1, 1] = np.arctan2(x_opt_acados[i + 1, 3:6][1], x_opt_acados[i + 1, 3:6][0])
            theta[i+1, 2] = np.arctan2(x_opt_acados[i + 1, 6:9][1], x_opt_acados[i + 1, 6:9][0])
            phi[i+1, 0] = np.arccos(np.clip(x_opt_acados[i + 1, 0:3][2], -1.0, 1.0))
            phi[i+1, 1] = np.arccos(np.clip(x_opt_acados[i + 1, 3:6][2], -1.0, 1.0))
            phi[i+1, 2] = np.arccos(np.clip(x_opt_acados[i + 1, 6:9][2], -1.0, 1.0))

        self.x_predict = x_opt_acados.copy()
        self.u_predict = w_opt_acados.copy()
        return x_opt_acados[:, 0:self.qi_e], x_opt_acados[:, self.wi_s:self.wi_e], x_opt_acados[:, self.wi_d_s:self.wi_d_e],x_opt_acados[:, self.wi_dd_s:self.wi_dd_e], theta, phi, w_opt_acados
        return qis, wis, dwis, ddwis, theta, phi, w_opt_acados

def visualize_results(sys_config, real_traj, ref_traj):

    sim_results = np.array(real_traj["sim_results"])
    u_data = np.array(real_traj["sim_u"])
    pos     = np.array(sim_results[:, 0:  3])
    quat    = np.array(sim_results[:, 3:  7])
    vel     = np.array(sim_results[:, 7:  10])
    omega   = np.array(sim_results[:, 10: 13])
    _n      = sys_config.n
    qis     = np.array(sim_results[:, 13:          13 + 3*_n])
    wis     = np.array(sim_results[:, 13 + 3*_n:   13 + 6*_n])
    pos_m   = np.array(sim_results[:, 13 + 6*_n:   13 + 6*_n + 2])
    vel_m   = np.array(sim_results[:, 13 + 6*_n+2: 13 + 6*_n + 4])
    F_i     = np.array(u_data[:, 0:      3*_n])
    f_i     = np.array(u_data[:, 3*_n:])

    path_drone = np.array(real_traj["path_drone"])
    path_pa    = np.array(real_traj["path_pa"])
    euler      = np.array(real_traj["euler"]) * 180 / np.pi
    theta      = np.array(real_traj["theta"])
    phi        = np.array(real_traj["phi"])
    dis_d2o    = np.array(real_traj["dis_d2o"])
    dis_a2o    = np.array(real_traj["dis_a2o"])

    line_style = ['-', '--', '-.', ':', '.']
    color_style = ['r', 'g', 'b', 'm', 'c']


    def plot_load(ax, x, names, lables, style_idx=0):
        for j in range(3):
            ax.plot(t, x[:, j], label=f'{names}_{lables[j]}',
                    color=color_style[j], linestyle=line_style[style_idx])

    pos_ref = np.array(ref_traj["pos"])
    euler_ref = np.array(ref_traj["euler"]) * 180 / np.pi
    vel_ref = np.array(ref_traj["vel"])
    omega_ref = np.array(ref_traj["omega"])
    acce_ref = np.array(ref_traj["acc"])
    qi_ref = np.array(ref_traj["qi"])
    ti_ref = np.array(ref_traj["ti"])

    pos_m_ref = np.array(ref_traj["pos_m"])
    vel_m_ref = np.array(ref_traj["vel_m"])

    len_ = pos.shape[0]
    if pos_ref.shape[0] < len_:
        len_ = pos_ref.shape[0]

    t = np.linspace(0, len_*sys_config.dt, len_)
    real = [pos[:len_, :],     pos_m[:len_, :],     vel[:len_, :],     vel_m[:len_, :],     euler[:len_, :],     omega[:len_, :]]
    ref  = [pos_ref[:len_, :], pos_m_ref[:len_, :], vel_ref[:len_, :], vel_m_ref[:len_, :], euler_ref[:len_, :], omega_ref[:len_, :]]

    fig = plt.figure(figsize=(16, 9))
    vars_name = ['pos', 'pos_m', 'vel', 'vel_m', 'euler', 'omega']
    lables = ['x','y','z']
    x_lable = 'Time [s]'
    lf = [1, 3, 5, 7, 9]
    ri = [2, 4, 6, 8, 10]

    rotations = R.from_quat(quat[:len_, :])
    for i in range(5):
        ax = fig.add_subplot(5, 2, lf[i])

        if i == 1:
            rm_B = pos_m[:len_, :]
            ax.plot(t, rm_B[:, 0], label=f'r_m_x', linestyle='-', color=color_style[0])
            ax.plot(t, rm_B[:, 1], label=f'r_m_y', linestyle='-', color=color_style[1])
        elif i == 3:
            rm_B = vel_m[:len_, :]
            ax.plot(t, rm_B[:, 0], label=f'v_m_x', linestyle='-', color=color_style[0])
            ax.plot(t, rm_B[:, 1], label=f'v_m_y', linestyle='-', color=color_style[1])
        else:
            x = real[i]
            plot_load(ax, x, vars_name[i], lables)

        if i == 0:
            rm_B = pos_m[:len_, :]
            z_zeros = np.zeros((rm_B.shape[0], 1))
            rm_B_3d = np.hstack([rm_B, z_zeros])
            rm_W = rotations.apply(rm_B_3d)
            p_m = pos[:len_, :] + rm_W
            ax.plot(t, p_m[:, 0], label=f'pos_m_x', linestyle='--', color=color_style[0])
            ax.plot(t, p_m[:, 1], label=f'pos_m_y', linestyle='--', color=color_style[1])
        if i == 4:
            acc_ref = acce_ref[:len_, :]
            plot_load(ax, acc_ref, 'acc_ref', lables, style_idx=1)

        ax.set_xlabel(x_lable)
        ax.legend()

        ax = fig.add_subplot(5, 2, ri[i])

        if i == 1:
            rm_B = pos_m_ref[:len_, :]
            ax.plot(t, rm_B[:, 0], label=f'r_m_x', linestyle='-', color=color_style[0])
            ax.plot(t, rm_B[:, 1], label=f'r_m_y', linestyle='-', color=color_style[1])
        elif i == 3:
            vm_B = vel_m_ref[:len_, :]
            ax.plot(t, vm_B[:, 0], label=f'v_m_x', linestyle='-', color=color_style[0])
            ax.plot(t, vm_B[:, 1], label=f'v_m_y', linestyle='-', color=color_style[1])
        else:
            x = ref[i]
            plot_load(ax, x, f'{vars_name[i]}_ref', lables)

        ax.legend()

    fig = plt.figure(figsize=(20, 14))
    lables = ['x', 'y', 'z']
    for i in range(sys_config.n):
        ax = fig.add_subplot(sys_config.n, 5, i*5+1)
        ax.plot(theta[:, i]*sys_config.l_i[i], label=f'theta_{i}', linestyle=line_style[0])
        ax.plot(phi[:, i]*sys_config.l_i[i], label=f'phi_{i}', linestyle=line_style[1])
        ax.legend()

        ax = fig.add_subplot(sys_config.n, 5, i*5+2)
        ax.plot(qis[:, i*3 + 0], label=f'qi_{i}x', linestyle=line_style[0])
        ax.plot(qis[:, i*3 + 1], label=f'qi_{i}y', linestyle=line_style[1])
        ax.plot(qis[:, i*3 + 2], label=f'qi_{i}z', linestyle=line_style[2])
        ax.legend()
        ax = fig.add_subplot(sys_config.n, 5, i*5+3)
        ax.plot(wis[:, i*3 + 0], label=f'wi_{i}x', linestyle=line_style[0])
        ax.plot(wis[:, i*3 + 1], label=f'wi_{i}y', linestyle=line_style[1])
        ax.plot(wis[:, i*3 + 2], label=f'wi_{i}z', linestyle=line_style[2])
        ax.legend()

        ax = fig.add_subplot(sys_config.n, 5, i*5+4)
        ax.plot(path_pa[:, i*3 + 0], label=f'Attch_{i}x', linestyle=line_style[0])
        ax.plot(path_pa[:, i*3 + 1], label=f'Attch_{i}y', linestyle=line_style[1])
        ax.plot(path_pa[:, i*3 + 2], label=f'Attch_{i}z', linestyle=line_style[2])
        ax.legend()
        ax = fig.add_subplot(sys_config.n, 5, i*5+5)
        ax.plot(path_drone[:, i*3 + 0], label=f'Drone_{i}x', linestyle=line_style[0])
        ax.plot(path_drone[:, i*3 + 1], label=f'Drone_{i}y', linestyle=line_style[1])
        ax.plot(path_drone[:, i*3 + 2], label=f'Drone_{i}z', linestyle=line_style[2])
        ax.legend()

    fig = plt.figure(figsize=(16, 9))
    lables = ['x', 'y', 'z']
    t = np.linspace(0, F_i.shape[0]*sys_config.dt, F_i.shape[0])

    qi = qis.reshape(-1, sys_config.n, 3)
    Fl = np.einsum('nm,nmj->nj', f_i, qi)

    qi_norm = np.abs(qi)
    F_total = np.einsum('nm,nmj->nj', f_i, qi_norm)

    _n = sys_config.n
    for i in range(_n):
        ax = fig.add_subplot(_n, 3, i*3+1)
        ax.plot(t, F_i[:, i*3],     label=f'F_{i}x', linestyle=line_style[0])
        ax.plot(t, F_i[:, i*3 + 1], label=f'F_{i}y', linestyle=line_style[1])
        ax.plot(t, F_i[:, i*3 + 2], label=f'F_{i}z', linestyle=line_style[2])
        ax.set_xlabel(x_lable)
        ax.legend()

        ax = fig.add_subplot(_n, 3, i*3+2)
        ax.plot(t, f_i[:, i], label=f'f_{i}', linestyle=line_style[0])
        ax.set_xlabel(x_lable)
        ax.legend()

        ax = fig.add_subplot(_n, 3, i*3+3)
        if i < 3:
            ax.plot(t, Fl[:, i],      label=f'F_{lables[i]}',       linestyle=line_style[0])
            ax.plot(t, F_total[:, i], label=f'F_total_{lables[i]}', linestyle=line_style[1])
        ax.set_xlabel(x_lable)
        ax.legend()


def get_ref_traj(sys_config, traj_num, point_down=False, filename="data/ref_traj_point_up.npz"):
    try:
        print("Load Ref Simulation...")
        ref_traj = np.load(filename)
    except:
        print("Generate Ref Simulation...")
        pos_ref, quat_ref, vel_ref, omega_ref, qi_ref, ti_ref, acc_ref, omegadot_ref, eulers = \
        createTrajectory(sys_config.total_time, sys_config.dt, sys_config, traj_num,
                         filename=filename, point_down=False)
        ref_traj = np.load(filename)
    return ref_traj

def get_gains():
    n = 4
    R_pos = np.array([200, 200, 500]) * 20
    R_quat = np.array([2000, 2000, 2000, 2000])
    R_vel = np.array([100, 100, 200])
    R_omega = np.array([50, 50, 50])
    R_qi = np.array([100, 100, 100] * n)
    R_wi = np.array([50, 50, 50] * n)

    R_pos_m = np.array([6000, 6000])
    R_vel_m = np.array([1000, 1000])


    Q_Fi = 0.01 * np.ones(n * 3)
    Q_fi = 0.01 * np.ones(n)

    controller_Q = np.hstack([R_pos, R_quat, R_vel, R_omega, R_qi, R_wi, R_pos_m, R_vel_m])
    controller_R = np.hstack([Q_Fi, Q_fi])

    return controller_Q, controller_R

if __name__ == "__main__":
    t_horizon = 1
    n_nodes = 50
    total_time_sim = 60
    traj_num = 0
    controller_Q, controller_R = get_gains()
    sys_config = system_config(t_horizon=t_horizon, n_nodes=n_nodes, total_time_sim=total_time_sim,)
    ref_traj_file = "data/ref_traj_point_up_ax.npz"
    ref_traj = get_ref_traj(sys_config, traj_num=traj_num, filename=ref_traj_file)

    sim_data_file = "data/marble_simulation_data_no_obs_ax_long.npz"
    if_run_simulator = True
    if if_run_simulator:
        controller = Cuavs_Load_Controller(sys_config=sys_config, t_horizon=t_horizon,
                                       n_nodes=n_nodes, total_time_sim=total_time_sim,
                                       q_cost=controller_Q, r_cost=controller_R)

        sim_results, sim_u = controller.run_simulation(ref_traj)
        path_drone, path_pa, theta, phi, euler, dis_d2o, dis_a2o = controller.get_drone_trajectory(sim_results)
        np.savez_compressed(
            sim_data_file,
            sim_results=sim_results,
            sim_u=sim_u,
            path_drone=path_drone, path_pa=path_pa, euler=euler,
            theta=theta, phi=phi, dis_d2o=dis_d2o, dis_a2o=dis_a2o
            )
        sim_data = np.load(sim_data_file)
    else:
        try:
            print(" Simulation data...")
            sim_data = np.load(sim_data_file)
        except:
            print("No previous data has been found...")
            print("Please run the simulation first\!\!\!")
    if_plot = True
    if if_plot and sim_data is not None:
        visualize_results(sys_config, sim_data, ref_traj)
        _ani = visualize_environment(sys_config, sim_data=sim_data,
                                ref_traj=ref_traj,
                            point_down=False, plot_marble=True, if_plot_env=True)
    plt.show()
