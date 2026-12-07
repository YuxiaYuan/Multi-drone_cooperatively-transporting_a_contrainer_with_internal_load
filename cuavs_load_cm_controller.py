import os
import numpy as np
import timeit
import matplotlib.pyplot as plt
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import casadi as cs
import cuavs_utils as cuavs_utils
from env_config import setup_the_world
import tqdm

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
g = 9.81

CASE2_GAIN_PROFILES = {
    # Recommended compromise: stronger payload attitude regulation and milder
    # slosh penalties than the original setting.
    "balanced": dict(quat=4000.0, omega=100.0,
                     modal_pos=(75.0, 75.0, 1.0),
                     modal_vel=(15.0, 15.0, 1.0), ks=1.0),
    "legacy": dict(quat=2000.0, omega=50.0,
                   modal_pos=(100.0, 100.0, 1.0),
                   modal_vel=(20.0, 20.0, 1.0), ks=1.5),
    "aggressive": dict(quat=2000.0, omega=50.0,
                       modal_pos=(150.0, 150.0, 1.0),
                       modal_vel=(30.0, 30.0, 1.0), ks=2.0),
}

def outer_vec(a, b):
    return cs.mtimes(a, b.T)   # 3x3 outer product


class system_config:
    def __init__(self, t_horizon=1, n_nodes=20, total_time_sim=60,
                 N_drones=3, sloth_mode=1, suppress_slosh=True,
                 hover_duration=0.0, decel_duration=2.0,
                 case2_gain_profile="balanced"):
        self.total_time = total_time_sim
        self.T = t_horizon
        self.N = n_nodes
        self.dt = self.T / self.N
        self.hover_duration = float(hover_duration)
        self.decel_duration = float(decel_duration)
        self.env = setup_the_world()

        self.sloth_mode = sloth_mode
        self.suppress_slosh = bool(suppress_slosh)
        if case2_gain_profile not in CASE2_GAIN_PROFILES:
            raise ValueError(
                f"Unknown Case-2 gain profile: {case2_gain_profile}"
            )
        self.case2_gain_profile = case2_gain_profile
        self.if_obstacle = False
        self.g = -9.81
        self.g_vec = np.array([0.0, 0.0, -9.81])

        # ---------- paras for drones ------------
        self.n = N_drones
        self.Jd = np.array([.03, .03, .06])
        self.Jd_mat = np.diag(self.Jd)
        self.md = 1.0
        self.m_i = np.array([self.md] * N_drones)  # mass of each drone
        self.Jdi = np.tile(self.Jd, self.n)
        self.Jdi_mat = np.tile(self.Jd_mat, self.n)

        self.pos_d = np.zeros((3,))
        self.vel_d = np.zeros((3,))
        self.quat_d = np.array([1., 0., 0., 0.])
        self.R_d = cuavs_utils.q_to_rot_mat(self.quat_d)
        self.omega_d = np.zeros((3,))
        self.drone_state = np.hstack([self.pos_d, self.quat_d, self.vel_d, self.omega_d])
        self.drone_x = 13
        self.drone_state_num = 4

        # ---------- paras for cables ------------
        if self.n == 3:
            self.ri_B = np.array([
                [ 0.5,  0.0, 0.0],
                [-0.25,  0.5, 0.0],
                [-0.25, -0.5, 0.0]
            ])
        if self.n == 4:
            self.ri_B = np.array([
                [ 0.5,  0.0, 0.0],
                [ 0.0,  0.5, 0.0],
                [-0.5,  0.0, 0.0],
                [ 0.0, -0.5, 0.0]
            ])

        self.load_E = [0.5, 0.5, 0.5]
        self.w, self.d, self.h = self.load_E
        self.r_max = np.max(np.linalg.norm(self.ri_B, axis=1))
        self.cable_r = 0.1
        self.cable_l = 1.0
        self.l_i = np.array([self.cable_l] * N_drones)  # length of each cable


        # ---------- paras for load ------------
        # Jo_mat always denotes the inertia of the rigid payload portion about
        # the payload reference point.  The moving marble/modal masses are
        # added by the coupled dynamics and must not be counted here again.
        self.Jo_container = np.array([.03, .03, .06])
        self.Jo_container_mat = np.diag(self.Jo_container)
        self.Jo_stationary_mat = np.zeros((3, 3))
        self.Jo_mat = self.Jo_container_mat.copy()
        self.Jo = np.diag(self.Jo_mat).copy()
        self.mo = 1.0

        self.pos_l = np.zeros((3,))
        self.vel_l = np.zeros((3,))
        self.quat_l = np.array([1., 0., 0., 0.])
        self.R_l = cuavs_utils.q_to_rot_mat(self.quat_l)
        self.omega_l = np.zeros((3,))

        self.load_x = 13
        self.load_state_num = 4

        ## --------- internal load ---------
        if self.sloth_mode == 1: # for solid internal load
            self.mm = 0.1
            self.k_wall = 500
            self.d_wall = 2 * cs.sqrt(self.mm * self.k_wall) * 1.0
            self.eps = 0.005
            self.pos_rm = np.zeros((3,))
            self.vel_vm = [0.0, 0.0]

        if self.sloth_mode == 2: # for liquid internal load
            # The equivalent-pendulum model is a small-angle liquid model.  A
            # full rotation represents an inverted liquid surface and is not a
            # physical slosh state.
            self.slosh_max_tilt_deg = 60.0
            self.pendulums, self.m_fixed = self.build_pendulum_set(
                        N_SLOSH, FILL_LEVEL, box_half_width=0.5, m_fluid=1.0,
                        tank_geometry=TANK_GEOMETRY, aspect_y_over_x=TANK_ASPECT_Y_OVER_X)

            pivot_heights = self.compute_pivot_heights(
                self.pendulums, FILL_LEVEL, box_half_width=0.5,
                tank_geometry=TANK_GEOMETRY)
            for pendulum, pivot_height in zip(self.pendulums, pivot_heights):
                pendulum['h'] = pivot_height

            # The non-sloshing liquid fraction moves rigidly with the tank.
            # Approximate its centroidal inertia by the inertia of the filled
            # tank volume, scaled to m_fixed.  The liquid COM is the reference
            # used for the modal pivot offsets, so no parallel-axis shift is
            # required here.
            self.Jo_stationary_mat = self.compute_stationary_liquid_inertia(
                self.m_fixed, FILL_LEVEL, box_half_width=0.5,
                tank_geometry=TANK_GEOMETRY,
                aspect_y_over_x=TANK_ASPECT_Y_OVER_X)
            self.Jo_mat = self.Jo_container_mat + self.Jo_stationary_mat
            self.Jo = np.diag(self.Jo_mat).copy()

            print(f'Built {len(self.pendulums)} pendulums:')
            for p in self.pendulums:
                print(f'  {p["tag"]:<14s}  l={p["l"]:.4f} m  '
                    f'w_n={p["omega_n"]:.3f} rad/s  '
                    f'T={2*np.pi/p["omega_n"]:.3f} s  '
                    f'm={p["m"]:.4f} kg  axis={p["axis"]}  '
                    f'h={p["h"]:+.4f} m')
            print(f'  m_fixed = {self.m_fixed:.4f} kg')
            print(f'  J_container = {np.diag(self.Jo_container_mat)} kg m^2')
            print(f'  J_fixed_liquid = {np.diag(self.Jo_stationary_mat)} kg m^2')
            print(f'  J_rigid = {self.Jo} kg m^2')
            self.mm_j = [self.pendulums[0]["m"], self.pendulums[1]["m"]]
            # self.mm_j = [0.573, 0.019]
            # self.m_fixed = 0.5
            self.eps = 0.005
            self.pos_rm = np.array([0.0, 0.0, 0.0])
            self.vel_vm = np.array([0.0, 0.0, 0.0])

            self.pos_rm_j = np.tile(self.pos_rm, self.sloth_mode)
            self.vel_vm_j = np.tile(self.vel_vm, self.sloth_mode)

            # The tracking-only baseline retains the identical coupled plant
            # and constraints but removes explicit slosh suppression.
            profile = CASE2_GAIN_PROFILES[self.case2_gain_profile]
            self.ks_slosh = profile["ks"] if self.suppress_slosh else 0.0

        # control input
        self.nu = 4 * self.n
        self.load_u = np.zeros((self.nu,)) # control input (forces applied by cables)

        self.drone_u = np.zeros((4,))
        self.drone_u_noise = self.drone_u

        self.drone_xi = np.tile(self.drone_state, self.n)
        self.drone_ui = np.tile(self.drone_u, self.n)
        self.drone_ui_noise = self.drone_ui

        self.control_FM = 6
        self.Fd = np.zeros((3,))
        self.Md = np.zeros((3,))
        self.max_thrust =  10.79 * 4 # 8.5    # N
        self.min_thrust = -10.79 * 4     # N
        self.max_Fd = self.max_thrust * self.n
        self.min_Fd = self.min_thrust * self.n
        self.max_Md = 4
        self.min_Md = -4

        ## Dodge equivalent-mechanical-model parameters (inlined, no controller imports)
        self._CYL_XI = [1.841, 5.331, 8.536, 11.706, 14.864]

    def build_pendulum_set(self, n_modes, fill_level, box_half_width=0.5, m_fluid=1.0,
                       tank_geometry='rectangular', aspect_y_over_x=1.0):
        pendulums = []
        if tank_geometry == 'cylindrical':
            m_n, w2_n, m0 = self.compute_slosh_parameters(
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
        m_x, w2_x, m0x = self.compute_slosh_parameters(
            n_modes, fill_level, a_full, m_fluid, 'rectangular')
        if sym:
            for k in range(n_modes):
                pendulums.append(dict(l=g/w2_x[k], omega_n=np.sqrt(w2_x[k]),
                                    m=m_x[k], axis='xy', mode=k+1,
                                    tag=f'mode {k+1} (xy)'))
            return pendulums, m0x
        m_y, w2_y, _ = self.compute_slosh_parameters(
            n_modes, fill_level, b_full, m_fluid, 'rectangular')
        for k in range(n_modes):
            pendulums.append(dict(l=g/w2_x[k], omega_n=np.sqrt(w2_x[k]),
                                m=m_x[k], axis='x', mode=k+1,
                                tag=f'mode {k+1}-x'))
            pendulums.append(dict(l=g/w2_y[k], omega_n=np.sqrt(w2_y[k]),
                                m=m_y[k], axis='y', mode=k+1,
                                tag=f'mode {k+1}-y'))
        return pendulums, max(0.0, m_fluid - sum(m_x) - sum(m_y))

    def compute_slosh_parameters(self, n_modes, fill_level, tank_dim, m_fluid,
                              tank_geometry='rectangular', tank_height=None):
        """Same formulas as Vincent_3D_2slosh.py but standalone."""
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
                xi = self._CYL_XI[n - 1]
                w2 = (g * xi / a) * np.tanh(xi * H_L / a)
                m_n = m_fluid * (d_diam * np.tanh(2.0 * xi * H_L / d_diam)
                                / (xi * (xi**2 - 1.0) * H_L))
                masses.append(m_n); omega_sq.append(w2)
        else:
            raise ValueError(tank_geometry)
        m_fixed = max(0.0, m_fluid - sum(masses))
        return masses, omega_sq, m_fixed

    @staticmethod
    def compute_pivot_heights(pendulums, fill_level, box_half_width=0.5,
                              tank_geometry='rectangular'):
        """Equivalent-pendulum pivot heights relative to the liquid COM."""
        a_full = 2.0 * box_half_width
        tank_height = a_full if tank_geometry == 'rectangular' else 2.0 * a_full
        h_liquid = float(np.clip(fill_level, 0.05, 0.95)) * tank_height
        z_com = 0.5 * h_liquid
        heights = []
        for index, pendulum in enumerate(pendulums):
            mode = pendulum.get('mode', index + 1)
            wave_number = 2 * mode - 1
            modal_height = (0.5 * h_liquid
                            - (a_full / (wave_number * np.pi))
                            * np.tanh(wave_number * np.pi * h_liquid
                                      / (2.0 * a_full)))
            heights.append(modal_height - z_com)
        return heights

    @staticmethod
    def compute_stationary_liquid_inertia(m_fixed, fill_level,
                                          box_half_width=0.5,
                                          tank_geometry='rectangular',
                                          aspect_y_over_x=1.0):
        """Centroidal inertia of the rigidly moving liquid fraction.

        The stationary fraction is assigned the geometry of the filled tank
        volume and scaled to ``m_fixed``.  Coordinates are centered at the
        liquid COM, consistently with ``compute_pivot_heights``.
        """
        mass = float(max(m_fixed, 0.0))
        if mass == 0.0:
            return np.zeros((3, 3))

        tank_width_x = 2.0 * float(box_half_width)
        tank_height = tank_width_x
        liquid_height = float(np.clip(fill_level, 0.05, 0.95)) * tank_height

        if tank_geometry == 'rectangular':
            tank_width_y = tank_width_x * float(aspect_y_over_x)
            j_x = mass * (tank_width_y**2 + liquid_height**2) / 12.0
            j_y = mass * (tank_width_x**2 + liquid_height**2) / 12.0
            j_z = mass * (tank_width_x**2 + tank_width_y**2) / 12.0
        elif tank_geometry == 'cylindrical':
            radius = float(box_half_width)
            j_x = mass * (3.0 * radius**2 + liquid_height**2) / 12.0
            j_y = j_x
            j_z = 0.5 * mass * radius**2
        else:
            raise ValueError(tank_geometry)

        return np.diag([j_x, j_y, j_z])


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
        self.sloth_mode = sys_config.sloth_mode
        self.if_obstacle = False
        self.external_cost =  True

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

        self.qi = cs.SX.sym('qi', 3*self.n)
        self.qi_s = 13
        self.qi_e = self.qi_s + 3*self.n
        self.wi = cs.SX.sym('wi', 3*self.n)
        self.wi_s = self.qi_e
        self.wi_e = self.wi_s + 3*self.n
        self.wi_d = cs.SX.sym('wi_d', 3*self.n)
        self.wi_d_s = self.wi_e
        self.wi_d_e = self.wi_d_s + 3*self.n
        self.wi_dd = cs.SX.sym('wi_dd', 3*self.n)
        self.wi_dd_s = self.wi_d_e
        self.wi_dd_e = self.wi_dd_s + 3*self.n

        self.cable_nx = 3 * self.n * self.deriv_dim
        self.sys_config_nx = 13
        self.system_nx = self.sys_config_nx + self.cable_nx
        self.cable_state_num = self.deriv_dim
        self.sys_config_state_num = 4
        self.system_state_num = self.sys_config_state_num + self.cable_state_num

        self.cable_x = cs.vertcat(self.qi, self.wi, self.wi_d, self.wi_dd)
        self.control_u = cs.SX.sym('wi_ddd', self.cable_nu)
        self.control_u_noiseless = np.zeros((self.cable_nu,))
        self.x_predict = None
        self.u_predict = None
        self.last_valid_u = None

        self.qi_max  =  np.array([1e3, 1e3, 1e3])
        self.qi_min  =  np.array([-1e3, -1e3, -1e-3])
        self.wi_max  =  np.array([10, 10, 10])
        self.wi_min  =  np.array([-10, -10, -10])
        self.wi_d_max  =  np.array([20, 20, 20])
        self.wi_d_min  =  np.array([-20, -20, -8])
        self.wi_dd_max  =  np.array([50, 50, 50])
        self.wi_dd_min  =  np.array([-50, -50, -50])
        self.max_widdd = 1
        self.max_input_scale = self.sys_config.max_thrust
        self.min_input_scale = -self.sys_config.max_thrust

        self.Fi_max  = self.sys_config.max_thrust
        self.Fi_min  = self.sys_config.min_thrust
        self.fi_max  =  self.Fi_max * 3
        if self.sys_config.n > 3:
            self.fi_min  =  0
        else:
            self.fi_min  =  2.5
        self.inter_min_dis = 0.6
        self.obs_min_dis = 0.2

        self.cable_x_ref = np.hstack([[0,0,-1] * self.n + list(np.zeros(self.cable_nx - 3 * self.n))])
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
        self.marble_p0 = [-0.3, 0.0]
        self.env = setup_the_world()
        if self.sloth_mode == 1:
            self.config_ocp()
        else:
            self.config_sloth_ocp()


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
            self.control_u_noiseless[i] = max(min(u_i, self.max_input_scale), self.min_input_scale)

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
            x_norm[0][i*3: i*3+3] = cuavs_utils.unit_vec(x_norm[0][i*3: i*3+3])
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
            qi_ = cuavs_utils.unit_vec(qi[i*3: i*3 + 3]).reshape(3,)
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
        R_o = cuavs_utils.q_to_rot_mat(q_o)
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
        m_d = self.sys_config.m_i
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
        # The marble is constrained to the payload body x-y plane.  E maps its
        # two generalized accelerations into a 3-D body-frame vector.
        E_xy = cs.DM([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        M11 = m_total * I3
        M12 = -m_m * R_o @ cuavs_utils.hat(r_m)
        M13 = m_m * R_o @ E_xy

        M21 = m_m * cuavs_utils.hat(r_m) @ R_o.T
        M22 = J_total
        M23 = m_m * cuavs_utils.hat(r_m) @ E_xy

        M31 = E_xy.T @ R_o.T
        M32 = -E_xy.T @ cuavs_utils.hat(r_m)
        M33 = cs.SX.eye(2)

        M = cs.vertcat(
            cs.horzcat(M11, M12, M13),
            cs.horzcat(M21, M22, M23),
            cs.horzcat(M31, M32, M33)
        )

        F_l = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit = cuavs_utils.unit_vec(q_i[i])
            tension_vec_W = -f_i[i] * q_i_unit
            F_l += tension_vec_W
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec_W)

        b_force = F_l + m_total * g - m_m * R_o @ (
            2 * cs.cross(w_o_B, v_m) + cs.cross(w_o_B, cs.cross(w_o_B, r_m))
        )

        b_torque = (tau_l
                    + cs.cross(r_m, m_m * (R_o.T @ g))
                    - cs.cross(w_o_B, J_total @ w_o_B)
                    - J_dot @ w_o_B
                    - cs.cross(w_o_B, m_m * cs.cross(r_m, v_m)))

        # Smooth wall contact acts only on the marble generalized coordinates.
        # The equal and opposite container reaction is internal to the combined
        # payload+marble equations above.
        def soft_pos(z):
            return 0.5 * (cs.sqrt(z**2 + self.sys_config.eps**2) + z)

        right_x = 0.5 * (1 + cs.tanh((r_m[0] - self.sys_config.w) / self.sys_config.eps))
        left_x = 0.5 * (1 + cs.tanh((-self.sys_config.w - r_m[0]) / self.sys_config.eps))
        right_y = 0.5 * (1 + cs.tanh((r_m[1] - self.sys_config.d) / self.sys_config.eps))
        left_y = 0.5 * (1 + cs.tanh((-self.sys_config.d - r_m[1]) / self.sys_config.eps))
        f_wall_xy = cs.vertcat(
            -self.sys_config.k_wall * soft_pos(r_m[0] - self.sys_config.w)
            + self.sys_config.k_wall * soft_pos(-self.sys_config.w - r_m[0])
            - (right_x + left_x) * self.sys_config.d_wall * v_m[0],
            -self.sys_config.k_wall * soft_pos(r_m[1] - self.sys_config.d)
            + self.sys_config.k_wall * soft_pos(-self.sys_config.d - r_m[1])
            - (right_y + left_y) * self.sys_config.d_wall * v_m[1],
        )

        b_marble = E_xy.T @ (R_o.T @ g - (
            cs.cross(w_o_B, cs.cross(w_o_B, r_m)) + 2 * cs.cross(w_o_B, v_m)
        )) + f_wall_xy / m_m

        b = cs.vertcat(b_force, b_torque, b_marble)

        accels = cs.solve(M, b)
        a_o = accels[0:3]
        alpha_o_B = accels[3:6]
        a_m = accels[6:8]
        quat_dot = 1 / 2 * cs.mtimes(cuavs_utils.skew_symmetric(w_o_B), q_o)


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
            q_i_unit = cuavs_utils.unit_vec(q_i[i])
            l_i = l_list[i]
            r_i_B = cs.SX(r_B_list[i])
            md_i = m_d[i]
            dot_q_i = cs.cross(w_i[i], q_i_unit)
            # dot_w_i = -cs.cross(q_i_unit, F_i[i]) / (md_i * l_i)
            a_a_i = a_o + R_o @ (cs.cross(alpha_o_B, r_i_B) +
                                cs.cross(w_o_B, cs.cross(w_o_B, r_i_B)))
            dot_w_i = (cs.cross(q_i_unit, a_a_i) / l_i
                    - cs.cross(q_i_unit, F_i[i] + md_i * g) / (md_i * l_i))
            qi_d.append(dot_q_i)
            wi_d.append(dot_w_i)

            # radial_force_balance = (cs.dot(q_i_unit, F_i[i] + md_i*g) +
            #                         md_i * l_i * cs.sumsqr(w_i[i]) -
            #                         md_i * cs.dot(q_i_unit, a_a_i))
            radial_force_balance = (md_i * cs.dot(q_i_unit, a_a_i)
                                    + md_i * l_i * cs.sumsqr(w_i[i])
                                    - cs.dot(q_i_unit, F_i[i] + md_i * g))

            tension_f.append(f_i[i] - radial_force_balance)

            pos_ai = p_o + R_o @ r_i_B
            pos_di = pos_ai - l_i * q_i_unit
            pos_di_list.append(pos_di)
            if self.if_obstacle:
                for s in s_samples:
                    p_leg = pos_ai - s * l_i * q_i_unit
                    dist_drone_env = self.env.get_all_distances(p_leg)
                    dist_list = cs.vertsplit(dist_drone_env) # Now this is a standard Python list [SX, SX, SX]
                    obs_terms.extend(dist_list)
            for k in range(i + 1, N_drones):
                q_k_unit = cuavs_utils.unit_vec(q_i[k])
                l_k = l_list[k]
                r_k_B = cs.SX(r_B_list[k])
                pos_ak = p_o + R_o @ r_k_B
                pos_dk = pos_ak - l_k * q_k_unit
                dis_diff = cs.sqrt(cs.sumsqr(pos_di - pos_dk) + 1e-12) - cs.sqrt(cs.sumsqr(r_i_B - r_k_B) + 1e-12)
                # dis_com.append(dis_diff)
                pos_di_half = pos_ai - 0.5 * l_i * q_i_unit
                pos_dk_half = pos_ak - 0.5 * l_k * q_k_unit
                dis_diff = cs.sqrt(cs.sumsqr(pos_di_half - pos_dk_half) + 1e-12) - cs.sqrt(cs.sumsqr(r_i_B - r_k_B) + 1e-12)
                # dis_com.append(dis_diff)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di - pos_dk) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di - pos_dk_half) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di - pos_ak) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di_half - pos_dk_half) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di_half - pos_ak) + 1e-12)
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
            input_hold_weight = 0.5
            minimize_diff = input_hold_weight * cs.dot(delta_u, delta_u)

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
            x_ref[13 + _i * 3 + 2] = -1
        ocp.cost.yref = np.concatenate((x_ref, np.zeros(nu)))
        ocp.cost.yref_e = x_ref

        ocp.constraints.x0 = x_ref

        ubu = np.concatenate(([self.Fi_max, self.Fi_max, self.Fi_max] * self.n, [self.fi_max] * self.n))
        lbu = np.concatenate(([self.Fi_min, self.Fi_min, 0] * self.n, [self.fi_min] * self.n))

        ocp.constraints.lbu = lbu
        ocp.constraints.ubu = ubu
        ocp.constraints.idxbu = np.arange(nu)


        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'
        # Exact dynamics/constraint curvature makes the RTI QP indefinite and
        # HPIPM can fail at the first iteration.  This convex approximation was
        # verified for both controller modes.
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)

    def config_sloth_ocp(self):

        damping_zeta = DAMPING_ZETA

        N_drones = self.sys_config.n
        p_o = cs.SX.sym('p_o', 3)
        q_o = cs.SX.sym('q_o', 4)
        v_o = cs.SX.sym('v_o', 3)
        w_o_B = cs.SX.sym('w_o_B', 3)
        q_i = [cs.SX.sym(f'q_i_{i}', 3) for i in range(N_drones)]
        w_i = [cs.SX.sym(f'w_i_{i}', 3) for i in range(N_drones)]
        R_o = cuavs_utils.q_to_rot_mat(q_o)
        r_mj = [cs.SX.sym(f'r_mj_{j}', 3) for j in range(self.sloth_mode)]
        v_mj = [cs.SX.sym(f'v_mj_{j}', 3) for j in range(self.sloth_mode)]

        x = cs.vertcat(p_o, q_o, v_o, w_o_B, *q_i, *w_i, *r_mj, *v_mj)

        # State layout is [load, cable q, cable w, all r_j, all v_j].  Each
        # pendulum contributes three coordinates, not one list entry.
        rm_i_s = self.wi_e
        rm_i_e = rm_i_s + 3 * len(r_mj)
        vm_i_s = rm_i_e
        vm_i_e = vm_i_s + 3 * len(v_mj)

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
        m_d = self.sys_config.m_i
        l_list = self.sys_config.l_i
        r_B_list = self.sys_config.ri_B
        g = cs.vertcat(0, 0, -9.81)
        J_o = cs.SX(J_o_diag)

        m_total = m_o + self.sys_config.m_fixed

        F_l = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit = cuavs_utils.unit_vec(q_i[i])
            tension_vec_W = -f_i[i] * q_i_unit
            F_l += tension_vec_W
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec_W)

        # Equivalent of _coupled_accel
        A = cs.SX.zeros(6, 6)
        rhs = cs.SX.zeros(6, 1)

        A[0:3, 0:3] = m_total * cs.DM.eye(3)
        A[3:6, 3:6] = J_o
        rhs[0:3] = F_l + m_total * g
        rhs[3:6] = tau_l - cs.cross(w_o_B, J_o @ w_o_B)

        lam0_list = []
        w_list = []
        c_list = []

        for j, pj in enumerate(self.sys_config.pendulums):
            r_j = r_mj[j]
            v_j = v_mj[j]
            l_k = pj['l']
            m_k = pj['m']
            wn = pj['omega_n']
            h_j = pj.get('h', 0.0)

            d_j = cs.vertcat(0.0, 0.0, h_j)
            rho_k = d_j + r_j

            w_k = R_o @ r_j
            c_k = cs.cross(d_j, r_j)
            b_k = R_o.T @ g - cs.cross(w_o_B, cs.cross(w_o_B, rho_k)) - 2.0 * cs.cross(w_o_B, v_j)

            # Baumgarte stabilization prevents explicit RK integration from
            # drifting away from |r_j|=l_j and r_j.T v_j=0.  The previous
            # expression only works on the exact constraint manifold.
            r2_k = cs.dot(r_j, r_j) + 1e-10
            constraint_k = r2_k - l_k**2
            constraint_rate_k = cs.dot(r_j, v_j)
            stab_rate = 2.0 * wn
            stab_position = wn**2
            lam0_m = -(cs.dot(r_j, b_k) + cs.dot(v_j, v_j)
                       + 2.0 * stab_rate * constraint_rate_k
                       + 0.5 * stab_position * constraint_k) / r2_k

            s = m_k / r2_k
            A[0:3, 0:3] += s * outer_vec(w_k, w_k)
            A[0:3, 3:6] += s * outer_vec(w_k, c_k)
            A[3:6, 0:3] += -s * outer_vec(c_k, w_k)
            A[3:6, 3:6] += -s * outer_vec(c_k, c_k)

            rhs[0:3] += -m_k * lam0_m * w_k
            rhs[3:6] +=  m_k * lam0_m * c_k

            lam0_list.append(lam0_m)
            w_list.append(w_k)
            c_list.append(c_k)

        sol = cs.solve(A, rhs)
        a_o = sol[0:3]
        alpha_o_B = sol[3:6]

        lam_m_list = []
        for k, pj in enumerate(self.sys_config.pendulums):
            r2_k = cs.dot(r_mj[k], r_mj[k]) + 1e-10
            lam_m = lam0_list[k] + (w_list[k].T @ a_o + c_list[k].T @ alpha_o_B) / r2_k
            lam_m_list.append(lam_m)

        # Full state derivative: equivalent of _plant_deriv
        xdot = cs.SX.zeros(nx, 1)

        xdot[0:3] = v_o
        quat_dot = 1 / 2 * cs.mtimes(cuavs_utils.skew_symmetric(w_o_B), q_o)
        xdot[3:7] = quat_dot
        xdot[7:10] = a_o
        xdot[10:13] = alpha_o_B

        for j, pj in enumerate(self.sys_config.pendulums):
            r_j = r_mj[j]
            v_j = v_mj[j]
            l_k = pj['l']
            wn = pj['omega_n']
            h_j = pj.get('h', 0.0)

            d_j = cs.vertcat(0.0, 0.0, h_j)
            rho_k = d_j + r_j

            a_eff = (
                R_o.T @ g
                - cs.cross(alpha_o_B, rho_k)
                - cs.cross(w_o_B, cs.cross(w_o_B, rho_k))
                - 2.0 * cs.cross(w_o_B, v_j)
                - R_o.T @ a_o
            )

            v_tang = v_j - (r_j.T @ v_j / (l_k**2)) * r_j
            a_damp = -2.0 * damping_zeta * wn * v_tang

            rddot = a_eff + lam_m_list[j] * r_j + a_damp

            xdot[rm_i_s + 3*j :rm_i_s + 3*(j+1)] = v_j
            xdot[vm_i_s + 3*j :vm_i_s + 3*(j+1)] = rddot
        # return x, u, xdot

        s_samples = [0.0, 0.3, 0.6, 1.0]
        inter_dis_terms = []
        dis_com = []
        obs_terms = []
        tension_f = []
        pos_di_list = []

        # qi_d = []
        # wi_d = []
        for i in range(N_drones):
            q_i_unit = cuavs_utils.unit_vec(q_i[i])
            l_i = l_list[i]
            r_i_B = cs.SX(r_B_list[i])
            md_i = m_d[i]
            dot_q_i = cs.cross(w_i[i], q_i_unit)
            a_a_i = a_o + R_o @ (cs.cross(alpha_o_B, r_i_B) +
                                cs.cross(w_o_B, cs.cross(w_o_B, r_i_B)))
            dot_w_i = (cs.cross(q_i_unit, a_a_i) / l_i
                       - cs.cross(q_i_unit, F_i[i] + md_i * g) / (md_i * l_i))
            xdot[self.qi_s + 3*i :self.qi_s + 3*(i+1)] = dot_q_i
            xdot[self.wi_s + 3*i :self.wi_s + 3*(i+1)] = dot_w_i

            radial_force_balance = (md_i * cs.dot(q_i_unit, a_a_i)
                                    + md_i * l_i * cs.sumsqr(w_i[i])
                                    - cs.dot(q_i_unit, F_i[i] + md_i * g))
            tension_f.append(f_i[i] - radial_force_balance)

            pos_ai = p_o + R_o @ r_i_B
            pos_di = pos_ai - l_i * q_i_unit
            pos_di_list.append(pos_di)
            if self.if_obstacle:
                for s in s_samples:
                    p_leg = pos_ai - s * l_i * q_i_unit
                    dist_drone_env = self.env.get_all_distances(p_leg)
                    dist_list = cs.vertsplit(dist_drone_env) # Now this is a standard Python list [SX, SX, SX]
                    obs_terms.extend(dist_list)
            for k in range(i + 1, N_drones):
                q_k_unit = cuavs_utils.unit_vec(q_i[k])
                l_k = l_list[k]
                r_k_B = cs.SX(r_B_list[k])
                pos_ak = p_o + R_o @ r_k_B
                pos_dk = pos_ak - l_k * q_k_unit
                dis_diff = cs.sqrt(cs.sumsqr(pos_di - pos_dk) + 1e-12) - cs.sqrt(cs.sumsqr(r_i_B - r_k_B) + 1e-12)
                # dis_com.append(dis_diff)
                pos_di_half = pos_ai - 0.5 * l_i * q_i_unit
                pos_dk_half = pos_ak - 0.5 * l_k * q_k_unit
                dis_diff = cs.sqrt(cs.sumsqr(pos_di_half - pos_dk_half) + 1e-12) - cs.sqrt(cs.sumsqr(r_i_B - r_k_B) + 1e-12)
                # dis_com.append(dis_diff)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di - pos_dk) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di - pos_dk_half) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di - pos_ak) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di_half - pos_dk_half) + 1e-12)
                inter_dis_terms.append(safe_dis)
                safe_dis = cs.sqrt(cs.sumsqr(pos_di_half - pos_ak) + 1e-12)
                inter_dis_terms.append(safe_dis)

        f_expl = cs.vertcat(xdot)
        model = AcadosModel()
        x_dot = cs.SX.sym('x_dot', f_expl.shape)
        model.xdot = x_dot
        model.f_expl_expr = f_expl
        model.f_impl_expr = x_dot - f_expl

        model.x = x
        model.u = u
        model.p = p
        model.name = "cuavs_sloth_nmpc"

        ocp = AcadosOcp()
        ocp.model = model
        ocp.dims.N = self.N
        ocp.code_export_directory = 'c_generated_code'
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = self.T
        ocp.parameter_values = np.hstack([np.zeros(3), [1,0,0,0], np.zeros(n_p - 7)])


        flip_upright = 1 - 2 * (q_o[1]**2 + q_o[2]**2)

        hard_orient_terms = [flip_upright]

        order_terms = []
        for _i in range(N_drones):
            _k  = (_i + 1) % N_drones
            d_i = pos_di_list[_i] - p_o
            d_k = pos_di_list[_k] - p_o
            order_terms.append(d_i[0] * d_k[1] - d_i[1] * d_k[0])

        orient_terms = [flip_upright]

        # Keep every equivalent liquid pendulum in the downward hemisphere.
        # Normalize by length so all modes have the same constraint scaling.
        slosh_down_terms = [
            -r_mj[j][2] / pendulum['l']
            for j, pendulum in enumerate(self.sys_config.pendulums)
        ]

        h_inq_len = (len(inter_dis_terms) + len(dis_com) + len(obs_terms)
                     + len(hard_orient_terms) + len(order_terms)
                     + len(tension_f) + len(orient_terms)
                     + len(slosh_down_terms))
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

        idx_s = idx_e
        idx_e = idx_e + len(slosh_down_terms)
        lh_inq[idx_s:idx_e] = np.cos(
            np.deg2rad(self.sys_config.slosh_max_tilt_deg))
        uh_inq[idx_s:idx_e] = 1e6

        _all_h = (inter_dis_terms + dis_com + obs_terms + hard_orient_terms
                  + order_terms + tension_f + orient_terms
                  + slosh_down_terms)
        h_inq = cs.vertcat(*_all_h) if _all_h else cs.vertcat(cs.SX())

        lb_qi = np.tile(self.qi_min, self.n)
        ub_qi =  np.tile(self.qi_max, self.n)
        lb_wi = np.tile(self.wi_min, self.n)
        ub_wi =  np.tile(self.wi_max, self.n)

        # r_j is a pendulum vector, not a position inside the payload box.  In
        # particular mode 1 has l > box height, so the old z bound made the
        # physical downward equilibrium infeasible.
        lb_pos_m = np.concatenate([
            -1.05 * p['l'] * np.ones(3) for p in self.sys_config.pendulums
        ])
        ub_pos_m = np.concatenate([
             1.05 * p['l'] * np.ones(3) for p in self.sys_config.pendulums
        ])

        start = self.wi_s
        end   = self.wi_e + 3 * self.sloth_mode
        h_state = model.x[start:end]
        ocp.model.con_h_expr = cs.vertcat(h_inq, h_state)
        ocp.constraints.lh = np.concatenate([lh_inq, lb_wi, lb_pos_m])
        ocp.constraints.uh = np.concatenate([uh_inq, ub_wi, ub_pos_m])

        noslack = len(inter_dis_terms) + len(dis_com) + len(obs_terms) + len(hard_orient_terms) + len(order_terms)
        slack = (end - start + len(tension_f) + len(orient_terms)
                 + len(slosh_down_terms))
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
            input_rate_cost = 0.5 * cs.dot(delta_u, delta_u)

            # slosh damping cost
            slosh_cost = 0.0
            for i in range(self.sloth_mode):
                r_i = x[rm_i_s + 3*i : rm_i_s + 3*(i+1)]
                v_i = x[vm_i_s + 3*i : vm_i_s + 3*(i+1)]
                r2 = cs.dot(r_i, r_i)
                v_tan = v_i - (cs.dot(r_i, v_i)/(r2 + 1e-8)) * r_i
                slosh_cost += self.sys_config.ks_slosh * cs.dot(v_tan, v_tan)

            L = running_cost + control_cost + input_rate_cost + slosh_cost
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
            x_ref[13 + _i * 3 + 2] = -1
        ocp.cost.yref = np.concatenate((x_ref, np.zeros(nu)))
        ocp.cost.yref_e = x_ref

        ocp.constraints.x0 = x_ref

        ubu = np.concatenate(([self.Fi_max, self.Fi_max, self.Fi_max] * self.n, [self.fi_max] * self.n))
        lbu = np.concatenate(([self.Fi_min, self.Fi_min, 0]           * self.n, [self.fi_min] * self.n))

        ocp.constraints.lbu = lbu
        ocp.constraints.ubu = ubu
        ocp.constraints.idxbu = np.arange(nu)


        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.sim_method_num_steps = 4
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)

    def align_quaternion_reference(self, reference, anchor):
        """Normalize a quaternion and choose the representation closest to ``anchor``."""
        reference = np.asarray(reference, dtype=float).copy()
        anchor = np.asarray(anchor, dtype=float).copy()
        anchor_norm = np.linalg.norm(anchor)
        if not np.isfinite(anchor_norm) or anchor_norm < 1e-9:
            anchor = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            anchor /= anchor_norm
        reference_norm = np.linalg.norm(reference)
        if not np.isfinite(reference_norm) or reference_norm < 1e-9:
            return anchor
        reference /= reference_norm
        if np.dot(reference, anchor) < 0.0:
            reference *= -1.0
        return reference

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
        # Accept legacy point-up trajectory files, but enforce this controller's
        # point-down convention internally.
        if np.mean(qi_ref[:, 2::3]) > 0.0:
            qi_ref = -qi_ref
            raise ValueError(np.mean(qi_ref[:, 2::3]))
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
        q_i_o = np.array([0, 0, -1] * self.n)
        w_i_0 = np.zeros(3 * self.n)

        if self.sloth_mode == 1:
            # p_m0 = pos_m_ref[0].copy()
            # v_m0 = vel_m_ref[0].copy()
            p_m0 = np.zeros_like(pos_m_ref[0].copy())
            v_m0 = np.zeros_like(pos_m_ref[0].copy())
        else:
            # Initial slosh disturbance
            initial_tilt_deg = [10.0, 5.0]

            p_m0 = []
            v_m0 = []

            for j, pendulum in enumerate(self.sys_config.pendulums):
                length = pendulum["l"]
                theta = np.deg2rad(initial_tilt_deg[j])

                # Tilt in x direction while preserving |r_j| = length
                r0 = np.array([
                    length * np.sin(theta),
                    0.0,
                    -length * np.cos(theta)
                ])

                # Release from rest
                v0 = np.zeros(3)

                p_m0.extend(r0)
                v_m0.extend(v0)

            p_m0 = np.asarray(p_m0)
            v_m0 = np.asarray(v_m0)

            # Controller target must remain the quiescent, straight-down state
            p_m_equilibrium = np.concatenate([
                np.array([0.0, 0.0, -pendulum["l"]])
                for pendulum in self.sys_config.pendulums
            ])

            pos_m_ref = np.tile(
                p_m_equilibrium,
                (pos_ref.shape[0], 1)
            )
            vel_m_ref = np.zeros(
                (pos_ref.shape[0], 3 * self.sloth_mode)
            )

        x_init = np.concatenate([p_0, q_0, np.zeros(3), np.zeros(3), q_i_o, w_i_0, p_m0, v_m0])
        real_traj.append(x_init)
        f0 = np.mean(ti_ref[0, :])
        md = np.mean(self.sys_config.m_i)
        thrust_vectors = np.array([0, 0, md*9.81 + f0] * self.n)
        tensions = np.array([f0] * self.n)
        hover_ref = np.concatenate([thrust_vectors, tensions])

        time_record = []
        self.solver_time_history = time_record
        self.solver_status_history = []
        print("Starting Simulation...")
        ref_len = pos_ref.shape[0]
        for st in tqdm.tqdm(range(n_steps), desc="Mission"):
            i_end = min(st + self.N * stride + 1, ref_len)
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
                single_step_pad = np.tile([0, 0, -1], self.n)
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

            quaternion_anchor = x_init[3:7]
            for i in range(state_goal.shape[0]):
                state_goal[i, 3:7] = self.align_quaternion_reference(
                    state_goal[i, 3:7], quaternion_anchor
                )
                quaternion_anchor = state_goal[i, 3:7]

            if self.x_predict is not None:
                for i in range(self.N):
                    self.acados_occable_planner.set(i, 'x', self.x_predict[i+1])
                    u_guess = self.u_predict[i+1] if i < self.N-1 else self.u_predict[self.N-1]
                    self.acados_occable_planner.set(i, 'u', u_guess)
                    if not self.external_cost:
                        y_ref = np.hstack([state_goal[i,:], u_guess])
                        self.acados_occable_planner.set(i, 'yref', y_ref)
                    else:
                        # u_pre = self.u_predict[0]
                        u_pre = (self.u_predict[i + 1] if i < self.N - 1 else self.u_predict[-1])
                        y_ref = np.hstack([state_goal[i,:], u_guess, u_pre])
                        self.acados_occable_planner.set(i, 'p', y_ref)
                self.acados_occable_planner.set(self.N, 'x', self.x_predict[self.N])
                if not self.external_cost:
                    y_refN = x_init
                    self.acados_occable_planner.set(self.N, 'yref', y_refN)
                else:
                    u_guess = self.u_predict[self.N-1]
                    u_pre = self.u_predict[-1]
                    y_refN = np.hstack([state_goal[self.N], u_guess, u_pre])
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
                    y_refN = np.hstack([state_goal[self.N], hover_ref, hover_ref])
                    self.acados_occable_planner.set(self.N, 'p', y_refN)
            start = timeit.default_timer()
            status = self.acados_occable_planner.solve()
            self.solver_status_history.append(int(status))
            time_record.append(timeit.default_timer() - start)


            x_candidate = self.acados_occable_planner.get(1, "x")
            candidate_ok = (status in (0, 2)
                            and np.all(np.isfinite(x_candidate)))
            if candidate_ok:
                x_init = x_candidate
                u_curr = self.acados_occable_planner.get(0, "u")
                self.last_valid_u = u_curr.copy()
            else:
                print(f"Warning: rejecting solver state (status {status}) at "
                      f"t={st*self.dt:.3f}s -- holding state")
                self.x_predict = None
                u_curr = (self.last_valid_u.copy() if self.last_valid_u is not None
                          else hover_ref.copy())
            load_x = 13
            x_init[3:7] = cuavs_utils.unit_quat(x_init[3:7])
            for _qi_idx in range(self.n):
                x_init[load_x + _qi_idx*3: load_x + _qi_idx*3 + 3] = cuavs_utils.unit_vec(
                    x_init[load_x + _qi_idx*3: load_x + _qi_idx*3 + 3])
            self.check_collision(st, x_init)
            w_opt_acados = np.ndarray((self.N, len(hover_ref)))
            x_opt_acados = np.ndarray((self.N + 1, len(x_init)))
            x_opt_acados[0, :] = self.acados_occable_planner.get(0, "x")

            for i in range(self.N):
                w_opt_acados[i, :] = self.acados_occable_planner.get(i, "u")
                x_opt_acados[i + 1, :] = self.acados_occable_planner.get(i + 1, "x")
                x_opt_acados[i + 1, 3:7] = cuavs_utils.unit_quat(x_opt_acados[i + 1, 3:7])
                for _qi_idx in range(self.n):
                    x_opt_acados[i + 1, load_x + _qi_idx*3: load_x + _qi_idx*3 + 3] = cuavs_utils.unit_vec(
                        x_opt_acados[i + 1, load_x + _qi_idx*3: load_x + _qi_idx*3 + 3])

            if candidate_ok and np.all(np.isfinite(x_opt_acados)) and np.all(np.isfinite(w_opt_acados)):
                self.x_predict = x_opt_acados.copy()
                self.u_predict = w_opt_acados.copy()
            else:
                self.x_predict = None
                self.u_predict = None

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
        R_o   = cuavs_utils.q_to_rot_mat(state[3:7])
        qi       = state[13: 13 + 3*self.n].reshape(-1, 3)
        s_samples = [0, 0.3, 0.6, 1]
        drone_pos = np.zeros((3, 3))
        obs_terms = []
        inter_dis_terms = []
        for i in range(self.n):
            r_i_B = np.array(self.sys_config.ri_B[i,:])
            l_i = self.sys_config.l_i[i]

            qi_ = cuavs_utils.unit_vec(qi[i])
            pos_ai = p_o + R_o @ r_i_B
            pos_di = pos_ai - l_i * qi_
            for s in s_samples:
                p_leg = pos_ai - s * l_i * qi_
                dist_drone_env = self.env.get_all_distances(p_leg)
                obs_terms.extend(dist_drone_env)
            for k in range(i + 1, self.n):
                q_k_ = cuavs_utils.unit_vec(qi[k])
                l_k = self.sys_config.l_i[k]
                r_k_B = np.array(self.sys_config.ri_B[k,:])
                pos_ak = p_o + R_o @ r_k_B
                pos_dk = pos_ak - l_k * q_k_
                dis_diff = np.linalg.norm(pos_di - pos_dk) - np.linalg.norm(r_i_B - r_k_B)
                pos_di_half = pos_ai - 0.5 * l_i * qi_
                pos_dk_half = pos_ak - 0.5 * l_k * q_k_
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
        R_o = cuavs_utils.q_to_rot_mat(q_o)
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
            q_u = cuavs_utils.unit_vec(q_i[i*3: i*3 +3])
            q_units.append(q_u)

            tension_vec_W = -f_i[i] * q_u
            F_total_W += tension_vec_W

            r_i_B = np.array(self.ri_B[i])
            M_total_B += np.cross(r_i_B, R_o.T @ tension_vec_W)

        if self.sloth_mode == 1:
            supported_mass = self.sys_config.mo + self.sys_config.mm
        else:
            supported_mass = (self.sys_config.mo + self.sys_config.m_fixed
                              + sum(p['m'] for p in self.sys_config.pendulums))
        a_o = F_total_W / supported_mass + g

        Jo = self.sys_config.Jo_mat
        alpha_o_B = np.linalg.inv(Jo) @ (M_total_B - np.cross(w_o_B, Jo @ w_o_B))

        tension_constraints = []

        for i in range(self.n):
            q_u = q_units[i]
            w_i_ = w_i[i*3 : i*3+3]
            F_drone_i = F_drones[i*3 : i*3+3]
            r_i_B = np.array(self.ri_B[i])
            md_i = self.sys_config.m_i[i]
            l_i = self.l_i[i]

            accel_rot = np.cross(alpha_o_B, r_i_B) + np.cross(w_o_B, np.cross(w_o_B, r_i_B))
            a_a_i = a_o + R_o @ accel_rot

            radial_force_balance = (
                md_i * np.dot(q_u, a_a_i)
                + md_i * l_i * np.sum(w_i_**2)
                - np.dot(q_u, F_drone_i + md_i * g)
            )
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
        n_steps = cable_x.shape[0]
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
            load_R = cuavs_utils.q_to_rot_mat(np.array(quat_))
            euler_ = cuavs_utils.quaternion_to_euler(quat_)
            pa = cable_x[t, 0:3]
            for i in range(self.n):
                qi = cuavs_utils.unit_vec(cable_x[t, 13 + i*3: 13 + i*3 +3])
                phii = np.arccos(np.clip(qi[2], -1.0, 1.0))
                thetai = np.arctan2(qi[1], qi[0])
                pa_i = pa + load_R @ r_attach[i]
                p_drone_i = pa_i - l_cable[i] * qi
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
                qi = cuavs_utils.unit_vec(cable_x[t, i*3: i*3 +3])
                phii = np.arccos(np.clip(qi[2], -1.0, 1.0))
                thetai = np.arctan2(qi[1], qi[0])
                pa = load_path[t, 0:3]
                qw, qx, qy, qz = load_path[t, 3], load_path[t, 4], load_path[t, 5], load_path[t, 6]
                load_R = cuavs_utils.q_to_rot_mat(np.array([qw, qx, qy, qz]))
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
                load_R = cuavs_utils.q_to_rot_mat(np.array([qw, qx, qy, qz]))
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
        x_init[0:3] = cuavs_utils.unit_vec(x_init[0:3])
        x_init[3:6] = cuavs_utils.unit_vec(x_init[3:6])
        x_init[6:9] = cuavs_utils.unit_vec(x_init[6:9])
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
            x_opt_acados[i + 1, 0:3] = cuavs_utils.unit_vec(x_opt_acados[i + 1, 0:3])
            x_opt_acados[i + 1, 3:6] = cuavs_utils.unit_vec(x_opt_acados[i + 1, 3:6])
            x_opt_acados[i + 1, 6:9] = cuavs_utils.unit_vec(x_opt_acados[i + 1, 6:9])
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


def get_ref_traj(sys_config, traj_num, point_down=True, filename="data/ref_traj_point_down.npz"):
    try:
        print("Load Ref Simulation...")
        ref_traj = np.load(filename)
    except:
        print("Generate Ref Simulation...")
        pos_ref, quat_ref, vel_ref, omega_ref, qi_ref, ti_ref, acc_ref, omegadot_ref, eulers = \
        cuavs_utils.createTrajectory(sys_config.total_time, sys_config.dt, sys_config, traj_num,
                         filename=filename, point_down=point_down,
                         hover_duration=sys_config.hover_duration,
                         decel_duration=sys_config.decel_duration)
        ref_traj = np.load(filename)

    # fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # plot_pos = np.array(ref_traj["pos"])
    # plot_vel = np.array(ref_traj["vel"])
    # # Position
    # axes[0].plot(plot_pos[:,0], label="x(t)", linewidth=2)
    # axes[0].plot(plot_pos[:,1], label="y(t)", linewidth=2)
    # axes[0].set_ylabel("Position")
    # axes[0].legend()
    # axes[0].grid(True)

    # # Velocity
    # axes[1].plot(plot_vel[:,0], label="vx(t)", linewidth=2)
    # axes[1].plot(plot_vel[:,1], label="vy(t)", linewidth=2)
    # axes[1].set_xlabel("Time [s]")
    # axes[1].set_ylabel("Velocity")
    # axes[1].legend()
    # axes[1].grid(True)
    # plt.tight_layout()
    # plt.show()

    return ref_traj

def get_gains(N_drones, sloth_mode, suppress_slosh=True,
              case2_gain_profile="balanced"):
    n = N_drones
    if case2_gain_profile not in CASE2_GAIN_PROFILES:
        raise ValueError(f"Unknown Case-2 gain profile: {case2_gain_profile}")
    profile = CASE2_GAIN_PROFILES[case2_gain_profile]
    R_pos = np.array([200, 200, 500]) * 20
    quat_weight = profile["quat"] if sloth_mode == 2 else 2000.0
    omega_weight = profile["omega"] if sloth_mode == 2 else 50.0
    R_quat = quat_weight * np.ones(4)
    R_vel = np.array([100, 100, 200])
    R_omega = omega_weight * np.ones(3)
    R_qi = np.array([100, 100, 100] * n)
    R_wi = np.array([50, 50, 50] * n)

    if sloth_mode == 1:
        R_pos_m = np.array([6000, 6000])
        R_vel_m = np.array([1000, 1000])
    else:
        # Penalize horizontal modal displacement/velocity.  Higher modes carry
        # much less equivalent liquid mass, so progressively reduce their
        # weights instead of commanding aggressive high-frequency motion.
        pos_weights = []
        vel_weights = []
        for mode_idx in range(sloth_mode):
            scale = 0.1 ** mode_idx
            pos_weights.extend(scale * np.asarray(profile["modal_pos"]))
            vel_weights.extend(scale * np.asarray(profile["modal_vel"]))
        R_pos_m = np.array(pos_weights)
        R_vel_m = np.array(vel_weights)
        if not suppress_slosh:
            # Tracking-only NMPC baseline: same liquid model, initial state,
            # constraints, and payload weights, but no internal-state cost.
            R_pos_m.fill(0.0)
            R_vel_m.fill(0.0)


    Q_Fi = 0.01 * np.ones(n * 3)
    Q_fi = 0.01 * np.ones(n)

    controller_Q = np.hstack([R_pos, R_quat, R_vel, R_omega, R_qi, R_wi, R_pos_m, R_vel_m])
    controller_R = np.hstack([Q_Fi, Q_fi])

    return controller_Q, controller_R

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the point-mass or liquid-load NMPC simulation."
    )
    parser.add_argument("--mode", type=int, choices=(1, 2), default=2)
    parser.add_argument("--baseline", action="store_true",  # default=True,
                        help=("For mode 2, disable all explicit modal-state "
                              "and tangential-velocity penalties"))
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--hover-duration", type=float, default=8.0,
                        help="Terminal hover time appended after the mission")
    parser.add_argument("--decel-duration", type=float, default=2.0,
                        help="Smooth stopping time before terminal hover")
    parser.add_argument(
        "--case2-gains", choices=tuple(CASE2_GAIN_PROFILES),
        default="balanced", help="Case-2 NMPC gain profile",)
    parser.add_argument("--horizon", type=float, default=1.2)
    parser.add_argument("--nodes", type=int, default=18)
    parser.add_argument("--drones", type=int, choices=(3, 4), default=3)
    parser.add_argument("--reuse", action="store_true",
                        help="Load an existing archive instead of simulating")
    parser.add_argument("--no-visualization", action="store_true", default=False)
    args = parser.parse_args()

    if not all(np.isfinite(v) for v in (
            args.duration, args.hover_duration, args.decel_duration, args.horizon)):
        parser.error("durations and horizon must be finite")
    if args.duration <= 0 or args.horizon <= 0 or args.nodes < 1:
        parser.error("duration, horizon, and nodes must be positive")
    if args.hover_duration < 0 or not 0 <= args.decel_duration <= args.duration:
        parser.error("hover must be nonnegative and deceleration within the motion duration")
    if args.duration + args.hover_duration < args.horizon / args.nodes:
        parser.error("total duration must include at least one simulation step")
    if args.no_visualization:
        plt.switch_backend("Agg")
    os.makedirs("data", exist_ok=True)
    t_horizon = args.horizon
    n_nodes = args.nodes
    motion_duration = args.duration
    total_time_sim = motion_duration + args.hover_duration
    traj_num = 0
    N_drones = args.drones
    sloth_mode = args.mode
    suppress_slosh = not args.baseline
    if args.baseline and sloth_mode != 2:
        parser.error("--baseline is only defined for --mode 2")
    controller_Q, controller_R = get_gains(
        N_drones, sloth_mode, suppress_slosh=suppress_slosh,
        case2_gain_profile=args.case2_gains,
    )
    sys_config = system_config(t_horizon=t_horizon, n_nodes=n_nodes,
                               total_time_sim=total_time_sim,
                               N_drones=N_drones, sloth_mode=sloth_mode,
                               suppress_slosh=suppress_slosh,
                               hover_duration=args.hover_duration,
                               decel_duration=args.decel_duration,
                               case2_gain_profile=args.case2_gains)
    duration_tag = int(total_time_sim) if total_time_sim.is_integer() \
        else total_time_sim
    ref_traj_file = "data/ref_"+ \
                    f"drone_{N_drones}_"+ \
                    f"t_{duration_tag}.npz"
    ref_traj = get_ref_traj(sys_config, traj_num=traj_num, filename=ref_traj_file)

    result_suffix = "_baseline" if args.baseline else ""
    sim_data_file = "data/sim_no_obs_"+ \
                    f"mode_{sloth_mode}{result_suffix}_"+ \
                    f"drone_{N_drones}_"+ \
                    f"t_{duration_tag}.npz"
    if_run_simulator = not args.reuse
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
            theta=theta, phi=phi, dis_d2o=dis_d2o, dis_a2o=dis_a2o,
            dt=np.array(sys_config.dt),
            sloth_mode=np.array(sloth_mode),
            slosh_suppression_enabled=np.array(suppress_slosh),
            motion_duration=np.array(motion_duration),
            hover_duration=np.array(args.hover_duration),
            decel_duration=np.array(args.decel_duration),
            case2_gain_profile=np.array(args.case2_gains),
            state_weights=np.asarray(controller_Q),
            input_weights=np.asarray(controller_R),
            solver_time=np.asarray(controller.solver_time_history),
            solver_status=np.asarray(controller.solver_status_history),
            pendulum_lengths=np.asarray([
                p["l"] for p in getattr(sys_config, "pendulums", [])
            ]),
            pendulum_frequencies=np.asarray([
                p["omega_n"] for p in getattr(sys_config, "pendulums", [])
            ]),
            pendulum_masses=np.asarray([
                p["m"] for p in getattr(sys_config, "pendulums", [])
            ]),
            )
        sim_data = np.load(sim_data_file)
    else:
        try:
            print(" Simulation data...")
            sim_data = np.load(sim_data_file)
        except FileNotFoundError:
            parser.error(f"No simulation archive at {sim_data_file}; run without --reuse first")
    if_plot = not args.no_visualization
    if if_plot and sim_data is not None:
        cuavs_utils.visualize_results(sys_config, sim_data, ref_traj)
        _ani = cuavs_utils.visualize_environment(sys_config, sim_data=sim_data,
                                ref_traj=ref_traj,
                            point_down=True, plot_marble=True, if_plot_env=False)
    if if_plot:
        plt.show()
