"""
3D Fuel Slosh Model
===================
Based on:
  [5] Navabi & Reyhanoglu (Acta Astronautica, 2019) -- spherical pendulum EOM
  [6] Reyhanoglu & Hervas (Control Engineering Practice, 2012) -- multi-pendulum liquid model
  [7] Elke, Caverly et al. (IAC 2022) -- free particle approach

Toggle between mechanical analogies at the top of the file:

  SLOSH_MODEL = 'particles'  -- N free point masses (Elke et al.): unconstrained,
                                 wall contact spring-damper. Each particle is a
                                 different colour. Mass matrix: (6+3N)×(6+3N).

  SLOSH_MODEL = 'spring'     -- N spring-mass oscillators: potential-flow parameters
                                 (m_k, ω_k) from fill level, spring restoring force
                                 k_k·r_k added to each particle. Preferred for
                                 LOW fill (H_L/a < FILL_THRESHOLD) where the
                                 equivalent pendulum length l → ∞.

  SLOSH_MODEL = 'liquid'     -- N spherical pendulums: potential-flow parameters
                                 (m_k, l_k) from fill level, Rayleigh damping ε.
                                 Free surface rendered. Preferred for HIGH fill
                                 (H_L/a ≥ FILL_THRESHOLD).

  SLOSH_MODEL = 'auto'       -- Automatically selects 'spring' when
                                 FILL_LEVEL < FILL_THRESHOLD, else 'liquid'.
                                 Use this for thesis fill-level sweep experiments.

Model selection rationale (thesis note):
  Both spring-mass and pendulum models are mathematically equivalent at small
  amplitudes — they share the same natural frequency ω_n and sloshing mass m_n
  from linear potential-flow theory. The practical distinction is numerical:
  as fill level H_L → 0, the equivalent pendulum length l_n = g/ω_n² → ∞,
  making the pendulum parameterisation ill-conditioned. The spring-mass model
  expresses the same physics via k_n = m_n·ω_n², which stays well-conditioned
  at low fill. At moderate-to-high fill, l_n is finite and the pendulum model
  is physically intuitive, so 'liquid' is preferred.

State vectors:
  particles/spring: [p_o(3), q_o(4), v_o(3), w_o(3), q_i(12), w_i(12),
                      p_s1..pN(3N), v_s1..vN(3N)]              total = 37 + 6N
  liquid:           [p_o(3), q_o(4), v_o(3), w_o(3), q_i(12), w_i(12),
                      theta1,phi1,..,thetaN,phiN,
                      theta_dot1,phi_dot1,..,theta_dotN,phi_dotN] total = 37 + 4N
"""

# ============================================================
#  TOGGLE THESE BEFORE RUNNING
# ============================================================
SLOSH_MODEL    = 'liquid'  # 'particles' | 'spring' | 'liquid' | 'auto'
N_SLOSH        = 1        # number of particles / pendulum modes
FILL_LEVEL     = 0.25     # liquid fill fraction [0.1-0.9]
FILL_THRESHOLD = 0.25     # 'auto': below → 'spring', at/above → 'liquid'
                          # Rationale: at FILL_LEVEL=0.25 the first-mode pendulum
                          # length l₁ ≈ h (box half-height). Below this, l₁ > h
                          # which is geometrically inconsistent, so spring-mass is used.
DAMPING_EPS    = 0.05     # Rayleigh damping coefficient ε  (liquid mode)
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import casadi as cs
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
from cuavs_utils import skew_symmetric, unit_quat, q_to_rot_mat, hat, unit_vec
from env_config import setup_the_world

from controller_slosh import system_config, Cuavs_Load_Controller


# Particle colours -- cycles if N_SLOSH > len(list)
_PARTICLE_COLORS = ['#e74c3c', '#3498db', '#2ecc71',
                    '#f39c12', '#9b59b6', '#1abc9c', '#e67e22', '#34495e']


# ─────────────────────────────────────────────────────────────────────────────
# Helper: quaternion → rotation matrix (numpy, for visualisation)
# ─────────────────────────────────────────────────────────────────────────────
def _quat_to_R(q):
    """q = [qw, qx, qy, qz]  →  3×3 rotation matrix."""
    qw, qx, qy, qz = q
    return np.array([
        [1-2*(qy**2+qz**2),   2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)],
        [  2*(qx*qy+qw*qz), 1-2*(qx**2+qz**2),   2*(qy*qz-qw*qx)],
        [  2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx), 1-2*(qx**2+qy**2)],
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Liquid parameter identification (Reyhanoglu & Hervas 2012, Eq. 3-5)
# ─────────────────────────────────────────────────────────────────────────────
def compute_liquid_parameters(N_modes, fill_level, box_half_width, m_fluid, g=9.81):
    """
    Pendulum-analogy parameter identification for a rectangular box via
    linear potential-flow theory.

    Returns
    -------
    masses  : list of float (length N_modes)  -- pendulum bob masses [kg]
    lengths : list of float (length N_modes)  -- pendulum lengths    [m]
    m_fixed : float                           -- frozen (non-sloshing) mass [kg]
    """
    a   = box_half_width
    H_L = np.clip(fill_level, 0.05, 0.95) * 2.0 * a   # liquid height [m]

    masses, lengths = [], []
    for n in range(1, N_modes + 1):
        k       = 2 * n - 1                          # Dodge (2000) Eq. 1.19a: odd modes only
        arg     = k * np.pi * H_L / a
        omega_n = np.sqrt(k * np.pi * g / a * np.tanh(arg))
        l_n     = g / omega_n**2
        m_n     = m_fluid * 8.0 * np.tanh(arg) / (k**3 * np.pi**3 * (H_L / a))
        masses.append(m_n)
        lengths.append(l_n)

    m_fixed = max(0.0, m_fluid - sum(masses))
    return masses, lengths, m_fixed


# ─────────────────────────────────────────────────────────────────────────────
# Feedforward tilt helper (shared by both classes)
# ─────────────────────────────────────────────────────────────────────────────
def _tilt_quat_from_accel(a_ref, max_tilt_deg=25.0):
    """
    Quaternion [w,x,y,z] aligning the box floor with effective gravity
    g_eff = g_world − a_ref.  Clamped to max_tilt_deg from vertical.
    """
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
# CLASS 1 — N free point masses (particles mode)
# ─────────────────────────────────────────────────────────────────────────────
class Cuavs_Load_Controller_Particles(Cuavs_Load_Controller):
    """
    N free point masses inside the box, each with its own Cartesian position
    and velocity in the body frame.

    The coupled mass matrix M is (6+3N)×(6+3N):

        [m_total·I₃,  0,       m₁·Rₒ, …, mₙ·Rₒ  ]
        [0,           J_tot,   m₁·[r₁]×, …       ]
        [Rₒᵀ,        -[r₁]×,  I₃, 0, …, 0       ]
        [Rₒᵀ,        -[r₂]×,  0,  I₃, …, 0       ]
        …

    Each particle gets a soft-spring/damper wall contact (same as FreeMass).
    """

    def __init__(self, n_slosh=N_SLOSH, *args, **kwargs):
        self.N_s = n_slosh
        # Initial positions: particles spread around center
        offsets = np.linspace(-0.15, 0.15, n_slosh)
        p0 = []
        for k in range(n_slosh):
            p0 += [offsets[k], 0.0, 0.0]   # [x, y, z] for each particle
        super().__init__(*args, **kwargs)
        self.marble_p0 = p0   # overwrite after parent __init__

    def config_ocp(self):
        N_drones = self.sys_config.n
        N_s      = self.N_s

        # ── state variables (rigid body + cables) ────────────────────────
        p_o   = cs.SX.sym('p_o',   3)
        q_o   = cs.SX.sym('q_o',   4)
        v_o   = cs.SX.sym('v_o',   3)
        w_o_B = cs.SX.sym('w_o_B', 3)
        q_i   = [cs.SX.sym(f'q_i_{i}', 3) for i in range(N_drones)]
        w_i   = [cs.SX.sym(f'w_i_{i}', 3) for i in range(N_drones)]
        R_o   = q_to_rot_mat(q_o)

        # ── slosh particle states ─────────────────────────────────────────
        # Order in x: [p_s_0, p_s_1, ..., p_s_{N-1}, v_s_0, ..., v_s_{N-1}]
        p_s = [cs.SX.sym(f'p_s{k}', 3) for k in range(N_s)]
        v_s = [cs.SX.sym(f'v_s{k}', 3) for k in range(N_s)]

        x = cs.vertcat(p_o, q_o, v_o, w_o_B, *q_i, *w_i, *p_s, *v_s)

        # ── control variables ─────────────────────────────────────────────
        F_i = [cs.SX.sym(f'F_{i}', 3) for i in range(N_drones)]
        f_i = [cs.SX.sym(f'f_t_{i}', 1) for i in range(N_drones)]
        u   = cs.vertcat(*F_i, *f_i)

        nx  = x.size1()
        nu  = u.size1()
        n_p = nx + nu + nu
        p   = cs.SX.sym('p', n_p)

        # ── physical parameters ───────────────────────────────────────────
        m_o      = self.sys_config.mo
        J_o      = cs.SX(self.sys_config.Jo_mat)
        m_d      = self.sys_config.mdi
        l_list   = self.sys_config.l_i
        r_B_list = self.sys_config.ri_B
        g_sym    = cs.vertcat(0, 0, -9.81)
        I3       = cs.SX.eye(3)

        # Each particle has equal share of fluid mass
        m_fluid  = self.sys_config.mm
        m_k      = [m_fluid / N_s] * N_s
        m_total  = m_o + m_fluid

        # ── J_total and J_dot (summed over all particles) ─────────────────
        J_total    = J_o
        J_dot_total = cs.SX.zeros(3, 3)
        for k in range(N_s):
            r, v, mk = p_s[k], v_s[k], m_k[k]
            J_total = J_total + mk * cs.vertcat(
                cs.horzcat( r[1]**2+r[2]**2, -r[0]*r[1],        -r[0]*r[2]),
                cs.horzcat(-r[1]*r[0],         r[0]**2+r[2]**2, -r[1]*r[2]),
                cs.horzcat(-r[2]*r[0],        -r[2]*r[1],         r[0]**2+r[1]**2)
            )
            J_dot_total = J_dot_total + mk * cs.vertcat(
                cs.horzcat( 2*(r[1]*v[1]+r[2]*v[2]),  -(r[0]*v[1]+r[1]*v[0]),  -(r[0]*v[2]+r[2]*v[0])),
                cs.horzcat(-(r[1]*v[0]+r[0]*v[1]),     2*(r[0]*v[0]+r[2]*v[2]), -(r[1]*v[2]+r[2]*v[1])),
                cs.horzcat(-(r[2]*v[0]+r[0]*v[2]),    -(r[2]*v[1]+r[1]*v[2]),   2*(r[0]*v[0]+r[1]*v[1]))
            )

        # ── (6+3N)×(6+3N) coupled mass matrix ────────────────────────────
        M_row0 = cs.horzcat(m_total * I3, cs.SX.zeros(3, 3),
                            *[m_k[k] * R_o         for k in range(N_s)])
        M_row1 = cs.horzcat(cs.SX.zeros(3, 3), J_total,
                            *[m_k[k] * hat(p_s[k]) for k in range(N_s)])
        p_rows = []
        for j in range(N_s):
            cols = [R_o.T, -hat(p_s[j])]
            for kk in range(N_s):
                cols.append(I3 if kk == j else cs.SX.zeros(3, 3))
            p_rows.append(cs.horzcat(*cols))

        M = cs.vertcat(M_row0, M_row1, *p_rows)

        # ── cable forces ──────────────────────────────────────────────────
        F_l   = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit    = unit_vec(q_i[i])
            tension_vec = f_i[i] * q_i_unit
            F_l   += tension_vec
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec)

        # ── RHS b ─────────────────────────────────────────────────────────
        # Translational nonlinear terms (Coriolis/centripetal from each particle)
        nonlin_trans = cs.SX.zeros(3, 1)
        ang_mom      = cs.SX.zeros(3, 1)
        for k in range(N_s):
            nonlin_trans += m_k[k] * R_o @ (
                2 * cs.cross(w_o_B, v_s[k]) + cs.cross(w_o_B, cs.cross(w_o_B, p_s[k]))
            )
            ang_mom += m_k[k] * cs.cross(p_s[k], v_s[k])

        b_force  = F_l + m_total * g_sym - nonlin_trans
        b_torque = (tau_l
                    - cs.cross(w_o_B, J_total @ w_o_B)
                    - J_dot_total @ w_o_B
                    - cs.cross(w_o_B, ang_mom))
        b_marble = [
            R_o.T @ g_sym - (
                cs.cross(w_o_B, cs.cross(w_o_B, p_s[k])) + 2 * cs.cross(w_o_B, v_s[k])
            )
            for k in range(N_s)
        ]

        b = cs.vertcat(b_force, b_torque, *b_marble)

        # ── solve for accelerations ───────────────────────────────────────
        accels    = cs.solve(M, b)
        a_o       = accels[0:3]
        alpha_o_B = accels[3:6]
        a_m       = [accels[6+3*k : 9+3*k] for k in range(N_s)]

        quat_dot = 0.5 * cs.mtimes(skew_symmetric(w_o_B), q_o)

        # ── wall contact (smooth spring-damper, same as FreeMass) ──────────
        k_w  = self.sys_config.k_wall
        d_w  = self.sys_config.d_wall
        ep   = self.sys_config.eps
        hw   = self.sys_config.w
        hd   = self.sys_config.d
        hh   = self.sys_config.h

        def soft_pos(val):
            return 0.5 * (cs.sqrt(val**2 + ep**2) + val)

        def wall_force(pos, vel, half_width):
            act_p = 0.5 * (1 + cs.tanh(( pos - half_width) / ep))
            act_n = 0.5 * (1 + cs.tanh((-half_width - pos) / ep))
            f_sp  = -k_w * soft_pos(pos - half_width) + k_w * soft_pos(-half_width - pos)
            f_dm  = -(act_p + act_n) * d_w * vel
            return f_sp + f_dm

        a_m_adj = []
        for k in range(N_s):
            mk = m_k[k]
            fx = wall_force(p_s[k][0], v_s[k][0], hw)
            fy = wall_force(p_s[k][1], v_s[k][1], hd)
            fz = wall_force(p_s[k][2], v_s[k][2], hh)
            a_m_adj.append(a_m[k] + cs.vertcat(fx, fy, fz) / mk)

        # ── cable kinematics (unchanged) ───────────────────────────────────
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

            dot_q_i  = cs.cross(w_i[i], q_i_unit)
            dot_w_i  = -cs.cross(q_i_unit, F_i[i]) / (md_i * l_i)
            qi_d.append(dot_q_i)
            wi_d.append(dot_w_i)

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
                    cs.norm_2(pos_di - pos_dk),
                    cs.norm_2(pos_di - pos_dk_h),
                    cs.norm_2(pos_di - pos_ak),
                    cs.norm_2(pos_di_h - pos_dk_h),
                    cs.norm_2(pos_di_h - pos_ak),
                ])

        # ── full state derivative ──────────────────────────────────────────
        # [p_s_0..N-1, v_s_0..N-1] → derivatives = [v_s_0..N-1, a_m_adj_0..N-1]
        dot_states  = [v_o, quat_dot, a_o, alpha_o_B]
        dot_states += qi_d + wi_d
        dot_states += list(v_s)          # d/dt p_sk = v_sk
        dot_states += a_m_adj            # d/dt v_sk = a_m_adj_k

        f_expl = cs.vertcat(*dot_states)

        # ── acados model ───────────────────────────────────────────────────
        model           = AcadosModel()
        x_dot           = cs.SX.sym('x_dot', f_expl.shape)
        model.xdot      = x_dot
        model.f_expl_expr = f_expl
        model.f_impl_expr = x_dot - f_expl
        model.x         = x
        model.u         = u
        model.p         = p
        model.name      = "cuavs_slosh_particles_v2"

        # ── OCP ────────────────────────────────────────────────────────────
        ocp = AcadosOcp()
        ocp.model                    = model
        ocp.dims.N                   = self.N
        ocp.code_export_directory    = 'c_generated_code_slosh_particles_v2'
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf        = self.T
        ocp.parameter_values = np.hstack([np.zeros(3), [1,0,0,0], np.zeros(n_p - 7)])

        # ── cost ───────────────────────────────────────────────────────────
        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        x_ref_sym = model.p[:nx]
        u_ref_sym = model.p[nx: nx+nu]
        u_pre_sym = model.p[nx+nu: nx+nu+nu]

        state_error   = x_ref_sym - x
        control_error = u_ref_sym - u
        delta_u       = u_pre_sym - u

        running_cost = state_error.T   @ np.diag(self.q_diagonal) @ state_error
        control_cost = control_error.T @ np.diag(self.r_cost)     @ control_error
        smooth_u     = 0.5 * cs.dot(delta_u, delta_u)

        # Tilt-alignment cost (same logic as FreeMass -- drives particles toward center)
        omega_n = 3.0
        zeta    = 0.7
        k_tilt  = 60.0
        g_eff_B = R_o.T @ (g_sym - a_o)
        # Mean particle position and velocity in body frame
        r_mean  = sum(p_s) / N_s
        v_mean  = sum(v_s) / N_s
        desired_lat = -(omega_n**2) * r_mean[:2] - (2.*zeta*omega_n) * v_mean[:2]
        tilt_err    = g_eff_B[:2] - desired_lat
        tilt_cost   = k_tilt * cs.dot(tilt_err, tilt_err)

        model.cost_expr_ext_cost   = running_cost + control_cost + smooth_u
        model.cost_expr_ext_cost_e = running_cost

        # ── initial reference ──────────────────────────────────────────────
        x_ref_np    = np.zeros(nx)
        x_ref_np[3] = 1
        for _i in range(N_drones):
            x_ref_np[13 + _i * 3 + 2] = 1
        # Particles reference: stay at box center (zeros -- already set)

        ocp.cost.yref        = np.concatenate((x_ref_np, np.zeros(nu)))
        ocp.cost.yref_e      = x_ref_np
        ocp.constraints.x0   = x_ref_np

        # ── inequality constraints ─────────────────────────────────────────
        if not self.obs_avoid:
            obs_terms = []

        flip_upright      = 1 - 2 * (q_o[1]**2 + q_o[2]**2)
        hard_orient_terms = [flip_upright]

        order_terms = []
        for _i in range(N_drones):
            _k  = (_i + 1) % N_drones
            d_i = pos_di_list[_i] - p_o
            d_k = pos_di_list[_k] - p_o
            order_terms.append(d_i[0] * d_k[1] - d_i[1] * d_k[0])

        orient_terms = [flip_upright]

        h_inq_len = (len(inter_dis_terms) + len(obs_terms)
                     + len(hard_orient_terms) + len(tension_f)
                     + len(orient_terms) + len(order_terms))
        lh_inq = np.zeros(h_inq_len)
        uh_inq = np.zeros(h_inq_len)

        idx_s, idx_e = 0, len(inter_dis_terms)
        lh_inq[idx_s:idx_e] = self.inter_min_dis;  uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(obs_terms)
        lh_inq[idx_s:idx_e] = self.obs_min_dis;    uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(hard_orient_terms)
        lh_inq[idx_s:idx_e] = np.cos(np.pi/4);     uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(tension_f)
        lh_inq[idx_s:idx_e] = -1e-3;               uh_inq[idx_s:idx_e] = 1e-3
        idx_s = idx_e; idx_e += len(orient_terms)
        lh_inq[idx_s:idx_e] = np.cos(np.pi/6);     uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(order_terms)
        lh_inq[idx_s:idx_e] = 0.01;                uh_inq[idx_s:idx_e] = 1e6

        _all_h = (inter_dis_terms + obs_terms + hard_orient_terms
                  + tension_f + orient_terms + order_terms)
        h_inq  = cs.vertcat(*_all_h) if _all_h else cs.vertcat(cs.SX())

        lb_wi  = np.tile(self.wi_min, self.n)
        ub_wi  = np.tile(self.wi_max, self.n)

        # Soft marble position bounds (3 per particle)
        hw_arr = np.tile([hw, hd, hh], N_s)
        lb_pos = -hw_arr
        ub_pos =  hw_arr
        pos_m_expr = model.x[self.wi_e : self.wi_e + 3*N_s]

        h_state = cs.vertcat(model.x[self.wi_s : self.wi_e], pos_m_expr)
        ocp.model.con_h_expr = cs.vertcat(h_inq, h_state)
        ocp.constraints.lh   = np.concatenate([lh_inq, lb_wi, lb_pos])
        ocp.constraints.uh   = np.concatenate([uh_inq, ub_wi, ub_pos])

        noslack  = len(inter_dis_terms) + len(obs_terms) + len(hard_orient_terms)
        n_wi     = self.wi_e - self.wi_s
        slack    = n_wi + len(tension_f) + len(orient_terms) + len(order_terms) + 3*N_s
        ns_total = noslack + slack
        ocp.constraints.idxsh = np.arange(noslack, ns_total)
        ocp.constraints.lsh   = np.zeros(slack)
        ocp.constraints.ush   = np.zeros(slack)

        Z_base = np.concatenate([1e6*np.ones(n_wi + len(tension_f) + len(orient_terms)),
                                  1e4*np.ones(len(order_terms)),
                                  1e7*np.ones(3*N_s)])
        z_base = np.concatenate([1e3*np.ones(n_wi + len(tension_f) + len(orient_terms)),
                                  1e2*np.ones(len(order_terms)),
                                  1e4*np.ones(3*N_s)])
        ocp.cost.Zl = Z_base;  ocp.cost.Zu = Z_base
        ocp.cost.zl = z_base;  ocp.cost.zu = z_base

        ubu = np.concatenate(([self.Fi_max]*3 * self.n, [self.fi_max]*self.n))
        lbu = np.concatenate(([self.Fi_min]*3 * self.n, [self.fi_min]*self.n))
        ocp.constraints.lbu   = lbu
        ocp.constraints.ubu   = ubu
        ocp.constraints.idxbu = np.arange(nu)

        ocp.solver_options.qp_solver        = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.nlp_solver_type  = 'SQP_RTI'
        ocp.solver_options.hessian_approx   = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type  = 'ERK'
        ocp.solver_options.ext_fun_compile_flags = '-O0'  # fast compile (skip optimisation)
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)

    def run_simulation(self, ref_traj, stride=1):
        """Override: feedforward tilt + zero marble references for all particles."""
        vel_ref = np.array(ref_traj["vel"])
        n_T     = vel_ref.shape[0]

        tilt_quat = np.tile([1., 0., 0., 0.], (n_T, 1))
        for t in range(n_T - 1):
            a_ref       = (vel_ref[t+1] - vel_ref[t]) / self.dt
            tilt_quat[t] = _tilt_quat_from_accel(a_ref)
        tilt_quat[-1] = tilt_quat[-2]

        ref_traj_mod           = dict(ref_traj)
        ref_traj_mod["quat"]   = tilt_quat
        ref_traj_mod["pos_m"]  = np.zeros((n_T, 3 * self.N_s))
        ref_traj_mod["vel_m"]  = np.zeros((n_T, 3 * self.N_s))
        return super().run_simulation(ref_traj_mod, stride=stride)


# ─────────────────────────────────────────────────────────────────────────────
# CLASS 2 — N spring-mass oscillators (spring mode, low fill)
# ─────────────────────────────────────────────────────────────────────────────
class Cuavs_Load_Controller_Spring(Cuavs_Load_Controller_Particles):
    """
    N spring-mass oscillators: same state and mass matrix as the particles class,
    but each particle has a linear restoring spring towards the box centre:

        F_spring_k = -k_k · r_k      (body frame)
        a_spring_k = -ω_k² · r_k     (added to particle acceleration)

    where k_k = m_k · ω_k² and ω_k is identified from fill level via
    linear potential-flow theory.  This is mathematically equivalent to the
    pendulum model but numerically better at low fill (l_k → ∞ when H_L → 0).

    Inherits everything from Cuavs_Load_Controller_Particles and only overrides
    config_ocp to insert the spring term.
    """

    def __init__(self, fill_level=FILL_LEVEL, **kwargs):
        self.fill_level = fill_level
        super().__init__(**kwargs)

    def config_ocp(self):
        # Resolve spring constants from potential-flow parameters
        m_fluid = self.sys_config.mm
        box_hw  = self.sys_config.w
        m_k_np, l_k_np, m_fixed_np = compute_liquid_parameters(
            self.N_s, self.fill_level, box_hw, m_fluid)
        # ω_k² = g / l_k  →  spring stiffness per unit mass
        omega_sq = [9.81 / lk for lk in l_k_np]

        # ---- identical to Particles.config_ocp except for the spring term ----
        N_drones = self.sys_config.n
        N_s      = self.N_s

        p_o   = cs.SX.sym('p_o',   3)
        q_o   = cs.SX.sym('q_o',   4)
        v_o   = cs.SX.sym('v_o',   3)
        w_o_B = cs.SX.sym('w_o_B', 3)
        q_i   = [cs.SX.sym(f'q_i_{i}', 3) for i in range(N_drones)]
        w_i   = [cs.SX.sym(f'w_i_{i}', 3) for i in range(N_drones)]
        R_o   = q_to_rot_mat(q_o)

        p_s = [cs.SX.sym(f'p_s{k}', 3) for k in range(N_s)]
        v_s = [cs.SX.sym(f'v_s{k}', 3) for k in range(N_s)]

        x = cs.vertcat(p_o, q_o, v_o, w_o_B, *q_i, *w_i, *p_s, *v_s)

        F_i = [cs.SX.sym(f'F_{i}', 3) for i in range(N_drones)]
        f_i = [cs.SX.sym(f'f_t_{i}', 1) for i in range(N_drones)]
        u   = cs.vertcat(*F_i, *f_i)

        nx  = x.size1()
        nu  = u.size1()
        n_p = nx + nu + nu
        p   = cs.SX.sym('p', n_p)

        m_o      = self.sys_config.mo
        J_o      = cs.SX(self.sys_config.Jo_mat)
        m_d      = self.sys_config.mdi
        l_list   = self.sys_config.l_i
        r_B_list = self.sys_config.ri_B
        g_sym    = cs.vertcat(0, 0, -9.81)
        I3       = cs.SX.eye(3)

        # Use potential-flow masses; remaining fluid is frozen with the box
        m_k   = m_k_np
        m_total = m_o + m_fixed_np + sum(m_k)

        # J_total and J_dot
        J_total     = J_o
        J_dot_total = cs.SX.zeros(3, 3)
        for k in range(N_s):
            r, v, mk = p_s[k], v_s[k], m_k[k]
            J_total = J_total + mk * cs.vertcat(
                cs.horzcat( r[1]**2+r[2]**2, -r[0]*r[1],        -r[0]*r[2]),
                cs.horzcat(-r[1]*r[0],         r[0]**2+r[2]**2, -r[1]*r[2]),
                cs.horzcat(-r[2]*r[0],        -r[2]*r[1],         r[0]**2+r[1]**2)
            )
            J_dot_total = J_dot_total + mk * cs.vertcat(
                cs.horzcat( 2*(r[1]*v[1]+r[2]*v[2]),  -(r[0]*v[1]+r[1]*v[0]),  -(r[0]*v[2]+r[2]*v[0])),
                cs.horzcat(-(r[1]*v[0]+r[0]*v[1]),     2*(r[0]*v[0]+r[2]*v[2]), -(r[1]*v[2]+r[2]*v[1])),
                cs.horzcat(-(r[2]*v[0]+r[0]*v[2]),    -(r[2]*v[1]+r[1]*v[2]),   2*(r[0]*v[0]+r[1]*v[1]))
            )

        # Mass matrix (same structure as particles)
        M_row0 = cs.horzcat(m_total * I3, cs.SX.zeros(3, 3),
                            *[m_k[k] * R_o         for k in range(N_s)])
        M_row1 = cs.horzcat(cs.SX.zeros(3, 3), J_total,
                            *[m_k[k] * hat(p_s[k]) for k in range(N_s)])
        p_rows = []
        for j in range(N_s):
            cols = [R_o.T, -hat(p_s[j])]
            for kk in range(N_s):
                cols.append(I3 if kk == j else cs.SX.zeros(3, 3))
            p_rows.append(cs.horzcat(*cols))
        M = cs.vertcat(M_row0, M_row1, *p_rows)

        # Cable forces
        F_l   = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit    = unit_vec(q_i[i])
            tension_vec = f_i[i] * q_i_unit
            F_l   += tension_vec
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec)

        # RHS
        nonlin_trans = cs.SX.zeros(3, 1)
        ang_mom      = cs.SX.zeros(3, 1)
        for k in range(N_s):
            nonlin_trans += m_k[k] * R_o @ (
                2 * cs.cross(w_o_B, v_s[k]) + cs.cross(w_o_B, cs.cross(w_o_B, p_s[k]))
            )
            ang_mom += m_k[k] * cs.cross(p_s[k], v_s[k])

        b_force  = F_l + m_total * g_sym - nonlin_trans
        b_torque = (tau_l
                    - cs.cross(w_o_B, J_total @ w_o_B)
                    - J_dot_total @ w_o_B
                    - cs.cross(w_o_B, ang_mom))

        # ── KEY DIFFERENCE: spring restoring force added to each particle ──
        b_marble = [
            R_o.T @ g_sym
            - (cs.cross(w_o_B, cs.cross(w_o_B, p_s[k])) + 2 * cs.cross(w_o_B, v_s[k]))
            - omega_sq[k] * p_s[k]   # ← spring: -ω_k² · r_k  (body frame)
            for k in range(N_s)
        ]

        b = cs.vertcat(b_force, b_torque, *b_marble)

        accels    = cs.solve(M, b)
        a_o       = accels[0:3]
        alpha_o_B = accels[3:6]
        a_m       = [accels[6+3*k : 9+3*k] for k in range(N_s)]

        quat_dot = 0.5 * cs.mtimes(skew_symmetric(w_o_B), q_o)

        # Wall contact (same as particles)
        k_w  = self.sys_config.k_wall
        d_w  = self.sys_config.d_wall
        ep   = self.sys_config.eps
        hw   = self.sys_config.w
        hd   = self.sys_config.d
        hh   = self.sys_config.h

        def soft_pos(val):
            return 0.5 * (cs.sqrt(val**2 + ep**2) + val)

        def wall_force(pos, vel, half_width):
            act_p = 0.5 * (1 + cs.tanh(( pos - half_width) / ep))
            act_n = 0.5 * (1 + cs.tanh((-half_width - pos) / ep))
            f_sp  = -k_w * soft_pos(pos - half_width) + k_w * soft_pos(-half_width - pos)
            f_dm  = -(act_p + act_n) * d_w * vel
            return f_sp + f_dm

        a_m_adj = []
        for k in range(N_s):
            mk = m_k[k]
            fx = wall_force(p_s[k][0], v_s[k][0], hw)
            fy = wall_force(p_s[k][1], v_s[k][1], hd)
            fz = wall_force(p_s[k][2], v_s[k][2], hh)
            a_m_adj.append(a_m[k] + cs.vertcat(fx, fy, fz) / mk)

        # Cable kinematics (copy from particles)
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
            dot_q_i  = cs.cross(w_i[i], q_i_unit)
            dot_w_i  = -cs.cross(q_i_unit, F_i[i]) / (md_i * l_i)
            qi_d.append(dot_q_i)
            wi_d.append(dot_w_i)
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

        dot_states  = [v_o, quat_dot, a_o, alpha_o_B]
        dot_states += qi_d + wi_d
        dot_states += list(v_s)
        dot_states += a_m_adj

        f_expl = cs.vertcat(*dot_states)

        model             = AcadosModel()
        x_dot             = cs.SX.sym('x_dot', f_expl.shape)
        model.xdot        = x_dot
        model.f_expl_expr = f_expl
        model.f_impl_expr = x_dot - f_expl
        model.x           = x
        model.u           = u
        model.p           = p
        model.name        = getattr(self, '_MODEL_NAME', 'cuavs_slosh_spring_v2')

        ocp = AcadosOcp()
        ocp.model                    = model
        ocp.dims.N                   = self.N
        ocp.code_export_directory    = getattr(self, '_CODE_DIR', 'c_generated_code_slosh_spring_v2')
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf        = self.T
        ocp.parameter_values = np.hstack([np.zeros(3), [1,0,0,0], np.zeros(n_p - 7)])

        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        x_ref_sym = model.p[:nx]
        u_ref_sym = model.p[nx: nx+nu]
        u_pre_sym = model.p[nx+nu: nx+nu+nu]

        state_error   = x_ref_sym - x
        control_error = u_ref_sym - u
        delta_u       = u_pre_sym - u

        running_cost = state_error.T   @ np.diag(self.q_diagonal) @ state_error
        control_cost = control_error.T @ np.diag(self.r_cost)     @ control_error
        smooth_u     = 0.5 * cs.dot(delta_u, delta_u)

        omega_n = 3.0;  zeta = 0.7;  k_tilt = 60.0
        g_eff_B     = R_o.T @ (g_sym - a_o)
        r_mean      = sum(p_s) / N_s
        v_mean      = sum(v_s) / N_s
        desired_lat = -(omega_n**2) * r_mean[:2] - (2.*zeta*omega_n) * v_mean[:2]
        tilt_cost   = k_tilt * cs.dot(g_eff_B[:2] - desired_lat, g_eff_B[:2] - desired_lat)

        model.cost_expr_ext_cost   = running_cost + control_cost + smooth_u
        model.cost_expr_ext_cost_e = running_cost

        x_ref_np    = np.zeros(nx)
        x_ref_np[3] = 1
        for _i in range(N_drones):
            x_ref_np[13 + _i * 3 + 2] = 1

        ocp.cost.yref        = np.concatenate((x_ref_np, np.zeros(nu)))
        ocp.cost.yref_e      = x_ref_np
        ocp.constraints.x0   = x_ref_np

        if not self.obs_avoid:
            obs_terms = []

        flip_upright      = 1 - 2 * (q_o[1]**2 + q_o[2]**2)
        hard_orient_terms = [flip_upright]
        order_terms       = []
        for _i in range(N_drones):
            _k  = (_i + 1) % N_drones
            d_i = pos_di_list[_i] - p_o
            d_k = pos_di_list[_k] - p_o
            order_terms.append(d_i[0]*d_k[1] - d_i[1]*d_k[0])
        orient_terms = [flip_upright]

        h_inq_len = (len(inter_dis_terms) + len(obs_terms) + len(hard_orient_terms)
                     + len(tension_f) + len(orient_terms) + len(order_terms))
        lh_inq = np.zeros(h_inq_len);  uh_inq = np.zeros(h_inq_len)
        idx_s, idx_e = 0, len(inter_dis_terms)
        lh_inq[idx_s:idx_e] = self.inter_min_dis;  uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(obs_terms)
        lh_inq[idx_s:idx_e] = self.obs_min_dis;    uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(hard_orient_terms)
        lh_inq[idx_s:idx_e] = np.cos(np.pi/4);     uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(tension_f)
        lh_inq[idx_s:idx_e] = -1e-3;               uh_inq[idx_s:idx_e] = 1e-3
        idx_s = idx_e; idx_e += len(orient_terms)
        lh_inq[idx_s:idx_e] = np.cos(np.pi/6);     uh_inq[idx_s:idx_e] = 1e6
        idx_s = idx_e; idx_e += len(order_terms)
        lh_inq[idx_s:idx_e] = 0.01;                uh_inq[idx_s:idx_e] = 1e6

        _all_h = (inter_dis_terms + obs_terms + hard_orient_terms
                  + tension_f + orient_terms + order_terms)
        h_inq  = cs.vertcat(*_all_h) if _all_h else cs.vertcat(cs.SX())

        lb_wi  = np.tile(self.wi_min, self.n)
        ub_wi  = np.tile(self.wi_max, self.n)
        hw_arr = np.tile([hw, hd, hh], N_s)
        pos_m_expr = model.x[self.wi_e : self.wi_e + 3*N_s]
        h_state = cs.vertcat(model.x[self.wi_s : self.wi_e], pos_m_expr)
        ocp.model.con_h_expr = cs.vertcat(h_inq, h_state)
        ocp.constraints.lh   = np.concatenate([lh_inq, lb_wi, -hw_arr])
        ocp.constraints.uh   = np.concatenate([uh_inq, ub_wi,  hw_arr])

        noslack  = len(inter_dis_terms) + len(obs_terms) + len(hard_orient_terms)
        n_wi     = self.wi_e - self.wi_s
        slack    = n_wi + len(tension_f) + len(orient_terms) + len(order_terms) + 3*N_s
        ns_total = noslack + slack
        ocp.constraints.idxsh = np.arange(noslack, ns_total)
        ocp.constraints.lsh   = np.zeros(slack)
        ocp.constraints.ush   = np.zeros(slack)
        Z_base = np.concatenate([1e6*np.ones(n_wi + len(tension_f) + len(orient_terms)),
                                  1e4*np.ones(len(order_terms)), 1e7*np.ones(3*N_s)])
        z_base = np.concatenate([1e3*np.ones(n_wi + len(tension_f) + len(orient_terms)),
                                  1e2*np.ones(len(order_terms)), 1e4*np.ones(3*N_s)])
        ocp.cost.Zl = Z_base;  ocp.cost.Zu = Z_base
        ocp.cost.zl = z_base;  ocp.cost.zu = z_base

        ubu = np.concatenate(([self.Fi_max]*3*self.n, [self.fi_max]*self.n))
        lbu = np.concatenate(([self.Fi_min]*3*self.n, [self.fi_min]*self.n))
        ocp.constraints.lbu   = lbu
        ocp.constraints.ubu   = ubu
        ocp.constraints.idxbu = np.arange(nu)

        ocp.solver_options.qp_solver        = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N = 5
        ocp.solver_options.nlp_solver_type  = 'SQP_RTI'
        ocp.solver_options.hessian_approx   = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type  = 'ERK'
        ocp.solver_options.ext_fun_compile_flags = '-O0'  # fast compile (skip optimisation)
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)


# ─────────────────────────────────────────────────────────────────────────────
# CLASS 3 — Liquid slosh via Cartesian spring-pendulum (avoids angle singularity)
# ─────────────────────────────────────────────────────────────────────────────
class Cuavs_Load_Controller_Liquid(Cuavs_Load_Controller_Spring):
    """
    Liquid slosh model using potential-flow pendulum parameters (Reyhanoglu & Hervas 2012).

    Internally uses the same Cartesian spring-mass dynamics as SloshSpring:
      - state: [p_s1..pN, v_s1..vN]  (body-frame Cartesian, no coordinate singularity)
      - restoring force: a_spring = -omega_k^2 * p_sk,  omega_k = sqrt(g / l_k)

    This avoids the spherical-coordinate singularities (sin(theta)→0 at theta=0 or pi)
    that caused ACADOS_NAN_DETECTED in the previous angle-based implementation.
    The physics are identical to the pendulum model for small oscillations, which is
    the regime the MPC operates in.

    A unique model name forces a fresh acados compile separate from the spring model.
    """
    _MODEL_NAME = "cuavs_slosh_liquid_v5"
    _CODE_DIR   = "c_generated_code_slosh_liquid_v5"

    def __init__(self, n_slosh=N_SLOSH, fill_level=FILL_LEVEL, *args, **kwargs):
        super().__init__(n_slosh=n_slosh, fill_level=fill_level, *args, **kwargs)
        # Small offset from centre (not exactly zero) so the coupling block of M
        # is non-degenerate from step 0, giving the GAUSS_NEWTON Hessian full rank.
        self.marble_p0 = list(np.tile([0.05, 0.05, 0.0], n_slosh))

    # config_ocp and run_simulation inherited from Cuavs_Load_Controller_Spring.
    # The _MODEL_NAME / _CODE_DIR class attributes above route Spring's config_ocp
    # to a separate acados compiled binary so liquid and spring don't share code.



# ─────────────────────────────────────────────────────────────────────────────
# Cost weights
# ─────────────────────────────────────────────────────────────────────────────
def get_gains_particles(n_slosh=N_SLOSH):
    n = 4
    R_pos   = np.array([200, 200, 500]) * 20
    R_quat  = np.array([2000, 2000, 2000, 2000])
    R_vel   = np.array([100, 100, 200])
    R_omega = np.array([50, 50, 50])
    R_qi    = np.array([100, 100, 100] * n)
    R_wi    = np.array([50, 50, 50] * n)
    # Slosh state: [p_s1..pN, v_s1..vN] -- all particles weighted at box center
    R_pos_m = np.tile([1500, 1500, 800],  n_slosh)   # position of each particle
    R_vel_m = np.tile([150,  150,  80],   n_slosh)   # velocity of each particle
    Q_Fi    = 0.01 * np.ones(n * 3)
    Q_fi    = 0.01 * np.ones(n)
    Q = np.hstack([R_pos, R_quat, R_vel, R_omega, R_qi, R_wi, R_pos_m, R_vel_m])
    R = np.hstack([Q_Fi, Q_fi])
    return Q, R


def get_gains_spring(n_slosh=N_SLOSH):
    """Same structure as particles but weights tuned for spring-mass mode."""
    n = 4
    R_pos   = np.array([200, 200, 500]) * 20
    R_quat  = np.array([2000, 2000, 2000, 2000])
    R_vel   = np.array([100, 100, 200])
    R_omega = np.array([50, 50, 50])
    R_qi    = np.array([100, 100, 100] * n)
    R_wi    = np.array([50, 50, 50] * n)
    # Spring masses should stay near centre -- higher position weight than free particles
    R_pos_m = np.tile([2000, 2000, 1000], n_slosh)
    R_vel_m = np.tile([200,  200,  100],  n_slosh)
    Q_Fi    = 0.01 * np.ones(n * 3)
    Q_fi    = 0.01 * np.ones(n)
    Q = np.hstack([R_pos, R_quat, R_vel, R_omega, R_qi, R_wi, R_pos_m, R_vel_m])
    R = np.hstack([Q_Fi, Q_fi])
    return Q, R


def get_gains_liquid(n_slosh=N_SLOSH):
    """
    Gains for SloshLiquid, which now uses Cartesian marble state [p_s, v_s]
    (same layout as Spring/Particles) with potential-flow pendulum parameters.
    """
    n = 4
    R_pos   = np.array([200, 200, 500]) * 20
    R_quat  = np.array([2000, 2000, 2000, 2000])
    R_vel   = np.array([100, 100, 200])
    R_omega = np.array([50, 50, 50])
    R_qi    = np.array([100, 100, 100] * n)
    R_wi    = np.array([50, 50, 50] * n)
    # Slosh state: [p_s1..pN, v_s1..vN] — Cartesian body-frame positions/velocities
    R_pos_m = np.tile([2000, 2000, 1000], n_slosh)   # keep liquid mass near centre
    R_vel_m = np.tile([200,  200,  100],  n_slosh)
    Q_Fi    = 0.01 * np.ones(n * 3)
    Q_fi    = 0.01 * np.ones(n)
    Q = np.hstack([R_pos, R_quat, R_vel, R_omega, R_qi, R_wi, R_pos_m, R_vel_m])
    R = np.hstack([Q_Fi, Q_fi])
    return Q, R


# ─────────────────────────────────────────────────────────────────────────────
# Custom visualisation: slosh dynamics inside box (separate figure)
# ─────────────────────────────────────────────────────────────────────────────
def _draw_box_wireframe(ax, hw, hd, hh, alpha=0.15):
    """Draw a transparent wireframe box centred at origin."""
    corners = np.array([
        [-hw, -hd, -hh], [ hw, -hd, -hh], [ hw,  hd, -hh], [-hw,  hd, -hh],
        [-hw, -hd,  hh], [ hw, -hd,  hh], [ hw,  hd,  hh], [-hw,  hd,  hh],
    ])
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
             (0,4),(1,5),(2,6),(3,7)]
    for a_, b_ in edges:
        ax.plot3D(*zip(corners[a_], corners[b_]), 'k-', alpha=0.3, linewidth=0.8)


def _liquid_surface_polygon(g_eff_B, r_mean_B, hw, hd, hh, n_grid=12):
    """
    Compute a grid of points on the free surface plane:
      - Normal to the surface = -g_eff_B / ||g_eff_B||  (effective up in body frame)
      - The plane passes through r_mean_B (mean pendulum bob position)
      - Clipped to the box [-hw,hw] x [-hd,hd]

    Returns (X, Y, Z) meshgrid arrays for surface plotting.
    """
    norm_g = np.linalg.norm(g_eff_B) + 1e-8
    up_B   = -g_eff_B / norm_g   # effective "up" direction in body frame

    # Two orthogonal vectors spanning the surface plane
    arbitrary = np.array([1., 0., 0.]) if abs(up_B[0]) < 0.9 else np.array([0., 1., 0.])
    e1 = np.cross(up_B, arbitrary);  e1 /= (np.linalg.norm(e1) + 1e-8)
    e2 = np.cross(up_B, e1);         e2 /= (np.linalg.norm(e2) + 1e-8)

    # Grid on the plane
    s   = np.linspace(-1, 1, n_grid)
    t   = np.linspace(-1, 1, n_grid)
    ss, tt = np.meshgrid(s, t)
    scale = max(hw, hd, hh) * 1.5

    pts = r_mean_B[:, None, None] + scale * (e1[:, None, None] * ss + e2[:, None, None] * tt)

    # Clip to box bounds
    X = np.clip(pts[0], -hw, hw)
    Y = np.clip(pts[1], -hd, hd)
    Z = np.clip(pts[2], -hh, hh)
    return X, Y, Z


def visualize_fuel_slosh(sim_results, sys_config, slosh_model=SLOSH_MODEL,
                          n_slosh=N_SLOSH, fill_level=FILL_LEVEL,
                          n_drones=4, downsample=4):
    """
    Animate the slosh dynamics inside the box frame.

    Shows a 3D view of the box interior with:
      - 'particles': N coloured spheres
      - 'liquid'   : tilted free surface + pendulum bobs

    sim_results : numpy array (T, nx) from run_simulation
    """
    hw = sys_config.w
    hd = sys_config.d
    hh = sys_config.h
    wi_e = 13 + n_drones * 3 * 2   # = 37 for 4 drones

    traj = sim_results[::downsample]
    T    = traj.shape[0]

    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_title(f'Fuel Slosh in Box Frame  [{slosh_model}, N={n_slosh}]', fontsize=12)
    ax.set_xlim(-hw*1.1, hw*1.1)
    ax.set_ylim(-hd*1.1, hd*1.1)
    ax.set_zlim(-hh*1.1, hh*1.1)
    ax.set_xlabel('x (body)')
    ax.set_ylabel('y (body)')
    ax.set_zlabel('z (body)')

    _draw_box_wireframe(ax, hw, hd, hh)

    if slosh_model in ('particles', 'spring', 'liquid'):
        colors  = [_PARTICLE_COLORS[k % len(_PARTICLE_COLORS)] for k in range(n_slosh)]
        # Extract positions: state[wi_e : wi_e+3*N] = [p_s0, p_s1, ..., p_sN]
        scatter_list = []
        for k in range(n_slosh):
            sc = ax.scatter([], [], [], c=colors[k], s=80, label=f'particle {k+1}', zorder=5)
            scatter_list.append(sc)
        legend = ax.legend(loc='upper right', fontsize=8)

        def update(frame):
            state = traj[frame]
            for k in range(n_slosh):
                pos = state[wi_e + 3*k : wi_e + 3*(k+1)]
                scatter_list[k]._offsets3d = ([pos[0]], [pos[1]], [pos[2]])
            ax.set_title(f'Fuel Slosh: {slosh_model}  (t = {frame*downsample*sys_config.dt:.1f} s)')
            return scatter_list

    else:  # liquid mode
        # Pendulum parameters
        m_fluid = sys_config.mm
        m_k_np, l_k_np, _ = compute_liquid_parameters(n_slosh, fill_level, hw, m_fluid)

        # Pendulum bobs as scatter
        bob_colors = [_PARTICLE_COLORS[k % len(_PARTICLE_COLORS)] for k in range(n_slosh)]
        bob_scatters = []
        for k in range(n_slosh):
            sc = ax.scatter([], [], [], c=bob_colors[k], s=60, marker='o',
                            label=f'mode {k+1} (l={l_k_np[k]:.2f}m)', zorder=5)
            bob_scatters.append(sc)

        # Pendulum rods (lines from origin to bob)
        rod_lines = [ax.plot([], [], [], '-', color=bob_colors[k], alpha=0.5, linewidth=2)[0]
                     for k in range(n_slosh)]

        # Free surface
        surf_obj = [None]
        # Liquid volume (fill below surface -- approximate as blue box fraction)
        ax.legend(loc='upper right', fontsize=7)

        def update(frame):
            state = traj[frame]
            # base index for slosh states
            base      = wi_e
            # [theta_0..N-1, phi_0..N-1, theta_dot_0..N-1, phi_dot_0..N-1]
            thetas    = state[base          : base + n_slosh]
            phis      = state[base + n_slosh: base + 2*n_slosh]

            r_bobs = []
            for k in range(n_slosh):
                lk = l_k_np[k]
                th, ph = thetas[k], phis[k]
                r = lk * np.array([
                    np.sin(th)*np.cos(ph),
                    np.sin(th)*np.sin(ph),
                    np.cos(th)
                ])
                r_bobs.append(r)
                bob_scatters[k]._offsets3d = ([r[0]], [r[1]], [r[2]])
                rod_lines[k].set_data([0, r[0]], [0, r[1]])
                rod_lines[k].set_3d_properties([0, r[2]])

            # Effective gravity in body frame (approximate: use box attitude)
            q_o    = state[3:7]
            R_o    = _quat_to_R(q_o)
            g_w    = np.array([0., 0., -9.81])
            g_eff_B = R_o.T @ g_w   # simplified (ignores a_o)

            # Free surface through mean bob position
            r_mean = np.mean(r_bobs, axis=0) if r_bobs else np.zeros(3)
            X, Y, Z = _liquid_surface_polygon(g_eff_B, r_mean, hw, hd, hh)

            # Remove old surface
            if surf_obj[0] is not None:
                surf_obj[0].remove()
            surf_obj[0] = ax.plot_surface(X, Y, Z, alpha=0.35, color='#3498db',
                                           linewidth=0, antialiased=True)

            ax.set_title(
                f'Fuel Slosh: liquid (fill={fill_level:.0%}, t={frame*downsample*sys_config.dt:.1f}s)')
            artists = bob_scatters + rod_lines
            if surf_obj[0] is not None:
                artists.append(surf_obj[0])
            return artists

    ani = animation.FuncAnimation(fig, update, frames=T, interval=50, blit=False)
    return ani


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from controller_slosh import get_ref_traj
    from env_config import visualize_environment

    t_horizon      = 1
    n_nodes        = 20   # reduced from 50 — speeds up first compile & solving
    total_time_sim = 60
    traj_num       = 0

    sys_config = system_config(t_horizon=t_horizon, n_nodes=n_nodes,
                               total_time_sim=total_time_sim)

    ref_traj_file = "data/ref_traj_point_up_ax.npz"
    ref_traj      = get_ref_traj(sys_config, traj_num=traj_num, filename=ref_traj_file)

    # ── Resolve 'auto' mode ────────────────────────────────────────────────
    resolved_model = SLOSH_MODEL
    if SLOSH_MODEL == 'auto':
        resolved_model = 'spring' if FILL_LEVEL < FILL_THRESHOLD else 'liquid'
        print(f"Mode: AUTO  →  fill={FILL_LEVEL:.0%}, threshold={FILL_THRESHOLD:.0%}"
              f"  →  using '{resolved_model}'")

    # ── Build controller ───────────────────────────────────────────────────
    if resolved_model == 'particles':
        print(f"Mode: PARTICLES  (N={N_SLOSH})")
        controller_Q, controller_R = get_gains_particles(N_SLOSH)
        controller = Cuavs_Load_Controller_Particles(
            n_slosh=N_SLOSH,
            sys_config=sys_config,
            t_horizon=t_horizon, n_nodes=n_nodes, total_time_sim=total_time_sim,
            q_cost=controller_Q, r_cost=controller_R
        )
        sim_data_file = "data/simulation_3d_slosh_particles.npz"

    elif resolved_model == 'spring':
        m_k, l_k, m0 = compute_liquid_parameters(N_SLOSH, FILL_LEVEL,
                                                   sys_config.w, sys_config.mm)
        print(f"Mode: SPRING-MASS  (N={N_SLOSH}, fill={FILL_LEVEL:.0%})")
        print("  Spring-mass parameters (from potential-flow):")
        for k in range(N_SLOSH):
            print(f"    mode {k+1}: m={m_k[k]:.4f} kg,  ω²={9.81/l_k[k]:.3f} rad²/s²"
                  f"  (equiv. l={l_k[k]:.3f} m)")
        print(f"  Fixed mass: m0={m0:.4f} kg")
        controller_Q, controller_R = get_gains_spring(N_SLOSH)
        controller = Cuavs_Load_Controller_Spring(
            n_slosh=N_SLOSH,
            fill_level=FILL_LEVEL,
            sys_config=sys_config,
            t_horizon=t_horizon, n_nodes=n_nodes, total_time_sim=total_time_sim,
            q_cost=controller_Q, r_cost=controller_R
        )
        sim_data_file = "data/simulation_3d_slosh_spring.npz"

    else:  # 'liquid' / pendulum
        m_k, l_k, m0 = compute_liquid_parameters(N_SLOSH, FILL_LEVEL,
                                                   sys_config.w, sys_config.mm)
        print(f"Mode: LIQUID / PENDULUM  (N={N_SLOSH}, fill={FILL_LEVEL:.0%})")
        print("  Pendulum parameters (from potential-flow):")
        for k in range(N_SLOSH):
            print(f"    mode {k+1}: m={m_k[k]:.4f} kg,  l={l_k[k]:.4f} m")
        print(f"  Fixed mass: m0={m0:.4f} kg")
        controller_Q, controller_R = get_gains_liquid(N_SLOSH)
        controller = Cuavs_Load_Controller_Liquid(
            n_slosh=N_SLOSH,
            fill_level=FILL_LEVEL,
            sys_config=sys_config,
            t_horizon=t_horizon, n_nodes=n_nodes, total_time_sim=total_time_sim,
            q_cost=controller_Q, r_cost=controller_R
        )
        sim_data_file = "data/simulation_3d_slosh_liquid.npz"

    # ── Run ────────────────────────────────────────────────────────────────
    sim_results, sim_u = controller.run_simulation(ref_traj)


    # ── Save ────────────────────────────────────────────────────────────────
    np.savez_compressed(sim_data_file, sim_results=sim_results, sim_u=sim_u)
    sim_data = np.load(sim_data_file)

    # ── Visualise ────────────────────────────────────────────────────────────
    ani_env = visualize_environment(sys_config, sim_data=sim_data, ref_traj=ref_traj,
                                    point_down=False, plot_marble=True, if_plot_env=True)
    plt.savefig(f"data/slosh_{resolved_model}_snapshot.png", dpi=100, bbox_inches='tight')
    print(f"Saved snapshot → data/slosh_{resolved_model}_snapshot.png")
    ani_slosh = visualize_fuel_slosh(sim_results, sys_config,
                                     slosh_model=resolved_model,
                                     n_slosh=N_SLOSH, fill_level=FILL_LEVEL)
    plt.show()
    input("Press Enter to exit...")
