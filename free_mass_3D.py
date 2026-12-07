import os
import numpy as np
import matplotlib.pyplot as plt
from figure_setup import apply_thesis_style
import casadi as cs
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
from cuavs_utils import skew_symmetric, unit_quat, q_to_rot_mat, hat, unit_vec
from env_config import setup_the_world

# bring in the original controller so we can subclass it
from controller_freemass import system_config, Cuavs_Load_Controller
from params_freemass import (
    MARBLE_P0, MAX_TILT_DEG, MARBLE_MASS, WALL_STIFFNESS_Z,
    TOTAL_TIME_SIM, T_HORIZON, N_NODES, TRAJ_NUM, REF_TRAJ_FILE,
    N_DRONES, W_POS, W_QUAT, W_VEL, W_OMEGA, W_QI, W_WI,
    W_POS_M, W_VEL_M, W_FI_VEC, W_FI_T,
    USE_FEEDFORWARD_TILT, FM_PREFIX, FM_TITLES,
    FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_LABEL_Y, FONT_SIZE_LEGEND, FONT_SIZE_SUBTITLE,
)
apply_thesis_style(font_size_title=FONT_SIZE_TITLE, font_size_label=FONT_SIZE_LABEL,
                   font_size_label_y=FONT_SIZE_LABEL_Y,
                   font_size_legend=FONT_SIZE_LEGEND, font_size_subtitle=FONT_SIZE_SUBTITLE)


class Cuavs_Load_Controller_3D(Cuavs_Load_Controller):
    """
    Same as the original controller but the marble gets a full 3D position.
    Everything else (cable dynamics, obstacle avoidance, cost function) is unchanged.

    The marble z axis uses the same spring-damper wall contact as x and y,
    with the box half-height self.sys_config.h as the boundary.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.marble_p0 = list(MARBLE_P0)

    def config_ocp(self):

        N_drones = self.sys_config.n

        ## state variables (same as original)
        p_o    = cs.SX.sym('p_o',    3)
        q_o    = cs.SX.sym('q_o',    4)
        v_o    = cs.SX.sym('v_o',    3)
        w_o_B  = cs.SX.sym('w_o_B',  3)
        q_i    = [cs.SX.sym(f'q_i_{i}', 3) for i in range(N_drones)]
        w_i    = [cs.SX.sym(f'w_i_{i}', 3) for i in range(N_drones)]
        R_o    = q_to_rot_mat(q_o)

        ## marble state, 3D now -- the only real change is adding p_mz and v_mz
        p_mx = cs.SX.sym('p_mx', 1)
        p_my = cs.SX.sym('p_my', 1)
        p_mz = cs.SX.sym('p_mz', 1)   # <-- new
        v_mx = cs.SX.sym('v_mx', 1)
        v_my = cs.SX.sym('v_my', 1)
        v_mz = cs.SX.sym('v_mz', 1)   # <-- new

        r_m = cs.vertcat(p_mx, p_my, p_mz)   # fully 3D
        v_m = cs.vertcat(v_mx, v_my, v_mz)

        x = cs.vertcat(p_o, q_o, v_o, w_o_B, *q_i, *w_i, p_mx, p_my, p_mz, v_mx, v_my, v_mz)

        ## control variables (unchanged)
        F_i = [cs.SX.sym(f'F_{i}', 3) for i in range(N_drones)]
        f_i = [cs.SX.sym(f'f_t_{i}', 1) for i in range(N_drones)]
        u   = cs.vertcat(*F_i, *f_i)

        nx   = x.size1()
        nu   = u.size1()
        n_p  = nx + nu + nu
        p    = cs.SX.sym('p', n_p)

        ## physical parameters
        m_o      = self.sys_config.mo
        J_o_diag = self.sys_config.Jo_mat
        m_d      = self.sys_config.mdi
        l_list   = self.sys_config.l_i
        r_B_list = self.sys_config.ri_B
        g        = cs.vertcat(0, 0, -9.81)
        J_o      = cs.SX(J_o_diag)
        m_m      = self.sys_config.mm
        m_total  = m_o + m_m
        I3       = cs.SX.eye(3)

        ## inertia contribution of the marble (parallel axis theorem)
        # J_m = m_m * (||r_m||^2 * I - r_m * r_m^T), written out element-by-element
        J_m = m_m * cs.vertcat(
            cs.horzcat( r_m[1]**2 + r_m[2]**2,  -r_m[0]*r_m[1],           -r_m[0]*r_m[2]),
            cs.horzcat(-r_m[1]*r_m[0],            r_m[0]**2 + r_m[2]**2,   -r_m[1]*r_m[2]),
            cs.horzcat(-r_m[2]*r_m[0],           -r_m[2]*r_m[1],            r_m[0]**2 + r_m[1]**2)
        )
        J_total = J_o + J_m

        # time derivative of J_m -- needed because the marble is moving
        J_dot = m_m * cs.vertcat(
            cs.horzcat( 2*(r_m[1]*v_m[1] + r_m[2]*v_m[2]),  -(r_m[0]*v_m[1] + r_m[1]*v_m[0]),  -(r_m[0]*v_m[2] + r_m[2]*v_m[0])),
            cs.horzcat(-(r_m[1]*v_m[0] + r_m[0]*v_m[1]),     2*(r_m[0]*v_m[0] + r_m[2]*v_m[2]), -(r_m[1]*v_m[2] + r_m[2]*v_m[1])),
            cs.horzcat(-(r_m[2]*v_m[0] + r_m[0]*v_m[2]),    -(r_m[2]*v_m[1] + r_m[1]*v_m[2]),   2*(r_m[0]*v_m[0] + r_m[1]*v_m[1]))
        )

        ## coupled mass matrix M (same 9x9 structure, now fully 3D)
        # row 1: translational dynamics
        M11 = m_total * I3
        # m_m << m_o approximation (matches the thesis): the m_m*R*(omega_dot x r_m)
        # coupling is dropped.  Fine for the light marble (m_m = 0.05 kg) used here.
        # For a HEAVY marble (m_m ~ m_o) it must be restored as
        #     M12 = -m_m * R_o @ hat(r_m)
        # otherwise M loses positive-definiteness and goes singular once the marble
        # leaves the centre.  (Heavy case abandoned -- wall impacts too strong to control.)
        M12 = cs.SX.zeros(3, 3)
        M13 = m_m * R_o             # marble relative accel couples to world frame

        # row 2: rotational dynamics
        M21 = cs.SX.zeros(3, 3)
        M22 = J_total
        M23 = m_m * hat(r_m)        # [r_m]x couples angular accel to marble

        # row 3: marble dynamics in body frame
        M31 = R_o.T                 # world accel projected into body frame
        M32 = -hat(r_m)             # -[r_m]x couples angular accel
        M33 = I3

        M = cs.vertcat(
            cs.horzcat(M11, M12, M13),
            cs.horzcat(M21, M22, M23),
            cs.horzcat(M31, M32, M33)
        )

        ## cable forces on load
        F_l   = cs.SX.zeros(3, 1)
        tau_l = cs.SX.zeros(3, 1)
        for i in range(N_drones):
            q_i_unit     = unit_vec(q_i[i])
            tension_vec  = f_i[i] * q_i_unit
            F_l   += tension_vec
            tau_l += cs.cross(cs.SX(r_B_list[i]), R_o.T @ tension_vec)

        ## right-hand side b (same structure as original)
        # Coriolis and centripetal terms are the same, just r_m is now 3D
        b_force  = F_l + m_total * g - m_m * R_o @ (
            2 * cs.cross(w_o_B, v_m) + cs.cross(w_o_B, cs.cross(w_o_B, r_m))
        )

        b_torque = (tau_l
                    - cs.cross(w_o_B, J_total @ w_o_B)
                    - J_dot @ w_o_B
                    - cs.cross(w_o_B, m_m * cs.cross(r_m, v_m)))

        # marble acceleration in body frame (Elke et al. Eq.1, rearranged)
        b_marble = R_o.T @ g - (
            cs.cross(w_o_B, cs.cross(w_o_B, r_m)) + 2 * cs.cross(w_o_B, v_m)
        )

        b = cs.vertcat(b_force, b_torque, b_marble)

        ## solve for accelerations
        accels      = cs.solve(M, b)
        a_o         = accels[0:3]
        alpha_o_B   = accels[3:6]
        a_m         = accels[6:9]   # now a 3-vector

        quat_dot = 0.5 * cs.mtimes(skew_symmetric(w_o_B), q_o)

        ## wall contact, all six walls (x, y, z)
        # lateral (x,y) walls are re-enabled -- removing them was the real cause
        # of the marble "singularity". with only the floor active, the marble
        # was a pure free particle laterally, held in only by a soft MPC cost,
        # so the system was conditionally stable: as soon as tilt tracking was
        # imperfect (always, in practice) the marble drifted past the box, and
        # once |r_m| grew, the centrifugal/Coriolis back-reaction in b_marble
        # (~omega^2 r_m) and b_torque (~Jdot omega) became positive feedback ->
        # v_m and omega blew up.
        #
        # the earlier "walls too stiff for ERK" claim doesn't hold for RK4
        # (acados ERK default): with critical damping the contact is RK4-stable
        # to k >= 500 at dt=0.02 (sqrt(k/m)*dt = 1.4, RK4 limit is 2.78). the
        # walls are a soft, critically-damped safety net (WALL_STIFFNESS_* in
        # params) that keeps |r_m| inside the box so the coupling can't run
        # away. same one-sided form as the thesis: the contact force acts only
        # on the marble (enters b_marble), not back on the container.
        k  = self.sys_config.k_wall      # wall stiffness (all walls, cubic box)
        d  = self.sys_config.d_wall      # critical damping  2*sqrt(m*k)
        ep = self.sys_config.eps

        def soft_pos(val):
            # smooth max(val, 0) -- avoids kink at the wall boundary
            return 0.5 * (cs.sqrt(val**2 + ep**2) + val)

        def wall_force(pos, vel, half_width):
            active_pos = 0.5 * (1 + cs.tanh(( pos - half_width) / ep))
            active_neg = 0.5 * (1 + cs.tanh((-half_width - pos) / ep))
            f_spring   = -k * soft_pos(pos - half_width) + k * soft_pos(-half_width - pos)
            f_damp     = -(active_pos + active_neg) * d * vel
            return f_spring + f_damp

        f_wall_x = wall_force(r_m[0], v_m[0], self.sys_config.w)   # left/right walls
        f_wall_y = wall_force(r_m[1], v_m[1], self.sys_config.d)   # front/back walls
        f_wall_z = wall_force(r_m[2], v_m[2], self.sys_config.h)   # floor + ceiling

        a_mx = a_m[0] + f_wall_x / m_m   # contained laterally
        a_my = a_m[1] + f_wall_y / m_m   # contained laterally
        a_mz = a_m[2] + f_wall_z / m_m   # marble rests on the floor

        ## cable kinematics
        # simplified: only cable direction/rate dynamics (qi_d, wi_d) and cable
        # radial-tension consistency (tension_f) are kept. obstacle-avoidance
        # distances and cable-intertwining (drone-drone distance / angular-order)
        # terms are removed, not part of the "simple Newton-Euler + MPC" free-mass
        # study and were a major source of solver infeasibility/MINSTEP.
        tension_f = []
        qi_d = []
        wi_d = []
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

            radial_balance = (cs.dot(q_i_unit, F_i[i] + md_i * g) +
                              md_i * l_i * cs.sumsqr(w_i[i]) -
                              md_i * cs.dot(q_i_unit, a_a_i))
            tension_f.append(f_i[i] - radial_balance)

        ## full state derivative
        dot_states = [v_o, quat_dot, a_o, alpha_o_B]
        dot_states += qi_d + wi_d
        dot_states += [v_mx, v_my, v_mz, a_mx, a_my, a_mz]   # 3D marble

        f_expl = cs.vertcat(*dot_states)

        ## acados model
        model = AcadosModel()
        x_dot = cs.SX.sym('x_dot', f_expl.shape)
        model.xdot         = x_dot
        model.f_expl_expr  = f_expl
        model.f_impl_expr  = x_dot - f_expl
        model.x            = x
        model.u            = u
        model.p            = p
        model.name         = "cuavs_marble_3d_freemass"

        ## OCP setup
        ocp = AcadosOcp()
        ocp.model                       = model
        ocp.dims.N                      = self.N
        ocp.code_export_directory       = 'c_generated_code_3d_free'
        ocp.solver_options.N_horizon    = self.N
        ocp.solver_options.tf           = self.T
        ocp.parameter_values = np.hstack([np.zeros(3), [1,0,0,0], np.zeros(n_p - 7)])

        ## cost function
        ocp.cost.cost_type   = 'EXTERNAL'
        ocp.cost.cost_type_e = 'EXTERNAL'

        x_ref = model.p[:nx]
        u_ref = model.p[nx: nx+nu]
        u_pre = model.p[nx+nu: nx+nu+nu]

        state_error   = x_ref - x
        control_error = u_ref - u
        delta_u       = u_pre - u

        running_cost  = state_error.T  @ np.diag(self.q_diagonal) @ state_error
        control_cost  = control_error.T @ np.diag(self.r_cost)    @ control_error
        smooth_u      = 0.5 * cs.dot(delta_u, delta_u)

        # Tilt alignment is handled by the feedforward quaternion reference in
        # run_simulation() (see _tilt_quat_from_accel). A symbolic tilt_cost that
        # goes through cs.solve(M, b(u)) produces huge Jacobians when acados
        # differentiates through the matrix solve, causing ACADOS_MINSTEP failures.
        model.cost_expr_ext_cost   = running_cost + control_cost + smooth_u
        model.cost_expr_ext_cost_e = running_cost

        ## initial reference
        x_ref_np    = np.zeros(nx)
        x_ref_np[3] = 1   # qw = 1 (upright load)
        for _i in range(N_drones):
            x_ref_np[13 + _i * 3 + 2] = 1   # qi_z = 1 (cable pointing down) for each drone
        ocp.cost.yref   = np.concatenate((x_ref_np, np.zeros(nu)))
        ocp.cost.yref_e = x_ref_np
        ocp.constraints.x0 = x_ref_np

        ## constraints (simplified)
        # kept:
        #   * container tilt limit  (so the box never flips while tilting to
        #     centre the marble): HARD <= 45 deg, SOFT <= 30 deg
        #   * cable radial-tension consistency  (tension_f = 0): essential cable
        #     physics that ties the scalar tension f_i to the drone force F_i
        #   * cable angular-rate (wi) bounds
        # Removed (vs the original): obstacle-avoidance distances, cable
        # drone-drone intertwining / CCW-order terms, and the marble wall
        # bounds.  The marble is kept off the side walls purely by the W_POS_M
        # position cost (the requested "soft penalty" design), so no marble
        # inequality is needed -- this is what removes the violent corrective
        # cable-force commands that helped drive the blow-up.
        flip_upright = 1 - 2 * (q_o[1]**2 + q_o[2]**2)   # = cos(tilt from vertical)

        hard_orient_terms = [flip_upright]               # HARD tilt <= 45 deg
        orient_terms      = [flip_upright]               # SOFT tilt <= 30 deg
        wi_expr           = model.x[self.wi_s:self.wi_e]  # cable angular rates

        n_hard    = len(hard_orient_terms)
        n_tension = len(tension_f)
        n_orient  = len(orient_terms)
        n_wi      = self.wi_e - self.wi_s

        # SOFT marble position bound.  This is a QP slack constraint on the
        # marble's body-frame position -- NOT a stiff spring-damper in the ODE.
        # It bounds the marble inside the box across the MPC prediction so a
        # cold-start / transient cannot let the (unrestored, free-particle)
        # marble fly to ~1e2 m in the predicted state that is fed back as truth.
        # Because it lives in the QP (slacked), it never injects the explosive
        # k*delta/m_m acceleration that the old in-dynamics wall did.
        pos_m_expr = model.x[self.wi_e : self.wi_e + 3]   # p_mx, p_my, p_mz
        n_pos_m = 3

        # con_h ordering: [hard tilt] then soft block [tension, soft tilt, wi, marble]
        ocp.model.con_h_expr = cs.vertcat(*hard_orient_terms,
                                          *tension_f, *orient_terms,
                                          wi_expr, pos_m_expr)
        ocp.constraints.lh = np.concatenate([
            np.cos(np.pi / 4) * np.ones(n_hard),    # tilt <= 45 deg (hard)
            -1e-3 * np.ones(n_tension),             # tension consistency (=0)
            np.cos(np.pi / 6) * np.ones(n_orient),  # tilt <= 30 deg (soft)
            np.tile(self.wi_min, self.n),           # cable-rate lower bound
            np.array([-self.sys_config.w, -self.sys_config.d, -0.7]),  # marble lo
        ])
        ocp.constraints.uh = np.concatenate([
            1e6 * np.ones(n_hard),
            1e-3 * np.ones(n_tension),
            1e6 * np.ones(n_orient),
            np.tile(self.wi_max, self.n),
            np.array([ self.sys_config.w,  self.sys_config.d,  0.7]),   # marble hi
        ])

        # Soft = everything after the single hard tilt term.
        slack = n_tension + n_orient + n_wi + n_pos_m
        ocp.constraints.idxsh = np.arange(n_hard, n_hard + slack)
        ocp.constraints.lsh   = np.zeros(slack)
        ocp.constraints.ush   = np.zeros(slack)
        # High slack penalty on the marble bound so the prediction stays inside
        # the box, but soft so the QP is always feasible.
        Zsmall = 1e6 * np.ones(n_tension + n_orient + n_wi)
        zsmall = 1e3 * np.ones(n_tension + n_orient + n_wi)
        ocp.cost.Zl = np.concatenate([Zsmall, 1e7 * np.ones(n_pos_m)])
        ocp.cost.Zu = np.concatenate([Zsmall, 1e7 * np.ones(n_pos_m)])
        ocp.cost.zl = np.concatenate([zsmall, 1e4 * np.ones(n_pos_m)])
        ocp.cost.zu = np.concatenate([zsmall, 1e4 * np.ones(n_pos_m)])

        ## control bounds (unchanged)
        ubu = np.concatenate(([self.Fi_max]*3 * self.n, [self.fi_max] * self.n))
        lbu = np.concatenate(([self.Fi_min]*3 * self.n, [self.fi_min] * self.n))
        ocp.constraints.lbu    = lbu
        ocp.constraints.ubu    = ubu
        ocp.constraints.idxbu  = np.arange(nu)

        ## solver options (unchanged)
        ocp.solver_options.qp_solver           = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.qp_solver_cond_N    = 5
        ocp.solver_options.nlp_solver_type     = 'SQP_RTI'
        ocp.solver_options.hessian_approx      = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type     = 'ERK'
        ocp.solver_options.nlp_solver_tol_stat = 1e-3
        ocp.solver_options.nlp_solver_tol_eq   = 1e-3
        ocp.solver_options.nlp_solver_tol_ineq = 1e-3
        ocp.solver_options.nlp_solver_tol_comp = 1e-3

        json_file = os.path.join('./', model.name + '_acados_ocp.json')
        self.acados_occable_planner = AcadosOcpSolver(ocp, json_file=json_file)


    ## feedforward tilt helpers

    @staticmethod
    def _tilt_quat_from_accel(a_ref, max_tilt_deg=MAX_TILT_DEG):
        """
        Compute desired box quaternion [w, x, y, z] such that the container
        floor is perpendicular to effective gravity:  g_eff = g_world − a_ref.

        Physics: a frictionless point-mass marble is in equilibrium (no net
        wall-ward force) exactly when the floor normal aligns with g_eff.
        So if the box accelerates at a_ref, we pre-tilt it by arctan(|a_ref_h|/g)
        and the marble experiences zero lateral effective force.

        max_tilt_deg: hard clamp so we never demand more than this from vertical
                      (keeps the request inside the MPC tilt constraints).
        """
        g_world = np.array([0., 0., -9.81])
        g_eff   = g_world - np.asarray(a_ref, dtype=float)

        # Desired body z-axis ("up") = opposite of effective down
        g_mag = np.linalg.norm(g_eff)
        up    = -g_eff / (g_mag + 1e-8)

        # Clamp tilt angle from vertical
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

        # Quaternion rotating [0,0,1] → up  (convention: [w, x, y, z])
        ez    = np.array([0., 0., 1.])
        cross = np.cross(ez, up)
        s     = np.linalg.norm(cross)
        dot   = float(np.dot(ez, up))
        if s < 1e-8:
            return np.array([1., 0., 0., 0.]) if dot > 0 else np.array([0., 1., 0., 0.])
        axis  = cross / s
        angle = np.arctan2(s, dot)
        return np.array([np.cos(angle / 2.),
                         *(np.sin(angle / 2.) * axis)])   # [w, x, y, z]

    def run_simulation(self, ref_traj, stride=1):
        """
        Extends the parent run_simulation with a kinematic feedforward tilt.

        At every horizon step the quaternion reference is replaced by the
        analytically derived tilt that keeps the marble at equilibrium:

            g_eff(t) = [0, 0, -9.81] - a_ref(t)
            q_ref(t) = tilt such that box floor ⊥ g_eff(t)

        where  a_ref(t) ≈ (v_ref[t+1] - v_ref[t]) / dt  is numerically
        differentiated from the reference velocity.

        The marble cost weights are kept small (stabilising feedback only);
        this quaternion reference does the heavy lifting.
        """
        vel_ref = np.array(ref_traj["vel"])   # shape (T, 3)
        n_total = vel_ref.shape[0]

        tilt_quat = np.tile([1., 0., 0., 0.], (n_total, 1))
        if USE_FEEDFORWARD_TILT:
            for t in range(n_total - 1):
                a_ref         = (vel_ref[t + 1] - vel_ref[t]) / self.dt
                tilt_quat[t]  = self._tilt_quat_from_accel(a_ref)
            tilt_quat[-1] = tilt_quat[-2]   # last step: hold previous
            print("Feedforward tilt ENABLED  -> marble actively centred by MPC")
        else:
            print("Feedforward tilt DISABLED -> box stays level, marble moves freely")

        # Inject into a copy so the original ref_traj is not mutated
        ref_traj_mod          = dict(ref_traj)
        ref_traj_mod["quat"]  = tilt_quat

        # OVERRIDE the marble reference. The reference file ref_traj_point_up_ax.npz
        # was generated for a marble-trajectory-tracking task: pos_m_ref varies
        # sinusoidally ±0.3 m and vel_m_ref ±0.38 m/s. For the thesis we want the
        # marble *centred* in the body frame, not tracking a moving setpoint, so
        # we zero both references. With MARBLE_P0 = [0, 0, 0], the initial state
        # already matches this constant reference, avoiding the large first-step
        # error that would otherwise destabilise the MPC.
        pos_m_orig = np.array(ref_traj["pos_m"])
        ref_traj_mod["pos_m"] = np.zeros((pos_m_orig.shape[0], len(self.marble_p0)))
        ref_traj_mod["vel_m"] = np.zeros((pos_m_orig.shape[0], len(self.marble_p0)))

        return super().run_simulation(ref_traj_mod, stride=stride)


def get_gains_3d():
    """Cost weights — assembled from params_freemass.py."""
    controller_Q = np.hstack([W_POS, W_QUAT, W_VEL, W_OMEGA, W_QI, W_WI, W_POS_M, W_VEL_M])
    controller_R = np.hstack([W_FI_VEC, W_FI_T])
    return controller_Q, controller_R


def make_figure8_ref(total_time, dt, n_drones, m_total,
                     R_loop=6.0, z_0=0.5, z_end=8.0,
                     omega_start=0.10, omega_end=0.40, horizon_pad=1.5,
                     ease_out_time=4.0):
    """Accelerating figure-8 reference that LANDS GENTLY, packaged in the format
    the drone-cable controller expects.

    Keys: pos, vel, omega, quat, qi, ti, pos_m, vel_m.
      pos/vel : Lissajous figure-8 whose phase rate ramps omega_start->omega_end
                so the container ACCELERATES along the path (excites the marble)
                for most of the run, then DECELERATES smoothly to rest over the
                last `ease_out_time` s (cosine ease-out).  Without this the path
                is fastest right at t=total_time -> the box must whip around to
                hold its tilt -> big Coriolis throws the marble into the walls
                and the run "goes crazy at the end".  The z-ramp also uses a
                smoothstep so vz starts AND ends at 0 (no velocity step / final
                jerk).  After total_time everything holds (vel=0), matching the
                zero-velocity horizon padding in run_simulation().
      quat    : identity (level).  run_simulation() overrides this with the
                feed-forward tilt only if USE_FEEDFORWARD_TILT is True.
      qi      : every cable points straight up [0,0,1] (nominal hover geometry).
      ti      : hover tension  m_total * g / n_drones  per cable.
      pos_m/vel_m : zero (marble centred); also re-zeroed in run_simulation().
    """
    n_total = int((total_time + horizon_pad) / dt) + 2
    t = np.arange(n_total) * dt
    tt = max(total_time, 1e-9)

    # ---- phase rate: accelerate as before, then cosine ease-out to rest ----
    # The accel ramp now reaches omega_end at t_decel (instead of at total_time),
    # then decelerates to 0 over the last ease_out_time.  This makes the TOTAL
    # swept angle (and peak rate) identical to the original un-eased figure-8, so
    # the x-y path traces EXACTLY the same figure-8 shape/extent -- only the very
    # end decelerates instead of whipping around.
    t_decel   = max(tt - ease_out_time, 1e-9)
    slope     = (omega_end - omega_start) / t_decel             # reach omega_end by t_decel
    theta_dot = omega_start + slope * np.clip(t, 0.0, t_decel)   # accel ramp, held at t_decel
    w_dec     = omega_start + slope * t_decel                    # = omega_end (rate when decel begins)
    in_dec    = (t > t_decel) & (t <= tt)
    theta_dot[in_dec] = w_dec * 0.5 * (1 + np.cos(np.pi * (t[in_dec] - t_decel) / max(ease_out_time, 1e-9)))
    theta_dot[t > tt] = 0.0                                      # hold position after the run
    # integrate rate -> angle (trapezoid); differentiate -> angular accel
    theta      = np.concatenate([[0.0], np.cumsum(0.5 * (theta_dot[1:] + theta_dot[:-1])) * dt])
    theta_ddot = np.gradient(theta_dot, dt)
    s, c = np.sin(theta), np.cos(theta)

    x = R_loop * s
    y = R_loop * s * c
    # smoothstep z so vz -> 0 at both ends (no velocity step at t=total_time)
    u = np.clip(t / tt, 0, 1)
    z  = z_0 + (z_end - z_0) * (3 * u ** 2 - 2 * u ** 3)
    dx_dth = R_loop * c
    dy_dth = R_loop * (c ** 2 - s ** 2)
    d2x = -R_loop * s
    d2y = -4 * R_loop * s * c
    vx = dx_dth * theta_dot
    vy = dy_dth * theta_dot
    vz = (z_end - z_0) / tt * 6 * u * (1 - u)
    ax = d2x * theta_dot ** 2 + dx_dth * theta_ddot
    ay = d2y * theta_dot ** 2 + dy_dth * theta_ddot

    pos = np.column_stack([x, y, z])
    vel = np.column_stack([vx, vy, vz])
    acc = np.column_stack([ax, ay, np.zeros(n_total)])
    omega = np.zeros((n_total, 3))
    quat  = np.tile([1., 0., 0., 0.], (n_total, 1))
    qi    = np.tile([0., 0., 1.] * n_drones, (n_total, 1))
    t_hover = m_total * 9.81 / n_drones
    ti    = np.full((n_total, n_drones), t_hover)
    pos_m = np.zeros((n_total, 3))
    vel_m = np.zeros((n_total, 3))
    return dict(pos=pos, vel=vel, acc=acc, omega=omega, quat=quat,
                qi=qi, ti=ti, pos_m=pos_m, vel_m=vel_m)


if __name__ == "__main__":
    import os
    from controller_freemass import get_ref_traj
    from env_config import visualize_environment

    ## output directory (matches slosh-script convention)
    PICTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pictures")
    os.makedirs(PICTURES_DIR, exist_ok=True)
    # tag controlled vs uncontrolled runs in filenames so they don't overwrite
    SUFFIX = "_controlled" if USE_FEEDFORWARD_TILT else "_uncontrolled"
    _pic = lambda name: os.path.join(PICTURES_DIR,
                                     name.replace(".png", f"{SUFFIX}.png"))
    _fm  = lambda n: os.path.join(PICTURES_DIR, f"{FM_PREFIX}{n}.png")  # thesis names fm1..fm6
    _fm  = lambda n: os.path.join(PICTURES_DIR, f"{FM_PREFIX}{n}.png")  # thesis names fm1..fm6
    print(f"Run mode: {'CONTROLLED' if USE_FEEDFORWARD_TILT else 'UNCONTROLLED'} "
          f"(filename suffix '{SUFFIX}')")

    controller_Q, controller_R = get_gains_3d()
    sys_config = system_config(t_horizon=T_HORIZON, n_nodes=N_NODES,
                               total_time_sim=TOTAL_TIME_SIM)

    ## marble mass + wall stiffness from params (first-class tunables now)
    sys_config.mm = MARBLE_MASS
    sys_config.k_wall = WALL_STIFFNESS_Z              # one stiffness for all 6 walls (cubic box)
    sys_config.d_wall = 2.0 * np.sqrt(sys_config.mm * sys_config.k_wall) * 1.0  # critical damping
    m_total = sys_config.mo + sys_config.mm
    print(f"Marble mass m_m = {sys_config.mm} kg, container m_o = {sys_config.mo} kg")
    print(f"Wall stiffness k = {sys_config.k_wall} N/m on all 6 walls, critical damping  "
          f"(omega*dt = {np.sqrt(sys_config.k_wall/sys_config.mm)*sys_config.dt:.2f}, "
          f"RK4-stable if < ~2.78)")

    ## kill the t=0 "point jump" -- start the marble exactly at its floor equilibrium
    # The marble starting 1 cm above the floor (z=-0.49) drops and taps the floor on the
    # first step -> the v_m,z spike at t=0.  At rest on the soft floor the spring must hold
    # the weight: k*soft_pos(delta) = m*g.  Solving the soft_pos (sqrt-smoothed) form gives
    # delta_eq = s - eps^2/(4 s) with s = m*g/k.  Starting there => zero net z-force at t=0,
    # so no settle and no spike.  Computed from the live contact params (robust to m/k/eps).
    _s = sys_config.mm * 9.81 / sys_config.k_wall
    _delta_eq = max(_s - sys_config.eps**2 / (4.0 * _s), 0.0)
    MARBLE_P0[2] = -(sys_config.h + _delta_eq)
    print(f"Marble start z set to floor equilibrium {MARBLE_P0[2]:.4f} m "
          f"(delta_eq={_delta_eq*1e3:.2f} mm) -> no t=0 settle spike")

    ## accelerating figure-8 reference (same family as the slosh sims)
    # omega_start=0 -> the figure-8 begins FROM REST (zero velocity and near-zero
    # acceleration at t=0).  The load is initialised at rest too, so there is no
    # velocity mismatch / aggressive catch-up transient to throw the marble.
    #
    # N_LOOPS full figure-8 loops over the run, to MATCH the slosh models, which
    # run 60 s and trace ~2 loops of the same R=6 m, z 0.5->8 m figure-8.  One
    # loop = theta sweeps 2*pi (both lobes, back to start); two loops = 4*pi.
    # For the ease-out profile (starts from rest) total swept angle = 0.5*omega_end*T,
    # so N loops needs omega_end = 4*pi*N_LOOPS / T.
    N_LOOPS = 2                                            # match the slosh models' ~2-loop path
    omega_end_loops = 4.0 * np.pi * N_LOOPS / TOTAL_TIME_SIM   # theta: 0 -> 2*pi*N_LOOPS
    ref_traj = make_figure8_ref(TOTAL_TIME_SIM, sys_config.dt, sys_config.n, m_total,
                                R_loop=6.0, z_0=0.5, z_end=8.0,
                                omega_start=0.0, omega_end=omega_end_loops)
    print(f"Figure-8: {N_LOOPS} full loops over {TOTAL_TIME_SIM}s (matches slosh models)")
    print(f"Figure-8 reference: {len(ref_traj['pos'])} pts, "
          f"|a|_max = {np.linalg.norm(ref_traj['acc'], axis=1).max():.2f} m/s^2 "
          f"-> needs tilt ~"
          f"{np.degrees(np.arctan(np.linalg.norm(ref_traj['acc'],axis=1).max()/9.81)):.1f} deg")

    controller = Cuavs_Load_Controller_3D(
        sys_config=sys_config,
        t_horizon=T_HORIZON,
        n_nodes=N_NODES,
        total_time_sim=TOTAL_TIME_SIM,
        q_cost=controller_Q,
        r_cost=controller_R
    )

    sim_results, sim_u = controller.run_simulation(ref_traj)

    sim_data_file = f"data/simulation_3d_freemass{SUFFIX}.npz"
    np.savez_compressed(sim_data_file, sim_results=sim_results, sim_u=sim_u)
    sim_data = np.load(sim_data_file)
    print(f"Saved sim data        -> {sim_data_file}")

    ## diagnostic figures (saved to python_scripts/pictures/)
    # state layout (43): p_o(0:3), q_o(3:7), v_o(7:10), w_o(10:13),
    #                    q_i(13:25), w_i(25:37), p_m(37:40), v_m(40:43)
    # control layout (16): F_i(0:12) (4 drones x 3D), f_i(12:16) (tensions)
    dt_sim = sys_config.dt
    t_arr  = np.arange(len(sim_results)) * dt_sim
    t_u    = np.arange(len(sim_u)) * dt_sim

    p_o    = sim_results[:, 0:3]
    q_o    = sim_results[:, 3:7]
    v_o    = sim_results[:, 7:10]
    w_o    = sim_results[:, 10:13]
    p_m    = sim_results[:, 37:40]
    v_m    = sim_results[:, 40:43]
    F_i    = sim_u[:, 0:12].reshape(-1, 4, 3)   # [t, drone, xyz]
    f_i    = sim_u[:, 12:16]                    # cable tensions

    pos_ref = np.array(ref_traj["pos"])
    vel_ref = np.array(ref_traj["vel"])
    n_ref   = min(len(pos_ref), len(t_arr))

    def _diff(a):
        d = np.zeros_like(a)
        d[1:-1] = (a[2:] - a[:-2]) / (2 * dt_sim)
        d[0]    = (a[1]  - a[0])   / dt_sim
        d[-1]   = (a[-1] - a[-2])  / dt_sim
        return d
    a_ref = _diff(vel_ref)

    ## figure 1: tracking (reference vs actual)
    fig1, ax1 = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig1.suptitle(FM_TITLES[1], fontsize=FONT_SIZE_SUBTITLE)
    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        ax1[0].plot(t_arr[:n_ref], pos_ref[:n_ref, k], col+'--', alpha=0.5, label=f'p_{lbl} ref')
        ax1[0].plot(t_arr, p_o[:, k], col, label=f'p_{lbl}')
        ax1[1].plot(t_arr[:n_ref], vel_ref[:n_ref, k], col+'--', alpha=0.5, label=f'v_{lbl} ref')
        ax1[1].plot(t_arr, v_o[:, k], col, label=f'v_{lbl}')
        ax1[2].plot(t_arr[:n_ref], a_ref[:n_ref, k], col, label=f'a_{lbl} ref')
    for axk, ylab in zip(ax1, ['position [m]', 'velocity [m/s]', 'accel [m/s^2]']):
        axk.set_ylabel(ylab); axk.grid(True); axk.legend(fontsize=FONT_SIZE_LEGEND, ncol=3)
    ax1[-1].set_xlabel('time [s]')
    fig1.tight_layout()
    plt.savefig(_fm(2), dpi=100, bbox_inches='tight')
    print(f"Saved {FM_PREFIX}2 (tracking)")

    ## figure 2: marble dynamics (body-frame)
    fig2, ax2 = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    fig2.suptitle(FM_TITLES[2], fontsize=FONT_SIZE_SUBTITLE)
    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        ax2[0].plot(t_arr, p_m[:, k], col, label=f'p_m,{lbl}')
        ax2[1].plot(t_arr, v_m[:, k], col, label=f'v_m,{lbl}')
    w, d, h = sys_config.w, sys_config.d, sys_config.h
    for bd, c in zip([w, -w], ['k']*2):
        ax2[0].axhline(bd, color=c, ls=':', alpha=0.3)
    ax2[0].set_ylabel('p_m [m]'); ax2[1].set_ylabel('v_m [m/s]')
    for axk in ax2: axk.grid(True); axk.legend(fontsize=FONT_SIZE_LEGEND)
    ax2[-1].set_xlabel('time [s]')
    fig2.tight_layout()
    plt.savefig(_fm(3), dpi=100, bbox_inches='tight')
    print(f"Saved {FM_PREFIX}3 (motion)")

    ## figure 3: marble top-down trajectory (body frame)
    fig3, ax3 = plt.subplots(1, 1, figsize=(7, 7))
    ax3.plot(p_m[:, 0], p_m[:, 1], 'b', alpha=0.6, lw=0.8)
    ax3.plot(p_m[0, 0], p_m[0, 1], 'go', markersize=8, label='start')
    ax3.plot(p_m[-1, 0], p_m[-1, 1], 'r^', markersize=8, label='end')
    ax3.add_patch(plt.Rectangle((-w, -d), 2*w, 2*d, fill=False, edgecolor='k',
                                 ls='--', alpha=0.5, label='container'))
    ax3.set_xlabel('p_m,x [m]'); ax3.set_ylabel('p_m,y [m]')
    ax3.set_title("Marble Trajectory - Top-Down View (body x-y plane)")
    ax3.set_aspect('equal'); ax3.grid(True); ax3.legend(fontsize=FONT_SIZE_LEGEND)
    fig3.tight_layout()
    plt.savefig(_pic("freemass_marble_topdown.png"), dpi=100, bbox_inches='tight')
    print("Saved marble top-down -> pictures/freemass_marble_topdown.png")

    ## figure 4: cable tensions
    fig4, ax4 = plt.subplots(1, 1, figsize=(13, 5))
    for k in range(4):
        ax4.plot(t_u, f_i[:, k], label=f'f_{k+1}')
    ax4.axhline(0, color='k', ls=':', alpha=0.3, label='f >= 0 bound')
    ax4.set_xlabel('time [s]'); ax4.set_ylabel('cable tension [N]')
    ax4.set_title(FM_TITLES[4])
    ax4.grid(True); ax4.legend(fontsize=FONT_SIZE_LEGEND)
    fig4.tight_layout()
    plt.savefig(_fm(5), dpi=100, bbox_inches='tight')
    print(f"Saved {FM_PREFIX}5 (tension)")

    ## figure 5: drone force magnitudes
    fig5, ax5 = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    fig5.suptitle(FM_TITLES[5], fontsize=FONT_SIZE_SUBTITLE)
    F_mag = np.linalg.norm(F_i, axis=2)   # [t, drone]
    for k in range(4):
        ax5[0].plot(t_u, F_mag[:, k], label=f'|F_{k+1}|')
    ax5[0].set_ylabel('|F_i| [N]'); ax5[0].grid(True); ax5[0].legend(fontsize=FONT_SIZE_LEGEND)
    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        ax5[1].plot(t_u, F_i[:, 0, k], col, label=f'F_1,{lbl}')
    ax5[1].set_ylabel('F_1 components [N]'); ax5[1].set_xlabel('time [s]')
    ax5[1].grid(True); ax5[1].legend(fontsize=FONT_SIZE_LEGEND)
    fig5.tight_layout()
    plt.savefig(_fm(6), dpi=100, bbox_inches='tight')
    print(f"Saved {FM_PREFIX}6 (control)")

    ## figure 6: load attitude and angular velocity
    fig6, ax6 = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    fig6.suptitle(FM_TITLES[3], fontsize=FONT_SIZE_SUBTITLE)
    for k, (lbl, col) in enumerate(zip(['w','x','y','z'], ['k','b','g','r'])):
        ax6[0].plot(t_arr, q_o[:, k], col, label=f'q_{lbl}')
    for k, (lbl, col) in enumerate(zip(['x','y','z'], ['b','g','r'])):
        ax6[1].plot(t_arr, w_o[:, k], col, label=f'w_{lbl}')
    ax6[0].set_ylabel('quaternion'); ax6[1].set_ylabel('w_o [rad/s]')
    for axk in ax6: axk.grid(True); axk.legend(fontsize=FONT_SIZE_LEGEND)
    ax6[-1].set_xlabel('time [s]')
    fig6.tight_layout()
    plt.savefig(_fm(4), dpi=100, bbox_inches='tight')
    print(f"Saved {FM_PREFIX}4 (attitude)")

    ## figure 7: 3D snapshot with obstacle environment
    ani = visualize_environment(sys_config, sim_data=sim_data, ref_traj=ref_traj,
                                point_down=False, plot_marble=True, if_plot_env=True)
    plt.suptitle(FM_TITLES[0], fontsize=FONT_SIZE_SUBTITLE)   # "Free mass: 3D view"
    plt.savefig(_fm(1), dpi=100, bbox_inches='tight')
    plt.savefig("data/freemass_snapshot.png", dpi=100, bbox_inches='tight')   # legacy path
    print(f"Saved {FM_PREFIX}1 (3D view)")

    plt.show()
    input("Press Enter to exit...")
