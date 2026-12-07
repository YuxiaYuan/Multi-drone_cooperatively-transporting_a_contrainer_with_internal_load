import os
import math
import json
import errno
import shutil
import joblib
import random
import pyquaternion
import numpy as np
import casadi as cs
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import xml.etree.ElementTree as XMLtree

from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation
import matplotlib.animation as animation
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Rotation
from numpy.linalg import pinv, svd
from math import comb

def skew_symmetric(v):

    if isinstance(v, np.ndarray):
        return np.array([[0, -v[0], -v[1], -v[2]],
                         [v[0], 0, v[2], -v[1]],
                         [v[1], -v[2], 0, v[0]],
                         [v[2], v[1], -v[0], 0]])

    return cs.vertcat(
        cs.horzcat(0, -v[0], -v[1], -v[2]),
        cs.horzcat(v[0], 0, v[2], -v[1]),
        cs.horzcat(v[1], -v[2], 0, v[0]),
        cs.horzcat(v[2], v[1], -v[0], 0))

def hat(v):
    if isinstance(v, np.ndarray):
        return np.array([[0, -v[2], v[1]],
                        [v[2],  0, -v[0]],
                        [-v[1], v[0], 0]])
    return cs.vertcat(
        cs.horzcat(0, -v[2], v[1]),
        cs.horzcat(v[2], 0, -v[0]),
        cs.horzcat(-v[1], v[0], 0))


def quaternion_to_euler(q):
    q = pyquaternion.Quaternion(w=q[0], x=q[1], y=q[2], z=q[3])
    yaw, pitch, roll = q.yaw_pitch_roll
    return [roll, pitch, yaw]


def unit_quat(q):
    eps = 1e-9
    if isinstance(q, np.ndarray):
        q_norm = np.linalg.norm(q)
        if q_norm < eps:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return q / q_norm
    else:
        q_norm = cs.norm_2(q)
        return cs.if_else(q_norm < eps,
                          cs.vertcat(1, 0, 0, 0),
                          q / q_norm)

def unit_vec(q):

    if isinstance(q, np.ndarray):
        q_norm = np.sqrt(np.sum(q ** 2))
        if q_norm < 1e-6:
            return q
        else:
            return 1 / q_norm * q

    else:
        q_norm = cs.sqrt(cs.sumsqr(q))
        q_norm_less_than_threshold = cs.lt(q_norm, 1e-6)
        return cs.if_else(q_norm_less_than_threshold, q, 1 / q_norm * q)

def q_to_rot_mat(q):
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]

    if isinstance(q, np.ndarray):
        rot_mat = np.array([
            [1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx ** 2 + qy ** 2)]])

    else:
        rot_mat = cs.vertcat(
            cs.horzcat(1 - 2 * (qy ** 2 + qz ** 2), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)),
            cs.horzcat(2 * (qx * qy + qw * qz), 1 - 2 * (qx ** 2 + qz ** 2), 2 * (qy * qz - qw * qx)),
            cs.horzcat(2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx ** 2 + qy ** 2)))

    return rot_mat

def nullspace(A, rtol=1e-6):
    U, S, Vt = svd(A)
    rank = (S > rtol*S[0]).sum()
    N = Vt[rank:].T
    return N

def compute_u_desired(Fd, Md, R0, rhos, rcond=None):
    Fd = np.asarray(Fd).reshape(3)
    Md = np.asarray(Md).reshape(3)
    R0 = np.asarray(R0).reshape(3,3)
    rhos = np.asarray(rhos)
    if rhos.ndim == 1:
        rhos = rhos.reshape(1,3)
    n = rhos.shape[0]

    B_top = np.hstack([np.eye(3) for _ in range(n)])
    B_bottom = np.hstack([hat(rho) for rho in rhos])
    B = np.vstack([B_top, B_bottom])

    y_top = R0.T @ Fd
    y = np.concatenate([y_top, Md]).reshape(6)

    if rcond is not None:
        B_pinv = np.linalg.pinv(B, rcond=rcond)
    else:
        B_pinv = np.linalg.pinv(B)
    z = B_pinv @ y

    u_min = np.zeros((n, 3))
    for i in range(n):
        z_i = z[3*i:3*(i+1)]
        mu_i = R0 @ z_i
        u_min[i, :] = mu_i

    N = nullspace(B)
    k = N.shape[1]
    N_blocks = []
    for i in range(n):
        block = N[3*i:3*(i+1), :]
        block_global = R0 @ block
        N_blocks.append(block_global)

    def general_mu(w):
        w = np.asarray(w).reshape(k)
        μ = np.zeros((n,3))
        for i in range(n):
            μ[i,:] = u_min[i,:] + N_blocks[i] @ w
        return μ

    return u_min, N_blocks, general_mu

def createTrajectory(sim_time, dt, load, traj_num, filename="data/ref_traj.npz",
                     point_down=True, hover_duration=0.0,
                     decel_duration=2.0):
    x = []; v = []; a = []; quat = []; omega = []; omegadot = []; eulers = []; ti = []; qi = []
    pos_m, vel_m = [], []
    F = []
    for it in range(int((sim_time+5)/dt)):
        traj = get_load_trajX(
            dt * it, traj_num, T=sim_time,
            hover_duration=hover_duration, decel_duration=decel_duration,
        )

        p_ = traj["xL"]
        v_ = traj["dxL"]
        a_ = traj["d2xL"]
        omega_ = traj["omega"]
        omegadot_ = traj["domega"]
        quat_ = traj["quat"]
        x.append(p_)
        v.append(v_)
        a.append(a_)
        omega.append(omega_)
        omegadot.append(omegadot_)
        quat.append(quat_)
        eulers.append(quaternion_to_euler(quat_))

        F_ref_ = load.mo * (a_ - load.g_vec)
        R_ = q_to_rot_mat(quat_)

        M_ref_ = load.Jo_mat @ omegadot_ + np.cross(omega_, load.Jo_mat @ omega_)
        u_min_, _, _ = compute_u_desired(F_ref_, M_ref_, R_, load.ri_B)
        F.append(F_ref_)
        for i in range(load.n):
            u_min_i = u_min_[i, :]
            ti_ = np.linalg.norm(u_min_i)
            if not point_down:
                qi_ = u_min_i / ti_
            else:
                qi_ = -u_min_i / ti_
            qi.append(qi_)
            if np.linalg.norm(qi) < 0.1:
                print(f'there is one error, qi_ is {qi_}')
            ti.append(ti_)

        traj_m = get_load_trajX(
            dt * it, 1, T=sim_time, if_marble=True,
            x_max=0.3, y_max=0.3,
            hover_duration=hover_duration, decel_duration=decel_duration,
        )
        pos_m.append(traj_m['xL'][:2])
        vel_m.append(traj_m['dxL'][:2])


    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    plot_pos = np.array(pos_m)
    plot_vel = np.array(vel_m)
    # Position
    axes[0].plot(plot_pos[:,0], label="x(t)", linewidth=2)
    axes[0].plot(plot_pos[:,1], label="y(t)", linewidth=2)
    axes[0].set_ylabel("Position")
    axes[0].legend()
    axes[0].grid(True)

    # Velocity
    axes[1].plot(plot_vel[:,0], label="vx(t)", linewidth=2)
    axes[1].plot(plot_vel[:,1], label="vy(t)", linewidth=2)
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Velocity")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

    np.savez_compressed(
        filename,
        pos=x, quat=quat, vel=v, omega=omega, euler=eulers,
        acc=a, omegadot=omegadot,
        qi=qi, ti=ti, pos_m=pos_m, vel_m=vel_m,
        hover_duration=np.array(hover_duration),
        decel_duration=np.array(decel_duration),
    )
    return x, quat, v, omega, qi, ti, a, omegadot, eulers

def generate_zero_to_zero_trajectory(a_max, t, omega):
    accel = a_max * np.sin(omega * t)
    vel = (a_max / omega) * (1 - np.cos(omega * t))
    pos = (a_max / omega) * (t - (1 / omega) * np.sin(omega * t))
    jerk = a_max * omega * np.cos(omega * t)
    snap = -a_max * (omega**2) * np.sin(omega * t)
    crackle = -a_max * (omega**3) * np.cos(omega * t)
    pop = a_max * (omega**4) * np.sin(omega * t)
    return pos, vel, accel, jerk, snap, crackle, pop


def smoothstep_order6(t, T):
    """
    Smooth startup function r(t).

    r(0) = 0
    r(T) = 1

    Derivatives r'(t) ... r^(6)(t) are zero
    at both t=0 and t=T.
    """

    scalar = np.isscalar(t)
    t = np.atleast_1d(np.asarray(t, dtype=float))

    u = np.clip(t / T, 0.0, 1.0)

    N = 6

    # Polynomial coefficients for a 13th-order smoothstep
    coeff = np.zeros(2 * N + 2)

    for k in range(N + 1):
        p = N + k + 1
        coeff[p] = (
            (-1) ** k
            * comb(N + k, k)
            * comb(2 * N + 1, N - k)
        )

    result = []

    # compute r, r', ..., r^(6)
    for d in range(7):

        val = np.zeros_like(u)

        for p, cp in enumerate(coeff):

            if p >= d and cp != 0:

                factor = 1

                for j in range(d):
                    factor *= (p - j)

                val += cp * factor * u ** (p - d)

        val /= T ** d

        if d == 0:
            val = np.where(
                t <= 0,
                0.0,
                np.where(t >= T, 1.0, val)
            )
        else:
            val = np.where(
                (t <= 0) | (t >= T),
                0.0,
                val
            )

        result.append(val)

    if scalar:
        return [x[0] for x in result]

    return result


def _smooth_phase(t, T):
    """Return phase time tau and its first six derivatives.

    ``tau_dot`` is the order-6 smoothstep, so it rises smoothly from zero to
    one without ever speeding the underlying trajectory up.  After the ramp,
    phase time advances at the normal rate (with only a constant time lag).
    """
    if T <= 0:
        raise ValueError("T_ramp must be positive")

    tt = np.atleast_1d(np.asarray(t, dtype=float))
    u = np.clip(tt / T, 0.0, 1.0)
    N = 6
    coeff = np.zeros(2 * N + 2)
    for k in range(N + 1):
        p = N + k + 1
        coeff[p] = ((-1) ** k * comb(N + k, k)
                    * comb(2 * N + 1, N - k))

    # Integral of the smoothstep.  Continue with unit slope after the ramp.
    tau_ramp = np.zeros_like(tt)
    tau_at_T = 0.0
    for p, cp in enumerate(coeff):
        if cp != 0:
            tau_ramp += T * cp * u ** (p + 1) / (p + 1)
            tau_at_T += T * cp / (p + 1)
    tau = np.where(tt <= 0.0, 0.0,
                   np.where(tt < T, tau_ramp, tau_at_T + tt - T))

    ramp = smoothstep_order6(tt, T)
    # tau^(n) = r^(n-1), n >= 1
    return [tau] + ramp[:6]


def _motion_phase(t, T_ramp, hover_start=None, T_decel=2.0):
    """Phase time for smooth start, optional deceleration, and hover.

    ``hover_start`` is the time at which deceleration begins.  The phase rate
    reaches zero after ``T_decel`` and remains zero thereafter, so positions
    are held and all trajectory derivatives vanish during terminal hover.
    """
    startup = _smooth_phase(t, T_ramp)
    if hover_start is None:
        return startup
    if T_decel <= 0:
        raise ValueError("decel_duration must be positive")
    if hover_start < T_ramp:
        raise ValueError("hover deceleration must start after the startup ramp")

    tt = np.atleast_1d(np.asarray(t, dtype=float))
    elapsed = tt - float(hover_start)
    decel = _smooth_phase(elapsed, T_decel)
    tau_at_stop = _smooth_phase(float(hover_start), T_ramp)[0][0]
    after_stop = elapsed >= 0.0

    phase = [np.where(
        after_stop,
        tau_at_stop + elapsed - decel[0],
        startup[0],
    )]
    phase.append(np.where(after_stop, 1.0 - decel[1], startup[1]))
    for derivative in range(2, 7):
        phase.append(np.where(
            after_stop, -decel[derivative], startup[derivative]
        ))
    return phase


def _partial_bell(n, k, phase_derivatives):
    """Partial Bell polynomial used by the higher-order chain rule."""
    bell = np.zeros((n + 1, k + 1, phase_derivatives[0].size))
    bell[0, 0, :] = 1.0
    for nn in range(1, n + 1):
        for kk in range(1, min(nn, k) + 1):
            for j in range(1, nn - kk + 2):
                bell[nn, kk] += (comb(nn - 1, j - 1)
                                 * phase_derivatives[j - 1]
                                 * bell[nn - j, kk - 1])
    return bell[n, k]


def base_derivatives(t, f=0.2, a=6.0, b=6.0, vz=0.1):
    """
    Original figure-8 trajectory and its derivatives.

    x = a*sin(f*t)
    y = b*sin(f*t)*cos(f*t)
      = b/2*sin(2*f*t)

    z displacement = vz*t

    Returns:
        q[0] = position
        q[1] = velocity
        ...
        q[6] = sixth derivative
    """

    scalar = np.isscalar(t)

    t = np.atleast_1d(
        np.asarray(t, dtype=float)
    )

    q = []

    for n in range(7):

        # nth derivative of a*sin(f*t)
        x_n = (
            a
            * f ** n
            * np.sin(f * t + n * np.pi / 2)
        )

        # y = b/2*sin(2*f*t)
        y_n = (
            b / 2
            * (2 * f) ** n
            * np.sin(
                2 * f * t + n * np.pi / 2
            )
        )

        if n == 0:
            z_n = vz * t

        elif n == 1:
            z_n = np.full_like(t, vz)

        else:
            z_n = np.zeros_like(t)

        q_n = np.vstack([
            x_n,
            y_n,
            z_n
        ])

        if scalar:
            q_n = q_n[:, 0]

        q.append(q_n)

    return q


def figure8_reference(
    t,
    T_ramp=5.0,
    f=0.2,
    a=6.0,
    b=6.0,
    z0=0.1,
    vz=0.1,
    hover_start=None,
    T_decel=2.0,
):
    """
    Smooth-start figure-8 trajectory using phase (time) scaling.

    Returns:

        refs[0] = position
        refs[1] = velocity
        refs[2] = acceleration
        refs[3] = jerk
        refs[4] = 4th derivative
        refs[5] = 5th derivative
        refs[6] = 6th derivative

    The drone starts with:
        velocity     = 0
        acceleration = 0
        jerk         = 0

    During startup the phase rate stays in [0, 1].  Consequently, the
    trajectory's speed cannot exceed the un-ramped figure-8 maximum merely
    because of the ramp.
    """

    scalar = np.isscalar(t)

    tt = np.atleast_1d(
        np.asarray(t, dtype=float)
    )

    # tau, tau_dot, ..., tau^(6).  In particular, 0 <= tau_dot <= 1.
    tau = _motion_phase(tt, T_ramp, hover_start, T_decel)

    # Original figure-8 derivatives evaluated at the slowed phase time.
    q = base_derivatives(
        tau[0],
        f=f,
        a=a,
        b=b,
        vz=vz
    )

    refs = []

    for n in range(7):
        if n == 0:
            dn = q[0].copy()
        else:
            # Faà di Bruno's formula for q(tau(t)).
            dn = np.zeros((3, tt.size))
            phase_derivatives = tau[1:n + 1]
            for k in range(1, n + 1):
                dn += q[k] * _partial_bell(
                    n, k, phase_derivatives
                )[None, :]

        # Add constant initial height
        if n == 0:
            dn[2, :] += z0

        if scalar:
            dn = dn[:, 0]

        refs.append(dn)

    return refs


def get_load_trajX(t, traj_num=0, T=20, if_marble=False, x_max=0.5,
                   y_max=0.5, hover_duration=0.0, decel_duration=2.0):
    load_traj = {}
    hover_start = None
    if hover_duration > 0.0:
        hover_start = T - hover_duration - decel_duration
        if hover_start <= 0.0:
            raise ValueError(
                "hover_duration + decel_duration must be smaller than T"
            )
    if traj_num == 0:
        refs = figure8_reference(
        t,
        T_ramp=5.0,
        f=0.2,
        a=6.0,
        b=6.0,
        z0=0.1,
        vz=0.0,
        hover_start=hover_start,
        T_decel=decel_duration,
        )

        load_traj['xL']   = refs[0]
        load_traj['dxL']  = refs[1]
        load_traj['d2xL'] = refs[2]
        load_traj['d3xL'] = refs[3]
        load_traj['d4xL'] = refs[4]
        load_traj['d5xL'] = refs[5]
        load_traj['d6xL'] = refs[6]

        dx = load_traj['dxL'][0]
        dy = load_traj['dxL'][1]

        if np.hypot(dx, dy) > 1e-6:
            yaw = np.arctan2(dy, dx)
        else:
            yaw = 0.0

        if yaw > 0.8:
            yaw -= 2 * np.pi

        load_traj['yaw'] = 0.0
        # f = 0.2
        # a = 6           if not if_marble else x_max
        # b = 6           if not if_marble else y_max
        # c = 0.1 + 0.1*t if not if_marble else 0

        # load_traj['xL'] = np.array([a * np.sin(f * t) ,
        #                             b * np.sin(f * t) * np.cos(f * t),
        #                             c])

        # load_traj['dxL'] = np.array([a * f * np.cos(f * t),
        #                              b * f * (np.cos(f * t) ** 2 - np.sin(f * t) ** 2),
        #                              0.1])

        # load_traj['d2xL'] = np.array([-a * f ** 2 * np.sin(f * t),
        #                               -2 * b * f ** 2 * np.sin(f * t) * np.cos(f * t),
        #                               0])

        # load_traj['d3xL'] = np.array([-a * f ** 3 * np.cos(f * t),
        #                               -b * f ** 3 * (np.cos(f * t) ** 2 - np.sin(f * t) ** 2),
        #                               0])

        # load_traj['d4xL'] = np.array([a * f ** 4 * np.sin(f * t),
        #                               b * f ** 4 * (2 * np.sin(f * t) ** 2 - 2 * np.cos(f * t) ** 2),
        #                               0])

        # load_traj['d5xL'] = np.array([a * f ** 5 * np.cos(f * t),
        #                               -b * f ** 5 * (np.cos(f * t) ** 2 - np.sin(f * t) ** 2),
        #                               0])

        # load_traj['d6xL'] = np.array([-a * f ** 6 * np.sin(f * t),
        #                               -2 * b * f ** 6 * np.sin(f * t) * np.cos(f * t),
        #                               0])

        # dx = load_traj['dxL'][0]
        # dy = load_traj['dxL'][1]

        # yaw = np.arctan2(dy, dx)

        # if yaw > 0.8:
        #     yaw -= 2 * np.pi

        # load_traj['yaw'] = 0

    if traj_num == 1:
        f = 0.2
        a = -3.0 if not if_marble else x_max
        b = 3.0 if not if_marble else y_max
        omega = 2 * np.pi * f
        T_ramp = 1.0

        scalar = np.isscalar(t)
        tt = np.atleast_1d(np.asarray(t, dtype=float))

        tau = _motion_phase(tt, T_ramp, hover_start, decel_duration)
        theta = omega * tau[0]

        # Circle derivatives with respect to phase time tau.
        q = []
        for n in range(7):
            x_n = (-a) * omega ** n * np.cos(theta + n * np.pi / 2)
            y_n = b * omega ** n * np.sin(theta + n * np.pi / 2)

            if n == 0:
                z_n = (0.1 + 0.1 * tau[0]) if not if_marble \
                    else np.zeros_like(tt)
            elif n == 1:
                z_n = 0.1 * np.ones_like(tt) if not if_marble else np.zeros_like(tt)
            else:
                z_n = np.zeros_like(tt)

            q.append(np.vstack([x_n, y_n, z_n]))

        # Chain rule for q(tau(t)); all derivatives become zero in hover.
        refs = []
        for n in range(7):
            if n == 0:
                dn = q[0].copy()
            else:
                dn = np.zeros((3, tt.size))
                for k in range(1, n + 1):
                    dn += q[k] * _partial_bell(
                        n, k, tau[1:n + 1]
                    )[None, :]

            refs.append(dn)

        if scalar:
            load_traj['xL']   = refs[0][:, 0]
            load_traj['dxL']  = refs[1][:, 0]
            load_traj['d2xL'] = refs[2][:, 0]
            load_traj['d3xL'] = refs[3][:, 0]
            load_traj['d4xL'] = refs[4][:, 0]
            load_traj['d5xL'] = refs[5][:, 0]
            load_traj['d6xL'] = refs[6][:, 0]
        else:
            load_traj['xL']   = refs[0]
            load_traj['dxL']  = refs[1]
            load_traj['d2xL'] = refs[2]
            load_traj['d3xL'] = refs[3]
            load_traj['d4xL'] = refs[4]
            load_traj['d5xL'] = refs[5]
            load_traj['d6xL'] = refs[6]
    # if traj_num == 1:
    #     f = 0.2
    #     a = -3          if not if_marble else x_max
    #     b = 3           if not if_marble else y_max
    #     c = 0.1 + 0.1*t if not if_marble else 0


    #     load_traj['xL'] = np.array([a * (- np.cos(2 * np.pi * f * t)),
    #                                 b * np.sin(2 * np.pi * f * t),
    #                                 c])

    #     load_traj['dxL'] = 2 * np.pi * np.array([f * a * np.sin(2 * np.pi * f * t),
    #                                              f * b * np.cos(2 * np.pi * f * t),
    #                                              0.1])

    #     load_traj['d2xL'] = (2 * np.pi) ** 2 * np.array([f ** 2 * a * np.cos(2 * np.pi * f * t),
    #                                                      -f ** 2 * b * np.sin(2 * np.pi * f * t),
    #                                                      0])

    #     load_traj['d3xL'] = (2 * np.pi) ** 3 * np.array([-f ** 3 * a * np.sin(2 * np.pi * f * t),
    #                                                      -f ** 3 * b * np.cos(2 * np.pi * f * t),
    #                                                      0])

    #     load_traj['d4xL'] = (2 * np.pi) ** 4 * np.array([f ** 4 * a * np.cos(2 * np.pi * f * t),
    #                                                      f ** 4 * b * np.sin(2 * np.pi * f * t),
    #                                                      0])

    #     load_traj['d5xL'] = (2 * np.pi) ** 5 * np.array([f ** 5 * a * np.sin(2 * np.pi * f * t),
    #                                                      f ** 5 * b * np.cos(2 * np.pi * f * t),
    #                                                      0])

    #     load_traj['d6xL'] = (2 * np.pi) ** 6 * np.array([f ** 6 * a * np.cos(2 * np.pi * f * t),
    #                                                      -f ** 6 * b * np.sin(2 * np.pi * f * t),
    #                                                      0])

    if traj_num == 2:

        poz_0 = 0.5                  if not if_marble else 0
        omega = 2 * np.pi / T
        a_x_max = 0.5                if not if_marble else 0
        pos_x, vel_x, accel_x, jerk_x, snap_x, crackle_x, pop_x = \
            generate_zero_to_zero_trajectory(a_x_max, t, omega)
        a_y_max = 0
        pos_y, vel_y, accel_y, jerk_y, snap_y, crackle_y, pop_y = \
            generate_zero_to_zero_trajectory(a_y_max, t, omega)
        a_z_max = 0
        pos_z, vel_z, accel_z, jerk_z, snap_z, crackle_z, pop_z = \
            generate_zero_to_zero_trajectory(a_z_max, t, omega)

        load_traj['xL'] = np.array([pos_x,
                                    pos_y,
                                    pos_z + poz_0])

        load_traj['dxL'] = np.array([vel_x,
                                     vel_y,
                                     vel_z])

        load_traj['d2xL'] = np.array([accel_x, accel_y, accel_z])
        load_traj['d3xL'] = np.array([jerk_x, jerk_y, jerk_z])
        load_traj['d4xL'] = np.array([snap_x, snap_y, snap_z])
        load_traj['d5xL'] = np.array([crackle_x, crackle_y, crackle_z])
        load_traj['d6xL'] = np.array([pop_x, pop_y, pop_z])

    yaw = 0
    load_traj['euler'] = np.array([0, 0, yaw])
    q_xyzw = Rotation.from_euler('xyz', load_traj['euler']).as_quat()
    load_traj['quat'] = np.roll(q_xyzw, 1)
    load_traj['omega'] = np.array([0, 0, 0])
    load_traj['domega'] = np.array([0, 0, 0])

    return load_traj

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

def visualize_environment(sys_config, sim_data=None, real_data=None, ref_traj=None,
                          point_down=True, plot_marble=False, if_plot_env=True, save_dir=None):
    env_instance = sys_config.env
    drone_num    = sys_config.n
    li           = sys_config.l_i
    ri_B         = sys_config.ri_B
    load_E       = sys_config.load_E
    w, d, h      = sys_config.w, sys_config.d, sys_config.h

    traj_plot = None
    if sim_data is not None:
        traj_plot = np.array(sim_data["sim_results"])
        cable_block = 3 * drone_num
        fixed = 13 + 2 * cable_block
        marble_dims = (traj_plot.shape[1] - fixed) // 2
        layout = [3, 4, 3, 3, cable_block, cable_block, marble_dims, marble_dims]
        indices = np.cumsum(layout)[:-1]

        parts = np.split(traj_plot, indices, axis=1)
        pos, quat, vel, omega, qis, wis, pos_m, vel_m = parts
        qi_list = qis.reshape(-1, drone_num, 3)
        u_data = np.array(sim_data["sim_u"])


    if real_data is not None:
        traj_plot = np.array(real_data["real_results"])
        cable_block = 3 * drone_num
        fixed = 13 + 2 * cable_block
        marble_dims = (traj_plot.shape[1] - fixed) // 2
        layout = [3, 4, 3, 3, cable_block, cable_block, marble_dims, marble_dims]
        indices = np.cumsum(layout)[:-1]

        parts = np.split(traj_plot, indices, axis=1)
        pos, quat, vel, omega, qis, wis, pos_m, vel_m = parts
        qi_list = qis.reshape(-1, drone_num, 3)

    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(111, projection='3d')

    if if_plot_env:
        env_instance.plot_boundary(ax, env_instance.boundary)
        for obs in env_instance.obstacles:
            if obs.type == 'sphere':
                env_instance.plot_sphere(ax, obs)
            if obs.type == "box":
                env_instance.plot_aabb(ax, obs)
            if obs.type == "cylinder":
                env_instance.plot_cylinder(ax, obs)
        b = env_instance.boundary
        ax.set_xlim(b[0], b[3]); ax.set_ylim(b[1], b[4]); ax.set_zlim(b[2], b[5])
    else:
        pos_ref = np.array(ref_traj["pos"])
        min_val = np.min(pos_ref[:, 0:2]) - 1
        max_val = np.max(pos_ref[:, 0:2]) + 1
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.set_zlim(-1, 3)
        # Adjust the box, rather than the limits, to preserve the fixed z range.
        ax.set_aspect('equal', adjustable='box')
        ax.set_zticks([-1, 1, 3])
        ax.tick_params(axis='z', labelsize=8, pad=6)
    if ref_traj is not None:
        pos_ref   = np.array(ref_traj["pos"])
        ax.plot(pos_ref[:,0], pos_ref[:,1], pos_ref[:,2], 'k--', label='Container reference')
    if traj_plot is not None:
        cable_colors = ['b', 'g', 'c', 'm']
        traj_line,   = ax.plot([], [], [], 'r-', alpha=0.7, linewidth=1.5,
                              label='Container real trajectory')
        traj_cables  = [ax.plot([], [], [], cable_colors[n] + '-', alpha=0.0,
                                label='_nolegend_')[0] for n in range(drone_num)]
        load_dot,    = ax.plot([], [], [], 'ro', markersize=4)
        attach_dots  = [ax.plot([], [], [], 'bo', markersize=3)[0] for n in range(drone_num)]
        cables       = [ax.plot([], [], [], cable_colors[n], linewidth=1.5)[0] for n in range(drone_num)]

        if plot_marble:
            n_pend = max(1, pos_m.shape[1] // 3)
            marble_colors = ['k', 'green', 'purple', 'brown', 'teal', 'olive']
            marble_dots   = []
            marble_trails = []
            for _p in range(n_pend):
                col = marble_colors[_p % len(marble_colors)]
                _label = 'Point-mass' if n_pend == 1 else f'Liquid Mode {_p+1}'
                d, = ax.plot([], [], [], 'o', color=col, markersize=8,
                              label=_label, zorder=10)
                tr, = ax.plot([], [], [], '-', color=col, alpha=0.4, linewidth=1)
                marble_dots.append(d); marble_trails.append(tr)
            marble_dot   = marble_dots[0]
            marble_trail = marble_trails[0]
        load_surface = Poly3DCollection([], facecolors='red', alpha=0.3, edgecolors='darkred')
        ax.add_collection3d(load_surface)

        drone_num = int(drone_num)
        p_att = []
        p_anchor = []
        for t in range(pos.shape[0]):
            pos_t = pos[t, :]
            R_o = q_to_rot_mat(np.array(quat[t, :]))
            att_pts_ = []
            p_anchor_ = []
            for i in range(drone_num):
                p_r_ti = pos_t + R_o.T @ ri_B[i]
                if not point_down:
                    p_anchor_ti = p_r_ti + li[i] * unit_vec(qi_list[t][i])
                else:
                    p_anchor_ti = p_r_ti - li[i] * unit_vec(qi_list[t][i])
                att_pts_.append(p_r_ti)
                p_anchor_.append(p_anchor_ti)
            p_att.append(att_pts_)
            p_anchor.append(p_anchor_)
        p_att = np.array(p_att)
        p_anchor = np.array(p_anchor)

        if plot_marble:
            _marble_world_list = [np.empty((pos.shape[0], 3))
                                  for _ in range(n_pend)]
            for _tf in range(pos.shape[0]):
                _rot_tf = R.from_quat(np.array([quat[_tf, 1], quat[_tf, 2],
                                                quat[_tf, 3], quat[_tf, 0]]))
                for _p in range(n_pend):
                    if pos_m.shape[1]== 2:
                        _pm = np.hstack([pos_m[_tf, 3*_p : 3*_p + 2], 0])
                    else:
                        _pm = pos_m[_tf, 3*_p : 3*_p + 3]
                    _marble_world_list[_p][_tf] = _rot_tf.apply(_pm) + pos[_tf]
            _marble_world = _marble_world_list[0]

        def get_load_faces(p, rot, e):
            v_local = np.array([
                [-e[0], -e[1], -e[2]], [e[0], -e[1], -e[2]], [e[0], e[1], -e[2]], [-e[0], e[1], -e[2]],
                [-e[0], -e[1],  e[2]], [e[0], -e[1],  e[2]], [e[0], e[1],  e[2]], [-e[0], e[1],  e[2]]
            ])
            v = rot.apply(v_local) + p

            return [
                [v[0], v[1], v[2], v[3]],
                [v[4], v[5], v[6], v[7]],
                [v[0], v[1], v[5], v[4]],
                [v[2], v[3], v[7], v[6]],
                [v[1], v[2], v[6], v[5]],
                [v[0], v[3], v[7], v[4]]
            ]

        def init():
            traj_line.set_data([], [])
            traj_line.set_3d_properties([])
            for tc in traj_cables:
                tc.set_data([], [])
                tc.set_3d_properties([])
            load_dot.set_data([], [])
            load_dot.set_3d_properties([])
            if plot_marble:
                for d, tr in zip(marble_dots, marble_trails):
                    d.set_data([], []); d.set_3d_properties([])
                    tr.set_data([], []); tr.set_3d_properties([])
                return [traj_line] + traj_cables + [load_dot, load_surface] + marble_dots + marble_trails
            else:
                return [traj_line] + traj_cables + [load_dot, load_surface]

        def _quat_to_scipy(q):
            return np.array([q[1], q[2], q[3], q[0]])

        def update(frame):
          try:
            p_curr = pos[frame]
            rot = R.from_quat(_quat_to_scipy(quat[frame]))

            traj_line.set_data(pos[:frame + 1, 0], pos[:frame + 1, 1])
            traj_line.set_3d_properties(pos[:frame + 1, 2])
            for i in range(drone_num):
                traj_cables[i].set_data(p_anchor[:frame, i, 0], p_anchor[:frame, i, 1])
                traj_cables[i].set_3d_properties(p_anchor[:frame, i, 2])

            faces = get_load_faces(p_curr, rot, load_E)
            load_surface.set_verts(faces)

            load_dot.set_data([p_curr[0]], [p_curr[1]])
            load_dot.set_3d_properties([p_curr[2]])

            for i in range(drone_num):
                p_ri = p_att[frame, i]
                p_anchori = p_anchor[frame, i]
                attach_dots[i].set_data([p_ri[0]], [p_ri[1]])
                attach_dots[i].set_3d_properties([p_ri[2]])
                cables[i].set_data([p_anchori[0], p_ri[0]], [p_anchori[1], p_ri[1]])
                cables[i].set_3d_properties([p_anchori[2], p_ri[2]])

            if plot_marble:
                trail_start = max(0, frame - 300)
                for _p in range(n_pend):
                    world_m = _marble_world_list[_p][frame]
                    marble_dots[_p].set_data([world_m[0]], [world_m[1]])
                    marble_dots[_p].set_3d_properties([world_m[2]])
                    trail_arr = _marble_world_list[_p][trail_start:frame:5]
                    if len(trail_arr) > 1:
                        marble_trails[_p].set_data(trail_arr[:, 0], trail_arr[:, 1])
                        marble_trails[_p].set_3d_properties(trail_arr[:, 2])

                return ([traj_line] + traj_cables + [load_dot, load_surface]
                        + marble_dots + marble_trails + attach_dots + cables)
            else:
                return [traj_line] + traj_cables + [load_dot, load_surface] + attach_dots + cables
          except Exception as _e:
            import traceback
            print(f"\n[Animation ERROR at frame {frame}]: {_e}")
            traceback.print_exc()
            return []
        _anim_stride = max(1, len(pos) // 200)
        ani = FuncAnimation(fig, update, frames=range(0, len(pos), _anim_stride),
                            init_func=init, blit=False, interval=50, repeat=False)

        plt.legend(loc='upper left')

        save_dir =  None
        if save_dir is not None:
            writer = animation.FFMpegWriter(
            fps=30,
            codec='libx264',
            bitrate=5000,
            extra_args=['-pix_fmt', 'yuv420p']
            )

            ani.save(save_dir, writer=writer, dpi=300)
        return ani
    else:
       plt.show()
