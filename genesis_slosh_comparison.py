import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.spatial.transform import Rotation as Rsci


TANK_HALF_WIDTH   = 0.50
TANK_FULL_WIDTH_A = 2.0 * TANK_HALF_WIDTH
FILL_LEVEL        = 0.50
TANK_HEIGHT       = TANK_FULL_WIDTH_A
FILL_HEIGHT_H     = FILL_LEVEL * TANK_HEIGHT

_DODGE_ARG    = np.pi * FILL_HEIGHT_H / TANK_FULL_WIDTH_A
OMEGA_N_DODGE = np.sqrt(np.pi * (9.81 / TANK_FULL_WIDTH_A) * np.tanh(_DODGE_ARG))
T_N_DODGE     = 2.0 * np.pi / OMEGA_N_DODGE
PENDULUM_LENGTH_L = 9.81 / OMEGA_N_DODGE**2

print(f"[Dodge 2000]  a={TANK_FULL_WIDTH_A:.3f} m (full width), "
      f"h={FILL_HEIGHT_H:.3f} m, h/a={FILL_HEIGHT_H/TANK_FULL_WIDTH_A:.2f}")
print(f"              ω_n = {OMEGA_N_DODGE:.4f} rad/s  (T_n = {T_N_DODGE:.3f} s)")
print(f"              Equivalent pendulum length L = {PENDULUM_LENGTH_L:.4f} m")

EXCITATION_AMPLITUDE_G = 0.10
EXCITATION_AMPLITUDE   = EXCITATION_AMPLITUDE_G * 9.81
OMEGA_RATIO            = 1.00
OMEGA_EXC              = OMEGA_RATIO * OMEGA_N_DODGE

SIMULATION_TIME = 5.0 * T_N_DODGE
DT_GENESIS      = 4e-3
SUBSTEPS        = 10
DT_ANALYTICAL   = 1e-3
DAMPING_ZETA    = 0.02

FLUID_MASS_KG     = 1.0
FLUID_DENSITY     = FLUID_MASS_KG / (TANK_FULL_WIDTH_A**2 * FILL_HEIGHT_H)
SLOSH_MASS_FRAC   = 8 * np.tanh(_DODGE_ARG) / (np.pi**3 * (FILL_HEIGHT_H / TANK_FULL_WIDTH_A))
SLOSH_MASS_M1     = SLOSH_MASS_FRAC * FLUID_MASS_KG

print(f"[Fluid]       m_fluid = {FLUID_MASS_KG:.3f} kg  (ρ={FLUID_DENSITY:.2f} kg/m³)")
print(f"              m_1/m_liq = {SLOSH_MASS_FRAC:.4f},  m_1 = {SLOSH_MASS_M1:.4f} kg")

PARTICLE_SIZE     = 0.040
GENESIS_BACKEND   = "cpu"
SHOW_VIEWER       = False

R_PERTURB_INIT = 0.005

SAVE_FIGURES    = True
FIGURE_DIR      = os.path.join(os.path.dirname(__file__), "pictures")
os.makedirs(FIGURE_DIR, exist_ok=True)


def run_analytical_model(omega_exc, A_exc, total_time, dt, l1, zeta):
    n_T   = int(total_time / dt) + 1
    t_arr = np.linspace(0, total_time, n_T)
    g_w   = np.array([0., 0., -9.81])
    omega_n = np.sqrt(9.81 / l1)

    R_o  = np.eye(3)
    w_o  = np.zeros(3)
    al_o = np.zeros(3)

    def box_accel(t):
        return np.array([A_exc * np.sin(omega_exc * t), 0.0, 0.0])

    def slosh_derivs(r1, v1, t):
        a_o   = box_accel(t)
        a_eff = (R_o @ (g_w - a_o)
                 - np.cross(al_o, r1)
                 - np.cross(w_o, np.cross(w_o, r1))
                 - 2.0 * np.cross(w_o, v1))
        lam   = -(np.dot(r1, a_eff) + np.dot(v1, v1)) / l1**2
        v_tang = v1 - (np.dot(r1, v1) / l1**2) * r1
        a_damp = -2.0 * zeta * omega_n * v_tang
        dr = v1.copy()
        dv = a_eff + lam * r1 + a_damp
        return dr, dv

    def rk4_step(r1, v1, t):
        dr1, dv1 = slosh_derivs(r1, v1, t)
        dr2, dv2 = slosh_derivs(r1 + .5*dt*dr1, v1 + .5*dt*dv1, t + 0.5*dt)
        dr3, dv3 = slosh_derivs(r1 + .5*dt*dr2, v1 + .5*dt*dv2, t + 0.5*dt)
        dr4, dv4 = slosh_derivs(r1 +    dt*dr3, v1 +    dt*dv3, t + dt)
        r_new = r1 + (dt / 6.) * (dr1 + 2*dr2 + 2*dr3 + dr4)
        v_new = v1 + (dt / 6.) * (dv1 + 2*dv2 + 2*dv3 + dv4)
        rn = np.linalg.norm(r_new)
        if rn > 1e-10:
            r_new = r_new * (l1 / rn)
        v_new -= (np.dot(r_new, v_new) / l1**2) * r_new
        return r_new, v_new

    r1 = np.array([R_PERTURB_INIT, 0.0, -np.sqrt(max(l1**2 - R_PERTURB_INIT**2, 1e-10))])
    v1 = np.zeros(3)

    r1_arr = np.zeros((n_T, 3))
    v1_arr = np.zeros((n_T, 3))

    for i, t in enumerate(t_arr):
        r1_arr[i] = r1
        v1_arr[i] = v1
        r1, v1 = rk4_step(r1, v1, t)

    return t_arr, r1_arr, v1_arr


def run_genesis_simulation(omega_exc, A_exc, total_time, dt, substeps,
                            half_width, fill_height, tank_height,
                            particle_size, backend, show_viewer):
    try:
        import genesis as gs
    except ImportError:
        raise ImportError(
            "Genesis not installed. Run:\n"
            "  pip3 install genesis-world --break-system-packages"
        )

    if backend == "gpu":
        backend_obj = gs.gpu
    else:
        backend_obj = gs.cpu

    gs.init(backend=backend_obj, logging_level="warning")

    a    = half_width
    h    = fill_height
    H    = tank_height
    eps  = particle_size * 0.5

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt       = dt,
            substeps = substeps,
            gravity  = (0.0, 0.0, -9.81),
        ),
        sph_options=gs.options.SPHOptions(
            lower_bound   = (-a - eps, -a - eps, 0.0),
            upper_bound   = ( a + eps,  a + eps, H + eps),
            particle_size = particle_size,
        ),
        show_viewer=show_viewer,
    )

    plane = scene.add_entity(morph=gs.morphs.Plane())

    liquid = scene.add_entity(
        material=gs.materials.SPH.Liquid(
            mu    = 1e-3,
            gamma = 0.0,
        ),
        morph=gs.morphs.Box(
            pos  = (0.0, 0.0, h / 2.0),
            size = (2 * a - 2 * particle_size, 2 * a - 2 * particle_size, h),
        ),
        surface=gs.surfaces.Default(
            color    = (0.2, 0.6, 1.0, 0.8),
            vis_mode = 'particle',
        ),
    )

    scene.build()

    n_steps   = int(total_time / dt) + 1
    t_arr     = np.zeros(n_steps)
    com_arr   = np.zeros((n_steps, 3))
    comv_arr  = np.zeros((n_steps, 3))
    spread_arr= np.zeros(n_steps)

    print(f"\n[Genesis SPH]  backend={backend}, particle_size={particle_size:.4f} m")
    print(f"               Tank: 2a={2*a:.3f} m  h={h:.3f} m  n_particles≈{liquid.n_particles}")
    print(f"               Running {n_steps} steps × {substeps} substeps …")

    pos0 = liquid.get_particles_pos()
    if hasattr(pos0, 'numpy'):
        pos0 = pos0.numpy()
    equil_com = pos0.mean(axis=0)

    _grav_solvers = [s for s in scene.sim.solvers
                     if getattr(s, '_gravity', None) is not None]
    if not _grav_solvers:
        raise RuntimeError("[Genesis] No solver exposes a `_gravity` field -- "
                           "cannot apply excitation on this Genesis version.")

    def set_runtime_gravity(gx, gy, gz):
        for s in _grav_solvers:
            try:
                s._gravity[None] = (float(gx), float(gy), float(gz))
            except Exception:
                s._gravity.from_numpy(np.array([gx, gy, gz], dtype=gs.np_float))

    set_runtime_gravity(1.234, 0.0, -9.81)
    _gb = float(np.asarray(_grav_solvers[0].gravity).ravel()[0])
    if abs(_gb - 1.234) > 1e-3:
        raise RuntimeError(f"[Genesis] runtime gravity update FAILED "
                           f"(set gx=1.234, read back {_gb:.4f}). The fluid "
                           f"would not be excited -- aborting instead of "
                           f"silently producing zero-amplitude slosh.")
    set_runtime_gravity(0.0, 0.0, -9.81)
    print(f"[Genesis SPH]  runtime gravity excitation ENABLED "
          f"({len(_grav_solvers)} solver field(s) writable).")

    for i in range(n_steps):
        t = i * dt

        a_box_t = A_exc * np.sin(omega_exc * t)
        set_runtime_gravity(-a_box_t, 0.0, -9.81)

        pos = liquid.get_particles_pos()
        vel = liquid.get_particles_vel()
        if hasattr(pos, 'numpy'):
            pos = pos.numpy()
            vel = vel.numpy()
        pos = np.array(pos)
        vel = np.array(vel)

        com  = pos.mean(axis=0)
        comv = vel.mean(axis=0)

        t_arr[i]      = t
        com_arr[i]    = com
        comv_arr[i]   = comv
        spread_arr[i] = pos[:, 0].std()

        if i % max(1, n_steps // 20) == 0:
            xi = com[0] - equil_com[0]
            print(f"  t={t:6.3f}s  CoM=[{com[0]:+.4f}, {com[1]:+.4f}, {com[2]:.4f}]  "
                  f"xi_x={xi:+.5f} m")

        scene.step()

    print("[Genesis SPH]  done.\n")
    return t_arr, com_arr, comv_arr, spread_arr, equil_com


def compute_fft_peak(t_arr, signal):
    N    = len(signal)
    dt   = t_arr[1] - t_arr[0]
    freq = fftfreq(N, d=dt)[:N // 2]
    amp  = np.abs(fft(signal))[:N // 2] * 2 / N
    idx  = np.argmax(amp)
    return freq[idx], amp[idx]


def resample(t_src, y_src, t_dst):
    return np.interp(t_dst, t_src, y_src)


def run_comparison():
    print("=" * 70)
    print("GENESIS SPH  vs  ANALYTICAL 1-SLOSH MODEL")
    print("=" * 70)
    print(f"Excitation:  A = {EXCITATION_AMPLITUDE:.3f} m/s² ({EXCITATION_AMPLITUDE_G:.2f}g)")
    print(f"             ω_exc = {OMEGA_EXC:.4f} rad/s  (ω_ratio = {OMEGA_RATIO:.2f})")
    print(f"             ω_n   = {OMEGA_N_DODGE:.4f} rad/s  (Dodge 2000)")
    print(f"Pendulum L   = {PENDULUM_LENGTH_L:.4f} m  (from ω_n²=g/L)")
    print(f"Simulation:  {SIMULATION_TIME:.1f} s  ({SIMULATION_TIME / T_N_DODGE:.1f} periods)")
    print()

    print("[Analytical]  Running RK4 pendulum …")
    t_ana, r1_arr, v1_arr = run_analytical_model(
        omega_exc  = OMEGA_EXC,
        A_exc      = EXCITATION_AMPLITUDE,
        total_time = SIMULATION_TIME,
        dt         = DT_ANALYTICAL,
        l1         = PENDULUM_LENGTH_L,
        zeta       = DAMPING_ZETA,
    )
    xi_ana_x = r1_arr[:, 0]
    xi_ana_y = r1_arr[:, 1]
    print(f"[Analytical]  done.  Peak |xi_x| = {np.max(np.abs(xi_ana_x)):.5f} m")

    genesis_ok = False
    t_gen = com_arr = comv_arr = spread_arr = equil_com = None

    try:
        t_gen, com_arr, comv_arr, spread_arr, equil_com = run_genesis_simulation(
            omega_exc    = OMEGA_EXC,
            A_exc        = EXCITATION_AMPLITUDE,
            total_time   = SIMULATION_TIME,
            dt           = DT_GENESIS,
            substeps     = SUBSTEPS,
            half_width   = TANK_HALF_WIDTH,
            fill_height  = FILL_HEIGHT_H,
            tank_height  = TANK_HEIGHT,
            particle_size= PARTICLE_SIZE,
            backend      = GENESIS_BACKEND,
            show_viewer  = SHOW_VIEWER,
        )
        xi_gen_x = com_arr[:, 0] - equil_com[0]
        xi_gen_y = com_arr[:, 1] - equil_com[1]
        genesis_ok = True
        print(f"[Genesis]     Peak |xi_x| = {np.max(np.abs(xi_gen_x)):.5f} m")
    except ImportError as e:
        print(f"\n[Genesis]  SKIPPED — {e}\n")
        print("  To install Genesis, run:")
        print("    pip3 install genesis-world --break-system-packages\n")
    except Exception as e:
        print(f"\n[Genesis]  ERROR: {e}\n")
        import traceback; traceback.print_exc()

    print("\n── METRICS ──────────────────────────────────────────────────────")
    f_ana, amp_ana = compute_fft_peak(t_ana, xi_ana_x)
    omega_ana = 2 * np.pi * f_ana
    print(f"[Analytical]  dominant freq = {f_ana:.4f} Hz  ({omega_ana:.4f} rad/s)")
    print(f"              Dodge ω_n     = {OMEGA_N_DODGE:.4f} rad/s  "
          f"→ error = {abs(omega_ana - OMEGA_N_DODGE) / OMEGA_N_DODGE * 100:.2f}%")

    if genesis_ok:
        f_gen, amp_gen = compute_fft_peak(t_gen, xi_gen_x)
        omega_gen = 2 * np.pi * f_gen
        print(f"[Genesis]     dominant freq = {f_gen:.4f} Hz  ({omega_gen:.4f} rad/s)")
        print(f"              vs Dodge ω_n  = {OMEGA_N_DODGE:.4f} rad/s  "
              f"→ error = {abs(omega_gen - OMEGA_N_DODGE) / OMEGA_N_DODGE * 100:.2f}%")

        xi_gen_x_rs = resample(t_gen, xi_gen_x, t_ana)
        rms_err = np.sqrt(np.mean((xi_ana_x - xi_gen_x_rs)**2))
        rms_ref = np.sqrt(np.mean(xi_ana_x**2))
        print(f"[Deviation]   RMS(model - Genesis) = {rms_err:.6f} m  "
              f"({rms_err / (rms_ref + 1e-12) * 100:.1f}% of model RMS)")

        peak_ana = np.max(np.abs(xi_ana_x))
        peak_gen = np.max(np.abs(xi_gen_x))
        print(f"[Amplitude]   Analytical peak = {peak_ana:.5f} m")
        print(f"              Genesis peak    = {peak_gen:.5f} m")
        print(f"              Ratio (gen/ana) = {peak_gen / (peak_ana + 1e-12):.3f}")

    print()

    n_plots = 4 if genesis_ok else 2
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3.5 * n_plots), sharex=False)
    fig.suptitle(
        f"Genesis SPH vs Analytical Slosh Model\n"
        f"Tank: 2a={2*TANK_HALF_WIDTH:.2f} m, h/a={FILL_HEIGHT_H/TANK_FULL_WIDTH_A:.1f},  "
        f"ω_n={OMEGA_N_DODGE:.3f} rad/s,  "
        f"A={EXCITATION_AMPLITUDE:.2f} m/s²,  ζ={DAMPING_ZETA:.2f}",
        fontsize=12, fontweight='bold'
    )

    ax = axes[0]
    ax.plot(t_ana, xi_ana_x * 1e3, color='tab:blue',  lw=1.5, label='Analytical (pendulum) — x')
    ax.plot(t_ana, xi_ana_y * 1e3, color='tab:blue',  lw=1.0, ls='--', alpha=0.5, label='Analytical — y')
    if genesis_ok:
        ax.plot(t_gen, xi_gen_x * 1e3, color='tab:orange', lw=1.5, label='Genesis SPH — x')
        ax.plot(t_gen, xi_gen_y * 1e3, color='tab:orange', lw=1.0, ls='--', alpha=0.5, label='Genesis SPH — y')
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_ylabel('Slosh displacement ξ [mm]')
    ax.set_title('Horizontal slosh displacement: ξ_x(t)  and  ξ_y(t)')
    ax.legend(fontsize=9)
    ax.set_xlabel('Time [s]')

    ax = axes[1]
    N_ana  = len(t_ana)
    freq_a = fftfreq(N_ana, d=DT_ANALYTICAL)[:N_ana // 2]
    amp_a  = np.abs(fft(xi_ana_x))[:N_ana // 2] * 2 / N_ana
    ax.plot(freq_a * 2 * np.pi, amp_a * 1e3, color='tab:blue', lw=1.5, label='Analytical')
    ax.axvline(OMEGA_N_DODGE, color='k', lw=1.0, ls='--', label=f'Dodge ω_n={OMEGA_N_DODGE:.2f} rad/s')
    if genesis_ok:
        N_gen  = len(t_gen)
        freq_g = fftfreq(N_gen, d=DT_GENESIS)[:N_gen // 2]
        amp_g  = np.abs(fft(xi_gen_x))[:N_gen // 2] * 2 / N_gen
        ax.plot(freq_g * 2 * np.pi, amp_g * 1e3, color='tab:orange', lw=1.5, label='Genesis SPH')
    ax.set_xlabel('Frequency [rad/s]')
    ax.set_ylabel('Amplitude [mm]')
    ax.set_title('FFT — dominant frequency comparison')
    ax.set_xlim([0, 5 * OMEGA_N_DODGE])
    ax.legend(fontsize=9)

    if genesis_ok:
        ax = axes[2]
        ax.plot(t_gen, com_arr[:, 2] * 1e3, color='tab:green', lw=1.5, label='Genesis CoM z')
        ax.axhline(equil_com[2] * 1e3, color='k', lw=1.0, ls='--', label=f'Equil z = {equil_com[2]*1e3:.1f} mm')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('CoM z [mm]')
        ax.set_title('Genesis liquid CoM height (sanity check — should be ~constant for lateral excitation)')
        ax.legend(fontsize=9)

        ax = axes[3]
        ax.plot(t_gen, spread_arr * 1e3, color='tab:red', lw=1.5, label='Genesis std(x_particles)')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('x-spread std [mm]')
        ax.set_title('Particle x-spread — free-surface deformation proxy')
        ax.legend(fontsize=9)

    plt.tight_layout()
    if SAVE_FIGURES:
        fig_path = os.path.join(FIGURE_DIR, "genesis_slosh_comparison.png")
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"[Saved]  {fig_path}")
    plt.show()

    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║  GENESIS STATES AVAILABLE FROM LIQUID ENTITY                ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  liquid.get_particles_pos()  → (N, 3)  positions [m]        ║")
    print("║  liquid.get_particles_vel()  → (N, 3)  velocities [m/s]     ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  DERIVED STATES (from particle arrays):                      ║")
    print("║  com_pos   = positions.mean(0)         CoM position [m]      ║")
    print("║  com_vel   = velocities.mean(0)        CoM velocity [m/s]    ║")
    print("║  xi        = com_pos_xy - equil_xy     Slosh displacement[m] ║")
    print("║  xi_dot    = com_vel_xy                Slosh velocity [m/s]  ║")
    print("║  KE        = 0.5*m*|com_vel|²          Slosh kinetic E [J]   ║")
    print("║  spread_x  = std(positions[:,0])       Free surface proxy    ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  ANALYTICAL MODEL STATES (1-slosh pendulum):                 ║")
    print("║  r1  → equivalent to xi  (pendulum position)                 ║")
    print("║  v1  → equivalent to xi_dot (pendulum velocity)              ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    if genesis_ok:
        print(f"\n  Dodge natural frequency:    ω_n = {OMEGA_N_DODGE:.4f} rad/s")
        print(f"  Analytical model frequency: ω   = {omega_ana:.4f} rad/s")
        print(f"  Genesis SPH frequency:      ω   = {omega_gen:.4f} rad/s")
        print(f"\n  Peak amplitude  — model:   {np.max(np.abs(xi_ana_x))*1e3:.2f} mm")
        print(f"                  — Genesis: {np.max(np.abs(xi_gen_x))*1e3:.2f} mm")
    else:
        print("\n  [Genesis not available — only analytical model was run]")
        print(f"  Analytical peak |xi_x| = {np.max(np.abs(xi_ana_x))*1e3:.2f} mm")
        print(f"  Dodge ω_n = {OMEGA_N_DODGE:.4f} rad/s (T_n = {T_N_DODGE:.3f} s)")


if __name__ == "__main__":
    run_comparison()
