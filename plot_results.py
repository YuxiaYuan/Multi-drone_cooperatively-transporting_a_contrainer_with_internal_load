from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.ticker import MaxNLocator
from scipy.spatial.transform import Rotation as R
from cuavs_utils import quaternion_to_euler, visualize_environment
from paper_plot_style import RAL_STYLE

class _CanvasFFMpegWriter(FFMpegWriter):
    """Encode the rendered Agg canvas without savefig redrawing every artist."""

    def grab_frame(self, **savefig_kwargs):
        self._proc.stdin.write(self.fig.canvas.buffer_rgba())


def save_animation_videos(animations, output_dir="paper_revision/animations", *,
                          prefix="case", dpi=150):
    """Save each distinct animation as H.264 MP4 at the playback rate (20 fps).

    Larger video figures and sparse ticks keep labels readable. Aliased figure
    animations are encoded once and map to the same output path.
    """
    if not FFMpegWriter.isAvailable():
        raise RuntimeError('MP4 export requires ffmpeg on PATH')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved, paths = {}, {}
    for name, ani in animations.items():
        if ani in saved:
            paths[name] = saved[ani]
            continue
        fig = ani._fig
        is_3d = any(ax.name == '3d' for ax in fig.axes)
        rows = max((ax.get_subplotspec().get_gridspec().nrows
                    for ax in fig.axes if ax.get_subplotspec() is not None), default=2)
        fig.set_size_inches(12.8, 9.6 if is_3d else max(7.2, rows * 3.0))
        fig.set_dpi(dpi)
        for ax in fig.axes:
            if not ax.get_visible():
                continue
            ax.tick_params(axis='both', labelsize=12, pad=5)
            ax.xaxis.label.set_fontsize(14)
            ax.yaxis.label.set_fontsize(14)
            ax.title.set_fontsize(13)
            # Startup panels have much less horizontal space than main panels.
            narrow = ax.get_position().width < 0.25
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if narrow else 5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.get_offset_text().set_fontsize(11)
            ax.yaxis.get_offset_text().set_fontsize(11)
            if is_3d:
                ax.tick_params(axis='z', labelsize=12, pad=6)
            legend = ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_fontsize(11)
        # Resolve layout once; prevent labels and axes from shifting per frame.
        fig.canvas.draw()
        if not is_3d:
            fig.set_layout_engine('none')
        path = output_dir / f'{prefix}_{name}.mp4'
        writer = _CanvasFFMpegWriter(
            fps=20, codec='libx264',
            extra_args=['-crf', '18', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', '-threads', '2'],
        )
        print(f'Saving {path}', flush=True)
        # Cache the static 2D axes/labels; 3D artists require full projection.
        artists = list(ani._init_func())
        use_blit = fig.canvas.supports_blit and not is_3d
        if use_blit:
            for artist in artists:
                artist.set_animated(True)
            fig.canvas.draw()
            background = fig.canvas.copy_from_bbox(fig.bbox)
        try:
            with writer.saving(fig, str(path), dpi):
                for frame in ani.new_saved_frame_seq():
                    updated = ani._func(frame)
                    if use_blit:
                        fig.canvas.restore_region(background)
                        for artist in sorted(updated, key=lambda item: item.get_zorder()):
                            fig.draw_artist(artist)
                    else:
                        fig.canvas.draw()
                    writer.grab_frame()
        finally:
            for artist in artists:
                artist.set_animated(False)
            ani._init_func()
        saved[ani] = paths[name] = path
    return paths


def _animate_2d_figure(fig, number_of_samples, dt, *, trajectory_axes=()):
    """Reveal curves using the same frames and timing as visualize_environment.

    Time-series curves are sliced by time (including startup/zoom panels).
    Curves on trajectory_axes are sliced by sample; their reference stays visible.
    Keep the returned animation alive while displaying or saving the figure.
    """
    curves = []
    markers = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        ax.set_xlim(ax.get_xlim())
        ax.set_ylim(ax.get_ylim())
        for line in list(ax.lines):
            if ax in trajectory_axes and line.get_label() == 'reference':
                continue
            x, y = (np.asarray(values).copy() for values in line.get_data())
            sample_time = np.arange(len(x)) * dt if ax in trajectory_axes else x
            curves.append((line, x, y, sample_time))
            marker, = ax.plot([], [], 'o', color=line.get_color(),
                              markersize=3, label='_nolegend_')
            markers.append(marker)
    clock_text = fig.text(0.99, 0.005, '', ha='right', va='bottom', fontsize=9)

    def init():
        for line, *_ in curves:
            line.set_data([], [])
        for marker in markers:
            marker.set_data([], [])
        clock_text.set_text('')
        return [item[0] for item in curves] + markers + [clock_text]

    def update(frame):
        current_time = frame * dt
        for (line, x, y, sample_time), marker in zip(curves, markers):
            end = np.searchsorted(sample_time, current_time, side='right')
            line.set_data(x[:end], y[:end])
            if end:
                marker.set_data(x[end - 1:end], y[end - 1:end])
            else:
                marker.set_data([], [])
        clock_text.set_text(f't = {current_time:.2f} s')
        return [item[0] for item in curves] + markers + [clock_text]

    stride = max(1, number_of_samples // 200)
    ani = FuncAnimation(fig, update, frames=range(0, number_of_samples, stride),
                        init_func=init, blit=False, interval=50, repeat=False)
    # Retain a reference even when a caller only keeps the figure.
    fig._trajectory_animation = ani
    init()
    return ani


def animate_drone_trajectories(sys_config, real_traj, *, style=RAL_STYLE,
                               point_down=True, show=False):
    """Animate world-frame drone paths and velocities reconstructed from states.

    Uses p_i = p_c + R r_i +/- l_i q_i and its kinematic derivative,
    with body-frame payload angular velocity and q_dot = w_i cross q_i.
    Returns the figure, animation, and position/velocity arrays (N, drones, 3).
    """
    state = np.asarray(real_traj['sim_results'], dtype=float)
    n_uav = int(sys_config.n)
    if state.ndim != 2 or len(state) < 2 or state.shape[1] < 13 + 6 * n_uav:
        raise ValueError('Drone animation requires at least two payload/cable states')
    dt = _archive_scalar(real_traj, 'dt', float(sys_config.dt))
    rotation = R.from_quat(state[:, 3:7][:, [1, 2, 3, 0]]).as_matrix()
    offsets = np.asarray(sys_config.ri_B, dtype=float).reshape(n_uav, 3)
    lengths = np.asarray(sys_config.l_i, dtype=float).reshape(1, n_uav, 1)
    q = state[:, 13:13 + 3 * n_uav].reshape(-1, n_uav, 3)
    q_norm = np.linalg.norm(q, axis=2, keepdims=True)
    if np.any(q_norm < 1e-12):
        raise ValueError('Cable directions must be nonzero')
    q = q / q_norm
    w = state[:, 13 + 3 * n_uav:13 + 6 * n_uav].reshape(-1, n_uav, 3)
    sign = -1 if point_down else 1
    positions = (state[:, None, :3] + np.einsum('tij,nj->tni', rotation, offsets)
                 + sign * lengths * q)
    rotational_velocity = np.cross(state[:, None, 10:13], offsets[None, :, :])
    velocities = (state[:, None, 7:10]
                  + np.einsum('tij,tnj->tni', rotation, rotational_velocity)
                  + sign * lengths * np.cross(w, q))
    time = np.arange(len(state)) * dt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    path_ax, *velocity_axes = axes.ravel()
    for drone in range(n_uav):
        color = style.colors[drone % len(style.colors)]
        label = f'Drone {drone + 1}'
        path_ax.plot(positions[:, drone, 0], positions[:, drone, 1],
                     color=color, linewidth=style.line_width, label=label)
        for component, ax in enumerate(velocity_axes):
            ax.plot(time, velocities[:, drone, component],
                    color=color, linewidth=style.line_width, label=label)
    style.format_axis(path_ax, xlabel='x [m]', ylabel='y [m]', legend=True)
    path_ax.set_aspect('equal', adjustable='box')
    for component, ax in enumerate(velocity_axes):
        style.format_axis(ax, xlabel='Time [s]',
                          ylabel=fr'$v_{"xyz"[component]}$ [m/s]', legend=True)
    ani = _animate_2d_figure(fig, len(state), dt, trajectory_axes=(path_ax,))
    if show:
        plt.show()
    return {'figure': fig, 'animation': ani, 'positions': positions,
            'velocities': velocities}


def _animate_paper_figures(figures, sys_config, real_traj, style, *, xy_axes=()):
    """Create one animation for every paper figure plus the drone figure."""
    n = len(real_traj['sim_results'])
    dt = _archive_scalar(real_traj, 'dt', float(sys_config.dt))
    animations = {}
    figure_animations = {}
    for name, fig in figures.items():
        if fig is None:
            continue
        if fig not in figure_animations:
            figure_animations[fig] = _animate_2d_figure(
                fig, n, dt, trajectory_axes=xy_axes
            )
        animations[name] = figure_animations[fig]
    drones = animate_drone_trajectories(sys_config, real_traj, style=style)
    animations['drones'] = drones['animation']
    return animations, drones

def _archive_scalar(archive, key, default):
    return float(np.asarray(archive[key]).item()) if key in archive else default


def _norm_statistics(error, mask):
    """Statistics used in the paper for a vector-valued tracking error."""
    values = np.asarray(error, dtype=float)[mask]
    norm = np.linalg.norm(values, axis=1)
    return {
        # sqrt(mean(||e_k||_2^2)), as defined in the manuscript.
        "rmse": float(np.sqrt(np.mean(norm**2))),
        "maximum": float(np.max(norm)),
        "final": float(norm[-1]),
    }


def _phase_masks(number_of_samples, dt, motion_duration):
    time = np.arange(number_of_samples) * dt
    return time, {
        "complete": np.ones(number_of_samples, dtype=bool),
        "active_motion": time < motion_duration,
        "terminal_hover": time >= motion_duration,
    }


def _input_solver_metrics(archive, n_uav):
    control = np.asarray(archive["sim_u"], dtype=float)
    forces = control[:, :3 * n_uav].reshape(-1, n_uav, 3)
    tensions = control[:, 3 * n_uav:4 * n_uav]
    result = {
        "maximum_thrust_vector_norm_N": float(
            np.max(np.linalg.norm(forces, axis=2))
        ),
        "minimum_cable_tension_N": float(np.min(tensions)),
        "maximum_cable_tension_N": float(np.max(tensions)),
    }
    if "solver_time" in archive:
        solver_time = np.asarray(archive["solver_time"], dtype=float)
        result["solver_time_ms"] = {
            "mean": float(1e3 * np.mean(solver_time)),
            "percentile_95": float(1e3 * np.percentile(solver_time, 95)),
            "maximum": float(1e3 * np.max(solver_time)),
        }
    if "solver_status" in archive:
        status = np.asarray(archive["solver_status"], dtype=int)
        unique, counts = np.unique(status, return_counts=True)
        result["solver_status_counts"] = {
            str(int(code)): int(count)
            for code, count in zip(unique, counts)
        }
        result["solver_status_zero_fraction"] = float(np.mean(status == 0))
    return result


def _payload_errors(state, ref_traj, number_of_samples):
    pos_ref = np.asarray(ref_traj["pos"], dtype=float)[:number_of_samples]
    euler_ref = np.rad2deg(
        np.asarray(ref_traj["euler"], dtype=float)[:number_of_samples]
    )
    rotation = R.from_quat(
        state[:number_of_samples, 3:7][:, [1, 2, 3, 0]]
    )
    euler = rotation.as_euler("xyz", degrees=True)
    attitude_error = (euler - euler_ref + 180.0) % 360.0 - 180.0
    return state[:number_of_samples, 0:3] - pos_ref, attitude_error


def calculate_case1_metrics(sys_config, real_traj, ref_traj):
    """Calculate every Case-I metric reported in the manuscript."""
    state = np.asarray(real_traj["sim_results"], dtype=float)
    references = [np.asarray(ref_traj[key]) for key in
                  ("pos", "euler", "pos_m", "vel_m")]
    n = min(len(state), *(len(item) for item in references))
    dt = _archive_scalar(real_traj, "dt", float(sys_config.dt))
    hover_duration = _archive_scalar(real_traj, "hover_duration", 0.0)
    motion_duration = _archive_scalar(
        real_traj, "motion_duration", n * dt - hover_duration
    )
    _, masks = _phase_masks(n, dt, motion_duration)
    position_error, attitude_error = _payload_errors(state, ref_traj, n)
    point_position_error = (
        state[:n, 31:33] - np.asarray(ref_traj["pos_m"])[:n, :2]
    )
    point_velocity_error = (
        state[:n, 33:35] - np.asarray(ref_traj["vel_m"])[:n, :2]
    )

    metrics = {
        "definition": "RMSE = sqrt(mean(||error_k||_2^2))",
        "dt_s": dt,
        "motion_duration_s": motion_duration,
        "hover_duration_s": hover_duration,
        "phases": {},
        "actuation_constraints_solver": _input_solver_metrics(
            real_traj, int(sys_config.n)
        ),
    }
    for phase, mask in masks.items():
        if not np.any(mask):
            continue
        metrics["phases"][phase] = {
            "payload_position_error_m": _norm_statistics(
                position_error, mask
            ),
            "payload_attitude_error_deg": _norm_statistics(
                attitude_error, mask
            ),
            "point_mass_position_error_m": _norm_statistics(
                point_position_error, mask
            ),
            "point_mass_velocity_error_mps": _norm_statistics(
                point_velocity_error, mask
            ),
        }
    return metrics


def _case2_modal_signals(state, n_uav, pendulum_lengths, n):
    n_modes = len(pendulum_lengths)
    common_states = 13 + 6 * n_uav
    velocity_start = common_states + 3 * n_modes
    modal_r = state[:n, common_states:velocity_start].reshape(n, n_modes, 3)
    modal_v = state[
        :n, velocity_start:velocity_start + 3 * n_modes
    ].reshape(n, n_modes, 3)
    horizontal = np.linalg.norm(modal_r[:, :, :2], axis=2)
    tilt = np.rad2deg(np.arctan2(horizontal, -modal_r[:, :, 2]))
    length_sq = np.sum(modal_r * modal_r, axis=2)
    radial_velocity = (
        np.sum(modal_r * modal_v, axis=2)
        / np.maximum(length_sq, 1e-12)
    )[:, :, None] * modal_r
    tangential_speed = np.linalg.norm(modal_v - radial_velocity, axis=2)
    rod_residual = (
        np.linalg.norm(modal_r, axis=2)
        - np.asarray(pendulum_lengths)[None, :]
    )
    return modal_r, tilt, tangential_speed, rod_residual


def calculate_case2_metrics(sys_config, real_traj, ref_traj,
                            baseline_traj=None):
    """Calculate Case-II tracking, slosh, feasibility, and timing metrics."""
    state = np.asarray(real_traj["sim_results"], dtype=float)
    n = min(len(state), len(ref_traj["pos"]), len(ref_traj["euler"]))
    dt = _archive_scalar(real_traj, "dt", float(sys_config.dt))
    hover_duration = _archive_scalar(real_traj, "hover_duration", 0.0)
    motion_duration = _archive_scalar(
        real_traj, "motion_duration", n * dt - hover_duration
    )
    _, masks = _phase_masks(n, dt, motion_duration)
    n_uav = int(sys_config.n)
    lengths = np.asarray([item["l"] for item in sys_config.pendulums])
    position_error, attitude_error = _payload_errors(state, ref_traj, n)
    _, tilt, speed, rod_residual = _case2_modal_signals(
        state, n_uav, lengths, n
    )

    metrics = {
        "definition": "RMSE = sqrt(mean(||error_k||_2^2))",
        "dt_s": dt,
        "motion_duration_s": motion_duration,
        "hover_duration_s": hover_duration,
        "maximum_modal_tilt_deg": float(np.max(tilt)),
        "maximum_absolute_rod_length_residual_m": float(
            np.max(np.abs(rod_residual))
        ),
        "phases": {},
        "actuation_constraints_solver": _input_solver_metrics(
            real_traj, n_uav
        ),
    }

    baseline_data = None
    if baseline_traj is not None:
        baseline_state = np.asarray(
            baseline_traj["sim_results"], dtype=float
        )
        if len(baseline_state) < n:
            raise ValueError("Case-II baseline is shorter than controlled data")
        baseline_position_error, baseline_attitude_error = _payload_errors(
            baseline_state, ref_traj, n
        )
        _, baseline_tilt, baseline_speed, baseline_rod = _case2_modal_signals(
            baseline_state, n_uav, lengths, n
        )
        baseline_data = (
            baseline_position_error, baseline_attitude_error,
            baseline_tilt, baseline_speed,
        )
        metrics["baseline_actuation_constraints_solver"] = \
            _input_solver_metrics(baseline_traj, n_uav)
        metrics["baseline_maximum_modal_tilt_deg"] = float(
            np.max(baseline_tilt)
        )
        metrics["baseline_maximum_absolute_rod_length_residual_m"] = float(
            np.max(np.abs(baseline_rod))
        )

    for phase, mask in masks.items():
        if not np.any(mask):
            continue
        phase_metrics = {
            "payload_position_error_m": _norm_statistics(
                position_error, mask
            ),
            "payload_attitude_error_deg": _norm_statistics(
                attitude_error, mask
            ),
            "liquid_modes": {},
        }
        for mode in range(len(lengths)):
            phase_metrics["liquid_modes"][f"mode_{mode + 1}"] = {
                "tilt_rms_deg": float(np.sqrt(np.mean(tilt[mask, mode]**2))),
                "tilt_maximum_deg": float(np.max(tilt[mask, mode])),
                "tilt_final_deg": float(tilt[mask, mode][-1]),
                "tangential_speed_rms_mps": float(
                    np.sqrt(np.mean(speed[mask, mode]**2))
                ),
                "tangential_speed_maximum_mps": float(
                    np.max(speed[mask, mode])
                ),
                "tangential_speed_final_mps": float(speed[mask, mode][-1]),
            }

        if baseline_data is not None:
            base_pos, base_att, base_tilt, base_speed = baseline_data
            phase_metrics["baseline_payload_position_error_m"] = \
                _norm_statistics(base_pos, mask)
            phase_metrics["baseline_payload_attitude_error_deg"] = \
                _norm_statistics(base_att, mask)
            phase_metrics["baseline_liquid_modes"] = {}
            phase_metrics["relative_change_percent"] = {
                "payload_position_rmse": float(100.0 * (
                    phase_metrics["payload_position_error_m"]["rmse"]
                    / max(phase_metrics[
                        "baseline_payload_position_error_m"
                    ]["rmse"], 1e-12)
                    - 1.0
                )),
                "payload_attitude_rmse": float(100.0 * (
                    phase_metrics["payload_attitude_error_deg"]["rmse"]
                    / max(phase_metrics[
                        "baseline_payload_attitude_error_deg"
                    ]["rmse"], 1e-12)
                    - 1.0
                )),
            }
            for mode in range(len(lengths)):
                name = f"mode_{mode + 1}"
                base_tilt_rms = float(np.sqrt(np.mean(
                    base_tilt[mask, mode]**2
                )))
                base_speed_rms = float(np.sqrt(np.mean(
                    base_speed[mask, mode]**2
                )))
                phase_metrics["baseline_liquid_modes"][name] = {
                    "tilt_rms_deg": base_tilt_rms,
                    "tilt_maximum_deg": float(np.max(base_tilt[mask, mode])),
                    "tilt_final_deg": float(base_tilt[mask, mode][-1]),
                    "tangential_speed_rms_mps": base_speed_rms,
                    "tangential_speed_maximum_mps": float(
                        np.max(base_speed[mask, mode])
                    ),
                    "tangential_speed_final_mps": float(
                        base_speed[mask, mode][-1]
                    ),
                }
                phase_metrics["relative_change_percent"][
                    f"{name}_tilt_rms"
                ] = float(100.0 * (
                    phase_metrics["liquid_modes"][name]["tilt_rms_deg"]
                    / max(base_tilt_rms, 1e-12) - 1.0
                ))
                phase_metrics["relative_change_percent"][
                    f"{name}_tangential_speed_rms"
                ] = float(100.0 * (
                    phase_metrics["liquid_modes"][name][
                        "tangential_speed_rms_mps"
                    ] / max(base_speed_rms, 1e-12) - 1.0
                ))
        metrics["phases"][phase] = phase_metrics
    return metrics


def save_metrics_json(metrics, filename):
    """Write reproducible paper metrics to a human-readable JSON file."""
    output = Path(filename)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, sort_keys=True)


def save_case2_latex_table(metrics, filename):
    """Write the Case-II active-motion/hover comparison as a LaTeX table."""
    phases = metrics.get("phases", {})
    if "active_motion" not in phases or "terminal_hover" not in phases:
        raise ValueError(
            "Case-II table requires both active motion and terminal hover"
        )

    def phase_values(phase_name, metric_name):
        phase = phases[phase_name]
        changes = phase["relative_change_percent"]
        if metric_name == "payload_position":
            return (
                1e3 * phase["payload_position_error_m"]["rmse"],
                1e3 * phase["baseline_payload_position_error_m"]["rmse"],
                changes["payload_position_rmse"],
            )
        if metric_name == "payload_attitude":
            return (
                phase["payload_attitude_error_deg"]["rmse"],
                phase["baseline_payload_attitude_error_deg"]["rmse"],
                changes["payload_attitude_rmse"],
            )

        mode_name, quantity = metric_name.rsplit("_", 1)
        value_key = (
            "tilt_rms_deg" if quantity == "tilt"
            else "tangential_speed_rms_mps"
        )
        change_key = (
            f"{mode_name}_tilt_rms" if quantity == "tilt"
            else f"{mode_name}_tangential_speed_rms"
        )
        return (
            phase["liquid_modes"][mode_name][value_key],
            phase["baseline_liquid_modes"][mode_name][value_key],
            changes[change_key],
        )

    rows = (
        ("Payload position RMSE [mm]", "payload_position", 3),
        ("Payload attitude RMSE [deg]", "payload_attitude", 3),
        ("Mode-1 tilt RMS [deg]", "mode_1_tilt", 3),
        ("Mode-2 tilt RMS [deg]", "mode_2_tilt", 3),
        ("Mode-1 tangential-speed RMS [m/s]", "mode_1_speed", 4),
        ("Mode-2 tangential-speed RMS [m/s]", "mode_2_speed", 4),
    )

    def number(value, digits):
        return f"{value:.{digits}f}"

    def percent(value):
        return f"${value:+.1f}\\%$"

    body = []
    for label, key, digits in rows:
        active = phase_values("active_motion", key)
        hover = phase_values("terminal_hover", key)
        body.append(
            f"{label} & {number(active[0], digits)} & "
            f"{number(active[1], digits)} & {percent(active[2])} & "
            f"{number(hover[0], digits)} & "
            f"{number(hover[1], digits)} & {percent(hover[2])} \\\\"
        )

    table = "\n".join((
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Case-II performance. Change is relative to the "
        r"tracking-only baseline; negative values indicate reduction.}",
        r"\label{tab:case2_performance}",
        r"\begin{tabular}{lcccccc}",
        r"\hline",
        r"& \multicolumn{3}{c}{Active motion ($0\leq t<30\,\mathrm{s}$)} "
        r"& \multicolumn{3}{c}{Terminal hover "
        r"($30\leq t\leq38\,\mathrm{s}$)} \\",
        r"\cline{2-4}\cline{5-7}",
        r"Metric & Aware & Baseline & Change & Aware & Baseline & Change \\",
        r"\hline",
        *body,
        r"\hline",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ))
    output = Path(filename)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(table, encoding="utf-8")



def visualize_results(sys_config, real_traj, ref_traj):
    # Convert lists to arrays for easier indexing

    sim_results = np.array(real_traj["sim_results"])
    # control_u was saved as a separate key in the npz, not a dictionary inside
    u_data = np.array(real_traj["sim_u"])
    pos     = np.array(sim_results[:, 0:  3])
    quat    = np.array(sim_results[:, 3:  7])
    vel     = np.array(sim_results[:, 7:  10])
    omega   = np.array(sim_results[:, 10: 13])
    qis     = np.array(sim_results[:, 13: 22])
    wis     = np.array(sim_results[:, 22: 31])
    pos_m   = np.array(sim_results[:, 31: 33])
    vel_m   = np.array(sim_results[:, 33: 35])
    F_i     = np.array(u_data[:, 0: 9])
    f_i     = np.array(u_data[:, 9:])

    path_drone = np.array(real_traj["path_drone"])
    path_pa    = np.array(real_traj["path_pa"])
    euler      = np.array(real_traj["euler"]) * 180 / np.pi
    theta      = np.array(real_traj["theta"])
    phi        = np.array(real_traj["phi"])
    dis_d2o    = np.array(real_traj["dis_d2o"])
    dis_a2o    = np.array(real_traj["dis_a2o"])

    # --- Visualization ---
    line_style = ['-', '--', '-.', ':', '.']
    color_style = ['r', 'g', 'b', 'm', 'c']

    # fig = plt.figure(figsize=(10, 8))
    # ax = fig.add_subplot(111, projection='3d')

    # ax.plot(path_drone[:, 0 * sys_config.n + 0], path_drone[:, 0 * sys_config.n + 1], path_drone[:, 0 * sys_config.n + 2], 'r', label='Drone 1')
    # ax.plot(path_drone[:, 1 * sys_config.n + 0], path_drone[:, 1 * sys_config.n + 1], path_drone[:, 1 * sys_config.n + 2], 'g', label='Drone 2')
    # ax.plot(path_drone[:, 2 * sys_config.n + 0], path_drone[:, 2 * sys_config.n + 1], path_drone[:, 2 * sys_config.n + 2], 'b', label='Drone 3')

    # ax.plot(path_pa[:,0 * sys_config.n + 0], path_pa[:,0 * sys_config.n + 1], path_pa[:,0 * sys_config.n + 2], 'r', label='Attach 1')
    # ax.plot(path_pa[:,1 * sys_config.n + 0], path_pa[:,1 * sys_config.n + 1], path_pa[:,1 * sys_config.n + 2], 'g', label='Attach 2')
    # ax.plot(path_pa[:,2 * sys_config.n + 0], path_pa[:,2 * sys_config.n + 1], path_pa[:,2 * sys_config.n + 2], 'b', label='Attach 3')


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
            # plot_load(ax, x, 'pos_m', lables)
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
        # if i == 2:
        #     acc_ref = acce_ref[:len_, :]
        #     plot_load(ax, acc_ref, 'acc_ref', lables, style_idx=1)

        ax.legend()

    fig = plt.figure(figsize=(20, 14))
    lables = ['x', 'y', 'z']
    # norm_dis = np.linalg.norm(qis.reshape(-1, sys_config.n, 3)*sys_config.l_i[i], axis=2)
    for i in range(3):
        ax = fig.add_subplot(3, 5, i*5+1)
        ax.plot(theta[:, i]*sys_config.l_i[i], label=f'theta_{i}', linestyle=line_style[0])
        ax.plot(phi[:, i]*sys_config.l_i[i], label=f'phi_{i}', linestyle=line_style[1])
        ax.legend()

        ax = fig.add_subplot(3, 5, i*5+2)
        ax.plot(qis[:, i * sys_config.n + 0], label=f'qi_{i}x', linestyle=line_style[0])
        ax.plot(qis[:, i * sys_config.n + 1], label=f'qi_{i}y', linestyle=line_style[1])
        ax.plot(qis[:, i * sys_config.n + 2], label=f'qi_{i}z', linestyle=line_style[2])
        ax.legend()
        ax = fig.add_subplot(3, 5, i*5+3)
        ax.plot(wis[:, i * sys_config.n + 0], label=f'wi_{i}x', linestyle=line_style[0])
        ax.plot(wis[:, i * sys_config.n + 1], label=f'wi_{i}y', linestyle=line_style[1])
        ax.plot(wis[:, i * sys_config.n + 2], label=f'wi_{i}z', linestyle=line_style[2])
        ax.legend()

        ax = fig.add_subplot(3, 5, i*5+4)
        ax.plot(path_pa[:, i * sys_config.n + 0], label=f'Attch_{i}x', linestyle=line_style[0])
        ax.plot(path_pa[:, i * sys_config.n + 1], label=f'Attch_{i}y', linestyle=line_style[1])
        ax.plot(path_pa[:, i * sys_config.n + 2], label=f'Attch_{i}z', linestyle=line_style[2])
        ax.legend()
        ax = fig.add_subplot(3, 5, i*5+5)
        ax.plot(path_drone[:, i * sys_config.n + 0], label=f'Drone_{i}x', linestyle=line_style[0])
        ax.plot(path_drone[:, i * sys_config.n + 1], label=f'Drone_{i}y', linestyle=line_style[1])
        ax.plot(path_drone[:, i * sys_config.n + 2], label=f'Drone_{i}z', linestyle=line_style[2])
        ax.legend()

    fig = plt.figure(figsize=(16, 9))
    lables = ['x', 'y', 'z']
    t = np.linspace(0, F_i.shape[0]*sys_config.dt, F_i.shape[0])

    qi = qis.reshape(-1, sys_config.n, 3)
    Fl = np.einsum('nm,nmj->nj', f_i, qi)

    qi_norm = np.abs(qi)
    F_total = np.einsum('nm,nmj->nj', f_i, qi_norm)

    # diff = Fl - F_total
    # norm_dis = np.linalg.norm(qis.reshape(-1, sys_config.n, 3)*sys_config.l_i[i], axis=2)
    for i in range(3):
        ax = fig.add_subplot(3, 3, i*3+1)
        ax.plot(t, F_i[:, i*3], label=f'F_{i}x', linestyle=line_style[0])
        ax.plot(t, F_i[:, i*3 + 1], label=f'F_{i}y', linestyle=line_style[1])
        ax.plot(t, F_i[:, i*3 + 2], label=f'F_{i}z', linestyle=line_style[2])
        ax.set_xlabel(x_lable)
        ax.legend()

        ax = fig.add_subplot(3, 3, i*3+2)
        ax.plot(t, f_i[:, i], label=f'f_{i}x', linestyle=line_style[0])
        ax.set_xlabel(x_lable)
        ax.legend()

        ax = fig.add_subplot(3, 3, i*3+3)
        ax.plot(t, Fl[:, i], label=f'F_{lables[i]}', linestyle=line_style[0])
        ax.plot(t, F_total[:, i], label=f'F_total_{lables[i]}', linestyle=line_style[1])
        ax.set_xlabel(x_lable)
        ax.legend()


# please have a look at def visualize_results(sys_config, real_traj, ref_traj) for the date structre. Then please define a function to plot the state of the load and the inner marble,
# please costimized the font of lables and trick parameters, legend and line width

# figure 1: load real postion [x,y,z] in solid lines and ref position with dashed lines
# figure 2: load real euler angle [roll, pitch, yaw] in solid lines and ref with dashed lines
# figure 3: load real velocity [vx, vy, vz] in solid lines and ref with dashed lines
# figure 4: load real angular velocity [wx, wy, wz] in solid lines and ref with dashed lines

# figure 5: load XY plane trajectory in solid line, and marble XY position in world frame in dashed line
# figure 6: marble XY trajectory in load body frame in solid line and ref with dashed line
# figure 7: marble velocity [vx, vy] in load body frame in solid lines and ref with dashed lines
# figure 8: load real euler angle [roll, pitch, yaw] in solid lines  and load real acceleration [ax, ay, az] in solid lines

# def plot_states(sim_results):
#     pos     = np.array(sim_results[:, 0:  3])
#     quat    = np.array(sim_results[:, 3:  7])
#     vel     = np.array(sim_results[:, 7:  10])
#     omega   = np.array(sim_results[:, 10: 13])
#     qis     = np.array(sim_results[:, 13: 22])
#     wis     = np.array(sim_results[:, 22: 31])
#     pos_m   = np.array(sim_results[:, 31: 33])
#     vel_m   = np.array(sim_results[:, 33: 35])


def plot_states(sys_config, real_traj, ref_traj, *, label_fontsize=14,
                tick_fontsize=12, legend_fontsize=11, line_width=2.0,
                figure_size=(8, 5), save_dir="data/states_marble",
                dpi=300, show=True):
    """Create nine figures for the load, inner-marble and control states.

    The state layout matches :func:`visualize_results`. Real acceleration is
    calculated by differentiating the recorded load velocity because it is not
    part of the saved state vector. Figures are saved in ``save_dir`` as PNG
    files; pass ``save_dir=None`` to disable saving.
    """
    state = np.asarray(real_traj["sim_results"])
    if state.ndim != 2 or state.shape[1] < 35:
        raise ValueError("real_traj['sim_results'] must have shape (N, >=35)")

    pos, quat = state[:, 0:3], state[:, 3:7]
    vel, omega = state[:, 7:10], state[:, 10:13]
    pos_m, vel_m = state[:, 31:33], state[:, 33:35]

    pos_ref = np.asarray(ref_traj["pos"])
    euler_ref = np.rad2deg(np.asarray(ref_traj["euler"]))
    vel_ref = np.asarray(ref_traj["vel"])
    omega_ref = np.asarray(ref_traj["omega"])
    pos_m_ref = np.asarray(ref_traj["pos_m"])
    vel_m_ref = np.asarray(ref_traj["vel_m"])

    references = (pos_ref, euler_ref, vel_ref, omega_ref,
                  pos_m_ref, vel_m_ref)
    n = min([len(state)] + [len(values) for values in references])
    if n < 2:
        raise ValueError("At least two real and reference samples are required")

    dt = float(sys_config.dt)
    time = np.arange(n) * dt
    pos, quat, vel, omega = pos[:n], quat[:n], vel[:n], omega[:n]
    pos_m, vel_m = pos_m[:n], vel_m[:n]
    pos_ref, euler_ref = pos_ref[:n], euler_ref[:n]
    vel_ref, omega_ref = vel_ref[:n], omega_ref[:n]
    pos_m_ref, vel_m_ref = pos_m_ref[:n], vel_m_ref[:n]

    euler = []
    for quat_ in quat:
        euler.append(quaternion_to_euler(quat_))
    # euler = R.from_quat(quat).as_euler("xyz", degrees=True)

    euler = np.array(euler)
    marble_body_3d = np.column_stack((pos_m, np.zeros(n)))
    marble_world = pos + R.from_quat(quat).apply(marble_body_3d)
    edge_order = 2 if n > 2 else 1
    acceleration = np.gradient(vel, dt, axis=0, edge_order=edge_order)

    colors = ("tab:red", "tab:green", "tab:blue")
    figures = []

    def new_axes():
        fig, ax = plt.subplots(figsize=figure_size, constrained_layout=True)
        figures.append(fig)
        return ax

    def finish(ax, xlabel, ylabel, legend=True):
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
        ax.tick_params(axis="both", which="both", labelsize=tick_fontsize)
        ax.grid(True, alpha=0.3)
        if legend:
            ax.legend(fontsize=legend_fontsize)

    def real_and_ref(ax, real, reference, names):
        for i, name in enumerate(names):
            ax.plot(time, real[:, i], color=colors[i], linewidth=line_width,
                    linestyle="-", label=f"{name} real")
            ax.plot(time, reference[:, i], color=colors[i],
                    linewidth=line_width, linestyle="--", label=f"{name} ref")

    # Figure 1: load position.
    ax = new_axes()
    real_and_ref(ax, pos, pos_ref, ("x", "y", "z"))
    finish(ax, "Time [s]", "Container position [m]")

    # Figure 2: load Euler angles.
    ax = new_axes()
    real_and_ref(ax, euler, euler_ref, ("roll", "pitch", "yaw"))
    finish(ax, "Time [s]", "Container Euler angle [deg]")

    # Figure 3: load velocity.
    ax = new_axes()
    real_and_ref(ax, vel, vel_ref, (r"$v_x$", r"$v_y$", r"$v_z$"))
    finish(ax, "Time [s]", "Container velocity [m/s]")

    # Figure 4: load angular velocity.
    ax = new_axes()
    real_and_ref(ax, omega, omega_ref, ("omega_x", "omega_y", "omega_z"))
    finish(ax, "Time [s]", "Container angular velocity [rad/s]")

    # Figure 5: load and marble trajectories in the world XY plane.
    ax = new_axes()
    ax.plot(pos[:, 0], pos[:, 1], color="tab:blue", linewidth=line_width,
            label="load real")
    ax.plot(marble_world[:, 0], marble_world[:, 1], color="tab:orange",
            linewidth=line_width, linestyle="--", label="marble world")
    finish(ax, "World x [m]", "World y [m]")
    ax.set_aspect("equal", adjustable="datalim")

    # Figure 6: marble XY trajectory in the load body frame.
    ax = new_axes()
    ax.plot(pos_m[:, 0], pos_m[:, 1], color="tab:blue",
            linewidth=line_width, label="marble real")
    ax.plot(pos_m_ref[:, 0], pos_m_ref[:, 1], color="tab:orange",
            linewidth=line_width, linestyle="--", label="marble ref")
    finish(ax, "Body x [m]", "Body y [m]")
    ax.set_aspect("equal", adjustable="datalim")

    # Figure 7: marble velocity in the load body frame.
    ax = new_axes()
    real_and_ref(ax, vel_m, vel_m_ref, ("v_mx", "v_my"))
    finish(ax, "Time [s]", "Marble body-frame velocity [m/s]")

    # Figure 8: real Euler angles and differentiated real acceleration.
    angle_ax = new_axes()
    acceleration_ax = angle_ax.twinx()
    for i, name in enumerate(("roll", "pitch", "yaw")):
        angle_ax.plot(time, euler[:, i], color=colors[i],
                      linewidth=line_width, label=name)
    for i, name in enumerate(("a_x", "a_y", "a_z")):
        acceleration_ax.plot(time, acceleration[:, i], color=colors[i],
                             linewidth=line_width, linestyle="--", label=name)
    finish(angle_ax, "Time [s]", "Container Euler angle [deg]", legend=False)
    acceleration_ax.set_ylabel("Container acceleration [m/s^2]",
                               fontsize=label_fontsize)
    acceleration_ax.tick_params(axis="y", which="both",
                                labelsize=tick_fontsize)
    lines = angle_ax.get_lines() + acceleration_ax.get_lines()
    angle_ax.legend(lines, [line.get_label() for line in lines],
                    fontsize=legend_fontsize)

    # Figure 9: vector force F_i and scalar force f_i for each UAV/cable.
    control = np.asarray(real_traj["sim_u"])
    number_of_uavs = int(sys_config.n)
    required_controls = 4 * number_of_uavs
    if control.ndim != 2 or control.shape[1] < required_controls:
        raise ValueError(
            "real_traj['sim_u'] must have at least 4 * sys_config.n columns"
        )
    control_time = np.arange(len(control)) * dt
    vector_forces = control[:, :3 * number_of_uavs]
    scalar_forces = control[:, 3 * number_of_uavs:4 * number_of_uavs]
    force_fig, force_axes = plt.subplots(
        number_of_uavs, 1,
        figsize=(figure_size[0], figure_size[1] * number_of_uavs),
        sharex=True,
        constrained_layout=True,
        squeeze=False,
    )
    figures.append(force_fig)
    for i, force_ax in enumerate(force_axes[:, 0]):
        for component, component_name in enumerate(("x", "y", "z")):
            force_ax.plot(
                control_time, vector_forces[:, 3 * i + component],
                color=colors[component], linewidth=line_width,
                linestyle="-", label=f"F_{i + 1}{component_name}",
            )
        force_ax.plot(
            control_time, scalar_forces[:, i], color="tab:purple",
            linewidth=line_width, linestyle="--", label=f"f_{i + 1}",
        )
        force_ax.set_ylabel("Force [N]", fontsize=label_fontsize)
        force_ax.tick_params(axis="both", which="both",
                             labelsize=tick_fontsize)
        force_ax.grid(True, alpha=0.3)
        force_ax.legend(fontsize=legend_fontsize)
    force_axes[-1, 0].set_xlabel("Time [s]", fontsize=label_fontsize)

    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        filenames = (
            "figure_01_load_position.png",
            "figure_02_load_euler_angles.png",
            "figure_03_load_velocity.png",
            "figure_04_load_angular_velocity.png",
            "figure_05_load_marble_world_xy.png",
            "figure_06_marble_body_xy.png",
            "figure_07_marble_body_velocity.png",
            "figure_08_load_euler_acceleration.png",
            "figure_09_control_forces.png",
        )
        for figure, filename in zip(figures, filenames):
            figure.savefig(output_dir / filename, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    return figures


def plot_case1_paper(sys_config, real_traj, ref_traj, *, style=RAL_STYLE,
                     output_dir="paper_revision/figures", show=False,
                     input_zoom_start=1.0,
                     thrust_ylim=(12.0, 15.0),
                     tension_ylim=(3.0, 4.5),
                     show_startup_panels=True, animate=False):
    """Create compact RAL figures for point-mass reference tracking.

    The main figure reports tracking performance; the second figure reports
    actuator use and cable tensions.  The main input panels use adjustable
    limits to resolve the response after ``input_zoom_start``; optional lower
    panels retain the complete startup transient without covering the main
    curves.  General formatting is controlled by ``style`` (see
    :class:`paper_plot_style.PaperPlotStyle`).
    Set ``animate=True`` to animate every panel and add a drone path/velocity
    figure. Static exports are saved first; returned ``animations`` can be saved
    with ``animation.save(path, fps=20)`` or displayed with ``show=True``.
    """
    state = np.asarray(real_traj["sim_results"], dtype=float)
    control = np.asarray(real_traj["sim_u"], dtype=float)
    if state.ndim != 2 or state.shape[1] < 35:
        raise ValueError("Case-1 state data must have shape (N, >=35)")

    reference_arrays = {
        key: np.asarray(ref_traj[key], dtype=float)
        for key in ("pos", "euler", "pos_m", "vel_m")
    }
    n = min(len(state), *(len(value) for value in reference_arrays.values()))
    if n < 2:
        raise ValueError("At least two state and reference samples are required")
    dt = _archive_scalar(real_traj, "dt", float(sys_config.dt))
    time = np.arange(n) * dt

    pos = state[:n, 0:3]
    quat_wxyz = state[:n, 3:7]
    marble_pos = state[:n, 31:33]
    marble_vel = state[:n, 33:35]
    pos_ref = reference_arrays["pos"][:n]
    euler_ref = np.rad2deg(reference_arrays["euler"][:n])
    marble_pos_ref = reference_arrays["pos_m"][:n, :2]
    marble_vel_ref = reference_arrays["vel_m"][:n, :2]

    # scipy uses [x,y,z,w], whereas the saved controller state uses [w,x,y,z].
    rotation = R.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
    euler = rotation.as_euler("xyz", degrees=True)
    euler_error = (euler - euler_ref + 180.0) % 360.0 - 180.0
    position_error = pos - pos_ref

    handle_len = 0.8
    leg_space = 0.2
    u_margin = 2
    fig, axes = plt.subplots(
        2, 2, figsize=(style.double_column_size[0],
                       style.double_column_size[1]), constrained_layout=True
    )
    axes = axes.ravel()
    components = (("x", style.colors[0]), ("y", style.colors[1]),
                  ("z", style.colors[2]))
    for index, (name, color) in enumerate(components):
        axes[0].plot(time, position_error[:, index], color=color,
                     linewidth=style.line_width,
                     linestyle=style.line_styles[0],
                     label=fr"$p_{{c,{name}}}$")
        axes[1].plot(time, euler_error[:, index], color=color,
                     linewidth=style.line_width,
                     linestyle=style.line_styles[0],
                     label=(r"$\phi_c$", r"$\theta_c$", r"$\psi_c$")[index])
    style.format_axis(axes[0], ylabel="C. pos. error [m]",
                      legend=True, legend_kwargs={"ncol": 3},
                      legend_handlelength=handle_len,
                      legend_handletextpad=leg_space,)
    style.format_axis(axes[1], ylabel="C. atti. [deg]",
                      legend=True, legend_kwargs={"ncol": 3},
                      legend_handlelength=handle_len,
                      legend_handletextpad=leg_space,)
    style.set_data_ylim(axes[0], position_error, minimum_margin=1e-3, u_margin=u_margin)
    style.set_data_ylim(axes[1], euler_error, minimum_margin=0.1, u_margin=u_margin)

    for index, (name, color) in enumerate((("x", style.colors[0]),
                                           ("y", style.colors[1]))):

        axes[2].plot(time, marble_pos[:, index], color=color,
                     linewidth=style.line_width+0.5,
                     linestyle=style.line_styles[0],
                     label=fr"$r_{{{name}}}$")
        axes[2].plot(time, marble_pos_ref[:, index], color=style.colors[index + 3],
                             linewidth=style.reference_width, linestyle="--",
                             label=fr"$r_{{{name},r}}$")

    style.format_axis(axes[2], xlabel="Time [s]",
                      ylabel="P-mass. pos. [m]", legend=True,
                      legend_ncol=1, legend_loc="upper right",
                      legend_handlelength=handle_len,
                      legend_handletextpad=leg_space,
                      legend_kwargs={
                                "bbox_to_anchor": (1.02, 0.93),
                                "borderaxespad": 0.0,
                                                },)
    style.set_data_ylim(
        axes[2], np.column_stack((marble_pos, marble_pos_ref)),
        minimum_margin=0.01, u_margin=u_margin
    )

    axes[3].plot(marble_pos[:, 0], marble_pos[:, 1],
                 color=style.colors[0], linewidth=style.line_width+0.5,
                 label="real")
    axes[3].plot(marble_pos_ref[:, 0], marble_pos_ref[:, 1],
                 color=style.colors[1], linewidth=1,
                 linestyle="-", label="reference")
    axes[3].scatter(marble_pos[0, 0], marble_pos[0, 1], s=30,
                    color=style.colors[2], marker="o", label="initial")
    style.format_axis(axes[3], xlabel=r"$r_{x}$ [m]",
                      ylabel=r"$r_{y}$ [m]",
                      legend=True, legend_ncol=1,
                      legend_handlelength=handle_len,
                      legend_loc="center", legend_kwargs={
                                                      "bbox_to_anchor": (0.5, 0.3),
                                                      "borderaxespad": 0.0,
                                                                      },)
    style.set_data_ylim(
        axes[3], np.column_stack((marble_pos[:, 1], marble_pos_ref[:, 1])),
        minimum_margin=0.01, u_margin=1,
    )
    axes[3].set_aspect("equal", adjustable="datalim")
    style.label_panels(axes)

    # A separate two-panel input figure keeps the principal result readable.
    n_uav = int(sys_config.n)
    required = 4 * n_uav
    if control.ndim != 2 or control.shape[1] < required:
        raise ValueError("Case-1 input data need at least 4*n columns")
    input_time = np.arange(len(control)) * dt
    forces = control[:, :3 * n_uav].reshape(-1, n_uav, 3)
    thrust_norms = np.linalg.norm(forces, axis=2)
    tensions = control[:, 3 * n_uav:4 * n_uav]
    use_startup_panels = show_startup_panels and input_zoom_start > 0.0
    if use_startup_panels:
        fig_u, input_axes = plt.subplots(
            2, 2, figsize=(style.double_column_size[0], 0.72 *
                           style.double_column_size[1]),
            gridspec_kw={"width_ratios": (1.0, 3.0)},
            constrained_layout=True,
        )
        startup_axes = input_axes[:, 0]
        axes_u = input_axes[:, 1]
    else:
        fig_u, axes_u = plt.subplots(
            1, 2, figsize=(style.double_column_size[0], 0.5 *
                           style.double_column_size[1]),
            constrained_layout=True,
        )
        startup_axes = None
    main_mask = input_time >= input_zoom_start if use_startup_panels \
        else np.ones_like(input_time, dtype=bool)
    startup_mask = input_time <= input_zoom_start
    signal_specs = (
        (thrust_norms, "Thrust [N]",
         tuple(fr"$\|F_{i + 1}\|$" for i in range(n_uav)), thrust_ylim),
        (tensions, "Tension [N]",
         tuple(fr"$f_{i + 1}$" for i in range(n_uav)), tension_ylim),
    )
    for row, (values, ylabel, labels, main_ylim) in enumerate(signal_specs):
        main_ax = axes_u[row]
        for index, label in enumerate(labels):
            color = style.colors[index]
            if use_startup_panels:
                startup_axes[row].plot(
                    input_time[startup_mask], values[startup_mask, index],
                    color=color, linewidth=0.8 * style.line_width,
                )
            main_ax.plot(
                input_time[main_mask], values[main_mask, index],
                color=color, linewidth=style.line_width, label=label,
            )
        if use_startup_panels:
            startup_axes[row].set_xlim(0.0, input_zoom_start)
            style.set_data_ylim(startup_axes[row], values[startup_mask], u_margin=u_margin)
            style.format_axis(startup_axes[row], ylabel=ylabel)
            main_ax.set_xlim(input_zoom_start, input_time[-1])
        style.format_axis(
            main_ax, ylabel=None if use_startup_panels else ylabel,
            legend=True, legend_ncol=n_uav,
            legend_handlelength=handle_len,
        )
        if main_ylim is not None:
            main_ax.set_ylim(*main_ylim)
        if row == len(signal_specs) - 1:
            if use_startup_panels:
                startup_axes[row].set_xlabel(
                    "Time [s]", fontsize=style.label_size
                )
            main_ax.set_xlabel("Time [s]", fontsize=style.label_size)
    if use_startup_panels:
        startup_axes[0].set_title(
            fr"Startup ($0\leq t\leq {input_zoom_start:g}$ s)",
            fontsize=style.title_size,
        )
        axes_u[0].set_title(
            fr"Post-startup ($t\geq {input_zoom_start:g}$ s)",
            fontsize=style.title_size,
        )
        style.label_panels(startup_axes)
    else:
        style.label_panels(axes_u)

    paper_metrics = calculate_case1_metrics(sys_config, real_traj, ref_traj)
    if output_dir is not None:
        output_dir = Path(output_dir)
        style.save(fig, output_dir / "case1_tracking")
        style.save(fig_u, output_dir / "case1_inputs")
        save_metrics_json(paper_metrics, output_dir / "case1_metrics.json")
    animations, drones = ({}, None)
    if animate:
        animations, drones = _animate_paper_figures(
            {"tracking": fig, "inputs": fig_u}, sys_config, real_traj, style,
            xy_axes=(axes[3],),
        )
    if show:
        plt.show()
    return {"tracking": fig, "inputs": fig_u,
            "animations": animations, "drones": drones,
            "position_error": position_error,
            "attitude_error_deg": euler_error,
            "marble_position_error": marble_pos - marble_pos_ref,
            "marble_velocity_error": marble_vel - marble_vel_ref,
            "paper_metrics": paper_metrics}


def plot_case2_paper(sys_config, real_traj, ref_traj, *, baseline_traj=None,
                     style=RAL_STYLE, output_dir="paper_revision/figures",
                     show=False, input_zoom_start=2.0,
                     show_startup_panels=True, animate=False):
    """Create compact RAL figures from the closed-loop liquid simulation.

    The saved liquid-state layout is ``[payload/cables, r_1,...,r_M,
    v_1,...,v_M]``.  An optional simulation archive from an uncontrolled or
    internal-state-unaware controller can be supplied as ``baseline_traj``.
    Set ``animate=True`` to animate all figures, including baseline comparisons,
    and add a drone path/velocity figure. Returned ``animations`` support
    ``save(path, fps=20)``; static exports are saved before animation starts.
    With ``baseline_traj``, animated Figure 3 overlays both controllers;
    ``inputs_constraints`` and ``inputs_constraints_comparison`` share it.
    """
    state = np.asarray(real_traj["sim_results"], dtype=float)
    control = np.asarray(real_traj["sim_u"], dtype=float)
    n_uav = int(sys_config.n)
    pendulums = list(sys_config.pendulums)
    n_modes = len(pendulums)
    if n_modes != 2:
        raise ValueError("The compact Case-2 figure requires exactly two modes")
    common_states = 13 + 6 * n_uav
    required_states = common_states + 6 * n_modes
    if state.ndim != 2 or state.shape[1] < required_states:
        raise ValueError(
            f"Case-2 state data must have shape (N, >= {required_states})"
        )

    pos_ref = np.asarray(ref_traj["pos"], dtype=float)
    euler_ref = np.rad2deg(np.asarray(ref_traj["euler"], dtype=float))
    n = min(len(state), len(pos_ref), len(euler_ref))
    if n < 2:
        raise ValueError("At least two state and reference samples are required")
    dt = float(np.asarray(real_traj["dt"]).item()) if "dt" in real_traj \
        else float(sys_config.dt)
    time = np.arange(n) * dt

    pos = state[:n, 0:3]
    rotation = R.from_quat(state[:n, 3:7][:, [1, 2, 3, 0]])
    euler = rotation.as_euler("xyz", degrees=True)
    position_error = pos - pos_ref[:n]
    attitude_error = (euler - euler_ref[:n] + 180.0) % 360.0 - 180.0
    r_start = common_states
    v_start = r_start + 3 * n_modes
    modal_r = state[:n, r_start:v_start].reshape(n, n_modes, 3)
    modal_v = state[:n, v_start:v_start + 3 * n_modes].reshape(n, n_modes, 3)

    def modal_metrics(r_values, v_values):
        horizontal = np.linalg.norm(r_values[:, :, :2], axis=2)
        tilt = np.rad2deg(np.arctan2(horizontal, -r_values[:, :, 2]))
        length_sq = np.sum(r_values * r_values, axis=2)
        radial_v = (
            np.sum(r_values * v_values, axis=2)
            / np.maximum(length_sq, 1e-12)
        )[:, :, None] * r_values
        tangent_speed = np.linalg.norm(v_values - radial_v, axis=2)
        lengths = np.asarray([p["l"] for p in pendulums])
        length_error = np.linalg.norm(r_values, axis=2) - lengths[None, :]
        return tilt, tangent_speed, length_error

    tilt, tangent_speed, length_error = modal_metrics(modal_r, modal_v)
    horizontal_position = np.linalg.norm(modal_r[:, :, :2], axis=2)
    baseline_tilt = baseline_speed = baseline_horizontal_position = None
    baseline_length_error = None
    baseline_position_error = baseline_attitude_error = None
    comparison = None
    if baseline_traj is not None:
        if "slosh_suppression_enabled" in real_traj:
            if not bool(np.asarray(
                    real_traj["slosh_suppression_enabled"]).item()):
                raise ValueError("real_traj is labeled as the Case-2 baseline")
        if "slosh_suppression_enabled" in baseline_traj:
            if bool(np.asarray(
                    baseline_traj["slosh_suppression_enabled"]).item()):
                raise ValueError(
                    "baseline_traj has slosh suppression enabled"
                )
        baseline_state = np.asarray(baseline_traj["sim_results"], dtype=float)
        if baseline_state.ndim != 2 or baseline_state.shape[1] < required_states:
            raise ValueError("The Case-2 baseline has an incompatible layout")
        if len(baseline_state) < n:
            raise ValueError("The Case-2 baseline is shorter than the result")
        baseline_position_error = baseline_state[:n, 0:3] - pos_ref[:n]
        baseline_rotation = R.from_quat(
            baseline_state[:n, 3:7][:, [1, 2, 3, 0]]
        )
        baseline_euler = baseline_rotation.as_euler("xyz", degrees=True)
        baseline_attitude_error = (
            baseline_euler - euler_ref[:n] + 180.0
        ) % 360.0 - 180.0
        baseline_r = baseline_state[:n, r_start:v_start].reshape(n, n_modes, 3)
        baseline_v = baseline_state[
            :n, v_start:v_start + 3 * n_modes
        ].reshape(n, n_modes, 3)
        baseline_tilt, baseline_speed, baseline_length_error = modal_metrics(
            baseline_r, baseline_v
        )
        baseline_horizontal_position = np.linalg.norm(
            baseline_r[:, :, :2], axis=2
        )
        eps = 1e-12
        tilt_rms = np.sqrt(np.mean(tilt**2, axis=0))
        baseline_tilt_rms = np.sqrt(np.mean(baseline_tilt**2, axis=0))
        speed_rms = np.sqrt(np.mean(tangent_speed**2, axis=0))
        baseline_speed_rms = np.sqrt(np.mean(baseline_speed**2, axis=0))
        comparison = {
            "position_rmse": np.sqrt(np.mean(position_error**2)),
            "baseline_position_rmse": np.sqrt(
                np.mean(baseline_position_error**2)
            ),
            "attitude_rmse_deg": np.sqrt(np.mean(attitude_error**2)),
            "baseline_attitude_rmse_deg": np.sqrt(
                np.mean(baseline_attitude_error**2)
            ),
            "tilt_rms_deg": tilt_rms,
            "baseline_tilt_rms_deg": baseline_tilt_rms,
            "tilt_rms_reduction_percent": 100.0 * (
                1.0 - tilt_rms / np.maximum(baseline_tilt_rms, eps)
            ),
            "tangential_speed_rms": speed_rms,
            "baseline_tangential_speed_rms": baseline_speed_rms,
            "speed_rms_reduction_percent": 100.0 * (
                1.0 - speed_rms / np.maximum(baseline_speed_rms, eps)
            ),
        }
    handle_len = 0.8
    leg_space = 0.2
    u_margin = 3
    # Figure 1: payload tracking and payload-frame modal displacement.
    fig_tracking, axes = plt.subplots(
        2, 2, figsize=style.double_column_size, constrained_layout=True
    )
    axes = axes.ravel()
    controlled_color = style.colors[0]
    baseline_color = style.colors[1]
    axes[0].plot(time, np.linalg.norm(position_error, axis=1),
                 color=controlled_color, linestyle="-",
                 linewidth=style.line_width, label="slosh-aware")
    axes[1].plot(time, np.linalg.norm(attitude_error, axis=1),
                 color=controlled_color, linestyle="-",
                 linewidth=style.line_width, label="slosh-aware")
    position_norm_visible = [np.linalg.norm(position_error, axis=1)]
    attitude_norm_visible = [np.linalg.norm(attitude_error, axis=1)]
    if baseline_position_error is not None:
        baseline_position_norm = np.linalg.norm(
            baseline_position_error, axis=1
        )
        baseline_attitude_norm = np.linalg.norm(
            baseline_attitude_error, axis=1
        )
        axes[0].plot(time, baseline_position_norm,
                     color=baseline_color, linestyle="--",
                     linewidth=style.reference_width,
                     label="baseline")
        axes[1].plot(time, baseline_attitude_norm,
                     color=baseline_color, linestyle="--",
                     linewidth=style.reference_width,
                     label="baseline")
        position_norm_visible.append(baseline_position_norm)
        attitude_norm_visible.append(baseline_attitude_norm)
    style.format_axis(axes[0], ylabel="C. pos. error [m]",
                      legend=True, legend_handlelength=handle_len,
                    legend_handletextpad=leg_space,)
                    #   legend_ncol=1, legend_loc="upper right",
                    #                         legend_handlelength=handle_len,
                    #                         legend_handletextpad=leg_space,)
                                            # legend_kwargs={
                                            #           "bbox_to_anchor": (1.02, 0.95),
                                            #           "borderaxespad": 0.0,
                                            #                           },)
    style.format_axis(axes[1], ylabel="C. atti. [deg]",
                      legend=True, legend_handlelength=handle_len,
                    legend_handletextpad=leg_space,)
    style.set_data_ylim(
        axes[0], np.concatenate(position_norm_visible),
        minimum_margin=1e-3, u_margin=u_margin,
    )
    style.set_data_ylim(
        axes[1], np.concatenate(attitude_norm_visible),
        minimum_margin=0.05, u_margin=u_margin,
    )

    for mode in range(n_modes):
        modal_ax = axes[2 + mode]
        modal_visible = [horizontal_position[:, mode]]
        modal_ax.plot(time, horizontal_position[:, mode],
                      color=controlled_color, linestyle="-",
                      linewidth=style.line_width, label="slosh-aware")
        if baseline_horizontal_position is not None:
            modal_ax.plot(time, baseline_horizontal_position[:, mode],
                          color=baseline_color, linestyle="--",
                          linewidth=style.reference_width,
                          label="baseline")
            modal_visible.append(baseline_horizontal_position[:, mode])
        style.format_axis(
            modal_ax, xlabel="Time [s]",
            ylabel=fr"L-M{mode + 1} $\|r_{{xy}}\|$ [m]",
            legend=True,
        )
        style.set_data_ylim(
            modal_ax, np.concatenate(modal_visible),
            minimum_margin=1e-3, u_margin=u_margin,
        )
    style.label_panels(axes)

    # Figure 2: one tilt and one speed panel per mode.  Each panel contains
    # only the controlled response and its baseline for direct comparison.
    fig_slosh, slosh_axes = plt.subplots(
        2, 2, figsize=style.double_column_size, constrained_layout=True,
        sharex=True,
    )
    slosh_axes = slosh_axes.ravel()
    for mode in range(n_modes):
        tilt_ax = slosh_axes[2 * mode]
        speed_ax = slosh_axes[2 * mode + 1]
        mode_control_color = style.colors[0]
        mode_baseline_color = style.colors[1]
        tilt_visible = [tilt[:, mode]]
        speed_visible = [tangent_speed[:, mode]]
        tilt_ax.plot(time, tilt[:, mode], color=mode_control_color,
                     linestyle="-", linewidth=style.line_width,
                     label="slosh-aware")
        speed_ax.plot(time, tangent_speed[:, mode],
                      color=mode_control_color, linestyle="-",
                      linewidth=style.line_width, label="slosh-aware")
        if baseline_tilt is not None:
            tilt_ax.plot(time, baseline_tilt[:, mode],
                         color=mode_baseline_color, linestyle="--",
                         linewidth=style.reference_width,
                         label="baseline")
            speed_ax.plot(time, baseline_speed[:, mode],
                          color=mode_baseline_color, linestyle="--",
                          linewidth=style.reference_width,
                          label="baseline")
            tilt_visible.append(baseline_tilt[:, mode])
            speed_visible.append(baseline_speed[:, mode])
        xlabel = "Time [s]" if mode == n_modes - 1 else None
        style.format_axis(
            tilt_ax, xlabel=xlabel,
            ylabel=f"L-M{mode + 1} tilt [deg]", legend=True,
        )
        style.format_axis(
            speed_ax, xlabel=xlabel,
            ylabel=f"L-M{mode + 1} speed [m/s]",
            legend=True,
        )
        style.set_data_ylim(
            tilt_ax, np.concatenate(tilt_visible),
            minimum_margin=0.1, u_margin=u_margin,
        )
        style.set_data_ylim(
            speed_ax, np.concatenate(speed_visible),
            minimum_margin=0.01, u_margin=u_margin,
        )
    style.label_panels(slosh_axes)

    # Actuation and manifold consistency are separated from the main result.
    required_controls = 4 * n_uav
    if control.ndim != 2 or control.shape[1] < required_controls:
        raise ValueError("Case-2 input data need at least 4*n columns")
    use_startup_panels = show_startup_panels and input_zoom_start > 0.0

    def make_inputs_constraints_figure(control_values, modal_residual):
        """Build one controller's actuation/manifold figure."""
        if (control_values.ndim != 2
                or control_values.shape[1] < required_controls):
            raise ValueError("Case-2 input data need at least 4*n columns")
        input_time = np.arange(len(control_values)) * dt
        force_values = control_values[:, :3 * n_uav].reshape(-1, n_uav, 3)
        thrust_values = np.linalg.norm(force_values, axis=2)
        tension_values = control_values[:, 3 * n_uav:4 * n_uav]
        residual_time = np.arange(len(modal_residual)) * dt
        figure, figure_axes = plt.subplots(
            3, 2, figsize=(style.double_column_size[0],
                           0.95 * style.double_column_size[1]),
            gridspec_kw={"width_ratios": (1.0, 3.0)},
            constrained_layout=True,
        )
        signal_specs = (
            (input_time, thrust_values, "Thrust [N]",
             tuple(fr"$\|F_{i + 1}\|$" for i in range(n_uav)), 0.1),
            (input_time, tension_values, "Tension [N]",
             tuple(fr"$f_{i + 1}$" for i in range(n_uav)), 0.1),
            (residual_time, modal_residual, "Rod residual [m]",
             tuple(f"mode {i + 1}" for i in range(n_modes)),
             max(1e-6, 0.1 * float(np.ptp(modal_residual)))),
        )
        for row, (signal_time, values, ylabel, labels,
                  minimum_margin) in enumerate(signal_specs):
            startup_ax, main_ax = figure_axes[row]
            startup_mask = signal_time <= input_zoom_start
            main_mask = signal_time >= input_zoom_start \
                if use_startup_panels else np.ones_like(
                    signal_time, dtype=bool
                )
            for index, label in enumerate(labels):
                color = style.colors[index]
                line_style = style.line_styles[0]
                if use_startup_panels:
                    startup_ax.plot(
                        signal_time[startup_mask],
                        values[startup_mask, index], color=color,
                        linestyle=line_style, linewidth=style.line_width,
                    )
                main_ax.plot(
                    signal_time[main_mask], values[main_mask, index],
                    color=color, linestyle=line_style,
                    linewidth=style.line_width, label=label,
                )
            if use_startup_panels:
                startup_ax.set_xlim(0.0, input_zoom_start)
                style.set_data_ylim(
                    startup_ax, values[startup_mask],
                    minimum_margin=minimum_margin, u_margin=u_margin,
                )
            else:
                startup_ax.set_visible(False)
            main_ax.set_xlim(
                input_zoom_start if use_startup_panels else signal_time[0],
                signal_time[-1],
            )
            style.set_data_ylim(
                main_ax, values[main_mask],
                minimum_margin=minimum_margin, u_margin=u_margin,
            )
            xlabel = "Time [s]" if row == len(signal_specs) - 1 else None
            style.format_axis(startup_ax, xlabel=xlabel, ylabel=ylabel)
            style.format_axis(
                main_ax, xlabel=xlabel, legend=True,
                legend_ncol=len(labels), legend_handlelength=handle_len,
                legend_handletextpad=leg_space,
            )
        figure_axes[0, 0].set_title(
            fr"Startup ($0\leq t\leq {input_zoom_start:g}$ s)",
            fontsize=style.title_size,
        )
        figure_axes[0, 1].set_title(
            fr"Post-startup ($t\geq {input_zoom_start:g}$ s)",
            fontsize=style.title_size,
        )
        style.label_panels(figure_axes[:, 0])
        return figure

    fig_c = make_inputs_constraints_figure(control, length_error)
    fig_c_baseline = None
    fig_c_comparison = None
    if baseline_traj is not None:
        baseline_control = np.asarray(baseline_traj["sim_u"], dtype=float)
        if baseline_length_error is None:
            raise ValueError("Case-2 baseline modal residual is unavailable")
        fig_c_baseline = make_inputs_constraints_figure(
            baseline_control, baseline_length_error
        )

        if baseline_control.shape != control.shape:
            raise ValueError(
                "Controlled and baseline input histories must have equal shape"
            )
        controlled_forces = control[:, :3 * n_uav].reshape(-1, n_uav, 3)
        baseline_forces = baseline_control[:, :3 * n_uav].reshape(
            -1, n_uav, 3
        )
        comparison_time = np.arange(len(control)) * dt
        comparison_specs = (
            (comparison_time, np.linalg.norm(controlled_forces, axis=2),
             np.linalg.norm(baseline_forces, axis=2), "Thrust [N]",
             tuple(fr"$\|F_{i + 1}\|$" for i in range(n_uav)), 0.1),
            (comparison_time, control[:, 3 * n_uav:4 * n_uav],
             baseline_control[:, 3 * n_uav:4 * n_uav], "Tension [N]",
             tuple(fr"$f_{i + 1}$" for i in range(n_uav)), 0.1),
            (time, length_error, baseline_length_error, "Rod residual [m]",
             tuple(f"mode {i + 1}" for i in range(n_modes)),
             max(1e-6, 0.1 * float(np.ptp(np.concatenate(
                 (length_error, baseline_length_error), axis=0
             ))))),
        )
        if animate:
            # Put the comparison in Figure 3 itself, not only in a later window.
            fig_c.clear()
            fig_c_comparison = fig_c
            comparison_axes = fig_c.subplots(
                3, 2, gridspec_kw={"width_ratios": (1.0, 3.0)}
            )
        else:
            fig_c_comparison, comparison_axes = plt.subplots(
                3, 2, figsize=(style.double_column_size[0],
                               0.95 * style.double_column_size[1]),
                gridspec_kw={"width_ratios": (1.0, 3.0)},
                constrained_layout=True,
            )
        for row, (signal_time, aware_values, baseline_values, ylabel,
                  labels, minimum_margin) in enumerate(comparison_specs):
            startup_ax, main_ax = comparison_axes[row]
            startup_mask = signal_time <= input_zoom_start
            main_mask = signal_time >= input_zoom_start \
                if use_startup_panels else np.ones_like(
                    signal_time, dtype=bool
                )
            for index, label in enumerate(labels):
                color = style.colors[index]
                if use_startup_panels:
                    startup_ax.plot(
                        signal_time[startup_mask],
                        aware_values[startup_mask, index], color=color,
                        linestyle="-", linewidth=style.line_width,
                    )
                    startup_ax.plot(
                        signal_time[startup_mask],
                        baseline_values[startup_mask, index], color=color,
                        linestyle="--", linewidth=style.reference_width,
                    )
                main_ax.plot(
                    signal_time[main_mask], aware_values[main_mask, index],
                    color=color,
                    linestyle="-", linewidth=style.line_width, label=label,
                )
                main_ax.plot(
                    signal_time[main_mask], baseline_values[main_mask, index],
                    color=color,
                    linestyle="--", linewidth=style.reference_width,
                )
            if use_startup_panels:
                startup_ax.set_xlim(0.0, input_zoom_start)
                style.set_data_ylim(
                    startup_ax,
                    np.concatenate((
                        aware_values[startup_mask],
                        baseline_values[startup_mask],
                    ), axis=0),
                    minimum_margin=minimum_margin, u_margin=u_margin,
                )
            else:
                startup_ax.set_visible(False)
            main_ax.set_xlim(
                input_zoom_start if use_startup_panels else signal_time[0],
                signal_time[-1],
            )
            style.set_data_ylim(
                main_ax, np.concatenate((
                    aware_values[main_mask], baseline_values[main_mask]
                ), axis=0),
                minimum_margin=minimum_margin, u_margin=u_margin,
            )
            xlabel = "Time [s]" if row == len(comparison_specs) - 1 else None
            style.format_axis(startup_ax, xlabel=xlabel, ylabel=ylabel)
            style.format_axis(main_ax, xlabel=xlabel)
            entity_handles, entity_labels = main_ax.get_legend_handles_labels()
            controller_handles = (
                Line2D([0], [0], color="black", linestyle="-",
                       linewidth=style.line_width),
                Line2D([0], [0], color="black", linestyle="--",
                       linewidth=style.reference_width),
            )
            main_ax.legend(
                entity_handles + list(controller_handles),
                entity_labels + ["slosh-aware", "baseline"],
                fontsize=0.75 * style.legend_size, frameon=False,
                loc="upper center", ncol=len(labels) + 2,
                handlelength=handle_len, handletextpad=leg_space,
                columnspacing=0.6,
            )
        comparison_axes[0, 0].set_title(
            fr"Startup ($0\leq t\leq {input_zoom_start:g}$ s)",
            fontsize=style.title_size,
        )
        comparison_axes[0, 1].set_title(
            fr"Post-startup ($t\geq {input_zoom_start:g}$ s)",
            fontsize=style.title_size,
        )
        style.label_panels(comparison_axes[:, 0])

    paper_metrics = calculate_case2_metrics(
        sys_config, real_traj, ref_traj, baseline_traj
    )
    if output_dir is not None:
        output_dir = Path(output_dir)
        style.save(fig_tracking, output_dir / "case2_tracking_modal_position")
        style.save(fig_slosh, output_dir / "case2_modal_tilt_speed")
        style.save(fig_c, output_dir / "case2_inputs_constraints")
        if fig_c_baseline is not None:
            style.save(
                fig_c_baseline,
                output_dir / "case2_inputs_constraints_baseline",
            )
        if fig_c_comparison is not None:
            style.save(
                fig_c_comparison,
                output_dir / "case2_inputs_constraints_comparison",
            )
        save_metrics_json(paper_metrics, output_dir / "case2_metrics.json")
        if baseline_traj is not None:
            save_case2_latex_table(
                paper_metrics, output_dir / "case2_performance_table.tex"
            )
    animations, drones = ({}, None)
    if animate:
        animations, drones = _animate_paper_figures(
            {"tracking_modal_position": fig_tracking,
             "modal_tilt_speed": fig_slosh,
             "inputs_constraints": fig_c,
             "inputs_constraints_baseline": fig_c_baseline,
             "inputs_constraints_comparison": fig_c_comparison},
            sys_config, real_traj, style,
        )
    if show:
        plt.show()

    solver_time = np.asarray(real_traj["solver_time"], dtype=float) \
        if "solver_time" in real_traj else None
    solver_status = np.asarray(real_traj["solver_status"], dtype=int) \
        if "solver_status" in real_traj else None
    return {
        "animations": animations,
        "drones": drones,
        "tracking_modal_position": fig_tracking,
        "modal_tilt_speed": fig_slosh,
        "inputs_constraints": fig_c,
        "inputs_constraints_baseline": fig_c_baseline,
        "inputs_constraints_comparison": fig_c_comparison,
        "position_error": position_error,
        "attitude_error_deg": attitude_error,
        "modal_tilt_deg": tilt,
        "tangential_modal_speed": tangent_speed,
        "rod_length_error": length_error,
        "solver_time": solver_time,
        "solver_status": solver_status,
        "baseline_comparison": comparison,
        "paper_metrics": paper_metrics,
    }


if __name__ == "__main__":
    import argparse
    from cuavs_load_cm_controller import system_config
    from paper_plot_style import PaperPlotStyle


    parser = argparse.ArgumentParser(
        description="Plot the saved point-mass or liquid-slosh experiment."
    )
    parser.add_argument("--mode", type=int, choices=(1, 2), default=1,
                        help="1: point mass, 2: liquid slosh (default: 1)")
    parser.add_argument("--drones", type=int, default=3)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--hover-duration", type=float, default=0.0)
    parser.add_argument("--decel-duration", type=float, default=2.0)
    parser.add_argument("--horizon", type=float, default=1.5)
    parser.add_argument("--nodes", type=int, default=30)
    parser.add_argument("--sim-data", type=Path, default=None,
                        help="Override the default simulation archive path")
    parser.add_argument("--ref-data", type=Path, default=None,
                        help="Override the default reference archive path")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Optional Case-2 baseline simulation archive")
    parser.add_argument("--show", action="store_true",
                        help="Display figures in addition to saving them")
    parser.add_argument("--animate", action="store_true",
                        help="Animate all paper figures and drone paths/velocities")
    parser.add_argument("--save-animations", action="store_true",
                        help="Save all 2D and 3D animations as MP4 (20 fps)")
    parser.add_argument("--animation-dir", type=Path,
                        default=Path("paper_revision/animations"),
                        help="Directory for MP4 animation exports")
    args = parser.parse_args()

    t_horizon = args.horizon
    n_nodes = args.nodes
    total_time_sim = args.duration + args.hover_duration
    N_drones = args.drones
    sloth_mode = args.mode
    sys_config = system_config(t_horizon=t_horizon, n_nodes=n_nodes,
                               total_time_sim=total_time_sim,
                               N_drones=N_drones, sloth_mode=sloth_mode,
                               hover_duration=args.hover_duration,
                               decel_duration=args.decel_duration)
    duration_tag = int(total_time_sim) if total_time_sim.is_integer() \
        else total_time_sim
    ref_traj_file = args.ref_data or Path(
        f"data/ref_drone_{N_drones}_t_{duration_tag}.npz"
    )
    sim_data_file = args.sim_data or Path(
        f"data/sim_no_obs_mode_{sloth_mode}_drone_{N_drones}_"
        f"t_{duration_tag}.npz"
    )

    sim_data = np.load(sim_data_file)
    ref_traj = np.load(ref_traj_file)

    paper_style = PaperPlotStyle(
                double_column_size=(7.16, 5.2),
                label_size=15,
                tick_size=15,
                legend_size=15,
                annotation_size=15,
                title_size = 12,
                line_width=2,
                reference_width=1.5,
                grid_alpha=0.5,
                dpi=600,
                output_formats=("pdf", "png"),
                )

    if sloth_mode == 1:
        case1_results = plot_case1_paper(
            sys_config, sim_data, ref_traj, show=False, style=paper_style,
            animate=args.animate or args.save_animations,
        )
        # Keep the nine diagnostic figures available for debugging:
        # plot_states(sys_config, sim_data, ref_traj)
        environment_animation = None
        if args.show or args.animate or args.save_animations:
            environment_animation = visualize_environment(sys_config, sim_data=sim_data,
                                ref_traj=ref_traj,
                            point_down=True, plot_marble=True, if_plot_env=False)
        if args.save_animations:
            save_animation_videos(
                {**case1_results['animations'], 'environment': environment_animation},
                args.animation_dir, prefix='case1',
            )
        if args.show or args.animate:
            plt.show()
    if sloth_mode == 2:
        baseline_file = args.baseline
        if baseline_file is None and (args.animate or args.save_animations):
            matching_baseline = sim_data_file.with_name(
                sim_data_file.name.replace('sim_no_obs_mode_2_drone_',
                                           'sim_no_obs_mode_2_baseline_drone_', 1)
            )
            if matching_baseline != sim_data_file and matching_baseline.is_file():
                baseline_file = matching_baseline
                print(f'Using baseline: {baseline_file}')
            else:
                print('No matching baseline archive found; use --baseline PATH '
                      'to include baseline curves.')
        baseline_data = np.load(baseline_file) if baseline_file else None
        case2_results = plot_case2_paper(
            sys_config, sim_data, ref_traj,
            baseline_traj=baseline_data, show=False, style=paper_style,
            animate=args.animate or args.save_animations,
        )

        environment_animation = None
        if args.show or args.animate or args.save_animations:
            environment_animation = visualize_environment(sys_config, sim_data=sim_data,
                                        ref_traj=ref_traj,
                                    point_down=True, plot_marble=True, if_plot_env=False)
        if args.save_animations:
            save_animation_videos(
                {**case2_results['animations'], 'environment': environment_animation},
                args.animation_dir, prefix='case2',
            )

        comparison = case2_results["baseline_comparison"]
        if comparison is not None:
            print(
                "Payload position RMSE: "
                f"controlled={comparison['position_rmse']:.4f} m, "
                f"baseline={comparison['baseline_position_rmse']:.4f} m"
            )
            print(
                "Payload attitude RMSE: "
                f"controlled={comparison['attitude_rmse_deg']:.3f} deg, "
                f"baseline={comparison['baseline_attitude_rmse_deg']:.3f} deg"
            )
            for mode, (tilt_reduction, speed_reduction) in enumerate(zip(
                    comparison["tilt_rms_reduction_percent"],
                    comparison["speed_rms_reduction_percent"]), start=1):
                print(
                    f"Mode {mode}: tilt RMS reduction={tilt_reduction:.1f}%, "
                    f"tangential-speed RMS reduction={speed_reduction:.1f}%"
                )
        if args.show or args.animate:
            plt.show()


