# Dynamics and Fully Actuated Control of Cable-Suspended Aerial Cargo Transportation with Dynamic Internal Load

Code accompanying the paper **“Dynamics and Fully Actuated Control of Cable-Suspended Aerial Cargo Transportation with Dynamic Internal Load”**, submitted to **ICRA 2027**.

This directory contains the Python/acados implementation used to study cooperative transportation of a rigid payload by multiple cable-suspended UAVs when the payload contains a moving internal load. The current numerical workflow supports two validation cases:

- **Case 1 — point-mass tracking:** a planar moving mass (the marble) follows a prescribed reference inside the payload while the UAV team tracks the payload trajectory.
- **Case 2 — liquid-slosh suppression:** a two-mode equivalent mechanical model represents the liquid. A slosh-aware NMPC is compared with a tracking-only baseline that uses the same plant, constraints, payload-tracking weights, and initial condition but omits explicit liquid-mode and tangential-speed penalties.

The primary simulation script is [`cuavs_load_cm_controller.py`](cuavs_load_cm_controller.py). The older standalone scripts are development studies with incomplete dependencies (see the limitations below). Use the primary workflow to reproduce the current experiments.

## Model and experiment summary

The default system uses three quadrotors connected to a common payload by rigid, massless cables. The controller state contains the payload pose and velocity, cable directions and angular velocities, followed by the selected internal-load states. Quaternions use scalar-first ordering, `[w, x, y, z]`.

| Setting | Case 1: point mass | Case 2: liquid modes |
|---|---|---|
| CLI mode | `--mode 1` | `--mode 2` |
| Internal-load model | 0.1 kg planar point mass | 1.0 kg liquid at 50% fill, two equivalent pendulum modes |
| Internal-load initial condition | position `[0, 0]` m, velocity `[0, 0]` m/s | mode tilts 10 deg and 5 deg, zero modal velocity |
| Internal-load reference | smooth circular path beginning at `[-0.3, 0]` m | quiescent downward equilibrium |
| Main validation objective | simultaneous payload and moving-mass reference tracking | payload tracking while attenuating internal liquid motion |
| Comparison controller | not required | tracking-only baseline via `--baseline` |

The payload follows a figure-eight reference. Its start-up uses a smooth phase law, avoiding the velocity overshoot produced by directly multiplying the trajectory by an amplitude ramp. An optional smooth deceleration and terminal-hover segment can be appended to evaluate residual motion and settling.

## Requirements

- Python 3 (checked here with Python 3.8.10 on Linux)
- NumPy, SciPy, Matplotlib
- CasADi
- acados and `acados_template`
- pyquaternion
- scikit-learn
- joblib
- tqdm

Install the ordinary Python packages in your environment, for example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

acados must be built separately and its Python interface made importable. A typical shell configuration is:

```bash
export ACADOS_SOURCE_DIR=/path/to/acados
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$ACADOS_SOURCE_DIR/lib"
export PYTHONPATH="$PYTHONPATH:$ACADOS_SOURCE_DIR/interfaces/acados_template"
```

Check the active environment before running a simulation:

```bash
python3 check_env.py
```

The acados installation also requires a C compiler, Make, and CMake. Install its
Python interface from the same checkout with
`python3 -m pip install -e "$ACADOS_SOURCE_DIR/interfaces/acados_template"`
after building acados. Generated solvers are rebuilt locally; binaries from another
machine are not portable. `check_env.py` exits with status 1 if an import is missing;
it checks imports, not solver compilation.

The local environment checked during this review used NumPy 1.24.4, SciPy 1.10.1,
Matplotlib 3.7.5, CasADi 3.6.7, scikit-learn 1.3.2, and joblib 1.4.2 (acados checkout `66b8fcab5`).
`requirements.txt` lists direct dependencies without claiming compatibility with
every version. Record the acados commit and `python3 -m pip freeze` alongside
results for reproducibility.

## Quick start

Run all commands from this directory. For a short build-and-simulation check
before a full experiment, run:

```bash
python3 cuavs_load_cm_controller.py --mode 1 --duration 0.4 \
  --hover-duration 0 --decel-duration 0.1 --no-visualization
python3 cuavs_load_cm_controller.py --mode 2 --duration 0.4 \
  --hover-duration 0 --decel-duration 0.1 --no-visualization
```

Run solver-generating commands sequentially: they share a generated-code directory.
The first build can take several minutes. These short runs check compilation and
execution, not full-mission tracking quality.

### Case 1: moving point mass

The following command runs 30 s of active motion, smoothly stops over the final 2 s of that interval, and then holds the terminal reference for 8 s:

```bash
python3 cuavs_load_cm_controller.py \
  --mode 1 \
  --duration 30 \
  --decel-duration 2 \
  --hover-duration 8 \
  --no-visualization
```

### Case 2: slosh-aware controller and baseline

Run the proposed slosh-aware NMPC:

```bash
python3 cuavs_load_cm_controller.py \
  --mode 2 \
  --duration 30 \
  --decel-duration 2 \
  --hover-duration 8 \
  --case2-gains balanced \
  --no-visualization
```

Run the tracking-only baseline:

```bash
python3 cuavs_load_cm_controller.py \
  --mode 2 \
  --baseline \
  --duration 30 \
  --decel-duration 2 \
  --hover-duration 8 \
  --case2-gains balanced \
  --no-visualization
```

### Case-2 gain profiles

- `balanced` is the default gain profile. It strengthens payload attitude regulation while applying moderate modal position and velocity penalties.
- `legacy` preserves the earlier tuning.
- `aggressive` places greater emphasis on internal-mode suppression and may trade payload tracking performance for lower liquid motion.

The tracking-only baseline retains the chosen payload gains, coupled dynamics, and constraints, but sets the modal-state and tangential-speed penalties to zero.

## Saved data

Simulation archives are written to `data/` using the total duration, including hover:

```text
data/ref_drone_<n>_t_<total>.npz
data/sim_no_obs_mode_<mode>_drone_<n>_t_<total>.npz
data/sim_no_obs_mode_2_baseline_drone_<n>_t_<total>.npz
```

For example, 30 s of motion plus 8 s of hover produces the tag `t_38`.

Each simulation archive contains at least:

- `sim_results`, `sim_u`: closed-loop state and control histories;
- `path_drone`, `path_pa`, `euler`, `theta`, `phi`: derived visualization signals;
- `dt`, motion/hover/deceleration durations, selected mode, and gain profile;
- state and input weights;
- solver time and solver status histories;
- Case-2 pendulum lengths, frequencies, and modal masses.

Reference archives contain the payload and internal-load reference trajectories.

When changing reference-generation parameters, avoid accidentally reusing an older reference archive with the same generated filename. Use a distinct duration/path or intentionally regenerate the matching file.

## Interpretation notes

- Payload position and attitude errors refer to the **rigid payload/container pose**, not the internal liquid.
- Liquid behavior is reported separately through modal displacement, tilt, and tangential speed in the payload-fixed frame.
- A slosh-aware controller is not expected to force payload tracking errors identically to zero at every instant. It deliberately balances payload tracking, attitude regulation, actuation, and internal-motion suppression over a finite horizon.
- The current code is a numerical research implementation. Solver-time statistics are saved and reported, but the Python simulation should not be interpreted as a demonstrated hard-real-time flight implementation.
- Obstacle avoidance is disabled in the current simulations (`if_obstacle = False`).

