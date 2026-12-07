import numpy as np
import os

TOTAL_TIME_SIM  = 60
T_HORIZON       = 1
N_NODES         = 20
TRAJ_NUM        = 0
REF_TRAJ_FILE   = "data/ref_traj_point_up_ax.npz"

DAMPING_ZETA = float(os.environ.get("FIG_DAMPING_ZETA", 0.0))

PENDULUM_LENGTH = 0.50
R_PERTURB_1S = 0.05

MPC_SLOSH_OVERLAY       = True
MPC_OVERLAY_AMPLITUDE   = 0.04
MPC_OVERLAY_OMEGA_RATIO = 1.0

USE_RESONANT_TRAJ = False
A_MAX_RESONANT    = 2.0
Z_0_RESONANT      = 1.0
OMEGA_RATIO       = 1.0
RESONANT_DC_ACCEL = 0.05
RESONANT_DC_DIRECTION_DEG = 45.0

TANK_GEOMETRY        = 'rectangular'
TANK_ASPECT_Y_OVER_X = 1.0
N_SLOSH              = 2
FILL_LEVEL           = 0.50
R_PERTURB_FRAC_2S    = 0.30

FONT_SIZE_LABEL    = 28
FONT_SIZE_LABEL_Y  = 22
FONT_SIZE_TICK     = 22
FONT_SIZE_LEGEND   = 18
FONT_SIZE_TITLE    = 34
FONT_SIZE_SUBTITLE = 34

SHOW_ANIMATION = True
SAVE_FIGURES   = True
MAKE_FORCE_FILE = os.environ.get("FIG_MAKE_FORCE_FILE", "0").lower() not in ("0", "false")

CONTROLLER_TYPE = os.environ.get("FIG_CONTROLLER_TYPE", 'openloop')

FLUID_MASS_KG  = float(os.environ.get("FIG_FLUID_MASS_KG", 1.0))

LYAP_KP        = 12.0
LYAP_KD        = 7.0

LYAP_KQ        = 30.0
LYAP_KW        = 14.0

LYAP_KS_TRANS  = 1.5
LYAP_KS_ROT    = 6.0

LYAP_KSLOSH    = LYAP_KS_TRANS

LYAP_MBOX      = 1.0
LYAP_JBOX_DIAG = [0.15, 0.15, 0.25]

OPENLOOP_PREFIX   = 'smooth' if DAMPING_ZETA > 1e-9 else 'unsmooth'
CLOSEDLOOP_PREFIX = 'heavy'  if FLUID_MASS_KG >= 0.5 else 'closed'

OPENLOOP_TITLES = [
    'open loop: slosh amplitude',
    'open loop: slosh response',
    'open loop: FFT',
    'open loop: box trajectory',
]
CLOSEDLOOP_TITLES = [
    'Lyapunov: Tracking',
    'Lyapunov: Errors',
    'Lyapunov: Slosh Response',
    'Lyapunov: Efficacy vs Open Loop',
    'Lyapunov: Lyapunov Function V(t)',
    'Lyapunov: Control',
]
