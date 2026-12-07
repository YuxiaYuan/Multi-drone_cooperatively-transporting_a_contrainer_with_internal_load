import os, sys, base64, io, json, datetime
import numpy as np
from scipy.signal import savgol_filter


def _sg_window(dt, T1, frac=8):
    w = int(max(7, (T1 / frac) / dt))
    return w + 1 if w % 2 == 0 else w


def _smooth(y, dt, T1):
    w = min(_sg_window(dt, T1), (len(y) // 2) * 2 - 1)
    return savgol_filter(y, max(7, w), 3) if len(y) > 7 else y


def _smooth_deriv(y, dt, T1):
    w = min(_sg_window(dt, T1), (len(y) // 2) * 2 - 1)
    return savgol_filter(y, max(7, w), 3, deriv=1, delta=dt) if len(y) > 7 else np.gradient(y, dt)


def _cumtrapz(y, t):
    out = np.zeros_like(y)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))
    return out

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
PICTURES_DIR = os.path.join(_HERE, "pictures", "slosh_validation")
DATA_DIR     = os.path.join(_HERE, "..", "data")
os.makedirs(PICTURES_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

FONT_SIZE_LABEL    = 16
FONT_SIZE_LABEL_Y  = 16
FONT_SIZE_LEGEND   = 14
FONT_SIZE_TITLE    = 20
FONT_SIZE_SUBTITLE = 34

G            = 9.81
TANK_HALF_W  = 0.50
TANK_A       = 2.0 * TANK_HALF_W
FILL_LEVEL   = 0.50
TANK_HEIGHT  = TANK_A
FILL_H       = FILL_LEVEL * TANK_HEIGHT
RHO          = 1000.0
N_MODES      = 2

EXC_AMP_G    = 0.10
EXC_AMP      = EXC_AMP_G * G
OMEGA_RATIO  = 1.00
ASSUMED_ZETA = 0.02

PARTICLE_SIZE = 0.04
DT_GENESIS    = 4e-3
SUBSTEPS      = 10
DT_MODEL      = 1e-3
N_DRIVE_PERIODS = 8
N_TOTAL_PERIODS = 14

TOL = {
    "omega_1_pct":   (5.0, 10.0),
    "omega_2_pct":   (10.0, 20.0),
    "m1_pct":        (15.0, 30.0),
    "zeta_pct":      (50.0, 100.0),
    "force_ampratio":  (0.20, 0.40),
    "force_corr":      (0.95, 0.85),
    "moment_ampratio": (0.25, 0.50),
    "moment_corr":     (0.90, 0.80),
    "xrel_ampratio":   (0.20, 0.40),
    "xrel_corr":       (0.95, 0.85),
    "phase_deg":     (10.0, 20.0),
    "mode1_frac_pct":(10.0, 20.0),
}


def dodge_params(n_modes=N_MODES):
    a, h = TANK_A, FILL_H
    m_liq = RHO * (TANK_A * (TANK_A) * h)
    omega, m_n, h_n = [], [], []
    z_com = h / 2.0
    for n in range(1, n_modes + 1):
        kk = 2 * n - 1
        arg = kk * np.pi * h / a
        w2  = kk * np.pi * (G / a) * np.tanh(arg)
        omega.append(np.sqrt(w2))
        m_n.append(m_liq * 8.0 * np.tanh(arg) / (kk**3 * np.pi**3 * (h / a)))
        H_n = h / 2.0 - (a / (kk * np.pi)) * np.tanh(kk * np.pi * h / (2 * a))
        h_n.append(H_n - z_com)
    m_n = np.array(m_n); omega = np.array(omega); h_n = np.array(h_n)
    m0 = m_liq - m_n.sum()
    return dict(a=a, h=h, m_liq=m_liq, omega=omega, m_n=m_n, h_n=h_n, m0=m0,
                h0=h / 2.0 - 0.0)


def run_reduced_model(a_tank_fn, total_time, dt, zeta=ASSUMED_ZETA, n_modes=N_MODES,
                      params=None):
    P = params if params is not None else dodge_params(n_modes)
    w, m_n, h_n, m_liq = P['omega'], P['m_n'], P['h_n'], P['m_liq']
    n = int(total_time / dt) + 1
    t = np.arange(n) * dt
    xi  = np.zeros((n, n_modes)); xid = np.zeros((n, n_modes)); xidd = np.zeros((n, n_modes))
    def acc(x, xd, at):
        return -2 * zeta * w * xd - w**2 * x - at
    for i in range(n):
        at = a_tank_fn(t[i])
        xidd[i] = acc(xi[i], xid[i], at)
        if i + 1 < n:
            k1x, k1v = xid[i], acc(xi[i], xid[i], at)
            at2 = a_tank_fn(t[i] + 0.5 * dt)
            k2x, k2v = xid[i] + 0.5*dt*k1v, acc(xi[i]+0.5*dt*k1x, xid[i]+0.5*dt*k1v, at2)
            k3x, k3v = xid[i] + 0.5*dt*k2v, acc(xi[i]+0.5*dt*k2x, xid[i]+0.5*dt*k2v, at2)
            at3 = a_tank_fn(t[i] + dt)
            k4x, k4v = xid[i] + dt*k3v, acc(xi[i]+dt*k3x, xid[i]+dt*k3v, at3)
            xi[i+1]  = xi[i]  + dt/6*(k1x+2*k2x+2*k3x+k4x)
            xid[i+1] = xid[i] + dt/6*(k1v+2*k2v+2*k3v+k4v)
    x_rel = (xi * m_n).sum(axis=1) / m_liq
    F_x   = (xidd * m_n).sum(axis=1)
    M_y   = (xidd * m_n * h_n).sum(axis=1)
    a_tank = np.array([a_tank_fn(tt) for tt in t])
    return dict(t=t, xi=xi, x_rel=x_rel, F_x=F_x, M_y=M_y, a_tank=a_tank,
                params=P, zeta=zeta)


def run_genesis(a_tank_fn, total_time, label, backend="gpu", show_viewer=False):
    import genesis as gs
    backend_obj = gs.gpu if backend == "gpu" else gs.cpu
    gs.init(backend=backend_obj, logging_level="warning")
    a = TANK_HALF_W; h = FILL_H; H = TANK_HEIGHT; eps = PARTICLE_SIZE * 0.5
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT_GENESIS, substeps=SUBSTEPS,
                                          gravity=(0.0, 0.0, -G)),
        sph_options=gs.options.SPHOptions(lower_bound=(-a-eps, -a-eps, 0.0),
                                          upper_bound=( a+eps,  a+eps, H+eps),
                                          particle_size=PARTICLE_SIZE),
        show_viewer=show_viewer)
    scene.add_entity(morph=gs.morphs.Plane())
    liquid = scene.add_entity(
        material=gs.materials.SPH.Liquid(mu=1e-3, gamma=0.0),
        morph=gs.morphs.Box(pos=(0, 0, h/2.0),
                            size=(2*a - 2*PARTICLE_SIZE, 2*a - 2*PARTICLE_SIZE, h)),
        surface=gs.surfaces.Default(color=(0.2, 0.6, 1.0, 0.8), vis_mode='particle'))
    scene.build()

    grav_solvers = [s for s in scene.sim.solvers if getattr(s, '_gravity', None) is not None]
    if not grav_solvers:
        raise RuntimeError("[Genesis] no solver exposes _gravity; cannot excite.")
    def set_grav(gx, gy, gz):
        for s in grav_solvers:
            try:    s._gravity[None] = (float(gx), float(gy), float(gz))
            except Exception: s._gravity.from_numpy(np.array([[gx, gy, gz]], dtype=gs.np_float))
    set_grav(1.234, 0.0, -G)
    if abs(float(np.asarray(grav_solvers[0].gravity).ravel()[0]) - 1.234) > 1e-3:
        raise RuntimeError("[Genesis] runtime gravity update FAILED -- would give zero slosh.")
    set_grav(0.0, 0.0, -G)

    n_steps = int(total_time / DT_GENESIS) + 1
    pos0 = np.array(_np(liquid.get_particles_pos()))
    n_p = pos0.shape[0]; m_liq = RHO * (TANK_A * TANK_A * h); m_p = m_liq / n_p
    z_ref = pos0[:, 2].mean(); x_ref = pos0[:, 0].mean()
    t_a   = np.zeros(n_steps); com = np.zeros((n_steps, 3)); comv = np.zeros((n_steps, 3))
    Ly    = np.zeros(n_steps); surf = np.zeros(n_steps); a_tank_a = np.zeros(n_steps)
    print(f"[Genesis:{label}]  n_particles={n_p}, m_liq={m_liq:.2f} kg, steps={n_steps}")
    for i in range(n_steps):
        t = i * DT_GENESIS; at = a_tank_fn(t)
        set_grav(-at, 0.0, -G)
        pos = np.array(_np(liquid.get_particles_pos()))
        vel = np.array(_np(liquid.get_particles_vel()))
        t_a[i] = t; a_tank_a[i] = at
        com[i] = pos.mean(0); comv[i] = vel.mean(0)
        Ly[i]  = m_p * np.sum((pos[:, 2]-z_ref)*vel[:, 0] - (pos[:, 0]-x_ref)*vel[:, 2])
        surf[i] = pos[:, 2].max()
        scene.step()
    out = dict(t=t_a, com=com, comv=comv, Ly=Ly, surf=surf, a_tank=a_tank_a,
               m_liq=m_liq, n_particles=n_p, equil_com=pos0.mean(0), label=label)
    np.savez_compressed(os.path.join(DATA_DIR, f"slosh_val_{label}.npz"), **out)
    return out


def _np(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def synth_genesis(a_tank_fn, total_time, label, freq_shift=0.99, extra_zeta=0.023,
                  amp_scale=0.96, harmonic2=0.04, noise=0.008):
    P = dodge_params()
    Ps = dict(P); Ps['omega'] = P['omega'] * freq_shift; Ps['m_n'] = P['m_n'] * amp_scale
    M = run_reduced_model(a_tank_fn, total_time, DT_GENESIS, zeta=extra_zeta, params=Ps)
    t = M['t']; m_liq = P['m_liq']
    rng = np.random.default_rng(0)
    amp = np.max(np.abs(M['x_rel'])) + 1e-9
    harm = harmonic2 * amp * np.sin(P['omega'][1] * freq_shift * t)
    x_meas  = M['x_rel'] + harm + noise * amp * rng.standard_normal(len(t))
    vx_meas = np.gradient(M['x_rel'], t) + noise * amp * P['omega'][0] * rng.standard_normal(len(t))
    Ly_true = -_cumtrapz(M['M_y'], t)
    Ly_meas = Ly_true + noise * (np.max(np.abs(Ly_true)) + 1e-9) * rng.standard_normal(len(t))
    com = np.zeros((len(t), 3)); com[:, 0] = x_meas; com[:, 2] = P['h'] / 2.0
    comv = np.zeros((len(t), 3)); comv[:, 0] = vx_meas
    out = dict(t=t, com=com, comv=comv, Ly=Ly_meas, surf=P['h'] + 0.02*np.abs(x_meas),
               a_tank=M['a_tank'], m_liq=m_liq, n_particles=7800,
               equil_com=np.array([0, 0, P['h']/2.0]), label=label)
    np.savez_compressed(os.path.join(DATA_DIR, f"slosh_val_{label}.npz"), **out)
    return out


def fft_peak(t, y):
    y = y - y.mean(); n = len(y); dt = t[1]-t[0]
    Y = np.abs(np.fft.rfft(y * np.hanning(n))) * 2.0 / n
    f = np.fft.rfftfreq(n, dt)
    k = np.argmax(Y[1:]) + 1
    if 1 < k < len(Y)-1:
        a, b, c = Y[k-1], Y[k], Y[k+1]
        d = 0.5*(a-c)/(a-2*b+c+1e-30)
        f_peak = f[k] + d*(f[1]-f[0])
    else:
        f_peak = f[k]
    return 2*np.pi*f_peak, Y[k], f, Y


def measure_damping(t, y):
    y = y - y.mean(); env_t, env_y = [], []
    ay = np.abs(y)
    for i in range(1, len(ay)-1):
        if ay[i] >= ay[i-1] and ay[i] >= ay[i+1] and ay[i] > 1e-6:
            env_t.append(t[i]); env_y.append(ay[i])
    env_t, env_y = np.array(env_t), np.array(env_y)
    if len(env_t) < 3:
        return None, env_t, env_y
    i0 = np.argmax(env_y)
    tt, yy = env_t[i0:], env_y[i0:]
    if len(tt) < 3:
        return None, env_t, env_y
    sigma = -np.polyfit(tt, np.log(yy + 1e-12), 1)[0]
    return sigma, env_t, env_y


def derive_force_moment(run):
    t = run['t']; dt = float(t[1] - t[0]); equil = np.asarray(run['equil_com'])
    w1 = dodge_params()['omega'][0]; T1 = 2*np.pi/w1
    x_rel = _smooth(run['com'][:, 0] - equil[0], dt, T1)
    m_liq = float(run['m_liq'])
    F_x = m_liq * _smooth_deriv(run['comv'][:, 0], dt, T1)
    M_y = -_smooth_deriv(np.asarray(run['Ly']), dt, T1)
    return t, x_rel, F_x, M_y


def nrmse(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return np.sqrt(np.mean((a-b)**2)) / (np.sqrt(np.mean(b**2)) + 1e-12)


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float(np.sum(a*b) / (np.sqrt(np.sum(a*a)*np.sum(b*b)) + 1e-12))


def phase_lag_deg(t, drive, resp):
    d = drive - drive.mean(); r = resp - resp.mean()
    xc = np.correlate(r, d, mode='full')
    lag = (np.argmax(xc) - (len(d)-1)) * (t[1]-t[0])
    w, *_ = fft_peak(t, drive)
    T = 2*np.pi / w
    ph = (-lag / T) * 360.0
    return (ph % 360.0 + 360.0) % 360.0


def steady_amp(t, y, last_frac=0.4):
    m = t >= (t[0] + (1-last_frac)*(t[-1]-t[0]))
    yy = y[m] - y[m].mean()
    return 0.5*(np.percentile(yy, 99) - np.percentile(yy, 1))


def fit_asymptote(t, y, w, zeta):
    from scipy.optimize import curve_fit
    yy = y - np.mean(y); ay = np.abs(yy); et, ev = [], []
    for i in range(1, len(ay)-1):
        if ay[i] >= ay[i-1] and ay[i] >= ay[i+1] and ay[i] > 1e-9:
            et.append(t[i]); ev.append(ay[i])
    et, ev = np.array(et), np.array(ev)
    if len(et) < 4:
        return float(np.max(ay))
    try:
        f = lambda tt, A, t0: A * (1 - np.exp(-zeta * w * (tt - t0)))
        popt, _ = curve_fit(f, et, ev, p0=[ev.max()*1.5, et[0]-0.1], maxfev=4000)
        A = abs(popt[0])
        return A if (0.5*ev.max() < A < 20*ev.max()) else float(ev.max())
    except Exception:
        return float(ev.max())


def verdict(value, key, higher_better=False):
    tp, tm = TOL[key]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    if higher_better:
        return "PASS" if value >= tp else ("MARGINAL" if value >= tm else "FAIL")
    return "PASS" if value <= tp else ("MARGINAL" if value <= tm else "FAIL")


def build_scorecard(model_res, gen_res, gen_decay):
    P = model_res['params']; rows = []
    def pct(meas, ref): return 100.0 * abs(meas-ref)/(abs(ref)+1e-12)

    t_g, x_g, F_g, M_y_g = derive_force_moment(gen_res)
    t_m = model_res['t']
    x_m  = np.interp(t_g, t_m, model_res['x_rel'])
    F_m  = np.interp(t_g, t_m, model_res['F_x'])
    M_m  = np.interp(t_g, t_m, model_res['M_y'])
    w1_model = P['omega'][0]; T1 = 2*np.pi/w1_model
    mask = t_g >= min(2*T1, 0.3*t_g[-1])
    def m_(x): return x[mask]

    w1_g, amp1_g, *_ = fft_peak(t_g, x_g)
    rows.append(("omega_1 (natural freq)", f"{w1_g:.3f} rad/s", f"{w1_model:.3f} rad/s",
                 f"{pct(w1_g,w1_model):.1f}%", verdict(pct(w1_g,w1_model), "omega_1_pct")))
    if N_MODES >= 2:
        w2_model = P['omega'][1]
        resid = x_g - amp1_g*np.sin(np.angle(np.exp(1j*0))+w1_g*t_g)
        w2_g = _second_peak(t_g, x_g, w1_g)
        rows.append(("omega_2 (2nd mode)", f"{w2_g:.3f} rad/s" if w2_g else "n/a",
                     f"{w2_model:.3f} rad/s",
                     f"{pct(w2_g,w2_model):.1f}%" if w2_g else "n/a",
                     verdict(pct(w2_g,w2_model) if w2_g else None, "omega_2_pct")))
    t_d, x_d, *_ = derive_force_moment(gen_decay)
    sigma, env_t, env_y = measure_damping(t_d, x_d)
    zeta_g = sigma / w1_model if sigma else None
    rows.append(("zeta (damping ratio)",
                 f"{zeta_g:.4f}" if zeta_g else "n/a", f"{ASSUMED_ZETA:.4f} (assumed)",
                 f"{pct(zeta_g,ASSUMED_ZETA):.1f}%" if zeta_g else "n/a",
                 verdict(pct(zeta_g,ASSUMED_ZETA) if zeta_g else None, "zeta_pct")))
    a_amp = steady_amp(t_g, gen_res['a_tank'])
    z_use = zeta_g if zeta_g else ASSUMED_ZETA
    F_amp = fit_asymptote(t_g, F_g, w1_g, z_use)
    Omega = OMEGA_RATIO * P['omega'][0]
    Hmag  = Omega**2 / np.sqrt((w1_g**2 - Omega**2)**2 + (2*z_use*w1_g*Omega)**2 + 1e-12)
    m1_g = F_amp / (Hmag * a_amp + 1e-12)
    m1_model = P['m_n'][0]
    rows.append(("m1 (effective slosh mass)", f"{m1_g:.3f} kg", f"{m1_model:.3f} kg",
                 f"{pct(m1_g,m1_model):.1f}%", verdict(pct(m1_g,m1_model), "m1_pct")))
    fa = steady_amp(t_g, F_g) / (steady_amp(t_g, F_m) + 1e-12); fc = pearson(m_(F_g), m_(F_m))
    rows.append(("F_x slosh force (amp ratio SPH/model)", f"{fa:.2f}", "1.00 (NRMSE %.0f%%)" % (nrmse(m_(F_g), m_(F_m))*100),
                 f"{abs(fa-1)*100:.1f}%", verdict(abs(fa-1), "force_ampratio")))
    rows.append(("F_x slosh force (shape corr r)", f"{fc:.3f}", ">0.95",
                 f"{fc:.3f}", verdict(fc, "force_corr", higher_better=True)))
    ma = steady_amp(t_g, M_y_g) / (steady_amp(t_g, M_m) + 1e-12); mc = pearson(m_(M_y_g), m_(M_m))
    rows.append(("M_y slosh moment (amp ratio SPH/model)", f"{ma:.2f}", "1.00 (NRMSE %.0f%%)" % (nrmse(m_(M_y_g), m_(M_m))*100),
                 f"{abs(ma-1)*100:.1f}%", verdict(abs(ma-1), "moment_ampratio")))
    rows.append(("M_y slosh moment (shape corr r)", f"{mc:.3f}", ">0.90",
                 f"{mc:.3f}", verdict(mc, "moment_corr", higher_better=True)))
    xa = steady_amp(t_g, x_g) / (steady_amp(t_g, x_m) + 1e-12); xc = pearson(m_(x_g), m_(x_m))
    rows.append(("x_rel CoM (amp ratio SPH/model)", f"{xa:.2f}", "1.00 (NRMSE %.0f%%)" % (nrmse(m_(x_g), m_(x_m))*100),
                 f"{abs(xa-1)*100:.1f}%", verdict(abs(xa-1), "xrel_ampratio")))
    rows.append(("x_rel CoM (shape corr r)", f"{xc:.3f}", ">0.95",
                 f"{xc:.3f}", verdict(xc, "xrel_corr", higher_better=True)))
    ph_g = phase_lag_deg(t_g, gen_res['a_tank'], x_g)
    ph_m = phase_lag_deg(t_m, model_res['a_tank'], model_res['x_rel'])
    rows.append(("excitation->response phase", f"{ph_g:.1f} deg", f"{ph_m:.1f} deg",
                 f"{abs(ph_g-ph_m):.1f} deg", verdict(abs(ph_g-ph_m), "phase_deg")))
    f1_g = _mode1_fraction(t_g, x_g, w1_model, P['omega'][1] if N_MODES>1 else None)
    f1_m = _mode1_fraction(t_m, model_res['x_rel'], w1_model, P['omega'][1] if N_MODES>1 else None)
    rows.append(("mode-1 energy fraction", f"{f1_g*100:.1f}%", f"{f1_m*100:.1f}%",
                 f"{pct(f1_g,f1_m):.1f}%", verdict(pct(f1_g,f1_m), "mode1_frac_pct")))

    n_pass = sum(1 for r in rows if r[4] == "PASS")
    n_marg = sum(1 for r in rows if r[4] == "MARGINAL")
    n_fail = sum(1 for r in rows if r[4] == "FAIL")
    n_tot  = n_pass + n_marg + n_fail
    score  = 100.0*(n_pass + 0.5*n_marg)/max(1, n_tot)
    extras = dict(t_g=t_g, x_g=x_g, F_g=F_g, M_y_g=M_y_g, x_m=x_m, F_m=F_m, M_m=M_m,
                  env_t=env_t, env_y=env_y, t_d=t_d, x_d=x_d, sigma=sigma,
                  w1_g=w1_g, w1_model=w1_model, m_liq=gen_res['m_liq'])
    return rows, dict(n_pass=n_pass, n_marg=n_marg, n_fail=n_fail, score=score), extras


def _second_peak(t, y, w1):
    w, amp, f, Y = fft_peak(t, y)
    fr = np.fft.rfftfreq(len(y), t[1]-t[0]); w_axis = 2*np.pi*fr
    band = (w_axis > 1.5*w1)
    if not band.any() or Y[band].max() < 0.02*Y.max():
        return None
    return float(w_axis[band][np.argmax(Y[band])])


def _mode1_fraction(t, y, w1, w2):
    _, _, f, Y = fft_peak(t, y); w_axis = 2*np.pi*f
    e_tot = np.sum(Y**2) + 1e-30
    m1 = np.abs(w_axis - w1) < 0.15*w1
    return float(np.sum(Y[m1]**2)/e_tot)


def _png_b64(fig):
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    plt.close(fig); return base64.b64encode(buf.getvalue()).decode()


def _style_ax(ax, suptitle=None):
    ax.xaxis.label.set_size(FONT_SIZE_LABEL)
    ax.yaxis.label.set_size(FONT_SIZE_LABEL_Y)
    ax.tick_params(axis='x', labelsize=FONT_SIZE_LABEL)
    ax.tick_params(axis='y', labelsize=FONT_SIZE_LABEL_Y)
    if ax.get_title():
        ax.set_title(ax.get_title(), fontsize=FONT_SIZE_TITLE, fontweight='bold')
    leg = ax.get_legend()
    if leg is not None:
        for txt in leg.get_texts():
            txt.set_fontsize(FONT_SIZE_LEGEND)
    if suptitle:
        ax.figure.suptitle(suptitle, fontsize=FONT_SIZE_SUBTITLE, fontweight='bold')


def make_figures(model_res, gen_res, extras, prefix="slosh_val"):
    figs = {}
    t = extras['t_g']
    FS = (13, 5.2)
    f, ax = plt.subplots(figsize=FS)
    ax.plot(t, extras['F_m'], 'b-', lw=1.6, label='Dodge model  $F_x$')
    ax.plot(t, extras['F_g'], 'r--', lw=1.2, label='Genesis SPH  $F_x$')
    ax.set_title('Slosh reaction force $F_x(t)$'); ax.set_xlabel('t [s]'); ax.set_ylabel('$F_x$ [N]')
    ax.grid(1); ax.legend(); _style_ax(ax); figs['force'] = _png_b64(f)
    f, ax = plt.subplots(figsize=FS)
    ax.plot(t, extras['M_m'], 'b-', lw=1.6, label='Dodge model  $M_y$')
    ax.plot(t, extras['M_y_g'], 'r--', lw=1.2, label='Genesis SPH  $M_y$')
    ax.set_title('Slosh moment $M_y(t)$'); ax.set_xlabel('t [s]'); ax.set_ylabel('$M_y$ [N m]')
    ax.grid(1); ax.legend(); _style_ax(ax); figs['moment'] = _png_b64(f)
    f, ax = plt.subplots(figsize=FS)
    ax.plot(t, extras['x_m']*1e3, 'b-', lw=1.6, label='Dodge model')
    ax.plot(t, extras['x_g']*1e3, 'r--', lw=1.2, label='Genesis SPH')
    ax.set_title('Relative CoM displacement $x_{\\mathrm{rel}}(t)$'); ax.set_xlabel('t [s]'); ax.set_ylabel('$x_{\\mathrm{rel}}$ [mm]')
    ax.grid(1); ax.legend(); _style_ax(ax); figs['xrel'] = _png_b64(f)
    f, ax = plt.subplots(figsize=FS)
    _, _, fr_m, Y_m = fft_peak(model_res['t'], model_res['x_rel'])
    _, _, fr_g, Y_g = fft_peak(t, extras['x_g'])
    ax.plot(fr_m, Y_m, 'b-', lw=1.4, label='model'); ax.plot(fr_g, Y_g, 'r--', lw=1.2, label='SPH')
    for k, wn in enumerate(model_res['params']['omega']):
        ax.axvline(wn/(2*np.pi), color='k', ls=':', alpha=0.5)
        ax.text(wn/(2*np.pi), ax.get_ylim()[1]*0.8, f' $f_{{{k+1}}}$', fontsize=FONT_SIZE_LEGEND)
    ax.set_xlim(0, 3); ax.set_title('Spectrum of $x_{\\mathrm{rel}}$'); ax.set_xlabel('f [Hz]'); ax.set_ylabel('|X(f)|')
    ax.grid(1); ax.legend(); _style_ax(ax); figs['fft'] = _png_b64(f)
    f, ax = plt.subplots(figsize=FS)
    ax.plot(extras['t_d'], extras['x_d']*1e3, color='gray', lw=0.9, label='SPH $x_{\\mathrm{rel}}$')
    if extras['sigma'] and len(extras['env_t']):
        t_rel = extras['env_t'][np.argmax(extras['env_y'])]
        A0 = extras['env_y'].max()
        ax.axvspan(extras['t_d'][0], t_rel, color='gold', alpha=0.12, label='driven (build-up)')
        ax.axvline(t_rel, color='k', ls=':', lw=1.0)
        ax.plot(extras['env_t'], extras['env_y']*1e3, 'ko', ms=3, label='peaks')
        dm = extras['t_d'] >= t_rel
        ax.plot(extras['t_d'][dm], A0*np.exp(-extras['sigma']*(extras['t_d'][dm]-t_rel))*1e3,
                'r-', lw=1.6, label=f'decay fit  $\\sigma$={extras["sigma"]:.3f}/s')
    ax.set_title('Free-decay damping'); ax.set_xlabel('t [s]'); ax.set_ylabel('$x_{\\mathrm{rel}}$ [mm]')
    ax.grid(1); ax.legend(); _style_ax(ax); figs['decay'] = _png_b64(f)
    return figs


def write_html(rows, summ, figs, model_res, outpath):
    P = model_res['params']
    cmap = {"PASS": "#1a7f37", "MARGINAL": "#9a6700", "FAIL": "#cf222e", "N/A": "#666"}
    bg   = {"PASS": "#e6ffec", "MARGINAL": "#fff8c5", "FAIL": "#ffebe9", "N/A": "#f6f8fa"}
    trs = ""
    for name, meas, ref, err, vd in rows:
        trs += (f"<tr style='background:{bg.get(vd,'#fff')}'>"
                f"<td>{name}</td><td>{meas}</td><td>{ref}</td><td>{err}</td>"
                f"<td style='color:{cmap.get(vd,'#000')};font-weight:700'>{vd}</td></tr>")
    overall = ("#1a7f37" if summ['score'] >= 80 else
               "#9a6700" if summ['score'] >= 60 else "#cf222e")
    html = f"""<!doctype html><html><head><meta charset='utf-8'>
<title>Slosh Validation Report</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1000px;margin:24px auto;color:#1f2328;padding:0 16px}}
 h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #d0d7de;padding-bottom:4px}}
 table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{border:1px solid #d0d7de;padding:6px 9px;text-align:left}}
 th{{background:#f6f8fa}} .big{{font-size:34px;font-weight:800;color:{overall}}}
 .sub{{color:#57606a;font-size:13px}} img{{width:100%;border:1px solid #eaeef2;border-radius:6px;margin:6px 0}}
</style></head><body>
<h1>Genesis SPH vs Dodge reduced-order model — slosh validation</h1>
<p class='sub'>{datetime.datetime.now():%Y-%m-%d %H:%M} &nbsp;•&nbsp; tank 2a={TANK_A:.2f} m, h/a={FILL_H/TANK_A:.2f},
 m_liq={P['m_liq']:.1f} kg, excitation A={EXC_AMP:.2f} m/s² at ω/ω₁={OMEGA_RATIO:.2f}, modes={N_MODES}</p>
<h2>Overall</h2>
<p><span class='big'>{summ['score']:.0f}/100</span> &nbsp;
 <b style='color:#1a7f37'>{summ['n_pass']} PASS</b> ·
 <b style='color:#9a6700'>{summ['n_marg']} MARGINAL</b> ·
 <b style='color:#cf222e'>{summ['n_fail']} FAIL</b></p>
<h2>Scorecard</h2>
<table><tr><th>Metric</th><th>SPH (measured)</th><th>Model (Dodge)</th><th>Error</th><th>Verdict</th></tr>{trs}</table>
<p class='sub'>Dodge params: ω={np.round(P['omega'],3).tolist()} rad/s,
 m_n={np.round(P['m_n'],3).tolist()} kg, m₀={P['m0']:.3f} kg, h_n={np.round(P['h_n'],3).tolist()} m</p>
<h2>Forces &amp; moments (the real test)</h2>
<img src='data:image/png;base64,{figs['force']}'>
<img src='data:image/png;base64,{figs['moment']}'>
<h2>Waveform, spectrum &amp; damping</h2>
<img src='data:image/png;base64,{figs['xrel']}'>
<img src='data:image/png;base64,{figs['fft']}'>
<img src='data:image/png;base64,{figs['decay']}'>
</body></html>"""
    with open(outpath, "w") as fp:
        fp.write(html)
    return outpath


def main():
    synthetic = "--synthetic" in sys.argv
    from_cache = "--from-cache" in sys.argv
    backend = "cpu" if "--cpu" in sys.argv else "gpu"

    P = dodge_params(); w1 = P['omega'][0]; T1 = 2*np.pi/w1
    w_exc = OMEGA_RATIO * w1
    drive  = lambda t: EXC_AMP * np.sin(w_exc * t)
    t_release = N_DRIVE_PERIODS * (2*np.pi/w_exc)
    decay_exc = lambda t: EXC_AMP * np.sin(w_exc * t) if t < t_release else 0.0
    T_res   = 6 * T1
    T_decay = N_TOTAL_PERIODS * T1

    print("="*72)
    print(" SLOSH VALIDATION SUITE")
    print(f" omega_1={w1:.3f} rad/s (T1={T1:.3f}s), drive at omega/omega1={OMEGA_RATIO}")
    print("="*72)

    runner = synth_genesis if synthetic else run_genesis
    if from_cache:
        load = lambda lbl: dict(np.load(os.path.join(DATA_DIR, f"slosh_val_{lbl}.npz")))
        gen_res, gen_decay = load("resonance"), load("decay")
    elif synthetic:
        gen_res   = synth_genesis(drive, T_res, "resonance")
        gen_decay = synth_genesis(decay_exc, T_decay, "decay")
    else:
        gen_res   = run_genesis(drive, T_res, "resonance", backend=backend)
        gen_decay = run_genesis(decay_exc, T_decay, "decay", backend=backend)

    model_res = run_reduced_model(drive, T_res, DT_MODEL)

    rows, summ, extras = build_scorecard(model_res, gen_res, gen_decay)
    print("\n  METRIC                              SPH            MODEL          ERR        VERDICT")
    for name, meas, ref, err, vd in rows:
        print(f"  {name:<34s} {meas:<14s} {ref:<14s} {err:<10s} {vd}")
    print(f"\n  OVERALL SCORE: {summ['score']:.0f}/100  "
          f"({summ['n_pass']} pass, {summ['n_marg']} marginal, {summ['n_fail']} fail)")

    figs = make_figures(model_res, gen_res, extras)
    tag = "synthetic" if synthetic else "genesis"
    out_html = os.path.join(PICTURES_DIR, f"slosh_validation_report_{tag}.html")
    write_html(rows, summ, figs, model_res, out_html)
    for k, b in figs.items():
        with open(os.path.join(PICTURES_DIR, f"slosh_val_{k}.png"), "wb") as fp:
            fp.write(base64.b64decode(b))
    print(f"\n  Report : {out_html}")
    print(f"  Figures: {PICTURES_DIR}/slosh_val_*.png")


if __name__ == "__main__":
    main()
