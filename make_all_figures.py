#!/usr/bin/env python3
import os
import sys
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY   = sys.executable

JOBS = {
    "fm":       ("python_scripts/FreeMass_3D.py", {}),
    "smooth":   ("python_scripts/slosh2_3D.py",
                 {"FIG_DAMPING_ZETA": "0.02", "FIG_CONTROLLER_TYPE": "openloop",
                  "FIG_SHOW_ANIMATION": "0"}),
    "unsmooth": ("python_scripts/slosh2_3D.py",
                 {"FIG_DAMPING_ZETA": "0.0",  "FIG_CONTROLLER_TYPE": "openloop",
                  "FIG_SHOW_ANIMATION": "0"}),
    "closed":   ("python_scripts/slosh_lyapunov2_3D.py",
                 {"FIG_FLUID_MASS_KG": "0.1", "FIG_DAMPING_ZETA": "0.0",
                  "FIG_CONTROLLER_TYPE": "lyapunov", "FIG_SHOW_ANIMATION": "0"}),
    "heavy":    ("python_scripts/slosh_lyapunov2_3D.py",
                 {"FIG_FLUID_MASS_KG": "1.0", "FIG_DAMPING_ZETA": "0.0",
                  "FIG_CONTROLLER_TYPE": "lyapunov", "FIG_SHOW_ANIMATION": "0",
                  "FIG_MAKE_FORCE_FILE": "1"}),
    # Genesis SPH vs Dodge validation (Figs 3.8-3.10).  Replots from the cached
    "genesis":  ("python_scripts/slosh_validation_suite.py", {}),
}
ORDER = ["fm", "smooth", "unsmooth", "closed", "heavy", "genesis"]

EXTRA_ARGS = {
    "genesis": ["--from-cache"],
}

LARGE_DIR = os.path.join(ROOT, "Figures", "Large_font_graphs_thesis")
PIC_DIRS  = [os.path.join(ROOT, "python_scripts", "pictures"),
             os.path.join(ROOT, "python_scripts", "pictures", "slosh_validation")]


def _clear_freemass_acados():
    for p in ("c_generated_code_3d_free",
              "cuavs_marble_3d_freemass_acados_ocp.json"):
        fp = os.path.join(ROOT, p)
        if os.path.isdir(fp):
            shutil.rmtree(fp, ignore_errors=True)
        elif os.path.isfile(fp):
            try:
                os.remove(fp)
            except OSError:
                pass


def run_job(name, keep_acados=False):
    script, over = JOBS[name]
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env.update(over)
    if name == "fm" and not keep_acados:
        _clear_freemass_acados()
    print("\n" + "=" * 72)
    print(f"  {name.upper():9s} ->  {script}"
          + (("   [" + ", ".join(f"{k}={v}" for k, v in over.items()) + "]") if over else ""))
    print("=" * 72, flush=True)
    r = subprocess.run([PY, script] + EXTRA_ARGS.get(name, []),
                       cwd=ROOT, env=env, input=b"\n" * 5)
    ok = (r.returncode == 0)
    print(f"  [{name}] {'OK' if ok else 'FAILED (exit %d)' % r.returncode}", flush=True)
    return ok


def collect_and_equalize():
    os.makedirs(LARGE_DIR, exist_ok=True)
    n = 0
    for d in PIC_DIRS:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(".png"):
                shutil.copy2(os.path.join(d, fn), os.path.join(LARGE_DIR, fn))
                n += 1
    print(f"\n  collected {n} PNG(s) -> {os.path.relpath(LARGE_DIR, ROOT)}/")
    try:
        sys.path.insert(0, HERE)
        import figure_postprocess
        figure_postprocess.equalize_subfigures(LARGE_DIR)
    except Exception as e:
        print(f"  [postprocess] FAILED: {e}")


def main(argv):
    keep_acados = "--keep-acados" in argv
    sel = [a for a in argv if not a.startswith("--")] or ORDER
    bad = [a for a in sel if a not in JOBS]
    if bad:
        print(f"unknown group(s): {bad}.  choose from: {', '.join(ORDER)}")
        return 2
    results = {n: run_job(n, keep_acados) for n in sel}
    collect_and_equalize()
    print("\n" + "=" * 72 + "\n  SUMMARY\n" + "=" * 72)
    for n in sel:
        print(f"  {n:9s} {'done' if results[n] else 'FAILED'}")
    print(f"\n  figures -> {os.path.relpath(LARGE_DIR, ROOT)}/")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
