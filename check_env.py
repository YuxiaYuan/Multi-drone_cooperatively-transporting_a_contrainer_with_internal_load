import sys, os

print(f"Python: {sys.version}")
print(f"ACADOS_SOURCE_DIR: {os.environ.get('ACADOS_SOURCE_DIR', 'NOT SET')}")
print(f"LD_LIBRARY_PATH:   {os.environ.get('LD_LIBRARY_PATH',   'NOT SET')}")
print()

packages = [
    ("numpy",            "numpy"),
    ("scipy",            "scipy"),
    ("matplotlib",       "matplotlib"),
    ("casadi",           "casadi"),
    ("acados_template",  "acados_template"),
    ("pyquaternion",     "pyquaternion"),
    ("scikit-learn",     "sklearn"),
    ("joblib",           "joblib"),
    ("tqdm",             "tqdm"),
]

all_ok = True
for display_name, import_name in packages:
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "unknown version")
        print(f"  [OK]   {display_name:<20} {version}")
    except ImportError as e:
        print(f"  [MISS] {display_name:<20} -> {e}")
        all_ok = False

print()
if all_ok:
    print("All dependencies found. Your environment is ready.")
else:
    print("Missing packages detected.")
    print("Run: python3 -m pip install -r requirements.txt")
    print()
    print("For acados specifically, it must be BUILT from source.")
    print("See README.md for acados setup instructions.")

sys.exit(0 if all_ok else 1)
