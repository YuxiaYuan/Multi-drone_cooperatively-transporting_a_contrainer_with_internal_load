#!/usr/bin/env python3
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg


SUBFIGURE_ROWS = [
    # Fig 3.6, two slosh modes, viscous damping (2x2)
    ["smooth4",   "smooth1"],
    ["smooth2",   "smooth3"],
    # Fig 3.7, two slosh modes, no damping (2x2)
    ["unsmooth4", "unsmooth1"],
    ["unsmooth2", "unsmooth3"],
    # Fig 4.1, closed-loop Lyapunov, low density (3x2)
    ["closed1",   "closed6"],
    ["closed3",   "closed4"],
    ["closed5",   "closed2"],
    # Fig 4.2, closed-loop Lyapunov, high density (3x2)
    ["heavy1",    "heavy6"],
    ["heavy3",    "heavy4"],
    ["heavy5",    "heavy2"],
]

DEFAULT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Figures", "Large_font_graphs_thesis")


def _read(path):
    a = mpimg.imread(path)
    if a.dtype != np.float32 and a.dtype != np.float64:
        a = a.astype(np.float32) / 255.0
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    return a.astype(np.float32)


def _pad_to(a, out_h, out_w):
    h, w, c = a.shape
    canvas = np.ones((out_h, out_w, c), dtype=a.dtype)
    y0 = (out_h - h) // 2
    x0 = (out_w - w) // 2
    canvas[y0:y0 + h, x0:x0 + w, :] = a
    return canvas


def equalize_row(folder, names, ext=".png", verbose=True):
    paths = [os.path.join(folder, n + ext) for n in names]
    present = [(n, p) for n, p in zip(names, paths) if os.path.isfile(p)]
    missing = [n for n, p in zip(names, paths) if not os.path.isfile(p)]
    if len(present) < 2:
        if verbose and missing:
            print(f"    [skip] {names}: only {len(present)} of "
                  f"{len(names)} present (missing {missing})")
        return 0
    imgs = {n: _read(p) for n, p in present}
    max_h = max(im.shape[0] for im in imgs.values())
    max_w = max(im.shape[1] for im in imgs.values())
    changed = 0
    for n, p in present:
        a = imgs[n]
        if a.shape[0] == max_h and a.shape[1] == max_w:
            continue
        mpimg.imsave(p, np.clip(_pad_to(a, max_h, max_w), 0.0, 1.0))
        changed += 1
    if verbose:
        tag = f"{max_w}x{max_h}"
        note = f"  (missing {missing})" if missing else ""
        print(f"    {', '.join(n for n, _ in present):<28s} -> {tag} px"
              f"   [{changed} padded]{note}")
    return changed


def equalize_subfigures(folder=DEFAULT_DIR, rows=SUBFIGURE_ROWS, ext=".png"):
    if not os.path.isdir(folder):
        print(f"[postprocess] folder not found: {folder}")
        return
    print(f"[postprocess] equalizing subfigure heights in {folder}")
    total = 0
    for row in rows:
        total += equalize_row(folder, row, ext=ext)
    print(f"[postprocess] done -- {total} image(s) padded to match their row")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    equalize_subfigures(target)
