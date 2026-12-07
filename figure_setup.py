import math as _math
import matplotlib as _mpl
import matplotlib.pyplot as _plt
import matplotlib.ticker as _mticker


def _y_decimals_from_ticks(ticks):
    vals = sorted({float(v) for v in ticks
                   if v is not None and _math.isfinite(v)})
    if len(vals) < 2:
        return 1
    step = min((b - a) for a, b in zip(vals[:-1], vals[1:]) if (b - a) > 1e-15)
    if step >= 0.1:
        return 1
    return max(1, min(int(_math.ceil(-_math.log10(step) - 1e-9)), 4))


_orig_fig_savefig = _plt.Figure.savefig

_LABEL_SIZE_X = None
_LABEL_SIZE_Y = None
_TICK_SIZE    = None


def _savefig_with_axis_style(self, *args, **kwargs):
    try:
        self.canvas.draw()
    except Exception:
        pass
    for _ax in self.get_axes():
        try:
            if _ax.yaxis.get_scale() == 'linear':
                _y0, _y1 = sorted(_ax.get_ylim())
                _tol = (_y1 - _y0) * 1e-9
                _vis = [v for v in _ax.get_yticks()
                        if (_y0 - _tol) <= v <= (_y1 + _tol)]
                _d = _y_decimals_from_ticks(_vis)
                _ax.yaxis.set_major_formatter(_mticker.FormatStrFormatter(f'%.{_d}f'))
            if _LABEL_SIZE_X is not None:
                _ax.xaxis.label.set_fontsize(_LABEL_SIZE_X)
            if _LABEL_SIZE_Y is not None:
                _ax.yaxis.label.set_fontsize(_LABEL_SIZE_Y)
            if _TICK_SIZE is not None:
                _ax.tick_params(axis='x', labelsize=_TICK_SIZE)
                _ax.tick_params(axis='y', labelsize=_TICK_SIZE)
        except Exception:
            pass
    return _orig_fig_savefig(self, *args, **kwargs)


_plt.Figure.savefig = _savefig_with_axis_style


figure_setup = {
    "Load": {
        "color": "black",
        "linestyle": "-",
        "label": "Load",
        "linewidth": 1.5,
        "alpha": 0.8,
    },
    "Cable": {
        "color": "gray",
        "linestyle": "-",
        "label": "Cable",
        "linewidth": 1.0,
        "alpha": 0.5,
    },
    "Drones": {
        "color": ["orange", "blue", "green", "purple"],
        "linestyle plan": "--",
        "linestyle real": "-",
        "label": ["Drone 1", "Drone 2", "Drone 3", "Drone 4"],
        "linewidth": 1.5,
        "alpha": 0.8,
        "Plot plan": False,
    },
    "line_width": 2,
    "alpha": 0.6,
    "line_width_thin": 1.5,
    "font_size_label": 14,
    "font_size_title": 14,
    "font_size_subtitle": 12,
    "font_size_legend": 9,
    "figsize": (10, 8),
    "tile_font_size": 12,
}


def apply_thesis_style(font_size_title=None, font_size_label=None,
                       font_size_legend=None, font_size_subtitle=None,
                       font_size_label_y=None, font_size_tick=None):
    fs = figure_setup
    title   = font_size_title    if font_size_title    is not None else fs["font_size_title"]
    label   = font_size_label    if font_size_label    is not None else fs["font_size_label"]
    label_y = font_size_label_y  if font_size_label_y  is not None else label
    tick    = font_size_tick     if font_size_tick     is not None else label_y
    legend  = font_size_legend   if font_size_legend   is not None else fs["font_size_legend"]
    suptitle = font_size_subtitle if font_size_subtitle is not None else title + 2
    global _LABEL_SIZE_X, _LABEL_SIZE_Y, _TICK_SIZE
    _LABEL_SIZE_X, _LABEL_SIZE_Y, _TICK_SIZE = label, label_y, tick
    _mpl.rcParams.update({
        "font.size":         label,
        "axes.titlesize":    title,
        "axes.titleweight":  "bold",
        "figure.titleweight":"bold",
        "axes.labelsize":    label,
        "xtick.labelsize":   tick,
        "ytick.labelsize":   tick,
        "legend.fontsize":   legend,
        "figure.titlesize":  suptitle,
        "axes.linewidth":    1.2,
        "lines.linewidth":   fs["line_width_thin"],
        "grid.linewidth":    0.8,
        "xtick.major.size":  6,
        "ytick.major.size":  6,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "legend.loc":        "upper left",
        "legend.framealpha": 0.9,
        "legend.edgecolor":  "0.5",
        "legend.borderpad":  0.2,
        "legend.labelspacing": 0.2,
        "legend.handlelength": 1.0,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.8,
        "savefig.dpi":       150,
        "savefig.bbox":      "tight",
    })
