"""Shared helpers for the plotting scripts: styles, loading, drawing, saving."""
import io
import json
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from emendo.bench import load_run
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

RESULTS, RUNS, PLOTS = Path("results"), Path("runs"), Path("plots")
FORMAT = "pdf"                          # vector, for LaTeX
WIDTH = 16 / 2.54                       # in: full text width (16 cm)
POINTS = 4000                           # max points drawn per time-series line

# ── Customise here: how every filter, scenario and profile is shown ─────────
# Filter hues follow a colour-blind-checked palette order; paper vs adaptive
# (and fit vs no fit) is told apart by line style / hollow markers.
# Maths in any text: single dollars in a raw string, e.g. r"$\tau = 1$".
STYLE = {   # label: display name, colour, line style
    "aacf":                   dict(name = "AACF",                      color = "#257de0", ls = "-"),
    "aacf-no-fit":            dict(name = "AACF, no fit",              color = "#257de0", ls = "--"),
    "aacf-trust-1":           dict(name = r"AACF, $\tau = 1$",         color = "#164e9a", ls = "-"),
    "aacf-trust-1-no-fit":    dict(name = r"AACF, $\tau = 1$, no fit", color = "#164e9a", ls = "--"),
    "aacf-gate":              dict(name = "AACF, gate",                color = "#4cb7fe", ls = "-"),
    "aacf-gate-no-fit":       dict(name = "AACF, gate, no fit",        color = "#4cb7fe", ls = "--"),

    "mahony":                 dict(name = "Mahony",                    color = "#f96731", ls = "-"),
    "mahony-adaptive":        dict(name = "Mahony, adaptive",          color = "#f96731", ls = "--"),
    "mahony-no-acc":          dict(name = "Mahony, gyro + mag",        color = "#ffb703", ls = "-"),
    "mahony-no-mag":          dict(name = "Mahony, gyro + accel",      color = "#ffb703", ls = "--"),

    "ekf":                    dict(name = "EKF",                       color = "#d33d8a", ls = "-"),
    "ekf-adaptive":           dict(name = "EKF, adaptive",             color = "#d33d8a", ls = "--"),

    "madgwick":               dict(name = "Madgwick",                  color = "#2fa516", ls = "-"),
    "madgwick-adaptive":      dict(name = "Madgwick, adaptive",        color = "#2fa516", ls = "--"),

    "complementary":          dict(name = "Complementary",             color = "#672ed3", ls = "-"),
    "complementary-adaptive": dict(name = "Complementary, adaptive",   color = "#672ed3", ls = "--"),

    "saam":                   dict(name = "SAAM",                      color = "#00bba2", ls = "-"),

    "gyro-only":              dict(name = "Gyro only",                 color = "#7f7f7f", ls = "-"),
}
COLORS = {   # everything that is not a filter
    "text":        "#191919",       # labels, ticks text
    "axis":        "#666666",       # spines, ticks
    "grid":        "#e6e6e6",
    "disturbance": "#dcdcdc",       # dipole windows (bands)
    "reference":   "#191919",       # ×1 line, true values
    "zero":        "#666666",       # zero line in error plots
    "tau":         "#257de0",       # trust
    "e_cons":      "#257de0",       # consistency check
    "e_mag":       "#f47230",       # strength check
    "legend_edge": "#cccccc",       # legend frame
    "legend_face": "#ffffff",
    "dominated":   "#c8c8c8",       # points off the Pareto front
}
SCENARIOS = {   # label: display name
    "quadcopter-gentle":           "Quadcopter",
    "quadcopter-gentle-disturbed": "Quadcopter\n+ Magnets",
    "rcboat-river":                "Boat",
    "rcboat-river-disturbed":      "Boat\n+ Magnets",
    "rcplane-acrobatic":           "Plane",
    "rcplane-acrobatic-disturbed": "Plane\n+ Magnets",
}
PROFILES = {"consumer-grade": "Consumer", "industrial-grade": "Industrial",
            "military-grade": "Military"}
FAMILIES = {   # scenario family: display name, marker (Pareto charts)
    "quadcopter": dict(name = "Quadcopter", marker = "o"),
    "rcboat":     dict(name = "Boat",       marker = "s"),
    "rcplane":    dict(name = "Plane",      marker = "^"),
}
HATCH = "//////"                        # stripes marking the disturbed scenarios

warnings.filterwarnings("ignore", "All-NaN slice")           # masked samples
warnings.filterwarnings("ignore", "Mean of empty slice")
warnings.filterwarnings("ignore", "Degrees of freedom <= 0")
warnings.filterwarnings("ignore", "Gimbal lock detected")    # pitch is still exact

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "text.color": COLORS["text"], "axes.labelcolor": COLORS["text"],
    "axes.edgecolor": COLORS["axis"], "xtick.color": COLORS["axis"],
    "ytick.color": COLORS["axis"],
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": COLORS["grid"], "grid.linewidth": 0.6,
    "lines.linewidth": 1.0, "hatch.linewidth": 0.4,
    "legend.frameon": True, "legend.fancybox": True, "legend.framealpha": 1.0,
    "legend.edgecolor": COLORS["legend_edge"], "legend.facecolor": COLORS["legend_face"],
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


FONTS = {   # config key: the rcParams it sets (sizes in pt)
    "labels": ("axes.labelsize", "axes.titlesize"),
    "legend": ("legend.fontsize",),
    "ticks":  ("xtick.labelsize", "ytick.labelsize"),
}


def fonts(path):
    """Font sizes from a JSON file, e.g. {"labels": 10, "legend": 9, "ticks": 9}.
    A missing file, or a missing key, keeps the defaults above."""
    path = Path(path)
    if not path.exists():
        return
    sizes = json.loads(path.read_text())
    unknown = set(sizes) - set(FONTS)
    if unknown:
        raise SystemExit(f"{path}: unknown keys {sorted(unknown)}, expected {sorted(FONTS)}")
    for key, size in sizes.items():
        for param in FONTS[key]:
            plt.rcParams[param] = size


def name(label):
    return STYLE[label]["name"]


# ── Loading (cached: each figure family re-reads the same files) ───────────

def path(label, profile, scenario, seed):
    return RESULTS / label / profile / scenario / f"seed_{seed}"


def seeds(label, profile, scenario):
    """Seeds with a saved result, sorted."""
    folder = RESULTS / label / profile / scenario
    return sorted(int(p.stem.split("_")[1]) for p in folder.glob("seed_*.json"))


@lru_cache(maxsize = None)
def _report_file(label, profile, scenario, seed):
    return json.loads(path(label, profile, scenario, seed).with_suffix(".json").read_text())


def report(label, profile, scenario, seed):
    """The filter's entry in the emendo report (degrees)."""
    return next(iter(_report_file(label, profile, scenario, seed)["estimators"].values()))


def start(label, profile, scenario, seed):
    """Warm-start time on the run's clock (s): series t = 0 is this instant."""
    return _report_file(label, profile, scenario, seed)["start"]["at"]


@lru_cache(maxsize = 512)
def series(label, profile, scenario, seed, key):
    """One series: 't', 'gimbal' (mask), '<kind>_windows' ((K, 2) s) or the
    filter's own ('total', 'blind', 'corrected', 'euler', 'bias_error', ...,
    radians)."""
    archive = zipfile.ZipFile(path(label, profile, scenario, seed).with_suffix(".series.zip"))
    if key == "t":
        member = "t"
    elif key == "gimbal":
        member = "gimbal__mask"
    elif key.endswith("_windows"):                            # e.g. dipole_windows
        member = key.replace("_windows", "__windows")
    else:
        member = f"{label}__{key}"
    try:
        return np.load(io.BytesIO(archive.read(member + ".npy")))
    except KeyError:
        return np.zeros((0, 2)) if key.endswith("_windows") else None


@lru_cache(maxsize = 64)
def diagnostics(label, profile, scenario, seed):
    return dict(np.load(path(label, profile, scenario, seed).with_suffix(".diag.npz")))


@lru_cache(maxsize = 2)
def run(profile, scenario, seed):
    return load_run(RUNS / profile / scenario / f"seed_{seed}.zip")


def stack(fetch, label, profile, scenario):
    """fetch(seed) for every seed of the label, stacked: (seeds, ...)."""
    return np.array([fetch(s) for s in seeds(label, profile, scenario)])


def median_seed(profile, scenario, label = "aacf"):
    """The seed whose total RMS is the median one (the representative run)."""
    found = seeds(label, profile, scenario)
    rms = [report(label, profile, scenario, s)["total"]["rms"] for s in found]
    return found[np.argsort(rms)[len(rms) // 2]]


@lru_cache(maxsize = 16)
def true_offset(profile, scenario, seed):
    """True hard iron in the soft-iron-corrected space, W h (µT), (N, 3) on
    the series grid."""
    t = series("aacf", profile, scenario, seed, "t")
    arrays = run(profile, scenario, seed).arrays
    W = np.array(report("aacf", profile, scenario, seed)["params"]["W"])
    if "hard_iron" not in arrays:
        return np.zeros((t.size, 3))
    t_run = t + start("aacf", profile, scenario, seed)
    h = np.array([np.interp(t_run, arrays["t_reference"], arrays["hard_iron"][:, i])
                  for i in range(3)])
    return (W @ h).T


@lru_cache(maxsize = 16)
def true_pitch(profile, scenario, seed):
    """True pitch (rad) on the series grid, for a wider gimbal-lock mask."""
    t = series("aacf", profile, scenario, seed, "t")
    arrays = run(profile, scenario, seed).arrays
    t_run = t + start("aacf", profile, scenario, seed)
    k = np.clip(np.searchsorted(arrays["t_reference"], t_run), 0, len(arrays["t_reference"]) - 1)
    q = arrays["quat_ref"][k]                                 # world -> body
    return Rotation.from_quat(q, scalar_first = True).inv().as_euler("ZYX")[:, 1]


# ── Drawing ─────────────────────────────────────────────────────────────────

def thin(*arrays):
    """Every k-th sample (last axis) so a line has at most POINTS points."""
    step = max(1, arrays[0].shape[-1] // POINTS)
    return [a[..., ::step] for a in arrays]


def draw(ax, t, y, label, **extra):
    """One filter's line; y (N,) for one run, or (seeds, N) for the mean over
    seeds with a ±1 std band."""
    style = dict(color = STYLE[label]["color"], ls = STYLE[label]["ls"], label = name(label))
    t, y = thin(t, np.asarray(y))
    if y.ndim == 2:
        mean, std = np.nanmean(y, 0), np.nanstd(y, 0)
        ax.fill_between(t, mean - std, mean + std, color = style["color"], alpha = 0.15, lw = 0)
        y = mean
    ax.plot(t, y, **style, **extra)


def disturbances(ax, windows):
    """Dipole windows as bands behind the data."""
    for a, b in windows:
        ax.axvspan(a, b, color = COLORS["disturbance"], lw = 0, zorder = 0)


def smooth(y, samples):
    """Moving median over `samples` samples (NaNs filled first)."""
    y = np.where(np.isfinite(y), y, np.nanmedian(y))
    return median_filter(y, size = max(1, samples), mode = "nearest")


def marker(label, size = 5, shape = "o"):
    """Dot style for a filter: filled for solid lines, hollow otherwise."""
    colour = STYLE[label]["color"]
    return dict(marker = shape, ms = size, mec = colour, mew = 1.2,
                mfc = colour if STYLE[label]["ls"] == "-" else "white")


def family(scenario):
    """'rcplane-acrobatic-disturbed' -> ('rcplane', True)."""
    return scenario.split("-")[0], scenario.endswith("-disturbed")


def dot(label, shape = "o", striped = False, size = 8):
    """scatter() style for a filter: filled for solid lines, hollow otherwise;
    striped (disturbed scenarios): white stripes if filled, coloured if hollow."""
    colour = STYLE[label]["color"]
    filled = STYLE[label]["ls"] == "-"
    return dict(marker = shape, s = size ** 2, linewidths = 1.2, edgecolors = colour,
                facecolors = colour if filled else "white",
                hatch = HATCH if striped else None, hatchcolor = "white" if filled else colour)


def legend(fig, labels = (), entries = (), dots = False, columns = None, y = 0.0):
    """Framed legend centred below the figure (its top at figure height y),
    one row (two past four entries). labels: filters, styled from STYLE
    (dots: marker handles); entries: extra (handle, text) pairs. Call after
    tight_layout; returns the legend (None if empty)."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls = "", **marker(k)) if dots else
               Line2D([], [], color = STYLE[k]["color"], ls = STYLE[k]["ls"]) for k in labels]
    texts = [name(k) for k in labels]
    for handle, text in entries:
        handles.append(handle)
        texts.append(text)
    n = len(texts)
    if not n:
        return None
    legend_ = fig.legend(handles, texts, loc = "upper center", bbox_to_anchor = (0.5, y),
                         ncol = columns or (n if n <= 4 else -(-n // 2)))
    widen(fig, inches(fig, legend_))
    return legend_


def inches(fig, legend_):
    """A legend's width (in)."""
    return legend_.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi


def widen(fig, width):
    """Stretch the figure (same height) to `width` inches if it is narrower,
    so the axes span the legends hung below it (e.g. with larger fonts)."""
    if width > fig.get_figwidth():
        fig.set_figwidth(width)
        fig.tight_layout()


def below(fig, legend_):
    """Figure height just under a legend, to stack another one beneath it."""
    fig.canvas.draw()
    return legend_.get_window_extent().transformed(fig.transFigure.inverted()).y0 - 0.02


def beside(fig, *legends, gap = 0.12):
    """Put legends (made with legend(), same y) side by side, centred as a
    group `gap` inches apart; the figure widens if the group is wider."""
    widths = [inches(fig, l) for l in legends]
    widen(fig, sum(widths) + gap * (len(widths) - 1))
    x = (fig.get_figwidth() - sum(widths) - gap * (len(widths) - 1)) / 2
    for legend_, width in zip(legends, widths):
        y = legend_.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).y0
        legend_.set_bbox_to_anchor(((x + width / 2) / fig.get_figwidth(), y), transform = fig.transFigure)
        x += width + gap


def save(fig, *parts):
    out = PLOTS.joinpath(*parts).with_suffix("." + FORMAT)
    out.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out)
    plt.close(fig)
