"""Shared helpers for the plotting scripts: loading results, style, saving."""
import io
import json
import zipfile
from functools import cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from emendo.bench import load_run

RESULTS, RUNS, PLOTS = Path("results"), Path("runs"), Path("plots")
PROFILES = ["consumer-grade", "industrial-grade", "military-grade"]
SCENARIOS = ["quadcopter-gentle", "quadcopter-gentle-disturbed",
             "rcboat-river", "rcboat-river-disturbed",
             "rcplane-acrobatic", "rcplane-acrobatic-disturbed"]
FORMAT = "pdf"                          # vector, for LaTeX
WIDTH = 16 / 2.54                       # in: full text width (16 cm)
POINTS = 4000                           # max points drawn per time-series line

# Palette (validated, colour-blind safe as a set of three); text stays in ink
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#dcdcdc"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.0, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


# ── Loading ─────────────────────────────────────────────────────────────────

def path(label, profile, scenario, seed):
    return RESULTS / label / profile / scenario / f"seed_{seed}"


def seeds(label, profile, scenario):
    """Seeds with a saved result, sorted."""
    folder = RESULTS / label / profile / scenario
    return sorted(int(p.stem.split("_")[1]) for p in folder.glob("seed_*.json"))


def report(label, profile, scenario, seed):
    """The filter's entry in the emendo report (degrees)."""
    data = json.loads(path(label, profile, scenario, seed).with_suffix(".json").read_text())
    return next(iter(data["estimators"].values()))


def start(label, profile, scenario, seed):
    """Warm-start time on the run's clock (s): series t = 0 is this instant."""
    data = json.loads(path(label, profile, scenario, seed).with_suffix(".json").read_text())
    return data["start"]["at"]


def series(label, profile, scenario, seed):
    """t, the filter's series (radians), disturbance windows and gimbal mask."""
    archive = zipfile.ZipFile(path(label, profile, scenario, seed).with_suffix(".series.zip"))
    load = lambda name: np.load(io.BytesIO(archive.read(name)))
    out = {"windows": {}}
    for name in archive.namelist():
        key = name.removesuffix(".npy")
        if key == "t":
            out["t"] = load(name)
        elif key == "gimbal__mask":
            out["gimbal"] = load(name)
        elif key.endswith("__windows"):
            out["windows"][key.split("__")[0]] = load(name)
        elif key.startswith(label + "__"):
            out[key.split("__")[1]] = load(name)
    return out


def diagnostics(label, profile, scenario, seed):
    return dict(np.load(path(label, profile, scenario, seed).with_suffix(".diag.npz")))


@cache
def run(profile, scenario, seed):
    return load_run(RUNS / profile / scenario / f"seed_{seed}.zip")


def median_seed(profile, scenario, label = "aacf"):
    """The seed whose total RMS is the median one (the representative run)."""
    found = seeds(label, profile, scenario)
    rms = [report(label, profile, scenario, s)["total"]["rms"] for s in found]
    return found[np.argsort(rms)[len(rms) // 2]]


# ── Drawing ─────────────────────────────────────────────────────────────────

def thin(*arrays):
    """Every k-th sample so a line has at most POINTS points."""
    step = max(1, len(arrays[0]) // POINTS)
    return [a[::step] for a in arrays]


def shade(ax, windows):
    """Grey bands behind the data for [start, end) windows (s)."""
    for start, end in windows:
        ax.axvspan(start, end, color = SHADE, lw = 0, zorder = 0)


def save(fig, *parts):
    out = PLOTS.joinpath(*parts).with_suffix("." + FORMAT)
    out.parent.mkdir(parents = True, exist_ok = True)
    fig.savefig(out)
    plt.close(fig)