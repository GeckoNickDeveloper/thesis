"""AACF vs the Mahony variants -> plots/comparison/, one panel per file, plus
combined figures (stacked panels, shared axis, one legend).

    pareto_<profile>.pdf                        blind vs corrected, every scenario
    summary-<blind-axis|corrected-axes>_<profile>.pdf    RMS per scenario
    summary_<profile>.pdf                       combined: both summaries
    <profile>/<scenario>/
        blind-axis.pdf, corrected-axes.pdf      error over time
        axes.pdf                                combined: blind + corrected
        roll.pdf, pitch.pdf, yaw.pdf            (no title)
        euler.pdf                               combined: roll + pitch + yaw

Alternatives that change ONE thing, to compare:
    _seeds      mean over all seeds with a ±1 std band (instead of one run)
    _wide-mask  roll/pitch/yaw only: also hide |true pitch| > WIDE_MASK
Single runs use the median seed (by aacf total RMS).

Usage:  python plot_comparison.py -A            every plot
        python plot_comparison.py -P -S         Pareto chart and summaries only
        python plot_comparison.py -P -c doc.json   with the font sizes in doc.json
        python plot_comparison.py -h            all options
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from plot_kit import (COLORS, FAMILIES, HATCH, PROFILES, SCENARIOS, STYLE, WIDTH, beside,
                      disturbances, dot, draw, family, fonts, legend, marker, median_seed,
                      report, save, seeds, series, true_pitch)

OUT = "comparison"
LABELS = ["aacf", "aacf-gate", "mahony", "mahony-adaptive", "mahony-no-acc", "mahony-no-mag", "gyro-only"]
METRICS = {"Blind Axis": "blind_axis", "Corrected Axes": "corrected_axes"}
ALTERNATIVES = {"": {}, "_seeds": {"spread": True}}
FADED = 0.35                        # Pareto: opacity of the filters that do not win
WIDE_MASK = 75.0                    # deg of |pitch| hidden by the _wide-mask plots
SPACING = 0.13                      # summary: gap between the filters of one scenario
TIME = "Time Since Start (s)"
HEIGHT = 2.2                        # in, one time-series panel
ROW = 1.6                           # in, one panel of a combined figure
DEG = np.degrees


def present(labels, profile, scenario, seed):
    """The labels that have a result for this run."""
    return [k for k in labels if seed in seeds(k, profile, scenario)]


def windows(profile, scenario, seed):
    return series("aacf", profile, scenario, seed, "dipole_windows")


def slug(text):
    return text.lower().replace(" ", "-")


def finish(fig, parts, labels = (), dots = False):
    fig.tight_layout()
    legend(fig, labels, dots = dots)
    save(fig, OUT, *parts)


def row(labels, fetch, ylabel, out, zero = False, bottom = None, top = None):
    """One time-series panel: fetch(seed, label) for each filter, saved alone as `out`."""
    return dict(labels = labels, fetch = fetch, ylabel = ylabel, out = out,
                zero = zero, bottom = bottom, top = top)


def panel(ax, profile, scenario, seed, spec, spread = False):
    """Draw one row() on ax; returns the labels drawn."""
    labels = present(spec["labels"], profile, scenario, seed)
    t = series("aacf", profile, scenario, seed, "t")
    for label in labels:
        y = (np.array([spec["fetch"](k, label) for k in seeds(label, profile, scenario)])
             if spread else spec["fetch"](seed, label))
        draw(ax, t, y, label)
    disturbances(ax, windows(profile, scenario, seed))
    if spec["zero"]:
        ax.axhline(0, color = COLORS["zero"], lw = 0.6)
    ax.set_ylim(spec["bottom"], spec["top"])
    ax.set_ylabel(spec["ylabel"])
    return labels


def timeseries(profile, scenario, seed, spec, spread = False):
    """One row() in its own file."""
    fig, ax = plt.subplots(figsize = (WIDTH, HEIGHT))
    labels = panel(ax, profile, scenario, seed, spec, spread)
    ax.set_xlabel(TIME)
    finish(fig, (profile, scenario, spec["out"]), labels)


def stacked(profile, scenario, seed, specs, out, spread = False):
    """Rows stacked in one file: shared time axis, one legend."""
    fig, axes = plt.subplots(len(specs), 1, sharex = True, figsize = (WIDTH, ROW * len(specs)))
    drawn = set()
    for ax, spec in zip(axes, specs):
        drawn.update(panel(ax, profile, scenario, seed, spec, spread))
    axes[-1].set_xlabel(TIME)
    fig.align_ylabels(axes)
    finish(fig, (profile, scenario, out), [k for k in LABELS if k in drawn])


def both(profile, scenario, seed, specs, out, spread = False):
    """Each row in its own file, and all of them stacked in `out`."""
    for spec in specs:
        timeseries(profile, scenario, seed, spec, spread)
    stacked(profile, scenario, seed, specs, out, spread)


# ── Per profile: every scenario at a glance ─────────────────────────────────

def plot_pareto(profile):
    """Blind vs corrected RMS of every filter on every scenario (mean over
    seeds). Shape = scenario family, stripes = disturbed. The filter whose
    centroid over the scenarios is closest to the origin wins: its points
    are opaque, the rest faded."""
    fig, ax = plt.subplots(figsize = (WIDTH, 0.55 * WIDTH))
    means = {label: [] for label in LABELS}             # label: [(scenario, blind, corrected)]
    for scenario in SCENARIOS:
        for label in LABELS:
            found = seeds(label, profile, scenario)
            if found:
                x, y = (np.mean([report(label, profile, scenario, n)[key]["rms"] for n in found])
                        for key in METRICS.values())
                means[label].append((scenario, x, y))
    centroids = {k: np.mean([(x, y) for _, x, y in v], axis = 0) for k, v in means.items() if v}
    best = min(centroids, key = lambda k: np.hypot(*centroids[k]))
    for label, found in means.items():
        for scenario, x, y in found:
            kind, disturbed = family(scenario)
            ax.scatter(x, y, alpha = 1.0 if label == best else FADED, zorder = 2 + (label == best),
                       **dot(label, FAMILIES[kind]["marker"], disturbed, 6))
    ax.margins(0.08)
    ax.set_xlabel("Blind Axis RMS (°)")
    ax.set_ylabel("Corrected Axes RMS (°)")
    grey = dict(s = 25, linewidths = 1.0, edgecolors = COLORS["axis"], facecolors = "white")
    shapes = [(ax.scatter([np.nan], [np.nan], marker = f["marker"], **grey), f["name"])
              for f in FAMILIES.values()]
    shapes.append((ax.scatter([np.nan], [np.nan], marker = "o", hatch = HATCH,
                              hatchcolor = COLORS["axis"], **grey), "+ Magnets"))
    fig.tight_layout()
    beside(fig, legend(fig, LABELS, dots = True, columns = 3),
           legend(fig, entries = shapes, columns = 2))
    save(fig, OUT, f"pareto_{profile}")


def summary(ax, profile, metric):
    """Mean RMS over seeds (hollow = adaptive / gyro + accel) with a ±1 std
    bar, per scenario."""
    offsets = (np.arange(len(LABELS)) - (len(LABELS) - 1) / 2) * SPACING
    for i, scenario in enumerate(SCENARIOS):
        for dx, label in zip(offsets, LABELS):
            v = [report(label, profile, scenario, s)[METRICS[metric]]["rms"]
                 for s in seeds(label, profile, scenario)]
            if not v:
                continue
            ax.errorbar(i + dx, np.mean(v), yerr = np.std(v), ls = "",
                        ecolor = STYLE[label]["color"], elinewidth = 1.2, **marker(label))
    for i in range(len(SCENARIOS) - 1):
        ax.axvline(i + 0.5, color = COLORS["axis"], lw = 0.5, alpha = 0.4)
    ax.grid(axis = "x", visible = False)
    ax.set_ylabel(f"{metric} RMS (°)")
    ax.set_ylim(bottom = 0)
    ax.set_xticks(range(len(SCENARIOS)), SCENARIOS.values())


def plot_summary(profile, metrics = tuple(METRICS)):
    """Each metric in its own file, and all of them stacked in summary_<profile>."""
    for metric in metrics:
        fig, ax = plt.subplots(figsize = (WIDTH, 2.4))
        summary(ax, profile, metric)
        finish(fig, (f"summary-{slug(metric)}_{profile}",), LABELS, dots = True)
    fig, axes = plt.subplots(len(metrics), 1, sharex = True, figsize = (WIDTH, 2.0 * len(metrics)))
    for ax, metric in zip(axes, metrics):
        summary(ax, profile, metric)
    fig.align_ylabels(axes)
    finish(fig, (f"summary_{profile}",), LABELS, dots = True)


# ── Per profile and scenario ────────────────────────────────────────────────

def plot_errors(profile, scenario, seed, suffix, spread = False):
    blind = lambda k, l: DEG((series(l, profile, scenario, k, "blind") + np.pi) % (2 * np.pi) - np.pi)
    corrected = lambda k, l: DEG(series(l, profile, scenario, k, "corrected"))
    both(profile, scenario, seed,
         [row(LABELS, blind, "Blind Axis (°)", f"blind-axis{suffix}", zero = True),
          row(LABELS, corrected, "Corrected Axes (°)", f"corrected-axes{suffix}", bottom = 0)],
         f"axes{suffix}", spread)


def plot_euler(profile, scenario, seed, suffix, spread = False, wide = False):
    """One file per axis (no title) and all three stacked; samples near
    gimbal lock left out."""
    specs = []
    for column, axis in enumerate(("Roll", "Pitch", "Yaw")):
        def fetch(k, label, column = column):
            error = DEG(series(label, profile, scenario, k, "euler")[:, column])
            hidden = series(label, profile, scenario, k, "gimbal").astype(bool)
            if wide:
                hidden |= np.abs(true_pitch(profile, scenario, k)) > np.radians(WIDE_MASK)
            return np.where(hidden, np.nan, error)
        specs.append(row(LABELS, fetch, f"{axis} Error (°)", f"{axis.lower()}{suffix}", zero = True))
    both(profile, scenario, seed, specs, f"euler{suffix}", spread)


# ── Main ────────────────────────────────────────────────────────────────────

PLOTS = {   # name: (short flag, help)
    "pareto":  ("-P", "blind vs corrected RMS, every scenario, one per profile"),
    "summary": ("-S", "blind / corrected RMS per scenario, one per profile"),
    "errors":  ("-E", "blind and corrected axes over time"),
    "euler":   ("-R", "roll, pitch and yaw errors over time"),
}


def chosen():
    """The plot families asked for on the command line (and the font sizes)."""
    parser = argparse.ArgumentParser(description = "AACF vs Mahony plots -> plots/comparison/")
    parser.add_argument("-c", "--config", default = "fonts.json", metavar = "FILE",
                        help = 'font sizes (pt) as JSON: {"labels": 8, "legend": 7, "ticks": 7}; '
                               "a missing file keeps these defaults (default: %(default)s)")
    parser.add_argument("-A", "--all", action = "store_true", help = "every plot below")
    for plot, (flag, text) in PLOTS.items():
        parser.add_argument(flag, f"--{plot}", action = "store_true", help = text)
    args = parser.parse_args()
    picked = {plot for plot in PLOTS if args.all or getattr(args, plot)}
    if not picked:
        parser.print_help()
        raise SystemExit(1)
    fonts(args.config)
    return picked


if __name__ == "__main__":
    plots = chosen()
    profiles = [p for p in PROFILES if any(seeds("aacf", p, s) for s in SCENARIOS)]
    for profile in profiles:
        if "summary" in plots:
            plot_summary(profile)
        if plots & {"errors", "euler"}:
            for scenario in SCENARIOS:
                if not seeds("aacf", profile, scenario):
                    continue
                seed = median_seed(profile, scenario)
                for suffix, options in ALTERNATIVES.items():
                    if "errors" in plots:
                        plot_errors(profile, scenario, seed, suffix, **options)
                    if "euler" in plots:
                        plot_euler(profile, scenario, seed, suffix, **options)
                if "euler" in plots:
                    plot_euler(profile, scenario, seed, "_wide-mask", wide = True)
                series.cache_clear()
        if "pareto" in plots:
            plot_pareto(profile)