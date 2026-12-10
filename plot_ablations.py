"""AACF ablation plots -> plots/ablations/, one panel per file.

    front-all_<profile>.pdf                     same, off-front variants faded in their own style
    pareto-front_<profile>.pdf                  every scenario in one chart, one front each
    pareto_<profile>.pdf                        blind vs corrected, every scenario: the default
    summary-<blind-axis|corrected-axes>_<profile>.pdf    RMS per scenario
    <profile>/<scenario>/
        blind-axis_<fit|no-fit>.pdf             error over time
        corrected-axes_<fit|no-fit>.pdf
        roll_<…>.pdf, pitch_<…>.pdf, yaw_<…>.pdf   (no title)
        confidence_<fit|no-fit>.pdf             offset confidence kappa
        bias-error_<fit|no-fit>.pdf             gate vs no gate
        offset-error.pdf                        |fitted - true offset|
        trust.pdf, relative-error.pdf           1 s moving median over faint raw
        exact_trust.pdf, exact_relative-error.pdf   raw only
        total-error.pdf                         AACF vs tau = 1

Alternatives that change ONE thing, to compare:
    _seeds      mean over all seeds with a ±1 std band (instead of one run)
    _wide-mask  roll/pitch/yaw only: also hide |true pitch| > WIDE_MASK
Single runs use each pair's median seed (by aacf total RMS).

Usage:  python plot_ablation.py -A            every plot
        python plot_ablation.py -P -S         Pareto charts and summaries only
        python plot_ablation.py -h            all options
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter
from plot_kit import (COLORS, FAMILIES, HATCH, PROFILES, SCENARIOS, STYLE, WIDTH, below,
                      diagnostics, disturbances, dot, draw, family, legend, marker, median_seed,
                      name, report, save, seeds, series, smooth, stack, thin,
                      true_offset, true_pitch, beside)

OUT = "ablations"
GROUPS = {"fit": ["aacf", "aacf-trust-1", "aacf-gate"],
          "no-fit": ["aacf-no-fit", "aacf-trust-1-no-fit", "aacf-gate-no-fit"]}
GATES = {"fit": ["aacf", "aacf-gate"], "no-fit": ["aacf-no-fit", "aacf-gate-no-fit"]}
VARIANTS = ["aacf", "aacf-no-fit", "aacf-trust-1", "aacf-trust-1-no-fit",
            "aacf-gate", "aacf-gate-no-fit"]
METRICS = {"Total": "total", "Blind Axis": "blind_axis", "Corrected Axes": "corrected_axes"}
ALTERNATIVES = {"": {}, "_seeds": {"spread": True}}
WIDE_MASK = 75.0                    # deg of |pitch| hidden by the _wide-mask plots
FADED = 0.35                        # opacity of the points off the Pareto front
TIME = "Time Since Start (s)"
HEIGHT = 2.2                        # in, one time-series panel
DEG = np.degrees


def present(labels, profile, scenario, seed):
    """The labels that have a result for this run."""
    return [k for k in labels if seed in seeds(k, profile, scenario)]


def windows(profile, scenario, seed):
    return series("aacf", profile, scenario, seed, "dipole_windows")


def slug(text):
    return text.lower().replace(" ", "-")


def finish(fig, parts, labels = (), entries = (), dots = False):
    fig.tight_layout()
    legend(fig, labels, entries, dots)
    save(fig, OUT, *parts)


def timeseries(profile, scenario, seed, labels, fetch, ylabel, out,
               spread = False, zero = False, bottom = None, top = None):
    """One panel: fetch(seed, label) for each filter, over time."""
    labels = present(labels, profile, scenario, seed)
    t = series("aacf", profile, scenario, seed, "t")
    fig, ax = plt.subplots(figsize = (WIDTH, HEIGHT))
    for label in labels:
        y = (np.array([fetch(k, label) for k in seeds(label, profile, scenario)])
             if spread else fetch(seed, label))
        draw(ax, t, y, label)
    disturbances(ax, windows(profile, scenario, seed))
    if zero:
        ax.axhline(0, color = COLORS["zero"], lw = 0.6)
    ax.set_ylim(bottom, top)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(TIME)
    finish(fig, (profile, scenario, out), labels)


# ── Deciding the default ────────────────────────────────────────────────────

def shared_seeds(labels, profile, scenarios = SCENARIOS):
    """Seeds every label has a result for, on every scenario."""
    return sorted(set.intersection(*(set(seeds(k, profile, s)) for k in labels for s in scenarios)))


def plot_pareto(profile):
    """Blind vs corrected RMS of every variant on every scenario: marker =
    mean over seeds, bars = ±1 std over seeds. Colour = variant, filled =
    fit, hollow = no fit, shape = scenario family, stripes = disturbed.
    Ringed: the single mean closest to the origin."""
    fig, ax = plt.subplots(figsize = (WIDTH, 0.55 * WIDTH))
    points = []
    for scenario in SCENARIOS:
        kind, disturbed = family(scenario)
        for label in VARIANTS:
            found = seeds(label, profile, scenario)
            if not found:
                continue
            blind, corrected = (np.array([report(label, profile, scenario, n)[key]["rms"] for n in found])
                                for key in ("blind_axis", "corrected_axes"))
            x, y = blind.mean(), corrected.mean()
            ax.errorbar(x, y, xerr = blind.std(), yerr = corrected.std(), fmt = "none",
                        ecolor = STYLE[label]["color"], elinewidth = 1.0, zorder = 2)
            ax.scatter(x, y, zorder = 3, **dot(label, FAMILIES[kind]["marker"], disturbed))
            points.append((x, y))
    if points:
        best = min(points, key = lambda p: np.hypot(*p))
        ax.plot(*best, ls = "", marker = "o", ms = 16, mfc = "none", mec = COLORS["reference"],
                mew = 0.8, zorder = 4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(subs = (1, 2, 5)))         # labelled: 1, 2, 5, 10, …
        axis.set_major_formatter(FormatStrFormatter("%g"))
        axis.set_minor_locator(LogLocator(subs = np.arange(1, 10)))  # unlabelled: 3, 4, 6, …
        axis.set_minor_formatter(NullFormatter())
    ax.grid(which = "both")
    ax.set_xlabel("Blind Axis RMS (°)")
    ax.set_ylabel("Corrected Axes RMS (°)")
    grey = dict(s = 64, linewidths = 1.2, edgecolors = COLORS["axis"], facecolors = "white")
    shapes = [(ax.scatter([np.nan], [np.nan], marker = f["marker"], **grey), f["name"])
              for f in FAMILIES.values()]
    shapes.append((ax.scatter([np.nan], [np.nan], marker = "o", hatch = HATCH,
                              hatchcolor = COLORS["axis"], **grey), "+ Magnets"))
    fig.tight_layout()
    top = legend(fig, VARIANTS, dots = True, columns = 3)                  # fit / no-fit pairs
    legend(fig, entries = shapes, columns = 4, y = below(fig, top))         # families, stripes
    save(fig, OUT, f"pareto_{profile}")


def pareto(means):
    """Keys of the Pareto front of {key: (blind, corrected)}: those no other
    key beats on both axes."""
    return [k for k in means if not any(means[j][0] <= means[k][0] and means[j][1] <= means[k][1]
                                         for j in means if j != k)]


def frontier(profile, scenario):
    """Blind and corrected RMS over seeds per variant, and its Pareto front
    (by the means)."""
    points = {}
    for label in VARIANTS:
        found = seeds(label, profile, scenario)
        if found:
            points[label] = [np.array([report(label, profile, scenario, n)[key]["rms"] for n in found])
                             for key in ("blind_axis", "corrected_axes")]
    return points, pareto({k: (x.mean(), y.mean()) for k, (x, y) in points.items()})


def mark(ax, x, y, label, on_front, everyone = False, shape = "o", striped = False, size = 7):
    """One variant's mean (x, y: RMS over seeds). On the front: coloured with
    ±1 std bars. Off it: smaller and faded in its own style (everyone), or a
    small grey dot."""
    if on_front:
        ax.errorbar(x.mean(), y.mean(), xerr = x.std(), yerr = y.std(), fmt = "none",
                    ecolor = STYLE[label]["color"], elinewidth = 1.0, zorder = 3)
        ax.scatter(x.mean(), y.mean(), zorder = 4, **dot(label, shape, striped, size))
    elif everyone:
        ax.scatter(x.mean(), y.mean(), alpha = FADED, zorder = 2, **dot(label, shape, striped, size - 2))
    else:
        ax.scatter(x.mean(), y.mean(), s = 16, color = COLORS["dominated"], lw = 0, zorder = 2)


def staircase(ax, means):
    """Step line joining the front's (blind, corrected) means."""
    ax.step(*zip(*sorted(means)), where = "post", color = COLORS["reference"], lw = 0.8, zorder = 1)


def dominated_entry(everyone):
    """Legend entry for the points off the front."""
    if everyone:
        return Line2D([], [], ls = "", marker = "o", ms = 4, color = COLORS["axis"], alpha = FADED), "Dominated"
    return Line2D([], [], ls = "", marker = "o", ms = 4, color = COLORS["dominated"]), "Dominated"


def plot_front(profile, everyone = False):
    """One panel per scenario (columns: family, rows: clean / + magnets),
    blind vs corrected RMS of every variant, mean over seeds, with the Pareto
    front (see mark). Axes zoom on the data."""
    fig, axes = plt.subplots(2, 3, figsize = (WIDTH, 0.7 * WIDTH))
    for i, scenario in enumerate(SCENARIOS):
        ax = axes[i % 2, i // 2]
        points, front = frontier(profile, scenario)
        for label, (x, y) in points.items():
            mark(ax, x, y, label, label in front, everyone)
        staircase(ax, [(x.mean(), y.mean()) for k, (x, y) in points.items() if k in front])
        ax.margins(0.15)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(4, steps = (1, 2, 2.5, 5, 10)))
        ax.set_title(SCENARIOS[scenario].replace("\n", " "), loc = "left")
    fig.supxlabel("Blind Axis RMS (°)", fontsize = 8)
    fig.supylabel("Corrected Axes RMS (°)", fontsize = 8)
    fig.tight_layout()
    entries = [(Line2D([], [], color = COLORS["reference"], lw = 0.8), "Pareto front"),
               dominated_entry(everyone)]
    legend(fig, VARIANTS, entries, dots = True, columns = 4)
    save(fig, OUT, f"front{'-all' if everyone else ''}_{profile}")


def plot_pareto_front(profile):
    """Every variant on every scenario in one panel (mean over seeds). The
    variant whose centroid over the scenarios is closest to the origin wins:
    its points are opaque, the rest faded. Shape = scenario family, stripes =
    disturbed."""
    fig, ax = plt.subplots(figsize = (WIDTH, 0.55 * WIDTH))
    means = {label: [] for label in VARIANTS}           # label: [(scenario, x, y)]
    for scenario in SCENARIOS:
        points, _ = frontier(profile, scenario)
        for label, (x, y) in points.items():
            means[label].append((scenario, x.mean(), y.mean()))
    centroids = {k: np.mean([(x, y) for _, x, y in v], axis = 0) for k, v in means.items() if v}
    best = min(centroids, key = lambda k: np.hypot(*centroids[k]))
    for label, found in means.items():
        alpha = 1.0 if label == best else FADED
        for scenario, x, y in found:
            kind, disturbed = family(scenario)
            ax.scatter(x, y, alpha = alpha, zorder = 2 + (label == best),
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
    beside(fig, legend(fig, VARIANTS, dots = True, columns = 3),
           legend(fig, entries = shapes, columns = 2))
    save(fig, OUT, f"pareto-front_{profile}")


# ── Per profile: every scenario at a glance ─────────────────────────────────

def plot_summary(profile, metric):
    """Mean RMS over seeds (hollow = no fit) with a ±1 std bar."""
    fig, ax = plt.subplots(figsize = (WIDTH, 2.4))
    offsets = (np.arange(len(VARIANTS)) - (len(VARIANTS) - 1) / 2) * 0.13
    for i, scenario in enumerate(SCENARIOS):
        for dx, label in zip(offsets, VARIANTS):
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
    finish(fig, (f"summary-{slug(metric)}_{profile}",), VARIANTS, dots = True)

# ── Per profile and scenario ────────────────────────────────────────────────

def plot_errors(profile, scenario, seed, group, suffix, spread = False):
    blind = lambda k, l: DEG(np.unwrap(series(l, profile, scenario, k, "blind")))
    corrected = lambda k, l: DEG(series(l, profile, scenario, k, "corrected"))
    timeseries(profile, scenario, seed, GROUPS[group], blind, "Blind Axis (°)",
               f"blind-axis_{group}{suffix}", spread, zero = True)
    timeseries(profile, scenario, seed, GROUPS[group], corrected, "Corrected Axes (°)",
               f"corrected-axes_{group}{suffix}", spread, bottom = 0)


def plot_euler(profile, scenario, seed, group, suffix, spread = False, wide = False):
    """One file per axis, no title; samples near gimbal lock left out."""
    for column, axis in enumerate(("Roll", "Pitch", "Yaw")):
        def fetch(k, label, column = column):
            error = DEG(series(label, profile, scenario, k, "euler")[:, column])
            hidden = series(label, profile, scenario, k, "gimbal").astype(bool)
            if wide:
                hidden |= np.abs(true_pitch(profile, scenario, k)) > np.radians(WIDE_MASK)
            return np.where(hidden, np.nan, error)
        timeseries(profile, scenario, seed, GROUPS[group], fetch, f"{axis} Error (°)",
                   f"{axis.lower()}_{group}{suffix}", spread, zero = True)


def plot_gate(profile, scenario, seed, group, suffix, spread = False):
    """Offset confidence kappa (gated variant), and the bias error, gate vs none."""
    kappa = lambda k, l: diagnostics(l, profile, scenario, k)["kappa"]
    bias = lambda k, l: DEG(np.linalg.norm(series(l, profile, scenario, k, "bias_error"), axis = 1))
    gated = [k for k in GATES[group] if "gate" in k]
    timeseries(profile, scenario, seed, gated, kappa, r"Confidence $\kappa$",
               f"confidence_{group}{suffix}", spread, bottom = 0, top = 1.05)
    timeseries(profile, scenario, seed, GATES[group], bias, "Bias Error (°/s)",
               f"bias-error_{group}{suffix}", spread, bottom = 0)


def plot_offset_error(profile, scenario, seed, suffix, spread = False):
    """|fitted - true offset| (µT): what the hard-iron fit buys."""
    error = lambda k, l: np.linalg.norm(
        diagnostics(l, profile, scenario, k)["c_hat"] - true_offset(profile, scenario, k), axis = 1)
    timeseries(profile, scenario, seed, ["aacf", "aacf-no-fit"], error, "Offset Error (µT)",
               f"offset-error{suffix}", spread, bottom = 0)


def plot_trust(profile, scenario, seed):
    """Trust tau and its two checks (smoothed, and exact_*: raw), and the
    total error with and without trust."""
    d = diagnostics("aacf", profile, scenario, seed)
    params = report("aacf", profile, scenario, seed)["params"]
    second = round(1.0 / (d["t"][1] - d["t"][0]))                # samples in 1 s
    checks = (("e_cons", params["s_cons"], r"$e_{\mathrm{cons}}$", r"$s_{\mathrm{cons}}$"),
              ("e_mag", params["s_mag"], r"$e_{\mathrm{mag}}$", r"$s_{\mathrm{mag}}$"))

    def trace(ax, y, colour, smoothed):
        if smoothed:
            ax.plot(*thin(d["t"], y), color = colour, alpha = 0.25, lw = 0.6)
            y = smooth(y, second)
        ax.plot(*thin(d["t"], y), color = colour)

    for prefix, smoothed in (("", True), ("exact_", False)):
        fig, ax = plt.subplots(figsize = (WIDTH, HEIGHT))
        trace(ax, d["tau"], COLORS["tau"], smoothed)
        disturbances(ax, windows(profile, scenario, seed))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(r"Trust $\tau$")
        ax.set_xlabel(TIME)
        finish(fig, (profile, scenario, f"{prefix}trust"))

        fig, ax = plt.subplots(figsize = (WIDTH, HEIGHT))
        entries = []
        for key, tolerance, check, limit in checks:
            trace(ax, d[key], COLORS[key], smoothed)
            ax.axhline(tolerance, color = COLORS[key], ls = ":", lw = 0.8)
            entries += [(Line2D([], [], color = COLORS[key]), check),
                        (Line2D([], [], color = COLORS[key], ls = ":", lw = 0.8), limit)]
        disturbances(ax, windows(profile, scenario, seed))
        ax.set_yscale("log")
        ax.set_ylabel("Relative Error")
        ax.set_xlabel(TIME)
        finish(fig, (profile, scenario, f"{prefix}relative-error"), entries = entries)

    total = lambda k, l: DEG(series(l, profile, scenario, k, "total"))
    timeseries(profile, scenario, seed, ["aacf", "aacf-trust-1"], total, "Total Error (°)",
               "total-error", bottom = 0)


# ── Main ────────────────────────────────────────────────────────────────────

PLOTS = {   # name: (short flag, help)
    "pareto":  ("-P", "Pareto charts and fronts, one per profile"),
    "summary": ("-S", "blind / corrected RMS per scenario, one per profile"),
    "errors":  ("-E", "blind and corrected axes over time"),
    "euler":   ("-R", "roll, pitch and yaw errors over time"),
    "gate":    ("-G", "offset confidence and bias error over time"),
    "offset":  ("-O", "hard-iron offset error over time"),
    "trust":   ("-T", "trust, its checks and the total error over time"),
}


def chosen():
    """The plot families asked for on the command line."""
    parser = argparse.ArgumentParser(description = "AACF ablation plots -> plots/ablations/")
    parser.add_argument("-A", "--all", action = "store_true", help = "every plot below")
    for family, (flag, text) in PLOTS.items():
        parser.add_argument(flag, f"--{family}", action = "store_true", help = text)
    args = parser.parse_args()
    picked = {family for family in PLOTS if args.all or getattr(args, family)}
    if not picked:
        parser.print_help()
        raise SystemExit(1)
    return picked


if __name__ == "__main__":
    plots = chosen()
    profiles = [p for p in PROFILES if any(seeds("aacf", p, s) for s in SCENARIOS)]
    for profile in profiles:
        if "summary" in plots:
            for metric in ("Blind Axis", "Corrected Axes"):
                plot_summary(profile, metric)
        if plots & {"errors", "euler", "gate", "offset", "trust"}:
            for scenario in SCENARIOS:
                if not seeds("aacf", profile, scenario):
                    continue
                seed = median_seed(profile, scenario)
                for suffix, options in ALTERNATIVES.items():
                    for group in GROUPS:
                        if "errors" in plots:
                            plot_errors(profile, scenario, seed, group, suffix, **options)
                        if "euler" in plots:
                            plot_euler(profile, scenario, seed, group, suffix, **options)
                        if "gate" in plots:
                            plot_gate(profile, scenario, seed, group, suffix, **options)
                    if "offset" in plots:
                        plot_offset_error(profile, scenario, seed, suffix, **options)
                if "euler" in plots:
                    for group in GROUPS:
                        plot_euler(profile, scenario, seed, group, "_wide-mask", wide = True)
                if "trust" in plots:
                    plot_trust(profile, scenario, seed)
                series.cache_clear()
                diagnostics.cache_clear()
        if "pareto" in plots:
            plot_pareto(profile)
            plot_front(profile)
            plot_front(profile, everyone = True)
            plot_pareto_front(profile)