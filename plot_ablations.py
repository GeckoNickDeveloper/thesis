"""AACF ablation plots -> plots/ablations/, one panel per file.

    default-<metric>.pdf                        which variant should be the default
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
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from plot_kit import (COLORS, PROFILES, SCENARIOS, STYLE, WIDTH, diagnostics,
                      disturbances, draw, legend, marker, median_seed, name,
                      report, save, seeds, series, smooth, stack, thin,
                      true_offset, true_pitch)

OUT = "ablations"
GROUPS = {"fit": ["aacf", "aacf-trust-1", "aacf-gate"],
          "no-fit": ["aacf-no-fit", "aacf-trust-1-no-fit", "aacf-gate-no-fit"]}
GATES = {"fit": ["aacf", "aacf-gate"], "no-fit": ["aacf-no-fit", "aacf-gate-no-fit"]}
VARIANTS = ["aacf", "aacf-no-fit", "aacf-trust-1", "aacf-trust-1-no-fit",
            "aacf-gate", "aacf-gate-no-fit"]
METRICS = {"Total": "total", "Blind Axis": "blind_axis", "Corrected Axes": "corrected_axes"}
ALTERNATIVES = {"": {}, "_seeds": {"spread": True}}
WIDE_MASK = 75.0                    # deg of |pitch| hidden by the _wide-mask plots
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


def plot_default(profiles, metric):
    """The summary's layout with profiles on the x axis: each variant's RMS
    averaged over all scenarios; dot = mean over seeds, whisker = min-max
    over seeds; hollow = no fit."""
    key = METRICS[metric]
    fig, ax = plt.subplots(figsize = (WIDTH, 2.4))
    offsets = (np.arange(len(VARIANTS)) - (len(VARIANTS) - 1) / 2) * 0.13
    for i, profile in enumerate(profiles):
        for dx, label in zip(offsets, VARIANTS):
            v = [np.mean([report(label, profile, s, n)[key]["rms"] for s in SCENARIOS])
                 for n in shared_seeds([label], profile)]
            if not v:
                continue
            ax.plot([i + dx] * 2, [min(v), max(v)], color = STYLE[label]["color"], lw = 1.2)
            ax.plot(i + dx, np.mean(v), ls = "", **marker(label))
    for i in range(len(profiles) - 1):
        ax.axvline(i + 0.5, color = COLORS["axis"], lw = 0.5, alpha = 0.4)
    ax.grid(axis = "x", visible = False)
    ax.set_ylabel(f"Mean {metric} RMS (°)")
    ax.set_ylim(bottom = 0)
    ax.set_xticks(range(len(profiles)), [PROFILES[p] for p in profiles])
    finish(fig, (f"default-{slug(metric)}",), VARIANTS, dots = True)


def mean_rms(profile, key):
    """Each variant's RMS per scenario, averaged over the seeds all six
    share: {label: [RMS per scenario]}."""
    out = {k: [] for k in VARIANTS}
    for s in SCENARIOS:
        found = shared_seeds(VARIANTS, profile, [s])
        for k in VARIANTS:
            out[k].append(np.mean([report(k, profile, s, n)[key]["rms"] for n in found])
                          if found else np.nan)
    return out


def mean_ranks(profile, key):
    """Each variant's rank among all six (1 = lowest RMS) per scenario,
    averaged over the shared seeds: {label: [rank per scenario]}."""
    out = {k: [] for k in VARIANTS}
    for s in SCENARIOS:
        found = shared_seeds(VARIANTS, profile, [s])
        total = np.zeros(len(VARIANTS))
        for n in found:
            rms = [report(k, profile, s, n)[key]["rms"] for k in VARIANTS]
            total += np.argsort(np.argsort(rms)) + 1
        for k, r in zip(VARIANTS, total / len(found) if found else [np.nan] * len(VARIANTS)):
            out[k].append(r)
    return out


def hexagon(radius, labels, rings, ring_texts, scale, parts):
    """Hand-drawn hexagonal radar: one spoke per scenario (clockwise from the
    top), radius[label] per scenario, rings[-1] = the rim = best. The scale
    is written top-left."""
    rim, k = rings[-1], len(SCENARIOS)
    angles = np.pi / 2 - 2 * np.pi * np.arange(k) / k
    spoke = np.c_[np.cos(angles), np.sin(angles)]                 # unit vector per scenario
    close = lambda points: np.vstack([points, points[:1]])
    fig, ax = plt.subplots(figsize = (0.6 * WIDTH, 0.6 * WIDTH))
    ax.set_aspect("equal")
    ax.axis("off")
    for r, text in zip(rings, ring_texts):                        # hexagonal rings
        outer = r == rim
        ax.plot(*close(spoke * r).T, color = COLORS["axis"] if outer else COLORS["grid"],
                lw = 0.8 if outer else 0.6, zorder = 0)
        ax.text(-0.025 * rim, r, text, fontsize = 6.5, color = COLORS["axis"],
                ha = "right", va = "center")
    for u in spoke:                                               # spokes
        ax.plot(*np.c_[[0, 0], u * rim], color = COLORS["grid"], lw = 0.6, zorder = 0)
    for u, text in zip(spoke, SCENARIOS.values()):                # scenario names
        x, y = u * rim * 1.12
        ax.text(x, y, text, fontsize = 7,
                ha = "center" if abs(x) < 0.1 * rim else ("left" if x > 0 else "right"),
                va = "bottom" if y > 0.5 * rim else ("top" if y < -0.5 * rim else "center"))
    for label in labels:
        points = close(spoke * np.asarray(radius[label])[:, None])
        ax.plot(*points.T, color = STYLE[label]["color"], ls = STYLE[label]["ls"], lw = 1.2,
                marker = "o", ms = 3)
        ax.fill(*points.T, color = STYLE[label]["color"], alpha = 0.08, lw = 0)
    ax.text(-1.42 * rim, 1.32 * rim, scale, fontsize = 7, ha = "left", va = "top")
    ax.set_xlim(-1.42 * rim, 1.42 * rim)
    ax.set_ylim(-1.2 * rim, 1.32 * rim)
    finish(fig, parts, labels)


def plot_radar_rank(profile, metric, group):
    """Radius = rank among all six variants (outer ring = 1st = lowest RMS)."""
    ranks, n = mean_ranks(profile, METRICS[metric]), len(VARIANTS)
    ordinal = {1: "1st", 2: "2nd", 3: "3rd"}
    hexagon({k: n + 1 - np.array(ranks[k]) for k in GROUPS[group]}, GROUPS[group],
            range(1, n + 1), [ordinal.get(n + 1 - r, f"{n + 1 - r}th") for r in range(1, n + 1)],
            f"{metric} RMS:\nrank among the {n} variants\n(1st = lowest)",
            (f"radar-rank-{slug(metric)}_{group}_{profile}",))


def plot_radar_score(profile, metric, group):
    """Radius = best RMS on the scenario ÷ the variant's own RMS, in (0, 1]
    (outer ring = 1 = best; 0.5 = twice the best's error)."""
    rms = mean_rms(profile, METRICS[metric])
    best = np.nanmin([rms[k] for k in VARIANTS], axis = 0)
    rings = np.linspace(0.2, 1.0, 5)
    hexagon({k: best / np.array(rms[k]) for k in GROUPS[group]}, GROUPS[group],
            rings, [f"{r:.1f}" for r in rings],
            f"{metric} RMS:\nbest ÷ own\n(1 = best)",
            (f"radar-score-{slug(metric)}_{group}_{profile}",))


def plot_pareto(profile):
    """Blind vs corrected RMS, each averaged over all scenarios: dot = mean
    over seeds, whiskers = min-max over seeds, hollow = no fit; lower-left is
    better. The dashed line joins the Pareto front: the variants that no
    other variant beats on both errors at once."""
    fig, ax = plt.subplots(figsize = (WIDTH, 0.45 * WIDTH))
    points = {}
    for label in VARIANTS:
        found = shared_seeds([label], profile)
        if not found:
            continue
        blind, corrected = ([np.mean([report(label, profile, s, n)[key]["rms"] for s in SCENARIOS])
                             for n in found] for key in ("blind_axis", "corrected_axes"))
        x, y = np.mean(blind), np.mean(corrected)
        colour = STYLE[label]["color"]
        ax.plot([min(blind), max(blind)], [y, y], color = colour, lw = 1.0)
        ax.plot([x, x], [min(corrected), max(corrected)], color = colour, lw = 1.0)
        ax.plot(x, y, ls = "", **marker(label, 6))
        points[label] = (x, y)
    front = sorted(p for p in points.values()
                   if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in points.values()))
    ring = dict(color = COLORS["reference"], ls = "--", lw = 0.8, marker = "o", ms = 11,
                mfc = "none", mew = 0.8)
    ax.plot(*zip(*front), zorder = 0, **ring)                    # front, ringed
    top = np.max(list(points.values()), axis = 0)
    ax.set_xlim(0, top[0] * 1.08)
    ax.set_ylim(0, top[1] * 1.12)
    ax.text(0.01, 0.03, "↙ Better", transform = ax.transAxes, color = COLORS["axis"])
    ax.set_xlabel("Blind Axis RMS (°)")
    ax.set_ylabel("Corrected Axes RMS (°)")
    front_key = (Line2D([], [], **{**ring, "ms": 8}), "Pareto front")
    fig.tight_layout()
    legend(fig, VARIANTS, [front_key], dots = True, columns = 4)
    save(fig, OUT, f"pareto_{profile}")


# ── Per profile: every scenario at a glance ─────────────────────────────────

def plot_summary(profile, metric):
    """Mean RMS over seeds (hollow = no fit) with a min-max whisker."""
    fig, ax = plt.subplots(figsize = (WIDTH, 2.4))
    offsets = (np.arange(len(VARIANTS)) - (len(VARIANTS) - 1) / 2) * 0.13
    for i, scenario in enumerate(SCENARIOS):
        for dx, label in zip(offsets, VARIANTS):
            v = [report(label, profile, scenario, s)[METRICS[metric]]["rms"]
                 for s in seeds(label, profile, scenario)]
            if not v:
                continue
            ax.plot([i + dx] * 2, [min(v), max(v)], color = STYLE[label]["color"], lw = 1.2)
            ax.plot(i + dx, np.mean(v), ls = "", **marker(label))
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

profiles = [p for p in PROFILES if any(seeds("aacf", p, s) for s in SCENARIOS)]
for profile in profiles:
    for metric in ("Blind Axis", "Corrected Axes"):
        plot_summary(profile, metric)
    for scenario in SCENARIOS:
        if not seeds("aacf", profile, scenario):
            continue
        seed = median_seed(profile, scenario)
        for suffix, options in ALTERNATIVES.items():
            for group in GROUPS:
                plot_errors(profile, scenario, seed, group, suffix, **options)
                plot_euler(profile, scenario, seed, group, suffix, **options)
                plot_gate(profile, scenario, seed, group, suffix, **options)
            plot_offset_error(profile, scenario, seed, suffix, **options)
        for group in GROUPS:
            plot_euler(profile, scenario, seed, group, "_wide-mask", wide = True)
        plot_trust(profile, scenario, seed)
        series.cache_clear()
        diagnostics.cache_clear()

for metric in METRICS:
    plot_default(profiles, metric)
    for profile in profiles:
        plot_pareto(profile)
        for group in GROUPS:
            plot_radar_rank(profile, metric, group)
            plot_radar_score(profile, metric, group)