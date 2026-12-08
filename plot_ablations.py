"""AACF ablation plots -> plots/ablations/.

    default.pdf                      which variant should be the default
    summary_<profile>.pdf            blind / corrected RMS, every scenario
    <profile>/<scenario>/errors.pdf  blind and corrected error over time
    <profile>/<scenario>/roll.pdf, pitch.pdf, yaw.pdf   (no title)
    <profile>/<scenario>/trust.pdf   trust, its two checks, aacf vs trust = 1
    <profile>/<scenario>/hard_iron.pdf   offset fit vs the true offset
    <profile>/<scenario>/gate.pdf    offset confidence and bias error

Time series use each pair's median seed (by aacf total RMS); grey bands are
the dipole windows. Variants: hue = mode, line style / marker fill = fit.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_kit import (AQUA, BLUE, INK, MUTED, ORANGE, PROFILES, SCENARIOS,
                      WIDTH, diagnostics, median_seed, report, run, save,
                      seeds, series, shade, start, thin)

OUT = "ablations"
VARIANTS = {                        # label: (colour, line style)
    "aacf":                (BLUE, "-"),
    "aacf-no-fit":         (BLUE, "--"),
    "aacf-trust-1":        (ORANGE, "-"),
    "aacf-trust-1-no-fit": (ORANGE, "--"),
    "aacf-gate":           (AQUA, "-"),
    "aacf-gate-no-fit":    (AQUA, "--"),
}
METRICS = {"total": "total", "blind": "blind_axis", "corrected": "corrected_axes"}
DEG = np.degrees


def legend(fig, labels = VARIANTS, columns = 3):
    handles = [Line2D([], [], color = VARIANTS[k][0], ls = VARIANTS[k][1]) for k in labels]
    fig.legend(handles, labels, loc = "lower center", ncol = columns,
               bbox_to_anchor = (0.5, 1.0))


def available(profile, scenario):
    """Variants with results for this pair, and the seeds they all share."""
    labels = [k for k in VARIANTS if seeds(k, profile, scenario)]
    common = set.intersection(*(set(seeds(k, profile, scenario)) for k in labels))
    return labels, sorted(common)


# ── Deciding the default ────────────────────────────────────────────────────

def plot_default(profiles):
    """Each variant's RMS divided by aacf's on the same run, all scenarios and
    seeds: below 1 the variant is better. Text: share of runs it wins."""
    others = [k for k in VARIANTS if k != "aacf"]
    fig, axes = plt.subplots(len(profiles), 3, figsize = (WIDTH, 2.1 * len(profiles)),
                             sharey = True, squeeze = False)
    for row, profile in zip(axes, profiles):
        for ax, (name, key) in zip(row, METRICS.items()):
            ratios = []
            for label in others:
                r = []
                for scenario in SCENARIOS:
                    for s in set(seeds("aacf", profile, scenario)) & set(seeds(label, profile, scenario)):
                        r.append(report(label, profile, scenario, s)[key]["rms"]
                                 / report("aacf", profile, scenario, s)[key]["rms"])
                ratios.append(np.log2(r) if r else np.array([np.nan]))
            x = np.arange(len(others))
            parts = ax.violinplot([v[np.isfinite(v)] if np.isfinite(v).any() else [0.0]
                                   for v in ratios], x, widths = 0.8,
                                  showextrema = False, showmedians = True)
            for body, label in zip(parts["bodies"], others):
                body.set_facecolor(VARIANTS[label][0])
                body.set_edgecolor(VARIANTS[label][0])
                body.set_alpha(0.35)
            parts["cmedians"].set_color(INK)
            rng = np.random.default_rng(0)
            for i, (v, label) in enumerate(zip(ratios, others)):
                ax.plot(i + rng.uniform(-0.12, 0.12, v.size), v, ".", ms = 2.5,
                        color = VARIANTS[label][0], alpha = 0.7)
                if np.isfinite(v).any():
                    ax.annotate(f"{np.mean(v < 0):.0%}", (i, 1), xycoords = ("data", "axes fraction"),
                                ha = "center", va = "bottom", fontsize = 6.5, color = MUTED)
            ax.axhline(0, color = INK, lw = 0.8)
            ax.set_xticks(x, [k.removeprefix("aacf-") for k in others], rotation = 30, ha = "right")
        row[0].set_ylabel(f"{profile}\nRMS ÷ RMS of aacf")
    for ax, name in zip(axes[-1], METRICS):
        ax.set_xlabel(f"{name} error")
    top = max(1, int(np.ceil(np.nanmax(np.abs(axes[0, 0].get_ylim())))))
    ticks = np.arange(-top, top + 1, 1 if top <= 3 else 2)
    axes[0, 0].set_yticks(ticks, [f"×{2.0 ** t:g}" if t >= 0 else f"÷{2.0 ** -t:g}" for t in ticks])
    fig.tight_layout()
    save(fig, OUT, "default")


# ── Per profile: all scenarios at a glance ──────────────────────────────────

def plot_summary(profile):
    """Blind / corrected RMS per scenario: seeds as small dots, mean as a
    large marker (hollow = no fit)."""
    labels = list(VARIANTS)
    fig, axes = plt.subplots(1, 2, figsize = (WIDTH, 2.6))
    for ax, name in zip(axes, ("blind", "corrected")):
        for i, scenario in enumerate(SCENARIOS):
            for j, label in enumerate(labels):
                found = seeds(label, profile, scenario)
                if not found:
                    continue
                values = [report(label, profile, scenario, s)[METRICS[name]]["rms"] for s in found]
                colour, style = VARIANTS[label]
                x = i + (j - (len(labels) - 1) / 2) * 0.12
                ax.plot([x] * len(values), values, ".", ms = 2.5, color = colour, alpha = 0.5)
                ax.plot(x, np.mean(values), "o", ms = 4.5, mec = colour, mew = 1.0,
                        mfc = colour if style == "-" else "white")
        ax.set_xticks(range(len(SCENARIOS)),
                      [s.replace("-disturbed", "\n+ magnets") for s in SCENARIOS],
                      rotation = 30, ha = "right")
        ax.set_ylabel(f"{name} RMS (°)")
        ax.set_ylim(bottom = 0)
    handles = [Line2D([], [], ls = "", marker = "o", ms = 4.5, mec = VARIANTS[k][0],
                      mfc = VARIANTS[k][0] if VARIANTS[k][1] == "-" else "white")
               for k in labels]
    fig.legend(handles, labels, loc = "lower center", ncol = 3, bbox_to_anchor = (0.5, 1.0))
    fig.tight_layout()
    save(fig, OUT, f"summary_{profile}")


# ── Per profile and scenario: one representative run ───────────────────────

def plot_errors(profile, scenario, seed, labels):
    fig, axes = plt.subplots(2, 1, figsize = (WIDTH, 3.6), sharex = True)
    for label in labels:
        s = series(label, profile, scenario, seed)
        colour, style = VARIANTS[label]
        for ax, name in zip(axes, ("blind", "corrected")):
            y = np.unwrap(s[name]) if name == "blind" else s[name]   # no ±180° jumps
            t, y = thin(s["t"], DEG(y))
            ax.plot(t, y, color = colour, ls = style)
    for ax, name in zip(axes, ("blind axis (°)", "corrected axes (°)")):
        shade(ax, s["windows"].get("dipole", []))
        ax.set_ylabel(name)
    axes[0].axhline(0, color = MUTED, lw = 0.6)
    axes[1].set_xlabel("time since start (s)")
    legend(fig, labels)
    fig.tight_layout()
    save(fig, OUT, profile, scenario, "errors")


def plot_euler(profile, scenario, seed, labels):
    """One figure per axis, no title; samples near gimbal lock left out."""
    for column, axis in enumerate(("roll", "pitch", "yaw")):
        fig, ax = plt.subplots(figsize = (WIDTH, 2.0))
        for label in labels:
            s = series(label, profile, scenario, seed)
            error = DEG(s["euler"][:, column]).copy()
            error[s["gimbal"].astype(bool)] = np.nan
            t, y = thin(s["t"], error)
            ax.plot(t, y, color = VARIANTS[label][0], ls = VARIANTS[label][1])
        shade(ax, s["windows"].get("dipole", []))
        ax.axhline(0, color = MUTED, lw = 0.6)
        ax.set_ylabel(f"{axis} error (°)")
        ax.set_xlabel("time since start (s)")
        legend(fig, labels)
        fig.tight_layout()
        save(fig, OUT, profile, scenario, axis)


def plot_trust(profile, scenario, seed):
    """Trust tau, the two checks against their tolerances, and what trust buys."""
    d = diagnostics("aacf", profile, scenario, seed)
    params = report("aacf", profile, scenario, seed)["params"]
    windows = series("aacf", profile, scenario, seed)["windows"].get("dipole", [])
    fig, axes = plt.subplots(3, 1, figsize = (WIDTH, 4.6), sharex = True)
    axes[0].plot(*thin(d["t"], d["tau"]), color = BLUE)
    axes[0].set_ylabel("trust τ")
    axes[0].set_ylim(0, 1.05)
    for key, tolerance, colour in (("e_cons", params["s_cons"], BLUE),
                                   ("e_mag", params["s_mag"], ORANGE)):
        axes[1].plot(*thin(d["t"], d[key]), color = colour, label = key)
        axes[1].axhline(tolerance, color = colour, ls = ":", lw = 0.8)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("relative error")
    axes[1].legend(loc = "lower right", ncol = 2, bbox_to_anchor = (1.0, 1.0))
    for label in ("aacf", "aacf-trust-1"):
        s = series(label, profile, scenario, seed)
        axes[2].plot(*thin(s["t"], DEG(s["total"])), color = VARIANTS[label][0], label = label)
    axes[2].set_ylabel("total error (°)")
    axes[2].legend(loc = "upper left", ncol = 2)
    axes[2].set_xlabel("time since start (s)")
    for ax in axes:
        shade(ax, windows)
    fig.tight_layout()
    save(fig, OUT, profile, scenario, "trust")


def plot_hard_iron(profile, scenario, seed, labels):
    """The fitted offset vs the true one (W h, soft-iron-corrected, µT)."""
    arrays = run(profile, scenario, seed).arrays
    W = np.array(report("aacf", profile, scenario, seed)["params"]["W"])
    fig, axes = plt.subplots(3, 1, figsize = (WIDTH, 4.2), sharex = True)
    fitted = [k for k in labels if "no-fit" not in k]
    for label, width in zip(fitted, (2.4, 1.5, 0.8)):          # identical fits
        d = diagnostics(label, profile, scenario, seed)        # stay visible
        for i, ax in enumerate(axes):
            ax.plot(*thin(d["t"], d["c_hat"][:, i]), color = VARIANTS[label][0],
                    lw = width, label = label)
    t = d["t"] + start("aacf", profile, scenario, seed)
    if "hard_iron" in arrays:
        h = arrays["hard_iron"]
        true = W @ np.array([np.interp(t, arrays["t_reference"], h[:, i]) for i in range(3)])
    else:
        true = np.zeros((3, t.size))
    for i, (ax, axis) in enumerate(zip(axes, "xyz")):
        ax.plot(*thin(d["t"], true[i]), color = INK, lw = 1.6, alpha = 0.35, label = "true", zorder = 1)
        ax.set_ylabel(f"offset {axis} (µT)")
    axes[0].legend(loc = "lower center", ncol = 4, bbox_to_anchor = (0.5, 1.0))
    axes[2].set_xlabel("time since start (s)")
    fig.tight_layout()
    save(fig, OUT, profile, scenario, "hard_iron")


def plot_gate(profile, scenario, seed, labels):
    """Offset confidence kappa, and the bias error it is meant to reduce."""
    gated = [k for k in labels if "gate" in k]
    compare = [k for k in ("aacf", "aacf-no-fit", *gated) if k in labels]
    fig, axes = plt.subplots(2, 1, figsize = (WIDTH, 3.4), sharex = True)
    for label in gated:
        d = diagnostics(label, profile, scenario, seed)
        axes[0].plot(*thin(d["t"], d["kappa"]), color = VARIANTS[label][0], ls = VARIANTS[label][1])
    axes[0].set_ylabel("confidence κ")
    axes[0].set_ylim(0, 1.05)
    for label in compare:
        s = series(label, profile, scenario, seed)
        error = DEG(np.linalg.norm(s["bias_error"], axis = 1))
        axes[1].plot(*thin(s["t"], error), color = VARIANTS[label][0], ls = VARIANTS[label][1])
    axes[1].set_ylabel("bias error (°/s)")
    axes[1].set_xlabel("time since start (s)")
    legend(fig, compare, columns = len(compare))
    fig.tight_layout()
    save(fig, OUT, profile, scenario, "gate")


# ── Main ────────────────────────────────────────────────────────────────────

profiles = [p for p in PROFILES if any(seeds("aacf", p, s) for s in SCENARIOS)]
for profile in profiles:
    plot_summary(profile)
    for scenario in SCENARIOS:
        labels, common = available(profile, scenario)
        if "aacf" not in labels or not common:
            continue
        seed = median_seed(profile, scenario)
        plot_errors(profile, scenario, seed, labels)
        plot_euler(profile, scenario, seed, labels)
        plot_trust(profile, scenario, seed)
        plot_hard_iron(profile, scenario, seed, labels)
        plot_gate(profile, scenario, seed, labels)
plot_default(profiles)