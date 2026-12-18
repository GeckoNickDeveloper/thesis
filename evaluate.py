"""Stage 2: score every filter on every saved run (warm start, synced sensors).

    results/<filter>/<profile>/<scenario>/seed_<n>.json         emendo report
    results/<filter>/<profile>/<scenario>/seed_<n>.series.zip   emendo series
    results/<filter>/<profile>/<scenario>/seed_<n>.diag.npz     AACF only
"""
import json
from pathlib import Path

import numpy as np
from emendo.bench import Warm, evaluate, load_run

from filters import (AACF, EKF, SAAM, Calibration, Complementary, Madgwick,
                     Mahony)

BETA_MAX = np.deg2rad(10.0)      # rad/s, when the profile declares no bias_limit
INIT_ERROR = 0.25                # init errors: this fraction of the sample noise
P0_ATTITUDE = 1e-3               # rad, EKF: the warm start is the truth
BETA_MADGWICK = 0.041            # rad/s, Madgwick (2010), MARG experiments

S_ACC = 0.1                      # adaptive accel trust: half at |a| = 1.1 g
SIGMA_EXT = 0.5                  # m/s², EKF-adaptive: expected linear accel
SIGMA_MAG_EXT = 5.0              # µT, EKF-adaptive: expected magnetic error


def noise_density(sensor, kind):
    """A noise process's density as declared (0 if absent)."""
    noises = [sensor["noise"]] if "noise" in sensor else sensor["noises"]
    return next((n["density"] for n in noises if n["kind"] == kind), 0.0)


def white_density(sensor):
    return noise_density(sensor, "white")


def two_sided(density):
    """emendo densities are one-sided (sigma = d sqrt(f/2)); the continuous-time
    (IEEE) density the filters' formulas assume is d / sqrt(2)."""
    return density / np.sqrt(2)


# ── Profile ─────────────────────────────────────────────────────────────────

# def white_density(sensor):
#     """The sensor's white-noise density (0 if it declares none)."""
#     noises = [sensor["noise"]] if "noise" in sensor else sensor["noises"]
#     return next((n["density"] for n in noises if n["kind"] == "white"), 0.0)


def rate(profile, sensor):
    config = profile["config"]
    return config["sampling"]["frequency"] / config[sensor].get("decimation", 1)


def sigma(profile, sensor):
    """Per-sample noise std, emendo's convention: density * sqrt(f / 2)."""
    return white_density(profile["config"][sensor]) * np.sqrt(rate(profile, sensor) / 2)


# ── Per run: calibration and initial errors, shared by every filter ─────────

def calibration(run, profile):
    arrays, metadata = run.arrays, run.metadata
    rest = (metadata.get("rest_stillness") or {}).get("before") or {}
    i = np.searchsorted(arrays["t_reference"], rest.get("seconds", 0.0))
    h = arrays["hard_iron"][i] if "hard_iron" in arrays else np.zeros(3)
    b = arrays["gyro_bias_ref"][i] if "gyro_bias_ref" in arrays else np.zeros(3)

    soft_iron = profile["config"]["magnetometer"].get("soft_iron", np.eye(3))
    W = np.linalg.inv(np.array(soft_iron))
    rng = np.random.default_rng(metadata["seed"])
    return Calibration(
        W = W,
        c0 = W @ h + rng.normal(0, INIT_ERROR * sigma(profile, "magnetometer"), 3),
        beta0 = b + rng.normal(0, INIT_ERROR * sigma(profile, "gyroscope"), 3))


# ── Filters, tuned from the profile ─────────────────────────────────────────

def filters(run, profile, cal):
    gyro = profile["config"]["gyroscope"]
    r0 = np.linalg.norm(run.metadata["magnetic_reference"])
    g = run.metadata["gravity_magnitude"]
    s_m, s_g = sigma(profile, "magnetometer"), sigma(profile, "gyroscope")
    n_g = two_sided(white_density(gyro))                     # rad/s/sqrt(Hz)
    drift = np.max(np.abs(gyro.get("bias_drift", [0.0])))    # rad/s², linear
    duration = run.arrays["t_reference"][-1]
    # Bias random walk for the EKF: the rate random walk K (make_profiles:
    # brown density = K / 2pi), plus the linear drift seen as a random walk
    # reaching the same change over the run, drift * T = sigma_b * sqrt(T)
    rrw = 2 * np.pi * noise_density(gyro, "brown")
    bias_walk = np.hypot(rrw, drift * np.sqrt(duration))

    # AACF tuning rules (spec, Tuning), two-sided gyro density
    T_alpha = (s_m / r0) * np.sqrt(1 / rate(profile, "magnetometer")) / n_g
    T_beta = 10 * T_alpha
    aacf = dict(s_mag = 0.1, s_cons = 4 * np.sqrt(6) * s_m / r0, T_tau = 1.5,
                T_alpha = T_alpha, T_beta = T_beta, T_c = 90.0,
                beta_max = gyro.get("bias_limit", BETA_MAX), calibration = cal)
    # Mahony from the gain mapping, eq. (29)
    mahony = dict(k_p = 1 / T_alpha, k_i = 1 / (T_alpha * T_beta),
                  calibration = cal)
    s_a = sigma(profile, "accelerometer")
    ekf = dict(gyro_noise = n_g, bias_noise = bias_walk,
               mag_noise = s_m / r0, p0_attitude = P0_ATTITUDE,
               p0_bias = INIT_ERROR * s_g, calibration = cal)
    madgwick = dict(beta = BETA_MADGWICK, zeta = np.sqrt(3 / 4) * drift,
                    calibration = cal)

    return {
        # Ablations ─────────────────────────────────────────────────
        "aacf":                AACF(**aacf),
        "aacf-trust-1":        AACF(**aacf, trust = False),
        "aacf-no-fit":         AACF(**aacf, fit = False),
        "aacf-gate":           AACF(**aacf, bias_gate = True),
        "aacf-gate-no-fit":    AACF(**aacf, bias_gate = True, fit = False),
        "aacf-trust-1-no-fit": AACF(**aacf, trust = False, fit = False),
        # Mahony ────────────────────────────────────────────────────
        "mahony":              Mahony(**mahony),
        "mahony-no-acc":       Mahony(**mahony, use_accel = False),
        "mahony-no-mag":       Mahony(**mahony, use_mag = False),
        "gyro-only":           Mahony(**mahony, use_accel = False, use_mag = False),
        # Comparison (paper) ────────────────────────────────────────
        "ekf":                 EKF(**ekf, accel_noise = s_a / g),
        "madgwick":            Madgwick(**madgwick),
        "complementary":       Complementary(k = 1 / T_alpha, calibration = cal),
        "saam":                SAAM(calibration = cal),
        # Comparison (real usage) ───────────────────────────────────
        "mahony-adaptive":     Mahony(**mahony, s_acc = S_ACC),
        "madgwick-adaptive":   Madgwick(**madgwick, s_acc = S_ACC),
        "ekf-adaptive":        EKF(**{**ekf, "mag_noise": np.hypot(s_m, SIGMA_MAG_EXT) / r0},
                                   accel_noise = np.hypot(s_a, SIGMA_EXT) / g,
                                   s_acc = S_ACC),
        "complementary-adaptive": Complementary(k = 1 / T_alpha, s_acc = S_ACC,
                                                calibration = cal),
    }

# ── Main ────────────────────────────────────────────────────────────────────

for path in sorted(Path("runs").glob("*/*/seed_*.zip")):
    profile_name, scenario_name, seed = path.parts[-3], path.parts[-2], path.stem
    run = load_run(path)
    profile = json.loads(Path("studio/profiles", f"{profile_name}.json").read_text())
    cal = calibration(run, profile)

    for label, estimator in filters(run, profile, cal).items():
        out = Path("results", label, profile_name, scenario_name, seed)
        if out.with_suffix(".json").exists():
            continue
        result = evaluate({label: estimator}, run, start = Warm(), missing = "skip")
        result.save(out)
        if isinstance(estimator, AACF):
            np.savez(out.with_suffix(".diag.npz"), t = result.t,
                     **estimator.diagnostics())