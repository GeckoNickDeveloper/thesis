"""Write the three instrument profiles to studio/profiles/<name>.json.

Synced sensors (no decimation), oversampling 4 with the anti-alias filter on,
identity soft iron. Gyro noise = white (ARW) + pink (bias instability) +
brown (rate random walk); pink and brown are given at f_ref = 1 Hz:
    pink  density = B / sqrt(2 pi),  B = bias instability (rad/s)
    brown density = K / (2 pi),      K = rate random walk (rad/s/sqrt(s))
Gyro bias drift (thermal, linear in emendo): the bias temperature coefficient
times a DELTA_T change spread over FLIGHT seconds, along a fixed axis pattern.
"""
import json
from pathlib import Path

import numpy as np
from emendo.profiles import ProfileSerializer

DEG = np.pi / 180
HOUR = 3600.0
G = 9.80665
DELTA_T = 10.0                          # °C, sensor temperature change in flight
FLIGHT = 760.0                          # s, the longest scenario
PATTERN = np.array([1.0, -0.5, 0.75])   # drift direction per axis (max = 1)


def profile(name, frequency, *, gyro_white, bias_instability, rate_walk,
            gyro_bias, tco, gyro_limit, accel_white, accel_bias,
            mag_white, mag_range, bits):
    """`tco`: gyro bias temperature coefficient (°/s/°C)."""
    gyro_drift = (tco * DEG * DELTA_T / FLIGHT * PATTERN).tolist()   # rad/s²
    return {
        "schema_version": 1,
        "name": name,
        "version": "1",
        "config": {
            "sampling": {"frequency": frequency, "oversampling": 4,
                         "aliasing": False, "filter_order": 4},
            "accelerometer": {
                "noise": {"kind": "white", "density": accel_white},
                "bias": accel_bias,
                "saturation": 16 * G, "quantisation_bits": bits},
            "gyroscope": {
                "noises": [
                    {"kind": "white", "density": gyro_white},
                    {"kind": "pink", "density": bias_instability / np.sqrt(2 * np.pi),
                     "f_ref": 1.0, "f_low": 1e-3},
                    {"kind": "brown", "density": rate_walk / (2 * np.pi),
                     "f_ref": 1.0, "f_low": 1e-3}],
                "bias": gyro_bias, "bias_drift": gyro_drift,
                "bias_limit": gyro_limit,
                "saturation": 2000 * DEG, "quantisation_bits": bits},
            "magnetometer": {
                "noise": {"kind": "white", "density": mag_white},
                "soft_iron": np.eye(3).tolist(),
                "saturation": mag_range, "quantisation_bits": bits},
        },
    }


PROFILES = [
    profile("consumer-grade", 50.0,
            gyro_white = 1.7e-4,
            bias_instability = 10 * DEG / HOUR,
            rate_walk = 30 * DEG / HOUR / np.sqrt(HOUR),
            gyro_bias = [0.02, -0.015, 0.01],
            tco = 0.02, gyro_limit = 0.05,
            accel_white = 2.9e-3, accel_bias = [0.2, -0.15, 0.25],
            mag_white = 0.08, mag_range = 1600.0, bits = 16),
    profile("industrial-grade", 100.0,
            gyro_white = 8.7e-5,
            bias_instability = 3 * DEG / HOUR,
            rate_walk = 5 * DEG / HOUR / np.sqrt(HOUR),
            gyro_bias = [3.5e-3, -2.5e-3, 3e-3],
            tco = 0.0025, gyro_limit = 0.01,
            accel_white = 5.9e-4, accel_bias = [0.03, -0.02, 0.025],
            mag_white = 0.03, mag_range = 800.0, bits = 20),
    profile("military-grade", 200.0,
            gyro_white = 1.5e-5,
            bias_instability = 0.3 * DEG / HOUR,
            rate_walk = 0.5 * DEG / HOUR / np.sqrt(HOUR),
            gyro_bias = [2.5e-5, -2e-5, 1.5e-5],
            tco = 4e-5, gyro_limit = 1e-4,
            accel_white = 2e-4, accel_bias = [0.002, -0.0015, 0.002],
            mag_white = 0.01, mag_range = 100.0, bits = 24),
]

folder = Path("studio", "profiles")
folder.mkdir(parents = True, exist_ok = True)
for data in PROFILES:
    ProfileSerializer.from_dict(data, source = data["name"])     # validate
    (folder / f"{data['name']}.json").write_text(json.dumps(data, indent = 2))