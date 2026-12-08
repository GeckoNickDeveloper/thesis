"""Shared helpers for the three scenario scripts."""
import json
import warnings
from pathlib import Path

import numpy as np
from emendo.bench import truth
from emendo.scenarios import ScenarioSerializer
from emendo.sensors.generators import Dipole

ANCHOR = [43.8436, 13.0194, 10.0]       # Fano (IT): lat deg, lon deg, alt m
DATE = 2027.0                           # 2027-01-01 00:00
REST = 5.0                              # s, before the motion
DT = 0.01                               # s, integration step
KEY_DT = 0.25                           # s, keyframe spacing
G = 9.80665
FOLDER = Path("studio", "scenarios")
CHECK_PROFILE = Path("studio", "profiles", "consumer-grade.json")  # limits only


class Plan:
    """Smooth rate profiles on named channels, laid out one after another."""

    def __init__(self):
        self.t, self.steps, self.marks = 0.0, [], {}

    def do(self, channel, total, duration, *, wait = True, edge = 1.0, delay = 0.0):
        """Change `channel` by `total` over `duration` s, `delay` s from now."""
        self.steps.append((channel, self.t + delay, duration, total,
                           min(edge, duration / 2)))
        if wait:
            self.t += duration
        return self

    def hold(self, duration):
        self.t += duration
        return self

    def mark(self, name):
        self.marks[name] = self.t
        return self

    def rate(self, channel, t):
        """d(channel)/dt on the grid t: plateaus with cosine edges."""
        out = np.zeros_like(t)
        for name, start, duration, total, edge in self.steps:
            if name != channel:
                continue
            tau = t - start
            w = np.clip(np.minimum(tau, duration - tau) / edge, 0, 1)
            w = np.where((tau >= 0) & (tau <= duration), (1 - np.cos(np.pi * w)) / 2, 0)
            out += total / (duration - edge) * w
        return out


def integral(rate):
    """Running integral on the DT grid (trapezoid), starting at 0."""
    return np.r_[0.0, np.cumsum((rate[1:] + rate[:-1]) / 2) * DT]


def grid(duration):
    """Dense time grid, its end rounded up to a whole keyframe step."""
    end = np.ceil(duration / KEY_DT) * KEY_DT
    return np.arange(round(end / DT) + 1) * DT


def keyframes(t, position, rotation):
    """Every KEY_DT: times, ENU positions, [roll, pitch, yaw] in degrees."""
    i = np.arange(0, t.size, round(KEY_DT / DT))
    with warnings.catch_warnings():         # gimbal lock: same rotation, fine
        warnings.simplefilter("ignore")
        rpy = rotation[i].as_euler("ZYX", degrees = True)[:, ::-1]
    return (np.round(t[i], 6).tolist(), np.round(position[i], 4).tolist(),
            np.round(rpy, 4).tolist())


def scenario(name, description, keys, hard_iron, limits, dipoles = ()):
    t, position, attitude = keys
    authored = {"anchor": ANCHOR, "date": DATE, "rest": {"before": REST},
                "position": {"t": t, "values": position},
                "attitude": {"t": t, "values": attitude},
                "hard_iron": hard_iron}
    if dipoles:
        authored["dipoles"] = list(dipoles)
    return {"schema_version": 1, "name": name, "description": description,
            "version": "1",
            "config": {"authored": authored, "kinematic": "quintic",
                       "attitude": "clamped_spline", "magnetic": "anchor",
                       "spline_order": 5},
            "limits": {**limits, "enforce": "reject"}}


def save(data):
    """Check the limits on the exact splines (reject), write, return |B_earth|."""
    run = truth(ScenarioSerializer.from_dict(data, source = data["name"]),
                CHECK_PROFILE, verbose = False)
    FOLDER.mkdir(parents = True, exist_ok = True)
    (FOLDER / f"{data['name']}.json").write_text(json.dumps(data, indent = 1))
    return float(np.linalg.norm(run.metadata["magnetic_reference"]))


def dipole(track, position, earth, fraction, offset, *, heading, dip,
           diameter, length):
    """A magnet at `position + offset` (ENU m) whose field peaks, along the
    whole `track` (N, 3), at `fraction` of the Earth field."""
    centre = np.asarray(position, dtype = float) + offset
    probe = Dipole(centre = centre, heading = heading, dip = dip,
                   diameter = diameter, length = length, intensity = 1.0,
                   enabled = True)
    gain = np.linalg.norm(probe.field(track[::10]), axis = 1).max()  # per µT
    return {"centre": np.round(centre, 3).tolist(), "heading": heading,
            "dip": dip, "diameter": diameter, "length": length,
            "intensity": round(fraction * earth / gain, 1), "enabled": True}