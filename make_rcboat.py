"""rcboat-river and rcboat-river-disturbed.

An RC boat leaves a dock on the south bank of a river flowing West, runs
upstream with gentle S-turns under a bridge, turns, runs downstream, drifts
with the engine idle (spinning slowly, pushed by a cross-current), ferry-
glides to the north bank, passes moored boats and a barge, and comes back to
dock. Ground velocity = water speed along the heading + river current + cross-
current. Waves (roll, pitch, heave), bow trim and heel in turns ride on top,
faded out at the dock.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from scenario_kit import Plan, dipole, grid, integral, keyframes, save, scenario

LIMITS = {"max_velocity": 4.0, "max_acceleration": 2.0,
          "max_angular_rate": np.radians(60.0)}


def sail(plan, duration):
    """Integrate the plan: time, ENU position, body attitude."""
    t = grid(duration)
    yaw_rate = np.radians(plan.rate("yaw", t))
    yaw = integral(yaw_rate)
    speed, current, drift, sea = (integral(plan.rate(c, t))
                                  for c in ("speed", "current", "drift", "sea"))
    velocity = np.c_[speed * np.cos(yaw) - current, speed * np.sin(yaw) + drift]
    wave = lambda amplitude, hz, phase = 0.0: amplitude * np.sin(2 * np.pi * hz * t + phase)
    position = np.c_[integral(velocity[:, 0]), integral(velocity[:, 1]),
                     sea * wave(0.08, 0.4)]                               # heave
    roll = sea * (wave(3.0, 0.55) + wave(1.5, 0.31, 1.0)) \
           - np.degrees(0.15 * speed * yaw_rate)                           # heel in
    nose_up = sea * wave(2.0, 0.45, 0.5) + 0.8 * speed                     # trim
    heading = np.degrees(yaw) + sea * wave(1.0, 0.2, 2.0)
    attitude = Rotation.from_euler("ZYX", np.c_[heading, -nose_up, roll],
                                   degrees = True)
    return t, position, attitude


p = Plan()
# Leave the dock: start the engine, steer out into the current
p.do("sea", 1.0, 30, wait = False).do("current", 1.0, 25, wait = False)
p.do("speed", 0.8, 4).do("yaw", 40, 6).hold(8).do("yaw", -40, 6)
p.do("speed", 2.2, 8)                                       # 3.0 through water
# Upstream with gentle S-turns, under the bridge
p.mark("upstream")
for turn in (12, -24, 24, -12):
    p.do("yaw", turn, 10).hold(15)
p.mark("bridge")
p.hold(30)
# Turn round (left) and run downstream, back under the bridge
p.do("speed", -1.0, 5).do("yaw", 180, 20).do("speed", 0.5, 5)  # 2.5
p.mark("downstream").hold(75)
# Engine idle: drift with the current, spinning, pushed by a cross-current
p.do("speed", -2.5, 8)
p.mark("drift")
p.do("yaw", 150, 40, wait = False).do("drift", 0.3, 10, wait = False).hold(40)
p.do("drift", -0.3, 10, wait = False).do("yaw", -150, 30)
# Engine on, turn upstream, ferry-glide to the north bank
p.do("speed", 2.0, 6).do("yaw", -180, 24).do("speed", 1.0, 6)   # 3.0
p.mark("ferry")
p.do("yaw", 20, 8).hold(20).do("yaw", -20, 8)
# Along the north bank, past moored boats, then a barge mid-river
p.mark("moored").hold(40)
p.do("yaw", -20, 8).hold(15).do("yaw", 20, 8)
p.mark("barge").hold(40)
# Turn round (right), downstream, cross to the south bank
p.do("speed", -1.0, 5).do("yaw", -180, 20).do("speed", 0.5, 5)  # 2.5
p.mark("buoy").hold(60)
# Cross back to the south bank, then dock alongside it out of the current
_, position, _ = sail(p, p.t)
p.do("yaw", 30, 10).hold(max(position[-1, 1] - 15, 0) / 1.25).do("yaw", -30, 10)
p.do("current", -1.0, 25, wait = False).do("sea", -1.0, 40, wait = False)
p.do("speed", -1.5, 10).hold(20).do("speed", -1.0, 10)
p.mark("docked").hold(8)

t, position, attitude = sail(p, p.t)
keys = keyframes(t, position, attitude)
T = t[-1]

# Throttle-linked hard iron (body µT, coarse): ~3 cruise, ~5 upstream;
# a pump switched on mid-run adds a lasting ~3 µT
m = p.marks
hard_iron = {"t": [0, 4, m["upstream"], m["downstream"], m["drift"] + 4,
                   m["ferry"], m["moored"], m["moored"] + 2, m["docked"], T],
             "values": [[0, 0, 0], [1, -0.5, 0.5], [3.5, -2, 2.5], [2, -1.2, 1.5],
                        [0.5, 0, 0.3], [3.5, -2, 2.5], [3.5, -2, 2.5],
                        [5.5, -0.5, 1], [2, 1.5, -1.5], [2, 1.5, -1.5]]}

earth = save(scenario("rcboat-river", "RC boat on a river, clean field",
                      keys, hard_iron, LIMITS))


def near(mark, after, fraction, offset, **shape):
    """A magnet `offset` (ENU m) from the boat `after` s past `mark`."""
    k = np.searchsorted(t, m[mark] + after)
    return dipole(position, position[k], earth, fraction, offset, **shape)


pier = dict(heading = 0.0, dip = 90.0, diameter = 1.5, length = 8.0)
dipoles = [                                                         # bridge piers:
    near("bridge", 0, 0.5, [0.0, -10.0, -3.0], **pier),             # both runs pass
    near("bridge", 0, 0.7, [0.0, 12.0, -3.0], **pier),              # between two
    near("bridge", 0, 0.6, [0.0, 36.0, -3.0], **pier),
    near("moored", 15, 0.4, [0.0, 5.0, 0.0], heading = 90.0, dip = 0.0,
         diameter = 1.2, length = 5.0),                             # moored boat
    near("barge", 20, 1.0, [0.0, -8.0, 0.0], heading = 90.0, dip = 0.0,
         diameter = 4.0, length = 10.0),                            # steel barge
    near("buoy", 30, 0.3, [0.0, 0.0, -3.0], heading = 0.0, dip = 80.0,
         diameter = 0.4, length = 1.0),                             # buoy anchor
]
save(scenario("rcboat-river-disturbed", "RC boat on a river, magnets",
              keys, hard_iron, LIMITS, dipoles))