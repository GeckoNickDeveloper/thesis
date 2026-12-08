"""rcplane-acrobatic and rcplane-acrobatic-disturbed.

An RC jet takes off, spirals up, flies a Cuban-8, a Pugachev's cobra, an
aileron roll, a Kulbit, an Immelmann, a split-S and a little detour, then
turns for home and lands. The path is flown with smooth commands in its own
frame (x along the velocity): roll, pull (nose up), turn (about world up),
speed; the body adds an angle of attack on top (cobra, Kulbit).
"""
import numpy as np
from scipy.spatial.transform import Rotation

from scenario_kit import (DT, G, Plan, dipole, grid, integral, keyframes,
                          save, scenario)

LIMITS = {"max_velocity": 110.0, "max_acceleration": 7 * G}
GLIDE = np.radians(6.0)                 # approach path angle
APPROACH_SPEED = 30.0                   # m/s


def fly(plan, duration):
    """Integrate the plan: time, ENU position, path frame, body attitude."""
    t = grid(duration)
    speed = integral(plan.rate("speed", t))
    alpha = np.radians(integral(plan.rate("alpha", t)))
    body = np.radians(np.c_[plan.rate("roll", t), -plan.rate("pull", t),
                            np.zeros_like(t)])     # FLU: nose up is -y
    turn = np.radians(plan.rate("turn", t))
    R, quats, position = Rotation.identity(), np.empty((t.size, 4)), np.zeros((t.size, 3))
    for k in range(t.size - 1):
        quats[k] = R.as_quat()
        position[k + 1] = position[k] + speed[k] * R.apply([1.0, 0, 0]) * DT
        R = R * Rotation.from_rotvec((body[k] + R.inv().apply([0, 0, turn[k]])) * DT)
    quats[-1] = R.as_quat()
    path = Rotation.from_quat(quats)
    attitude = path * Rotation.from_rotvec(np.c_[0 * alpha, -alpha, 0 * alpha])
    return t, position, path, attitude, speed


def turn(plan, angle, duration, speed):
    """Coordinated turn by `angle` deg (+ = left): bank in, turn, bank out."""
    rate = np.radians(abs(angle)) / (duration - 1.0)
    bank = -np.sign(angle) * np.degrees(np.arctan(speed * rate / G))
    plan.do("roll", bank, 2.0).do("turn", angle, duration).do("roll", -bank, 2.0)


def state(plan):
    """Where the plan has got to: position and heading (rad)."""
    t, position, path, *_ = fly(plan, plan.t)
    nose = path[-1].apply([1.0, 0, 0])
    return position[-1], np.arctan2(nose[1], nose[0])


def wrap(angle):
    """Degrees into [-180, 180)."""
    return (angle + 180) % 360 - 180


def build(offset, x_turn, glide):
    """The flight; the circuit's downwind offset (m north of the runway),
    final-turn start (m east of the take-off point) and glide (s) are solved
    below so the jet stops where it started."""
    p = Plan()
    # Takeoff and climb-out, heading East                           speed
    p.do("speed", 26, 12)                                         # 26
    p.mark("takeoff")
    p.do("pull", 10, 2).do("speed", 8, 8)                         # 34
    p.hold(4).do("pull", -4, 2)                                   # climbing 6°
    # Spiral climb: two left turns
    p.mark("spiral")
    turn(p, 720, 70, 34)
    p.do("pull", -6, 2).do("speed", 16, 6)                        # 50, level
    p.mark("level")
    p.hold(6)
    # Racetrack passes, alternating East and West, with left 180° turns
    # Cuban-8
    p.do("pull", 225, 5).do("roll", 180, 1.5).do("pull", 270, 6)
    p.do("roll", 180, 1.5).do("pull", 45, 1.5)
    p.hold(4)
    turn(p, 180, 12, 50)
    # Pugachev's cobra
    p.hold(4).mark("cobra")
    p.do("speed", -25, 3, wait = False).do("alpha", 100, 1.5, edge = 0.5)   # 25
    p.hold(1).do("alpha", -100, 2, edge = 0.5)
    p.do("speed", 25, 8)                                          # 50
    turn(p, 180, 12, 50)
    # Aileron roll and inside loop
    p.hold(4).do("roll", 360, 3).hold(3).do("pull", 360, 8).hold(2)
    turn(p, 180, 12, 50)
    # Kulbit
    p.hold(3).mark("kulbit")
    p.do("speed", -25, 3, wait = False).hold(1)                   # 25
    p.do("alpha", 360, 4).do("speed", 25, 8)                      # 50
    turn(p, 180, 12, 50)
    # Immelmann (half loop up, half roll: reversed), split-S (back again)
    p.hold(4).do("pull", 180, 5).do("roll", 180, 2)
    p.hold(5).do("roll", 180, 1.5).do("speed", 10, 5, wait = False)       # 60
    p.do("pull", 180, 5)
    p.hold(3).do("speed", -10, 6)                                 # 50
    turn(p, 180, 12, 50)
    # Barrel roll: one 360° turn about the diagonal body axis
    diagonal = 360 / np.sqrt(2)
    p.hold(4).do("roll", diagonal, 8, wait = False).do("pull", diagonal, 8).hold(4)
    p.do("speed", -5, 4)                                          # 45
    # Little detour: lazy circles with gentle climbs and dives
    p.mark("detour")
    turn(p, 270, 20, 45)
    p.hold(6).do("pull", -5, 2).hold(8).do("pull", 5, 2)
    turn(p, -270, 20, 45)
    p.hold(6).do("pull", 4, 2).hold(8).do("pull", -4, 2)
    turn(p, 180, 14, 45)
    p.hold(8)
    turn(p, -180, 14, 45)
    p.hold(8).do("pull", 5, 2).hold(6).do("pull", -5, 2)
    turn(p, 360, 26, 45)
    p.hold(8)
    # Back overhead the field, spiral down to circuit height (~60 m)
    (x, y, z), heading = state(p)
    turn(p, wrap(np.degrees(np.arctan2(-y, -x) - heading)), 10, 45)
    p.hold(max(np.hypot(x, y) - 400, 0) / 45)
    p.do("speed", -10, 4).do("pull", -6, 2)                       # 35
    down = (z - 60) / (35 * np.sin(np.radians(6)))
    turn(p, 360 * round(down / 35), down - 4, 35)
    p.do("pull", 6, 2)
    # Circuit: to the downwind entry point, downwind West, left onto final East
    (x, y, _), heading = state(p)
    bearing = np.arctan2(offset - y, 400 - x)
    turn(p, wrap(np.degrees(bearing - heading)), 10, 35)
    p.hold(max(np.hypot(400 - x, offset - y) - 150, 0) / 35)
    _, heading = state(p)
    turn(p, wrap(180 - np.degrees(heading)), 10, 35)              # West
    (x, _, _), _ = state(p)
    p.mark("downwind").hold(max(x - x_turn, 0) / 35)
    turn(p, 180, 16, 35)                                          # East, final
    p.do("speed", APPROACH_SPEED - 35, 4)                         # 30
    p.do("pull", -np.degrees(GLIDE), 3).hold(glide)
    p.do("pull", np.degrees(GLIDE), 4).do("speed", -5, 4, wait = False)
    p.mark("touchdown")
    p.do("speed", -25, 12)                                        # 0, stop
    return p


# Solve the glide length so the wheels touch at z = 0
# Solve the circuit so the wheels touch at z = 0 and the jet stops where the
# take-off roll began (within 5 m), on the runway line
offset, x_turn, glide = 330.0, -900.0, 10.0
for _ in range(8):
    plan = build(offset, x_turn, glide)
    t, position, path, attitude, speed = fly(plan, plan.t)
    z = position[np.searchsorted(t, plan.marks["touchdown"]), 2]
    (x_end, y_end, _) = position[-1]
    if abs(z) < 0.05 and np.hypot(x_end, y_end) < 1.0:
        break
    offset, x_turn = offset - y_end, x_turn - x_end
    glide += z / (APPROACH_SPEED * np.sin(GLIDE))
assert np.hypot(x_end, y_end) < 5.0 and abs(z) < 0.5, "circuit did not converge"
at = np.searchsorted(t, list(plan.marks.values()))         # centre the marks,
position[:, :2] -= (position[at, :2].min(0) + position[at, :2].max(0)) / 2  # where magnets go
keys = keyframes(t, position, attitude)
T = t[-1]

# Throttle-linked hard iron (body µT, coarse): ~2 cruise, ~4 full
# throttle; a lasting ~2 µT shift at 400 s
hard_iron = {"t": [0, 8, 120, 125, 400, 403, T - 60, T - 50, T],
             "values": [[0, 0, 0], [1.5, -0.5, 1.2], [1.5, -0.5, 1.2],
                        [3, -1.5, 2.5], [3, -1.5, 2.5], [4.5, -0.5, 1.5],
                        [4.5, -0.5, 1.5], [2, 1, -0.5], [1.5, 1, -1]]}

earth = save(scenario("rcplane-acrobatic", "RC jet aerobatics, clean field",
                      keys, hard_iron, LIMITS))


def near(mark, after, fraction, offset, **shape):
    """A magnet `offset` (path frame: forward, left, up; m) from the plane
    `after` s past `mark`."""
    k = np.searchsorted(t, plan.marks[mark] + after)
    heading = Rotation.from_euler("z", np.arctan2(*path[k].apply([1.0, 0, 0])[1::-1]))
    return dipole(position, position[k], earth, fraction, heading.apply(offset),
                  **shape)


steel = dict(heading = 30.0, dip = 10.0, diameter = 2.0, length = 6.0)
dipoles = [
    near("takeoff", -4, 0.6, [0, 15, 3], heading = 0.0, dip = 0.0,
         diameter = 8.0, length = 10.0),                          # hangar
    near("spiral", 30, 0.3, [0, -20, 0], **steel),
    near("level", 12, 1.2, [0, 0, -12], **steel),                 # fast pass
    near("cobra", 2, 0.8, [0, 10, 0], **steel),                   # slow pass
    near("kulbit", 3, 1.0, [0, 0, 12], **steel),
    near("detour", 30, 0.5, [0, -15, 5], **steel),
    near("touchdown", 4, 0.4, [0, 10, 1], heading = 120.0, dip = 0.0,
         diameter = 1.5, length = 4.5),                           # parked car
]
save(scenario("rcplane-acrobatic-disturbed", "RC jet aerobatics, magnets",
              keys, hard_iron, LIMITS, dipoles))