"""quadcopter-gentle and quadcopter-gentle-disturbed.

A quadcopter takes off, hovers, yaws in place, flies forward/backward/
left/right, climbs to a square patrol, strafes an orbit facing its centre,
pirouettes along a line, then comes home and lands. Commands are velocities
(body forward/left, world east/north, up) and yaw; the body tilts so that
its thrust axis follows the specific force.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from scenario_kit import G, Plan, dipole, grid, integral, keyframes, save, scenario

LIMITS = {"max_velocity": 5.0, "max_acceleration": 3.0,
          "max_angular_rate": np.radians(90.0)}
RAMP = 2.0                                      # s, to reach or leave a speed


def move(plan, channel, distance, speed = 1.5, *, wait = True):
    """Travel `distance` m on a velocity channel: ramp up, cruise, ramp down."""
    speed = min(speed, abs(distance) / RAMP)       # short hops never cruise
    if speed == 0:
        return
    v = np.sign(distance) * speed
    cruise = abs(distance) / speed - RAMP
    plan.do(channel, v, RAMP, wait = False, edge = RAMP / 2)
    plan.do(channel, -v, RAMP, wait = False, edge = RAMP / 2, delay = RAMP + cruise)
    if wait:
        plan.hold(2 * RAMP + cruise)


def fly(plan, duration):
    """Integrate the plan: time, ENU position, body attitude."""
    t = grid(duration)
    yaw = np.radians(integral(plan.rate("yaw", t)))
    forward, left = (integral(plan.rate(c, t)) for c in ("forward", "left"))
    east, north, up = (integral(plan.rate(c, t)) for c in ("east", "north", "up"))
    c, s = np.cos(yaw), np.sin(yaw)
    velocity = np.c_[east + c * forward - s * left, north + s * forward + c * left, up]
    position = np.c_[[integral(v) for v in velocity.T]].T
    # Thrust axis along the specific force, nose towards the yaw
    force = np.gradient(velocity, t, axis = 0) + [0.0, 0.0, G]
    z = force / np.linalg.norm(force, axis = 1, keepdims = True)
    y = np.cross(z, np.c_[c, s, 0 * c])
    y /= np.linalg.norm(y, axis = 1, keepdims = True)
    attitude = Rotation.from_matrix(np.stack([np.cross(y, z), y, z], axis = 2))
    return t, position, attitude


p = Plan()
# Takeoff to 3 m, hover, yaw in place
move(p, "up", 3.0, 1.0)
p.mark("hover").hold(15)
p.do("yaw", 360, 24).hold(8)
# Forward (over a parked car), backward, left, right, with short hovers
p.mark("forward")
move(p, "forward", 15)
p.hold(5)
move(p, "forward", -15)
p.hold(5)
move(p, "left", 10)
p.mark("left").hold(5)
move(p, "left", -10)
p.hold(10)
# Climb to 10 m and patrol a 20 m square, nose first
move(p, "up", 7.0, 1.0)
p.hold(5)
p.mark("square")
for corner in range(4):
    move(p, "forward", 20, 2.0)
    p.mark(f"corner{corner}").hold(3).do("yaw", 90, 6).hold(3)
# Strafe an 8 m orbit facing its centre (two laps), then hover
p.mark("orbit")
lap = 2 * np.pi * 8.0 / 1.5
p.do("left", 1.5, RAMP, edge = RAMP / 2)
p.do("yaw", -720, 2 * lap, edge = RAMP / 2)
p.do("left", -1.5, RAMP, edge = RAMP / 2)
p.hold(10)
# Pirouette: 12 m east while turning a full circle, then back
p.mark("pirouette")
p.do("yaw", 360, 12, wait = False)
move(p, "east", 12, 1.2)
p.hold(5)
p.do("yaw", -360, 12, wait = False)
move(p, "east", -12, 1.2)
p.hold(8)
# Lower to 5 m, a diagonal zig-zag, then hover
move(p, "up", -5.0, 1.0)
p.mark("zigzag")
for de, dn in ((10, 8), (10, -8), (-10, -8), (-10, 8)):
    move(p, "east", de, wait = False)
    move(p, "north", dn)
    p.hold(4)
p.hold(20)
# Second orbit the other way round (6 m, one lap), then a slow climb and back
lap = 2 * np.pi * 6.0 / 1.2
p.do("left", -1.2, RAMP, edge = RAMP / 2)
p.do("yaw", 360, lap, edge = RAMP / 2)
p.do("left", 1.2, RAMP, edge = RAMP / 2)
p.hold(10)
move(p, "up", 4.0, 0.5)
p.do("yaw", 180, 15).hold(10)
move(p, "up", -4.0, 0.5)
p.hold(10)
# Slow drift-like box, nose towards travel
for _ in range(2):
    move(p, "forward", 12, 1.0)
    p.do("yaw", -90, 6)
    move(p, "forward", 6, 1.0)
    p.do("yaw", -90, 6)
# Home: fly back over the take-off point, face East, land
t, position, _ = fly(p, p.t)
yaw_now = integral(p.rate("yaw", t))[-1]
p.hold(5).do("yaw", -((yaw_now + 180) % 360 - 180), 10)
move(p, "east", -position[-1, 0], 1.5, wait = False)
move(p, "north", -position[-1, 1], 1.5)
p.hold(8).mark("landing")
move(p, "up", -position[-1, 2], 0.8)
p.hold(2)

t, position, attitude = fly(p, p.t)
position[:, 2] = np.maximum(position[:, 2], 0.0)            # on the ground
keys = keyframes(t, position, attitude)
T = t[-1]

# Motor-current hard iron (body µT, coarse): ~5 hover, ~7.5 climbing;
# a lasting ~3 µT shift at 320 s
hard_iron = {"t": [0, 3, 60, 70, 320, 322, T - 15, T],
             "values": [[0, 0, 0], [3, -2, 3.5], [3, -2, 3.5], [4.5, -3, 5],
                        [4.5, -3, 5], [6.5, -1.5, 3.5], [6.5, -1.5, 3.5],
                        [2, 1.5, -1.5]]}

earth = save(scenario("quadcopter-gentle", "gentle quadcopter flight, clean field",
                      keys, hard_iron, LIMITS))


def near(mark, after, fraction, offset, **shape):
    """A magnet `offset` (ENU m) from the drone `after` s past `mark`."""
    k = np.searchsorted(t, p.marks[mark] + after)
    return dipole(position, position[k], earth, fraction, offset, **shape)


car = dict(heading = 75.0, dip = 0.0, diameter = 1.5, length = 4.5)
steel = dict(heading = 200.0, dip = 30.0, diameter = 0.5, length = 2.0)
dipoles = [
    near("forward", 12, 0.6, [0.0, 0.0, -2.25], **car),            # parked car
    near("left", 8, 1.0, [0.0, 2.5, -1.0], heading = 90.0, dip = 0.0,
         diameter = 1.0, length = 2.0),                            # metal bin
    near("square", 9, 1.2, [0.0, 0.0, 1.5], **steel),              # at height
    near("corner1", 3, 0.8, [1.5, 1.5, 0.0], **steel),             # yaw in place
    near("orbit", 30, 0.5, [0.0, 0.0, -1.5], **steel),             # each lap
    near("zigzag", 8, 0.3, [0.0, 0.0, -2.0], heading = 0.0, dip = 90.0,
         diameter = 0.3, length = 1.0),                            # lamp post
]
save(scenario("quadcopter-gentle-disturbed", "gentle quadcopter flight, magnets",
              keys, hard_iron, LIMITS, dipoles))