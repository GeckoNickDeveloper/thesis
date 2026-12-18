"""Attitude filters for emendo: AACF (rev8) and baselines.

Internally every filter keeps q as body -> world (Hamilton, scalar-first),
as in the AACF spec; emendo wants world -> body, so `update` returns qconj(q).
Warm start only. All filters share one Calibration (W, c0, beta0).
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from emendo.ahrs import BaseEstimator

UP = np.array([0.0, 0.0, 1.0])       # ENU: specific force at rest points up


# ── Quaternion helpers (scalar-first, Hamilton) ─────────────────────────────

def qmul(p, q):
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([pw*qw - px*qx - py*qy - pz*qz,
                     pw*qx + px*qw + py*qz - pz*qy,
                     pw*qy - px*qz + py*qw + pz*qx,
                     pw*qz + px*qy - py*qx + pz*qw])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def unit(v):
    return v / np.linalg.norm(v)


def qrv(phi, eps = 1e-8):
    """Quaternion from rotation vector, eq. (3)."""
    angle = np.linalg.norm(phi)
    if angle > eps:
        return np.array([np.cos(angle / 2), *(np.sin(angle / 2) * phi / angle)])
    return np.array([1.0, *(phi / 2)])


def qlog(q):
    """Rotation vector of a unit quaternion (shortest way round)."""
    q = q if q[0] >= 0 else -q
    s = np.linalg.norm(q[1:])
    return 2 * np.arctan2(s, q[0]) * q[1:] / s if s > 1e-12 else 2 * q[1:]


def rot(q):
    """Rotation matrix of q, eq. (2): v_world = rot(q) @ v_body."""
    w, x, y, z = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def qfrom(R):
    """Quaternion of a rotation matrix (inverse of rot)."""
    return Rotation.from_matrix(R).as_quat(scalar_first = True)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ── Shared base ─────────────────────────────────────────────────────────────

@dataclass(frozen = True)
class Calibration:
    """Same for every filter on a run. W = S^-1; c0 in the W-corrected space."""
    W: np.ndarray        # (3, 3)
    c0: np.ndarray       # (3,) µT
    beta0: np.ndarray    # (3,) rad/s, initial gyro bias estimate

    def as_dict(self):
        return {"W": self.W.tolist(), "c0": self.c0.tolist(),
                "beta0": self.beta0.tolist()}


class Filter(BaseEstimator):
    """Warm start, calibrated mag, measured reference, conjugated output."""
    version = "1.0"
    WARM_START = True

    def __init__(self, *, calibration, s_acc = None, name = None):
        super().__init__(name = name)
        self.cal = calibration
        self.s_acc = s_acc                  # None: paper; float: adaptive accel

    def tuning(self):                       # each filter: its own gains
        return {}

    @property
    def params(self):
        adaptive = {} if self.s_acc is None else {"s_acc": self.s_acc}
        return {**self.tuning(), **adaptive, **self.cal.as_dict()}

    def start_cold(self, env, t, accel, gyro, mag):
        raise NotImplementedError(f"{self.name}: warm start only")

    def start_warm(self, env, q0):
        self.q = qconj(np.asarray(q0, dtype = float))           # body -> world
        self.b_ref = unit(env.magnetic_reference)                # "measured"
        self.r0 = float(np.linalg.norm(env.magnetic_reference))
        self.beta = self.cal.beta0.astype(float)
        self.g = env.gravity_magnitude
        self.reset()

    def reset(self):                        # extra state, per filter
        pass

    def calibrate(self, mag):
        return self.cal.W @ mag - self.cal.c0

    def accel_weight(self, accel):
        """Trust in the accelerometer as a gravity reference (1 = full):
        AACF's score on how far |a| is from g. Always 1 in the paper version."""
        if self.s_acc is None:
            return 1.0
        return score(abs(np.linalg.norm(accel) - self.g) / self.g, self.s_acc)

    def output(self):
        return qconj(self.q)

    def bias(self):
        return self.beta
    
def score(e, s, n = 3):
    """Eq. (17)."""
    return 1.0 / (1.0 + (e / s) ** n)


# ── AACF (spec v0 rev8) ─────────────────────────────────────────────────────


def mismatch(v, vh, eps = 1e-6):
    """Eqs. (13)-(14): rotation vector taking vh onto v, and its angle."""
    cross = np.cross(v, vh)
    s, c = np.linalg.norm(cross), v @ vh
    theta = np.arctan2(s, c)
    if s >= eps:
        return theta * cross / s, theta
    if c > 0:
        return np.zeros(3), theta
    axis = np.cross(v, np.eye(3)[np.argmin(np.abs(v))])
    return theta * unit(axis), theta


class AACF(Filter):
    name = "aacf"
    USES = frozenset({"gyro", "mag"})

    def __init__(self, *, s_mag, s_cons, T_tau, T_alpha, T_beta, T_c, beta_max,
                 trust = True, fit = True, bias_gate = False, **kwargs):
        super().__init__(**kwargs)
        self.s_mag, self.s_cons, self.T_tau = s_mag, s_cons, T_tau
        self.T_alpha, self.T_beta, self.T_c = T_alpha, T_beta, T_c
        self.beta_max = beta_max
        self.trust, self.fit, self.bias_gate = trust, fit, bias_gate

    def tuning(self):
        return {"s_mag": self.s_mag, "s_cons": self.s_cons,
                "T_tau": self.T_tau, "T_alpha": self.T_alpha,
                "T_beta": self.T_beta, "T_c": self.T_c,
                "beta_max": self.beta_max, "trust": self.trust,
                "fit": self.fit, "bias_gate": self.bias_gate}

    def reset(self):                                        # eq. (9)
        self.tau, self.c, self.E = 1.0, self.cal.c0.astype(float), np.zeros((3, 3))
        self.m_prev = self.r0 * rot(self.q).T @ self.b_ref  # expected reading
        self.dq_acc, self.dt_m = np.array([1.0, 0, 0, 0]), 0.0
        self.log = {k: [] for k in ("tau", "e_mag", "e_cons", "theta",
                                    "kappa", "bias", "c_hat")}
        self._record(np.nan, np.nan, np.nan, 0.0 if self.bias_gate else 1.0)

    def _record(self, e_mag, e_cons, theta, kappa):
        for key, value in (("tau", self.tau), ("e_mag", e_mag),
                           ("e_cons", e_cons), ("theta", theta),
                           ("kappa", kappa), ("bias", self.beta.copy()),
                           ("c_hat", self.c.copy())):
            self.log[key].append(value)

    def diagnostics(self):
        return {key: np.array(values) for key, values in self.log.items()}

    def update(self, dt, accel, gyro, mag):
        # 2. Prediction, eq. (10)
        dq = qrv((gyro - self.beta) * dt)
        self.q = unit(qmul(self.q, dq))
        self.dq_acc = qmul(self.dq_acc, dq)
        self.dt_m += dt

        # 3. Sample clearance, eqs. (11)-(14)
        if mag is None or not np.isfinite(mag).all() or not mag.any():
            self._record(np.nan, np.nan, np.nan, self.log["kappa"][-1])
            return self.output()                            # skipped: trust held
        m = self.cal.W @ mag
        m_t = m - self.c
        if np.linalg.norm(m_t) < 0.01 * self.r0:
            self._record(np.nan, np.nan, np.nan, self.log["kappa"][-1])
            return self.output()
        if (not np.isfinite(mag).all() or not mag.any()
                or np.linalg.norm(m_t) < 0.01 * self.r0):
            self._record(np.nan, np.nan, np.nan, self.log["kappa"][-1])
            return self.output()                            # skipped: trust held
        v = unit(m_t)
        e, theta = mismatch(v, rot(self.q).T @ self.b_ref)

        # 4. Trust, eqs. (15)-(19)
        if self.trust:
            e_mag = abs(np.linalg.norm(m_t) - self.r0) / self.r0
            m_pred = rot(self.dq_acc).T @ self.m_prev
            e_cons = np.linalg.norm(m_t - m_pred) / self.r0
            h_cons = score(e_cons, self.s_cons)
            raw = score(e_mag, self.s_mag) * h_cons
            eta = min(1.0, self.dt_m / self.T_tau)
            self.tau = min(raw, (1 - eta) * self.tau + eta * raw)
        else:
            e_mag = e_cons = np.nan
            h_cons = self.tau = 1.0

        # 5. Hard iron, eqs. (20)-(23); the tally runs even without the fit
        mu = min(1.0, self.dt_m / self.T_c) * h_cons
        if self.fit:
            self.c = (1 - mu) * self.c + mu * (m - self.r0 * v)
        self.E = (1 - mu / 3) * self.E + mu / 3 * np.outer(v, v)
        kappa = 3 * np.linalg.eigvalsh(self.E)[0] if self.bias_gate else 1.0

        # 6. Correction, eqs. (24)-(25)
        alpha = min(1.0, self.dt_m / self.T_alpha) * self.tau
        self.q = unit(qmul(self.q, qrv(alpha * e)))

        # 7. Bias, eqs. (26)-(28)
        gamma = min(1.0, self.dt_m / self.T_beta) * self.tau * kappa
        beta_obs = self.beta - alpha * e / self.dt_m
        self.beta = np.clip((1 - gamma) * self.beta + gamma * beta_obs,
                            -self.beta_max, self.beta_max)

        # Handoff
        self.dq_acc, self.m_prev, self.dt_m = np.array([1.0, 0, 0, 0]), m_t, 0.0
        self._record(e_mag, e_cons, theta, kappa)
        return self.output()
    
# ── Mahony (2008, fixed references) ─────────────────────────────────────────

class Mahony(Filter):
    """q' = 1/2 q (x) (w - b + kP e),  b' = -kI e,  e = sum v x v_hat."""
    name = "mahony"
    USES = frozenset({"accel", "gyro", "mag"})

    def __init__(self, *, k_p, k_i, use_accel = True, use_mag = True, **kwargs):
        super().__init__(**kwargs)
        self.k_p, self.k_i = k_p, k_i
        self.use_accel, self.use_mag = use_accel, use_mag
        self.USES = frozenset(["gyro"] + ["accel"] * use_accel
                              + ["mag"] * use_mag)

    def tuning(self):
        return {"k_p": self.k_p, "k_i": self.k_i,
                "use_accel": self.use_accel, "use_mag": self.use_mag}

    def update(self, dt, accel, gyro, mag):
        R = rot(self.q)
        e = np.zeros(3)
        if self.use_accel:
            e += self.accel_weight(accel) * np.cross(unit(accel), R.T @ UP)
        if self.use_mag:
            e += np.cross(unit(self.calibrate(mag)), R.T @ self.b_ref)
        self.beta = self.beta - self.k_i * e * dt
        self.q = unit(qmul(self.q, qrv((gyro - self.beta + self.k_p * e) * dt)))
        return self.output()


# ── Madgwick (2010 report, MARG + gyro bias) ────────────────────────────────

def objective(q, d, s):
    """f = R(q)^T d - s and its Jacobian, eqs. (25)-(26), any reference d."""
    w, x, y, z = q
    dx, dy, dz = d
    f = rot(q).T @ d - s
    J = 2 * np.array([
        [dy*z - dz*y, dy*y + dz*z, -2*dx*y + dy*x - dz*w, -2*dx*z + dy*w + dz*x],
        [-dx*z + dz*x, dx*y - 2*dy*x + dz*w, dx*x + dz*z, -dx*w - 2*dy*z + dz*y],
        [dx*y - dy*x, dx*z - dy*w - 2*dz*x, dx*w + dy*z - 2*dz*y, dx*x + dy*y]])
    return f, J


class Madgwick(Filter):
    """Gradient step on accel + mag, reference rebuilt each step (45)-(46)."""
    name = "madgwick"
    USES = frozenset({"accel", "gyro", "mag"})

    def __init__(self, *, beta, zeta, **kwargs):
        super().__init__(**kwargs)
        self.gain_beta, self.gain_zeta = beta, zeta   # self.beta is the bias

    def tuning(self):
        return {"beta": self.gain_beta, "zeta": self.gain_zeta}

    def reset(self):                    # horizontal unit of b_ref (mag. north)
        self.north = unit(self.b_ref[:2])

    def update(self, dt, accel, gyro, mag):
        q = self.q
        m = unit(self.calibrate(mag))
        h = rot(q) @ m                                     # (45)
        b = np.r_[np.hypot(h[0], h[1]) * self.north, h[2]] # (46), ENU
        f_g, J_g = objective(q, UP, unit(accel))
        f_b, J_b = objective(q, b, m)
        grad = self.accel_weight(accel) * J_g.T @ f_g + J_b.T @ f_b
        norm = np.linalg.norm(grad)
        q_dot_err = grad / norm if norm > 0 else np.zeros(4)
        w_err = 2 * qmul(qconj(q), q_dot_err)[1:]          # bias compensation
        self.beta = self.beta + self.gain_zeta * w_err * dt
        q_dot = 0.5 * qmul(q, np.array([0.0, *(gyro - self.beta)]))
        self.q = unit(q + (q_dot - self.gain_beta * q_dot_err) * dt)
        return self.output()


# ── EKF (multiplicative, attitude + gyro bias) ──────────────────────────────

class EKF(Filter):
    """Error state [dtheta (body), db]; q = q_hat (x) qrv(dtheta)."""
    name = "ekf"
    USES = frozenset({"accel", "gyro", "mag"})
    COVARIANCE_FRAME = "body"

    def __init__(self, *, gyro_noise, bias_noise, accel_noise, mag_noise,
                 p0_attitude, p0_bias, **kwargs):
        super().__init__(**kwargs)
        self.gyro_noise, self.bias_noise = gyro_noise, bias_noise      # /√Hz
        self.accel_noise, self.mag_noise = accel_noise, mag_noise      # std
        self.p0_attitude, self.p0_bias = p0_attitude, p0_bias          # std

    def tuning(self):
        return {"gyro_noise": self.gyro_noise, "bias_noise": self.bias_noise,
                "accel_noise": self.accel_noise, "mag_noise": self.mag_noise,
                "p0_attitude": self.p0_attitude, "p0_bias": self.p0_bias}

    def reset(self):
        self.P = np.diag([self.p0_attitude**2] * 3 + [self.p0_bias**2] * 3)

    def covariance(self):
        return self.P[:3, :3]

    def update(self, dt, accel, gyro, mag):
        # Predict
        w = gyro - self.beta
        self.q = unit(qmul(self.q, qrv(w * dt)))
        F = np.eye(6)
        F[:3, :3] -= skew(w) * dt
        F[:3, 3:] = -np.eye(3) * dt
        Q = np.diag([self.gyro_noise**2 * dt] * 3 + [self.bias_noise**2 * dt] * 3)
        self.P = F @ self.P @ F.T + Q

        # Update: unit accel and mag directions against R^T up, R^T b_ref
        R = rot(self.q)
        v_a, v_m = R.T @ UP, R.T @ self.b_ref
        z = np.r_[unit(accel) - v_a, unit(self.calibrate(mag)) - v_m]
        H = np.zeros((6, 6))
        H[:3, :3], H[3:, :3] = skew(v_a), skew(v_m)
        r_acc = self.accel_noise**2 / max(self.accel_weight(accel), 1e-9)
        Rn = np.diag([r_acc] * 3 + [self.mag_noise**2] * 3)
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + Rn)
        dx = K @ z
        self.P = (np.eye(6) - K @ H) @ self.P
        self.P = (self.P + self.P.T) / 2

        # Inject
        self.q = unit(qmul(self.q, qrv(dx[:3])))
        self.beta = self.beta + dx[3:]
        return self.output()


# ── Complementary (emendo user manual §6.2) ─────────────────────────────────

class Complementary(Filter):
    """Integrate the gyro; pull towards the TRIAD attitude at k per second."""
    name = "complementary"
    USES = frozenset({"accel", "gyro", "mag"})

    def __init__(self, *, k, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    def tuning(self):
        return {"k": self.k}

    def bias(self):
        return None                                     # no bias state

    def triad(self, accel, mag):
        """Body -> world attitude from one accel and one mag reading."""
        r2 = unit(np.cross(UP, self.b_ref))
        b1 = unit(accel)
        b2 = unit(np.cross(b1, mag))
        world = np.c_[UP, r2, np.cross(UP, r2)]
        body = np.c_[b1, b2, np.cross(b1, b2)]
        return world @ body.T

    def update(self, dt, accel, gyro, mag):
        self.q = unit(qmul(self.q, qrv((gyro - self.beta) * dt)))      # predict
        q_meas = qfrom(self.triad(accel, self.calibrate(mag)))
        pull = qlog(qmul(qconj(self.q), q_meas))                        # correct
        gain = min(self.k * dt, 1.0) * self.accel_weight(accel)
        self.q = unit(qmul(self.q, qrv(gain * pull)))
        return self.output()


# ── SAAM (Wu et al. 2018, accel + mag, closed form) ─────────────────────────

class SAAM(Filter):
    """Its world frame is x = horizontal field, z = up: yaw it onto b_ref."""
    name = "saam"
    USES = frozenset({"accel", "mag"})

    def reset(self):
        yaw = np.arctan2(self.b_ref[1], self.b_ref[0])
        self.q_yaw = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])

    def bias(self):
        return None

    def update(self, dt, accel, gyro, mag):
        ax, ay, az = unit(accel)
        mx, my, mz = unit(self.calibrate(mag))
        m_d = ax*mx + ay*my + az*mz
        m_n = np.sqrt(1 - m_d**2)
        q = unit(np.array([-ay*(m_n + mx) + ax*my,
                           (az - 1)*(m_n + mx) + ax*(m_d - mz),
                           (az - 1)*my + ay*(m_d - mz),
                           az*m_d - ax*m_n - mz]))
        self.q = qmul(self.q_yaw, q)
        return self.output()