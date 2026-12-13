"""Parabolic orbit about a point-mass black hole, stellar units (G = M_star = R_star = 1). t = 0 at pericentre."""
import numpy as np
from scipy.optimize import brentq

QM = 1e6                    # M_bh / M_star
TMIN = 1594.2 / 60.0        # minutes per stellar time unit (Sun)
DE = QM / 100.0 ** 2        # Delta eps = G M_bh R_star / r_t^2 with r_t = QM^(1/3) = 100


class Orbit:
    def __init__(self, beta=1.0, qm=QM):
        self.beta, self.qm = beta, qm
        self.rt = qm ** (1 / 3)
        self.rp = self.rt / beta
        self.k = np.sqrt(2 * self.rp ** 3 / qm)

    def time_at_radius(self, r, incoming=True):
        D = np.sqrt(r / self.rp - 1) * (-1 if incoming else 1)
        return self.k * (D + D ** 3 / 3)

    def __call__(self, t):
        D = brentq(lambda D: self.k * (D + D ** 3 / 3) - t, -1e3, 1e3)
        r = self.rp * (1 + D * D); f = 2 * np.arctan(D)
        rh = np.array([np.cos(f), np.sin(f), 0.0]); ph = np.array([-np.sin(f), np.cos(f), 0.0])
        v = np.sqrt(2 * self.qm / r) * (np.sin(f / 2) * rh + np.cos(f / 2) * ph)
        a = -self.qm / r ** 2 * rh
        T = self.qm / r ** 3 * (np.eye(3) - 3 * np.outer(rh, rh))
        X = r * rh
        return dict(r=r, f=f, X=X, v=v, a=a, T=T)
