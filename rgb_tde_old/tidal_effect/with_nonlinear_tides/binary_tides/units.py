"""Physical unit conversions for G = M_sun = R_sun = 1.

Multiply a code quantity by its corresponding constant to obtain SI units.
For example, ``time_seconds = time_code * TIME_SI``.
"""

import numpy as np

G_SI = 6.67430e-11
MSUN_SI = 1.988409870698051e30
RSUN_SI = 6.957e8

TIME_SI = np.sqrt(RSUN_SI**3 / (G_SI * MSUN_SI))
VELOCITY_SI = RSUN_SI / TIME_SI
ENERGY_SI = G_SI * MSUN_SI**2 / RSUN_SI
ANGULAR_MOMENTUM_SI = MSUN_SI * RSUN_SI**2 / TIME_SI
