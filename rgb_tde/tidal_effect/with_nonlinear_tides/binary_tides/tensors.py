"""Five real components of a symmetric trace-free (STF) quadrupole.

The basis obeys B[a]:B[b] = delta[a,b]. A tensor is reconstructed as
Q[i,j] = sum_a Q[a] * B[a,i,j]. This makes Q:Q equal to sum_a Q[a]**2.
"""

import numpy as np

BASIS = np.zeros((5, 3, 3))
BASIS[0] = np.diag([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
BASIS[1] = np.diag([1.0, -1.0, 0.0]) / np.sqrt(2.0)

for component, (row, column) in enumerate([(0, 1), (0, 2), (1, 2)], start=2):
    BASIS[component, row, column] = 1 / np.sqrt(2.0)
    BASIS[component, column, row] = 1 / np.sqrt(2.0)


def to_tensor(components: np.ndarray) -> np.ndarray:
    """Convert shape (..., 5) components into shape (..., 3, 3) tensors."""
    return np.einsum("...a,aij->...ij", components, BASIS)
