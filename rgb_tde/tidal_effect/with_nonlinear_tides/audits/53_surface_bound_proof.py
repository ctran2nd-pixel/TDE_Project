"""Independent directional surface-bound audit. Run from any directory."""
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "PerTDE-binary"))
from binary_tides import BASIS, Star, BinaryTideCalculator

rng = np.random.default_rng(530064)
directions = rng.normal(size=(65536, 3))
directions /= np.linalg.norm(directions, axis=1)[:, None]


def stf(matrix):
    matrix = 0.5 * (matrix + matrix.T)
    return matrix - np.eye(3) * np.trace(matrix) / 3


def bound(A, B):
    radial = np.max(np.abs(np.linalg.eigvalsh(A)))
    eigenvalues = np.linalg.eigvalsh(B)
    return np.hypot(radial, eigenvalues[-1] - eigenvalues[0])


def displacement(A, B, directions):
    an = directions @ A.T
    bn = directions @ B.T
    ann = np.einsum("ij,ij->i", directions, an)
    bnn = np.einsum("ij,ij->i", directions, bn)
    vector = ann[:, None] * directions + 2 * (bn - bnn[:, None] * directions)
    # Independently verify the orthogonal radial/tangential decomposition.
    norm2 = ann**2 + 4 * (np.einsum("ij,ij->i", bn, bn) - bnn**2)
    roundoff_scale = np.linalg.norm(A)**2 + 4*np.linalg.norm(B)**2
    np.testing.assert_allclose(np.sum(vector**2, axis=1), norm2,
                               atol=3e-14 * roundoff_scale, rtol=1e-12)
    return np.linalg.norm(vector, axis=1)


# Two artificial surface modes independently encode arbitrary A and B.
# Their canonical-to-physical normalization is one by construction.
star = Star("surface_test", 1., 1., np.ones(2), np.array([0, 1]),
            np.full(2, 15/(8*np.pi)), np.ones(2), 1., 1.,
            np.array([0., 1.]), np.ones(2),
            np.array([[0., 1.], [0., 0.]]), np.array([[0., 0.], [0., 1.]]))
point = Star("point_test", 1., 1., np.empty(0), np.empty(0, dtype=int),
             np.empty(0), np.empty(0), 1., 1., np.array([0., 1.]), np.ones(2),
             np.empty((0, 2)), np.empty((0, 2)))
calculator = BinaryTideCalculator(star, point)

cases = [("zero", np.zeros((3, 3)), np.zeros((3, 3))),
         ("radial_only", np.diag([-0.5, -0.5, 1.]), np.zeros((3, 3))),
         ("horizontal_only", np.zeros((3, 3)), np.diag([-1., 0., 1.])),
         ("commuting", np.diag([-2., 0.5, 1.5]), np.diag([1., -1., 0.]))]
n_equal = np.array([1., 0., 1.]) / np.sqrt(2)
A_equal = 1.5 * np.outer(n_equal, n_equal) - np.eye(3)/2
B_equal = np.diag([-2., 0., 2.])
cases.append(("sharp_noncommuting", A_equal, B_equal))
for i in range(128):
    A = stf(rng.normal(size=(3, 3))) * 10**rng.uniform(-4, 3)
    B = stf(rng.normal(size=(3, 3))) * 10**rng.uniform(-4, 3)
    cases.append((f"random_{i}", A, B))

max_code_relative_error = 0.
max_rotation_relative_error = 0.
max_dense_ratio = 0.
min_sample_gap = np.inf
for name, A, B in cases:
    theoretical = bound(A, B)
    y = np.zeros(calculator.size)
    y[:3] = [10., 0., 0.]
    y[4] = .4
    y[6:16] = np.einsum("kij,aij->ka", np.stack((A, B)), BASIS).ravel()
    diagnostic = calculator.diagnostics(np.array([0.]), y[:, None])
    code_bound = diagnostic["surface_displacement_upper_bound"][0, 0]
    code_sample = diagnostic["surface_displacement_sampled"][0, 0]
    dense_max = displacement(A, B, directions).max()
    np.testing.assert_allclose(code_bound, theoretical, atol=1e-12, rtol=1e-12)
    assert dense_max <= theoretical * (1 + 3e-14) + 1e-12
    assert code_sample <= theoretical * (1 + 3e-14) + 1e-12
    expected_gap = 10 - (1 + code_bound) - 1
    np.testing.assert_allclose(diagnostic["surface_enclosure_gap"][0], expected_gap,
                               atol=1e-12, rtol=1e-12)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated = bound(rotation @ A @ rotation.T, rotation @ B @ rotation.T)
    rotated_displacement = displacement(rotation @ A @ rotation.T,
                                        rotation @ B @ rotation.T,
                                        directions[:512] @ rotation.T)
    np.testing.assert_allclose(rotated_displacement,
                               displacement(A, B, directions[:512]),
                               atol=3e-11, rtol=3e-12)
    scale = max(theoretical, 1e-30)
    max_code_relative_error = max(max_code_relative_error, abs(code_bound-theoretical)/scale)
    max_rotation_relative_error = max(max_rotation_relative_error, abs(rotated-theoretical)/scale)
    max_dense_ratio = max(max_dense_ratio, dense_max/scale)
    min_sample_gap = min(min_sample_gap, theoretical-code_sample)

sharp_value = displacement(A_equal, B_equal, n_equal[None])[0]
np.testing.assert_allclose(sharp_value, bound(A_equal, B_equal), rtol=3e-15)

results = dict(
    cases=len(cases), dense_directions_per_case=len(directions),
    directional_evaluations=len(cases)*len(directions),
    maximum_relative_code_bound_error=max_code_relative_error,
    maximum_relative_rotation_bound_error=max_rotation_relative_error,
    maximum_dense_sample_to_bound_ratio=max_dense_ratio,
    minimum_bound_minus_14_direction_sample=min_sample_gap,
    sharp_example_actual=sharp_value, sharp_example_bound=bound(A_equal, B_equal),
    proof_status="proved for every direction at each evaluated time",
    time_limitation="maximum over stored samples does not certify every intermediate time",
)
(HERE / "53_surface_bound_proof.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
