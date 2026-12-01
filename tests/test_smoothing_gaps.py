"""TransformationFilter with tracking holes smooths each finite run and keeps NaN."""

__author__ = "Paul-Otto Müller"
__copyright__ = "Copyright 2026, Paul-Otto Müller"
__credits__ = ["Paul-Otto Müller"]
__license__ = "CC BY-NC-SA 4.0"
__version__ = "1.2.0"
__maintainer__ = "Paul-Otto Müller"
__status__ = "Development"
__date__ = '01.12.2026'
__url__ = "https://github.com/paulotto/jaw_tracking_system"

import numpy as np

from jts.helper import TransformationFilter


def test_filter_keeps_holes_and_smooths_segments():
    rng = np.random.default_rng(0)
    n = 60
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = np.linspace(0.0, 10.0, n) + rng.normal(0.0, 0.2, n)
    T[20:30] = np.nan  # long hole
    T[45] = np.nan     # single dropped frame
    T[54:57] = np.nan  # leaves a 3-frame tail run, too short to filter
    out = TransformationFilter(window_length=11, poly_order=3)(T)

    hole = ~np.isfinite(T).reshape(n, -1).all(axis=1)
    assert np.isnan(out[hole]).all()
    assert np.isfinite(out[~hole]).all()
    # A long run is actually smoothed (noise reduced vs the raw line).
    ref = np.linspace(0.0, 10.0, n)
    seg = slice(0, 20)
    assert np.std(out[seg, 0, 3] - ref[seg]) < np.std(T[seg, 0, 3] - ref[seg])
    np.testing.assert_allclose(out[:, 3, 3][~hole], 1.0)


def test_filter_without_holes_unchanged_behavior():
    T = np.tile(np.eye(4), (15, 1, 1))
    T[:, 1, 3] = np.arange(15.0) ** 2
    out = TransformationFilter(window_length=5, poly_order=2)(T)
    np.testing.assert_allclose(out[:, 1, 3], T[:, 1, 3], atol=1e-9)  # quadratic is exact


def _noisy_line(n, seed=1):
    rng = np.random.default_rng(seed)
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = np.arange(n, dtype=float) + rng.normal(0.0, 0.2, n)
    return T


def test_short_gap_free_trajectory_is_smoothed_like_a_short_run():
    """A trajectory shorter than the window gives the result of the same run followed by a gap."""
    f = TransformationFilter(window_length=11, poly_order=3)
    T = _noisy_line(7)
    gappy = np.concatenate([T, np.full((1, 4, 4), np.nan)])
    out = f(T)  # raised ValueError from savgol_filter(mode="interp") before
    np.testing.assert_allclose(out, f(gappy)[:7])
    assert np.isfinite(out).all()


def test_gap_free_trajectory_too_short_for_the_polynomial_stays_raw():
    T = _noisy_line(3)
    np.testing.assert_array_equal(TransformationFilter(11, 3)(T), T)


def test_long_gap_free_trajectory_uses_the_full_window():
    from scipy.signal import savgol_filter

    T = _noisy_line(40)
    out = TransformationFilter(window_length=11, poly_order=3)(T)
    ref = savgol_filter(T[:, 0, 3], 11, 3, mode="interp")
    np.testing.assert_array_equal(out[:, 0, 3], ref)


# --------------------------------------------------------------------------- #
# Rotation angles that pass 180 degrees
# --------------------------------------------------------------------------- #
def _poses(rotvecs):
    from scipy.spatial.transform import Rotation as R

    T = np.tile(np.eye(4), (len(rotvecs), 1, 1))
    T[:, :3, :3] = R.from_rotvec(rotvecs).as_matrix()
    return T


def _angle_deg(T_a, T_b):
    from scipy.spatial.transform import Rotation as R

    ok = np.isfinite(T_a[:, 0, 0]) & np.isfinite(T_b[:, 0, 0])
    rel = R.from_matrix(T_a[ok, :3, :3]).inv() * R.from_matrix(T_b[ok, :3, :3])
    return np.degrees(rel.magnitude())


def _sweep_through_180(n=200):
    """170 to 190 degrees about a tilted axis, 0.1 degree per frame, with jitter."""
    axis = np.array([0.2, -0.3, 1.0]) / np.linalg.norm([0.2, -0.3, 1.0])
    angle = np.radians(170 + 20 * np.arange(n) / n)
    angle += np.radians(0.02) * np.random.default_rng(4).standard_normal(n)
    return _poses(angle[:, None] * axis)


def test_smoothing_across_the_rotation_vector_wrap():
    """The rotation vector of an angle passing 180 degrees flips, the smoothing must not."""
    T = _sweep_through_180()
    T[90:93] = np.nan  # a gap right at the wrap
    smoothed = TransformationFilter(11, 3)(T)
    assert np.isnan(smoothed[90:93]).all()
    assert _angle_deg(T, smoothed).max() < 0.1


def _old_filter(T, window, order):
    """TransformationFilter of JTS 1.1.1 on a gap-free trajectory (rotation vectors of as_rotvec)."""
    from scipy.signal import savgol_filter
    from scipy.spatial.transform import Rotation as R

    out = np.zeros_like(T)
    out[:, :3, 3] = savgol_filter(T[:, :3, 3], window, order, axis=0, mode="interp")
    rv = R.from_matrix(T[:, :3, :3]).as_rotvec()
    out[:, :3, :3] = R.from_rotvec(savgol_filter(rv, window, order, axis=0, mode="interp")).as_matrix()
    out[:, 3, 3] = 1.0
    return out


def test_smoothing_away_from_180_degrees_is_unchanged():
    """Gap-free poses whose angle stays below 180 degrees give the result of 1.1.1."""
    rng = np.random.default_rng(7)
    n = 500
    t = np.arange(n) / 100.0
    rv = np.c_[0.4 * np.sin(2 * t), 1.2 + 0.6 * np.cos(t), -0.8 + 0.3 * np.sin(3 * t)]
    rv += 0.01 * rng.standard_normal((n, 3))  # angles of 70 to 150 degrees
    T = _poses(rv)
    T[:, :3, 3] = rng.standard_normal((n, 3)).cumsum(axis=0)
    assert np.degrees(np.linalg.norm(rv, axis=1)).max() < 160
    np.testing.assert_allclose(TransformationFilter(11, 3)(T), _old_filter(T, 11, 3),
                               rtol=0, atol=1e-12)


def test_continuous_rotation_vectors():
    from scipy.spatial.transform import Rotation as R

    from jts.helper import continuous_rotation_vectors

    # Two full turns about z, a NaN row in between
    angle = np.linspace(0, 4 * np.pi, 400)
    rv = np.c_[0 * angle, 0 * angle, angle]
    rot = R.from_rotvec(rv).as_matrix()
    rot[300] = np.nan
    out = continuous_rotation_vectors(rot)
    assert np.isnan(out[300]).all()
    np.testing.assert_allclose(out[:300], rv[:300], atol=1e-9)
    # A run after a NaN row starts with the vector of as_rotvec, then stays continuous
    np.testing.assert_allclose(out[301], R.from_matrix(rot[301]).as_rotvec())
    assert np.abs(np.diff(out[301:, 2])).max() < 2 * (angle[1] - angle[0])
    # Same rotations as the input
    ok = np.isfinite(out[:, 0])
    assert (R.from_rotvec(out[ok]).inv() * R.from_matrix(rot[ok])).magnitude().max() < 1e-9
