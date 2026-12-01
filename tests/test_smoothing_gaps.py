"""TransformationFilter with tracking holes: smooth each finite run, keep NaN."""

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
    """Shorter than the window: same result as the same run followed by a gap."""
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
