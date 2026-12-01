"""NaN poses at a phase boundary must not abort a run of the MultiIntervalProcessor."""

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

from jts.core import FrameInterval, InterpolationMethod, MultiIntervalProcessor


def _track(start, n):
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, 0, 3] = np.arange(start, start + n, dtype=float)
    return T


def _run(first, second, tf=4):
    data = {0: first, 20: second}
    proc = MultiIntervalProcessor(InterpolationMethod.CUBIC, transition_frames=tf)
    ivs = [FrameInterval(0, len(first) - 1, "a"), FrameInterval(20, 20 + len(second) - 1, "b")]
    return proc, proc.process_intervals(lambda iv: data[iv.start], ivs, connect=True)


def test_nan_at_boundary_uses_nearest_finite_frames():
    a, b = _track(0, 10), _track(20, 10)
    a[-2:] = np.nan  # lost lock at the end of phase a
    b[0] = np.nan    # ... and at the start of phase b
    proc, T = _run(a, b)
    assert T.shape[0] == 10 + 4 + 10
    bridge = T[10:14]
    assert np.isfinite(bridge).all()
    # Bridge runs between the last finite pose (x=7) and the first finite (x=21).
    assert 7.0 < bridge[0, 0, 3] < bridge[-1, 0, 3] < 21.0
    # Measured NaN frames stay NaN. They are not papered over.
    assert np.isnan(T[8:10]).all() and np.isnan(T[14]).all()
    np.testing.assert_array_equal(proc.source_frames[10:14], -1)


def test_all_nan_side_joins_without_transition():
    a, b = _track(0, 5), np.full((5, 4, 4), np.nan)
    proc, T = _run(a, b)
    assert T.shape[0] == 10
    np.testing.assert_array_equal(proc.source_frames, np.r_[np.arange(5), np.arange(20, 25)])


def test_bridge_poses_match_their_place_in_time():
    """With NaN edge frames, the bridge rows are placed in time between the two
    interval ends (as derivative_time_axis places them) and their poses
    interpolate between the nearest finite poses at those times. A track that
    moves 1 mm per frame then gives x == frame on the bridge.
    """
    from jts import helper as hlp

    a, b = _track(0, 10), _track(20, 10)
    a[-2:] = np.nan
    b[0] = np.nan
    data = {0: a, 20: b}
    proc = MultiIntervalProcessor(InterpolationMethod.LINEAR, transition_frames=4)
    ivs = [FrameInterval(0, 9, "a"), FrameInterval(20, 29, "b")]
    T = proc.process_intervals(lambda iv: data[iv.start], ivs, connect=True)
    t_s, basis = hlp.derivative_time_axis(len(T), 1.0, source_frame=proc.source_frames)
    assert basis == "source_frame"
    bridge = proc.source_frames == -1
    np.testing.assert_allclose(T[bridge, 0, 3], t_s[bridge], atol=1e-12)
    np.testing.assert_allclose(t_s[bridge], 9 + np.arange(1, 5) * 11 / 5)


def test_bridge_without_nan_edges_unchanged():
    """With finite interval ends the bridge is evenly spaced between them, as before."""
    a, b = _track(0, 10), _track(20, 10)
    data = {0: a, 20: b}
    proc = MultiIntervalProcessor(InterpolationMethod.LINEAR, transition_frames=4)
    ivs = [FrameInterval(0, 9, "a"), FrameInterval(20, 29, "b")]
    T = proc.process_intervals(lambda iv: data[iv.start], ivs, connect=True)
    np.testing.assert_allclose(T[10:14, 0, 3], 9 + np.arange(1, 5) * 11 / 5)
