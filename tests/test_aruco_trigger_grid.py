"""Schema-version check and time-correct frame placement of the ArUco adapter."""

__author__ = "Paul-Otto Müller"
__copyright__ = "Copyright 2026, Paul-Otto Müller"
__credits__ = ["Paul-Otto Müller"]
__license__ = "CC BY-NC-SA 4.0"
__version__ = "1.2.0"
__maintainer__ = "Paul-Otto Müller"
__status__ = "Development"
__date__ = '01.12.2026'
__url__ = "https://github.com/paulotto/jaw_tracking_system"

import json
import logging

import h5py
import numpy as np
import pytest

from jts import aruco_camera as acam


def _write_optical(path, t_us, *, schema_version=1, triggers=None, rate_hz=None,
                   nan_rows=()):
    """Multimodal session with one /optical row per ``t_us`` entry.

    MP moves along X at 30 mm/s so position encodes time. ``triggers`` is an
    optional ``(t_master_us, trigger_id)`` pair written to ``/triggers``.
    """
    t_us = np.asarray(t_us, dtype=np.uint64)
    n = t_us.shape[0]
    x = (t_us.astype(np.float64) - float(t_us[0])) * 30e-6
    with h5py.File(path, "w") as f:
        meta = f.create_group("meta")
        meta.attrs["schema_version"] = schema_version
        opt = f.create_group("optical")
        opt.create_dataset("t_master_us", data=t_us)
        for ds in ("pose_cra", "pose_mta", "pose_ct"):
            poses = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
            if ds == "pose_mta":
                poses[:, 0, 3] = x
            for i in nan_rows:
                poses[i] = np.nan
            opt.create_dataset(ds, data=poses)
        if triggers is not None:
            tg = f.create_group("triggers")
            tg.create_dataset("t_master_us", data=np.asarray(triggers[0], dtype=np.uint64))
            tg.create_dataset("trigger_id", data=np.asarray(triggers[1], dtype=np.uint64))
            if rate_hz is not None:
                tg.attrs["rate_hz"] = rate_hz


@pytest.mark.parametrize("version", [1, "1", "1.0", np.int64(1)])
def test_schema_version_int_and_string_accepted(tmp_path, caplog, version):
    path = tmp_path / "s.h5"
    _write_optical(path, np.arange(5) * 33_333, schema_version=version)
    with caplog.at_level(logging.WARNING):
        acam.ArucoCameraData(str(path))
    assert "schema version" not in caplog.text


def test_schema_version_other_major_warns(tmp_path, caplog):
    path = tmp_path / "s.h5"
    _write_optical(path, np.arange(5) * 33_333, schema_version="2.0")
    with caplog.at_level(logging.WARNING):
        acam.ArucoCameraData(str(path))
    assert "schema version" in caplog.text


# --------------------------------------------------------------------------- #
# 30 Hz trigger grid with dropped frames
# --------------------------------------------------------------------------- #
PERIOD_US = 33_333
N_TRIG = 60
DROPPED = (5, 6, 7, 20, 41)


def _grid_session(path, *, with_triggers=True, mcu_rate=None):
    trig_t = 10_000_000 + np.arange(N_TRIG, dtype=np.int64) * PERIOD_US
    trig_id = np.arange(100, 100 + N_TRIG)
    keep = np.setdiff1d(np.arange(N_TRIG), DROPPED)
    t_rows = trig_t[keep] + (np.arange(keep.size) % 3 - 1) * 4  # a few µs stamp jitter
    t_rows[0] = trig_t[keep[0]]
    _write_optical(path, t_rows, triggers=(trig_t, trig_id) if with_triggers else None)
    if mcu_rate is not None:
        with h5py.File(path, "a") as f:
            f["meta"].attrs["mcu_config_json"] = json.dumps({"trigger": {"rate_hz": mcu_rate}})
    return trig_t, keep


@pytest.mark.parametrize(
    "kw",
    [dict(), dict(with_triggers=False), dict(with_triggers=False, mcu_rate=30)],
    ids=["triggers", "rows_only", "mcu_config"],
)
def test_dropped_frames_become_nan_on_trigger_grid(tmp_path, kw):
    path = tmp_path / "s.h5"
    trig_t, keep = _grid_session(path, **kw)
    data = acam.ArucoCameraData(str(path))

    assert data.frames == N_TRIG  # 55 rows -> 60 frames
    np.testing.assert_allclose(data.frame_rate, 1e6 / PERIOD_US, rtol=1e-3)
    mp = data.rigid_bodies["MP"].positions
    assert np.isnan(mp[list(DROPPED)]).all()
    assert np.isfinite(mp[keep]).all()
    # Frame k sits at trigger k, so x = 30 mm/s * (t_k - t_0).
    np.testing.assert_allclose(mp[keep, 0], (trig_t[keep] - trig_t[0]) * 30e-6, atol=1e-3)
    # Holes carry the nominal trigger time (period from 30 Hz config: +-20 us).
    np.testing.assert_allclose(data.timestamps["t_master_us"], trig_t, atol=25)
    assert data.timestamps["row_present"].sum() == keep.size


def test_frame_intervals_span_real_time(tmp_path):
    from jts.core import FrameInterval

    path = tmp_path / "s.h5"
    _grid_session(path)
    handler = acam.ArucoCameraMotionCaptureData({"type": "aruco_camera"})
    handler.load_data(str(path))
    # Frames 0..29 = 29 trigger periods even though 4 rows are missing.
    T = handler.compute_relative_transform("HP", "MP", FrameInterval(0, 29))
    assert T.shape[0] == 30
    t = handler.frame_times_us(np.arange(30))
    assert (t[-1] - t[0]) == pytest.approx(29 * PERIOD_US, abs=10)
    assert np.isnan(handler.frame_times_us(np.array([-1])))[0]


def test_legacy_rows_without_timestamps_keep_row_layout(tmp_path):
    """Without /optical/t_master_us there is nothing to place, frames stay row-indexed."""
    path = tmp_path / "s.h5"
    _write_optical(path, np.arange(5) * PERIOD_US)
    with h5py.File(path, "a") as f:
        del f["optical/t_master_us"]
    data = acam.ArucoCameraData(str(path))
    assert data.frames == 5
    assert data.grid_period_us is None


def test_connected_intervals_carry_source_frames(tmp_path):
    from jts.core import FrameInterval, InterpolationMethod, MultiIntervalProcessor

    path = tmp_path / "s.h5"
    trig_t, _keep = _grid_session(path)
    handler = acam.ArucoCameraMotionCaptureData({"type": "aruco_camera"})
    handler.load_data(str(path))
    proc = MultiIntervalProcessor(InterpolationMethod.CUBIC, transition_frames=4)
    ivs = [FrameInterval(8, 15), FrameInterval(30, 39)]
    T = proc.process_intervals(
        lambda iv: handler.compute_relative_transform("HP", "MP", iv), ivs, connect=True
    )
    src = proc.source_frames
    assert T.shape[0] == src.shape[0] == 8 + 4 + 10
    np.testing.assert_array_equal(src[:8], np.arange(8, 16))
    np.testing.assert_array_equal(src[8:12], -1)  # synthetic bridge
    np.testing.assert_array_equal(src[12:], np.arange(30, 40))
    # Real rows keep their pose (no duplicated or dropped endpoint frame).
    first = handler.compute_relative_transform("HP", "MP", FrameInterval(30, 30))[0]
    np.testing.assert_allclose(T[12], first)
    t = handler.frame_times_us(src)
    assert np.isnan(t[8:12]).all()
    np.testing.assert_allclose(t[12:], trig_t[30:40], atol=5)


def test_rows_off_by_part_of_a_period_do_not_bias_the_estimated_period(tmp_path):
    """Without trigger information, one early and one late row leave the period exact."""
    t = np.arange(20) * 10_000
    t[5] += 4_900
    t[6] -= 4_900
    path = tmp_path / "s.h5"
    _write_optical(path, t)
    data = acam.ArucoCameraData(str(path))
    assert data.frames == 20
    assert data.grid_period_us == pytest.approx(10_000, rel=1e-6)


def test_period_estimate_when_most_steps_skip_a_frame(tmp_path):
    """Dropped frames make two-period steps the median, the period stays one step."""
    keep = np.r_[0, 1, 3, 5, 7, 8, 10, 12, 14, 15, 17, 19, 21, 22, 24, 26, 28, 29]
    path = tmp_path / "s.h5"
    _write_optical(path, keep * 10_000)
    data = acam.ArucoCameraData(str(path))
    assert data.grid_period_us == pytest.approx(10_000, rel=1e-6)
    assert data.frames == 30
    assert np.isfinite(data.rigid_bodies["MP"].positions[keep]).all()


def test_rows_closer_than_half_a_period_are_logged(tmp_path, caplog):
    t = np.arange(20) * 10_000
    t[8] = t[7] + 2_000
    path = tmp_path / "s.h5"
    _write_optical(path, t)
    with caplog.at_level(logging.WARNING):
        acam.ArucoCameraData(str(path))
    assert "closer than half the estimated frame period" in caplog.text


@pytest.mark.parametrize("with_time", [True, False], ids=["t_master_us", "rows_only"])
def test_optical_datasets_of_different_length_warn(tmp_path, caplog, with_time):
    """A shorter pose dataset is named in a warning, every body keeps the common rows."""
    path = tmp_path / "s.h5"
    _write_optical(path, np.arange(6) * PERIOD_US)
    with h5py.File(path, "a") as f:
        ct = f["optical/pose_ct"][:3]
        del f["optical/pose_ct"]
        f["optical/pose_ct"] = ct
        if not with_time:
            del f["optical/t_master_us"]
    with caplog.at_level(logging.WARNING):
        data = acam.ArucoCameraData(str(path))
    assert "pose_ct 3" in caplog.text
    for body in ("HP", "MP", "CT"):
        assert data.rigid_bodies[body].positions.shape[0] == 3
    assert data.frames == 3


def _rows_on_grid(n, period, drop, jitter, seed=0):
    """Row stamps (whole us) of a grid with dropped frames and stamp jitter."""
    rng = np.random.default_rng(seed)
    keep = np.flatnonzero(rng.random(n) >= drop)
    keep = np.r_[0, keep[keep > 0]]
    t = 1e9 + keep * period + rng.uniform(-jitter, jitter, keep.size)
    t[0] = 1e9
    return np.round(t), keep


@pytest.mark.parametrize("n, period, drop, jitter", [
    (54000, 1e6 / 30, 0.01, 0.0),   # 30 min at 30 Hz, whole-us stamps, 1 % dropped frames
    (3000, 5000.0, 0.10, 250.0),     # 15 s at 200 Hz, 10 % dropped, +-5 % stamp jitter
], ids=["30Hz_30min_rounded", "200Hz_jitter"])
def test_period_fit_without_trigger_information(tmp_path, n, period, drop, jitter):
    """Without /triggers and without a rate, every row lands on its frame of the grid.

    The median step of rounded or jittered stamps is off by more than 1/(2N)
    of a period, which shifted most rows of a long recording by one frame.
    """
    t, keep = _rows_on_grid(n, period, drop, jitter)
    path = tmp_path / "s.h5"
    _write_optical(path, t.astype(np.uint64))
    data = acam.ArucoCameraData(str(path))
    np.testing.assert_array_equal(data.timestamps["row_frame"], keep)
    assert data.grid_period_us == pytest.approx(period, rel=1e-6)
    assert data.frames == keep[-1] + 1


@pytest.mark.parametrize("where", ["triggers_rate_hz", "mcu_config"])
def test_nominal_rate_is_fitted_to_the_rows(tmp_path, where):
    """A nominal 30 Hz (33333.33 us) against real triggers at 33333 us does not drift."""
    n = 60000
    keep = np.setdiff1d(np.arange(n), np.arange(100, n, 997))
    path = tmp_path / "s.h5"
    _write_optical(path, (keep * PERIOD_US).astype(np.uint64))
    with h5py.File(path, "a") as f:
        if where == "mcu_config":
            f["meta"].attrs["mcu_config_json"] = json.dumps({"trigger": {"rate_hz": 30}})
        else:
            f.create_group("triggers").attrs["rate_hz"] = 30.0
    data = acam.ArucoCameraData(str(path))
    np.testing.assert_array_equal(data.timestamps["row_frame"], keep)
    assert data.grid_period_us == pytest.approx(PERIOD_US, rel=1e-9)


def test_rows_off_the_grid_are_named_in_a_warning(tmp_path, caplog):
    """A residual above a quarter period is reported, the other rows stay on the grid."""
    t = np.arange(40) * 10_000
    t[20] += 3_000
    path = tmp_path / "s.h5"
    _write_optical(path, t)
    with caplog.at_level(logging.WARNING):
        data = acam.ArucoCameraData(str(path))
    assert "1 optical rows lie more than a quarter period off the trigger grid" in caplog.text
    np.testing.assert_array_equal(data.timestamps["row_frame"], np.arange(40))
    assert data.grid_period_us == pytest.approx(10_000, rel=1e-9)
