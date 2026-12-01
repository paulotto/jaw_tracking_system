"""Export units: derivatives per second in the stored unit, CSV == HDF5."""

__author__ = "Paul-Otto Müller"
__copyright__ = "Copyright 2026, Paul-Otto Müller"
__credits__ = ["Paul-Otto Müller"]
__license__ = "CC BY-NC-SA 4.0"
__version__ = "1.2.0"
__maintainer__ = "Paul-Otto Müller"
__status__ = "Development"
__date__ = '01.12.2026'
__url__ = "https://github.com/paulotto/jaw_tracking_system"

import h5py
import numpy as np
import pytest

from jts import core
from jts import helper as hlp

V_MM_S = 12.0  # constant velocity along x
RATE = 30.0


def _constant_velocity(t_s):
    T = np.tile(np.eye(4), (len(t_s), 1, 1))
    T[:, 0, 3] = V_MM_S * t_s
    return T


def _store(path, T, frame_data=None):
    hlp.store_transformations(
        [T], [RATE], path, group_names=["g"], derivative_order=2,
        scale_factor=0.001, unit="m", frame_datasets=[frame_data],
    )


def test_derivatives_in_stored_unit_per_second(tmp_path):
    t_s = np.arange(60) / RATE
    _store(tmp_path / "a.h5", _constant_velocity(t_s))
    with h5py.File(tmp_path / "a.h5", "r") as f:
        g = f["g"]
        np.testing.assert_allclose(g["translations"][:, 0], 0.001 * V_MM_S * t_s)
        v = g["translational_derivative_order_1"][()]
        a = g["translational_derivative_order_2"][()]
        np.testing.assert_allclose(v[:, 0], V_MM_S / 1000.0, rtol=1e-9)  # 0.012 m/s
        np.testing.assert_allclose(v[:, 1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(a, 0.0, atol=1e-9)
        assert g["translational_derivative_order_1"].attrs["unit"] == "m/s"
        assert g["translational_derivative_order_2"].attrs["unit"] == "m/s^2"
        assert g["rotational_derivative_order_1"].attrs["unit"] == "1/s"
        assert g.attrs["derivative_time_basis"] == "sample_rate"


def test_derivatives_use_master_time_across_gaps(tmp_path):
    """Uneven spacing (dropped frames, synthetic bridge) still gives 12 mm/s."""
    k = np.r_[np.arange(0, 20), np.arange(35, 60)]  # 15 frames missing
    t_s = k / RATE
    t_us = 1e9 + t_s * 1e6
    t_us_marked = t_us.copy()
    t_us_marked[20] = np.nan  # a synthetic row: time interpolated
    T = _constant_velocity(t_s)
    T[20, 0, 3] = 0.5 * (T[19, 0, 3] + T[21, 0, 3])
    _store(tmp_path / "b.h5", T, {"t_master_us": t_us_marked})
    with h5py.File(tmp_path / "b.h5", "r") as f:
        g = f["g"]
        assert g.attrs["derivative_time_basis"] == "t_master_us"
        np.testing.assert_allclose(g["translational_derivative_order_1"][:, 0], 0.012, rtol=1e-6)
        assert np.isnan(g["t_master_us"][20])


def test_dropped_frames_make_only_their_own_rows_nan(tmp_path):
    """Each finite run is differentiated with one-sided edges next to a dropped frame."""
    t_s = np.arange(300) / RATE
    T = _constant_velocity(t_s)
    T[::30] = np.nan  # 10 dropped camera frames
    T[100:102] = np.nan  # a two-frame hole
    T[150] = T[151] = np.nan
    T[152] = np.nan
    T[154] = np.nan  # frame 153 is a run of a single row: no derivative
    _store(tmp_path / "d.h5", T, {"t_master_us": t_s * 1e6})
    missing = ~np.isfinite(T[:, 0, 3])
    with h5py.File(tmp_path / "d.h5", "r") as f:
        v = f["g/translational_derivative_order_1"][()]
        a = f["g/translational_derivative_order_2"][()]
    nan_rows = np.isnan(v).any(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(nan_rows), np.flatnonzero(missing | (np.arange(300) == 153)))
    np.testing.assert_allclose(v[~nan_rows, 0], V_MM_S * 0.001, rtol=1e-9)
    np.testing.assert_allclose(a[~nan_rows, 0], 0.0, atol=1e-9)


def test_quaternion_sign_flip_does_not_spike():
    ang = np.linspace(0.0, 0.2, 20)
    T = np.tile(np.eye(4), (20, 1, 1))
    for i, a in enumerate(ang):
        c, s = np.cos(a), np.sin(a)
        T[i, :3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    _trans, rot = hlp.compute_derivatives(T, True, 1, time_s=np.arange(20) / RATE)
    # |dq/dt| = omega / 2 for a steady rotation, without +-2 jumps.
    omega = (ang[1] - ang[0]) * RATE
    np.testing.assert_allclose(np.linalg.norm(rot[0], axis=1), omega / 2, rtol=1e-3)


def test_nan_pose_rows_export_as_nan(tmp_path):
    T = _constant_velocity(np.arange(10) / RATE)
    T[4] = np.nan
    _store(tmp_path / "c.h5", T)
    hlp.save_transformation_to_csv(T, tmp_path / "c.csv", scale_factor=0.001, unit="m")
    with h5py.File(tmp_path / "c.h5", "r") as f:
        assert np.isnan(f["g"]["rotations"][4]).all()
    back = hlp.load_csv_to_transformations(tmp_path / "c.csv")
    assert np.isnan(back[4, :3, :3]).all()
    np.testing.assert_allclose(back[5, 0, 3], 0.001 * T[5, 0, 3])


def test_csv_matches_hdf5_units(tmp_path, monkeypatch):
    config = {
        "data_source": {"type": "qualisys", "filename": "dummy.mat"},
        "analysis": {"calibration": {}, "relative_motion": {"reference_body": "A", "moving_body": "B"},
                     "experiment": {"frame_interval": [0, 9]}, "smoothing": {"enabled": False},
                     "coordinate_transform": {"enabled": False}},
        "output": {"directory": str(tmp_path), "unit": "m", "scale_factor": 0.001,
                   "save_hdf5": True, "save_csv": True, "derivative_order": 1},
    }

    class Dummy:
        frame_rate = RATE

    monkeypatch.setattr(core.JawMotionAnalysis, "_create_motion_data_handler", lambda self: Dummy())
    analysis = core.JawMotionAnalysis(config)
    T = _constant_velocity(np.arange(10) / RATE)
    T[:, 1, 3] = 250.0  # mm
    analysis.trajectories["T_model_origin_mand_landmark_t"] = T
    analysis.active_trajectory = T
    analysis.active_trajectory_label = "raw"
    analysis.save_results()

    csv_path = tmp_path / "jaw_motion_raw.csv"
    header = csv_path.read_text().splitlines()[:2]
    assert header == ["# unit=m", "# tx_m,ty_m,tz_m,qw,qx,qy,qz"]
    csv = np.loadtxt(csv_path, delimiter=",")
    with h5py.File(tmp_path / "jaw_motion.h5", "r") as f:
        g = f["T_model_origin_mand_landmark_t"]
        assert g.attrs["unit"] == "m"
        np.testing.assert_allclose(csv[:, :3], g["translations"][()])
    np.testing.assert_allclose(csv[:, 1], 0.25)
    assert pytest.approx(0.012) == float(np.median(np.diff(csv[:, 0]) * RATE))


def test_derivatives_use_source_frames_without_master_time(tmp_path):
    """Connected intervals of a source without timestamps (Qualisys): two
    bridge rows span 90 missing frames. ``source_frame / sample_rate`` gives
    12 mm/s there, the row index would give 45 times that.
    """
    k = np.r_[np.arange(0, 10), [-1, -1], np.arange(100, 110)]
    t_s = np.r_[np.arange(0, 10), [9 + 91 / 3, 9 + 2 * 91 / 3], np.arange(100, 110)] / RATE
    _store(tmp_path / "d.h5", _constant_velocity(t_s), {"source_frame": k})
    with h5py.File(tmp_path / "d.h5", "r") as f:
        g = f["g"]
        assert g.attrs["derivative_time_basis"] == "source_frame"
        np.testing.assert_allclose(g["translational_derivative_order_1"][:, 0], 0.012, rtol=1e-6)
        np.testing.assert_allclose(g["translational_derivative_order_2"][()], 0.0, atol=1e-9)


def test_derivative_time_axis_bases():
    """t_master_us wins over source_frame, which wins over the row index."""
    frames = np.array([5, 6, -1, 9, 10])
    t, basis = hlp.derivative_time_axis(5, 10.0, source_frame=frames)
    assert basis == "source_frame"
    np.testing.assert_allclose(t, [0.0, 0.1, 0.25, 0.4, 0.5])
    t, basis = hlp.derivative_time_axis(5, 10.0, t_master_us=np.arange(5) * 2e5, source_frame=frames)
    assert basis == "t_master_us"
    np.testing.assert_allclose(t, np.arange(5) * 0.2)
    t, basis = hlp.derivative_time_axis(3, 10.0)
    assert basis == "sample_rate"
    np.testing.assert_allclose(t, [0.0, 0.1, 0.2])
    # Not increasing (e.g. intervals listed out of order): fall back to the row index.
    t, basis = hlp.derivative_time_axis(3, 10.0, source_frame=np.array([7, 3, 4]))
    assert basis == "sample_rate"


def test_derivative_time_axis_logs_a_skipped_basis(caplog):
    """A given t_master_us or source_frame that cannot be used is not dropped silently."""
    with caplog.at_level("WARNING"):
        _t, basis = hlp.derivative_time_axis(3, 10.0, t_master_us=np.array([0.0, 2e5, 1e5]),
                                             source_frame=np.array([0, 1, 2]))
    assert basis == "source_frame"
    assert any("t_master_us is not usable" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING"):
        _t, basis = hlp.derivative_time_axis(3, 10.0, source_frame=np.array([7, 3, 4]))
    assert basis == "sample_rate"
    assert any("source_frame is not usable" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING"):
        hlp.derivative_time_axis(3, 10.0, source_frame=np.array([0, 1, 2]))
    assert not caplog.records


def test_derivative_time_axis_warns_without_sample_rate(caplog):
    for rate in (0, None):
        caplog.clear()
        t, basis = hlp.derivative_time_axis(3, rate)
        assert basis == "sample_rate"
        np.testing.assert_allclose(t, [0.0, 1.0, 2.0])
        assert any("sample rate" in r.getMessage() for r in caplog.records)


class _NoTimes:
    frame_rate = RATE

    def frame_times_us(self, frames):
        return np.full(np.shape(frames), np.nan)


def _analysis(monkeypatch, tmp_path, motion=None, **output):
    config = {
        "data_source": {"type": "qualisys", "filename": "dummy.mat"},
        "analysis": {"calibration": {}, "relative_motion": {"reference_body": "A", "moving_body": "B"},
                     "experiment": {"frame_interval": [0, 9]}, "smoothing": {"enabled": False},
                     "coordinate_transform": {"enabled": False}},
        "output": {"directory": str(tmp_path), "save_csv": False, "derivative_order": 1, **output},
    }
    monkeypatch.setattr(core.JawMotionAnalysis, "_create_motion_data_handler",
                        lambda self: motion or _NoTimes())
    analysis = core.JawMotionAnalysis(config)
    T = _constant_velocity(np.arange(10) / RATE)
    analysis.trajectories["T_model_origin_mand_landmark_t"] = T
    analysis.source_frames = np.arange(10)
    analysis.active_trajectory = T
    analysis.active_trajectory_label = "raw"
    return analysis


def test_all_nan_master_time_not_written(monkeypatch, tmp_path):
    """A source whose frame times are all unknown writes no t_master_us."""
    analysis = _analysis(monkeypatch, tmp_path)
    analysis.save_results()
    with h5py.File(tmp_path / "jaw_motion.h5", "r") as f:
        g = f["T_model_origin_mand_landmark_t"]
        assert "t_master_us" not in g
        assert g.attrs["derivative_time_basis"] == "source_frame"


@pytest.mark.parametrize("key", ["source_frame", "valid", "t_master_us", "translations",
                                 "rotations", "translational_derivative_order_1"])
def test_frame_dataset_reserved_names_rejected(monkeypatch, tmp_path, key):
    analysis = _analysis(monkeypatch, tmp_path)
    analysis.frame_datasets[key] = np.zeros(10)
    with pytest.raises(ValueError, match="reserved"):
        analysis.save_results()


def test_store_rejects_reserved_frame_dataset(tmp_path):
    T = _constant_velocity(np.arange(5) / RATE)
    with pytest.raises(ValueError, match="reserved"):
        _store(tmp_path / "r.h5", T, {"rotations": np.zeros(5)})
    with pytest.raises(ValueError, match="reserved"):
        _store(tmp_path / "r.h5", T, {"rotational_derivative_order_2": np.zeros(5)})
    _store(tmp_path / "r.h5", T, {"gap_filled": np.zeros(5, dtype=bool)})  # extra name is fine


@pytest.mark.parametrize("key", ["extra/gap_filled", "/gap_filled", "", "."])
def test_store_rejects_frame_dataset_names_that_are_not_plain(tmp_path, key):
    """A '/' would write a nested group that the readers and the split lose."""
    T = _constant_velocity(np.arange(5) / RATE)
    with pytest.raises(ValueError, match="plain dataset name"):
        _store(tmp_path / "r.h5", T, {key: np.zeros(5)})


@pytest.mark.parametrize("source", [{"type": "qualisys", "filename": "rec.mat"},
                                    {"type": "aruco_camera", "filename": "rec.mat"}])
def test_append_group_rejects_mat_source_up_front(monkeypatch, source):
    config = {
        "data_source": source,
        "analysis": {"calibration": {}, "relative_motion": {"reference_body": "A", "moving_body": "B"},
                     "experiment": {"frame_interval": [0, 9]}},
        "output": {"hdf5_append_group": "jts"},
    }
    monkeypatch.setattr(core.JawMotionAnalysis, "_create_motion_data_handler", lambda self: _NoTimes())
    with pytest.raises(ValueError, match="hdf5_append_group"):
        core.JawMotionAnalysis(config)


def test_compare_plot_labels_the_stored_derivative_units(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _store(tmp_path / "u.h5", _constant_velocity(np.arange(30) / RATE))
    for component, label in (("translational_velocity", "[m/s]"),
                             ("translational_acceleration", "[m/s^2]"),
                             ("angular_velocity", "[1/s]")):
        fig, axes = hlp.compare_hdf5_trajectories(tmp_path / "u.h5", component=component)
        assert axes[0].get_ylabel().endswith(label), axes[0].get_ylabel()
        plt.close(fig)
    units = hlp.load_hdf5_transformations(tmp_path / "u.h5")["g"]["derivative_units"]
    assert units["translational_velocity"] == units["translational_derivative_order_1"] == "m/s"


def test_compare_plot_labels_files_of_jts_111_per_frame(tmp_path):
    """JTS 1.1.1 wrote derivatives per frame (in mm) without a unit attribute."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as f:
        g = f.create_group("g")
        g.attrs["sample_rate"] = RATE
        g.attrs["unit"] = "m"
        g.create_dataset("translations", data=np.zeros((10, 3)))
        g.create_dataset("rotations", data=np.tile([1.0, 0, 0, 0], (10, 1)))
        g.create_dataset("translational_derivative_order_1", data=np.zeros((10, 3)))
    fig, axes = hlp.compare_hdf5_trajectories(path, component="translational_velocity")
    assert axes[0].get_ylabel().endswith("[per frame]"), axes[0].get_ylabel()
    plt.close(fig)
