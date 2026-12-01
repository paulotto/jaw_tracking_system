"""
HDF5 readers on a multimodal ``session.h5`` after ``output.hdf5_append_group``.

The session holds camera data, metadata and a root dataset next to the JTS
group ``/jts``. Every reader of the package must find the trajectories under
``/jts`` and skip the rest.
"""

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
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from jts import helper as hlp  # noqa: E402

RAW = "T_model_origin_mand_landmark_t"
SMOOTH = "T_model_origin_mand_landmark_t_smooth"
N = 30


def _session(path):
    with h5py.File(path, "w") as f:
        f.create_group("meta").attrs["schema_version"] = 1
        opt = f.create_group("optical")
        opt.create_dataset("pose_cra", data=np.tile(np.eye(4), (N, 1, 1)))
        opt.create_dataset("t_master_us", data=np.arange(N) * 1e4)
        f.create_dataset("session_note", data=np.arange(3))
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, 0, 3] = np.arange(N, dtype=float)
    frames = {"source_frame": np.arange(N), "valid": np.isfinite(T[:, 0, 3]),
              "t_master_us": np.arange(N) * 1e4}
    hlp.store_transformations([T, T], [100.0, 100.0], path, group_names=[RAW, SMOOTH],
                              derivative_order=2, mode="a", parent_group="jts",
                              frame_datasets=[frames, frames])
    return T


@pytest.fixture
def session(tmp_path):
    path = tmp_path / "session.h5"
    _session(path)
    return path


def test_find_trajectory_groups(session):
    with h5py.File(session, "r") as f:
        assert hlp.find_trajectory_groups(f) == [f"jts/{RAW}", f"jts/{SMOOTH}"]
        assert hlp.find_trajectory_groups(f, "jts") == [f"jts/{RAW}", f"jts/{SMOOTH}"]
        assert hlp.find_trajectory_groups(f, f"/jts/{RAW}") == [f"jts/{RAW}"]
        assert hlp.find_trajectory_groups(f, "optical") == []
        assert hlp.find_trajectory_groups(f, "missing") == []


def test_load_hdf5_transformations_session(session):
    data = hlp.load_hdf5_transformations(session)
    assert list(data) == [f"jts/{RAW}", f"jts/{SMOOTH}"]
    assert list(hlp.load_hdf5_transformations(session, "jts")) == list(data)
    one = hlp.load_hdf5_transformations(session, f"jts/{RAW}")[f"jts/{RAW}"]
    assert one["transformations"].shape == (N, 4, 4)
    fd = one["frame_data"]
    assert set(fd) == {"source_frame", "valid", "t_master_us"}
    np.testing.assert_array_equal(fd["source_frame"], np.arange(N))
    assert fd["valid"].all()
    with pytest.raises(ValueError):
        hlp.load_hdf5_transformations(session, "optical")


def test_inspect_and_plots_on_session(session, tmp_path):
    info = hlp.inspect_hdf5(session, verbose=True)
    assert list(info) == [f"jts/{RAW}", f"jts/{SMOOTH}"]
    assert info[f"jts/{RAW}"]["num_frames"] == N
    fig, _ = hlp.visualize_hdf5_trajectory(session, group_name="jts", frame_step=5)
    plt.close(fig)
    fig, _ = hlp.compare_hdf5_trajectories(session)
    plt.close(fig)
    fig, _ = hlp.compare_hdf5_trajectories(session, component="translational_velocity")
    plt.close(fig)


def test_split_session(session, tmp_path):
    out = hlp.split_hdf5_by_sub_experiments(session, sub_experiments={"a": [2, 12]},
                                            output_dir=tmp_path / "split")
    with h5py.File(out["a"], "r") as f:
        assert f[f"jts/{RAW}/translations"].shape == (11, 3)
        np.testing.assert_array_equal(f[f"jts/{RAW}/source_frame"][()], np.arange(2, 13))
        np.testing.assert_allclose(f[f"jts/{RAW}/t_master_us"][()], np.arange(2, 13) * 1e4)
        assert f[f"jts/{RAW}"].attrs["derivative_time_basis"] == "t_master_us"


def test_precision_analysis_on_session(session):
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    T, rate, meta = JawMotionPrecisionAnalyzer.load_hdf5_data(session)
    assert T.shape == (N, 4, 4) and rate == 100.0
    T2, _, _ = JawMotionPrecisionAnalyzer.load_hdf5_data(session, "jts")
    np.testing.assert_array_equal(T, T2)


def test_plotly_viewer_on_session(session):
    pytest.importorskip("plotly")
    from jts.plotly_visualization import JawMotionVisualizer

    viz = JawMotionVisualizer(session)
    assert viz.get_available_groups() == [f"jts/{RAW}", f"jts/{SMOOTH}"]


def test_rerun_into_session_replaces_the_earlier_jts_output(session):
    """A re-run without smoothing leaves no smoothed group of the earlier run behind."""
    T = np.tile(np.eye(4), (10, 1, 1))
    hlp.store_transformations([T], [100.0], session, group_names=[RAW], mode="a",
                              parent_group="jts")
    with h5py.File(session, "r") as f:
        assert list(f["jts"]) == [RAW]
        assert f[f"jts/{RAW}/translations"].shape == (10, 3)
        # Capture data next to the JTS group is untouched.
        assert f["optical/pose_cra"].shape == (N, 4, 4)
        assert f["meta"].attrs["schema_version"] == 1


def test_append_into_a_group_jts_did_not_write_keeps_its_contents(session):
    T = np.tile(np.eye(4), (10, 1, 1))
    hlp.store_transformations([T], [100.0], session, group_names=[RAW], mode="a",
                              parent_group="optical")
    with h5py.File(session, "r") as f:
        assert set(f["optical"]) == {"pose_cra", "t_master_us", RAW}


def test_plotly_animation_of_a_session_group(session, tmp_path):
    """The animation file name of a group below /jts has no subfolder."""
    pytest.importorskip("plotly")
    from jts.plotly_visualization import visualize_hdf5_file

    out = tmp_path / "out"
    visualize_hdf5_file(session, output_dir=out, show_interactive=False, export_formats=[],
                        create_animation=True)
    assert (out / f"session_jts_{RAW}_animation.html").is_file()


def test_split_of_a_parent_group(session, tmp_path):
    """group_names accepts a parent group like the other readers."""
    out = hlp.split_hdf5_by_sub_experiments(session, sub_experiments={"a": [2, 12]},
                                            output_dir=tmp_path / "split", group_names=["jts"],
                                            copy_all_groups=False)
    with h5py.File(out["a"], "r") as f:
        assert sorted(f["jts"]) == [RAW, SMOOTH]
    with pytest.raises(ValueError, match="not a trajectory group"):
        hlp.split_hdf5_by_sub_experiments(session, sub_experiments={"a": [2, 12]},
                                          output_dir=tmp_path / "split", group_names=["emg"],
                                          copy_all_groups=False)
