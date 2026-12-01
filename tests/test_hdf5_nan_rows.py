"""HDF5 tools on exports with NaN rows (frames without a pose) and rotation round trips."""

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

matplotlib.use("Agg")

from scipy.spatial.transform import Rotation as R  # noqa: E402

from jts import helper as hlp  # noqa: E402

RATE = 50.0


def _trajectory(n=30, nan_rows=(4, 5)):
    T = np.tile(np.eye(4), (n, 1, 1))
    angles = np.linspace(0.0, 0.5, n)
    T[:, :3, :3] = R.from_euler("z", angles[:, None]).as_matrix()
    T[:, 0, 3] = np.arange(n, dtype=float)
    for k in nan_rows:
        T[k] = np.nan
    return T


def test_quaternion_round_trip_keeps_nan_rows():
    T = _trajectory()
    q = hlp.rotations_to_quaternions(T[:, :3, :3])
    back = hlp.quaternions_to_rotations(q)
    assert np.isnan(back[4]).all() and np.isnan(back[5]).all()
    ok = np.isfinite(T).reshape(len(T), -1).all(axis=1)
    np.testing.assert_allclose(back[ok], T[ok, :3, :3], atol=1e-12)
    # A zero-norm quaternion is no rotation either.
    assert np.isnan(hlp.quaternions_to_rotations(np.zeros((1, 4)))).all()


def test_load_and_compare_with_nan_rows(tmp_path):
    path = tmp_path / "nan.h5"
    T = _trajectory()
    hlp.store_transformations([T, T], [RATE, RATE], path, group_names=["raw", "smooth"],
                              derivative_order=2)
    data = hlp.load_hdf5_transformations(path)
    Tl = data["raw"]["transformations"]
    assert np.isnan(Tl[4, :3, :3]).all()
    np.testing.assert_allclose(Tl[6], T[6], atol=1e-12)
    for component in ("translations", "rotations_euler", "rotations_rotvec"):
        hlp.compare_hdf5_trajectories(path, component=component)


def test_split_writes_scalar_first_quaternions_and_export_units(tmp_path):
    path = tmp_path / "jaw_motion.h5"
    T = _trajectory()
    hlp.store_transformations([T], [RATE], path, group_names=["g"], derivative_order=2,
                              scale_factor=0.001, unit="m")
    out = hlp.split_hdf5_by_sub_experiments(
        path, sub_experiments={"part": [[0, 9], [15, 24]]}, output_dir=tmp_path / "split"
    )
    with h5py.File(out["part"], "r") as f:
        g = f["g"]
        q = g["rotations"][()]
        assert g["translational_derivative_order_1"].attrs["unit"] == "m/s"
        assert g["rotational_derivative_order_1"].attrs["unit"] == "1/s"
        v = g["translational_derivative_order_1"][()]
    # Scalar-first, as written by store_transformations and read by the loader.
    expected = hlp.rotations_to_quaternions(T[np.r_[0:10, 15:25], :3, :3])
    np.testing.assert_allclose(q, expected, atol=1e-12, equal_nan=True)
    # 1 mm per frame at 50 Hz is 0.05 m/s away from the NaN rows and the joint.
    np.testing.assert_allclose(v[12:18, 0], 0.05, rtol=1e-9)
    loaded = hlp.load_hdf5_transformations(out["part"])["g"]["transformations"]
    np.testing.assert_allclose(loaded[-1, :3, :3], T[24, :3, :3], atol=1e-12)


def _gap_file(path, n=30):
    """Export with a missing first frame and a gap, written with per-row datasets."""
    T = _trajectory(n, nan_rows=(0, 4, 5, 8))
    frames = np.r_[np.arange(0, 10), [-1, -1], np.arange(40, 40 + n - 12)]
    hlp.store_transformations([T], [RATE], path, group_names=["g"], derivative_order=2,
                              frame_datasets=[{"source_frame": frames}])
    return T, frames


def test_visualize_hdf5_trajectory_with_gaps(tmp_path):
    import matplotlib.pyplot as plt

    _gap_file(tmp_path / "g.h5")
    fig, ax = hlp.visualize_hdf5_trajectory(tmp_path / "g.h5", frame_step=4)
    for lim in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()):
        assert np.isfinite(lim).all() and lim[1] > lim[0]
    plt.close(fig)


def test_plot_trajectories_3d_arrows_with_gaps():
    import matplotlib.pyplot as plt

    T = _trajectory(nan_rows=(0, 4, 5))
    fig, ax = hlp.plot_trajectories([T], plot_rot=True, sample_rate=1, axes_label_fontsize=10)
    segments = [np.asarray(c._segments3d) for c in ax.collections if hasattr(c, "_segments3d")]
    assert segments, "no frame arrows drawn"
    for seg in segments:
        assert np.isfinite(seg).all()
    plt.close(fig)


def test_precision_analysis_loads_gaps(tmp_path):
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    T, _ = _gap_file(tmp_path / "g.h5")
    loaded, rate, _meta = JawMotionPrecisionAnalyzer.load_hdf5_data(tmp_path / "g.h5", "g")
    assert rate == RATE
    assert np.isnan(loaded[4, :3, :3]).all()
    np.testing.assert_allclose(loaded[6, :3, :3], T[6, :3, :3], atol=1e-12)


def _viewer(tmp_path):
    import pytest
    pytest.importorskip("plotly")
    from jts.plotly_visualization import JawMotionVisualizer

    _gap_file(tmp_path / "g.h5")
    return JawMotionVisualizer(tmp_path / "g.h5")


def test_plotly_3d_frames_with_gaps(tmp_path):
    """Coordinate-frame glyphs only at frames with a pose, finite sizes."""
    viz = _viewer(tmp_path)
    fig3d = viz.plot_trajectory_3d(show_frames=True, frame_step=4)
    cones = [t for t in fig3d.data if t.type == "cone"]
    assert len(cones) == 3 * 5  # rows 0, 4, 8 have no pose; 12..28 do
    for trace in cones:
        assert np.isfinite([trace.x[0], trace.u[0], trace.sizeref]).all()
    assert fig3d.data[1].x[0] == viz.data["g"]["translations"][1, 0]  # start = first pose


def test_plotly_rotation_traces_keep_gaps(tmp_path):
    """Frames without a pose are gaps in the rotation traces, not identity rotations."""
    viz = _viewer(tmp_path)
    assert np.isnan(viz.data["g"]["rotations"][4]).all()
    roll = viz.plot_components_2d().data[3]
    assert np.isnan(roll.y[4]) and np.isfinite(roll.y[6])


def test_plotly_2d_time_axis_from_source_frames(tmp_path):
    """30 missing source frames between rows 9 and 12 show on the time axis."""
    viz = _viewer(tmp_path)
    assert viz.data["g"]["time_basis"] == "source_frame"
    trace = viz.plot_components_2d(components=["translation"]).data[0]
    np.testing.assert_allclose(trace.x[12] - trace.x[9], (40 - 9) / RATE)


def test_plotly_static_export_without_chrome(tmp_path, monkeypatch):
    """Without Chrome, Kaleido fails and matplotlib writes the file, also SVG."""
    import pytest
    viz = _viewer(tmp_path)
    pytest.importorskip("kaleido")
    fig2d = viz.plot_components_2d()
    fig3d = viz.plot_trajectory_3d(show_frames=False)

    def _no_chrome(*args, **kwargs):
        raise RuntimeError("Kaleido requires Google Chrome to be installed")

    monkeypatch.setattr(type(fig2d), "write_image", _no_chrome)
    for fig, name in ((fig2d, "c"), (fig3d, "d")):
        for fmt in ("svg", "png"):
            viz.export_for_latex(fig, tmp_path / f"{name}.{fmt}", format=fmt)
            assert (tmp_path / f"{name}.{fmt}").stat().st_size > 0
    assert "<svg" in (tmp_path / "d.svg").read_text()
