"""HDF5 tools on exports with NaN rows (frames without a pose) and rotation round trips."""

__author__ = "Paul-Otto Müller"
__copyright__ = "Copyright 2026, Paul-Otto Müller"
__credits__ = ["Paul-Otto Müller"]
__license__ = "CC BY-NC-SA 4.0"
__version__ = "1.1.1"
__maintainer__ = "Paul-Otto Müller"
__status__ = "Development"
__date__ = '04.02.2026'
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
