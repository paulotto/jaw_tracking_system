"""Stored quaternions keep one sign along a trajectory (HDF5, split files, CSV)."""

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
from scipy.spatial.transform import Rotation as R

from jts import helper as hlp


def _flipping_trajectory(n=40):
    """Rotation about x through -pi/2, where SciPy's quaternion changes sign.

    Row 25 has no pose, so the sign must also carry across a gap.
    """
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = R.from_euler("x", np.linspace(-1.2, -2.0, n)[:, None]).as_matrix()
    T[:, 0, 3] = np.arange(n, dtype=float)
    T[25] = np.nan
    return T


def _assert_one_sign(q):
    q = np.asarray(q, dtype=np.float64)
    ok = np.isfinite(q).all(axis=1)
    qf = q[ok]
    assert np.all(np.sum(qf[:-1] * qf[1:], axis=1) > 0.0)
    assert np.isnan(q[~ok]).all()


def test_raw_quaternions_flip():
    """The trajectory used below does flip without the continuity step."""
    q = hlp.rotations_to_quaternions(_flipping_trajectory()[:, :3, :3])
    qf = q[np.isfinite(q).all(axis=1)]
    assert np.any(np.sum(qf[:-1] * qf[1:], axis=1) < 0.0)


def test_store_transformations_sign_continuous(tmp_path):
    T = _flipping_trajectory()
    hlp.store_transformations([T], [100.0], tmp_path / "a.h5", group_names=["g"])
    with h5py.File(tmp_path / "a.h5", "r") as f:
        q = f["g/rotations"][()]
    _assert_one_sign(q)
    # Same rotations as before, only the sign is chosen.
    back = hlp.quaternions_to_rotations(q)
    ok = np.isfinite(back).reshape(len(back), -1).all(axis=1)
    np.testing.assert_allclose(back[ok], T[ok, :3, :3], atol=1e-12)


def test_split_sign_continuous(tmp_path):
    T = _flipping_trajectory()
    hlp.store_transformations([T], [100.0], tmp_path / "a.h5", group_names=["g"])
    out = hlp.split_hdf5_by_sub_experiments(
        tmp_path / "a.h5", sub_experiments={"part": [[0, 10], [12, 39]]}, output_dir=tmp_path
    )
    with h5py.File(out["part"], "r") as f:
        _assert_one_sign(f["g/rotations"][()])


def test_csv_sign_continuous(tmp_path):
    T = _flipping_trajectory()
    hlp.save_transformation_to_csv(T, tmp_path / "a.csv")
    data = np.loadtxt(tmp_path / "a.csv", delimiter=",")
    _assert_one_sign(data[:, 3:])
