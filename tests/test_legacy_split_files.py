"""
Split files of JTS 1.1.1 stored scalar-last quaternions ``[x, y, z, w]``.

The readers recognize them (file attribute ``split_from`` without the group
attribute ``interval_basis``), reorder the quaternions to scalar-first and
warn. Split files of JTS 1.2.0 are read unchanged.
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

import logging

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from jts import helper as hlp

N = 20
GROUP = "T_model_origin_mand_landmark_t"


def _motion():
    angles = np.linspace(0.0, 0.6, N)
    rot = R.from_rotvec(np.c_[0.2 * angles, angles, 0.0 * angles])
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, :3, :3] = rot.as_matrix()
    T[:, :3, 3] = np.c_[angles, 2 * angles, 3 * angles]
    return T, rot


def _legacy_split(path):
    """The layout ``split_hdf5_by_sub_experiments()`` of JTS 1.1.1 wrote."""
    T, rot = _motion()
    with h5py.File(path, "w") as f:
        f.attrs["jts_version"] = "1.1.1"
        f.attrs["split_from"] = "jaw_motion.h5"
        f.attrs["sub_experiment"] = "open_close"
        g = f.create_group(GROUP)
        g.create_dataset("transformations", data=T)
        g.create_dataset("translations", data=T[:, :3, 3])
        g.create_dataset("rotations", data=rot.as_quat())  # scalar-last
        g.attrs["sample_rate"] = 100.0
        g.attrs["unit"] = "mm"
        g.attrs["intervals"] = "[[0, 19]]"
    return T, rot


def test_legacy_split_quaternions_are_reordered_with_a_warning(tmp_path, caplog):
    path = tmp_path / "jaw_motion_open_close.h5"
    T, rot = _legacy_split(path)
    with caplog.at_level(logging.WARNING):
        data = hlp.load_hdf5_transformations(path)[GROUP]
    assert any("scalar-last" in r.getMessage() for r in caplog.records)
    np.testing.assert_allclose(data["transformations"], T, atol=1e-12)
    raw = hlp.load_hdf5_transformations(path, as_matrices=False)[GROUP]["rotations"]
    np.testing.assert_allclose(raw, rot.as_quat(scalar_first=True))


def test_legacy_split_in_precision_analysis_and_plotly_viewer(tmp_path):
    path = tmp_path / "jaw_motion_open_close.h5"
    T, _ = _legacy_split(path)
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    loaded, _, _ = JawMotionPrecisionAnalyzer.load_hdf5_data(path)
    np.testing.assert_allclose(loaded[:, :3, :3], T[:, :3, :3], atol=1e-12)

    pytest.importorskip("plotly")
    from jts.plotly_visualization import JawMotionVisualizer

    viz = JawMotionVisualizer(path)
    np.testing.assert_allclose(viz.data[GROUP]["rotations"], T[:, :3, :3], atol=1e-12)


def test_current_split_files_are_read_unchanged(tmp_path, caplog):
    T, _ = _motion()
    src = tmp_path / "jaw_motion.h5"
    hlp.store_transformations([T], [100.0], src, group_names=[GROUP],
                              frame_datasets=[{"source_frame": np.arange(N)}])
    out = hlp.split_hdf5_by_sub_experiments(src, sub_experiments={"a": [2, 12]},
                                            output_dir=tmp_path / "split")
    with caplog.at_level(logging.WARNING):
        data = hlp.load_hdf5_transformations(out["a"])[GROUP]
    assert not any("scalar-last" in r.getMessage() for r in caplog.records)
    np.testing.assert_allclose(data["transformations"], T[2:13], atol=1e-12)
