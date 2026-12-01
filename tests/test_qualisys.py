"""
Unit tests for jts.qualisys module.

The test suite covers:
- Initialization and validation of the RigidBody class.
- Computation of coordinate systems from points.
- Transformation matrix generation from RigidBody data.
- Ensuring correct shapes and values in transformation sequences.
- Error handling for mismatched lengths and invalid inputs.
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

import pytest
import numpy as np

from jts import qualisys as qtm


def test_rigidbody_init_and_validation():
    """
    Test initialization and validation of the RigidBody class:
    - Checks correct assignment of name, positions, and rotations.
    - Ensures shape validation for positions and rotations.
    - Verifies that mismatched lengths raise a ValueError.
    """
    pos = np.random.rand(10, 3)
    rot = np.tile(np.eye(3), (10, 1, 1))
    rb = qtm.RigidBody(name="TestBody", positions=pos, rotations=rot)
    assert rb.name == "TestBody"
    assert rb.positions.shape == (10, 3)  # type: ignore
    assert rb.rotations.shape == (10, 3, 3)  # type: ignore

    # Mismatched lengths should raise ValueError
    with pytest.raises(ValueError):
        qtm.RigidBody(name="Bad", positions=np.zeros((5, 3)), rotations=np.zeros((6, 3, 3)))


def test_compute_coordinate_system():
    """
    Test the compute_coordinate_system static method:
    - Checks that a valid set of 3 points returns a 4x4 transformation matrix.
    - Ensures the last row is [0, 0, 0, 1] (homogeneous coordinates).
    - Verifies that providing fewer than 3 points raises a ValueError.
    """
    pytest.importorskip("sklearn")  # PCA landmark frame
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    T = qtm.QualysisData.compute_coordinate_system(points)
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[3], [0, 0, 0, 1])

    # Should raise ValueError with fewer than 3 points
    with pytest.raises(ValueError):
        qtm.QualysisData.compute_coordinate_system(np.array([[0, 0, 0], [1, 0, 0]]))


def test_T_from_rigid_body():
    """
    Test the T_from_rigid_body function:
    - Checks that the returned transformation sequence has the correct shape.
    - Verifies that translation and rotation components match the input RigidBody.
    """
    N = 5
    pos = np.random.rand(N, 3)
    rot = np.tile(np.eye(3), (N, 1, 1))
    rb = qtm.RigidBody(name="Test", positions=pos, rotations=rot)
    T_seq = qtm.T_from_rigid_body(rb)
    assert T_seq.shape == (N, 4, 4)
    np.testing.assert_allclose(T_seq[:, :3, 3], pos)
    np.testing.assert_allclose(T_seq[:, :3, :3], rot)


def test_frame_interval_ends_are_inclusive():
    """
    Test the inclusive frame-interval convention:
    - T_from_rigid_body and compute_relative_transformations return the same
      number of frames, end - start + 1, for the same interval.
    """
    N = 20
    pos = np.arange(N * 3, dtype=float).reshape(N, 3)
    rot = np.tile(np.eye(3), (N, 1, 1))
    rb1 = qtm.RigidBody(name="A", positions=np.zeros((N, 3)), rotations=rot)
    rb2 = qtm.RigidBody(name="B", positions=pos, rotations=rot)

    T_seq = qtm.T_from_rigid_body(rb2, (5, 9))
    rel = qtm.QualysisData.compute_relative_transformations([rb1, rb2], [(5, 9)])["5-9"]["A-B"]
    assert T_seq.shape[0] == rel.shape[0] == 5
    np.testing.assert_allclose(T_seq[-1, :3, 3], pos[9])
    np.testing.assert_allclose(rel[:, :3, 3], pos[5:10])


def test_relative_transforms_keep_nan_frames():
    """
    Test NaN handling of the relative transforms:
    - A frame without a pose of either body gives a NaN relative pose.
    - The averaged transform ignores NaN frames.
    """
    N = 6
    rot = np.tile(np.eye(3), (N, 1, 1))
    pos = np.tile([1.0, 2.0, 3.0], (N, 1))
    pos[2] = np.nan
    rb1 = qtm.RigidBody(name="A", positions=np.zeros((N, 3)), rotations=rot.copy())
    rb2 = qtm.RigidBody(name="B", positions=pos, rotations=rot.copy())

    rel = qtm.QualysisData.compute_relative_transformations([rb1, rb2], [(0, N - 1)])
    T = rel[f"0-{N - 1}"]["A-B"]
    assert np.isnan(T[2]).all()
    assert np.isfinite(np.delete(T, 2, axis=0)).all()

    avg = qtm.QualysisData.compute_average_transformations([rb1, rb2], [(0, N - 1)])
    np.testing.assert_allclose(avg[f"0-{N - 1}"]["A-B"][:3, 3], [1.0, 2.0, 3.0])


def test_load_qtm_mat_file(tmp_path):
    """
    Test loading a QTM-like .mat file written with scipy.io.savemat:
    - The (1, 1) header fields (StartFrame, Frames, FrameRate) become Python
      scalars, also with NumPy >= 2.4 where int() of a (1, 1) array raises.
    - Positions, rotations and NaN frames of the rigid bodies survive the round trip.
    """
    from scipy.spatial.transform import Rotation as R
    from .synthetic_qtm import write_qtm_mat

    n = 12
    pos = np.arange(n * 3, dtype=float).reshape(n, 3)
    rot = R.from_euler("xyz", np.column_stack([np.linspace(0, 1, n)] * 3)).as_matrix()
    pos[4] = np.nan
    rot[4] = np.nan
    path = tmp_path / "rec.mat"
    write_qtm_mat(path, {"A": (pos, rot), "B": (np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)))},
                  frame_rate=200.0, start_frame=1)

    data = qtm.QualysisData(str(path))
    assert data.frames == n and isinstance(data.frames, int)
    assert data.start_frame == 1 and isinstance(data.start_frame, int)
    assert data.frame_rate == 200.0 and isinstance(data.frame_rate, float)
    assert list(data.rigid_bodies) == ["A", "B"]
    np.testing.assert_allclose(data.rigid_bodies["A"].positions, pos)
    np.testing.assert_allclose(data.rigid_bodies["A"].rotations, rot, atol=1e-12)
    assert np.isnan(data.rigid_bodies["A"].rotations[4]).all()


def test_scalar_helper():
    """Test qtm._scalar on the shapes loadmat returns (0-d, (1,), (1, 1), nested object)."""
    assert qtm._scalar(np.array([[3.0]])) == 3.0
    assert qtm._scalar(np.array([7])) == 7
    obj = np.empty((1, 1), dtype=object)
    obj[0, 0] = np.array([[5.0]])
    assert qtm._scalar(obj) == 5.0
    assert qtm._scalar(2.5) == 2.5
    with pytest.raises(ValueError):
        qtm._scalar(np.array([1.0, 2.0]))
