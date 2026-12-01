"""
Synthetic Qualisys QTM ``.mat`` files for the tests.

``write_qtm_mat`` writes the structure that QTM's MATLAB export uses and that
``jts.qualisys.QualysisData`` parses (one struct with ``StartFrame``,
``Frames``, ``FrameRate`` and a ``RigidBodies`` struct). No recorded data is
involved, every pose is generated.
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

from typing import Dict, Tuple

import numpy as np
from scipy.io import savemat
from scipy.spatial.transform import Rotation as R


def write_qtm_mat(path, bodies: Dict[str, Tuple[np.ndarray, np.ndarray]],
                  frame_rate: float = 100.0, start_frame: int = 1) -> None:
    """Write ``bodies`` (name -> ``(positions (F, 3), rotations (F, 3, 3))``) as a QTM export.

    NaN rows are written as they are (QTM writes NaN for frames without a lock).
    """
    names = list(bodies)
    n_frames = len(next(iter(bodies.values()))[0])
    n_bodies = len(names)
    positions = np.empty((n_bodies, 3, n_frames))
    rotations = np.empty((n_bodies, 9, n_frames))
    rpys = np.empty((n_bodies, 3, n_frames))
    residual = np.zeros((n_bodies, 1, n_frames))
    for b, name in enumerate(names):
        pos, rot = bodies[name]
        positions[b] = np.asarray(pos, dtype=np.float64).T
        # QTM stores each matrix column-major (the parser transposes it back).
        rotations[b] = np.asarray(rot, dtype=np.float64).transpose(0, 2, 1).reshape(n_frames, 9).T
        rpys[b] = np.zeros((3, n_frames))
        residual[b, 0, ~np.isfinite(pos).all(axis=1)] = np.nan

    name_cell = np.empty((1, n_bodies), dtype=object)
    filter_cell = np.empty((1, n_bodies), dtype=object)
    cs_cell = np.empty((1, n_bodies), dtype=object)
    for b, name in enumerate(names):
        name_cell[0, b] = name
        filter_cell[0, b] = np.array([[0.0]])
        cs_cell[0, b] = "Global"

    rigid_bodies = {
        "Bodies": float(n_bodies),
        "Name": name_cell,
        "Filter": filter_cell,
        "CoordinateSystem": cs_cell,
        "Positions": positions,
        "Rotations": rotations,
        "RPYs": rpys,
        "Residual": residual,
    }
    record = {
        "File": "synthetic.qtm",
        "Timestamp": "2026-01-01 00:00:00",
        "StartFrame": float(start_frame),
        "Frames": float(n_frames),
        "FrameRate": float(frame_rate),
        "Trajectories": {"Labeled": {"Count": 0.0}},
        "RigidBodies": rigid_bodies,
    }
    savemat(str(path), {"synthetic_qtm": record})


def jaw_bodies(n_frames: int, seed: int = 0, gaps=()) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Headpiece ``HP``, mouthpiece ``MP`` and calibration tool ``CT`` for ``n_frames``.

    ``HP`` rests, ``MP`` opens and closes the jaw (rotation about x and a few
    millimeters of translation) and ``CT`` is the digitizing pointer, placed by
    :func:`point_ct_at` during the calibration intervals. ``gaps`` lists
    ``(body, start, end)`` frame ranges (inclusive) without a pose.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames, dtype=np.float64)
    hp_pos = np.tile([10.0, 20.0, 30.0], (n_frames, 1)) + rng.normal(0, 0.01, (n_frames, 3))
    hp_rot = np.tile(np.eye(3), (n_frames, 1, 1))

    angle = 0.2 * np.sin(2 * np.pi * t / 400.0)
    mp_rot = R.from_euler("x", angle[:, None]).as_matrix()
    mp_pos = np.column_stack([10.0 + 0 * t, 20.0 - 40.0 * angle, 70.0 + 5.0 * angle])

    ct_pos = np.tile([500.0, 500.0, 500.0], (n_frames, 1))
    ct_rot = np.tile(np.eye(3), (n_frames, 1, 1))
    bodies = {"HP": [hp_pos, hp_rot], "MP": [mp_pos, mp_rot], "CT": [ct_pos, ct_rot]}
    for body, start, end in gaps:
        bodies[body][0][start:end + 1] = np.nan
        bodies[body][1][start:end + 1] = np.nan
    return {k: (v[0], v[1]) for k, v in bodies.items()}


def point_ct_at(bodies, body: str, point_in_body: np.ndarray, start: int, end: int) -> None:
    """Place the ``CT`` origin on ``point_in_body`` (in ``body`` coordinates) for frames ``start..end``."""
    pos, rot = bodies[body]
    ct_pos, _ = bodies["CT"]
    for k in range(start, end + 1):
        if np.isfinite(pos[k]).all():
            ct_pos[k] = pos[k] + rot[k] @ np.asarray(point_in_body, dtype=np.float64)
