"""
The command line interface on the shipped template configuration.

``config/config.json`` is run unchanged except for the data file and the
output directory, on a synthetic Qualisys export with the bodies, frame
intervals and landmarks the template names.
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

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from .synthetic_qtm import jaw_bodies, point_ct_at, write_qtm_mat

TEMPLATE = Path(__file__).resolve().parents[1] / "config" / "config.json"
N_FRAMES = 30000  # the template intervals end at frame 29500

# Landmarks in the body frames: incisor, left and right first molar.
MAND_POINTS = np.array([[0.0, -10.0, 25.0], [22.0, -5.0, 0.0], [-22.0, -5.0, 0.0]])
MAX_POINTS = np.array([[0.0, -120.0, 70.0], [24.0, -116.0, 43.0], [-24.0, -116.0, 43.0]])


def template_session(tmp_path, gaps=()):
    """Synthetic recording for the template config (returns the config dict)."""
    config = json.loads(TEMPLATE.read_text())
    bodies = jaw_bodies(N_FRAMES, gaps=gaps)
    for body, key, points in (("MP", "mandibular", MAND_POINTS), ("HP", "maxillary", MAX_POINTS)):
        for point, cfg in zip(points, config["analysis"]["calibration"][key]["points"]):
            point_ct_at(bodies, body, point, *cfg["frame_interval"])
    mat = tmp_path / "data.mat"
    write_qtm_mat(mat, bodies, frame_rate=100.0)
    config["data_source"]["filename"] = str(mat)
    config["output"]["directory"] = str(tmp_path / "out")
    return config


def run_cli(monkeypatch, tmp_path, config):
    """Run ``jts-analysis <config>`` in-process with a non-interactive backend."""
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from jts import core

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["jts-analysis", str(cfg_path)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # plt.show() on Agg
        core.main()
    plt.close("all")
    return Path(config["output"]["directory"])


def test_cli_runs_template_config(monkeypatch, tmp_path):
    """
    Test the CLI on the template config:
    - The calibration skips the non-body entries ``mode`` and ``online_config``.
    - The analysis writes the CSV and the HDF5 file with both trajectory groups.
    """
    config = template_session(tmp_path)
    out = run_cli(monkeypatch, tmp_path, config)

    start, end = config["analysis"]["experiment"]["frame_interval"]
    n = end - start + 1
    csv = out / "jaw_motion_smoothed.csv"
    assert csv.exists()
    assert np.loadtxt(csv, delimiter=",").shape == (n, 7)
    with h5py.File(out / "jaw_motion.h5", "r") as f:
        assert set(f) == {"T_model_origin_mand_landmark_t", "T_model_origin_mand_landmark_t_smooth"}
        g = f["T_model_origin_mand_landmark_t"]
        assert g["translations"].shape == (n, 3)
        assert g.attrs["unit"] == "m"
        np.testing.assert_array_equal(g["source_frame"][()], np.arange(start, end + 1))
        assert np.isfinite(g["translations"][()]).all()
