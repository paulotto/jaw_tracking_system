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
N_FRAMES = 27500  # the template intervals end at frame 27000

# Landmarks in the body frames (incisor, left and right first molar).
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


def run_cli(monkeypatch, tmp_path, config, *flags):
    """Run ``jts-analysis <config> [flags]`` in-process with a non-interactive backend."""
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from jts import core

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["jts-analysis", str(cfg_path), *flags])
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
        assert g["valid"].attrs["note"].startswith("True for a row with a measured pose")
        # The stored config keeps no local directories (absolute paths of the
        # data source and the output directory are cut to their last component).
        stored = json.loads(f.attrs["config"])
        assert stored["data_source"]["filename"] == "data.mat"
        assert stored["output"]["directory"] == "out"
        for name in f:
            assert str(tmp_path) not in f[name].attrs["metadata"]
            assert str(tmp_path) not in f[name].attrs["config"]


def _record_show_and_tex(monkeypatch):
    import matplotlib.pyplot as plt
    from jts import helper as hlp

    calls = {"show": 0, "tex": 0}
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.__setitem__("show", calls["show"] + 1))
    monkeypatch.setattr(hlp, "enable_tex_font", lambda: calls.__setitem__("tex", calls["tex"] + 1))
    return calls


def test_cli_honors_show_plots_and_use_tex_font(monkeypatch, tmp_path):
    """With show_plots false no figure is shown, and the saved plots are still written.
    With use_tex_font true the plots use LaTeX fonts.
    """
    import matplotlib.pyplot as plt

    calls = _record_show_and_tex(monkeypatch)
    config = template_session(tmp_path)
    config["visualization"]["show_plots"] = False
    config["visualization"]["use_tex_font"] = True
    config["output"]["save_plots"] = True
    open_before = len(plt.get_fignums())
    from jts import core

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["jts-analysis", str(cfg_path)])
    core.main()
    assert calls == {"show": 0, "tex": 1}
    # The figures kept for saving are closed once they are written.
    assert len(plt.get_fignums()) == open_before
    plt.close("all")
    out = Path(config["output"]["directory"])
    assert any(out.rglob("*.png"))


def test_cli_flags_plot_and_latex_override_the_config(monkeypatch, tmp_path):
    calls = _record_show_and_tex(monkeypatch)
    config = template_session(tmp_path)
    config["visualization"]["show_plots"] = False
    config["visualization"]["use_tex_font"] = False
    run_cli(monkeypatch, tmp_path, config, "--plot", "--latex")
    assert calls["show"] > 0 and calls["tex"] == 1


def test_enable_tex_font_needs_a_latex_installation(monkeypatch, caplog):
    import shutil
    import matplotlib
    from jts import helper as hlp

    monkeypatch.setattr(hlp, "USE_TEX_FONT", hlp.USE_TEX_FONT)  # restored afterwards
    with matplotlib.rc_context():
        monkeypatch.setattr(shutil, "which", lambda name: None)
        with caplog.at_level("WARNING"):
            assert hlp.enable_tex_font() is False
        assert "no LaTeX installation" in caplog.text
        assert not matplotlib.rcParams["text.usetex"]
        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        assert hlp.enable_tex_font() is True
        assert matplotlib.rcParams["text.usetex"]


def test_template_sub_experiments_lie_in_the_experiment_interval():
    """Otherwise the split of a template export finds no frames for them."""
    experiment = json.loads(TEMPLATE.read_text())["analysis"]["experiment"]
    start, end = experiment["frame_interval"]
    for name, intervals in experiment["sub_experiments"].items():
        intervals = intervals if isinstance(intervals[0], list) else [intervals]
        for a, b in intervals:
            assert start <= a <= b <= end, (name, a, b)


def _key_paths(node, prefix=""):
    paths = set()
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            paths |= {path} | _key_paths(value, path)
    return paths


def test_commented_example_in_config_readme_has_the_template_layout():
    """The example in config/README.md, without its comments, nests every key like
    config.json (it only adds output.hdf5_append_group)."""
    import re

    text = (TEMPLATE.parent / "README.md").read_text()
    block = text.split("```json\n", 1)[1].split("\n```", 1)[0]
    example = json.loads("\n".join(re.sub(r"\s+//.*$", "", line) for line in block.split("\n")))
    template = json.loads(TEMPLATE.read_text())
    assert _key_paths(template) - _key_paths(example) == set()
    assert _key_paths(example) - _key_paths(template) == {"output.hdf5_append_group"}


@pytest.mark.parametrize("save_plots", [False, True])
def test_runs_leave_no_figure_open(monkeypatch, tmp_path, save_plots):
    """Two runs in one process with show_plots false leave no figure open."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from jts import core

    _record_show_and_tex(monkeypatch)
    plt.close("all")
    config = template_session(tmp_path)
    config["visualization"]["show_plots"] = False
    config["output"]["save_plots"] = save_plots
    for _ in range(2):
        core.JawMotionAnalysis(json.loads(json.dumps(config))).run_analysis()
        assert plt.get_fignums() == []
    out = Path(config["output"]["directory"])
    assert any(out.rglob("*.png")) == save_plots


@pytest.mark.parametrize("where, message", [
    ("calibration", r"Calibration interval of 'incisor_mand' \(mandibular\) \[30000, 30100\] does "
                    r"not lie in the recording, which has 27500 frames"),
    ("experiment", r"Experiment interval \(analysis.experiment.frame_interval\) \[28000, 29000\] "
                   r"does not lie in the recording, which has 27500 frames"),
])
def test_intervals_outside_the_recording_are_named(tmp_path, where, message):
    from jts import core

    config = template_session(tmp_path)
    config["visualization"]["show_plots"] = False
    if where == "calibration":
        point = config["analysis"]["calibration"]["mandibular"]["points"][0]
        point["name"] = "incisor_mand"
        point["frame_interval"] = [30000, 30100]
    else:
        config["analysis"]["experiment"]["frame_interval"] = [28000, 29000]
        config["analysis"]["experiment"]["use_sub_experiments"] = False
    with pytest.raises(ValueError, match=message):
        core.JawMotionAnalysis(config).run_analysis()


def test_interval_ending_after_the_recording_is_cut_with_a_warning(tmp_path, caplog):
    import logging
    from jts import core

    config = template_session(tmp_path)
    config["visualization"]["show_plots"] = False
    config["analysis"]["experiment"]["use_sub_experiments"] = False
    config["analysis"]["experiment"]["frame_interval"] = [27000, 27600]
    analysis = core.JawMotionAnalysis(config)
    with caplog.at_level(logging.WARNING):
        analysis.run_analysis()
    assert "ends after the last frame of the recording (27500 frames)" in caplog.text
    np.testing.assert_array_equal(analysis.source_frames, np.arange(27000, 27500))
