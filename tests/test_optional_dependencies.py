"""
The error for a missing optional package names the extra that installs it.

plotly and kaleido come with ``jaw-tracking-system[viz]``, qtm-rt with
``jaw-tracking-system[streaming]``. The missing package is simulated by a
``None`` entry in ``sys.modules``.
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

import importlib
import sys

import pytest


def _import_without(monkeypatch, module, *missing):
    for name in missing:
        monkeypatch.setitem(sys.modules, name, None)
    for name in [m for m in sys.modules if m == module]:
        monkeypatch.delitem(sys.modules, name)
    return importlib.import_module(module)


def test_missing_plotly_names_the_viz_extra(monkeypatch):
    with pytest.raises(ImportError, match=r"jaw-tracking-system\[viz\]"):
        _import_without(monkeypatch, "jts.plotly_visualization",
                        "plotly", "plotly.graph_objects", "plotly.subplots")


def test_missing_qtm_rt_names_the_streaming_extra(monkeypatch):
    with pytest.raises(ImportError, match=r"jaw-tracking-system\[streaming\]"):
        _import_without(monkeypatch, "jts.qualisys_streaming", "qtm_rt")


def test_missing_kaleido_names_the_viz_extra(monkeypatch, tmp_path):
    pytest.importorskip("plotly")
    import plotly.graph_objects as go
    from jts.plotly_visualization import JawMotionVisualizer

    monkeypatch.setitem(sys.modules, "kaleido", None)
    viz = JawMotionVisualizer.__new__(JawMotionVisualizer)
    with pytest.raises(ImportError, match=r"jaw-tracking-system\[viz\]"):
        viz.export_for_latex(go.Figure(), tmp_path / "f.pdf")
