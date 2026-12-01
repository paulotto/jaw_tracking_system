"""
Tests for the jts.precision_analysis module, focusing on unit handling in load_hdf5_data.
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

import numpy as np
import h5py
import tempfile
import pytest

from pathlib import Path
from jts.precision_analysis import JawMotionPrecisionAnalyzer


def create_hdf5_with_unit(unit, translation_value=1.0):
    """
    Helper to create an in-memory HDF5 file with a given unit and translation value.
    Returns the file path.
    """
    tmp = tempfile.NamedTemporaryFile(suffix='.h5', delete=False)
    with h5py.File(tmp.name, 'w') as f:
        group = f.create_group('test')
        # Single translation, single rotation
        group.create_dataset('translations', data=np.array([[translation_value, 0, 0]]))
        group.create_dataset('rotations', data=np.array([np.eye(3)]))
        group.attrs['sample_rate'] = 100.0
        group.attrs['unit'] = unit
    return tmp.name


def test_analyze_precision_identity():
    """
    Test analyze_precision on identity transforms (should yield zero error metrics).
    """
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    N = 20
    T = np.tile(np.eye(4), (N, 1, 1))
    analyzer = JawMotionPrecisionAnalyzer(cutoff_frequency=2.0)
    metrics = analyzer.analyze_precision(T, sample_rate=100)

    assert metrics.rms_translation == pytest.approx(0)
    assert metrics.mean_translation_error == pytest.approx(0)
    assert metrics.max_translation_error == pytest.approx(0)
    assert metrics.rms_rotation == pytest.approx(0)
    assert metrics.mean_rotation_error == pytest.approx(0)
    assert metrics.max_rotation_error == pytest.approx(0)
    assert metrics.snr_translation == pytest.approx(float('inf'))
    assert metrics.snr_rotation == pytest.approx(float('inf'))


def test_filter_transformations_lowpass():
    """
    Test that filter_transformations smooths out high-frequency noise.
    """
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    N = 100
    T = np.tile(np.eye(4), (N, 1, 1))

    # Add high-frequency noise to translation
    T[:, 0, 3] += np.sin(np.linspace(0, 20 * np.pi, N)) * 0.5
    analyzer = JawMotionPrecisionAnalyzer(cutoff_frequency=2.0)
    filtered = analyzer.filter_transformations(T, sample_rate=100)

    # The filtered signal should have much less variance than the noisy one
    assert np.var(filtered[:, 0, 3]) < np.var(T[:, 0, 3])


def test_compute_frequency_spectrum_shape():
    """
    Test compute_frequency_spectrum returns correct keys and array shapes.
    """
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    N = 64
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, 0, 3] = np.linspace(0, 10, N)
    analyzer = JawMotionPrecisionAnalyzer()
    result = analyzer.compute_frequency_spectrum(T, sample_rate=64, plot=False)

    # Should contain keys for translation and rotation axes and magnitudes
    for key in ['trans_X', 'trans_Y', 'trans_Z', 'trans_magnitude', 'rot_X', 'rot_Y', 'rot_Z', 'rot_magnitude']:
        assert key in result
        f, psd = result[key]
        assert f.shape == psd.shape
        assert len(f) > 0


def test_cutoff_suggestions_monotonic():
    """
    Test that cutoff suggestions are monotonic for a simple ramp signal.
    """
    from jts.precision_analysis import JawMotionPrecisionAnalyzer

    N = 128
    T = np.tile(np.eye(4), (N, 1, 1))
    T[:, 0, 3] = np.linspace(0, 10, N)
    analyzer = JawMotionPrecisionAnalyzer()
    suggestions = analyzer.compute_cutoff_suggestions(T, sample_rate=64)

    # All suggestions should be positive and within Nyquist
    for v in suggestions.values():
        assert v >= 0
        assert v < 32


def test_export_metrics_csv(tmp_path):
    """
    Test export_metrics writes a CSV with correct metrics and metadata.
    """
    from jts.precision_analysis import JawMotionPrecisionAnalyzer, PrecisionMetrics
    import pandas as pd

    # Create dummy metrics
    metrics = PrecisionMetrics(
        rms_translation=1.1,
        rms_translation_per_axis=np.array([1.0, 2.0, 3.0]),
        std_translation=np.array([0.1, 0.2, 0.3]),
        mean_translation_error=1.2,
        rms_rotation=2.1,
        rms_rotation_per_axis=np.array([2.0, 3.0, 4.0]),
        std_rotation=0.4,
        mean_rotation_error=2.2,
        max_translation_error=1.3,
        max_rotation_error=2.3,
        snr_translation=30.0,
        snr_rotation=40.0,
        power_spectrum_freq=np.array([1, 2, 3]),
        power_spectrum_trans=np.array([0.1, 0.2, 0.3]),
        power_spectrum_rot=np.array([0.2, 0.3, 0.4])
    )

    out_file = tmp_path / "metrics.csv"
    meta = {"unit": "mm", "original_unit": "cm"}
    JawMotionPrecisionAnalyzer.export_metrics(metrics, out_file, metadata=meta)
    df = pd.read_csv(out_file)

    # Check that key metrics and metadata are present
    assert "Translation RMS (magnitude) (mm)" in df["Metric"].values
    assert "Original Data Unit" in df["Metric"].values
    assert "Analysis Unit" in df["Metric"].values
    assert df[df["Metric"] == "Original Data Unit"]["Value"].iloc[0] == "cm"
    assert df[df["Metric"] == "Analysis Unit"]["Value"].iloc[0] == "mm"


def test_store_and_load_roundtrip(tmp_path):
    """
    Integration test: store with helper.py, load with precision_analysis.py, check values and units.
    """
    from jts import helper as hlp

    # Create a transformation array
    T = np.tile(np.eye(4), (2, 1, 1))
    T[0, :3, 3] = [1, 2, 3]
    T[1, :3, 3] = [4, 5, 6]
    out_file = tmp_path / "test_roundtrip.h5"

    # Store with scale_factor=10, unit='cm'
    hlp.store_transformations([T], [100], out_file, scale_factor=10, unit="cm")

    # Now load with precision_analysis (should convert cm to mm, i.e., *10)
    analyzer = JawMotionPrecisionAnalyzer()
    loaded, sr, meta = analyzer.load_hdf5_data(out_file, 'T_0')

    # The original values were [1,2,3] and [4,5,6], scaled by 10 (-> [10,20,30] and [40,50,60] cm),
    # then loaded and converted to mm (so *10 again: [100,200,300] and [400,500,600] mm)
    np.testing.assert_allclose(loaded[0, :3, 3], [100, 200, 300])
    np.testing.assert_allclose(loaded[1, :3, 3], [400, 500, 600])

    assert meta['unit'] == 'mm'
    assert meta['original_unit'] == 'cm'


def test_store_and_load_with_config(tmp_path):
    """
    Simulate core.py config/output logic: store with config unit/scale_factor, load and check.
    """
    from jts import helper as hlp

    # Simulate config
    config = {
        "output": {"unit": "m", "scale_factor": 0.001}
    }
    T = np.tile(np.eye(4), (1, 1, 1))
    T[0, :3, 3] = [1000, 2000, 3000]  # mm
    out_file = tmp_path / "test_config.h5"

    # Store as meters (should multiply by 0.001)
    hlp.store_transformations([T], [100], out_file, scale_factor=config['output']['scale_factor'],
                              unit=config['output']['unit'])
    analyzer = JawMotionPrecisionAnalyzer()
    loaded, sr, meta = analyzer.load_hdf5_data(out_file, 'T_0')

    # Stored as [1,2,3] m, loaded and converted to mm (so *1000): [1000,2000,3000] mm
    np.testing.assert_allclose(loaded[0, :3, 3], [1000, 2000, 3000])

    assert meta['unit'] == 'mm'
    assert meta['original_unit'] == 'm'


def test_helper_and_precision_analysis_unit_consistency(tmp_path):
    """
    Test that helper.py and precision_analysis.py agree on unit conversion for various units.
    """
    from jts import helper as hlp

    units = ["mm", "cm", "m", "in"]
    factors = [1, 10, 1000, 25.4]
    for unit, factor in zip(units, factors):
        T = np.tile(np.eye(4), (1, 1, 1))
        T[0, :3, 3] = [2, 0, 0]  # base value
        out_file = tmp_path / f"test_{unit}.h5"
        hlp.store_transformations([T], [100], out_file, scale_factor=1, unit=unit)
        analyzer = JawMotionPrecisionAnalyzer()
        loaded, sr, meta = analyzer.load_hdf5_data(out_file, 'T_0')

        # Should be 2 * factor mm
        np.testing.assert_allclose(loaded[0, :3, 3], [2 * factor, 0, 0])

        assert meta['unit'] == 'mm'
        assert meta['original_unit'] == unit


def test_unit_conversion_mm():
    path = create_hdf5_with_unit('mm', 2.0)
    analyzer = JawMotionPrecisionAnalyzer()
    T, sr, meta = analyzer.load_hdf5_data(path, 'test')

    # Should be unchanged
    np.testing.assert_allclose(T[0, :3, 3], [2.0, 0, 0])

    assert meta['unit'] == 'mm'
    Path(path).unlink()


def test_unit_conversion_cm():
    path = create_hdf5_with_unit('cm', 3.0)
    analyzer = JawMotionPrecisionAnalyzer()
    T, sr, meta = analyzer.load_hdf5_data(path, 'test')

    # 3 cm = 30 mm
    np.testing.assert_allclose(T[0, :3, 3], [30.0, 0, 0])

    assert meta['unit'] == 'mm'
    assert meta['original_unit'] == 'cm'
    Path(path).unlink()


def test_unit_conversion_m():
    path = create_hdf5_with_unit('m', 0.004)
    analyzer = JawMotionPrecisionAnalyzer()
    T, sr, meta = analyzer.load_hdf5_data(path, 'test')

    # 0.004 m = 4 mm
    np.testing.assert_allclose(T[0, :3, 3], [4.0, 0, 0])

    assert meta['unit'] == 'mm'
    assert meta['original_unit'] == 'm'
    Path(path).unlink()


def test_unit_conversion_inch():
    path = create_hdf5_with_unit('in', 2.0)
    analyzer = JawMotionPrecisionAnalyzer()
    T, sr, meta = analyzer.load_hdf5_data(path, 'test')

    # 2 in = 50.8 mm
    np.testing.assert_allclose(T[0, :3, 3], [50.8, 0, 0])

    assert meta['unit'] == 'mm'
    assert meta['original_unit'] == 'in'
    Path(path).unlink()


def test_unit_unknown():
    path = create_hdf5_with_unit('parsec', 1.0)
    analyzer = JawMotionPrecisionAnalyzer()
    T, sr, meta = analyzer.load_hdf5_data(path, 'test')

    # Should not convert, just use value as mm
    np.testing.assert_allclose(T[0, :3, 3], [1.0, 0, 0])

    assert meta['unit'] == 'mm'
    assert meta['original_unit'] == 'parsec'
    Path(path).unlink()


def _noisy_motion(n=600, seed=5):
    """Slow jaw-like motion plus white noise, 100 Hz."""
    from scipy.spatial.transform import Rotation as R

    rng = np.random.default_rng(seed)
    t = np.arange(n) / 100.0
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, 3] = np.c_[5 * np.sin(2 * np.pi * 0.5 * t), np.cos(t), 0 * t] + rng.normal(0, 0.05, (n, 3))
    rotvec = np.c_[0.1 * np.sin(t), 0 * t, 0 * t] + rng.normal(0, 0.001, (n, 3))
    T[:, :3, :3] = R.from_rotvec(rotvec).as_matrix()
    return T


def test_precision_analysis_on_an_export_with_dropped_frames(tmp_path):
    """NaN rows (dropped camera frames) split the data into runs, each filtered on its own."""
    from jts import helper as hlp

    T = _noisy_motion()
    T[[100, 250, 251]] = np.nan
    hlp.store_transformations([T], [100.0], tmp_path / "x.h5", group_names=["g"])
    analyzer = JawMotionPrecisionAnalyzer(5.0)
    loaded, rate, _ = analyzer.load_hdf5_data(tmp_path / "x.h5")
    metrics = analyzer.analyze_precision(loaded, rate)
    reference = analyzer.analyze_precision(_noisy_motion(), 100.0)
    for name in ("rms_translation", "rms_rotation", "snr_translation", "snr_rotation",
                 "max_translation_error", "mean_rotation_error"):
        value = getattr(metrics, name)
        assert np.isfinite(value), name
        assert value == pytest.approx(getattr(reference, name), rel=0.15), name
    assert np.isfinite(metrics.power_spectrum_trans).all()
    assert np.isfinite(metrics.power_spectrum_rot).all()

    filtered = analyzer.filter_transformations(loaded, rate)
    assert np.isnan(filtered[[100, 250, 251]]).all()
    assert np.isfinite(filtered[[0, 99, 101, 249, 252, 599]]).all()


def test_spectrum_cutoff_and_figure_with_dropped_frames(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    T = _noisy_motion()
    T[[40, 41, 300]] = np.nan
    analyzer = JawMotionPrecisionAnalyzer(5.0)
    spectra = analyzer.compute_frequency_spectrum(T, 100.0, plot=False)
    for key, (freqs, psd) in spectra.items():
        assert np.isfinite(psd).all(), key
    suggestions = analyzer.compute_cutoff_suggestions(T, 100.0)
    assert all(np.isfinite(v) for v in suggestions.values())
    analyzer.visualize_cutoff_analysis(T, 100.0, save_path=tmp_path / "cutoff.png")
    analyzer.visualize_analysis(T, 100.0, save_path=tmp_path / "precision.png")
    plt.close("all")
    assert (tmp_path / "precision.png").stat().st_size > 0


def test_multiple_trials_with_dropped_frames(tmp_path):
    from jts import helper as hlp
    from jts.precision_analysis import analyze_multiple_trials

    T = _noisy_motion()
    T[[100, 250]] = np.nan
    hlp.store_transformations([T], [100.0], tmp_path / "x.h5", group_names=["g"])
    df = analyze_multiple_trials([tmp_path / "x.h5"], 5.0, analyze_spectrum=False)
    assert len(df) == 1 and np.isfinite(df["Translation_RMS_mm"]).all()


def test_precision_analysis_without_a_run_long_enough_for_the_filter():
    T = _noisy_motion(n=60)
    T[::10] = np.nan  # runs of 9 frames, filtfilt needs more than 15
    with pytest.raises(ValueError, match="No run of frames with a pose"):
        JawMotionPrecisionAnalyzer(5.0).analyze_precision(T, 100.0)


def test_runs_too_short_for_the_filter_are_left_out():
    T = _noisy_motion()
    T[[100, 110]] = np.nan  # frames 101..109 form a run too short for the filter
    metrics = JawMotionPrecisionAnalyzer(5.0).analyze_precision(T, 100.0)
    assert np.isfinite(metrics.rms_translation)


def _poses_about_axis(angle_rad, axis=(0.2, -0.3, 1.0)):
    from scipy.spatial.transform import Rotation as R

    axis = np.asarray(axis) / np.linalg.norm(axis)
    T = np.tile(np.eye(4), (len(angle_rad), 1, 1))
    T[:, :3, :3] = R.from_rotvec(np.asarray(angle_rad)[:, None] * axis).as_matrix()
    return T


def test_precision_filter_across_the_rotation_vector_wrap():
    """A rotation angle passing 180 degrees (170 to 190) is filtered without a flip."""
    n, rate = 2000, 100.0
    rng = np.random.default_rng(5)
    angle = np.radians(170 + 20 * np.arange(n) / n) + np.radians(0.01) * rng.standard_normal(n)
    T = _poses_about_axis(angle)
    analyzer = JawMotionPrecisionAnalyzer(cutoff_frequency=5.0)
    filtered = analyzer.filter_transformations(T, sample_rate=rate)
    from scipy.spatial.transform import Rotation as R
    err = np.degrees((R.from_matrix(T[:, :3, :3]).inv() * R.from_matrix(filtered[:, :3, :3])).magnitude())
    assert err.max() < 0.1
    metrics = analyzer.analyze_precision(T, sample_rate=rate)
    assert metrics.max_rotation_error < 0.1


def test_precision_filter_away_from_180_degrees_is_unchanged():
    """Below 180 degrees the filter gives the result of JTS 1.1.1 (as_rotvec components)."""
    from scipy import signal
    from scipy.spatial.transform import Rotation as R

    n, rate = 1500, 100.0
    rng = np.random.default_rng(6)
    t = np.arange(n) / rate
    rv = np.c_[0.4 * np.sin(2 * t), 1.2 + 0.6 * np.cos(t), -0.8 + 0.3 * np.sin(3 * t)]
    rv += 0.01 * rng.standard_normal((n, 3))
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = R.from_rotvec(rv).as_matrix()
    T[:, :3, 3] = rng.standard_normal((n, 3)).cumsum(axis=0)
    analyzer = JawMotionPrecisionAnalyzer(cutoff_frequency=5.0)
    b, a = analyzer.design_lowpass_filter(rate)
    old = np.zeros_like(T)
    old[:, :3, 3] = signal.filtfilt(b, a, T[:, :3, 3], axis=0)
    old_rv = signal.filtfilt(b, a, np.array([R.from_matrix(m).as_rotvec() for m in T[:, :3, :3]]), axis=0)
    old[:, :3, :3] = np.array([R.from_rotvec(v).as_matrix() for v in old_rv])
    old[:, 3, 3] = 1.0
    np.testing.assert_allclose(analyzer.filter_transformations(T, sample_rate=rate), old,
                               rtol=0, atol=1e-12)
