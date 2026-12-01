#!/usr/bin/env python3

"""
helper.py: General helper functions and utilities for motion capture data processing.

This module provides general-purpose utilities that are not specific to any
particular motion capture system.
"""

__author__ = "Paul-Otto Müller"
__copyright__ = "Copyright 2026, Paul-Otto Müller"
__credits__ = ["Paul-Otto Müller", "David Stebich"]   # append mode of store_transformations (mode, parent_group): David Stebich
__license__ = "CC BY-NC-SA 4.0"
__version__ = "1.2.0"
__maintainer__ = "Paul-Otto Müller"
__status__ = "Development"
__date__ = "01.12.2026"
__url__ = "https://github.com/paulotto/jaw_tracking_system"

import h5py
import csv
import json
import numpy as np
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from typing import Any, List, Dict, Tuple, Optional, Union

from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R

# Global variable to enable PGF/LaTeX output for matplotlib. Set it with
# enable_tex_font() (``visualization.use_tex_font`` or ``jts-analysis --latex``).
USE_TEX_FONT = False

# Matplotlib settings for LaTeX fonts in the plots
TEX_FONT_RC_PARAMS = {
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 10,  # Match your document's font size
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
    "font.sans-serif": [],
    "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage{mathptmx}\usepackage[utf8x]{inputenc}\usepackage[T1]{fontenc}",
}


# Custom logger with colors
class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for different log levels."""

    # Color codes
    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"
    BOLD = "\033[1m"

    def format(self, record) -> str:
        """
        Format the log record with colors and separators.

        Args:
            record: The log record to format
        Returns:
            str: The formatted log message with colors and separators
        """
        # Add color to the log level
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[levelname]}{self.BOLD}{levelname}{self.RESET}"
            )

        # Format the message
        formatted = super().format(record)

        # Add separator for better readability
        if levelname in ["ERROR", "CRITICAL"]:
            formatted = f"\n{'=' * 80}\n{formatted}\n{'=' * 80}"
        elif record.msg.startswith("[STEP]"):
            formatted = f"\n{'-' * 60}\n{formatted}\n{'-' * 60}"

        return formatted


def setup_logger(name: str = __name__, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a logger with colored output.

    Args:
        name: Name of the logger (default: module name)
        level: Logging level (default: INFO)

    Returns:
        logging.Logger: Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers
    logger.handlers = []

    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # Use colored formatter
    formatter = ColoredFormatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


# Set up module logger
logger = setup_logger(__name__)


def enable_tex_font() -> bool:
    """
    Render the matplotlib plots with LaTeX fonts (:data:`TEX_FONT_RC_PARAMS`).

    Needs a LaTeX installation (``latex`` or ``pdflatex`` on the ``PATH``).
    Without one, the plots keep the default fonts and a warning is logged.

    Returns:
        True if LaTeX fonts are enabled.
    """
    global USE_TEX_FONT
    import shutil

    if shutil.which("latex") is None and shutil.which("pdflatex") is None:
        logger.warning(
            "LaTeX fonts requested, but no LaTeX installation (latex, pdflatex) was found. "
            "The plots use the default matplotlib fonts."
        )
        USE_TEX_FONT = False
        return False
    plt.rcParams.update(TEX_FONT_RC_PARAMS)
    USE_TEX_FONT = True
    logger.info("LaTeX fonts enabled for the plots")
    return True


def enable_better_3d_rotation(ax):
    """
    Enable improved 3D rotation in a matplotlib 3D plot by dragging with the left mouse button.
    Allows smooth rotation around all axes.
    """
    press = {"x": None, "y": None, "elev": None, "azim": None, "button": None}

    def on_press(event):
        if event.inaxes != ax:
            return
        if event.button == 1:  # Left mouse button
            press["x"] = event.x
            press["y"] = event.y
            press["elev"] = ax.elev
            press["azim"] = ax.azim
            press["button"] = 1  # type: ignore

    def on_release(event):
        press["button"] = None

    def on_move(event):
        if press["button"] != 1 or event.inaxes != ax:
            return
        dx = event.x - press["x"]
        dy = event.y - press["y"]
        new_elev = press["elev"] + dy * 0.5
        new_azim = press["azim"] - dx * 0.5
        ax.view_init(elev=new_elev, azim=new_azim)
        ax.figure.canvas.draw_idle()

    ax.figure.canvas.mpl_connect("button_press_event", on_press)
    ax.figure.canvas.mpl_connect("button_release_event", on_release)
    ax.figure.canvas.mpl_connect("motion_notify_event", on_move)


# Transformation utilities


def build_transform(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """
    Build 4x4 homogeneous transformation matrix.

    Args:
        position: 3D position vector
        rotation: 3x3 rotation matrix

    Returns:
        4x4 transformation matrix
    """
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = position
    return T


def ensure_orthonormal(matrix: np.ndarray) -> np.ndarray:
    """
    Ensure a 3x3 matrix is orthonormal using SVD.

    Args:
        matrix: 3x3 matrix to orthonormalize

    Returns:
        Orthonormal 3x3 matrix with det = +1
    """
    u, _, vt = np.linalg.svd(matrix)
    result = u @ vt

    # Ensure positive determinant (proper rotation)
    if np.linalg.det(result) < 0:
        result[:, -1] *= -1

    return result


def kabsch_algorithm(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Compute optimal rigid transformation using Kabsch algorithm.

    Finds transformation T such that Q ≈ T @ P (minimizes ||Q - T @ P||²)

    Args:
        P: Source points, shape (N, 3)
        Q: Target points, shape (N, 3)

    Returns:
        4x4 homogeneous transformation matrix
    """
    if P.shape != Q.shape:
        raise ValueError("Point sets must have same shape")

    # Compute centroids
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)

    # Center the points
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # Compute optimal rotation using SVD
    H = P_centered.T @ Q_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure proper rotation (det = +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Compute translation
    t = centroid_Q - R @ centroid_P

    # Build transformation matrix
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def interval_to_string(interval: Tuple[int, int]) -> str:
    """
    Convert frame interval tuple to string representation.

    Args:
        interval: Tuple of (start_frame, end_frame)

    Returns:
        str: String representation of the interval in format "start-end"
    """
    return f"{interval[0]}-{interval[1]}"


# Filtering utilities


def continuous_rotation_vectors(rotations: np.ndarray) -> np.ndarray:
    """
    Rotation vectors of ``(N, 3, 3)`` rotations without jumps at 180 degrees.

    ``Rotation.as_rotvec`` returns angles in ``[0, pi]``. When the rotation
    angle passes 180 degrees, the vector flips to the opposite direction, and
    a filter on its components smears across the flip. Here each vector ``r``
    is replaced by the equivalent vector ``r + 2 pi k r / |r|`` (the same
    rotation) that lies closest to its predecessor. Up to the first step of
    more than pi between neighbors the vectors are those of ``as_rotvec``, so
    a sequence that does not pass 180 degrees is returned unchanged. Rows
    without a rotation (NaN) stay NaN and end a run, and each run starts with
    the vector of ``as_rotvec``.

    Args:
        rotations: ``(N, 3, 3)`` rotation matrices

    Returns:
        ``(N, 3)`` rotation vectors in radians
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    out = np.full((len(rotations), 3), np.nan)
    ok = np.isfinite(rotations.reshape(len(rotations), -1)).all(axis=1)
    if not ok.any():
        return out
    out[ok] = R.from_matrix(rotations[ok]).as_rotvec()
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        run = out[a:b]  # view, unwrapped in place
        jumps = np.linalg.norm(np.diff(run, axis=0), axis=1) > np.pi
        if not jumps.any():
            continue
        for i in range(int(np.argmax(jumps)) + 1, len(run)):
            prev = run[i - 1]
            angle = float(np.linalg.norm(run[i]))
            if angle < 1e-12:
                # Identity, after whole turns the multiple of 2 pi along the previous axis
                turns = np.round(np.linalg.norm(prev) / (2 * np.pi))
                if turns:
                    run[i] = prev / np.linalg.norm(prev) * 2 * np.pi * turns
                continue
            axis = run[i] / angle
            k = np.round((float(prev @ axis) - angle) / (2 * np.pi))
            if k:
                run[i] = run[i] + 2 * np.pi * k * axis
    return out


class TransformationFilter:
    """
    Filter for smoothing transformation trajectories.

    Uses Savitzky-Golay filtering for translations and rotations.
    The filter applies separately to translation components.
    A rotations vector representation is used for smoothing rotations,
    which better preserves the geometry of rotations compared to
    directly smoothing matrix or quaternion components. The rotation
    vectors are unwrapped at 180 degrees (see
    :func:`continuous_rotation_vectors`), so rotations whose angle passes
    180 degrees are smoothed without a jump.
    """

    def __init__(self, window_length: int = 11, poly_order: int = 3) -> None:
        """
        Initialize the filter.

        Args:
            window_length: Filter window length (must be odd)
            poly_order: Polynomial order for fitting

        Raises:
            ValueError: If window_length is even
        """
        if window_length % 2 == 0:
            raise ValueError("window_length must be odd")

        self.window_length = window_length
        self.poly_order = poly_order

        logger.info(
            f"Initialized TransformationFilter: "
            f"window={window_length}, order={poly_order}"
        )

    def __call__(self, transformations: np.ndarray) -> np.ndarray:
        """
        Apply filter to transformation matrices.

        Args:
            transformations: Array of shape (N, 4, 4) transformation matrices

        Returns:
            Smoothed transformations of shape (N, 4, 4)
        """
        return self.smooth(transformations)

    def smooth(self, transformations: np.ndarray) -> np.ndarray:
        """
        Smooth a sequence of 4x4 transformation matrices.

        Args:
            transformations: Array of shape (N, 4, 4)

        Returns:
            Smoothed transformations of shape (N, 4, 4)
        """
        if transformations.ndim != 3 or transformations.shape[1:] != (4, 4):
            raise ValueError("Input must have shape (N, 4, 4)")

        ok = np.isfinite(transformations).reshape(len(transformations), -1).all(axis=1)

        # Smooth each run of finite poses on its own and keep the holes of lost
        # tracking NaN (the filter must not smear across them). Runs shorter
        # than the window, also a short gap-free trajectory, use the largest
        # odd window that fits, or stay raw.
        smoothed = np.full(transformations.shape, np.nan)
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            n = b - a
            window = min(self.window_length, n if n % 2 else n - 1)
            if window > self.poly_order:
                smoothed[a:b] = self._smooth_block(transformations[a:b], window)
            else:
                smoothed[a:b] = transformations[a:b]
        return smoothed

    def _smooth_block(self, transformations: np.ndarray, window: int) -> np.ndarray:
        """Savitzky-Golay over one gap-free block with the given window."""
        full = self.window_length
        self.window_length = window
        try:
            # Decompose into translations and rotations
            translations = transformations[:, :3, 3]
            rotations = transformations[:, :3, :3]

            # Smooth components separately
            smoothed_translations = self._smooth_translations(translations)
            smoothed_rotations = self._smooth_rotations(rotations)
        finally:
            self.window_length = full

        # Reconstruct transformation matrices
        smoothed = np.zeros_like(transformations)
        smoothed[:, :3, :3] = smoothed_rotations
        smoothed[:, :3, 3] = smoothed_translations
        smoothed[:, 3, 3] = 1.0

        return smoothed

    def _smooth_translations(self, translations: np.ndarray) -> np.ndarray:
        """
        Apply Savitzky-Golay filter to translation components with zero phase shift.
        The filter is symmetric and does not introduce phase lag.

        Args:
            translations: Array of shape (N, 3) translation vectors

        Returns:
            Smoothed translations of shape (N, 3)
        """
        smoothed = np.zeros_like(translations)

        for i in range(3):
            smoothed[:, i] = savgol_filter(
                translations[:, i],
                window_length=self.window_length,
                polyorder=self.poly_order,
                mode="interp",
            )

        return smoothed

    def _smooth_rotations(self, rotations: np.ndarray) -> np.ndarray:
        """
        Smooth rotations using a Savitzky-Golay filter with zero phase shift
        on the rotation vector representation.

        This approach better preserves the geometry of rotations compared
        to directly smoothing matrix or quaternion components.

        Args:
            rotations: Array of shape (N, 3, 3) rotation matrices

        Returns:
            Smoothed rotations of shape (N, 3, 3)
        """
        # Rotation vectors without the flip at 180 degrees
        rotvecs = continuous_rotation_vectors(rotations)

        # Smooth rotation vector components
        smoothed_rotvecs = np.zeros_like(rotvecs)
        for i in range(3):
            smoothed_rotvecs[:, i] = savgol_filter(
                rotvecs[:, i],
                window_length=self.window_length,
                polyorder=self.poly_order,
                mode="interp",
            )

        # Convert back to rotation matrices
        return R.from_rotvec(smoothed_rotvecs).as_matrix()


# Visualization utilities


def _finite_rows(points: np.ndarray) -> np.ndarray:
    """Rows of ``points`` (N, ...) whose entries are all finite (frames with a pose)."""
    points = np.asarray(points, dtype=np.float64)
    return points[np.isfinite(points.reshape(len(points), -1)).all(axis=1)]


def _finite_extent(points: np.ndarray) -> float:
    """Largest coordinate range of the finite rows of ``points`` (N, 3), 0 without any."""
    finite = _finite_rows(points)
    return float(np.ptp(finite, axis=0).max()) if len(finite) else 0.0


def plot_trajectories(
    T_list: List[np.ndarray],
    title: str = "Trajectory",
    labels: Optional[List[str]] = None,
    plot_3d: bool = True,
    plot_rot: bool = True,
    sample_rate: int = 1,
    linewidth: float = 2.0,
    labelpad_scale: float = 1.0,
    save_path: Optional[str] = None,
    axes_label_fontsize: Optional[float] = None,
    axes_tick_fontsize: Optional[float] = None,
    title_fontsize: Optional[float] = None,
    legend_fontsize: Optional[float] = None,
    figure_size: Optional[List[float]] = None,
    view_3d: Optional[Dict[str, float]] = None,
    colors: Optional[List[str]] = None,
    line_styles: Optional[List[str]] = None,
    grid_enabled: bool = True,
    grid_alpha: float = 0.3,
) -> Tuple[Figure, Axes]:
    """
    Plot transformation trajectories and return the matplotlib Figure object.

    Args:
        T_list: List of transformation arrays, each shape (N, 4, 4)
        title: Plot title
        labels: Labels for each trajectory
        plot_3d: If True, create 3D plot; else 2D components
        plot_rot: If True, include rotation visualization
        sample_rate: Sampling rate for plotting (1 = every frame)
        linewidth: Line width for plots
        labelpad_scale: Scale factor for label padding
        save_path: Optional path to save figure
        axes_label_fontsize: Font size for axes labels
        axes_tick_fontsize: Font size for axes ticks
        title_fontsize: Font size for title
        legend_fontsize: Font size for legend
        figure_size: Figure size [width, height]
        view_3d: Dict with 'elev', 'azim', 'roll', 'vertical_axis' for 3D view
        colors: List of colors for trajectories
        line_styles: List of line styles for trajectories
        grid_enabled: Whether to show grid
        grid_alpha: Grid transparency

    Returns:
        matplotlib.figure.Figure: The created figure. Does not show or close the figure.
    """
    # Set default values if not provided
    if figure_size is None:
        figure_size = [12, 8]
    if line_styles is None:
        line_styles = ["-", "--", "-.", ":"]
    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 1, len(T_list)))  # type: ignore
    elif isinstance(colors, list) and all(isinstance(c, str) for c in colors):
        # If colors are provided as strings, use them cyclically
        colors = [colors[i % len(colors)] for i in range(len(T_list))]

    plt.rcParams.update(
        {
            "figure.figsize": figure_size,
            "axes.grid": grid_enabled,
            "grid.alpha": grid_alpha,
        }
    )

    # Update font sizes if provided
    if axes_label_fontsize:
        plt.rcParams["axes.labelsize"] = axes_label_fontsize
    if axes_tick_fontsize:
        plt.rcParams["xtick.labelsize"] = axes_tick_fontsize
        plt.rcParams["ytick.labelsize"] = axes_tick_fontsize
    if legend_fontsize:
        plt.rcParams["legend.fontsize"] = legend_fontsize

    # Label padding scales with the label size (matplotlib's size if none is given)
    if not axes_label_fontsize:
        from matplotlib.font_manager import FontProperties
        axes_label_fontsize = FontProperties(size=plt.rcParams["axes.labelsize"]).get_size_in_points()

    if plot_3d:
        fig, ax = _plot_3d_trajectories(
            T_list,
            title,
            labels,
            plot_rot,
            sample_rate,
            linewidth,
            line_styles,
            colors,
            title_fontsize,
            view_3d,
        )

        ax.set_xlabel(ax.get_xlabel(), labelpad=labelpad_scale * axes_label_fontsize)  # type: ignore
        ax.set_ylabel(ax.get_ylabel(), labelpad=labelpad_scale * axes_label_fontsize)  # type: ignore
        ax.set_zlabel(ax.get_zlabel(), labelpad=labelpad_scale * axes_label_fontsize)  # type: ignore

        if not grid_enabled:
            ax.grid(False)
    else:
        fig, ax = _plot_2d_trajectories(
            T_list,
            title,
            labels,
            plot_rot,
            sample_rate,
            linewidth,
            line_styles,
            colors,
            title_fontsize,
        )

        for axis in ax.flat:  # type: ignore
            axis.set_xlabel(
                axis.get_xlabel(), labelpad=labelpad_scale * axes_label_fontsize * 0.7
            )  # type: ignore
            axis.set_ylabel(
                axis.get_ylabel(), labelpad=labelpad_scale * axes_label_fontsize * 0.7
            )  # type: ignore

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=600, bbox_inches="tight")
        logger.info(f"Saved plot to: {save_path}")

    return fig, ax


def _plot_3d_trajectories(
    T_list,
    title,
    labels,
    plot_rot,
    sample_rate,
    linewidth,
    line_styles,
    colors,
    title_fontsize=None,
    view_3d=None,
) -> Tuple[Figure, Axes]:
    """
    Helper for 3D trajectory plotting.

    Args:
        T_list: List of transformation arrays, each shape (N, 4, 4)
        title: Plot title
        labels: Labels for each trajectory
        plot_rot: If True, include rotation visualization
        sample_rate: Sampling rate for plotting (1 = every frame)
        linewidth: Line width for plots
        line_styles: List of line styles for different trajectories
        colors: List of colors for different trajectories
        title_fontsize: Font size for title
        view_3d: Dict with view parameters

    Returns:
        matplotlib.figure.Figure: The created figure. Does not show or close the figure.
    """
    fig = plt.figure(figsize=plt.rcParams["figure.figsize"])
    ax = fig.add_subplot(111, projection="3d")

    # Set initial view with config values or defaults
    if view_3d is None:
        view_3d = {}

    ax.view_init(  # type: ignore
        elev=view_3d.get("elev", 30),
        azim=view_3d.get("azim", 0),
        roll=view_3d.get("roll", 0),
        vertical_axis=view_3d.get("vertical_axis", "y"),
    )

    # Enable better 3D rotation
    # enable_better_3d_rotation(ax)

    # Compute scaling for rotation vectors (frames without a pose are NaN)
    all_positions = np.vstack([T[:, :3, 3] for T in T_list])
    vector_scale = (_finite_extent(all_positions) or 1.0) * 0.05

    for i, T in enumerate(T_list):
        label = labels[i] if labels else f"Trajectory {i + 1}"
        T_sampled = T[::sample_rate]
        positions = T_sampled[:, :3, 3]

        # Plot trajectory
        ax.plot(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            label=label,
            color=colors[i],
            linestyle=line_styles[i % len(line_styles)],
            linewidth=linewidth,
        )

        # Plot rotation frames if requested
        if plot_rot:
            step = max(1, len(T_sampled) // 20)
            for j in range(0, len(T_sampled), step):
                pos = positions[j]
                rot = T_sampled[j, :3, :3]
                if not (np.isfinite(pos).all() and np.isfinite(rot).all()):
                    continue  # no pose in this frame

                # Plot coordinate axes
                for k, color in enumerate(["r", "g", "b"]):
                    axis = rot[:, k] * vector_scale
                    ax.quiver(
                        pos[0],
                        pos[1],
                        pos[2],
                        axis[0],
                        axis[1],
                        axis[2],
                        color=color,
                        alpha=0.5,
                    )

    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_zlabel("Z [mm]")  # type: ignore
    ax.set_title(title, fontsize=title_fontsize)
    ax.legend()

    # Equal aspect ratio
    _set_axes_equal(ax)
    return fig, ax


def _plot_2d_trajectories(
    T_list,
    title,
    labels,
    plot_rot,
    sample_rate,
    linewidth,
    line_styles,
    colors,
    title_fontsize=None,
) -> Tuple[Figure, Axes]:
    """
    Helper for 2D component plotting.

    Args:
        T_list: List of transformation arrays, each shape (N, 4, 4)
        title: Plot title
        labels: Labels for each trajectory
        plot_rot: If True, include rotation visualization
        sample_rate: Sampling rate for plotting (1 = every frame)
        linewidth: Line width for plots
        line_styles: List of line styles for different trajectories
        colors: List of colors for different trajectories
        title_fontsize: Font size for title

    Returns:
        matplotlib.figure.Figure: The created figure. Does not show or close the figure.
        matplotlib.axes.Axes: The axes object containing the plots.
    """
    num_traj = len(T_list)
    num_cols = 6 if plot_rot else 3

    fig, axes = plt.subplots(num_traj, num_cols, figsize=(3 * num_cols, 3 * num_traj))
    fig.suptitle(title, fontsize=title_fontsize if title_fontsize else 14)

    if num_traj == 1:
        axes = axes.reshape(1, -1)

    for i, T in enumerate(T_list):
        label = labels[i] if labels else f"Trajectory {i + 1}"
        T_sampled = T[::sample_rate]
        positions = T_sampled[:, :3, 3]
        frames = np.arange(len(T_sampled)) * sample_rate

        # Plot position components
        for j, (comp, comp_label) in enumerate([("X", "X"), ("Y", "Y"), ("Z", "Z")]):
            axes[i, j].plot(
                frames,
                positions[:, j],
                color=colors[i],
                linestyle=line_styles[i % len(line_styles)],
                linewidth=linewidth,
            )
            axes[i, j].set_title(f"{label} - Position {comp_label}")
            axes[i, j].set_xlabel("Frame")
            axes[i, j].set_ylabel(f"{comp_label} [mm]")

        # Plot rotation components if requested
        if plot_rot:
            euler_angles = _rotations_to(T_sampled[:, :3, :3], "euler")

            for j, (angle, angle_label) in enumerate(
                [("Roll", "Roll"), ("Pitch", "Pitch"), ("Yaw", "Yaw")]
            ):
                axes[i, j + 3].plot(
                    frames,
                    euler_angles[:, j],
                    color=colors[i],
                    linestyle=line_styles[i % len(line_styles)],
                    linewidth=linewidth,
                )
                axes[i, j + 3].set_title(f"{label} - {angle_label}")
                axes[i, j + 3].set_xlabel("Frame")
                axes[i, j + 3].set_ylabel(f"{angle_label} [°]")

    return fig, axes


def _set_axes_equal(ax):
    """Set equal aspect ratio for 3D axes."""
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    centers = np.mean(limits, axis=1)
    radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))

    for i, center in enumerate(centers):
        getattr(ax, f"set_{'xyz'[i]}lim3d")(center - radius, center + radius)


# File I/O utilities

# Datasets of an exported trajectory group that are not per-row extras.
_TRAJECTORY_DATASETS = ("translations", "rotations", "transformations")

# Attribute note of the rotational derivatives of quaternion exports.
ROTATIONAL_DERIVATIVE_NOTE = (
    "time derivative of the stored unit quaternion components w, x, y, z "
    "(angular velocity omega = 2 conj(q) * dq/dt)"
)


def rotations_to_quaternions(rotations: np.ndarray, continuous: bool = False) -> np.ndarray:
    """
    ``(N, 3, 3)`` rotation matrices to scalar-first ``(N, 4)`` quaternions.

    Rows with a non-finite matrix (lost tracking) become NaN instead of making
    scipy raise. With ``continuous`` the sign of each quaternion is chosen to
    stay in the hemisphere of the previous finite one, so differentiating the
    components does not jump at ``q`` -> ``-q`` flips.
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    out = np.full((len(rotations), 4), np.nan)
    ok = np.isfinite(rotations).reshape(len(rotations), -1).all(axis=1)
    if np.any(ok):
        out[ok] = R.from_matrix(rotations[ok]).as_quat(scalar_first=True)
    if continuous:
        idx = np.flatnonzero(ok)
        for a, b in zip(idx[:-1], idx[1:]):
            if np.dot(out[a], out[b]) < 0.0:
                out[b] = -out[b]
    return out


def quaternions_to_rotations(quaternions: np.ndarray) -> np.ndarray:
    """
    Scalar-first ``(N, 4)`` quaternions to ``(N, 3, 3)`` rotation matrices.

    The inverse of :func:`rotations_to_quaternions`. Rows that are not finite
    or have zero norm (frames without a pose) become NaN matrices instead of
    making scipy raise.
    """
    quaternions = np.asarray(quaternions, dtype=np.float64).reshape(-1, 4)
    out = np.full((len(quaternions), 3, 3), np.nan)
    ok = np.isfinite(quaternions).all(axis=1)
    ok[ok] = np.linalg.norm(quaternions[ok], axis=1) > 1e-12
    if np.any(ok):
        out[ok] = R.from_quat(quaternions[ok][:, [1, 2, 3, 0]]).as_matrix()
    return out


def _rotations_to(rotations: np.ndarray, kind: str, degrees: bool = True) -> np.ndarray:
    """``(N, 3, 3)`` rotations to ``(N, 3)`` xyz Euler angles or rotation vectors.

    ``kind`` is ``"euler"`` or ``"rotvec"``. Rows without a pose stay NaN.
    """
    rotations = np.asarray(rotations, dtype=np.float64)
    out = np.full((len(rotations), 3), np.nan)
    ok = np.isfinite(rotations).reshape(len(rotations), -1).all(axis=1)
    if np.any(ok):
        rot = R.from_matrix(rotations[ok])
        out[ok] = rot.as_euler("xyz", degrees=degrees) if kind == "euler" else rot.as_rotvec(degrees=degrees)
    return out


def save_transformation_to_csv(
    transform_matrices: np.ndarray, csv_file: Union[str, Path],
    scale_factor: float = 1.0, unit: str = "mm",
) -> None:
    """
    Save transformation matrices to CSV file.

    The file starts with a ``#`` header naming the columns and the translation
    unit, followed by ``[tx, ty, tz, qw, qx, qy, qz]`` per row. Translations are multiplied by
    ``scale_factor``. Pass the same ``output.scale_factor`` and ``unit`` as the
    HDF5 export so both files agree. The quaternions keep one sign along the
    file. Rows without a pose are written as NaN.

    Args:
        transform_matrices: Array of shape (N, 4, 4)
        csv_file: Output file path
        scale_factor: Factor applied to translations (e.g. 0.001 for mm -> m)
        unit: Translation unit after scaling (written into the header)
    """
    if transform_matrices.ndim != 3 or transform_matrices.shape[1:] != (4, 4):
        raise ValueError("Input must have shape (N, 4, 4)")

    csv_file = Path(csv_file)
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    translations = np.asarray(transform_matrices[:, :3, 3], dtype=np.float64) * scale_factor
    quaternions = rotations_to_quaternions(transform_matrices[:, :3, :3], continuous=True)
    with open(csv_file, "w", newline="") as f:
        f.write(f"# unit={unit}\n")
        f.write(f"# tx_{unit},ty_{unit},tz_{unit},qw,qx,qy,qz\n")
        writer = csv.writer(f)
        for translation, quaternion in zip(translations, quaternions):
            writer.writerow([*translation, *quaternion])

    logger.info(f"Saved {len(transform_matrices)} transformations to: {csv_file}")


def load_csv_to_transformations(
    file_path: Union[str, Path], delimiter: str = ","
) -> np.ndarray:
    """
    Load transformations from CSV file.

    Expected format: [tx, ty, tz, qw, qx, qy, qz] per row

    Args:
        file_path: Input file path
        delimiter: CSV delimiter

    Returns:
        Array of shape (N, 4, 4) transformation matrices
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    data = np.loadtxt(file_path, delimiter=delimiter, ndmin=2)  # skips "#" header lines

    if data.shape[1] != 7:
        raise ValueError(f"Expected 7 columns, got {data.shape[1]}")

    # Extract components
    translations = data[:, :3]
    quaternions = data[:, 3:]  # [qw, qx, qy, qz]

    # Convert quaternions to rotation matrices (NaN rows = no pose)
    # scipy expects [qx, qy, qz, qw] order
    N = len(data)
    rotation_matrices = np.full((N, 3, 3), np.nan)
    ok = np.isfinite(quaternions).all(axis=1)
    if np.any(ok):
        rotation_matrices[ok] = R.from_quat(quaternions[ok][:, [1, 2, 3, 0]]).as_matrix()

    # Build transformation matrices
    transformations = np.zeros((N, 4, 4))
    transformations[:, :3, :3] = rotation_matrices
    transformations[:, :3, 3] = translations
    transformations[:, 3, 3] = 1.0

    logger.info(f"Loaded {N} transformations from: {file_path}")
    return transformations


def store_transformations(
    T_t_list: List[np.ndarray],
    sample_rates: List[float],
    filename: Union[str, Path],
    metadata: Optional[List[str]] = None,
    store_as_quaternion: bool = True,
    derivative_order: int = 0,
    scale_factor: float = 1.0,
    unit: str = "mm",
    group_names: Optional[List[str]] = None,
    config: Optional[Dict] = None,
    mode: str = "w",
    parent_group: Optional[str] = None,
    frame_datasets: Optional[List[Optional[Dict[str, np.ndarray]]]] = None,
) -> None:
    """
    Store transformation matrices to HDF5 file.

    Args:
        T_t_list: List of transformation arrays, each shape (N, 4, 4)
        sample_rates: Sample rates for each array
        filename: Output HDF5 file path
        metadata: Optional metadata strings for each array
        store_as_quaternion: If True, store rotations as quaternions
        derivative_order: Order of derivatives to compute and store
        scale_factor: Scale factor for translations (e.g., 0.001 for mm to m)
        unit: Unit of translations (default: 'mm')
        group_names: Optional list of group names for each transformation set
        config: Optional configuration dictionary to store as JSON at file and group level
        mode: ``"w"`` creates or overwrites the file, ``"a"`` appends into an existing
            file (e.g. multimodal ``session.h5``) without destroying other groups
        parent_group: Optional parent path (e.g. ``"jts"``) under which trajectory
            groups are written. In append mode a parent group that JTS wrote
            before (attribute ``jts_version``) is replaced as a whole, so a
            re-run leaves no group of an earlier run behind. A parent group
            that JTS did not write keeps its contents, and only children with
            the same names are replaced.
        frame_datasets: Optional per-trajectory dict of per-row datasets written
            into the group (e.g. ``t_master_us`` with NaN for synthetic frames,
            ``source_frame``, ``valid``). ``t_master_us``, or else
            ``source_frame``, also sets the time spacing of the derivatives
            (see :func:`derivative_time_axis`).
    """
    import datetime

    filename = Path(filename)
    if mode not in ("w", "a"):
        raise ValueError(f"mode must be 'w' or 'a', got {mode!r}")
    if mode == "w":
        filename.parent.mkdir(parents=True, exist_ok=True)
    elif not filename.exists():
        raise FileNotFoundError(
            f"Cannot append the JTS output to {filename}, the file does not exist"
        )

    if metadata is not None and len(metadata) != len(T_t_list):
        raise ValueError("Metadata list length must match transformation list length")
    if group_names is not None and len(group_names) != len(T_t_list):
        raise ValueError(
            "group_names list length must match transformation list length"
        )
    if frame_datasets is not None and len(frame_datasets) != len(T_t_list):
        raise ValueError(
            "frame_datasets list length must match transformation list length"
        )
    for frame_data in frame_datasets or []:
        for key in frame_data or {}:
            check_frame_dataset_name(key)

    with h5py.File(filename, mode) as f:
        if mode == "w":
            f.attrs["creation_date"] = datetime.datetime.now().isoformat()
            f.attrs["jts_version"] = __version__
            if config is not None:
                f.attrs["config"] = json.dumps(config)
        else:
            # Annotate the session without clobbering capture metadata.
            f.attrs["jts_analysis_date"] = datetime.datetime.now().isoformat()
            f.attrs["jts_version"] = __version__

        root = f
        if parent_group:
            parent_group = parent_group.strip("/")
            if parent_group in f and "jts_version" in f[parent_group].attrs:
                # The output of an earlier JTS run (e.g. with smoothing on) is dropped as a whole.
                logger.info(f"Replacing the earlier JTS output in {filename}:/{parent_group}")
                del f[parent_group]
            if parent_group in f:
                root = f[parent_group]
            else:
                root = f.create_group(parent_group)
            root.attrs["jts_version"] = __version__
            root.attrs["creation_date"] = datetime.datetime.now().isoformat()
            if config is not None:
                root.attrs["config"] = json.dumps(config)

        for i, (T_t, sample_rate) in enumerate(zip(T_t_list, sample_rates)):
            group_name = group_names[i] if group_names else f"T_{i}"
            _store_single_transformation(
                root,
                group_name,
                T_t,
                sample_rate,
                unit,
                metadata[i] if metadata else None,
                store_as_quaternion,
                derivative_order,
                scale_factor,
                config,
                frame_datasets[i] if frame_datasets else None,
            )

    dest = f"{filename}:/{parent_group}" if parent_group else str(filename)
    logger.info(f"Stored {len(T_t_list)} transformation sets to: {dest}")


def _store_single_transformation(
    f: Union[h5py.File, h5py.Group],
    group_name: str,
    T_t: np.ndarray,
    sample_rate: float,
    unit: str,
    metadata: Optional[str],
    store_as_quaternion: bool,
    derivative_order: int,
    scale_factor: float,
    config: Optional[Dict] = None,
    frame_data: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """Store a single transformation array to HDF5 group."""
    if T_t.ndim != 3 or T_t.shape[1:] != (4, 4):
        raise ValueError(f"Transformation array {group_name} must have shape (N, 4, 4)")

    # Replace if re-running analysis into the same session group.
    if group_name in f:
        del f[group_name]
    group = f.create_group(group_name)

    # Store metadata and sample rate
    if metadata:
        group.attrs["metadata"] = metadata
    group.attrs["sample_rate"] = float(sample_rate)
    group.attrs["unit"] = unit if unit else "mm"
    
    # Store config as separate attribute for easy parsing
    if config is not None:
        import json
        group.attrs["config"] = json.dumps(config)

    # Extract and scale translations
    translations = T_t[:, :3, 3] * scale_factor

    # Store translations
    group.create_dataset("translations", data=translations)

    # Store rotations
    if store_as_quaternion:
        # One sign along the trajectory (q and -q are the same rotation).
        group.create_dataset("rotations", data=rotations_to_quaternions(T_t[:, :3, :3], continuous=True))
    else:
        group.create_dataset("rotations", data=T_t[:, :3, :3])

    # Per-row datasets (acquisition time, source frame, validity masks).
    for key, arr in (frame_data or {}).items():
        arr = np.asarray(arr)
        if arr.shape[:1] != (len(T_t),):
            raise ValueError(
                f"frame dataset '{key}' has {arr.shape[:1]} rows, {group_name} has {len(T_t)}"
            )
        _annotate_frame_dataset(group.create_dataset(key, data=arr), key)

    # Compute and store derivatives if requested
    if derivative_order > 0:
        frame_data = frame_data or {}
        time_s, basis = derivative_time_axis(
            len(T_t), sample_rate, frame_data.get("t_master_us"), frame_data.get("source_frame")
        )
        group.attrs["derivative_time_basis"] = basis
        _store_derivatives(group, T_t, store_as_quaternion, derivative_order,
                           time_s=time_s, scale_factor=scale_factor, unit=unit or "mm",
                           time_unit=_derivative_time_unit(sample_rate, basis))


def check_frame_dataset_name(key: str) -> None:
    """
    Reject a per-row dataset name that a trajectory group already uses.

    Raises:
        ValueError: For ``translations``, ``rotations``, ``transformations``
            and the derivative datasets (``*_derivative_order_*``), and for a
            name that is empty or contains ``/`` (it would create a nested
            group that the readers and the split do not carry over).
    """
    if not isinstance(key, str) or not key or "/" in key or key in (".", ".."):
        raise ValueError(
            f"frame dataset name {key!r} must be a plain dataset name (not empty, no '/')"
        )
    if key in _TRAJECTORY_DATASETS or "_derivative_order_" in key:
        raise ValueError(
            f"frame dataset name '{key}' is reserved for the trajectory datasets of a group"
        )


def _annotate_frame_dataset(ds: h5py.Dataset, key: str) -> None:
    """Unit and note attributes of the per-row datasets JTS writes itself."""
    if key == "t_master_us":
        ds.attrs["unit"] = "us"
        ds.attrs["note"] = (
            "acquisition time of the source frame on the data source clock, "
            "NaN for a synthetic transition frame"
        )
    elif key == "source_frame":
        ds.attrs["note"] = "frame index in the data source, -1 for a synthetic transition frame"
    elif key == "valid":
        ds.attrs["note"] = (
            "True for a row with a measured pose, False for a synthetic transition "
            "frame or a frame without tracking"
        )


def _is_valid_rate(sample_rate: Any) -> bool:
    """True for a finite, positive sample rate."""
    try:
        rate = float(sample_rate)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(rate) and rate > 0)


def _derivative_time_unit(sample_rate: Any, basis: str) -> str:
    """
    Time unit of derivatives taken on the time axis of :func:`derivative_time_axis`.

    ``"s"``, unless the axis counts frames because there is neither a usable
    ``t_master_us`` nor a valid sample rate (``"frame"``).
    """
    return "s" if basis == "t_master_us" or _is_valid_rate(sample_rate) else "frame"


def derivative_time_axis(
    n: int, sample_rate: Optional[float], t_master_us: Optional[np.ndarray] = None,
    source_frame: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """
    Sample times in seconds for differentiating an exported trajectory.

    The first usable basis wins.

    1. ``t_master_us``, the per-row acquisition time of sources with
       timestamps (basis ``"t_master_us"``).
    2. ``source_frame / sample_rate``, the frame index in the data source
       (basis ``"source_frame"``). Rows of connected intervals are then
       spaced by the frames between them and not by one row.
    3. ``row / sample_rate`` (basis ``"sample_rate"``).

    Synthetic transition rows (NaN time, source frame ``-1``) are placed by
    linear interpolation between their real neighbors. A basis whose times
    do not increase strictly is skipped.

    Returns:
        ``(time_s, basis)`` with ``time_s[0] == 0``.
    """
    valid_rate = _is_valid_rate(sample_rate)
    hz = float(sample_rate) if valid_rate else 1.0  # type: ignore

    def _filled(values: np.ndarray, missing: np.ndarray, step: float) -> Optional[np.ndarray]:
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        ok = ~missing
        if values.shape[0] != n or ok.sum() < 2:
            return None
        idx = np.arange(n, dtype=np.float64)
        filled = np.interp(idx, idx[ok], values[ok])
        # Synthetic rows before the first or after the last real row get the nominal spacing.
        first, last = np.flatnonzero(ok)[[0, -1]]
        filled[:first] = values[first] - step * (first - idx[:first])
        filled[last + 1:] = values[last] + step * (idx[last + 1:] - last)
        return filled if np.all(np.diff(filled) > 0) else None

    if t_master_us is not None:
        t = np.asarray(t_master_us, dtype=np.float64).reshape(-1)
        filled = _filled(t, ~np.isfinite(t), 1e6 / hz)
        if filled is not None:
            return (filled - filled[0]) * 1e-6, "t_master_us"
        logger.warning(
            "t_master_us is not usable as the time axis of the derivatives (wrong length, "
            "fewer than two times or times that do not increase), trying the next basis"
        )

    if not valid_rate:
        logger.warning(
            f"No valid sample rate ({sample_rate!r}), the derivatives are per frame"
        )

    if source_frame is not None:
        frames = np.asarray(source_frame, dtype=np.float64).reshape(-1)
        filled = _filled(frames, ~(np.isfinite(frames) & (frames >= 0)), 1.0)
        if filled is not None:
            return (filled - filled[0]) / hz, "source_frame"
        logger.warning(
            "source_frame is not usable as the time axis of the derivatives (wrong length, "
            "fewer than two frames or frames that do not increase), using row / sample_rate"
        )

    return np.arange(n, dtype=np.float64) / hz, "sample_rate"


def _store_derivatives(
    group: h5py.Group, T_t: np.ndarray, rot_as_quaternion: bool, derivative_order: int,
    time_s: Optional[np.ndarray] = None, scale_factor: float = 1.0, unit: str = "mm",
    time_unit: Optional[str] = None, **dataset_kwargs: Any,
) -> None:
    """
    Compute and store transformation derivatives in the stored unit.

    ``time_unit`` names the unit of ``time_s`` (``"s"``, or ``"frame"`` for a
    time axis that counts frames). Without ``time_s`` the derivatives are per
    sample. ``dataset_kwargs`` go to ``create_dataset`` (e.g. compression).
    """
    trans_derivs, rot_derivs = compute_derivatives(
        T_t, rot_as_quaternion, derivative_order, time_s=time_s, scale_factor=scale_factor
    )

    per = (time_unit or "s") if time_s is not None else "sample"
    for order in range(1, derivative_order + 1):
        suffix = per if order == 1 else f"{per}^{order}"
        ds = group.create_dataset(
            f"translational_derivative_order_{order}", data=trans_derivs[order - 1],
            **dataset_kwargs,
        )
        ds.attrs["unit"] = f"{unit}/{suffix}"
        ds = group.create_dataset(
            f"rotational_derivative_order_{order}", data=rot_derivs[order - 1],
            **dataset_kwargs,
        )
        ds.attrs["unit"] = f"1/{suffix}"
        ds.attrs["note"] = ROTATIONAL_DERIVATIVE_NOTE if rot_as_quaternion else (
            "time derivative of the stored rotation matrix elements"
        )


def compute_derivatives(
    T_t: np.ndarray, rot_as_quaternion: bool = True, derivative_order: int = 1,
    time_s: Optional[np.ndarray] = None, scale_factor: float = 1.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Compute derivatives of transformation matrices.

    Args:
        T_t: Array of shape (N, 4, 4) transformations
        rot_as_quaternion: If True, compute rotational derivatives as quaternions
            (sign-continuous, so q -> -q flips do not produce spikes)
        derivative_order: Maximum derivative order to compute
        time_s: Optional (N,) sample times in seconds. Derivatives are then per
            second. ``None`` keeps per-sample differences.
        scale_factor: Factor applied to translations before differentiating
            (the same ``scale_factor`` the export applies to ``translations``)

    Returns:
        Tuple of (translational_derivatives, rotational_derivatives)
    """
    if T_t.ndim != 3 or T_t.shape[1:] != (4, 4):
        raise ValueError("Input must have shape (N, 4, 4)")

    # Extract components
    translations = np.asarray(T_t[:, :3, 3], dtype=np.float64) * scale_factor
    rotations = T_t[:, :3, :3]

    # Convert rotations if needed
    if rot_as_quaternion:
        rotations = rotations_to_quaternions(rotations, continuous=True)

    # With time_s, np.gradient uses the real (possibly uneven) sample spacing.
    time_s = None if time_s is None else np.asarray(time_s, dtype=np.float64)

    # Compute derivatives
    trans_derivs = []
    rot_derivs = []

    current_trans = translations
    current_rot = rotations

    for order in range(derivative_order):
        current_trans = _gradient_by_runs(current_trans, time_s)
        current_rot = _gradient_by_runs(current_rot, time_s)

        trans_derivs.append(current_trans)
        rot_derivs.append(current_rot)

    return trans_derivs, rot_derivs


def _gradient_by_runs(values: np.ndarray, time_s: Optional[np.ndarray] = None) -> np.ndarray:
    """
    ``np.gradient`` along axis 0 over each run of finite rows.

    The edges of a run use one-sided differences, so a frame without a pose
    makes only its own row NaN and not its neighbors. Runs of a single row
    have no derivative (NaN). A gap-free array gives the result of a single
    ``np.gradient`` call.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    ok = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 2:
            continue
        spacing = () if time_s is None else (time_s[a:b],)
        out[a:b] = np.gradient(values[a:b], *spacing, axis=0)
    return out


# Additional utility functions


def rotation_matrix_to_euler_angles(
    R_mat: np.ndarray, degrees: bool = True
) -> Tuple[float, float, float]:
    """
    Convert rotation matrix to Euler angles.

    Args:
        R_mat: 3x3 rotation matrix
        degrees: If True, return angles in degrees

    Returns:
        Tuple of (roll, pitch, yaw) angles
    """
    if R_mat.shape != (3, 3):
        raise ValueError("Input must be 3x3 matrix")

    r = R.from_matrix(R_mat)
    angles = r.as_euler("xyz", degrees=degrees)

    return tuple(angles)


def relative_rotation(
    q1: np.ndarray,
    q2: np.ndarray,
    output_format: str = "euler",
    scalar_first: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute relative rotation between two quaternions.

    Args:
        q1: First quaternion
        q2: Second quaternion
        output_format: "euler" or "rotvec"
        scalar_first: If True, quaternions are [w, x, y, z]

    Returns:
        Tuple of (relative_quaternion, relative_angles)
    """
    # Normalize quaternions
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    # Convert to scipy format if needed
    if scalar_first:
        q1 = np.roll(q1, -1)  # [w, x, y, z] -> [x, y, z, w]
        q2 = np.roll(q2, -1)

    # Compute relative rotation: q_rel = q2 * inv(q1)
    r1 = R.from_quat(q1)
    r2 = R.from_quat(q2)
    r_rel = r2 * r1.inv()

    # Get output
    q_rel = r_rel.as_quat(scalar_first=scalar_first)

    if output_format == "euler":
        angles = r_rel.as_euler("xyz", degrees=True)
    elif output_format == "rotvec":
        angles = r_rel.as_rotvec()
    else:
        raise ValueError("output_format must be 'euler' or 'rotvec'")

    return q_rel, angles


# ============================================================================
# HDF5 File Loading and Inspection Functions
# ============================================================================


def is_trajectory_group(obj: Any) -> bool:
    """True for an HDF5 group written by JTS (``translations`` and ``rotations`` datasets)."""
    return isinstance(obj, h5py.Group) and all(
        isinstance(obj.get(name), h5py.Dataset) for name in ("translations", "rotations")
    )


def find_trajectory_groups(
    h5: Union[h5py.File, h5py.Group], parent: Optional[str] = None
) -> List[str]:
    """
    Paths of the JTS trajectory groups in an open HDF5 file.

    A plain export (``jaw_motion.h5``) has its trajectories at the root, a
    multimodal session written with ``output.hdf5_append_group`` has them
    under that group, for example ``jts/T_model_origin_mand_landmark_t``.
    Other groups and datasets of the file (camera data, metadata) are skipped.

    Args:
        h5: Open file or group
        parent: Optional path of a trajectory group or of a group that holds
            trajectory groups (e.g. ``"jts"``). ``None`` searches the whole file.

    Returns:
        Paths relative to the file root, without a leading ``/``, in the
        order of ``visititems`` (by name, as h5py lists the members of a
        group, and not by creation). Empty if ``parent`` does not exist or
        holds no trajectory group.
    """
    root = h5
    if parent:
        root = h5.get(parent.strip("/"))
        if root is None:
            return []
    if is_trajectory_group(root):
        return [root.name.lstrip("/")]
    if not isinstance(root, h5py.Group):
        return []
    found: List[str] = []

    def _visit(name: str, obj: Any) -> None:
        if is_trajectory_group(obj):
            found.append(obj.name.lstrip("/"))

    root.visititems(_visit)
    return found


def is_legacy_split_group(group: h5py.Group) -> bool:
    """
    True for a trajectory group of a split file written by JTS 1.1.1.

    Those files stored the quaternions scalar-last ``[x, y, z, w]``. They are
    recognized by the file attribute ``split_from`` without the group
    attribute ``interval_basis``, which every split of JTS 1.2.0 and later
    writes.
    """
    return "split_from" in group.file.attrs and "interval_basis" not in group.attrs


def _read_rotations(group: h5py.Group) -> np.ndarray:
    """
    The ``rotations`` dataset of a trajectory group, quaternions scalar-first.

    Quaternions of a JTS 1.1.1 split file (scalar-last) are reordered to
    ``[w, x, y, z]`` with a warning.
    """
    data = group["rotations"][()]
    if data.ndim == 2 and data.shape[1] == 4 and is_legacy_split_group(group):
        logger.warning(
            f"{group.file.filename}:{group.name} is a split file of JTS 1.1.1 with "
            "scalar-last quaternions. They are read as [w, x, y, z] after reordering. "
            "Split the export again with JTS 1.2.0 or later to update the file."
        )
        data = data[:, [3, 0, 1, 2]]
    return data


def _inferred_derivative_unit(group: h5py.Group, key: str) -> str:
    """
    Unit of a derivative dataset without a ``unit`` attribute (JTS 1.1.1 and older).

    The split of JTS 1.1.1 differentiated per second, the translations in the
    stored unit and the rotations as rotation vectors (rad/s). Its exports
    differentiated the unscaled poses in millimeters per frame, the rotations
    as quaternion components.
    """
    digits = key.rsplit("_", 1)[-1]
    order = int(digits) if digits.isdigit() else 1
    power = "" if order == 1 else f"^{order}"
    translational = "translational" in key.lower()
    if is_legacy_split_group(group):
        unit = group.attrs.get("unit", "mm")
        if isinstance(unit, bytes):
            unit = unit.decode()
        return f"{unit}/s{power}" if translational else f"rad/s{power}"
    return f"mm/frame{power}" if translational else f"1/frame{power}"


def _frame_datasets_of(group: h5py.Group, n: int) -> Dict[str, np.ndarray]:
    """Per-row datasets of a trajectory group (``source_frame``, ``valid``, ``t_master_us``, extras)."""
    out: Dict[str, np.ndarray] = {}
    for name, obj in group.items():
        if (
            not isinstance(obj, h5py.Dataset)
            or name in _TRAJECTORY_DATASETS
            or "_derivative_order_" in name
            or obj.ndim < 1
            or obj.shape[0] != n
        ):
            continue
        out[name] = obj[()]
    return out


def inspect_hdf5(
    filename: Union[str, Path], verbose: bool = True
) -> Dict[str, Dict[str, any]]:  # type: ignore
    """
    Inspect an HDF5 file and return comprehensive information about its contents.

    Reports the JTS trajectory groups (see :func:`find_trajectory_groups`), so a
    multimodal ``session.h5`` lists ``jts/T_model_origin_mand_landmark_t`` and
    skips the other groups of the session.

    Args:
        filename: Path to HDF5 file
        verbose: If True, print detailed information to console

    Returns:
        Dictionary with structure information for each group

    Example:
        >>> info = hlp.inspect_hdf5('jaw_motion.h5')
        >>> print(info['T_model_origin_mand_landmark_t']['num_frames'])
    """
    filename = Path(filename)
    if not filename.exists():
        raise FileNotFoundError(f"HDF5 file not found: {filename}")

    info = {}

    with h5py.File(filename, "r") as f:
        if verbose:
            print(f"\n{'=' * 80}")
            print(f"HDF5 File: {filename}")
            print(f"{'=' * 80}\n")
            
            # Print file-level metadata
            if "creation_date" in f.attrs:
                print(f"Creation Date: {f.attrs['creation_date']}")
            if "jts_version" in f.attrs:
                print(f"JTS Version: {f.attrs['jts_version']}")
            if "config" in f.attrs:
                print("File-level Config: Available")
            print()

        group_names = find_trajectory_groups(f)
        if verbose and not group_names:
            print("No JTS trajectory groups (translations and rotations) found.\n")

        for group_name in group_names:
            group = f[group_name]
            group_info = {}

            # Extract metadata
            group_info["metadata"] = group.attrs.get("metadata", "N/A")
            group_info["sample_rate"] = group.attrs.get("sample_rate", "N/A")
            group_info["unit"] = group.attrs.get("unit", "N/A")
            
            # Extract config if available
            if "config" in group.attrs:
                import json
                try:
                    config_str = group.attrs["config"]
                    if isinstance(config_str, (str, bytes)):
                        group_info["config"] = json.loads(config_str)  # type: ignore
                    else:
                        group_info["config"] = None
                except (json.JSONDecodeError, TypeError):
                    group_info["config"] = None

            # Get dataset information
            datasets = {}
            for dataset_name in group.keys():  # type: ignore
                dataset = group[dataset_name]  # type: ignore
                datasets[dataset_name] = {
                    "shape": dataset.shape,  # type: ignore
                    "dtype": dataset.dtype,  # type: ignore
                    "size_mb": dataset.size * dataset.dtype.itemsize / (1024 * 1024),  # type: ignore
                }

            group_info["datasets"] = datasets

            # Determine number of frames
            if "translations" in group:  # type: ignore
                group_info["num_frames"] = group["translations"].shape[0]  # type: ignore
            else:
                group_info["num_frames"] = "N/A"

            # Determine rotation format
            if "rotations" in group:  # type: ignore
                rot_shape = group["rotations"].shape  # type: ignore
                if len(rot_shape) == 2 and rot_shape[1] == 4:
                    group_info["rotation_format"] = "quaternion"
                elif len(rot_shape) == 3 and rot_shape[1:] == (3, 3):
                    group_info["rotation_format"] = "matrix"
                else:
                    group_info["rotation_format"] = "unknown"
            else:
                group_info["rotation_format"] = "N/A"

            # Check for derivatives
            derivative_order = 0
            for key in group.keys():  # type: ignore
                if "derivative_order_" in key:
                    order = int(key.split("_")[-1])
                    derivative_order = max(derivative_order, order)
            group_info["derivative_order"] = derivative_order

            info[group_name] = group_info

            # Print detailed information if verbose
            if verbose:
                print(f"Group: {group_name}")
                print(
                    f"  Metadata: {group_info['metadata'][:100]}..."
                    if len(str(group_info["metadata"])) > 100
                    else f"  Metadata: {group_info['metadata']}"
                )
                print(f"  Sample Rate: {group_info['sample_rate']} Hz")
                print(f"  Unit: {group_info['unit']}")
                print(f"  Number of Frames: {group_info['num_frames']}")
                print(f"  Rotation Format: {group_info['rotation_format']}")
                print(f"  Derivative Order: {group_info['derivative_order']}")
                print("  Datasets:")
                for ds_name, ds_info in datasets.items():
                    print(
                        f"    - {ds_name}: shape={ds_info['shape']}, dtype={ds_info['dtype']}, size={ds_info['size_mb']:.3f} MB"
                    )
                print()

        if verbose:
            print(f"{'=' * 80}\n")

    return info


def load_hdf5_transformations(
    filename: Union[str, Path],
    group_name: Optional[str] = None,
    as_matrices: bool = True,
) -> Dict[str, any]:  # type: ignore
    """
    Load transformation data from HDF5 file.

    Args:
        filename: Path to HDF5 file
        group_name: Trajectory group to load, or a group holding trajectory
            groups such as ``"jts"`` of a multimodal ``session.h5``
            (None = every trajectory group of the file, see
            :func:`find_trajectory_groups`)
        as_matrices: If True, convert quaternions to rotation matrices

    Returns:
        Dictionary keyed by the group path (``"T_model_origin_mand_landmark_t"``
        in ``jaw_motion.h5``, ``"jts/T_model_origin_mand_landmark_t"`` in a
        ``session.h5``) containing transformation data:
        {
            'group_name': {
                'transformations': np.ndarray (N, 4, 4) - Homogeneous transformation matrices
                'translations': np.ndarray (N, 3) - Translation vectors
                'rotations': np.ndarray (N, 3, 3) or (N, 4) - Rotation matrices or quaternions
                'sample_rate': float - Sample rate in Hz
                'unit': str - Unit of translations
                'metadata': str - Metadata string
                'derivatives': dict - Derivatives with convenient aliases:
                    - Original keys (e.g., 'translational_derivative_order_1')
                    - Translational: 'translational_velocity', 'translational_acceleration'
                    - Rotational: 'angular_velocity', 'angular_acceleration',
                      the rates of the stored rotation components, (N, 4)
                      dq/dt for quaternion exports and (N, 3, 3) for matrix
                      exports. Split files of 1.1.1 hold (N, 3) rates of
                      rotation vectors instead.
                    - Generic (for backward compatibility): 'velocity', 'acceleration'
                'derivative_units': dict - Unit of each derivative key and
                    alias (e.g. 'm/s'), from the unit attribute of the dataset.
                    Files written before JTS 1.2.0 have no unit attributes, so
                    the unit is inferred. Exports of 1.1.1 hold 'mm/frame' and
                    '1/frame' (quaternion components), split files of 1.1.1
                    hold '{unit}/s' and 'rad/s' (rotation vector rates).
                'frame_data': dict - Per-row datasets of the group, each (N,):
                    - 'source_frame': frame index in the data source, -1 for
                      synthetic transition rows
                    - 'valid': True for rows with a measured pose
                    - 't_master_us': acquisition time in microseconds (camera
                      source only), NaN for synthetic rows
                    - extra datasets of ``JawMotionAnalysis.frame_datasets``
                  Files written before JTS 1.2.0 have none of them.
            }
        }

    Example:
        >>> data = hlp.load_hdf5_transformations('jaw_motion.h5')
        >>> group = data['T_model_origin_mand_landmark_t']
        >>>
        >>> # Access transformations
        >>> transforms = group['transformations']
        >>>
        >>> # Access translational derivatives
        >>> if 'translational_velocity' in group['derivatives']:
        ...     trans_vel = group['derivatives']['translational_velocity']
        ...     print(f"Max translational velocity: {np.nanmax(np.linalg.norm(trans_vel, axis=1)):.3f} m/s")
        >>>
        >>> # Access rotational derivatives
        >>> if 'angular_velocity' in group['derivatives']:
        ...     ang_vel = group['derivatives']['angular_velocity']
        ...     print(f"Max |dq/dt|: {np.nanmax(np.linalg.norm(ang_vel, axis=1)):.3f} 1/s")
    """
    filename = Path(filename)
    if not filename.exists():
        raise FileNotFoundError(f"HDF5 file not found: {filename}")

    results = {}

    with h5py.File(filename, "r") as f:
        groups_to_load = find_trajectory_groups(f, group_name)
        if group_name and not groups_to_load:
            if group_name.strip("/") not in f:
                logger.warning(f"Group '{group_name}' not found in HDF5 file")
            else:
                raise ValueError(
                    f"Group '{group_name}' is not a trajectory group (translations and "
                    f"rotations datasets) and holds none"
                )
        elif not groups_to_load:
            logger.warning(f"No JTS trajectory groups found in {filename}")

        for gname in groups_to_load:
            group = f[gname]
            data = {}

            # Load translations
            if "translations" in group:  # type: ignore
                data["translations"] = group["translations"][:]  # type: ignore
            else:
                raise ValueError(
                    f"Group '{gname}' does not contain 'translations' dataset"
                )

            # Load rotations
            if "rotations" in group:  # type: ignore
                rotations_data = _read_rotations(group)  # type: ignore

                # Determine format and convert if needed
                if rotations_data.shape[1] == 4:  # type: ignore # Quaternions (scalar-first format)
                    if as_matrices:
                        # Convert quaternions to rotation matrices (NaN rows = no pose)
                        data["rotations"] = quaternions_to_rotations(rotations_data)
                    else:
                        data["rotations"] = rotations_data
                else:  # Already rotation matrices
                    data["rotations"] = rotations_data
            else:
                raise ValueError(
                    f"Group '{gname}' does not contain 'rotations' dataset"
                )

            # Construct 4x4 transformation matrices
            if as_matrices:
                if data["rotations"].ndim == 3:  # type: ignore # Already matrices
                    N = len(data["translations"])  # type: ignore
                    data["transformations"] = np.zeros((N, 4, 4))
                    data["transformations"][:, :3, :3] = data["rotations"]
                    data["transformations"][:, :3, 3] = data["translations"]
                    data["transformations"][:, 3, 3] = 1.0
                else:  # Quaternions - convert to matrices
                    N = len(data["translations"])  # type: ignore
                    data["transformations"] = np.zeros((N, 4, 4))
                    # Convert quaternions to matrices for transformations
                    data["transformations"][:, :3, :3] = quaternions_to_rotations(data["rotations"])
                    data["transformations"][:, :3, 3] = data["translations"]
                    data["transformations"][:, 3, 3] = 1.0

            # Load metadata and attributes
            data["sample_rate"] = group.attrs.get("sample_rate", None)
            data["unit"] = group.attrs.get("unit", "mm")
            data["metadata"] = group.attrs.get("metadata", "")
            
            # Load config if available
            if "config" in group.attrs:
                try:
                    config_str = group.attrs["config"]
                    if isinstance(config_str, (str, bytes)):
                        data["config"] = json.loads(config_str)  # type: ignore
                    else:
                        data["config"] = None
                except json.JSONDecodeError:
                    data["config"] = None
            else:
                data["config"] = None

            # Load derivatives if available (organized by type for easier access)
            derivatives = {}
            # Unit attribute of each derivative dataset and alias (JTS >= 1.2.0)
            derivative_units: Dict[str, str] = {}
            for key in group.keys():  # type: ignore
                if "derivative" in key.lower():
                    deriv_data = group[key][:]  # type: ignore
                    # Provide both original key and simplified access
                    derivatives[key] = deriv_data
                    deriv_unit = group[key].attrs.get("unit")  # type: ignore
                    if isinstance(deriv_unit, bytes):
                        deriv_unit = deriv_unit.decode()

                    # Add convenient aliases based on type and order
                    if "translational" in key.lower():
                        if "order_1" in key.lower() or "first" in key.lower():
                            derivatives["translational_velocity"] = deriv_data
                            # Also add generic 'velocity' for backward compatibility
                            if "velocity" not in derivatives:
                                derivatives["velocity"] = deriv_data
                        elif "order_2" in key.lower() or "second" in key.lower():
                            derivatives["translational_acceleration"] = deriv_data
                            # Also add generic 'acceleration' for backward compatibility
                            if "acceleration" not in derivatives:
                                derivatives["acceleration"] = deriv_data
                    elif "rotational" in key.lower():
                        if "order_1" in key.lower() or "first" in key.lower():
                            derivatives["rotational_velocity"] = deriv_data
                            derivatives["angular_velocity"] = deriv_data
                        elif "order_2" in key.lower() or "second" in key.lower():
                            derivatives["rotational_acceleration"] = deriv_data
                            derivatives["angular_acceleration"] = deriv_data

                    if not deriv_unit:
                        deriv_unit = _inferred_derivative_unit(group, key)  # type: ignore
                    for alias, arr in derivatives.items():
                        if arr is deriv_data:
                            derivative_units[alias] = str(deriv_unit)

            if derivatives:
                data["derivatives"] = derivatives
            else:
                # Provide empty dict for consistent interface
                data["derivatives"] = {}
            data["derivative_units"] = derivative_units

            # Per-row datasets (source_frame, valid, t_master_us, extras)
            data["frame_data"] = _frame_datasets_of(group, len(data["translations"]))

            results[gname] = data

            logger.info(
                f"Loaded '{gname}': {len(data['translations'])} frames at {data['sample_rate']} Hz"
            )  # type: ignore

    return results


def visualize_hdf5_trajectory(
    filename: Union[str, Path],
    group_name: Optional[str] = None,
    frame_step: int = 100,
    show_frames: bool = True,
    frame_scale: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
) -> Tuple[Figure, Axes]:
    """
    Visualize trajectory from HDF5 file in 3D.

    Args:
        filename: Path to HDF5 file
        group_name: Trajectory group to visualize, or a parent group such as
            ``"jts"`` (None or a parent = its first trajectory group)
        frame_step: Plot coordinate frame every N frames
        show_frames: Whether to show coordinate frames along trajectory
        frame_scale: Scale factor for coordinate frame arrows (None = auto-calculate as 3% of trajectory range)
        save_path: Optional path to save the figure
        title: Plot title (auto-generated if None)

    Returns:
        Figure and Axes objects

    Example:
        >>> fig, ax = hlp.visualize_hdf5_trajectory('jaw_motion.h5', frame_step=200)
        >>> plt.show()
    """
    # Load data
    data = load_hdf5_transformations(filename, group_name, as_matrices=True)

    if not data:
        raise ValueError(f"No data loaded from {filename}")

    # First trajectory group if none is named or a parent group (e.g. "jts") is named
    if group_name is None or group_name.strip("/") not in data:
        group_name = list(data.keys())[0]
    else:
        group_name = group_name.strip("/")

    group_data = data[group_name]
    T_t = group_data["transformations"]
    unit = group_data["unit"]
    sample_rate = group_data["sample_rate"]

    # Create title
    if title is None:
        title = f"Trajectory: {group_name}\n({len(T_t)} frames at {sample_rate} Hz)"

    # Create 3D plot
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Extract trajectory (rows without a pose are NaN and leave gaps in the line)
    trajectory = T_t[:, :3, 3]
    finite = _finite_rows(trajectory)
    if not len(finite):
        raise ValueError(f"Group '{group_name}' has no frame with a pose")

    # Auto-scale frame size based on trajectory extent
    if frame_scale is None or frame_scale <= 0:
        # Calculate trajectory range (max extent in any dimension)
        trajectory_range = _finite_extent(trajectory) or 1.0

        # Set frame scale to 2-5% of trajectory range
        frame_scale = trajectory_range * 0.03
        logger.debug(
            f"Auto-calculated frame_scale: {frame_scale:.4f} {unit} "
            f"(3% of trajectory range: {trajectory_range:.4f} {unit})"
        )

    # Plot trajectory line
    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        trajectory[:, 2],
        "b-",
        linewidth=2,
        label="Trajectory",
        alpha=0.7,
    )

    # Plot start and end points (first and last frame with a pose)
    ax.scatter(
        *finite[0], color="green", s=100, label="Start", marker="o", zorder=10
    )
    ax.scatter(*finite[-1], color="red", s=100, label="End", marker="s", zorder=10)

    # Plot coordinate frames
    if show_frames and frame_step > 0:
        frame_indices = range(0, len(T_t), frame_step)
        for idx in frame_indices:
            origin = T_t[idx, :3, 3]
            R_mat = T_t[idx, :3, :3]
            if not (np.isfinite(origin).all() and np.isfinite(R_mat).all()):
                continue  # no pose in this frame

            # Draw coordinate axes
            colors = ["r", "g", "b"]
            axis_labels = ["X", "Y", "Z"]
            for i, (color, label) in enumerate(zip(colors, axis_labels)):
                axis = R_mat[:, i] * frame_scale
                ax.quiver(
                    origin[0],
                    origin[1],
                    origin[2],
                    axis[0],
                    axis[1],
                    axis[2],
                    color=color,
                    alpha=0.6,
                    arrow_length_ratio=0.3,
                    linewidth=1.5,
                )

    # Set labels and title
    ax.set_xlabel(f"X [{unit}]")
    ax.set_ylabel(f"Y [{unit}]")
    ax.set_zlabel(f"Z [{unit}]")  # type: ignore
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Equal aspect ratio (over the frames with a pose)
    max_range = (_finite_extent(trajectory) or 1.0) / 2.0

    mid_x, mid_y, mid_z = (finite.max(axis=0) + finite.min(axis=0)) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)  # type: ignore

    plt.tight_layout()

    # Save if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved trajectory plot to {save_path}")

    return fig, ax


def compare_hdf5_trajectories(
    filename: Union[str, Path],
    group_names: Optional[List[str]] = None,
    component: str = "translations",
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[Figure, Axes]:
    """
    Compare multiple trajectories from HDF5 file (e.g., raw vs smoothed).

    Args:
        filename: Path to HDF5 file
        group_names: List of trajectory groups to compare, as paths in the
            file (None = all trajectory groups)
        component: What to plot:
            - 'translations' - X, Y, Z translations
            - 'rotations_euler' - Roll, Pitch, Yaw
            - 'rotations_rotvec' - Rotation vector components
            - 'translational_velocity' - Linear velocity (1st derivative)
            - 'translational_acceleration' - Linear acceleration (2nd derivative)
            - 'angular_velocity' - 1st rotational derivative, the rates of the
              stored rotation components (dq_w/dt to dq_z/dt for quaternion
              exports, dR_ij/dt for matrix exports)
            - 'angular_acceleration' - 2nd rotational derivative, same layout
        save_path: Optional path to save the figure

    Returns:
        Figure and a flat array of Axes, one per component. Three for
        translations, rotations and translational derivatives, four for
        quaternion rates, nine (a 3 x 3 grid) for matrix element rates and
        three for the rotation vector rates of split files of JTS 1.1.1.
        The labels carry the unit of each derivative (see
        ``derivative_units`` of :func:`load_hdf5_transformations`).

    Example:
        >>> # Compare trajectories
        >>> fig, ax = hlp.compare_hdf5_trajectories('jaw_motion.h5',
        ...     group_names=['T_model_origin_mand_landmark_t', 'T_model_origin_mand_landmark_t_smooth'])
        >>>
        >>> # Compare translational velocities
        >>> fig, ax = hlp.compare_hdf5_trajectories('jaw_motion.h5',
        ...     component='translational_velocity')
        >>> plt.show()
    """
    # Load data
    data = load_hdf5_transformations(filename, as_matrices=True)

    if not data:
        raise ValueError(f"No data loaded from {filename}")

    # Use all groups if not specified
    if group_names is None:
        group_names = list(data.keys())

    # Validate groups exist
    for gname in group_names:
        if gname not in data:
            raise ValueError(f"Group '{gname}' not found in HDF5 file")

    components = (
        "translations", "rotations_euler", "rotations_rotvec", "translational_velocity",
        "translational_acceleration", "angular_velocity", "angular_acceleration",
    )
    if component not in components:
        raise ValueError(
            "component must be 'translations', 'rotations_euler', 'rotations_rotvec', "
            "'translational_velocity', 'translational_acceleration', "
            "'angular_velocity', or 'angular_acceleration'"
        )

    # Get unit from first group
    unit = data[group_names[0]]["unit"]

    # Data of each group, (N, k) with one column per panel
    series = []
    for gname in group_names:
        group_data = data[gname]
        if component == "translations":
            plot_data = group_data["translations"]
            unit_str = unit
        elif component == "rotations_euler":
            plot_data = _rotations_to(group_data["rotations"], "euler")
            unit_str = "deg"
        elif component == "rotations_rotvec":
            plot_data = _rotations_to(group_data["rotations"], "rotvec")
            unit_str = "deg"
        else:
            if component not in group_data["derivatives"]:
                logger.warning(
                    f"Derivative '{component}' not found in group '{gname}', skipping"
                )
                continue
            plot_data = group_data["derivatives"][component]
            # Unit attribute of the dataset, inferred for files of JTS 1.1.1
            unit_str = group_data.get("derivative_units", {}).get(component, "")
        plot_data = np.asarray(plot_data).reshape(len(plot_data), -1)
        series.append((gname, group_data, plot_data, unit_str))

    n_panels = series[0][2].shape[1] if series else 3
    labels, ylabel_base = _comparison_panel_labels(component, n_panels)

    # Create figure
    if n_panels == 9:  # rotation matrix elements
        fig, axes = plt.subplots(3, 3, figsize=(15, 9), sharex=True)
    else:
        fig, axes = plt.subplots(n_panels, 1, figsize=(12, 3 * n_panels), sharex=True)
    axes = np.atleast_1d(axes).ravel()

    # Plot each group
    colors = plt.cm.tab10(np.linspace(0, 1, len(group_names)))  # type: ignore

    for gname, group_data, plot_data, unit_str in series:
        if plot_data.shape[1] != n_panels:
            logger.warning(
                f"Group '{gname}' has {plot_data.shape[1]} components of '{component}' "
                f"and not {n_panels} like '{series[0][0]}', skipping"
            )
            continue

        # Time of each row from the acquisition time, else the source frame, else the row index
        fd = group_data.get("frame_data", {})
        time, _basis = derivative_time_axis(
            len(plot_data), group_data["sample_rate"], fd.get("t_master_us"), fd.get("source_frame")
        )

        # Plot each component
        for i, (ax, label) in enumerate(zip(axes, labels)):
            ax.plot(
                time,
                plot_data[:, i],
                label=gname,
                color=colors[group_names.index(gname)],
                alpha=0.7,
                linewidth=1.5,
            )
            ax.set_ylabel(f"{ylabel_base}{label} [{unit_str}]" if unit_str
                          else f"{ylabel_base}{label}")
            ax.grid(True, alpha=0.3)
            ax.legend()

    for ax in axes[-3:] if n_panels == 9 else axes[-1:]:
        ax.set_xlabel("Time [s]")
    fig.suptitle(f"Trajectory Comparison: {component}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    # Save if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved comparison plot to {save_path}")

    return fig, axes


def _comparison_panel_labels(component: str, n_panels: int) -> Tuple[List[str], str]:
    """Panel labels and label prefix of :func:`compare_hdf5_trajectories`."""
    if component == "translations":
        return ["X", "Y", "Z"], "Translation "
    if component == "rotations_euler":
        return ["Roll (X)", "Pitch (Y)", "Yaw (Z)"], "Rotation "
    if component == "rotations_rotvec":
        return ["ωX", "ωY", "ωZ"], "Rotation Vector "
    if component.startswith("translational"):
        base = "Translational Velocity " if "velocity" in component else "Translational Acceleration "
        return ["X", "Y", "Z"], base
    # Rotational derivatives are rates of the stored rotation components.
    d, dt = ("d", "dt") if "velocity" in component else ("d²", "dt²")
    if n_panels == 4:  # quaternion [w, x, y, z]
        return [f"{d}q_{c}/{dt}" for c in "wxyz"], ""
    if n_panels == 9:  # rotation matrix elements
        return [f"{d}R_{i}{j}/{dt}" for i in "123" for j in "123"], ""
    # Split files of JTS 1.1.1, rates of rotation vectors
    return [f"{d}r_{c}/{dt} (rotation vector)" for c in "xyz"][:n_panels], ""


def _rows_of_source_interval(source_frame: np.ndarray, start: int, end: int) -> np.ndarray:
    """Rows whose source frame lies in ``[start, end]``, plus synthetic rows between two such rows."""
    src = np.asarray(source_frame, dtype=np.int64).reshape(-1)
    real = src >= 0
    sel = real & (src >= start) & (src <= end)
    idx = np.arange(src.size)
    prev_real = np.maximum.accumulate(np.where(real, idx, -1))
    next_real = np.minimum.accumulate(np.where(real, idx, src.size)[::-1])[::-1]
    inner = (~real) & (prev_real >= 0) & (next_real < src.size)
    sel[inner] = sel[prev_real[inner]] & sel[next_real[inner]]
    return np.flatnonzero(sel)


def split_hdf5_by_sub_experiments(
    filename: Union[str, Path],
    sub_experiments: Optional[Dict[str, Union[List[int], List[List[int]]]]] = None,
    config_file: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    group_names: Optional[List[str]] = None,
    copy_all_groups: bool = True,
    sample_rate: Optional[float] = None,
    frame_offset: Optional[int] = None,
) -> Dict[str, Path]:
    """
    Split an HDF5 file into multiple files based on sub-experiment intervals.

    This function efficiently extracts specific frame ranges from trajectory data
    and saves them as separate HDF5 files. Useful for isolating specific motion
    types (e.g., chewing, opening/closing) from a larger recording.

    Intervals are frame numbers of the data source. Exports of JTS 1.2.0 and
    later carry them per row (``source_frame``), so rows are selected through
    it, also in exports of connected intervals. Synthetic transition rows
    between two selected rows are kept. Older files are split by row number
    (see ``frame_offset``). The per-row datasets (``source_frame``, ``valid``,
    ``t_master_us``) are copied. Each group keeps its rotation format
    (quaternions or matrices) and its derivative order, and the derivatives
    are computed again on the time axis of the export
    (:func:`derivative_time_axis`).

    Args:
        filename: Path to the source HDF5 file
        sub_experiments: Dictionary mapping sub-experiment names to frame intervals.
                        Each value can be either:
                        - [start, end]: Single interval (inclusive)
                        - [[s1,e1], [s2,e2], ...]: Multiple intervals to concatenate
                        Example: {
                            'open_close': [15300, 18400],
                            'chewing': [24400, 26051],
                            'complex': [[18500, 19000], [26100, 26600]]
                        }
                        If None, must provide config_file.
        config_file: Path to config JSON file containing sub_experiments definition.
                    The config should have the structure:
                    {'analysis': {'experiment': {'sub_experiments': {...}}}}
                    If provided, overrides sub_experiments parameter.
                    Can also automatically detect frame_offset from
                    'analysis.experiment.frame_interval[0]'.
        output_dir: Directory to save split files. If None, uses same directory as source.
        group_names: List of trajectory groups to split, as paths in the file
                    or parent groups such as "jts" of a session.h5. If None,
                    splits all groups.
        copy_all_groups: If True, copies all groups even if not in group_names.
                        If False, only copies specified groups.
        sample_rate: Sample rate in Hz. If None, the sample_rate attribute of
                    each group is used. It sets the time axis of the
                    derivatives of files without t_master_us.
        frame_offset: Offset to subtract from sub_experiment frame numbers of
                     files without a ``source_frame`` dataset (written before
                     JTS 1.2.0). Files with ``source_frame`` select rows by
                     source frame number, so the intervals are used as given
                     and the offset is not needed.
                     Useful when HDF5 file contains frames that were extracted from
                     a larger recording with a frame_interval. For example, if the
                     original recording was stored with frame_interval=[15300, 27000],
                     frames in the HDF5 are numbered [0, 11700], but sub_experiments
                     are defined in original frame numbers [15300, 27000].
                     Set frame_offset=15300 to automatically adjust.
                     If None and config_file is provided, automatically reads from
                     'analysis.experiment.frame_interval[0]'.

    Returns:
        Dictionary mapping sub-experiment names to output file paths. A
        sub-experiment whose intervals match no row of any group gets no file
        (a warning names it).

    Example:
        >>> # Option 1: Provide sub_experiments directly with frame_offset
        >>> sub_exps = {
        ...     'open_close': [15300, 18400],   # Original frame numbers
        ...     'chewing': [24400, 26051],
        ... }
        >>> output_files = hlp.split_hdf5_by_sub_experiments(
        ...     'jaw_motion.h5',
        ...     sub_experiments=sub_exps,
        ...     frame_offset=15300,  # HDF5 frames start at 0, but intervals at 15300
        ...     output_dir='sub_experiments/'
        ... )
        >>>
        >>> # Option 2: Load from config file (auto-detects frame_offset)
        >>> # Config has: "frame_interval": [15300, 27000]
        >>> # Sub-experiments use original frame numbers
        >>> output_files = hlp.split_hdf5_by_sub_experiments(
        ...     'jaw_motion.h5',
        ...     config_file='config/config.json',  # Automatically uses 15300 as offset
        ...     output_dir='sub_experiments/'
        ... )
        >>>
        >>> # Option 3: Frames already match (no offset needed)
        >>> sub_exps = {'first_half': [0, 100], 'second_half': [100, 200]}
        >>> output_files = hlp.split_hdf5_by_sub_experiments(
        ...     'jaw_motion.h5',
        ...     sub_experiments=sub_exps  # No frame_offset needed
        ... )
        >>>
        >>> # Creates: sub_experiments/jaw_motion_open_close.h5
        >>> #          sub_experiments/jaw_motion_chewing.h5
    """
    import json

    filename = Path(filename)
    if not filename.exists():
        raise FileNotFoundError(f"HDF5 file not found: {filename}")

    # Load sub_experiments from config file if provided
    if config_file is not None:
        config_file = Path(config_file)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

        logger.info(f"Loading sub-experiments from config: {config_file}")
        with open(config_file, "r") as f:
            config = json.load(f)

        try:
            sub_experiments = config["analysis"]["experiment"]["sub_experiments"]
            if sub_experiments:
                logger.info(
                    f"Loaded {len(sub_experiments)} sub-experiments from config"
                )

            # Auto-detect frame_offset from config if not explicitly provided
            if frame_offset is None:
                try:
                    frame_interval = config["analysis"]["experiment"]["frame_interval"]
                    if (
                        frame_interval
                        and isinstance(frame_interval, list)
                        and len(frame_interval) >= 2
                    ):
                        frame_offset = frame_interval[0]
                        logger.info(
                            f"Auto-detected frame_offset from config: {frame_offset}"
                        )
                except KeyError:
                    pass  # No frame_interval in config, frame_offset remains None

        except KeyError as e:
            raise ValueError(
                f"Config file missing required key: {e}. "
                "Expected structure: {{'analysis': {{'experiment': {{'sub_experiments': {{...}}}}}}}}"
            )

    # Validate that we have sub_experiments
    if sub_experiments is None:
        raise ValueError(
            "Must provide either 'sub_experiments' or 'config_file' parameter"
        )

    if not sub_experiments:
        raise ValueError("No sub-experiments defined (empty dictionary)")

    # Files with a per-row source_frame (JTS >= 1.2) are split by source frame
    # number, so they use the intervals as given. frame_offset maps the
    # intervals to row numbers for files without source_frame.
    source_sub_experiments = sub_experiments

    if frame_offset is not None and frame_offset != 0:
        adjusted_sub_experiments: Dict[str, Union[List[int], List[List[int]]]] = {}
        for name, intervals in sub_experiments.items():  # type: ignore
            if isinstance(intervals[0], list):
                # Multiple intervals: [[s1,e1], [s2,e2], ...]
                adjusted_sub_experiments[name] = [
                    [int(start) - frame_offset, int(end) - frame_offset]  # type: ignore
                    for start, end in intervals  # type: ignore
                ]
            else:
                # Single interval: [start, end]
                adjusted_sub_experiments[name] = [
                    int(intervals[0]) - frame_offset,  # type: ignore
                    int(intervals[1]) - frame_offset,  # type: ignore
                ]
        sub_experiments = adjusted_sub_experiments

    # Determine output directory
    if output_dir is None:
        output_dir = filename.parent
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load full data once
    logger.info(f"Loading HDF5 file: {filename}")
    full_data = load_hdf5_transformations(filename, as_matrices=True)
    if not full_data:
        raise ValueError(f"{filename} holds no JTS trajectory group")

    # Rotation format of each group (quaternions or matrices), kept in the split
    with h5py.File(filename, "r") as f_in:
        quaternion_groups = {g: f_in[g]["rotations"].ndim == 2 for g in full_data}

    if frame_offset is not None and frame_offset != 0:
        if any("source_frame" not in d.get("frame_data", {}) for d in full_data.values()):
            logger.info(
                f"Intervals of groups without source_frame are shifted by -{frame_offset} "
                f"(frame_offset)"
            )
        else:
            logger.info(
                f"frame_offset {frame_offset} is not used, every group selects its rows "
                f"through source_frame"
            )

    # Groups to split, also below a parent group such as "jts" of a session.h5
    if group_names is None:
        group_names = list(full_data.keys())
    else:
        resolved: List[str] = []
        for name in group_names:
            key = name.strip("/")
            found = [key] if key in full_data else [
                g for g in full_data if g.startswith(key + "/")
            ]
            if not found:
                message = (
                    f"Group '{name}' is not a trajectory group of {filename.name} and "
                    f"holds none (available: {list(full_data)})"
                )
                if not copy_all_groups:
                    raise ValueError(message)
                logger.warning(message)
            resolved.extend(found)
        group_names = list(dict.fromkeys(resolved))

    output_files = {}

    # Process each sub-experiment
    for sub_name, interval_data in sub_experiments.items():
        logger.info(f"Processing sub-experiment: {sub_name}")

        # Determine output filename
        base_name = filename.stem
        output_file = output_dir / f"{base_name}_{sub_name}.h5"

        # Determine if we have single or multiple intervals
        def _as_intervals(data) -> List[List[int]]:
            return [list(iv) for iv in data] if isinstance(data[0], list) else [list(data)]

        intervals = _as_intervals(interval_data)
        source_intervals = _as_intervals(source_sub_experiments[sub_name])  # type: ignore
        if len(intervals) > 1:
            logger.info(f"  Concatenating {len(intervals)} intervals")
        else:
            logger.info(f"  Single interval: [{source_intervals[0][0]}, {source_intervals[0][1]}]")

        # Create output HDF5 file
        with h5py.File(output_file, "w") as f_out:
            # Copy file-level metadata from source if available
            with h5py.File(filename, "r") as f_in:
                if "creation_date" in f_in.attrs:
                    f_out.attrs["original_creation_date"] = f_in.attrs["creation_date"]
                if "jts_version" in f_in.attrs:
                    f_out.attrs["jts_version"] = f_in.attrs["jts_version"]
                if "config" in f_in.attrs:
                    f_out.attrs["config"] = f_in.attrs["config"]

            # Add metadata specific to split file
            import datetime
            f_out.attrs["creation_date"] = datetime.datetime.now().isoformat()
            f_out.attrs["split_from"] = str(filename.name)
            f_out.attrs["sub_experiment"] = sub_name

            # Process each group
            n_groups_written = 0
            for group_name in (
                list(full_data.keys()) if copy_all_groups else group_names
            ):
                group_data = full_data[group_name]
                transforms = group_data["transformations"]
                frame_data = group_data.get("frame_data", {})
                source_frame = frame_data.get("source_frame")

                # Rows of each interval (inclusive ends), selected through source_frame
                # when the file has it, else by row number (after frame_offset).
                extracted_rows = []
                if source_frame is not None:
                    for start, end in source_intervals:
                        rows = _rows_of_source_interval(source_frame, int(start), int(end))
                        if rows.size == 0:
                            logger.warning(
                                f"  Interval [{start}, {end}] matches no source frame of "
                                f"{group_name}, skipping"
                            )
                            continue
                        extracted_rows.append(rows)
                else:
                    for start, end in intervals:
                        start, end = int(start), int(end)
                        if start < 0 or end >= len(transforms):
                            logger.warning(
                                f"  Interval [{start}, {end}] out of bounds for {group_name} "
                                f"(length: {len(transforms)}), skipping"
                            )
                            continue
                        extracted_rows.append(np.arange(start, end + 1))

                if not extracted_rows:
                    logger.warning(
                        f"  No valid frames for group {group_name}, skipping"
                    )
                    continue

                # Concatenate all intervals
                rows = np.concatenate(extracted_rows)
                sub_transforms = transforms[rows]
                sub_frame_data = {key: np.asarray(arr)[rows] for key, arr in frame_data.items()}
                logger.info(f"  Group {group_name}: extracted {len(rows)} frames")

                # Create group in output file
                grp = f_out.create_group(group_name)
                n_groups_written += 1

                # Save transformations
                grp.create_dataset(
                    "transformations", data=sub_transforms, compression="gzip"
                )

                # Extract and save translations and rotations separately
                translations = sub_transforms[:, :3, 3]
                rotations_mat = sub_transforms[:, :3, :3]

                grp.create_dataset(
                    "translations", data=translations, compression="gzip"
                )

                # Rotations in the format of the source group. Quaternions are
                # scalar-first and sign-continuous like store_transformations
                # (rows without a pose stay NaN).
                as_quaternion = quaternion_groups[group_name]
                rotations = (rotations_to_quaternions(rotations_mat, continuous=True)
                             if as_quaternion else rotations_mat)
                grp.create_dataset("rotations", data=rotations, compression="gzip")

                # Per-row datasets (source_frame, valid, t_master_us, extras)
                for key, arr in sub_frame_data.items():
                    _annotate_frame_dataset(
                        grp.create_dataset(key, data=arr, compression="gzip"), key
                    )

                # Time axis of the rows, as in the export
                rate = sample_rate if sample_rate is not None else group_data.get("sample_rate")
                time_s, basis = derivative_time_axis(
                    len(sub_transforms), rate,
                    sub_frame_data.get("t_master_us"), sub_frame_data.get("source_frame"),
                )

                # Save metadata
                if rate is not None:
                    grp.attrs["sample_rate"] = float(rate)
                grp.attrs["unit"] = group_data.get("unit", "m")
                grp.attrs["num_frames"] = len(sub_transforms)
                # Without a valid sample rate the duration is the span of t_master_us
                if _is_valid_rate(rate):
                    grp.attrs["duration"] = len(sub_transforms) / float(rate)  # type: ignore
                elif basis == "t_master_us":
                    grp.attrs["duration"] = float(time_s[-1] - time_s[0])
                else:
                    grp.attrs["duration"] = float("nan")
                grp.attrs["sub_experiment"] = sub_name
                grp.attrs["original_file"] = str(filename.name)
                if source_frame is not None:
                    grp.attrs["intervals"] = str(source_intervals)
                    grp.attrs["interval_basis"] = "source_frame"
                else:
                    grp.attrs["intervals"] = str(intervals)
                    grp.attrs["interval_basis"] = "row"

                # Copy config from source if available
                if group_data.get("config") is not None:
                    grp.attrs["config"] = json.dumps(group_data["config"])

                # Derivatives of the same order as in the source group, computed
                # again on the rows of the split (intervals are concatenated, so
                # the derivatives of the source do not hold at their joints).
                # Same definition, units and time axis as store_transformations.
                derivative_order = max(
                    (int(key.rsplit("_", 1)[-1]) for key in group_data["derivatives"]
                     if "_derivative_order_" in key and key.rsplit("_", 1)[-1].isdigit()),
                    default=0,
                )
                if derivative_order > 0:
                    logger.info(f"  Recalculating derivatives for {group_name}")
                    grp.attrs["derivative_time_basis"] = basis
                    _store_derivatives(
                        grp, sub_transforms, as_quaternion, derivative_order, time_s=time_s,
                        unit=grp.attrs["unit"], time_unit=_derivative_time_unit(rate, basis),
                        compression="gzip",
                    )

        if n_groups_written == 0:
            # No interval matched any row, so no file without trajectories is left.
            output_file.unlink()
            logger.warning(
                f"No frames of {filename.name} lie in the intervals of '{sub_name}', "
                f"no file written"
            )
            continue
        output_files[sub_name] = output_file
        logger.info(f"✓ Created: {output_file.name}")

    logger.info(f"Split complete. Created {len(output_files)} files in {output_dir}")
    return output_files
