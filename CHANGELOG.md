# Changelog

All notable changes to the Jaw Tracking System will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

---

## [1.2.0] - 2026-12-01

### Upgrade Notes
Existing configuration files run without edits. For data without tracking gaps, the
calibration and the trajectory of a single experiment interval are the same as with 1.1.1. The
following outputs and behaviors change.
- **Derivatives** in the HDF5 export are now per second and in the stored translation unit.
  Version 1.1.1 wrote them per frame and in millimeters, also when `output.scale_factor`
  converted the translations (the template converts to meters). To compare a file of an
  evenly sampled recording (a single Qualisys interval) with an old file, convert the new
  values as follows.
  - Translational first derivative, old = new / `scale_factor` / `sample_rate`.
  - Translational second derivative, old = new / `scale_factor` / `sample_rate`².
  - Rotational first derivative, old = new / `sample_rate`, and the second derivative
    old = new / `sample_rate`². This holds except near frames where the quaternion of 1.1.1
    flipped from q to -q. There the old values had spikes, which are gone now.
- **Time axis of the derivatives.** The derivatives are taken against the acquisition time
  `t_master_us` (camera source), else against `source_frame / sample_rate`, else against
  `row / sample_rate`. The group attribute `derivative_time_basis` names the basis
  (`"t_master_us"`, `"source_frame"` or `"sample_rate"`). Rows of connected intervals are
  therefore spaced by the frames between them, so the derivatives on and next to the transition
  rows differ from a per-row conversion.
- **Quaternion sign.** Stored quaternions (HDF5 export, split files, CSV) keep one sign along
  the trajectory. Parts of a recording can therefore have the opposite sign of 1.1.1. q and -q
  are the same rotation.
- **CSV files** now use `output.scale_factor` and `output.unit` like the HDF5 file and start
  with two `#` header lines. `np.loadtxt` and `load_csv_to_transformations()` skip them. With
  pandas, pass `comment="#", header=None` (with `comment="#"` alone, pandas takes the first data
  row as the header).
- **Split intervals are source frame numbers.** For exports of 1.2.0,
  `split_hdf5_by_sub_experiments()` selects rows through `source_frame`, so the intervals are
  frame numbers of the recording, as in the config. Scripts that passed row numbers, as the
  examples of 1.1.1 did (for example `{'first_half': [0, 100]}`), must add the start frame of the
  experiment interval. Otherwise they select other rows or none. `frame_offset` only applies to
  files without `source_frame`.
- **Connected intervals** (sub-experiments with `connect_intervals`) contain one more row per
  junction, and the interpolated rows differ slightly (see Changed).
- **Inclusive interval ends in the library.** `get_rigid_body_transform()` and
  `T_from_rigid_body()` now include the end frame of an interval, so `[100, 199]` gives 100
  frames instead of 99. Without an interval they return the whole recording,
  `(0, total_frames - 1)`. Code that calls them directly gets one more frame per interval.
- **Split files of 1.1.1** stored the quaternions scalar-last. The readers of 1.2.0 recognize
  these files, reorder the quaternions and log a warning. Split the export again with 1.2.0 to
  update them.
- **`visualization.show_plots`** now decides whether figures are shown. Version 1.1.1 showed
  them always. With `show_plots: false` the figures stay closed, and `output.save_plots` still
  writes them. `visualization.use_tex_font` now enables LaTeX fonts like `--latex`.
- **Stored configuration.** The `config` and `metadata` attributes of the HDF5 export keep
  only the last component of an absolute `data_source.filename` or `output.directory`.
- **HDF5 readers** return the groups of a JTS-MM `session.h5` under their path in the file (for
  example `jts/T_model_origin_mand_landmark_t`). Plain exports keep their group names.
- **Landmark order.** The README table of the six landmarks was wrong. Point 1 is the incisor and
  points 2 and 3 are the participant's left and right first molars, as the template
  `model_points` and `coordinate_origin_index = 0` assume. The old table listed the left and
  right canine or premolar as points 1 and 2 and the incisor as point 3. If you digitized after
  the old table, reorder the `points` of each jaw to incisor, left, right (old point 3 first,
  then old points 1 and 2, each with its frame interval). If you touched canines or premolars
  instead of the first molars, the template `model_points` do not fit your landmarks. List the
  model coordinates of the teeth you touched as `model_points`, in the same order.

### Added
- **ArUco camera data source** (`jts/aruco_camera.py`, `"type": "aruco_camera"`). It reads the
  camera tracking of [JTS-MM](https://github.com/paulotto/jts-mm), either a standalone tracking
  HDF5 file or a multimodal JTS-MM `session.h5`. Rows of a multimodal session are placed on the
  camera trigger grid, so that dropped camera frames become NaN poses and frame indices stay
  proportional to time. The supported file layouts are described in `docs/ARUCO_CAMERA.md`. The
  module needs no packages beyond the JTS dependencies.
- **Per-row datasets** in every exported HDF5 trajectory group. `source_frame` is the frame index
  in the data source (`-1` for interpolated transition rows), `valid` marks rows with a measured
  pose, and `t_master_us` is the acquisition time in microseconds for data sources with
  per-frame timestamps (the camera source). `load_hdf5_transformations()` returns them as
  `frame_data`.
- **`output.hdf5_append_group`** writes the trajectories into a group of `data_source.filename`
  (for example `/jts` of a `session.h5`) instead of a separate `jaw_motion.h5`. It needs an
  HDF5 data source. A `.mat` source is rejected before the analysis starts. A later run
  replaces the whole group that JTS wrote before, so no group of an earlier run is left behind.
  The other groups of the file are not changed. JTS sets the root attributes
  `jts_analysis_date` and `jts_version` of the file.
- **Unit attributes** on the derivative datasets (`unit`, e.g. `m/s`, `m/s^2`, `1/s`) and the
  group attribute `derivative_time_basis`.
- **API additions.** `jts.aruco_camera.ArucoCameraData` (reads a camera tracking file) and
  `ArucoCameraMotionCaptureData` (the data source), `MotionCaptureData.frame_times_us()` (hook
  for data sources with timestamps), `JawMotionAnalysis.frame_times_us()`,
  `JawMotionAnalysis.source_frames`, `JawMotionAnalysis.frame_datasets` (extra per-row datasets
  to export, the names `source_frame`, `valid`, `t_master_us` and the trajectory dataset names
  are reserved), `JawMotionAnalysis.calibration_bodies()` and
  `MultiIntervalProcessor.source_frames`. `JawMotionAnalysis.sub_experiment_source_frames` holds
  the source frames of each sub-experiment trajectory in memory, for callers such as JTS-MM that
  need their time. The sub-experiment trajectories themselves are not exported. In `jts.helper`
  the new functions are `rotations_to_quaternions()`, `quaternions_to_rotations()`,
  `derivative_time_axis()`, `find_trajectory_groups()`, `is_trajectory_group()`,
  `is_legacy_split_group()`, `check_frame_dataset_name()`, `continuous_rotation_vectors()` and
  `enable_tex_font()`, and the constants `TEX_FONT_RC_PARAMS` (the matplotlib settings of
  `enable_tex_font()`) and `ROTATIONAL_DERIVATIVE_NOTE` (the `note` attribute of the quaternion
  rates). `JawMotionAnalysis.config_for_export()` gives the configuration as it is stored in the
  export, and `JawMotionAnalysis.show_plots` reads `visualization.show_plots`.
  `load_hdf5_transformations()` also returns `derivative_units`, the unit of each derivative.
  New keyword arguments are `mode`, `parent_group` and `frame_datasets` of
  `store_transformations()`, `continuous` of `rotations_to_quaternions()` (one sign along the
  trajectory), `time_s` and `scale_factor` of `compute_derivatives()`, `scale_factor` and `unit`
  of `save_transformation_to_csv()`, and `show` of
  `QualysisDataPlotUtils.visualize_qualysis_data()`.
- **Static figure export without Chrome.** `JawMotionVisualizer.export_for_latex()` writes PDF,
  PNG and SVG with matplotlib when Kaleido cannot find Chrome (for example on linux-arm64). EPS
  is always written with matplotlib, because Kaleido 1.x has no EPS export.
- **Optional dependencies** as extras, `jaw-tracking-system[viz]` (plotly, kaleido) and
  `jaw-tracking-system[streaming]` (qtm-rt).
- **Tests** for the camera source, the trigger grid and its period fit, interval transitions,
  smoothing with tracking gaps and through 180 degrees, export units, HDF5 tools on files with
  NaN rows and on a `session.h5`, the split, the precision analysis with dropped frames, split
  files of 1.1.1, the quaternion sign, the inclusive interval convention, the Qualisys `.mat`
  loader, the messages for missing optional packages and the command line interface on the
  template configuration (with synthetic recordings).
- `docs/ARUCO_CAMERA.md` and a JTS-MM section in the README.

### Changed
- **Inclusive frame intervals everywhere.** `[start, end]` covers `end - start + 1` frames.
  `T_from_rigid_body()`, `get_rigid_body_transform()` and the raw-data plots now include the end
  frame, like the calibration and the relative motion did already. The default interval of a
  whole recording is `(0, total_frames - 1)`.
- **Interval transitions** bridge only the frames that are missing between two intervals. Both
  real end frames are kept. Version 1.1.1 repeated the last pose of the previous interval and
  dropped the first frame of the next one. A pose that is missing at an interval edge no longer
  stops the analysis. The transition then interpolates between the nearest frames with a pose,
  each transition row at its own place in time, and the missing frames stay NaN.
- **Lost tracking (NaN poses).** Relative transforms are NaN for frames where a body has no pose.
  The averaged calibration transforms ignore NaN frames and log how many were dropped. The
  export writes NaN rows instead of raising. NaN warnings give the number of frames and the
  first few frame indices instead of the full list.
- **`TransformationFilter`** smooths each run of finite poses separately and keeps tracking gaps
  NaN. Runs shorter than the window use the largest odd window that fits, or stay unfiltered.
  Gap-free input gives the same result as before, unless the rotation angle passes 180 degrees
  (see Fixed).
- **Derivatives with tracking gaps** are computed over each run of rows with a pose, with
  one-sided differences at its ends. A frame without a pose is NaN in the derivatives, its
  neighbors are not. A run of a single row has no derivative.
- **Rotational derivatives** are computed from sign-continuous quaternions, so a `q` to `-q`
  flip no longer produces a spike. They are rates of the quaternion components (dq/dt in 1/s)
  and not angular velocities in rad/s. The documentation and plot labels now say so.
- **`split_hdf5_by_sub_experiments()`** selects the rows of exports with `source_frame` through
  it, so the intervals are source frame numbers also for connected intervals, and `frame_offset`
  applies only to older files. It copies the per-row datasets, keeps the rotation format and the
  derivative order of each group, and computes the derivatives like the main export (quaternion
  rates per second on the same time axis, with unit attributes). It uses the sample rate of each
  group and accepts a parent group such as `"jts"` in `group_names`. Version 1.1.1 always wrote
  quaternions and second-order derivatives, the rotational ones as rates of rotation vectors.
- **HDF5 readers** (`inspect_hdf5()`, `load_hdf5_transformations()`,
  `visualize_hdf5_trajectory()`, `compare_hdf5_trajectories()`, the split, the Plotly viewer and
  the precision analysis) read only trajectory groups and accept a parent group such as `"jts"`.
- **Plotly viewer.** Frames without a pose are gaps in the plotted traces and get no frame
  glyph. The 2D time axis comes from `t_master_us` or `source_frame`.
- **Precision analysis with tracking gaps.** The low-pass filter, the residuals, the metrics and
  the Welch spectra use each run of frames with a pose. Runs too short for the filter are left
  out with a warning, and data without any run long enough raises a `ValueError` that says so.
- **Camera source.** If the `/optical` pose datasets and `t_master_us` (or the bodies and
  `timestamps/t_master_us` of a standalone file) differ in length, a warning lists them and
  every body keeps the rows that all of them have. Without trigger
  times and ids, the trigger period is fitted to the row times by least squares, also when a
  nominal rate is given. Single rows that arrive early or late, frequent two-period steps, stamps
  rounded to whole microseconds and a nominal rate slightly off the real one no longer move rows
  to the wrong frame. Rows more than a quarter period off the grid are named in a warning.
- **Command line.** `visualization.show_plots` and `visualization.use_tex_font` are read (see
  Upgrade Notes). `--plot` and `--latex` set them. Without a LaTeX installation, a warning is
  logged and the default fonts are used.
- **Messages for missing optional packages** name the extra that installs them,
  `jaw-tracking-system[viz]` for plotly and kaleido, `jaw-tracking-system[streaming]` for
  qtm-rt.
- **HDF5 attributes.** The dataset `valid` has a `note` attribute like `source_frame` and
  `t_master_us`.
- **scikit-learn** is imported only for the PCA of the landmark calibration, so loading data and
  the HDF5 tools work without it. It remains a dependency.
- **Calibration prompts** of the interactive calibration name the teeth to touch, in the
  corrected landmark order (see Upgrade Notes).
- **Packaging.** Lower bounds for the dependencies (NumPy 2.2, SciPy 1.14, h5py 3.12.1, pandas
  2.2.2, scikit-learn 1.5, matplotlib 3.9, also in `requirements.txt`), classifiers for Python
  3.10 to 3.13, the SPDX license expression `CC-BY-NC-SA-4.0` instead of a license classifier,
  `download_url` of the release tag, a Changelog link, and an sdist with the changelog, citation
  file, docs, examples and scripts. The README links, also those within the README, point to
  the release tag on GitHub, so they work on PyPI.
- **Release workflow.** The publishing workflow runs only for `v*` tags with a read-only token
  (only the publish job may request an id token), checks that the tag matches the version in
  `setup.py`, checks the package metadata with `twine check --strict` and runs the tests against
  the built wheel before publishing. A second workflow (`tests.yml`) builds and tests the wheel
  on every branch push and pull request, on Python 3.10 to 3.13 and with the lowest supported
  versions, and publishes nothing.

### Fixed
- The Qualisys loader failed with NumPy 2.4 and later, which rejects `int()` of the `(1, 1)`
  arrays `loadmat` returns for `StartFrame`, `Frames` and `FrameRate`.
- The command line interface failed on the template configuration because the calibration
  looped over the settings `mode` and `online_config` as if they were jaws.
- `split_hdf5_by_sub_experiments()` stored the quaternions scalar-last, while every reader of JTS
  expects scalar-first. Split files are now scalar-first.
- `load_hdf5_transformations()`, `compare_hdf5_trajectories()`, `visualize_hdf5_trajectory()`,
  `plot_trajectories()` and the precision analysis read and plot files with NaN rows (the
  precision analysis per run of frames with a pose, see Changed). The Plotly viewer keeps them
  NaN instead of replacing them with identity rotations.
- `compare_hdf5_trajectories()` labels the derivatives with their `unit` attribute. For files
  of 1.1.1, which have none, `load_hdf5_transformations()` infers the unit in
  `derivative_units`. Exports of 1.1.1 hold `mm/frame` and `1/frame`, split files of 1.1.1 hold
  the stored unit per second and rotation vector rates in `rad/s`.
- `compare_hdf5_trajectories()` plotted the quaternion rates dq_w/dt, dq_x/dt and dq_y/dt in
  panels labelled X, Y and Z and left out dq_z/dt (also in 1.1.1). The rotational derivatives
  now get one panel per stored component, labelled dq_w/dt to dq_z/dt for quaternions and
  dR_11/dt to dR_33/dt for rotation matrices.
- `TransformationFilter` and the low-pass filter of the precision analysis smoothed the rotation
  vectors of `as_rotvec`, which flip to the opposite direction when the rotation angle passes 180
  degrees (also in 1.1.1). Near such a passage the smoothed rotations could be off by more than
  100 degrees, also in the smoothed export and the CSV, and the precision analysis reported rotation
  errors of that size. Both filters now unwrap the rotation vectors first
  (`continuous_rotation_vectors()`). Rotations whose angle stays below 180 degrees give the same
  result as before. The angle of `T_model_origin_mand_landmark_t` depends on how the landmark
  frame lies in the model frame, so real data can reach 180 degrees.
- `TransformationFilter` raised for a trajectory without gaps that was shorter than the window.
  It now smooths it like a short run between gaps.
- `split_hdf5_by_sub_experiments()` failed for an export with `sample_rate` 0 (a camera source
  without frame rate) and for a group without a `sample_rate` attribute. The group attribute
  `duration` of a split file is then the time span of `t_master_us`, or NaN without it.
- Derivatives exported without a valid sample rate and without `t_master_us` are per frame, and
  their unit attribute now says so (for example `m/frame` instead of `m/s`).
- `split_hdf5_by_sub_experiments()` logged that it applied `frame_offset` also to files with
  `source_frame`, which ignore it. It now logs whether the offset is used.
- `split_hdf5_by_sub_experiments()` wrote a file without trajectories for a sub-experiment that
  matched no frame and logged it as created. It now writes no file and warns.
- `check_frame_dataset_name()` rejects names with `/` (nested groups that the readers and the
  split lose) and empty names.
- `derivative_time_axis()` logs when it cannot use a given `t_master_us` or `source_frame` and
  falls back to the next time basis.
- `export_for_latex()` failed for EPS with Kaleido 1.x.
- The template sub-experiment `complex_motion` lay outside the experiment interval, so the split
  found no frames for it. It now lies inside.
- The commented example in `config/README.md` nested `relative_motion`, `coordinate_transform`,
  `smoothing` and `visualization` one level too deep. Copied without its comments, it failed
  with `KeyError: 'relative_motion'`.
- The split examples in the docstring and in `docs/HDF5_ANALYSIS.md` referred to a config file
  that is not part of the package. They use `config/config.json`.
- A calibration, experiment or sub-experiment interval outside the recording failed with an
  unrelated NumPy error. A `ValueError` now names the interval and the number of frames of the
  recording. An interval that ends after the last frame is used up to the last frame, with a
  warning.
- With `show_plots: false`, every run kept its three final trajectory figures open, so a batch
  of runs in one process collected open figures. They are now closed once `output.save_plots`
  has written them, and right away without `save_plots`.
- `plot_trajectories()` failed without `axes_label_fontsize` (a configuration without
  `plot_style`).
- `derivative_time_axis()` warns when the sample rate is missing or zero, and the export writes
  no `t_master_us` that is NaN in every row.
- `scripts/bump_version.py` wrote a stale version into `jts/__init__.py`. It now edits the file in
  place, also covers the new modules and tests and updates the release tag in the README links.
- `CITATION.cff` validates against CFF 1.2.0 (no `status` in the preferred citation, no
  trailing space in a given name) and ends with a newline.
- Landmark table in the README and the configuration guide (see Upgrade Notes).
- License fields of the test modules (CC BY-NC-SA 4.0 like the package), license fields of the
  FreeCAD project, and metadata of the README images removed.

### Contributors
- **David Stebich** wrote the first version of the ArUco camera data source
  (`jts/aruco_camera.py`), including reading the multimodal JTS-MM `session.h5`, and its first
  tests (`tests/test_aruco_camera.py`). He also wrote the append of the JTS output into a
  `session.h5` (`output.hdf5_append_group` in `jts/core.py`, the `mode` and `parent_group`
  arguments of `store_transformations()` in `jts/helper.py`) with its tests in
  `tests/test_core.py` and `tests/test_helper.py`, the NaN-safe relative transforms and
  calibration averages (`jts/qualisys.py`), and the static figure export without Chrome
  (`jts/plotly_visualization.py`).

---

## [1.1.1] - 2026-02-04

### Added

#### Development Tools
- **Version bump script** (`scripts/bump_version.py`): CLI tool to update version, copyright year, and date across all project files
  - Supports `--dry-run` for previewing changes
  - Auto-detects current version with `--show-current`
  - Updates 18 files: Python modules, setup.py, CITATION.cff
- **Package-level version** in `jts/__init__.py`: Access version via `import jts; jts.__version__`

#### Documentation
- **Comprehensive Setup and Usage documentation** in README.md:
  - Hardware assembly instructions with 3D printing recommendations (biocompatible materials)
  - Experimental setup guide for motion capture configuration
  - Calibration procedure with 6 anatomical landmark positions
  - Step-by-step workflow from recording to analysis
  - Hardware components table with STL file links and material specifications
  - Digitizing pointer assembly details (2BA thread + dart point)

#### HDF5 Analysis Enhancements
- **`split_hdf5_by_sub_experiments()`** in `jts/helper.py`: Split HDF5 files by frame intervals
  - Auto-detects frame_offset from config file's `frame_interval[0]`
  - Handles renumbered HDF5 frames vs original frame numbers
  - Supports single intervals and concatenated multiple intervals
  - Recalculates derivatives for concatenated segments
  - Config file and manual sub-experiment definition support
- **Derivative plotting** in `compare_hdf5_trajectories()`:
  - New components: `translational_velocity`, `translational_acceleration`
  - New components: `angular_velocity`, `angular_acceleration`
  - Proper unit handling (m/s, m/s², rad/s, rad/s²)
  - Convenient aliases for easier access to derivative data
- **HDF5 metadata improvements**:
  - Separate `config` attribute at file and group level for better reproducibility
  - File-level attributes: `creation_date`, `jts_version`, `config` (as JSON)
  - Group-level attributes: `config` (per trajectory, as JSON)
  - Easy programmatic config access: `json.loads(group.attrs['config'])`
  - Config automatically preserved when splitting files
  - Backward compatible (returns None if config missing)
- **Enhanced example script** (`examples/split_hdf5_example.py`): Demonstrates file splitting functionality
- **Updated documentation**:
  - `docs/HDF5_ANALYSIS.md`: Detailed API reference for split functionality and derivatives
  - `docs/HDF5_QUICKSTART.md`: Practical usage scenarios
  - `examples/hdf5_analysis_example.py`: Improved output formatting and derivative plots

### Changed
- Updated copyright year to 2026 across all Python modules
- Updated CITATION.cff with published IEEE Sensors 2025 DOI
- Improved README.md Hardware section with comprehensive component specifications

### Fixed
- Frame offset handling in HDF5 file splitting for accurate sub-experiment extraction

### Technical Details
- Added 10 new comprehensive tests for splitting and config storage (37 total tests, all passing)
- Enhanced HDF5 file structure with two-level metadata system

---

## [1.1.0] - 2025-10-16

### Added

#### New HDF5 Analysis Functions (`jts/helper.py`)
- **`inspect_hdf5()`**: Comprehensive HDF5 file inspection without loading all data
  - Returns detailed structure information (metadata, sample rates, units, datasets, derivatives)
  - Supports verbose and non-verbose modes
  - Memory-efficient inspection of large files

- **`load_hdf5_transformations()`**: Flexible HDF5 data loading
  - Load all groups or specific group by name
  - Automatic quaternion ↔ rotation matrix conversion
  - Returns 4x4 transformation matrices, translations, rotations, and metadata
  - Support for loading derivative data

- **`visualize_hdf5_trajectory()`**: Interactive 3D trajectory visualization
  - 3D plots with start/end markers
  - Optional coordinate frames (RGB arrows) along trajectory
  - Customizable frame step and scale
  - Save to PNG/PDF/SVG formats

- **`compare_hdf5_trajectories()`**: Multi-trajectory comparison
  - Compare raw vs smoothed trajectories
  - Support for translations, Euler angles, and rotation vectors
  - Time-aligned plots for X/Y/Z components
  - Side-by-side comparison with automatic color coding

#### Documentation
- **`docs/HDF5_ANALYSIS.md`**: Complete API reference with examples
  - Detailed function documentation
  - Usage examples for each function
  - Complete workflow examples
  - HDF5 file structure documentation
  - Tips and best practices

- **`docs/HDF5_QUICKSTART.md`**: Quick reference guide for common tasks

#### Examples
- **`examples/hdf5_analysis_example.py`**: Command-line HDF5 analysis tool
  - Demonstrates all 4 new HDF5 functions
  - Complete workflow from inspection to visualization
  - Usage: `python examples/hdf5_analysis_example.py <hdf5_file>`

#### Testing
- Added 9 comprehensive tests for new HDF5 functionality
  - `test_inspect_hdf5()`: File structure inspection
  - `test_load_hdf5_transformations_as_matrices()`: Matrix conversion
  - `test_load_hdf5_transformations_as_quaternions()`: Quaternion loading
  - `test_load_hdf5_transformations_specific_group()`: Selective loading
  - `test_load_hdf5_transformations_with_derivatives()`: Derivative handling
  - `test_visualize_hdf5_trajectory()`: 3D visualization
  - `test_compare_hdf5_trajectories_translations()`: Translation comparison
  - `test_compare_hdf5_trajectories_rotations_euler()`: Rotation comparison
  - `test_compare_hdf5_trajectories_rotations_rotvec()`: Rotation vector comparison
- Test coverage increased from 28 to 37 tests (+32%)
- All tests passing with 100% success rate

### Fixed

#### LaTeX Rendering
- **core.py**: Fixed LaTeX dependency handling
  - LaTeX now only enabled with explicit `--latex` command-line flag
  - Config file `use_tex_font` setting no longer automatically enables LaTeX
  - Prevents LaTeX errors when LaTeX is not properly installed
  - Better user control over rendering options

### Improved
- Enhanced README.md with examples section and HDF5 workflow
- Better documentation organization with dedicated HDF5 guides
- Improved user experience with optional LaTeX rendering

### Technical Details
- New functions: 4 (all with comprehensive tests)
- New tests: 9 (100% passing)
- New documentation files: 2
- Lines of code added: ~700 (functions + tests + docs)
- Test execution time: ~1.67 seconds for full suite

## [1.0.4] - 2025-10-16

### Fixed

#### Core Package (`jts/`)
- **core.py**: Fixed 15 critical type checking issues
  - Added proper `Callable` import from typing
  - Fixed type annotations for callable parameters
  - Added runtime checks for streaming-specific attributes (`load_data`, `plot_utils`, `rigid_bodies`, `frame_rate`)
  - Fixed `FrameInterval` vs `window_size` parameter compatibility between streaming and offline modes
  - Added None checks for optional motion data attributes

- **qualisys_streaming.py**: Fixed 8 critical issues
  - Added None checks before tuple unpacking from `packet.get_3d_markers()` and `packet.get_6d()`
  - Fixed event loop None checks with proper error handling
  - Fixed connection None checks before streaming operations
  - Updated `Queue.get()` API usage with proper await syntax

- **streaming.py**: Fixed 1 critical issue
  - Added None check for `stability_buffer.maxlen` before comparison to prevent potential errors

- **calibration_controllers.py**: Fixed 5 issues
  - Removed unused imports (`timedelta`, `deque`)
  - Added None checks for timestamps before operations
  - Fixed return type annotation to `Dict[str, Any]`

- **helper.py**: Fixed 13 issues
  - Fixed matplotlib type annotations (`plt.Figure` → `Figure`, `plt.Axes` → `Axes`)
  - Added `# type: ignore` for 3D axes methods not recognized by type checker
  - Fixed colormap access with proper type handling

- **precision_analysis.py**: Fixed 18 issues
  - Fixed f-string formatting issues
  - Added `# type: ignore` for h5py and scipy type checker limitations
  - Added proper type coercion for numpy types

- **plotly_visualization.py**: Fixed 23 issues
  - Removed 5 unused imports (`Tuple`, `Any`, `json`, `logging`, `pio`)
  - Fixed 2 unused variables in CLI functions (`figures`, `fig_anim`)
  - Added `# type: ignore` for 13 h5py type checker limitations
  - Fixed `kaleido` import warning with proper annotation
  - Fixed `base_name` potentially unbound issue
  - Added assertion for `trajectory_name` type safety
  - Fixed Plotly frames attribute access

- **qualisys.py**: Fixed 22 issues
  - Removed 1 unused variable (`num_bodies`)
  - Added `# type: ignore` for 13 scipy.io/h5py type checker limitations
  - Added `# type: ignore` for 8 positions/rotations subscript operations

#### Test Suite (`tests/`)
- **test_core.py**: Fixed 2 type assignment issues
  - Added `# type: ignore` for test mock assignments where `DummyMotionData` is used

- **test_helper.py**: Fixed 8 issues
  - Added `# type: ignore` for h5py type checker limitations in test assertions

- **test_qualisys.py**: Fixed 2 issues
  - Added `# type: ignore` for `.shape` attribute access on test data

### Improved
- Enhanced code quality with consistent type annotations across the entire package
- Improved error handling with proper None checks and runtime validations
- Better separation of streaming vs offline API requirements
- All type checker errors resolved (80+ issues fixed)
- All 28 unit tests passing successfully

### Technical Details
- Total issues resolved: ~80+ across 12 files
- Type checker: Pylance/Pyright
- Test coverage: 28/28 tests passing (100%)
- Python compatibility: 3.13+

## [1.0.3] - 2025-06-03

### Added
- Initial public release
- Core jaw motion analysis framework
- Qualisys motion capture integration (offline and streaming)
- Calibration and registration tools
- Precision analysis utilities
- Interactive 3D visualization with Plotly
- Comprehensive test suite

### Features
- Modular architecture for motion capture data processing
- Support for offline (.mat files) and real-time streaming (QTM RT protocol, not yet tested)
- Automatic calibration point detection and validation (not yet tested)
- Rigid body transformation analysis
- Low-pass filtering and frequency analysis
- HDF5 export with metadata preservation
- Interactive and static visualization options
- LaTeX-ready figure export

---

## Version History

- **Unreleased**: (empty)
- **1.2.0** (2026-12-01): ArUco camera data source for JTS-MM files, inclusive frame intervals, NaN-safe processing and export, per-row time and validity, derivatives per second
- **1.1.1** (2026-02-04): HDF5 splitting & derivatives, metadata improvements, version management tooling, comprehensive setup documentation
- **1.1.0** (2025-10-16): New HDF5 analysis features, LaTeX rendering fixes, comprehensive testing
- **1.0.4** (2025-10-16): Major code quality improvements, type safety enhancements, all type errors resolved
- **1.0.3** (2025-06-03): Initial public release

[Unreleased]: https://github.com/paulotto/jaw_tracking_system/compare/v1.2.0...HEAD
[1.2.0]: https://github.com/paulotto/jaw_tracking_system/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/paulotto/jaw_tracking_system/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/paulotto/jaw_tracking_system/compare/v1.0.4...v1.1.0
[1.0.4]: https://github.com/paulotto/jaw_tracking_system/compare/v1.0.3...v1.0.4
[1.0.3]: https://github.com/paulotto/jaw_tracking_system/releases/tag/v1.0.3
