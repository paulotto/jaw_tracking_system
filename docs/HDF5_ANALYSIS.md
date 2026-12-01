# HDF5 File Analysis Functions

This document describes the comprehensive HDF5 inspection, loading, and visualization functions available in `jts.helper`.

## Overview

The jaw tracking system saves trajectory data in HDF5 format for efficient storage and analysis. The following functions allow you to work with these files programmatically:

1. **`inspect_hdf5()`** - Inspect file structure and metadata
2. **`load_hdf5_transformations()`** - Load transformation data into memory
3. **`visualize_hdf5_trajectory()`** - Create 3D trajectory visualizations
4. **`compare_hdf5_trajectories()`** - Compare multiple trajectories (raw vs smoothed)
5. **`split_hdf5_by_sub_experiments()`** - Split files by frame intervals (sub-experiments)

All of them read a plain export (`jaw_motion.h5`) and a multimodal JTS-MM `session.h5` written
with `output.hdf5_append_group`. They work on the trajectory groups of the file, the groups
with `translations` and `rotations` datasets, and skip everything else. In a `session.h5` the
groups are named by their path, for example `jts/T_model_origin_mand_landmark_t`. A
`group_name` may also name the parent group (`"jts"`).

## Functions

### `inspect_hdf5()`

Inspect an HDF5 file and return comprehensive information about its contents.

**Signature:**
```python
def inspect_hdf5(filename: Union[str, Path], 
                 verbose: bool = True) -> Dict[str, Dict[str, any]]
```

**Parameters:**
- `filename`: Path to HDF5 file
- `verbose`: If True, print detailed information to console

**Returns:**
Dictionary with structure information for each trajectory group, keyed by its path in the file

**Example:**
```python
import jts.helper as hlp

# Inspect file and print summary
info = hlp.inspect_hdf5('jaw_motion.h5')

# Access specific information
num_frames = info['T_model_origin_mand_landmark_t']['num_frames']
sample_rate = info['T_model_origin_mand_landmark_t']['sample_rate']
print(f"Loaded {num_frames} frames at {sample_rate} Hz")
```

**Output structure:**
```python
{
    'group_name': {
        'metadata': str,           # Configuration and processing info
        'sample_rate': float,      # Sample rate in Hz
        'unit': str,               # Unit of translations (e.g., 'mm')
        'num_frames': int,         # Number of frames
        'rotation_format': str,    # 'quaternion' or 'matrix'
        'derivative_order': int,   # Maximum derivative order stored
        'datasets': {              # Information about each dataset
            'translations': {'shape': tuple, 'dtype': str, 'size_mb': float},
            'rotations': {'shape': tuple, 'dtype': str, 'size_mb': float},
            ...
        }
    }
}
```

---

### `load_hdf5_transformations()`

Load transformation data from HDF5 file into memory.

**Signature:**
```python
def load_hdf5_transformations(filename: Union[str, Path],
                              group_name: Optional[str] = None,
                              as_matrices: bool = True) -> Dict[str, any]
```

**Parameters:**
- `filename`: Path to HDF5 file
- `group_name`: Trajectory group to load, or a parent group such as `"jts"` (None = all trajectory groups)
- `as_matrices`: If True, convert quaternions to rotation matrices and construct 4x4 transformation matrices

**Returns:**
Dictionary containing transformation data for each group:
```python
{
    'group_name': {
        'transformations': np.ndarray,  # Shape (N, 4, 4) - Homogeneous transformation matrices
        'translations': np.ndarray,     # Shape (N, 3) - Translation vectors
        'rotations': np.ndarray,        # Shape (N, 3, 3) or (N, 4) - Rotation matrices or quaternions
        'sample_rate': float,           # Sample rate in Hz
        'unit': str,                    # Unit of translations
        'metadata': str,                # Metadata string
        'derivatives': dict,            # Derivatives if stored, else empty
        'derivative_units': dict,       # Unit attribute per derivative key, e.g. 'm/s'
        'frame_data': dict              # Per-row datasets, each (N,), see below
    }
}
```

`frame_data` holds the per-row datasets of the group. Exports of JTS 1.2.0 and later contain
`source_frame` (frame index in the data source, `-1` for synthetic transition rows), `valid`
(`True` for rows with a measured pose) and, for the camera source, `t_master_us` (acquisition
time in microseconds, NaN for synthetic rows). Extra datasets of
`JawMotionAnalysis.frame_datasets` appear there as well. Older files give an empty dict.

`derivative_units` maps every key of `derivatives` to its unit, taken from the `unit` attribute
of the dataset (for example `m/s` and `1/s`). Files written before JTS 1.2.0 have no unit
attributes, so the readers infer the unit. Exports of JTS 1.1.1 hold millimeters per frame
(`mm/frame`, also when the translations are in meters) and quaternion rates per frame
(`1/frame`). Split files of JTS 1.1.1 hold the stored translation unit per second (for example
`m/s`) and rates of rotation vectors in `rad/s`, with shape (N, 3) instead of (N, 4).
`compare_hdf5_trajectories()` labels the plots with these units.

Split files of JTS 1.1.1 stored the quaternions scalar-last. The readers recognize them (file
attribute `split_from` without the group attribute `interval_basis`), reorder the quaternions
to scalar-first and log a warning. Split the export again with JTS 1.2.0 or later to update
them.

```python
data = hlp.load_hdf5_transformations('jaw_motion.h5')
rows = data['T_model_origin_mand_landmark_t']['frame_data']
measured = rows['valid']              # bool (N,)
frames = rows['source_frame']         # int (N,), -1 = transition row
t_us = rows.get('t_master_us')        # float (N,) or None for Qualisys exports
```

**Example:**
```python
import jts.helper as hlp
import numpy as np

# Load all transformation groups
data = hlp.load_hdf5_transformations('jaw_motion.h5')

# Access specific group
raw_data = data['T_model_origin_mand_landmark_t']
transforms = raw_data['transformations']  # (N, 4, 4) matrices
translations = raw_data['translations']   # (N, 3) vectors
rotations = raw_data['rotations']         # (N, 3, 3) matrices

# Extract position at frame 100 (NaN if the frame has no pose)
position_100 = transforms[100, :3, 3]
print(f"Position at frame 100: {position_100} {raw_data['unit']}")

# Frames without a pose are NaN rows, so use the nan* reductions.
# Access translational derivatives
if 'translational_velocity' in raw_data['derivatives']:
    trans_vel = raw_data['derivatives']['translational_velocity']
    vel_magnitude = np.linalg.norm(trans_vel, axis=1)
    print(f"Max translational velocity: {np.nanmax(vel_magnitude):.3f} {raw_data['unit']}/s")

if 'translational_acceleration' in raw_data['derivatives']:
    trans_acc = raw_data['derivatives']['translational_acceleration']
    acc_magnitude = np.linalg.norm(trans_acc, axis=1)
    print(f"Max translational acceleration: {np.nanmax(acc_magnitude):.3f} {raw_data['unit']}/s²")

# Rotational derivatives are the quaternion rates dq/dt (1/s) and d²q/dt² (1/s²),
# not rad/s. The body angular velocity is ω = 2·conj(q)·dq/dt.
if 'angular_velocity' in raw_data['derivatives']:
    ang_vel = raw_data['derivatives']['angular_velocity']
    ang_vel_mag = np.linalg.norm(ang_vel, axis=1)
    print(f"Max angular velocity: {np.nanmax(ang_vel_mag):.3f} 1/s (|dq/dt|)")

if 'angular_acceleration' in raw_data['derivatives']:
    ang_acc = raw_data['derivatives']['angular_acceleration']
    ang_acc_mag = np.linalg.norm(ang_acc, axis=1)
    print(f"Max angular acceleration: {np.nanmax(ang_acc_mag):.3f} 1/s² (|d²q/dt²|)")

# Load only quaternions (don't convert to matrices)
data_quat = hlp.load_hdf5_transformations('jaw_motion.h5', as_matrices=False)
quaternions = data_quat['T_model_origin_mand_landmark_t']['rotations']  # (N, 4)
```

---

### `visualize_hdf5_trajectory()`

Visualize a 3D trajectory from an HDF5 file with optional coordinate frames.

**Signature:**
```python
def visualize_hdf5_trajectory(
    filename: Union[str, Path],
    group_name: Optional[str] = None,
    frame_step: int = 100,
    show_frames: bool = True,
    frame_scale: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None
) -> Tuple[Figure, Axes]
```

**Parameters:**
- `filename`: Path to HDF5 file
- `group_name`: Trajectory group to visualize, or a parent group such as `"jts"` (if `None` or a parent, uses its first trajectory group)
- `frame_step`: Show coordinate frame every N frames (default: 100)
- `show_frames`: Whether to show coordinate frames along trajectory (default: `True`)
- `frame_scale`: Scale factor for coordinate frame arrows. If `None` (default), automatically calculated as 3% of trajectory range for optimal visualization
- `save_path`: Optional path to save the figure
- `title`: Plot title (auto-generated if `None`)

**Returns:**
- `(fig, ax)`: Matplotlib Figure and Axes objects

**Example:**
```python
import jts.helper as hlp
import matplotlib.pyplot as plt

# Create 3D visualization with auto-scaled coordinate frames
fig, ax = hlp.visualize_hdf5_trajectory(
    'jaw_motion.h5',
    group_name='T_model_origin_mand_landmark_t',
    frame_step=200,       # Show coordinate frame every 200 frames
    show_frames=True,
    frame_scale=None,     # Auto-calculate optimal scale (recommended)
    save_path='trajectory_3d.png'
)

plt.show()
```

**Features:**
- Trajectory path plotted as a 3D line
- Start point (green circle) and end point (red square) markers at the first and last frame with a pose
- Optional coordinate frames showing orientation at regular intervals (none at frames without a pose)
- RGB arrows representing X, Y, Z axes of the coordinate frame
- Equal aspect ratio for accurate spatial representation
- Automatic scaling based on trajectory extent (when `frame_scale=None`)

---

### `compare_hdf5_trajectories()`

Compare multiple trajectories from the same HDF5 file (e.g., raw vs smoothed).

**Signature:**
```python
def compare_hdf5_trajectories(filename: Union[str, Path],
                              group_names: Optional[List[str]] = None,
                              component: str = 'translations',
                              save_path: Optional[Union[str, Path]] = None) -> Tuple[Figure, Axes]
```

**Parameters:**
- `filename`: Path to HDF5 file
- `group_names`: List of trajectory groups to compare, as paths in the file (None = all trajectory groups)
- `component`: What to plot:
  - `'translations'` - X, Y, Z translations over time
  - `'rotations_euler'` - Roll, Pitch, Yaw (Euler angles) over time
  - `'rotations_rotvec'` - Rotation vector components over time
  - `'translational_velocity'` - Linear velocity (1st derivative)
  - `'translational_acceleration'` - Linear acceleration (2nd derivative)
  - `'angular_velocity'` - 1st rotational derivative, the rates of the stored rotation
    components (dq/dt in 1/s for quaternions)
  - `'angular_acceleration'` - 2nd rotational derivative (d²q/dt² in 1/s² for quaternions)
- `save_path`: Optional path to save the figure

**Returns:**
Matplotlib Figure and an array of Axes with one subplot per component. Positions, rotations and
translational derivatives have three. The rotational derivatives have four for quaternion
exports (dq_w/dt to dq_z/dt), nine for matrix exports (the elements of dR/dt in a 3 x 3 grid)
and three for split files of JTS 1.1.1 (rates of the rotation vector). The labels carry the
unit of each derivative.

**Example:**
```python
import jts.helper as hlp
import matplotlib.pyplot as plt

# Compare raw and smoothed trajectories - translations
fig1, axes1 = hlp.compare_hdf5_trajectories(
    'jaw_motion.h5',
    group_names=[
        'T_model_origin_mand_landmark_t',        # Raw trajectory
        'T_model_origin_mand_landmark_t_smooth'  # Smoothed trajectory
    ],
    component='translations',
    save_path='comparison_translations.png'
)

# Compare rotations (Euler angles)
fig2, axes2 = hlp.compare_hdf5_trajectories(
    'jaw_motion.h5',
    component='rotations_euler',
    save_path='comparison_rotations.png'
)

# Compare translational velocities
fig3, axes3 = hlp.compare_hdf5_trajectories(
    'jaw_motion.h5',
    component='translational_velocity',
    save_path='comparison_velocity.png'
)

# Compare angular velocities
fig4, axes4 = hlp.compare_hdf5_trajectories(
    'jaw_motion.h5',
    component='angular_velocity',
    save_path='comparison_angular_velocity.png'
)

plt.show()
```

**Features:**
- Side-by-side comparison of multiple trajectory groups
- Time-aligned plots for easy comparison
- Separate subplots for X/Y/Z components
- Automatic color coding for different trajectories
- Grid for easy reading
- Time axis in seconds from `t_master_us`, else from `source_frame` and the sample rate, else from the row index (see tip 6)

---

## Complete Workflow Example

Here's a complete example showing a typical analysis workflow:

```python
import jts.helper as hlp
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Define file path
hdf5_file = Path('output/jaw_motion.h5')

# Step 1: Inspect the file
print("=" * 80)
print("STEP 1: Inspecting HDF5 file")
print("=" * 80)
info = hlp.inspect_hdf5(hdf5_file, verbose=True)

# Step 2: Load the data
print("\n" + "=" * 80)
print("STEP 2: Loading transformation data")
print("=" * 80)
data = hlp.load_hdf5_transformations(hdf5_file)

for group_name, group_data in data.items():
    print(f"\nGroup: {group_name}")
    print(f"  Frames: {len(group_data['transformations'])}")
    print(f"  Frames with a pose: {int(np.isfinite(group_data['translations']).all(axis=1).sum())}")

# Step 3: Visualize in 3D
print("\n" + "=" * 80)
print("STEP 3: Creating 3D visualization")
print("=" * 80)
fig1, ax1 = hlp.visualize_hdf5_trajectory(
    hdf5_file,
    frame_step=100,
    save_path='trajectory_3d.png'
)

# Step 4: Compare trajectories (if multiple groups exist)
if len(data) > 1:
    print("\n" + "=" * 80)
    print("STEP 4: Comparing trajectories")
    print("=" * 80)
    
    fig2, axes2 = hlp.compare_hdf5_trajectories(
        hdf5_file,
        component='translations',
        save_path='comparison_translations.png'
    )
    
    fig3, axes3 = hlp.compare_hdf5_trajectories(
        hdf5_file,
        component='rotations_euler',
        save_path='comparison_rotations.png'
    )

# Display all plots
plt.show()
```

---

## HDF5 File Structure

The jaw tracking system stores data in the following HDF5 structure:

```
jaw_motion.h5
├── T_model_origin_mand_landmark_t/          # Raw trajectory
│   ├── translations (N, 3)                  # Translation vectors in the output unit
│   ├── rotations (N, 4) or (N, 3, 3)        # Quaternions (one sign along the file) or matrices
│   ├── source_frame (N,)                    # Frame index in the data source, -1 = synthetic
│   ├── valid (N,)                           # True where a measured pose exists
│   ├── t_master_us (N,)                     # Acquisition time in µs (camera source only)
│   ├── translational_derivative_order_1     # Velocity (if requested)
│   ├── translational_derivative_order_2     # Acceleration (if requested)
│   ├── rotational_derivative_order_1        # Rate of the rotation components (if requested)
│   └── rotational_derivative_order_2        # Second rate (if requested)
│
└── T_model_origin_mand_landmark_t_smooth/   # Smoothed trajectory (if enabled)
    ├── translations (N, 3)
    ├── rotations (N, 4) or (N, 3, 3)
    ├── source_frame, valid, t_master_us     # Same rows as the raw trajectory
    ├── ... (derivatives if requested)
```

With `output.hdf5_append_group` set, the same groups are written below that group of
`data_source.filename` (for example `/jts/T_model_origin_mand_landmark_t/` of a JTS-MM
`session.h5`). The functions above find them there, and `load_hdf5_transformations()` returns
them under the key `jts/T_model_origin_mand_landmark_t`. A later run replaces the whole group
that JTS wrote before, so no group of an earlier run (for example a smoothed trajectory that is
no longer computed) is left behind. The other groups of the session stay untouched. JTS sets
the root attributes `jts_analysis_date` and `jts_version` of the session.

The stored configuration (`config` attributes, `metadata`) keeps only the last component of an
absolute `data_source.filename` or `output.directory`, so a shared file does not reveal local
directories.

**Group Attributes:**
- `metadata`: JSON string with configuration and processing parameters
- `sample_rate`: Sample rate in Hz (e.g., 200.0)
- `unit`: Unit of translations (e.g., 'mm', 'm')
- `derivative_time_basis`: time axis of the derivatives. `"t_master_us"` for the per-row
  acquisition time (camera source), `"source_frame"` for `source_frame / sample_rate` (Qualisys
  and every export with source frames), `"sample_rate"` for `row / sample_rate` (no per-row
  datasets). Transition rows are placed between their measured neighbors.

**Dataset Information:**
- `translations`: (N, 3) array of translation vectors, multiplied by `output.scale_factor`
- `rotations`: (N, 4) quaternions [w, x, y, z] or (N, 3, 3) rotation matrices. The sign of
  each quaternion follows the previous one, so the components have no jumps at q to -q flips.
- `source_frame`: (N,) frame index of each row in the data source. Rows of an interval
  transition, which are interpolated and not measured, have `-1`.
- `valid`: (N,) `True` where the row is a measured pose. Transition rows and frames without
  tracking are `False`.
- `t_master_us`: (N,) acquisition time of the source frame in microseconds, NaN for transition
  rows. Only written for data sources with per-frame timestamps (the ArUco camera source, see
  [ARUCO_CAMERA.md](ARUCO_CAMERA.md)).
- `translational_derivative_order_k`: (N, 3) kth time derivative of the stored translations in
  the stored unit per second (attribute `unit`, e.g. `m/s` and `m/s^2`)
- `rotational_derivative_order_k`: (N, 4) or (N, 3, 3) kth time derivative of the stored
  rotation components per second (attribute `unit`, `1/s` and `1/s^2`). For quaternions this
  is dq/dt and not an angular velocity in rad/s. The body angular velocity is
  ω = 2·conj(q)·dq/dt.

Frames without a pose (lost tracking) are stored as NaN rows. `load_hdf5_transformations()`
returns NaN matrices for them, and the plots show a gap there. The derivatives are computed
over each run of rows with a pose, with one-sided differences at its ends. A frame without a
pose is therefore NaN in the derivatives as well, but its neighbors are not. A run of a single
row has no derivative (NaN).

---

## Command-Line Usage

A complete example script is provided in `examples/hdf5_analysis_example.py`:

```bash
# Basic usage
python examples/hdf5_analysis_example.py output/jaw_motion.h5

# The script will:
# 1. Inspect the file structure
# 2. Load all transformation data
# 3. Create 3D trajectory visualization
# 4. Compare raw vs smoothed trajectories (if available)
# 5. Display all plots
```

---

## Tips and Best Practices

1. **Memory Management**: Large HDF5 files can consume significant memory. Use the `group_name` parameter to load only specific groups if needed.

2. **Quaternion vs Matrix**: Set `as_matrices=False` if you need quaternions for specific calculations. Matrices are more convenient for most visualization tasks.

3. **Frame Step for Coordinate Frames**: When visualizing trajectories with coordinate frames:
   - **Small datasets (<100 frames)**: Use `frame_step=5-10`
   - **Medium datasets (100-1000 frames)**: Use `frame_step=50-100`
   - **Large datasets (>1000 frames)**: Use `frame_step=200-500` or more
   - **Rule of thumb**: Aim for 10-30 coordinate frames total for clarity
   - **Example**: For 11,701 frames, use `frame_step=500` → ~23 frames (good)
   - **Too cluttered?**: Set `show_frames=False` to hide coordinate frames entirely

4. **Frame Scale**: The coordinate frame size is automatically calculated by default (`frame_scale=None`):
   - **Auto-scaling (recommended)**: Set `frame_scale=None` to automatically calculate as 3% of trajectory range
   - **Manual override**: Adjust `frame_scale` based on your trajectory extent:
     - Trajectory extent 0-10mm: `frame_scale=1.0-2.0`
     - Trajectory extent 10-100mm: `frame_scale=5.0-10.0`
     - Trajectory extent >100mm: `frame_scale=10.0-20.0`
   - **Tip**: Use auto-scaling unless you have specific visualization requirements

5. **Derivatives**: If derivatives are stored in the HDF5 file, they will be loaded automatically in the `derivatives` dictionary with convenient aliases:
   - **Translational derivatives:**
     - `'translational_velocity'` - First derivative of translation (linear velocity)
     - `'translational_acceleration'` - Second derivative of translation (linear acceleration)
   - **Rotational derivatives:**
     - `'angular_velocity'` (or `'rotational_velocity'`) - First derivative of rotation
     - `'angular_acceleration'` (or `'rotational_acceleration'`) - Second derivative of rotation
   - **Backward compatibility:** Generic aliases `'velocity'` and `'acceleration'` point to translational derivatives
   - **Original keys:** All original dataset names are preserved (e.g., `'translational_derivative_order_1'`)
   
   Example:
   ```python
   data = hlp.load_hdf5_transformations('jaw_motion.h5')
   group_data = data['T_model_origin_mand_landmark_t']
   
   # Translational derivatives
   if 'translational_velocity' in group_data['derivatives']:
       trans_vel = group_data['derivatives']['translational_velocity']
       vel_mag = np.linalg.norm(trans_vel, axis=1)
       print(f"Max translational velocity: {np.nanmax(vel_mag):.3f} m/s")
   
   # Rotational derivatives
   if 'angular_velocity' in group_data['derivatives']:
       ang_vel = group_data['derivatives']['angular_velocity']
       ang_vel_mag = np.linalg.norm(ang_vel, axis=1)
       print(f"Max angular velocity: {np.nanmax(ang_vel_mag):.3f} 1/s (|dq/dt|)")
   ```

6. **Time Axis**: Rows are not always evenly spaced in time. Connected intervals skip the frames
   between them, and the camera source can drop frames. Take the time of each row from
   `t_master_us` where it exists, else from `source_frame` and the sample rate.
   `derivative_time_axis()` does this (and places transition rows between their neighbors), and
   it is the time axis of the stored derivatives.
   ```python
   group = hlp.load_hdf5_transformations('jaw_motion.h5')['T_model_origin_mand_landmark_t']
   rows = group['frame_data']
   time_s, basis = hlp.derivative_time_axis(
       len(group['translations']), group['sample_rate'],
       rows.get('t_master_us'), rows.get('source_frame'),
   )
   ```

7. **Export Formats**: Use `save_path` parameter to save plots in various formats:
   - PNG: `save_path='plot.png'` (raster, good for presentations)
   - PDF: `save_path='plot.pdf'` (vector, good for publications)
   - SVG: `save_path='plot.svg'` (vector, editable in Inkscape/Illustrator)

---

### `split_hdf5_by_sub_experiments()`

Efficiently split an HDF5 file into multiple files based on frame intervals (sub-experiments).

**Signature:**
```python
def split_hdf5_by_sub_experiments(
    filename: Union[str, Path],
    sub_experiments: Optional[Dict[str, Union[List[int], List[List[int]]]]] = None,
    config_file: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    group_names: Optional[List[str]] = None,
    copy_all_groups: bool = True,
    sample_rate: Optional[float] = None,
    frame_offset: Optional[int] = None
) -> Dict[str, Path]
```

**Parameters:**
- `filename`: Path to the source HDF5 file
- `sub_experiments`: Dictionary mapping sub-experiment names to frame intervals:
  - Single interval: `{'name': [start, end]}`
  - Multiple intervals: `{'name': [[s1,e1], [s2,e2], ...]}`
  - If None, must provide `config_file`
- `config_file`: Path to config JSON file containing sub_experiments definition.
  - Must have structure: `{'analysis': {'experiment': {'sub_experiments': {...}}}}`
  - If provided, overrides `sub_experiments` parameter
  - **Auto-detects `frame_offset`** from `analysis.experiment.frame_interval[0]`
- `output_dir`: Output directory (default: same as source file)
- `group_names`: List of trajectory groups to split, also a parent group such as `"jts"` of a
  `session.h5` (default: all trajectory groups)
- `copy_all_groups`: If True, copies all trajectory groups, else only `group_names`
- `sample_rate`: Sample rate in Hz (default: the `sample_rate` attribute of each group). It sets
  the time axis of the derivatives of files without `t_master_us`.
- `frame_offset`: Offset to subtract from sub-experiment frame numbers of files without `source_frame` (written before JTS 1.2.0).
  - **Files with `source_frame`**: Rows are selected through `source_frame`, so the intervals are source frame numbers as in the config and no offset is applied
  - **Use case**: When HDF5 file frames start at 0, but sub-experiments are defined in original frame numbers
  - **Example**: Original recording has frames [15300-27000], stored HDF5 has [0-11700]
    - Set `frame_offset=15300` to automatically adjust sub-experiment intervals
  - **Auto-detection**: If `config_file` is provided and contains `frame_interval`, automatically uses `frame_interval[0]`

**Returns:**
Dictionary mapping sub-experiment names to output file paths

Each group of a split file keeps the rotation format (quaternions or matrices) and the
derivative order of the source group. The derivatives are computed again on the rows of the
split, on the same time axis as in the export. Without a valid sample rate and without
`t_master_us` they are per frame (unit attribute, for example `m/frame`), and the group
attribute `duration` is NaN. With `t_master_us` but no valid sample rate, `duration` is the
time span of the rows.

**Example 1: Direct sub-experiments (no frame offset needed)**
```python
import jts.helper as hlp

# Source frame numbers, as in the config (the export covers frames 15300-27000)
sub_exps = {
    'first_half': [15300, 15400],
    'second_half': [15400, 15500]
}

output_files = hlp.split_hdf5_by_sub_experiments(
    'jaw_motion.h5',
    sub_experiments=sub_exps,
    output_dir='sub_experiments/'
)
```

**Example 2: With frame offset (manual, files without `source_frame`)**
```python
import jts.helper as hlp

# Original recording: frames [15300-27000]
# HDF5 file of JTS < 1.2.0 contains rows [0-11700] without source_frame
# Sub-experiments defined in original frame numbers

sub_exps = {
    'open_close': [15300, 18400],      # Original frame numbers
    'chewing': [24400, 26051],
}

# Automatically adjusts intervals: [15300,18400] -> [0,3100]
output_files = hlp.split_hdf5_by_sub_experiments(
    'jaw_motion.h5',
    sub_experiments=sub_exps,
    frame_offset=15300,  # Subtract 15300 from all intervals
    output_dir='sub_experiments/'
)
```

**Example 3: Load from config file (auto frame offset)**
```python
import jts.helper as hlp

# Config file contains:
# "frame_interval": [15300, 27000]  <- Auto-detects offset=15300
# "sub_experiments": {
#     "open_close": [15300, 18400],   <- Automatically adjusted
#     "chewing": [24400, 26051]
# }

output_files = hlp.split_hdf5_by_sub_experiments(
    'jaw_motion.h5',
    config_file='config/config.json',  # Frame offset auto-detected!
    output_dir='sub_experiments/'
)

# Output files created:
# - sub_experiments/jaw_motion_open_close.h5 (3101 frames, source frames 15300-18400)
# - sub_experiments/jaw_motion_chewing.h5 (1652 frames, source frames 24400-26051)

# Verify the split files
for name, path in output_files.items():
    info = hlp.inspect_hdf5(path, verbose=False)
    print(f"{name}: {info[list(info.keys())[0]]['num_frames']} frames")
```

**Key Features:**
- **Efficient**: Loads source file once, extracts multiple intervals
- **Config file support**: Load sub-experiments directly from config JSON files
- **Source frames**: Exports of JTS 1.2.0 and later are split through their `source_frame`
  dataset, also when they contain connected intervals. Transition rows between two selected rows
  are kept, and `source_frame`, `valid` and `t_master_us` are copied.
- **Frame offset handling**: For older files, adjusts frame numbers when HDF5 frames don't match original numbering
- **Auto-detection**: Automatically detects frame offset from config `frame_interval`
- **Derivative recalculation**: Recalculates the derivatives on the time axis of the export (`derivative_time_basis`)
- **Metadata preservation**: Copies sample rate, units, and adds split metadata
- **Flexible intervals**: Supports both single intervals and multiple concatenated intervals
- **No empty files**: A sub-experiment whose intervals match no frame of the file gets no output
  file. A warning names it, and it is missing from the returned dictionary.

**Sub-Experiments in Config:**
Sub-experiments define frame intervals to extract from your recording. Useful for isolating specific motion types (e.g., chewing vs. opening/closing). When using the analysis pipeline with `use_sub_experiments: true`, only sub-experiments listed in `combine_sub_experiments` are concatenated into the final trajectory. Use `split_hdf5_by_sub_experiments()` to split an existing HDF5 file post-processing.

Config structure:
```json
{
  "analysis": {
    "experiment": {
      "frame_interval": [15300, 27000],
      "use_sub_experiments": false,
      "combine_sub_experiments": ["open_close", "chewing"],
      "sub_experiments": {
        "open_close": [15300, 18400],
        "chewing": [24400, 26051],
        "complex": [[18500, 19000], [26100, 26600]]
      }
    }
  }
}
```

**Notes:**
- Frame indices are **inclusive**: `[start, end]` includes both start and end frames
- Multiple intervals are **concatenated** in the order specified
- Derivatives are **recalculated** when intervals are concatenated to ensure continuity

---

## See Also

- `jts.plotly_visualization.JawMotionVisualizer`: For interactive Plotly-based visualizations
- `jts.helper.store_transformations()`: For creating HDF5 files programmatically
- Example scripts:
  - `examples/hdf5_analysis_example.py`: HDF5 loading and visualization
  - `examples/split_hdf5_example.py`: Splitting HDF5 files by sub-experiments
