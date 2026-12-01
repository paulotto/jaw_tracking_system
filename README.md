<a href="#"><img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&style=for-the-badge" /></a>
<a href="https://paulotto.github.io/projects/jaw-tracking-system/"><img src="https://img.shields.io/badge/Website-JTS-color?style=for-the-badge&color=rgb(187%2C38%2C73)" /></a>

# JawTrackingSystem (JTS): A customizable, low-cost, optical jaw tracking system

A modular and extensible Python package for analyzing jaw motion using motion capture data. 
Designed for research and clinical applications, it provides a flexible pipeline for calibration, 
coordinate transformations, registration, smoothing, visualization, and export of jaw kinematics.
The models for the hardware components are provided as STL files and inside a FreeCAD project file.

---

## Table of Contents
- [Features](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#features)
- [Hardware](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#hardware)
- [Installation](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#installation)
- [Quick Start](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#quick-start)
- [Configuration](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#configuration)
- [Setup and Usage](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#setup-and-usage)
- [ArUco Camera Tracking and JTS-MM](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#aruco-camera-tracking-and-jts-mm)
- [Extending the Framework](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#extending-the-framework)
- [Documentation](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#documentation)
- [Examples](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#examples---working-with-the-processed-data)
- [Directory Structure](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#directory-structure)
- [Testing](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#testing)
- [License](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#license)
- [Citation](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#citation)

---

## Features
- **Customizable Hardware**: 3D-printable, low-cost components for jaw tracking
- **Flexible Analysis Pipeline**: Calibration, relative motion, coordinate transformation, smoothing, export
- **Motion Capture Support**: Qualisys exports and ArUco camera tracking from [JTS-MM](https://github.com/paulotto/jts-mm), with abstract base classes for other systems
- **Real-time & Offline**: Supports both offline analysis and real-time streaming (in development)
- **HDF5 Analysis Tools**: 
  - Split recordings by sub-experiments with automatic frame offset handling
  - Plot derivatives (velocity, acceleration) alongside trajectories
  - Compare raw vs smoothed data with comprehensive visualization
- **Easy Configuration**: JSON-based configuration system
- **Comprehensive Testing**: Test suite for the analysis pipeline, the data sources and the HDF5 tools
- **Well Documented**: Complete API reference and examples

## Hardware
The hardware components are designed to be low-cost and customizable. The models for the hardware components are 
provided as STL files and inside a FreeCAD project file. You can find the files in the [models](https://github.com/paulotto/jaw_tracking_system/tree/v1.2.0/models) directory.

The mouthpiece, teeth attachment, headpiece, and digitizing pointer are designed to be 3D-printed. 
Since it isn't easy to 3D-print a sharp point for the digitizing pointer, a dart point is used, which can be attached 
to a 2BA thread connected to the digitizing pointer's tip.
For the reflective markers, you can use reflective fibers or reflective tape.
The headpiece can be attached and fastened to the head using hook-and-loop tape (see [Components](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/README.md#components)).

### Components
| <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/mouthpiece_render_blender.png" height="80"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/mouth_attachement_render_blender.png" height="80"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/headpiece_render_blender.png" height="80"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/calibration_tool_render_blender.png" height="60"/> |
|:------------------------------------------------------------------------:|:-------------------------------------------------------------------------------:|:-----------------------------------------------------------------------:|:------------------------------------------------------------------------------:|
|                                Mouthpiece                                |                                Teeth attachment                                 |                                Headpiece                                |                               Digitizing pointer                               |

| <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/2ba_thread_background.png" height="200"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/dart_point.png" height="200"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/reflective_fiber.png" height="120"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/tmp_dental_glue.png" height="120"/> | <img src="https://raw.githubusercontent.com/paulotto/jaw_tracking_system/v1.2.0/.resources/images/hook_and_loop_tape.png" height="100"/> |
|:---------------------------------------------------------------------:|:----------------------------------------------------------:|:----------------------------------------------------------------:|:---------------------------------------------------------------:|:------------------------------------------------------------------:|
|                              2BA thread                               |                         Dart point                         |                         Reflective fiber                         |                      Temporary dental glue                      |                         Hook-and-loop tape                         | 

## Installation

Install the package using pip:

```bash
python -m pip install jaw-tracking-system
```
From GitHub:
```bash
python -m pip install git+https://github.com/paulotto/jaw_tracking_system.git
```
Or just clone the repository, copy the `jts` directory to your project, and install the dependencies:

```bash
git clone https://github.com/paulotto/jaw_tracking_system.git 
cd jaw_tracking_system
cp -r jts your_project_directory/
python -m pip install -r requirements.txt
```

### Optional Dependencies
The interactive Plotly viewer (`jts.plotly_visualization`) and real-time streaming from
Qualisys QTM need extra packages:
```bash
python -m pip install "jaw-tracking-system[viz]"        # plotly, kaleido
python -m pip install "jaw-tracking-system[streaming]"  # qtm-rt
```

## Quick Start

1. Prepare a configuration JSON file (see [README](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/config/README.md) for examples).
2. Run the analysis pipeline:

```bash
jts-analysis path/to/config.json   # the same as python -m jts.core path/to/config.json
```

3. Results (trajectories, plots, exports) will be saved to the output directory specified in your config.

## Configuration

All analysis parameters are specified in a JSON config file. Key sections include:
- `data_source`: Type ("qualisys" or "aruco_camera"), filename, and system-specific parameters
- `analysis`: Calibration, experiment intervals, smoothing, coordinate transforms
- `output`: Output directory, file formats, export options
- `visualization`: Plotting options

See [config.json](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/config/config.json) for a template.

## Setup and Usage

This section describes the complete workflow from hardware assembly to running the analysis pipeline.

### 1. Hardware Assembly

#### 3D Printing the Components

Print the following components from the STL files in the [models/](https://github.com/paulotto/jaw_tracking_system/tree/v1.2.0/models) directory:

| Component | STL File | Recommended Material | Notes |
|-----------|----------|---------------------|-------|
| Mouthpiece (MTA) | [JTS_Mouth_Marker.stl](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/models/JTS_Mouth_Marker.stl) | Standard PLA/PETG | Mounts on the teeth attachment and carries the markers |
| Teeth Attachment | [JTS_Teeth_Attachment.stl](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/models/JTS_Teeth_Attachment.stl) | Biocompatible PETG, IBT Resin | Single-use adapter for dental glue |
| Headpiece (CRA) | [JTS_Head_Marker.stl](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/models/JTS_Head_Marker.stl) | Biocompatible PETG, IBT Resin | Worn on forehead |
| Digitizing Pointer (DP) | [JTS_Calibration_Tool.stl](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/models/JTS_Calibration_Tool.stl) | Standard PLA/PETG | Uses 2BA thread + dart point for sharp tip |

Since 3D printing a sufficiently sharp point is difficult, the digitizing pointer uses a **dart point** screwed onto a **2BA thread** that attaches to the pointer tip. This provides the precision needed for anatomical landmark digitization.

**Printing recommendations:**
- Use standard print settings for most components, adjust as needed
- For the teeth attachment and headpiece, use medical-grade biocompatible materials
- The FreeCAD project file [JTS_Models.FCStd](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/models/JTS_Models.FCStd) allows customization

#### Assembly

1. **Digitizing Pointer (DP):** Screw the 2BA thread into the pointer tip, then attach the dart point for precise landmark digitization.
2. **Mouthpiece (MTA):** Connect the teeth attachment to the mouthpiece. Apply reflective markers (fibers or tape) to the designated marker positions.
3. **Headpiece (CRA):** Attach reflective markers to the headpiece. Prepare hook-and-loop tape strips for securing to the forehead.

### 2. Experimental Setup

#### Motion Capture System Configuration

The system requires an optical motion capture (OMoCap) system. Our validation used:
- **System:** Qualisys Oqus with 3 cameras
- **Sampling rate:** 200 Hz
- **Post-calibration accuracy:** ~0.6 mm average

Configure your OMoCap system to track the following rigid bodies:
- `MP` - Mouthpiece/Mandibular tracking array
- `HP` - Headpiece/Cranial reference array  
- `CT` - Calibration tool/Digitizing pointer

#### Participant Preparation

1. **Attach the MTA:** Apply temporary dental glue to the teeth attachment and press firmly onto the lower incisors. Ensure robust connection without movement.
    >Advice: Dry the teeth surface with a clean cloth or air blower before applying glue for better adhesion.
2. **Secure the CRA:** Position the headpiece on the forehead and fasten with hook-and-loop tape. It should remain stable during head movements.
3. **Verify tracking:** Confirm all rigid bodies are visible and tracked by the OMoCap system.

### 3. Calibration Procedure

The system requires digitizing **six anatomical landmarks** on the teeth to define local coordinate systems:

#### Landmark Positions

| Landmark | Location | Purpose |
|----------|----------|---------|
| `mand_point_1` | Lower central incisor (incisal edge, midline) | Mandibular coordinate system origin |
| `mand_point_2` | Lower left first molar | Define mandibular coordinate system |
| `mand_point_3` | Lower right first molar | Define mandibular coordinate system |
| `max_point_1` | Upper central incisor (incisal edge, midline) | Maxillary coordinate system origin |
| `max_point_2` | Upper left first molar | Define maxillary coordinate system |
| `max_point_3` | Upper right first molar | Define maxillary coordinate system |

Left and right are the participant's. Digitize the points in this order. The landmark
coordinate system is placed at the point given by `coordinate_origin_index` (default `0`, the
incisor), and the registration pairs the `model_points` with the digitized points in list order.
The `model_points` therefore list the incisor, the left molar and the right molar as well, as in
the [template](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/config/config.json).

#### Digitization Process

1. **Start recording** in your OMoCap software
2. **For each landmark:**
   - Place the DP tip precisely on the anatomical point
   - Hold steady for ~2-5 seconds
   - Note the frame interval for the configuration file (or record video for later review)
3. **Record the frame intervals** for each landmark in your config file under `analysis.calibration.mandibular.points` and `analysis.calibration.maxillary.points`

Example configuration (see [config/README.md](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/config/README.md) for details):
```json
"mandibular": {
  "rigid_bodies": ["MP", "CT"],
  "points": [
    {"name": "mand_point_1", "frame_interval": [2100, 2600]},
    {"name": "mand_point_2", "frame_interval": [5100, 5600]},
    {"name": "mand_point_3", "frame_interval": [7500, 8000]}
  ]
}
```

### 4. Motion Recording

After calibration, record the jaw movements of interest:

1. **Define experiment interval** in the config file under `analysis.experiment.frame_interval`
2. **Instruct participant** to perform desired movements:
   - Opening and closing
   - Protrusion and retrusion (forward/backward)
   - Lateral movements (left/right)
   - Cyclic/chewing motions
3. **Stop recording** and export data (`.mat` format for Qualisys)

### 5. Running the Analysis

#### As a Script

```bash
jts-analysis path/to/config.json   # the same as python -m jts.core path/to/config.json
```

Optional flags:
- `--verbose`, `-v` for detailed logging
- `--plot`, `-p` shows the plots during the analysis. It sets `visualization.show_plots`,
  which decides whether figures are shown (`false` keeps them closed, saved plots are still
  written with `output.save_plots`).
- `--latex` renders the plots with LaTeX fonts. It sets `visualization.use_tex_font` and needs
  a LaTeX installation (without one, a warning is logged and the default fonts are used).

#### As a Library

```python
from jts.core import JawMotionAnalysis, ConfigManager

config = ConfigManager.load_config('path/to/config.json')
analysis = JawMotionAnalysis(config)
results = analysis.run_analysis()
```

#### Output

The pipeline produces:
- **HDF5 files** with transformation matrices and derivatives (velocity, acceleration) per second,
  plus the source frame, a validity flag and, for camera sources, the acquisition time of every row
- **CSV files** with translations and quaternions in the same unit as the HDF5 file
- **Visualizations** of 3D trajectories
- **Filtered kinematic data** using bidirectional Savitzky-Golay filtering

### Real-time Streaming (Experimental)

The system supports real-time data streaming via the `streaming` configuration, but this mode has not been fully validated. For robust use, the offline workflow is recommended. See [config/README.md](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/config/README.md) for streaming configuration options.

## ArUco Camera Tracking and JTS-MM

[JTS-MM](https://github.com/paulotto/jts-mm) is the multimodal successor of JTS. It records jaw
motion with ArUco markers and cameras together with EMG and IMU data and uses JTS for the jaw
kinematics. JTS reads its pose files with the `aruco_camera` data source, either a standalone
tracking file or a multimodal `session.h5`.

```json
"data_source": {"type": "aruco_camera", "mode": "offline", "filename": "path/to/session.h5"}
```

The rigid bodies are `HP`, `MP` and `CT`, as with Qualisys. See
[docs/ARUCO_CAMERA.md](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/ARUCO_CAMERA.md) for the file layouts JTS reads and how dropped
camera frames are handled.

## Extending the Framework

- Add new motion capture system support by subclassing `MotionCaptureData`.
- Implement new calibration or analysis routines by extending `JawMotionAnalysis`.
- Add new visualization or export utilities in `helper.py`.

## Documentation

- **[HDF5 Analysis Guide](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/HDF5_ANALYSIS.md)** - Complete API reference for HDF5 analysis functions
- **[HDF5 Quick Start](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/HDF5_QUICKSTART.md)** - Quick examples and common use cases  
- **[Configuration Guide](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/config/README.md)** - JSON configuration file reference
- **[ArUco Camera Data Source](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/ARUCO_CAMERA.md)** - Reading JTS-MM camera tracking files

## Examples - Working With the Processed Data

The `examples/` directory contains scripts demonstrating key features. For comprehensive documentation, 
see **[HDF5 Analysis Guide](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/HDF5_ANALYSIS.md)** and **[Quick Start](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/HDF5_QUICKSTART.md)**.

### 1. Analyze HDF5 Files

Inspect, load, and visualize saved trajectory data:

```bash
python examples/hdf5_analysis_example.py output/jaw_motion.h5
```

### 2. Split by Sub-Experiments

Extract specific motion types from recordings:

```bash
python examples/split_hdf5_example.py jaw_motion.h5 config/config.json
```

This automatically:
- Selects the rows through the exported `source_frame` (JTS 1.2.0 and later), or detects the
  frame offset from the config (`frame_interval`) for older files
- Splits file into sub-experiments (e.g., chewing, opening/closing)
- Recalculates derivatives for each segment

### 3. Working with HDF5 Files Programmatically

```python
import jts.helper as hlp
import matplotlib.pyplot as plt

# Inspect file structure
info = hlp.inspect_hdf5('jaw_motion.h5', verbose=True)

# Load transformation data
data = hlp.load_hdf5_transformations('jaw_motion.h5')
transforms = data['T_model_origin_mand_landmark_t']['transformations']  # (N, 4, 4)
derivatives = data['T_model_origin_mand_landmark_t']['derivatives']
rows = data['T_model_origin_mand_landmark_t']['frame_data']  # source_frame, valid, t_master_us

# Access derivatives with convenient aliases
trans_vel = derivatives['translational_velocity']      # m/s
ang_vel = derivatives['angular_velocity']              # dq/dt in 1/s, not rad/s

# Visualize trajectory in 3D
hlp.visualize_hdf5_trajectory('jaw_motion.h5', frame_step=50)

# Compare trajectories (translations, rotations, derivatives)
hlp.compare_hdf5_trajectories('jaw_motion.h5', component='translations')
hlp.compare_hdf5_trajectories('jaw_motion.h5', component='translational_velocity')

# Split by sub-experiments (intervals in source frame numbers, as in the config)
output_files = hlp.split_hdf5_by_sub_experiments(
    'jaw_motion.h5',
    config_file='config/config.json',
    output_dir='sub_experiments/'
)

plt.show()
```

### Available HDF5 Functions

| Function | Description |
|----------|-------------|
| `inspect_hdf5()` | Inspect file structure and metadata |
| `load_hdf5_transformations()` | Load trajectory data with derivatives |
| `visualize_hdf5_trajectory()` | Create 3D trajectory visualizations |
| `compare_hdf5_trajectories()` | Compare trajectories (translations, rotations, derivatives) |
| `split_hdf5_by_sub_experiments()` | Split files by frame intervals with auto frame offset |

**📖 For complete API reference and advanced usage, see [HDF5 Analysis Documentation](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/docs/HDF5_ANALYSIS.md)**

## Directory Structure

```
jaw_tracking_system/
├── .github/workflows/
│   ├── publish.yml                  # Build, test and publish on v* tags
│   └── tests.yml                    # Build and test on branch pushes and pull requests
├── jts/                              # Core package
│   ├── __init__.py
│   ├── aruco_camera.py              # ArUco camera data source (JTS-MM files)
│   ├── calibration_controllers.py   # Calibration point collection
│   ├── core.py                      # Main analysis pipeline
│   ├── helper.py                    # Utility functions and HDF5 tools
│   ├── plotly_visualization.py      # Interactive 3D visualization
│   ├── precision_analysis.py        # Precision and accuracy analysis
│   ├── qualisys_streaming.py        # Real-time Qualisys streaming
│   ├── qualisys.py                  # Qualisys data interface
│   └── streaming.py                 # Abstract streaming base classes
├── config/
│   ├── README.md                    # Configuration guide
│   └── config.json                  # Configuration template
├── docs/
│   ├── ARUCO_CAMERA.md             # ArUco camera data source and file layouts
│   ├── HDF5_ANALYSIS.md            # Complete HDF5 API reference
│   └── HDF5_QUICKSTART.md          # Quick start guide for HDF5 tools
├── examples/
│   ├── hdf5_analysis_example.py    # HDF5 inspection and visualization
│   └── split_hdf5_example.py       # Split files by sub-experiments
├── scripts/
│   └── bump_version.py             # Version, copyright year and date in all files
├── models/                          # 3D-printable hardware models
│   ├── JTS_Calibration_Tool.stl    # Digitizing pointer
│   ├── JTS_Head_Marker.stl         # Headpiece with markers
│   ├── JTS_Models.FCStd            # FreeCAD project file
│   ├── JTS_Mouth_Marker.stl        # Mouthpiece with markers
│   └── JTS_Teeth_Attachment.stl    # Teeth attachment
├── tests/                           # Test suite
│   ├── __init__.py
│   ├── synthetic_qtm.py            # Synthetic Qualisys .mat files for the tests
│   ├── test_aruco_camera.py
│   ├── test_aruco_trigger_grid.py
│   ├── test_cli_template.py
│   ├── test_core.py
│   ├── test_export_units.py
│   ├── test_hdf5_nan_rows.py
│   ├── test_helper.py
│   ├── test_interval_transitions.py
│   ├── test_legacy_split_files.py
│   ├── test_optional_dependencies.py
│   ├── test_precision_analysis.py
│   ├── test_quaternion_sign.py
│   ├── test_qualisys.py
│   ├── test_session_readers.py
│   └── test_smoothing_gaps.py
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── MANIFEST.in
├── README.md
├── pyproject.toml
├── requirements.txt
└── setup.py
```

## Testing

Run the test suite with:

```bash
pytest tests
```

The tests use synthetic recordings only. The tests of the Plotly viewer are skipped without the
`viz` extra. GitHub Actions runs them against the built wheel on every branch push and pull
request (`.github/workflows/tests.yml`, Python 3.10 to 3.13 and the lowest supported dependency
versions), and again before a release is published (`publish.yml`).

## License

This project is only intended for research and educational purposes and is licensed under the 
Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0). 
See the [LICENSE](https://github.com/paulotto/jaw_tracking_system/blob/v1.2.0/LICENSE) file for details.

> This license allows you to use, adapt, and distribute the material for **non-commercial** purposes,
> provided the following conditions are met:
> 1. Attribution: You must give appropriate credit to the original authors, provide a link to the license, and indicate if changes were made.
> 2. Non-Commercial: You may not use the material for commercial purposes (e.g., selling or profiting from it, directly or indirectly).
> 3. ShareAlike: If you create derivative works (e.g., modify or adapt the material), you must distribute them under the same CC BY-NC-SA 4.0 license.
> 4. No Additional Restrictions: You may not impose additional legal or technological restrictions that prevent others from exercising the rights granted by the license.

## Citation

If you use this package in your research, please cite:

```
@InProceedings{mueller2025jts,
  title={An Optical Measurement System for Open-Source Tracking of Jaw Motions},
  author={Müller, Paul-Otto and Suppelt, Sven and Kupnik, Mario and {von Stryk}, Oskar},
  booktitle = {2025 IEEE Sensors, Vancouver, Canada},
  year={2025},
  publisher = {IEEE},
  doi={10.1109/SENSORS59705.2025.11330651}
}
```

---

For more information, see the [project website](https://paulotto.github.io/projects/jaw-tracking-system/).
