# ArUco Camera Data Source

Since version 1.2.0, JTS can read jaw tracking recorded with ArUco camera tracking instead of a
Qualisys export. The tracking itself is done by
[JTS-MM](https://github.com/paulotto/jts-mm), the multimodal successor of JTS that uses JTS for
the jaw kinematics. JTS reads the pose files written by JTS-MM and runs the usual calibration,
relative motion, registration, smoothing and export on them.

The data source is the module `jts.aruco_camera`. It needs no packages beyond the JTS
dependencies.

---

## Configuration

Set the data source type to `aruco_camera` and point `filename` to the HDF5 file.

```json
"data_source": {
  "type": "aruco_camera",
  "mode": "offline",
  "filename": "path/to/session.h5"
}
```

The rigid bodies are called `HP` (headpiece), `MP` (mouthpiece) and `CT` (digitizing pointer),
as in the Qualisys template. The rest of the configuration is the same as for Qualisys. An
example is the relative motion block.

```json
"relative_motion": {"reference_body": "HP", "moving_body": "MP"}
```

Frame intervals in the configuration are frame indices of the loaded data, both ends included
(see [Frame indices](#frame-indices)).

To store the kinematics inside the source file instead of a separate `jaw_motion.h5`, set
`output.hdf5_append_group` (for example `"jts"`). The trajectory groups are then written to
`/jts/` of `data_source.filename`, and the other groups of the file stay as they are. JTS
also sets the root attributes `jts_analysis_date` and `jts_version` of the file. The
raw trajectory is then `jts/T_model_origin_mand_landmark_t` of the session. The HDF5 tools of
JTS find the groups under `/jts` by themselves and skip the other groups of the session.

```python
import jts.helper as hlp

data = hlp.load_hdf5_transformations("session.h5")   # keys "jts/T_model_origin_mand_landmark_t", ...
raw = hlp.load_hdf5_transformations("session.h5", "jts/T_model_origin_mand_landmark_t")
```

Appending works only into an HDF5 data source. With a Qualisys `.mat` file the analysis stops
with an error before it starts.

---

## Supported File Layouts

The layout is detected automatically. A file with `/optical/pose_*` datasets is read as a
multimodal session, a file with a `bodies/` group as a standalone tracking file. All positions
are in millimeters. A frame without a pose is stored as NaN, like a Qualisys frame without a
lock.

### Standalone tracking file

Written by the ArUco tracking of JTS-MM (schema version 1.0, described in
[docs/optical/03_pose_estimation_and_output.md](https://github.com/paulotto/jts-mm/blob/v1.0.2/docs/optical/03_pose_estimation_and_output.md)
of JTS-MM).

```
<experiment>.h5
├── meta/                      attrs read by JTS
│   ├── schema_version         "1.0" (another major version gives a warning)
│   ├── frame_rate_hz          float
│   ├── n_frames               int
│   ├── units_position         "mm"
│   ├── rig_id                 string (optional)
│   └── experiment_name        string (optional)
├── timestamps/                (optional)
│   ├── frame_idx              (N,) int
│   ├── t_master_us            (N,) float, NaN where unknown
│   └── t_cam_ns/<cam_id>      (N,) float
├── bodies/
│   ├── HP/
│   │   ├── position_mm        (N, 3)
│   │   ├── rotation_matrix    (N, 3, 3)
│   │   └── pose_4x4           (N, 4, 4), used when the two datasets above are missing
│   ├── MP/                    same layout
│   └── CT/                    same layout
└── quality/<body>/            (optional) per-frame diagnostics, kept for inspection
```

Each pose is `T_world_body`, the pose of the body in the camera world frame. Further bodies
under `bodies/` are loaded as well.

### Multimodal JTS-MM session

Written by the JTS-MM recorder with optical tracking switched on (described in
[docs/software/s02_data_pipeline.md](https://github.com/paulotto/jts-mm/blob/v1.0.2/docs/software/s02_data_pipeline.md)
of JTS-MM). JTS reads only the groups below and ignores the other modalities.

```
session.h5
├── meta/                      attrs
│   ├── schema_version         1 (an integer)
│   ├── session_id             string (optional)
│   └── mcu_config_json        JSON string (optional), trigger.rate_hz is used
├── optical/
│   ├── t_master_us            (T,) time of each row in µs on the master clock
│   ├── pose_cra               (T, 4, 4)  headpiece, loaded as HP
│   ├── pose_mta               (T, 4, 4)  mouthpiece, loaded as MP
│   └── pose_ct                (T, 4, 4)  digitizing pointer, loaded as CT
└── triggers/                  (optional)
    ├── t_master_us            (P,) camera trigger times in µs
    ├── trigger_id             (P,) trigger counter
    └── attr rate_hz           trigger rate
```

---

## Frame Indices

A multimodal session stores one `/optical/` row per processed camera frame. A frame that was
dropped has no row. JTS therefore places the rows on the camera trigger grid, so that a frame
index always stands for the same time step.

- frame `k` is the trigger at `t0 + k * period`, where `t0` is the time of the first row,
- the period comes from `/triggers` (times and ids). Without them it is fitted to the row
  times, starting from the `/triggers` attribute `rate_hz`, else from `meta.mcu_config_json`,
  else from the row spacing,
- frames without a row get NaN poses and the nominal trigger time.

The fit starts from the nominal rate or, without one, from the typical row spacing (the spacing
of a half or a third of it when dropped frames make two- or three-period steps the most common
ones). Each step between two rows is counted in whole periods, and the period becomes the summed
length of these steps divided by the summed count, so the stamp errors of single rows cancel.
Then the period and the time of frame 0 are fitted by least squares to the row times and their
frame numbers, without the rows that lie more than a quarter period off. A nominal rate that
differs slightly from the real trigger rate, or stamps rounded to whole microseconds, therefore
do not move the late rows of a long recording to the wrong frame. A warning names the rows that
lie more than a quarter period off the grid, and rows closer than half a period are logged.

The frame rate of the loaded data is then the trigger rate. Files without `/optical/t_master_us`
and standalone files keep one frame per row.

The datasets `/optical/pose_*` and `/optical/t_master_us` hold one row per processed frame and
have the same length. If they differ, a warning lists their lengths and every body keeps the
rows that all of them have. The bodies and `timestamps/t_master_us` of a standalone file are
handled the same way.

---

## Time in the Exported Files

Each exported trajectory group contains the per-row datasets `source_frame` and `valid` for
every data source (see [HDF5 File Structure](HDF5_ANALYSIS.md#hdf5-file-structure)). For the
camera source, the groups contain `t_master_us` as well. It is the acquisition time of the
source frame in microseconds, taken from the `t_master_us` timestamps of the source file, and
NaN for synthetic transition frames. The dataset keeps the name of the source timestamps, so the
exported time can be compared directly with the other streams of a JTS-MM session. When
`t_master_us` is present, the derivatives are computed against this time, which keeps them
correct across dropped frames. The group attribute `derivative_time_basis` is then
`"t_master_us"`.

Qualisys exports have no per-frame timestamps, so their groups contain no `t_master_us`. Their
derivatives use `source_frame / sample_rate` (`derivative_time_basis = "source_frame"`).
