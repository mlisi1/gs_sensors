# gs_sensors

Renders simulated sensor data directly from trained Gaussian-Splat models at
a robot's pose in Gazebo, and publishes it like a real sensor driver would.
Two branches: a camera branch (2D Gaussian Splatting -> `sensor_msgs/Image` +
`sensor_msgs/CameraInfo`) and a LiDAR branch (GS-LiDAR -> `sensor_msgs/PointCloud2`).
See `CLAUDE.md` for project rationale/scope and `TODO.md` for known
limitations.

## Layout

- `gs_sensor_core/` -- plain pip package, the rendering core (zero ROS/Gazebo imports).
- `gs_sensors_ros/` -- the ROS 2 (ament_python) debug nodes (camera + LiDAR).
- `config/camera_profiles/`, `config/lidar_profiles/` -- data-only sensor intrinsics/rate.
- `config/gs_frame_transforms/` -- world <-> model training frame transforms for the test models.
- `scripts/validate_lidar.py` -- LiDAR branch vs. real ground truth.
- `test_env/test_package/` -- Gazebo-free ROS 2 test harness (see "Testing without Gazebo" below).
- `test_env/docker/` -- CUDA 12.8+ container for the LiDAR kernel (see "LiDAR CUDA kernel: Docker" below).
- `gs_sensors_gz/` -- the Gazebo (gz-sim) camera sensor plugin, phase 2 (see "Gazebo plugin" below).

## Setup

```bash
# 1. Submodules: gsplat2d-rendering (camera branch, Apache-2.0, its own CUDA
#    rasterizer) and the GS-LiDAR fork (LiDAR branch; its kernel carries
#    Inria's non-commercial research license, see LICENSE_gaussian_splatting.md)
git submodule update --init --recursive

# 2. gs_sensor_core
pip install -e gs_sensor_core

# 3. Camera branch: gsplat2d-rendering, which builds its own CUDA rasterizer
#    (gsplat2d_rendering._raster._C). Needs an nvcc matching torch's CUDA
#    version (CUDA_HOME pointing at it -- e.g. /usr/local/cuda-13.0 for a
#    cu130 torch, not /usr/bin/nvcc 12.0) and --no-build-isolation so the build
#    sees that torch. Set TORCH_CUDA_ARCH_LIST to your GPU (12.0 = Blackwell).
#    Skip if it's already importable (a Kestrel checkout's editable install of
#    the same library works too -- check which copy is active):
python3 -c "from gsplat2d_rendering._raster import _C" || \
    CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST="12.0" \
    pip install --no-build-isolation -e gs_sensor_core/third_party/gsplat2d-rendering

# 4. LiDAR branch's CUDA rasterizer -- a different kernel (panoramic, forked
#    from GS-LiDAR), same nvcc/torch-CUDA-version-matching caveat as above,
#    PLUS it needs an nvcc new enough for your actual GPU's compute
#    capability (e.g. a Blackwell/sm_120 GPU needs CUDA 12.8+ -- this isn't
#    just "matching torch," an older-but-matching nvcc can still fail here,
#    see TODO.md). Unlike the camera branch's rasterizer, this one is NOT
#    `pip install`-able (its own setup.py packaging doesn't work -- confirmed
#    by inspection) -- it JIT-compiles on first use instead
#    (`gs_sensor_core/render/lidar/_kernel.py`), so there's no separate
#    install step here; just be aware the first LiDAR render pays a real
#    compile-time cost (PyTorch caches the result under
#    `~/.cache/torch_extensions/` after that).

# 5. ROS 2 packages, from a workspace root (gs_sensors_gz: the Gazebo
#    plugin, needs pybind11-dev; see "Gazebo plugin" below)
colcon build --packages-select gs_sensors_ros test_package gs_sensors_gz
source install/setup.bash
```

`gs_sensors_ros` also depends on `python3-opencv` (for the `debug_view:=true`
diagnostic window, see below) -- typically already present in a desktop ROS 2
install; `rosdep install --from-paths . --ignore-src -y` from the workspace
root pulls it otherwise.

**Don't use `colcon build --symlink-install`** on Python 3.12 -- it installs
via a legacy `setup.py develop` mechanism (`.egg-link`) that Python 3.12's
`importlib.metadata` can't resolve, so every node's console-script entry
point fails with `PackageNotFoundError` at launch. Plain `colcon build`
works; it just means re-running it after editing node `.py` files (launch
files are copied as-is and pick up edits immediately either way).

## Running

```bash
ros2 launch gs_sensors_ros camera_debug.launch.py \
    ply_path:=/path/to/point_cloud/iteration_30000/point_cloud.ply \
    camera_profile:=config/camera_profiles/realsense_d435.yaml
```

`ply_path` accepts either a direct `.ply` or a training output directory
(resolved as `<dir>/point_cloud/iteration_<iterations>/point_cloud.ply`).
Nothing is published before the first successful pose lookup. For a
multi-camera rig, include this launch file multiple times with different
`camera_name` (becomes the node's ROS namespace).

Publishes, under the node's namespace: `image_raw` (`rgb8`), `camera_info`,
`depth/camera_info` (the same message, where image_transport consumers such as
`depth_image_proc` look for it) and `depth/image_raw` (`32FC1` metric meters or `16UC1` millimetres, per the profile's `depth_encoding` -- `16UC1` for the D435; if `publish_depth:=true`).

### Launch arguments

**Model loading / compression**

| Argument | Default | Meaning |
|---|---|---|
| `ply_path` | *(required)* | `.ply` file or training model directory |
| `iterations` | `30000` | Used only when `ply_path` is a directory |
| `sh_degree` | `-1` (auto-detect) | Force a specific SH degree instead of detecting from the PLY |
| `compression_level` | `0` | `0`-`3`, see `gsplat2d_rendering/compression.py` |
| `target_sh_degree` | `1` | Only used at `compression_level=2` |
| `opacity_threshold` | `0.01` | Permanently drops splats at/under this activated opacity when the model loads (`0.0` = off). On a real 7.19M-splat model, over 30 training poses, compared with off: `0.01` keeps 2.81M splats, takes the same render time, leaves depth unchanged, and gives a PSNR of 73 dB median (worst 61); `0.05` keeps 2.35M, renders 22% faster, 52 dB (worst 43). Each value has its own culling index, so after changing it run once with `build_index:=true`, or culling stays off |
| `surfel_lowpass` | `auto` | `auto`/`true`/`false`: render with the 2DGS screen-space low-pass. Must match how the model was trained (original 2DGS and spirula models before 2026-11-18: on; newer spirula: off). `auto` reads a `comment surfel_lowpass 0\|1` PLY header line, else on |

**Rasterizer options** (gsplat2d-rendering's own, see its README "Rendering options"; all off by default)

| Argument | Default | Meaning |
|---|---|---|
| `max_sigma` | `0.0` (off) | Truncate splats at this many std devs instead of their exact `alpha_min` contour. Faster, slightly different image |
| `supersample` | `2` | Render k×k sub-samples per pixel and box-average RGB: removes shimmer from sub-pixel splats (~+2 ms at 640×480). Depth is the nearest sub-sample that hit, never a mean. With the low-pass on, the library draws its blob k times larger so sub-pixel splats keep their trained size (gsplat2d-rendering `bf12d67`; test model, 8 views: 2x vs native 50.8 -> 53.9 dB, vs a 4x render 54.4 -> 65.5 dB, +0.3 ms). `1` = off |
| `depth_encoding` | `""` (the profile's) | Depth image format: `32FC1` float meters or `16UC1` integer millimetres (0 = no measurement either way). Empty uses the profile's `depth_encoding` (default `32FC1`; `realsense_d435.yaml` sets `16UC1`, like the real driver) |
| `sensor_noise` | `true` | Apply the camera profile's `depth_noise` / `rgb_noise` sections (see "Camera profiles"). `false` = noise-free images |
| `noise_seed` | `-1` | Noise random seed; `-1` = different every run, an int makes runs repeatable |
| `near_crossing` | `false` | Draw the in-front part of discs crossing the near plane. Off culls them, as the old kernel did; each one costs a whole-image footprint |

**Culling** (see `gsplat2d_rendering`'s `culling/`, `render/rasterizer.py`)

| Argument | Default | Meaning |
|---|---|---|
| `culling_enabled` | `true` | Octree frustum culling (GPU-native) |
| `build_index` | `false` | Build (and cache) the octree index if none exists yet next to the PLY |
| `leaf_max` | `5000` | Max splats per octree leaf. Barely matters on the library's benchmarks (1000-2000 is 1-2% faster on a 7M scene, 50000 up to 6% slower) |

**Camera / pose**

| Argument | Default | Meaning |
|---|---|---|
| `camera_profile` | *(required)* | Path to a `camera_profiles/*.yaml` |
| `gs_frame_transform` | `""` (identity) | Path to a `gs_T_world` JSON (see `docs/coordinate_frames.md`) |
| `publish_depth` | `true` | Publish `depth/image_raw` |
| `pose_source` | `ground_truth` | `ground_truth` (Gazebo bridge `PoseStamped`) or `tf` |
| `ground_truth_topic` | `pose` | Topic for the `ground_truth` pose source |
| `world_frame` | `world` | TF world frame, used by the `tf` pose source |
| `camera_frame` | `""` (defaults to the profile's `frame_id`) | TF camera frame -- **must be the optical frame** (see `docs/coordinate_frames.md`) |
| `use_sim_time` | `true` | Key everything off `/clock`, not wall time |

**Debug / diagnostics**

| Argument | Default | Meaning |
|---|---|---|
| `debug` | `false` | Print rendered/total splat count, render time, and pose age, once per second |
| `enable_profiling` | `false` | Per-stage render timing breakdown (cull/gather/sh_eval/rasterize/...) added to the `debug` log line. Costs real ms (forces a GPU sync per stage) -- separate flag so it's never paid just because `debug` is on; only takes effect when `debug:=true` is also set |
| `debug_view` | `false` | Opens a local OpenCV window showing exactly what this node rendered (RGB \| depth side by side), bypassing ROS transport/RViz/rqt entirely -- use to rule those out when diagnosing a smoothness problem |
| `debug_view_max_depth_m` | `10.0` | Depth normalization range for `debug_view`'s colorized depth panel only -- doesn't affect published depth |

The octree index is cached at `<ply_dir>/.gsplat2d_rendering/<ply_stem>.idx.npz`
(plus `_opacityN` when `opacity_threshold` is nonzero, and `_leaf{N}_depth{D}`
for a non-default `leaf_max`) -- build it once with `build_index:=true`, then
omit that flag on later runs. A new `leaf_max` or `opacity_threshold` value
gets its own file, so it needs one `build_index:=true` run. The default
`opacity_threshold` changed from `0.0` to `0.01`: an index built before that
also needs one such run. (Before library
`773ae3a`, the cache ignored `leaf_max`, so changing it silently did nothing.)
Indexes cached under the older `.gs_sensors/` directory are not picked up;
rebuild once.

Camera profiles are plain YAML (`width`, `height`, `fx`, `fy`, `cx`, `cy`,
`frame_id`, `update_rate`, optional `distortion_model` + `distortion_coeffs`,
`depth_encoding`, `depth_noise`, `rgb_noise`)
-- adding a camera is a new file, no code change. Intrinsics and
coefficients are what a ROS calibration reports (`CameraInfo` K and D,
OpenCV pixel convention). `realsense_d435.yaml` uses a real D435 unit's
`fx`/`fy`/`cx`/`cy`; the rasterizer models the off-center principal point
(see `docs/coordinate_frames.md`).

Lens distortion supports the three ROS models: `plumb_bob` (5 coefficients),
`rational_polynomial` (8) and `equidistant` (fisheye, 4). Omitted means an
ideal pinhole. The node renders a pinhole image large enough to cover every
ray the lens sees, then warps it (`gs_sensor_core/render/distortion.py`);
`CameraInfo` publishes the profile's model and coefficients, so
`image_proc` and other undistortion consumers see a real lens. Fields of
view wider than 80 degrees off-axis are rejected at startup. Example:

```yaml
distortion_model: equidistant
distortion_coeffs: [0.06, -0.015, 0.003, -0.0004]
```

A 640x480 fisheye with `fx = 320` renders a 1243x929 canvas: about 14 ms
per frame on the test model at `supersample:=2`, plus ~1 ms for the warp.

Sensor noise (`gs_sensor_core/render/noise.py`) is applied after the warp,
from two optional profile sections:

```yaml
depth_noise:          # active stereo, e.g. RealSense D400
  baseline_m: 0.050   # stereo baseline
  focal_px: 446.8     # stereo imagers' focal length, in their own pixels
  subpixel_rms: 0.08  # disparity noise; depth RMS = z^2 * this / (focal_px * baseline_m)
  min_depth_m: 0.28   # nearer/farther measurements become 0 (invalid)
  max_depth_m: 10.0
  occlusion: true     # 0 where the second imager can't see (shadow left of near objects)
rgb_noise:            # shot + read noise in linear light: variance = shot * I + read^2
  shot: 0.0004
  read: 0.002
```

`realsense_d435.yaml` ships `depth_noise` with Intel's documented D435
values (not measured on that unit), so its depth is noisy by default:
~3.6 mm RMS at 1 m, ~14 mm at 2 m, ~9 cm at 5 m. It has no `rgb_noise`,
since no measured values exist for its colour sensor. Cost at 640x480:
~0.5 ms per frame for depth noise, ~0.3 ms for RGB noise (both on the GPU).

## Gazebo plugin: `gs_sensors_gz` (phase 2, camera)

A gz-sim **custom sensor**, `gz:type="gs_camera"`, that renders RGB + depth +
CameraInfo from a trained 2DGS model inside the simulator, at the sensor's
exact pose in the same physics step, and publishes on gz-transport (ROS gets
it through `ros_gz_bridge`). It runs the same code as the phase-1 node
(`gs_sensor_core.render.CameraSensorPipeline`): at the same pose its RGB and
depth are byte-identical to the node's. Target: ROS 2 Jazzy + Gazebo Harmonic
(gz-sim 8). The plan and every measurement are in `docs/phase2_plan.md`.

### Build

Needs the Setup steps 2-3 above (`gs_sensor_core` and `gsplat2d_rendering`
importable by the system `python3`, with CUDA torch), plus pybind11
(`pybind11-dev`) and the Gazebo vendor packages that come with
`ros-jazzy-ros-gz`.

```bash
colcon build --packages-select gs_sensors_gz
source install/setup.bash   # puts the plugin on GZ_SIM_SYSTEM_PLUGIN_PATH
```

### Installing outside this tree

At run time the plugin needs only its install space, a Python environment,
a trained model and a camera profile: nothing from this source tree.

The plugin runs the **system** Python 3.12, the interpreter gz-sim itself
starts, so a virtualenv is not picked up by activating it. Install the two
Python packages where that interpreter looks: the system or user
site-packages, or any directory on `PYTHONPATH` (that is how a venv's
`site-packages` can be used). torch (CUDA build), numpy, pyyaml and plyfile
must be importable the same way.

```bash
# Non-editable, into a directory of your choice (or drop --target for the
# user site). The library builds its CUDA rasterizer: CUDA_HOME must match
# torch's CUDA, TORCH_CUDA_ARCH_LIST your GPU.
CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.0 \
  pip install --no-deps --no-build-isolation --target /opt/gs_sensors/python \
  gs_sensor_core/third_party/gsplat2d-rendering ./gs_sensor_core
export PYTHONPATH=/opt/gs_sensors/python:$PYTHONPATH   # also in gz-sim's environment

# ROS packages into their own install space
colcon build --packages-select gs_sensors_gz gs_sensors_ros --install-base /opt/gs_sensors/ros
source /opt/gs_sensors/ros/setup.bash
```

`PYTHONPATH` entries take precedence over editable installs of the same
packages. Check with
`python3 -c "import gs_sensor_core, gsplat2d_rendering; print(gs_sensor_core.__file__, gsplat2d_rendering.__file__)"`.
Verified 2026-12-10 this way: the demo launched from an unrelated directory
with a copied profile and transform, and gz-sim loaded the plugin, the
rasterizer and `gs_sensor_core` from the separate install. RGB and depth ran
at 30 Hz.

### Adding cameras to a world

The **world** says which splat model it is: the `GsCameraSystem` plugin,
once per world, loads it at startup (before the first step) and every
`gs_camera` in the world renders from that one copy. A **camera** only says
what camera it is (profile) and how to render it, so the same robot works
in any GS world, and robots spawned later don't load anything:

```xml
<!-- world -->
<plugin filename="gs_sensors_gz" name="gs_sensors_gz::GsCameraSystem">
  <model>path/to/trained_model_dir_or.ply</model>
  <gs_frame_transform>path/to/world_to_model.json</gs_frame_transform>
</plugin>

<!-- any link, in the world file or a spawned robot -->
<sensor name="front_cam" type="custom" gz:type="gs_camera">
  <topic>front_cam</topic>
  <gz:gs_camera>
    <profile>path/to/realsense_d435.yaml</profile>
  </gz:gs_camera>
</sensor>
```

| `GsCameraSystem` `<plugin>` element | Default | Meaning |
|---|---|---|
| `model` | *(required)* | `.ply`, or a training output directory (`iterations`, default 30000). 2DGS (surfel) or 3DGS models; with 3DGS the depth image is the alpha-weighted depth of Gaussian centres, not a surface (softer edges), and the load logs a warning |
| `gs_frame_transform` | identity | Sim(3) JSON from the Gazebo world to the model's training frame (`docs/coordinate_frames.md`) |
| model-loading options | the node's | Same names, values and defaults as the camera node's launch arguments ("Launch arguments" above): `iterations`, `sh_degree`, `compression_level`, `target_sh_degree`, `opacity_threshold`, `surfel_lowpass` (`auto`/`true`/`false`; must match how the model was trained), `culling_enabled`, `build_index`, `leaf_max` |
| `ground_mesh`, `noground_mesh` | none | Spirula Studio's ground split of this model (`spirula mesh --ground-prompt`: `<base>_ground.ply`, `<base>_noground.ply`, training frame), both or neither. Cameras with `<overlay>` then render the ground as its own layer, so objects stand on the floor instead of sinking into it ("Moving objects" below). Labelling the splats takes ~9 s on a 5 M-splat model, the first time only (cached next to the octree index) |
| `ground_max_distance` | `0.3` | Metres: a splat is ground if the nearest vertex of the two meshes within this distance is a ground vertex (or if it lies below the floor, z < 0) |
| `python_threads` | `3` | Python threads rendering, each on its own CUDA stream; each camera stays on one (the least used when it is created), so cameras' renders overlap (`sync` ones due in the same step too: the step then waits for the slowest, not the sum). One camera only ever uses one thread, so extra threads cost it nothing. Measured in the 5 M Crosslab world on an RTX 5070 Laptop (8 GB): 3 D435s 58 -> 65 frames/s in total (+11-12%) for ~0.9 GB more VRAM; 6 async D435s at 30 Hz 139 -> 160 (worst camera 17 -> 24 Hz); 4 threads no better (the GPU is the limit). `1` = one render at a time, for small GPUs. With more than one thread the plugin sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless it is already set (every busy stream grows its own torch memory pool; with cameras turning, 3 streams reserved 6.7 GB without it, 3.1 GB with). Through the launch files: `scene_options:="python_threads=1"` |

| `<gz:gs_camera>` element | Default | Meaning |
|---|---|---|
| `profile` | *(required)* | Camera profile YAML (`config/camera_profiles/`): intrinsics, distortion, noise model, rate, `frame_id` |
| `frame_id` | profile's | Header `frame_id` of every message (also `<gz_frame_id>` on the `<sensor>`, which sdformat warns about in URDF-converted robots) |
| `supersample` | `2` | k x k supersampling (anti-shimmer); `1` = off |
| `sensor_noise` | `true` | Apply the profile's `depth_noise` / `rgb_noise` |
| `noise_seed` | `-1` | Noise RNG seed; negative = different every run. The two warm-up frames draw from it too |
| `depth_encoding` | profile's | `16UC1` (uint16 mm) or `32FC1` (float m) |
| `publish_depth` | `true` | Render and publish depth |
| `max_sigma`, `near_crossing` | off | Rasterizer options, as the camera node's |
| `timing` | `auto` | `auto`, `sync` or `async`, see "Timing" |
| `overlay` | `false` | Also show what the splat model doesn't contain (robots, spawned objects), rendered by Gazebo and merged by depth: see "Moving objects" |
| `overlay_timeout_ms` | `100` | How long an async render waits for the overlay frame with its own stamp before using the newest older one (at most two frames old). Sync renders don't wait: Gazebo renders a step's overlay only after the step, so they use the previous overlay frame |
| `debug` | `false` | Timing log once a second, and the rendered pose on `<topic>/optical_pose` |

The camera block must be `<gz:gs_camera>`: SDFormat only passes namespaced
custom elements through (a xacro needs `xmlns:gz="http://gazebosim.org/schema"`
on `<robot>`). Options go as text to `gs_sensor_core`
(`CameraSensorOptions.from_strings`), converted by type (bools:
`true`/`false`/`1`/`0`). An unknown name, a bad value, a duplicate, or an
option at the wrong level (`opacity_threshold` on a camera, `supersample` on
the world) fails the load with every problem in one error. A bad world block
means no cameras in that world; a bad camera block means no such camera, and
the world runs on.

Standard `<sensor>` elements: `<topic>` (default `<scoped name>/gs_camera`);
`<update_rate>` overrides the profile's `update_rate`.

**Paths.** An absolute path is used as is. A relative path (or a `model://`
/ `file://` URI) is tried against the directory of the file that declares it
when there is one (a sensor in a world file), then the working directory,
then each `GZ_SIM_RESOURCE_PATH` entry; the error lists what was tried.
gz-sim 8 doesn't tell world plugins which file they came from, and a robot
spawned from a `robot_description` string has none, so in practice: absolute
paths (what the launch files below generate), or relative to where `gz sim`
runs, or put the model's directory on `GZ_SIM_RESOURCE_PATH`.

The pose is the sensor entity's world pose (model, link and sensor `<pose>`
composed). Like every Gazebo camera, the sensor frame looks along **+x with
+z up**; the plugin converts to the optical frame (z forward, x right,
y down) itself (`docs/coordinate_frames.md`, "Gazebo sensor frame"). So
point the sensor's +x where the camera looks, and give the model's training
frame to `gs_frame_transform` if it isn't the Gazebo world frame.

**In a robot xacro.** `gs_sensors_ros/urdf/gs_camera.xacro` has a macro that
adds a camera link (x forward), its optical frame (the same rotation the
plugin applies, so TF from `robot_state_publisher` matches the images) and
the sensor:

```xml
<robot name="my_robot" xmlns:xacro="http://www.ros.org/wiki/xacro"
       xmlns:gz="http://gazebosim.org/schema">
  <xacro:include filename="$(find gs_sensors_ros)/urdf/gs_camera.xacro"/>
  <xacro:gs_camera name="front_camera" parent="base_link" xyz="0.2 0 1.3" rpy="0 0 0"
                   profile="/abs/path/realsense_d435.yaml"
                   topic="/my_robot/front_camera" frame_prefix="my_robot/">
    <options><timing>auto</timing></options>
  </xacro:gs_camera>
  <xacro:gs_camera name="wide_camera" parent="base_link" xyz="0.2 0 1.0" rpy="0 0.3 0"
                   profile="/abs/path/my_fisheye.yaml"
                   topic="/my_robot/wide_camera" frame_prefix="my_robot/">
    <options><supersample>1</supersample></options>
  </xacro:gs_camera>
</robot>
```

`frame_prefix` must match `robot_state_publisher`'s (it goes into the
images' `frame_id`); `<options>` holds any `<gz:gs_camera>` options.
`urdf/gs_robot.urdf.xacro` is a complete example robot.

### Moving objects: `<overlay>`

The splat model is a static scan: other robots, actors and objects spawned
in Gazebo aren't in it. With `<overlay>true</overlay>` on a camera, the
plugin adds an ordinary Gazebo `rgbd_camera` on the same link (named
`<sensor>_overlay`, topic `<topic>/overlay`), with the splat render's size
and intrinsics, and merges its image in by depth before lens distortion and
noise: an object in front of the scan covers it, scan geometry in front of
an object hides it, and the depth image has the object at its distance (so
a depth cloud, and Nav2's costmaps, see it). Frames are paired by sim time;
the splats render while Gazebo renders the overlay.

The world needs:
- gz-sim's Sensors system with Ogre2, and a `<scene>` with some ambient
  light (or objects come out black). `gz sim --headless-rendering` without
  a display. Ogre only starts when a camera has an overlay.
- No visuals on geometry that stands for the scan (a floor plane, a
  collision mesh of the room): Gazebo's depth cameras ignore visibility
  masks, so a visual would be painted over the splats. Collision only.

`worlds/gs_world.sdf.in` (what `gz_world.launch.py` fills in) has all of
this; `gz_robot.launch.py overlay:=true` turns it on for a robot's cameras.

**Objects on the floor.** A reconstructed floor is a few centimetres of fuzz
around z = 0, so merged by depth it hides the bottom of anything standing
on it (wheels, a pallet's blocks). Give the world Spirula's ground split
(`ground_mesh` / `noground_mesh` above) and overlay cameras render the
ground as a separate layer that objects always cover, while every other
splat still occludes by depth. Splats below the floor (reflections in a
glossy floor are trained as geometry under it) count as ground too. Without
an overlay object in view the image is the same as before (45 dB or better
against the single render on the 5 M Crosslab model, 18 views), at ~2.5 ms
more per frame; the split reorders the loaded model in place, so it costs
no GPU memory, and cameras without an overlay render exactly as before.

Measured (RTX 5070 Laptop, D435, async at 30 Hz): no dropped frames, every
frame paired with the overlay of its own stamp, latency ~20-30 ms
(Gazebo's overlay render); a sphere lands within 0.07 px of its projection.
Limits: Gazebo's lighting doesn't match the scan (no shadows on the
splats); objects baked into the scan can't be moved or removed; in `sync`
mode the overlay is the previous overlay frame (one camera period old):
Gazebo renders a step's overlay only after the step, which a sync render
blocks.

### Topics

| gz-transport topic | Message | Content |
|---|---|---|
| `<topic>/image` | `gz.msgs.Image` | `RGB_INT8` |
| `<topic>/depth_image` | `gz.msgs.Image` | `L_INT16` (mm) for 16UC1, `R_FLOAT32` (m) for 32FC1; 0 = no return |
| `<topic>/camera_info` | `gz.msgs.CameraInfo` | From the profile: K, P = [K\|0], R = I, distortion model + coefficients |
| `<topic>/optical_pose` | `gz.msgs.Pose` | Only with `<debug>`: the world pose each frame was rendered at |
| `<topic>/overlay/image`, `/overlay/depth_image` | `gz.msgs.Image` | Only with `<overlay>`: the Gazebo-rendered objects alone (input to the merge) |

Every message of a frame carries the same stamp: the sim time of the step
whose pose it was rendered at.

### Timing: `auto`, `sync`, `async`

- **`sync`**: render inside the physics step; the step waits. Deterministic:
  every due frame exists and a seeded run repeats exactly. But with the world
  capped at real time, gz-sim paces each step on its own and doesn't catch up
  after a slow one, so the world slows by about period / (period + render
  time), even when a render fits the frame period.
- **`async`**: the step snapshots the pose and sim time and hands the render to
  a worker thread; physics never waits. A frame that falls due while the
  previous one still renders is dropped, never queued, so latency can't build
  up. Frames arrive ~one render late (~12 ms here), stamped with their step's
  sim time, so TF lines them up. Which frames drop depends on wall-clock
  timing, so runs don't repeat exactly. Without a real-time cap physics
  outruns the renders and frames lag the simulation by seconds.
- **`auto`** (default): async while the world runs at or below real time
  (`0 < real_time_factor <= 1`), sync otherwise. It follows runtime changes
  (`/world/<name>/set_physics`) and logs each switch. gz-sim ignores
  `real_time_factor: 0` sent through `set_physics`: uncapped comes from the
  world file only.

Measured on the 7.19M-splat test model, D435 profile (640x480, `supersample`
2, noise on), RTX 5070 Laptop GPU; RTF = sim time / wall time:

| Cameras | `sync`, cap 1.0 | `async`, cap 1.0 | `sync`, uncapped | `async`, uncapped |
|---|---|---|---|---|
| 0 | RTF 1.00 | | RTF 82 | |
| 1 | RTF 0.84, 25 fps | RTF 1.00, 30 fps, 0 dropped | RTF 3.9, 119 fps | RTF 80, frames ~0.6 s late |
| 3 | RTF 0.65, 20 fps | RTF 1.00, 30 fps, 0 dropped | RTF 1.6, 48 fps | RTF 74, frames ~1.2 s late |

A render takes ~5-6 ms per camera here. So: real-time runs (teleop, Nav2 in
real time) get async and full speed; use `<timing>sync</timing>` for
reproducible experiments; uncapped runs get sync automatically. Several
cameras render one after another on one GPU stream; three D435s at 30 Hz
fit in 33 ms here, more (or bigger images) may not. With async, a warning fires
whenever a camera drops more than 5% of its frames over 5 s. In any mode, a
warning fires when a single render takes longer than the frame period.

### Python inside gz-sim

The plugin embeds CPython (pybind11) and imports `gs_sensor_core` with the
same Python as the shell that starts `gz sim`, so whatever `python3 -c
"import gs_sensor_core, gsplat2d_rendering, torch"` finds is what it uses.
Use `PYTHONPATH` for a non-default location.

gz-sim 8 starts its own interpreter on the simulation thread (libgz-sim8
embeds Python for Python systems) and holds the GIL there. The plugin runs
all its Python on one dedicated thread and borrows that GIL for the world's
lifetime, returning it when the system unloads. Calling Python from gz-sim's
threads directly made async renders 2-5x slower and deadlocked shutdown.
Not yet tested: a gz-sim Python system in the same world (it would run while
the GIL is borrowed).

Startup: the world plugin loads the model before the first step (seconds,
from disk). Each camera, when it appears (with the world, or when a robot is
spawned later), builds its pipeline and does two warm-up renders at its
initial pose (~40 + ~10 ms, CUDA and torch compiling kernels on first use):
spawning a two-camera robot into a running world paused physics once for
~100 ms. Every camera renders from the world's one loaded copy (~1 MiB of
GPU memory per camera instead of ~600). Removing a model removes its
cameras.

### To ROS 2

The plugin itself publishes gz-transport only. `gs_sensors_ros` has launch
files that bridge it with the phase-1 node's topic layout, so the same RViz
/ Nav2 / perception configs work on both.

**One command** (world + one example robot):

```bash
ros2 launch gs_sensors_ros gz_camera.launch.py \
    model:=test_data/Crosslab_full \
    camera_profile:=config/camera_profiles/realsense_d435.yaml \
    gs_frame_transform:=config/gs_frame_transforms/crosslab_full.json
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/robot/cmd_vel
```

Arguments: those of the two launch files below (`camera_profile` is
`front_profile`, `debug` also sets `verbose`).

**A world, then robots.** `gz_world.launch.py` starts the world;
`gz_robot.launch.py` spawns one robot into it, once per robot:

```bash
ros2 launch gs_sensors_ros gz_world.launch.py model:=test_data/Crosslab_full \
    gs_frame_transform:=config/gs_frame_transforms/crosslab_full.json
ros2 launch gs_sensors_ros gz_robot.launch.py robot_name:=robot1 \
    front_profile:=config/camera_profiles/realsense_d435.yaml
ros2 launch gs_sensors_ros gz_robot.launch.py robot_name:=robot2 x:=1.0 y:=0.5 \
    front_profile:=config/camera_profiles/realsense_d435.yaml \
    rear_profile:=path/to/another_profile.yaml
```

| `gz_world.launch.py` | Default | Meaning |
|---|---|---|
| `model` | (required) | `.ply` or training output directory |
| `gs_frame_transform` | (identity) | World -> model frame JSON |
| `scene_options` | | Model-loading options, `'name=value ...'`, e.g. `scene_options:="opacity_threshold=0.05"` |
| `world_template` | `worlds/gs_world.sdf.in` | Your own template (keep its `@...@` fields) |
| `world_file` | | A ready-made world, started as is instead of the template (then leave `model`, `gs_frame_transform`, `scene_options`, `world_template`, `real_time_factor` unset) |
| `real_time_factor` | `1.0` | World RTF cap; `0` = as fast as possible (`timing` auto then picks sync) |
| `gui` | `false` | Gazebo GUI (shows the robots, not the splats). Without it gz-sim runs with `--headless-rendering`, for `overlay` cameras. With it, on a machine with NVIDIA's GLX library, gz-sim gets PRIME render offload (`__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia`, unless you set them) so a hybrid-graphics laptop renders on the NVIDIA GPU |
| `verbose` | `false` | gz-sim `-v 3`, so the plugin's load and `debug` messages show |

**`GZ_IP`.** The launch files start every gz process (gz-sim, the bridges,
the spawner) with `GZ_IP=127.0.0.1` unless `GZ_IP` is already set. Without
it gz-transport may advertise on any interface; on a machine with
disconnected Docker bridges `/clock` reached `gz topic` but not ROS for
30 s to minutes in 3 of 4 launches. For a simulation spread over several
machines, set `GZ_IP` yourself.

The world (`worlds/gs_world.sdf.in`, a template) is a flat floor plus the
plugin, plus the Sensors system and lighting for `overlay` cameras. The
floor is only for physics (collision, no visual): cameras never see it, the
splat model does all the pixels, so put the world's `z = 0` on the model's floor with
`gs_frame_transform` (below), or robots drive through or above it.

**Your own world** (e.g. with collision geometry for the model's walls):
pass it as `world_file:=` (also to `gz_camera.launch.py`). It needs the
`GsCameraSystem` `<plugin>` block (above), plus the Physics and
UserCommands systems for robots to move and be spawned. Write its
`<model>` and `<gs_frame_transform>` paths absolute: gz-sim 8 gives world
plugins no file path, so relative ones resolve against the directory gz-sim
was started in, then `GZ_SIM_RESOURCE_PATH`, not the world file's. For
`overlay` cameras see "Moving objects" (Sensors system, ambient light, no
visuals on the stand-in geometry, and optionally the ground split).

| `gz_robot.launch.py` | Default | Meaning |
|---|---|---|
| `robot_name` | `robot` | Model name, ROS namespace and TF frame prefix |
| `front_profile` | (required) | Front camera profile |
| `rear_profile` | | Rear-facing camera profile; empty = no rear camera |
| `x`, `y`, `z`, `yaw` | `0` | Spawn pose in the world |
| `timing`, `supersample`, `sensor_noise`, `debug` | `auto`, `2`, `true`, `false` | Camera options, both cameras |
| `overlay` | `false` | Other robots and spawned objects in the images ("Moving objects") |
| `robot_xacro` | `urdf/gs_robot.urdf.xacro` | Your own robot (it gets these arguments as xacro args) |
| `cameras` | front (+ rear) | gs_camera sensor names to bridge, for your own robot |
| `lidars` | | gz lidar topics under `/<robot>` to bridge as `LaserScan`, space-separated (e.g. `scan`) |
| `world_frame` | `gs_world` | Root frame above `<robot>/odom` (identity); empty = none |

The example robot is a diff-drive base with a camera on a 1.4 m mast (and
an optional rear-facing one at the same height). Only its caster is
frictionless; the body keeps Gazebo's default friction, so it doesn't drift
or wedge against scene geometry it touches. Per robot, all on sim time
(`/clock` comes from the world launch):

| Topic | Type | |
|---|---|---|
| `/<robot>/<camera>/image_raw` | `Image` `rgb8` | |
| `/<robot>/<camera>/depth/image_raw` | `Image` `16UC1` / `32FC1` | Per the profile |
| `/<robot>/<camera>/camera_info`, `.../depth/camera_info` | `CameraInfo` | Same message, twice |
| `/tf` | | `gs_world -> <robot>/odom -> <robot>/base_footprint -> <robot>/base_link -> <robot>/<camera>_link -> <robot>/<camera>_optical_frame` |
| `/<robot>/cmd_vel` (in), `/<robot>/odom`, `/<robot>/joint_states` | | |

**TurtleBot 4.** `urdf/gs_turtlebot4.urdf.xacro` is the standard
TurtleBot 4 with the official meshes, sensor poses and frame names (needs
`ros-jazzy-turtlebot4-description` and `ros-jazzy-irobot-create-description`).
Its OAK-D Pro color camera is a gs_camera
(`config/camera_profiles/oakd_pro.yaml`: pinhole from Luxonis's published
FOV, no per-unit calibration, noise-free depth). Its RPLIDAR A1 is a
Gazebo `gpu_lidar`, which sees only visuals: the world needs a visual for
its scene (gs2sdf's `world.sdf` has one), and since overlay cameras would
see that visual too, this robot has no `overlay`. The base is gz DiffDrive,
not the Create 3's own stack (no bumper, cliff, dock or IR sensors). The
camera is at the upstream height, ~0.34 m, well below a handheld capture's
~1.4 m, so expect splats seen from below their training views.

```bash
ros2 launch gs_sensors_ros gz_robot.launch.py robot_name:=tb1 \
    robot_xacro:=$(ros2 pkg prefix gs_sensors_ros)/share/gs_sensors_ros/urdf/gs_turtlebot4.urdf.xacro \
    front_profile:=config/camera_profiles/oakd_pro.yaml \
    cameras:=oakd_rgb_camera lidars:=scan
```

Topics `/tb1/oakd_rgb_camera/...` as above, `/tb1/scan` (`LaserScan`,
frame `tb1/rplidar_link`, 5.5 Hz: Slamtec's typical scan rate; xacro arg
`lidar_rate`).

**Clearpath Husky.** `urdf/gs_husky.urdf.xacro` is Clearpath's A200 (base,
wheels, top plate, bumpers, 510 mm sensor arch; needs
`ros-jazzy-clearpath-platform-description`) with a RealSense D435 on the
arch (`realsense2_description`'s model and nominal frames) as a gs_camera,
and optionally a second one facing backwards: cameras at ~0.88 m, between
the TurtleBot 4's 0.34 m and a handheld capture's ~1.4 m. Gazebo DiffDrive
over the four wheels (skid steer), ground-truth odometry, no LiDAR, so
`overlay` works. Its cameras are `front_camera` / `rear_camera` like the
example robot's, so the default bridging and `gz_nav2.launch.py` need no
extra arguments:

```bash
ros2 launch gs_sensors_ros gz_robot.launch.py robot_name:=husky1 \
    robot_xacro:=$(ros2 pkg prefix gs_sensors_ros)/share/gs_sensors_ros/urdf/gs_husky.urdf.xacro \
    front_profile:=config/camera_profiles/realsense_d435.yaml
```

`odom` is ground truth (gz-sim's OdometryPublisher): the world frame, with
no drift. So the launch file also publishes an identity `gs_world ->
<robot>/odom`, putting every robot under one root (RViz fixed frame
`gs_world`). With a localization stack publishing `map -> odom`, set
`world_frame:=""` to drop it. The links come from
`robot_state_publisher` (with `frame_prefix`), the optical frames included,
so no static transform is needed. Images are stamped with the sim time the
frame is due at, and odom TF comes from the same sim clock, so a TF lookup
at an image's stamp gives the pose it was rendered at (in `async` mode too:
the pose is captured when the frame is due).

**Depth encoding.** `ros_gz_bridge` labels 16-bit depth `mono16`, not
`16UC1`; same bytes (uint16 mm). `depth_image_proc` accepts both, other
consumers may not, so the launch file runs a small `depth_relabel` node
(`depth/image_gz` -> `depth/image_raw`, `mono16` -> `16UC1`) that also
republishes `camera_info` as `depth/camera_info`. That second topic matters:
image_transport subscribers look for the camera_info next to the image, so
`depth_image_proc` waits forever on `depth/camera_info` otherwise. Point
cloud:

```bash
ros2 run depth_image_proc point_cloud_xyz_node --ros-args -p use_sim_time:=true \
    -r image_rect:=/robot/front_camera/depth/image_raw \
    -r camera_info:=/robot/front_camera/depth/camera_info \
    -r points:=/robot/front_camera/points
```

With a distorted profile, rectify RGB with `image_proc`'s `rectify_node`
(`-r image:=/robot/front_camera/image_raw -r camera_info:=/robot/front_camera/camera_info`). Depth
is rendered with the same lens (it is one camera, unlike a real D435's
separate depth imager), so `point_cloud_xyz_node` expects it rectified too.

**Without the launch files**, bridge by hand; per camera:

```bash
ros2 run ros_gz_bridge parameter_bridge \
    /front_cam/image@sensor_msgs/msg/Image[gz.msgs.Image \
    /front_cam/depth_image@sensor_msgs/msg/Image[gz.msgs.Image \
    /front_cam/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo \
    /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock
```

plus the robot's TF (robot_state_publisher + an odometry source, as
`gz_robot.launch.py` does) and `depth_relabel` if you want `16UC1`.

**World <-> model frame.** `config/gs_frame_transforms/crosslab_full.json`
was fitted for the Crosslab test model: its training frame has -z up, so
the transform puts world `z = 0` on a plane fitted to the model's floor
(world z up along the floor normal, x along the model's x projected on the
floor). Scale is 1, i.e. the model is taken as metric: the training cameras
then sit 1.43-1.47 m above the floor, a plausible handheld height, but no
real measurement backs it. For another model do the same: fit the floor,
and take the scale from a known distance (`docs/coordinate_frames.md` has
the JSON format).

### Nav2 example

`gz_nav2.launch.py` drives a robot of a running world (`gz_camera.launch.py`)
with Nav2, without a map: odom is ground truth, the costmaps roll in
`gs_world` and see obstacles only through the rendered depth camera. Set
goals with RViz's "2D Goal Pose".

```bash
ros2 launch gs_sensors_ros gz_nav2.launch.py    # rviz:=false, robot_name:=..., camera:=...
```

It needs Nav2 (`nav2_controller`, `nav2_planner`, `nav2_behaviors`,
`nav2_bt_navigator`, `nav2_lifecycle_manager`, DWB, NavFn), `image_proc`,
`depth_image_proc` and `rviz2`. They are not dependencies of the package;
install them for this example (`sudo apt install ros-jazzy-navigation2`).

| Argument | Default | Meaning |
|---|---|---|
| `robot_name`, `camera` | `robot`, `front_camera` | Which robot and which of its cameras feeds the costmaps |
| `world_frame` | `gs_world` | Costmap global frame (`gz_robot.launch.py`'s `world_frame`) |
| `decimation` | `4` | Depth decimation for Nav2's cloud, both axes |
| `cloud` | `true` | Colored cloud `<camera>/points` for RViz |
| `cloud_decimation` | `2` | Its decimation, both axes; `1` = full resolution |
| `robot_radius` | `0.3` | Costmap robot radius (m), used when `footprint` is empty |
| `footprint` | empty | Costmap footprint polygon in `<robot>/base_footprint`, e.g. `"[[0.5,0.3],[0.5,-0.3],[-0.5,-0.3],[-0.5,0.3]]"`; empty = the `robot_radius` circle |
| `rviz` | `true` | Start RViz (`config/nav2/nav2.rviz.in`) |
| `params_template` | `config/nav2/nav2_params.yaml.in` | Your own Nav2 params; `@ROBOT@`, `@CAMERA@`, `@WORLD_FRAME@`, `@ROBOT_RADIUS@`, `@FOOTPRINT@` are filled in |

The defaults fit the example robot (0.5 x 0.4 m body, 0.5 m across the
wheels). The other example robots, with their sizes from the vendors'
descriptions:

```bash
# TurtleBot 4: Create 3 bumper reaches 0.178 m from the centre (irobot_create_description)
ros2 launch gs_sensors_ros gz_nav2.launch.py robot_name:=tb1 camera:=oakd_rgb_camera robot_radius:=0.18
# Husky: A200 base 0.987 m long, 0.67 m across the wheels (clearpath_platform_description;
# Clearpath's published 990 x 670 mm)
ros2 launch gs_sensors_ros gz_nav2.launch.py robot_name:=husky1 \
    footprint:="[[0.494,0.335],[0.494,-0.335],[-0.494,-0.335],[-0.494,0.335]]"
```

**Keep big messages away from slow readers.** With CycloneDDS (this
machine's RMW), a subscriber that takes longer per message than the
publish period slows the publisher down for every subscriber, reliable or
best-effort, and larger messages make it worse. A synthetic 640x480 cloud
(9.8 MB) at 30 Hz drops to 5 Hz for every reader as soon as one reader
needs 200 ms per message; at 160x120 it stays at 30 Hz. Raising CycloneDDS's
writer cache watermark (`WhcHigh`) or socket buffer sizes made no
difference. Fast DDS doesn't do this, but in the full setup the load just
moved elsewhere (RViz drew the full cloud at 22 Hz, RGB fell to 13 Hz).
Measured with RViz open, demo + this launch, Hz:

| RViz | `points` | `points_nav` | RGB |
|---|---|---|---|
| full cloud + image panels | 4.2 | 20.9 | 21.2 |
| 4x4 cloud + image panels | 21.7 | 20.7 | 21.5 |
| full cloud, no image panels | 5.3 | 30.4 | 30.4 |
| 2x2 cloud, no image panels (default) | 11-17 | 30.4 | 30.3 |
| 4x4 cloud, no image panels | 30.4 | 30.4 | 30.4 |

So the defaults keep the camera at its rate:
- Nav2's costmaps get the depth image decimated 4x4 (`crop_decimate_node`
  -> `point_cloud_xyz_node`, `<camera>/points_nav`). With the full cloud
  they read at 2 Hz, the control loop missed its rate and goals stalled.
- RViz's colored cloud is 2x2-decimated (`cloud_decimation`). Its own rate
  varies (11-17 Hz), but it no longer slows anything else.
- RViz's RGB and depth panels are in the config but disabled: with them on,
  every camera topic falls to ~21 Hz.

Obstacles count from 0.1 m up (`min_obstacle_height`; the example robot's
body is 0.05-0.15 m high). In the 5 M Crosslab scan a Husky passed a
parked example robot 0.71 m clear at 0.1 and pushed it 0.96 m aside at
0.2, and 0.1 marked no floor fuzz as obstacles on two lanes.

Limits: one robot per launch (Nav2's nodes and topics are not namespaced).
The example camera, level at 1.4 m, sees no floor nearer than ~3.7 m, so
low obstacles close to the robot can be missed, whatever the threshold: a
parked example robot first seen 2 m ahead was only its mast to Nav2, and
was pushed aside (the Husky's camera at 0.88 m, floor from ~1.6 m,
passed it 0.7 m clear). Tilt the camera down or mount it lower for
close-range obstacles. The Gazebo world has only
a floor, so nothing stops the robot at a wall of the splat model except
what the depth camera sees.

### Dev test world

`gs_sensors_gz/worlds/dev_test.sdf` (not installed: its paths point into
this repo, the model relative to the repo root) puts one camera, with non-trivial model and sensor rotations, on
Crosslab_full training camera 60, with `<debug>` on. From the repo root:

```bash
gz sim -s -r gs_sensors_gz/worlds/dev_test.sdf
```

To compare with phase 1, bridge `/front_cam/optical_pose` as
`geometry_msgs/msg/PoseStamped` and run the camera node with
`ground_truth_topic:=/front_cam/optical_pose`: with `sensor_noise` off on
both, their images are byte-identical.

Limits: dynamic actors don't appear in the render (the splat model is a
static twin), Gazebo Harmonic only so far, camera only (LiDAR is parked).

## Running the LiDAR debug node

> **Outdated.** The LiDAR branch is parked pending research and still uses
> the GS-LiDAR fork's kernel. The instructions below reflect its 2026-07
> state.

```bash
ros2 launch gs_sensors_ros lidar_debug.launch.py \
    checkpoint_path:=/path/to/ckpt/chkpnt30000.pth \
    raydrop_prior_path:=/path/to/ckpt/lidar_raydrop_prior_chkpnt30000.pth \
    refine_unet_path:=/path/to/ckpt/refine.pth \
    lidar_profile:=config/lidar_profiles/crosslab_vlp16.yaml \
    gs_frame_transform:=/path/to/gs_frame_transform.json
```

`checkpoint_path` and `raydrop_prior_path` are always required and always paired to the same
training iteration (a `chkpnt<N>.pth` from one run doesn't match a `lidar_raydrop_prior_chkpnt<M>.pth`
from another). `refine_unet_path` is optional but strongly recommended -- see `CLAUDE.md`'s
"LiDAR branch" section for why skipping it changes the published point cloud's density/noise
characteristics, not just a minor quality knob.

**`gs_frame_transform` is effectively required for any checkpoint whose training pipeline
recentered/rescaled poses (GS-LiDAR's own `transform_poses_pca` always does, unless a training
run explicitly disabled it)** -- leaving it unset silently falls back to identity (scale 1.0),
which is almost never the checkpoint's real scale (`Crosslab_lidar`'s is `0.1`) and produces a
point cloud that's the wrong size by that exact factor, not an error. For `Crosslab_lidar`, the
correct file already exists at `test_data/Crosslab_lidar/gs_frame_transform.json` (built by
composing `axis_fix.json` + `transform_poses_pca.npz`, the same way `scripts/validate_lidar.py`'s
`load_combined_transform()` does -- regenerate the same way for a different checkpoint that
doesn't already have one saved).

Publishes, under the node's namespace: `points` (`sensor_msgs/PointCloud2`, xyz + intensity,
in the LiDAR's own frame -- see `CLAUDE.md` for why no world-frame reprojection happens here).

### Launch arguments

| Argument | Default | Meaning |
|---|---|---|
| `checkpoint_path` | *(required)* | Path to `ckpt/chkpnt<N>.pth` |
| `raydrop_prior_path` | *(required)* | Path to the matching `ckpt/lidar_raydrop_prior_chkpnt<N>.pth` |
| `refine_unet_path` | `""` (off) | Path to `ckpt/refine.pth`. Off publishes the raw kernel raydrop mask -- GS-LiDAR's own eval never runs without this stage |
| `lidar_profile` | *(required)* | Path to a `lidar_profiles/*.yaml` -- `vfov`/`hfov`/`hw` must match what the checkpoint actually trained at, see `gs_sensor_core/lidar_profiles/schema.py` |
| `gs_frame_transform` | `""` (identity) | Path to a `gs_T_world` JSON, same format as the camera branch's |
| `opacity_threshold` | `0.0` (off) | Permanently drops splats at/under this activated opacity at load time -- a real, unconditional win unlike the culling knob below: `0.01` removes ~2% of `Crosslab_lidar`'s splats (already contributing nothing) for a real ~38-60% render-time reduction with bit-identical QA metrics. **Don't reuse the camera branch's own `0.05` default without checking** -- for this checkpoint it costs a real ~20-30% `range_MAE` increase, see `TODO.md` |
| `dynamic` | `false` | Apply GS-LiDAR's time-varying opacity/prefilter gate (`pipe.dynamic`). Off matches every trained model available so far |
| `raydrop_threshold` | `0.5` | Raydrop probability above which a range reading is dropped before publishing |
| `range_noise_stddev_m` | `0.0` (off) | Synthetic per-frame Gaussian noise stddev added to each valid range reading, in meters, before unprojection -- radial (matches how real accuracy specs like a VLP-16's "+/-3cm" are quoted), not isotropic 3D jitter. The trained field is otherwise smooth/deterministic; see `gs_sensor_core/render/lidar/pipeline.py`'s `LidarRasterizer` docstring |
| `intensity_noise_stddev` | `0.0` (off) | Synthetic per-frame Gaussian noise stddev added to each point's intensity ([0,1]) |
| `culling_enabled` | `false` | Octree-based vertical-FOV-band broad phase -- **not** camera-style frustum culling (a panoramic pose already covers the full 360° azimuth). Defaults off: measured as a net *loss* at conservative settings on the real test model (cull+gather overhead isn't paid for by how little a room-scale capture excludes). The angular-size LOD option that went with it was removed together with the library's LOD API. See `TODO.md`'s "LiDAR branch" section before enabling. Has no effect until `build_index:=true` is run at least once regardless |
| `culling_margin_deg` | `5.0` | Conservative buffer added to the vertical-FOV-band broad-phase test, degrees |
| `build_index` | `false` | Build (and cache under `<checkpoint_dir>/.gsplat2d_rendering/`) the octree index if none exists yet -- one-time cost |
| `leaf_max` | `5000` | Max points per octree leaf |
| `pose_source` | `ground_truth` | `ground_truth` (Gazebo bridge `PoseStamped`) or `tf` |
| `ground_truth_topic` | `pose` | Topic for the `ground_truth` pose source |
| `world_frame` | `world` | TF world frame, used by the `tf` pose source |
| `lidar_frame` | `""` (defaults to the profile's `frame_id`) | TF LiDAR frame |
| `debug` | `false` | Print rendered splat / returned point count, render time, and pose age, once per second |
| `enable_profiling` | `false` | Per-stage render timing breakdown added to the `debug` log line |

LiDAR profiles are plain YAML (`vfov`, `hfov`, `hw`, `frame_id`, `update_rate`, `scale_factor`,
`beam_count`) -- `vfov`/`hfov`/`hw` come straight from the checkpoint's own training config
(not free choices), `frame_id`/`update_rate`/`beam_count` are real-sensor-facing values that
need your input (not recoverable from a checkpoint). `crosslab_vlp16.yaml`'s values for those three are best-effort defaults for a real
VLP-16 (10 Hz, 16 channels) -- confirm against your actual driver before trusting them downstream.

### Validating against real ground truth

`test_data/gs_lidar_source/qa/` has real ground-truth range/intensity panoramas (3 known
frames) and an accumulated point cloud from the actual trajectory `test_data/Crosslab_lidar`
trained from:

```bash
python3 scripts/validate_lidar.py
python3 scripts/validate_lidar.py --dump-accumulated-cloud /tmp/accumulated.ply  # slower, all 456 frames
```

Needs the vendored `diff-gaussian-rasterization-2d` kernel to actually build -- see the CUDA
toolchain note in Setup and `TODO.md`.

## Diagnosing performance / smoothness problems

- `debug:=true` -- rendered/total splat count, render time, and pose age, once per second.
- `debug:=true enable_profiling:=true` -- adds a per-stage timing breakdown to that log
  line. Costs real time itself (forces a GPU sync per stage), so leave it off except when
  actively diagnosing.
- `debug_view:=true` -- opens a local window showing exactly what this node rendered,
  independent of RViz/rqt/ROS transport. If that window is smooth while RViz isn't, the
  problem is downstream of this node, not in it.

The per-splat culling knobs this node used to expose (narrow-phase frustum test,
screen-size culling) were removed: the library deprecated them since they cost time without
saving rasterizer work. The two changes that *did* measure as clear, unconditional wins aren't
flags at all: gathering raw tensors by contiguous octree-leaf slices, and genuine (not
round-tripped) float16 storage at `compression_level >= 1`. The gsplat2d-rendering update
that replaced the Inria kernel with the library's own rasterizer reports 2.7-3.6x faster
rasterization at 52-57 dB PSNR parity (see its `docs/rasterizer.md`), and its later
performance passes (through `b9e3cdf`) roughly halved that again. On this project's 7.19M-splat
test model a 640x480 D435 frame renders in a few ms, full or culled. Culled renders now match
full ones: earlier versions dropped large splats centred just outside the view. At the one
pose measured, culling no longer beats rendering everything (see `TODO.md`).

## Testing without Gazebo: `test_package`

Lives at `test_env/test_package/` (a colcon package name, `test_package`, is what
`colcon build`/`ros2 launch` actually reference -- its source directory location doesn't
matter to either). Two ways to drive the camera without Gazebo running, both usable together
with `camera_debug_node` in one launch command (`launch_camera:=true`,
the default) or standalone (`launch_camera:=false run_clock:=false`
against a `camera_debug_node`/Gazebo you're already running).

**Interactive** (`teleop_camera_test.launch.py`), driven by `teleop_twist_keyboard`:

```bash
ros2 launch test_package teleop_camera_test.launch.py \
    ply_path:=/path/to/point_cloud/iteration_30000/point_cloud.ply \
    camera_profile:=config/camera_profiles/realsense_d435.yaml
# in a second terminal:
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

**Scripted** (`moving_camera_test.launch.py`), an unattended oscillating dolly, same arguments.

Both start at an arbitrary point in the model's own coordinate frame
(`base_x/y/z`, default `0,0,3`) -- if the render comes out all black
(`camera_debug_node` also logs "0 splats rendered" when this happens),
pass a real in-scene position from that model's own `cameras.json`:

```bash
... base_x:=10.24 base_y:=0.76 base_z:=-2.48
```

`look_direction` (`+x`/`-x`/`+y`/`-y`/`+z`/`-z`, default `+x`) sets which way
the camera faces (and, since motion is always relative to view direction,
which way it moves); `world_up` (default `+z`) must match whichever axis is
actually "up" for the model at hand -- this varies per reconstruction. See
`test_env/test_package/directions.py` and `test_env/test_package/*_pose_publisher.py` module
docstrings for the full convention, and `moving_camera_pose_publisher` also
accepts an exact `qx/qy/qz/qw` (via `look_direction:=""`) for a real
training-view orientation instead.

The LiDAR branch has the same two harnesses (`teleop_lidar_test.launch.py` /
`moving_lidar_test.launch.py`), paired with `lidar_debug_node` instead
(`launch_lidar:=true`, the default):

```bash
ros2 launch test_package teleop_lidar_test.launch.py \
    config_file:=test_env/test_package/config/crosslab_lidar.yaml
# in a second terminal:
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

`config_file` loads a YAML file of launch-argument defaults (`test_env/test_package/config/
crosslab_lidar.yaml` has `checkpoint_path`/`raydrop_prior_path`/`refine_unet_path`/
`lidar_profile`/`gs_frame_transform`/`debug` filled in for `Crosslab_lidar`, plus
`range_noise_stddev_m`/`intensity_noise_stddev` both defaulted to `0.02` -- a real VLP-16's
quoted "+/-3cm typical" range accuracy, read as a 1-sigma stddev) -- an explicit `key:=value` on
the command line still overrides whatever the config file set, same precedence as any other
launch-argument default (e.g. `... range_noise_stddev_m:=0.0` to compare against the noise-free
render). Same mechanism on `moving_lidar_test.launch.py`. Without a config file, pass the same
paths individually (see either launch file's module docstring) -- **don't skip
`gs_frame_transform`** either way: without it the published cloud is silently 10x too small
(identity-scale fallback vs. this checkpoint's real `0.1`), not obviously broken, just the wrong
size relative to the room.

Both LiDAR harnesses also publish a `pose_marker` (`visualization_msgs/MarkerArray`, in the
LiDAR's own frame) -- a yellow sphere at the sensor's position and a red arrow along its
forward-pass boresight direction. Add a MarkerArray display on `/lidar/pose_marker` in RViz
(needs `publish_tf:=true`, the default) to see where the simulated sensor actually is and which
way it's facing.

Needs the vendored `diff-gaussian-rasterization-2d` kernel built (see the CUDA toolchain
note in Setup and `test_env/docker/`) -- run it inside `test_env/docker`'s container if the
host `nvcc` can't target your GPU. Default base pose is `0,0,0` (a real in-scene position for
`Crosslab_lidar`, unlike the camera harness's arbitrary default -- see
`teleop_lidar_pose_publisher.py`'s docstring if it needs to change for a different checkpoint).
Same `look_direction`/`world_up` convention as the camera harness; the published pose still
needs a defined "forward" even though the sensor is omnidirectional, since GS-LiDAR's
panoramic render always splits into a forward-centered pass and its opposing backward pass.
Watch results with `ros2 topic hz /lidar/points`, `ros2 topic echo /lidar/points --field header`,
or an RViz `PointCloud2` display on `/lidar/points` (`test_env/docker`'s container has X11-
passthrough `rviz2` -- see its README).

