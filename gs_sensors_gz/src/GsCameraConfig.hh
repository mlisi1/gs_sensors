// The <gz:gs_camera> SDF block of a gs_camera sensor, parsed and validated.
#ifndef GS_SENSORS_GZ_GSCAMERACONFIG_HH_
#define GS_SENSORS_GZ_GSCAMERACONFIG_HH_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <sdf/Element.hh>

namespace gs_sensors_gz
{
/// \brief When a frame is rendered relative to the physics step.
enum class TimingMode
{
  /// The default: async while the world runs capped at real time or slower
  /// (0 < real_time_factor <= 1), sync otherwise (uncapped / faster than
  /// real time, where async frames would lag the simulation by seconds).
  /// Follows runtime changes of the cap.
  kAuto,
  /// Render inside PostUpdate; the step waits. Deterministic.
  kSync,
  /// Render on a worker thread, stamped with the step's sim time.
  /// Physics never waits; a frame due while one renders is dropped.
  kAsync,
};

/// Options as (element name, text), in SDF order. gs_sensor_core converts
/// and validates them (CameraSensorOptions.from_strings).
using OptionList = std::vector<std::pair<std::string, std::string>>;

/// <python_threads> when unset. With 3 cameras in the 5 M Crosslab world:
/// +11-12% frames in total for ~0.9 GB more VRAM; one camera uses one
/// thread only, so it costs nothing there (docs/phase2_plan.md).
constexpr unsigned int kDefaultPythonThreads = 3;

/// \brief The scene, from the GsCameraSystem <plugin> block in the world:
/// the model every gs_camera in the world renders.
struct GsSceneConfig
{
  /// Trained model: a PLY file or a directory the library resolves.
  std::string model;
  /// Optional GS-training-frame <-> world Sim(3) JSON. Empty = identity.
  std::string gsFrameTransform;
  /// Model loading options (opacity_threshold, culling_enabled, ...).
  OptionList options;
  /// <python_threads>: Python threads rendering (each on its own CUDA
  /// stream, each camera pinned to one), so cameras' renders overlap.
  /// 1 = one at a time.
  unsigned int pythonThreads{kDefaultPythonThreads};
};

/// \brief Settings from a sensor's <gz:gs_camera>. The plugin reads the
/// profile, timing and debug; every other child element is a camera option.
struct GsCameraConfig
{
  /// Camera profile YAML (config/camera_profiles/*.yaml).
  std::string profile;
  /// Header frame_id; empty = <gz_frame_id> if set, else the profile's.
  std::string frameId;
  /// Render options (supersample, sensor_noise, opacity_threshold, ...)
  /// as (element name, text), in SDF order.
  OptionList renderOptions;
  TimingMode timing{TimingMode::kAuto};
  /// Debug output: <topic>/optical_pose and a timing log once a second.
  bool debug{false};
  /// <overlay>: also render what the splat model doesn't contain (robots,
  /// actors, spawned objects) with a plain Ogre2 rgbd_camera the system
  /// creates on the same link, and merge it in by depth.
  bool overlay{false};
  /// <overlay_timeout_ms>: how long an async render waits for the overlay
  /// frame with its own stamp before using the newest older one. Sync
  /// renders never wait (that frame can't arrive while the step is blocked).
  double overlayTimeoutMs{100.0};
};

/// \brief The custom element name inside <sensor type="custom">.
inline constexpr const char *kGsCameraElement = "gz:gs_camera";

/// \brief Parse <gz:gs_camera> from a sensor element. Relative paths are
/// resolved against the directory of the SDF file that declared them.
/// Logs every problem with gzerr and returns nullopt on any of them.
std::optional<GsCameraConfig> ParseGsCameraConfig(
    const sdf::ElementPtr &_sensorElem, const std::string &_sensorName);

/// \brief Parse the GsCameraSystem <plugin> block. Relative paths resolve
/// against the world file. Logs every problem; nullopt on any of them.
std::optional<GsSceneConfig> ParseGsSceneConfig(
    const sdf::ElementPtr &_pluginElem);

}  // namespace gs_sensors_gz

#endif
