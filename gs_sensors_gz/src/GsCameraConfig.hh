// The <gz:gs_camera> SDF block of a gs_camera sensor, parsed and validated.
#ifndef GS_SENSORS_GZ_GSCAMERACONFIG_HH_
#define GS_SENSORS_GZ_GSCAMERACONFIG_HH_

#include <cstdint>
#include <optional>
#include <string>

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

/// \brief Settings from <gz:gs_camera>. Mirrors the phase-1 node's params.
struct GsCameraConfig
{
  /// Trained model: a PLY file or a directory the library resolves.
  std::string model;
  /// Camera profile YAML (config/camera_profiles/*.yaml).
  std::string profile;
  /// Optional GS-training-frame <-> world Sim(3) JSON. Empty = identity.
  std::string gsFrameTransform;
  /// Supersampling factor per axis (phase-1 default 2).
  int supersample{2};
  /// Apply the profile's depth_noise / rgb_noise sections.
  bool sensorNoise{true};
  /// Noise RNG seed; negative = nondeterministic.
  int64_t noiseSeed{-1};
  /// "16UC1" or "32FC1"; empty = the profile's depth_encoding.
  std::string depthEncoding;
  TimingMode timing{TimingMode::kAuto};
  /// Debug output: <topic>/optical_pose and a timing log once a second.
  bool debug{false};
};

/// \brief The custom element name inside <sensor type="custom">.
inline constexpr const char *kGsCameraElement = "gz:gs_camera";

/// \brief Parse <gz:gs_camera> from a sensor element. Relative paths are
/// resolved against the directory of the SDF file that declared them.
/// Logs every problem with gzerr and returns nullopt on any of them.
std::optional<GsCameraConfig> ParseGsCameraConfig(
    const sdf::ElementPtr &_sensorElem, const std::string &_sensorName);

}  // namespace gs_sensors_gz

#endif
