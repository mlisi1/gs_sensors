// A gz-sensors custom sensor (<sensor type="custom" gz:type="gs_camera">)
// that renders from a Gaussian-splat model and publishes on gz-transport.
// Deliberately a plain gz::sensors::Sensor, not a CameraSensor: this
// renderer never touches Ogre2 (see CLAUDE.md "Phase 2").
#ifndef GS_SENSORS_GZ_GSCAMERASENSOR_HH_
#define GS_SENSORS_GZ_GSCAMERASENSOR_HH_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>

#include <gz/math/Pose3.hh>
#include <gz/sensors/Sensor.hh>
#include <gz/transport/Node.hh>

#include "GsCameraBackend.hh"
#include "GsCameraConfig.hh"
#include "RenderWorker.hh"

namespace gs_sensors_gz
{
/// \brief The gz:type of this sensor.
inline constexpr const char *kGsCameraType = "gs_camera";

class GsCameraSensor : public gz::sensors::Sensor
{
public:
  // Expose the base class's rate-gated Update(now, force) next to our
  // override of Update(now).
  using gz::sensors::Sensor::Update;

  ~GsCameraSensor() override;

  bool Load(const sdf::Sensor &_sdf) override;

  /// \brief Render and publish one frame stamped _now (sync), or hand it
  /// to the worker (async). Called by the base class only when the sensor
  /// is due (update_rate).
  bool Update(const std::chrono::steady_clock::duration &_now) override;

  /// \brief Render twice at the current pose and discard the frames: the
  /// first renders pay CUDA/torch JIT (70-150 ms), so do it before the
  /// world steps.
  void WarmUp();

  /// \brief Sim time of the latest step, for async latency in the logs.
  void SetSimTime(const std::chrono::steady_clock::duration &_now);

  /// \brief World pose of the Gazebo sensor frame (x forward, z up) for
  /// the next Update(). Converted to the optical frame in Update().
  void SetWorldPose(const gz::math::Pose3d &_pose);

  const GsCameraConfig &Config() const { return this->config; }

private:
  using Duration = std::chrono::steady_clock::duration;
  using WallClock = std::chrono::steady_clock;

  /// \brief Render at _opticalPose and publish stamped _stamp. Runs on the
  /// PostUpdate thread (sync) or the worker (async), never both.
  bool RenderAndPublish(const gz::math::Pose3d &_opticalPose,
                        const Duration &_stamp, WallClock::time_point _due);

  /// \brief Debug log (once a second) and over-budget warning.
  void ReportTiming(const Duration &_stamp, double _updateSeconds,
                    WallClock::time_point _due);

  GsCameraConfig config;
  std::unique_ptr<GsCameraBackend> backend;
  GsFrame frame;
  /// Header frame_id: <gz_frame_id> if set, else the profile's frame_id.
  std::string opticalFrameId;
  gz::math::Pose3d worldPose;

  gz::transport::Node node;
  gz::transport::Node::Publisher imagePub;
  gz::transport::Node::Publisher depthPub;
  gz::transport::Node::Publisher infoPub;
  /// Only advertised with <debug>true</debug>.
  gz::transport::Node::Publisher opticalPosePub;

  /// Sim time of the latest step, written by PostUpdate, read by the worker.
  std::atomic<int64_t> latestSimNs{0};
  /// Frames dropped in async mode since the last debug log.
  std::atomic<uint64_t> dropped{0};
  WallClock::time_point lastDebugLog;
  WallClock::time_point lastBudgetWarning;

  /// Async only, started on the first Update(); destroyed first (declared
  /// last) so no job outlives the members it uses.
  std::unique_ptr<RenderWorker> worker;
};

}  // namespace gs_sensors_gz

#endif
