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
#include "OverlaySource.hh"
#include "PythonScene.hh"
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

  /// \brief The world's scene this camera renders. Set before Load().
  void SetScene(std::shared_ptr<PythonScene> _scene);

  bool Load(const sdf::Sensor &_sdf) override;

  /// \brief Hand one frame stamped _now to the worker. Called by the base
  /// class only when the sensor is due (update_rate). Sync: the caller must
  /// call FinishSync() before the step ends (so several sync cameras render
  /// at once); async: the frame lands later, or is dropped if busy.
  bool Update(const std::chrono::steady_clock::duration &_now) override;

  /// \brief Wait for this step's sync frame, if any, to be published.
  /// Never waits for an async frame.
  void FinishSync();

  /// \brief Render twice at the current pose and discard the frames: the
  /// first renders pay CUDA/torch JIT (70-150 ms), so do it before the
  /// world steps.
  void WarmUp();

  /// \brief Sim time of the latest step, for async latency in the logs.
  void SetSimTime(const std::chrono::steady_clock::duration &_now);

  /// \brief The world's current real_time_factor cap (0 = uncapped), which
  /// <timing>auto</timing> resolves against every step.
  void SetRealTimeFactor(double _rtf);

  /// \brief World pose of the Gazebo sensor frame (x forward, z up) for
  /// the next Update(). Converted to the optical frame in Update().
  void SetWorldPose(const gz::math::Pose3d &_pose);

  const GsCameraConfig &Config() const { return this->config; }

  /// \brief The camera the backend renders (profile + splat canvas).
  const CameraModel &Camera() const { return this->backend->Camera(); }

  /// \brief Topic of this sensor's overlay rgbd_camera (with <overlay>).
  std::string OverlayTopic() const { return this->Topic() + "/overlay"; }

  /// \brief Start merging the overlay camera's frames into renders.
  void EnableOverlay();

private:
  using Duration = std::chrono::steady_clock::duration;
  using WallClock = std::chrono::steady_clock;

  /// \brief Render at _opticalPose and publish stamped _stamp. Runs on the
  /// worker, one frame at a time.
  bool RenderAndPublish(const gz::math::Pose3d &_opticalPose,
                        const Duration &_stamp, WallClock::time_point _due,
                        bool _async);

  /// \brief Debug log (once a second) and over-budget warning.
  void ReportTiming(const Duration &_stamp, double _updateSeconds,
                    WallClock::time_point _due, bool _async);

  /// \brief The mode this step renders in (resolves kAuto).
  TimingMode EffectiveTiming() const;

  /// \brief Always-on warning when async drops more than 5% of frames.
  void CountDueFrame(bool _dropped);

  GsCameraConfig config;
  std::shared_ptr<PythonScene> scene;
  std::unique_ptr<GsCameraBackend> backend;
  GsFrame frame;
  /// Header frame_id: <frame_id>, else <gz_frame_id>, else the profile's.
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
  double realTimeFactor{1.0};
  /// Last resolved mode, to log auto switches; kAuto = none yet.
  TimingMode lastTiming{TimingMode::kAuto};
  /// Drop-warning window (PostUpdate thread only).
  WallClock::time_point dropWindowStart;
  uint64_t dueInWindow{0};
  uint64_t droppedInWindow{0};
  WallClock::time_point lastBudgetWarning;

  /// With <overlay>: the overlay camera's frames, and the one in use.
  std::unique_ptr<OverlaySource> overlay;
  OverlayFrame overlayFrame;
  /// Overlay matches since the last debug log: exact stamp, older, none.
  std::atomic<uint64_t> overlayExact{0}, overlayOlder{0}, overlayNone{0};
  WallClock::time_point lastOverlayWarning;
  WallClock::time_point lastOverlaySeen{WallClock::now()};
  bool overlaySeenOnce{false};

  /// A sync frame was handed to the worker this step (PostUpdate thread).
  bool syncInFlight{false};

  /// Started on the first Update(); destroyed first (declared last) so no
  /// job outlives the members it uses.
  std::unique_ptr<RenderWorker> worker;
};

}  // namespace gs_sensors_gz

#endif
