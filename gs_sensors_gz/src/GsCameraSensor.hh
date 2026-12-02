// A gz-sensors custom sensor (<sensor type="custom" gz:type="gs_camera">)
// that renders from a Gaussian-splat model and publishes on gz-transport.
// Deliberately a plain gz::sensors::Sensor, not a CameraSensor: this
// renderer never touches Ogre2 (see CLAUDE.md "Phase 2").
#ifndef GS_SENSORS_GZ_GSCAMERASENSOR_HH_
#define GS_SENSORS_GZ_GSCAMERASENSOR_HH_

#include <chrono>
#include <memory>

#include <gz/math/Pose3.hh>
#include <gz/sensors/Sensor.hh>
#include <gz/transport/Node.hh>

#include "GsCameraBackend.hh"
#include "GsCameraConfig.hh"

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

  bool Load(const sdf::Sensor &_sdf) override;

  /// \brief Render and publish one frame stamped _now. Called by the base
  /// class only when the sensor is due (update_rate).
  bool Update(const std::chrono::steady_clock::duration &_now) override;

  /// \brief World pose of the Gazebo sensor frame (x forward, z up) for
  /// the next Update(). Converted to the optical frame in Update().
  void SetWorldPose(const gz::math::Pose3d &_pose);

  const GsCameraConfig &Config() const { return this->config; }

private:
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
};

}  // namespace gs_sensors_gz

#endif
