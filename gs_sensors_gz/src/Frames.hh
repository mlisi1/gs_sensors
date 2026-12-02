// Gazebo sensor frame -> camera optical frame. The one place this rotation
// lives; see docs/coordinate_frames.md "Gazebo sensor frame".
#ifndef GS_SENSORS_GZ_FRAMES_HH_
#define GS_SENSORS_GZ_FRAMES_HH_

#include <gz/math/Pose3.hh>
#include <gz/math/Quaternion.hh>

namespace gs_sensors_gz
{
/// \brief Optical frame (REP 103: x right, y down, z forward) expressed in
/// the Gazebo sensor frame (x forward, y left, z up): columns are
/// right = -y, down = -z, forward = +x. Same as phase 1's
/// test_package directions.py::body_to_optical_quat and the usual
/// camera_link -> camera_optical_frame rpy (-pi/2, 0, -pi/2).
inline const gz::math::Pose3d &SensorToOptical()
{
  // Quaterniond takes (w, x, y, z).
  static const gz::math::Pose3d kSensorToOptical(
      gz::math::Vector3d::Zero,
      gz::math::Quaterniond(0.5, -0.5, 0.5, -0.5));
  return kSensorToOptical;
}

/// \brief World pose of the optical frame from the world pose of the
/// Gazebo sensor frame (X_WO = X_WS * X_SO).
inline gz::math::Pose3d OpticalWorldPose(const gz::math::Pose3d &_worldSensor)
{
  return _worldSensor * SensorToOptical();
}

}  // namespace gs_sensors_gz

#endif
