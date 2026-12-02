// What a gs_camera sensor renders through. The sensor owns timing, topics
// and message packing; a backend only turns a pose into pixels. Milestone 1
// uses PlaceholderBackend; milestone 3 adds the embedded-Python backend
// over gs_sensor_core (CameraRasterizer + LensDistortion + SensorNoise).
#ifndef GS_SENSORS_GZ_GSCAMERABACKEND_HH_
#define GS_SENSORS_GZ_GSCAMERABACKEND_HH_

#include <chrono>
#include <cstdint>
#include <vector>

#include <gz/math/Pose3.hh>

namespace gs_sensors_gz
{
/// \brief One rendered frame, row-major, tightly packed.
struct GsFrame
{
  uint32_t width{0};
  uint32_t height{0};
  /// RGB8, width * height * 3 bytes.
  std::vector<uint8_t> rgb;
  /// Metres, width * height floats; 0 or non-finite = no return.
  std::vector<float> depth;
};

class GsCameraBackend
{
public:
  virtual ~GsCameraBackend() = default;

  /// \brief Render one frame.
  /// \param[in] _opticalWorldPose Pose of the camera's optical frame
  /// (x right, y down, z forward) in the Gazebo world frame. The sensor
  /// already converted it (Frames.hh); the GS-training-frame transform is
  /// still the backend's job, as in phase 1.
  /// \param[in] _simTime Sim time of the frame (noise seeding, logging).
  /// \param[out] _frame Filled on success.
  virtual bool Render(const gz::math::Pose3d &_opticalWorldPose,
                      const std::chrono::steady_clock::duration &_simTime,
                      GsFrame &_frame) = 0;
};

}  // namespace gs_sensors_gz

#endif
