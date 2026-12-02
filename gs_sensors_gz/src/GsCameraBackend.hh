// What a gs_camera sensor renders through. The sensor owns timing, topics
// and message packing; a backend turns an optical pose into pixels and
// says what camera it is (CameraInfo). PythonBackend is the one in use:
// gs_sensor_core's CameraSensorPipeline, the phase-1 node's own code path.
#ifndef GS_SENSORS_GZ_GSCAMERABACKEND_HH_
#define GS_SENSORS_GZ_GSCAMERABACKEND_HH_

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include <gz/math/Pose3.hh>

namespace gs_sensors_gz
{
/// \brief The camera a backend renders, from its profile. ROS CameraInfo
/// conventions (pixel centres at integer coordinates).
struct CameraModel
{
  uint32_t width{0};
  uint32_t height{0};
  double fx{0}, fy{0}, cx{0}, cy{0};
  /// plumb_bob, rational_polynomial or equidistant.
  std::string distortionModel;
  std::vector<double> distortionCoeffs;
  /// The profile's optical frame_id.
  std::string frameId;
  /// The profile's update_rate, Hz.
  double updateRate{0};
};

enum class DepthFormat
{
  kNone,
  /// 32FC1: float32 metres.
  kFloat32Metres,
  /// 16UC1: uint16 millimetres.
  kUInt16Millimetres,
};

/// \brief One rendered frame, row-major, tightly packed.
struct GsFrame
{
  uint32_t width{0};
  uint32_t height{0};
  /// RGB8, width * height * 3 bytes.
  std::vector<uint8_t> rgb;
  DepthFormat depthFormat{DepthFormat::kNone};
  /// Depth already in its wire encoding (0 = no return).
  std::vector<uint8_t> depth;
  uint64_t numRendered{0};
  /// Render + lens + noise, as measured by the backend.
  double renderSeconds{0};
};

class GsCameraBackend
{
public:
  virtual ~GsCameraBackend() = default;

  virtual const CameraModel &Camera() const = 0;

  /// \brief Splats in the loaded model (for logs).
  virtual uint64_t TotalSplats() const = 0;

  /// \brief Render one frame.
  /// \param[in] _opticalWorldPose Pose of the camera's optical frame
  /// (x right, y down, z forward) in the Gazebo world frame. The sensor
  /// already converted it (Frames.hh); the GS-training-frame transform is
  /// still the backend's job, as in phase 1.
  /// \param[out] _frame Filled on success.
  virtual bool Render(const gz::math::Pose3d &_opticalWorldPose,
                      GsFrame &_frame) = 0;
};

}  // namespace gs_sensors_gz

#endif
