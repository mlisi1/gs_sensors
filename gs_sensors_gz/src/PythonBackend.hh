// gs_camera backend over gs_sensor_core.render.CameraSensorPipeline, the
// same code the phase-1 node renders with (option A of docs/phase2_plan.md).
#ifndef GS_SENSORS_GZ_PYTHONBACKEND_HH_
#define GS_SENSORS_GZ_PYTHONBACKEND_HH_

#include <memory>
#include <string>

#include "GsCameraBackend.hh"
#include "GsCameraConfig.hh"
#include "PythonScene.hh"

namespace gs_sensors_gz
{
class PythonBackend : public GsCameraBackend
{
public:
  /// \brief Build a camera pipeline on the world's scene.
  /// \return nullptr on failure, with the Python error logged.
  static std::unique_ptr<PythonBackend> Create(
      const GsCameraConfig &_config, std::shared_ptr<PythonScene> _scene,
      const std::string &_sensorName);

  ~PythonBackend() override;

  const CameraModel &Camera() const override { return this->camera; }

  uint64_t TotalSplats() const override { return this->totalSplats; }

  bool Render(const gz::math::Pose3d &_opticalWorldPose, GsFrame &_frame,
              const OverlayProvider &_overlay = {}) override;

private:
  PythonBackend() = default;

  struct Impl;
  std::unique_ptr<Impl> impl;
  CameraModel camera;
  uint64_t totalSplats{0};
  std::string sensorName;
  /// The Python thread (and CUDA stream) this camera always runs on.
  unsigned int lane{0};
  bool hasLane{false};
  /// Keeps the scene alive while this camera renders from it.
  std::shared_ptr<PythonScene> scene;
};
}  // namespace gs_sensors_gz

#endif
