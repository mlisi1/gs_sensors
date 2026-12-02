// The world's splat model (gs_sensor_core.render.GaussianScene), loaded once
// by GsCameraSystem and shared by every gs_camera in the world.
#ifndef GS_SENSORS_GZ_PYTHONSCENE_HH_
#define GS_SENSORS_GZ_PYTHONSCENE_HH_

#include <cstdint>
#include <memory>

#include "GsCameraConfig.hh"

namespace gs_sensors_gz
{
class PythonScene
{
public:
  /// \brief Load the model (seconds, blocking).
  /// \return nullptr on failure, with the Python error logged.
  static std::shared_ptr<PythonScene> Create(const GsSceneConfig &_config);

  /// \brief Drops the model on the Python thread (GPU memory is freed once
  /// no camera uses it either).
  ~PythonScene();

  uint64_t TotalSplats() const { return this->totalSplats; }

  /// \brief The Python object (a pybind11::object*). Only for use on the
  /// Python thread, by PythonBackend.
  void *Handle() const;

private:
  PythonScene() = default;

  struct Impl;
  std::unique_ptr<Impl> impl;
  uint64_t totalSplats{0};
};
}  // namespace gs_sensors_gz

#endif
