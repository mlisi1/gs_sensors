#include "PythonScene.hh"

#include <map>

#include <gz/common/Console.hh>
#include <pybind11/embed.h>
#include <pybind11/stl.h>

#include "PythonThread.hh"

namespace py = pybind11;

namespace gs_sensors_gz
{
struct PythonScene::Impl
{
  /// gs_sensor_core.render.GaussianScene. Only touched on the Python thread.
  py::object scene;
};

std::shared_ptr<PythonScene> PythonScene::Create(const GsSceneConfig &_config)
{
  PythonThread &python = PythonThread::Instance();
  if (!python.Ok())
    return nullptr;

  std::shared_ptr<PythonScene> scene(new PythonScene());
  scene->impl = std::make_unique<Impl>();
  Impl &impl = *scene->impl;
  try
  {
    python.Call([&]
    {
      py::cpp_function log([](const std::string &_msg)
      {
        gzmsg << "GsCameraSystem: " << _msg << "\n";
      });
      impl.scene = py::module_::import("gs_sensor_core.render")
          .attr("GaussianScene").attr("from_paths")(
              _config.model, _config.gsFrameTransform,
              py::arg("log") = log,
              py::arg("options_text") = py::cast(
                  std::map<std::string, std::string>(
                      _config.options.begin(), _config.options.end())));
      scene->totalSplats = impl.scene.attr("total_splats").cast<uint64_t>();
      // Later renders may run on another Python thread's CUDA stream: let
      // what was uploaded on this one finish first.
      SyncCuda();
    });
  }
  catch (const std::exception &_e)
  {
    gzerr << "GsCameraSystem: failed to load the scene:\n" << _e.what()
          << "\n";
    return nullptr;  // the destructor drops a half-built scene
  }
  return scene;
}

PythonScene::~PythonScene()
{
  if (this->impl)
  {
    Impl &impl = *this->impl;
    PythonThread::Instance().Call([&impl] { impl.scene = py::object(); });
  }
}

void *PythonScene::Handle() const
{
  return &this->impl->scene;
}
}  // namespace gs_sensors_gz
