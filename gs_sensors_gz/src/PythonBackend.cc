#include "PythonBackend.hh"

#include <cstring>
#include <map>

#include <gz/common/Console.hh>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "PythonThread.hh"

namespace py = pybind11;

namespace gs_sensors_gz
{
struct PythonBackend::Impl
{
  /// gs_sensor_core.render.CameraSensorPipeline. Only touched on the
  /// Python thread.
  py::object pipeline;
};

std::unique_ptr<PythonBackend> PythonBackend::Create(
    const GsCameraConfig &_config, std::shared_ptr<PythonScene> _scene,
    const std::string &_sensorName)
{
  PythonThread &python = PythonThread::Instance();
  if (!python.Ok())
    return nullptr;

  std::unique_ptr<PythonBackend> backend(new PythonBackend());
  backend->impl = std::make_unique<Impl>();
  backend->sensorName = _sensorName;
  backend->scene = _scene;
  backend->lane = python.AcquireLane();
  backend->hasLane = true;
  const unsigned int lane = backend->lane;
  Impl &impl = *backend->impl;
  CameraModel &cam = backend->camera;
  uint64_t &totalSplats = backend->totalSplats;

  try
  {
    python.Call([&]
    {
      const std::string name = _sensorName;
      py::cpp_function log([name](const std::string &_msg)
      {
        gzmsg << "gs_camera [" << name << "]: " << _msg << "\n";
      });
      auto cls = py::module_::import("gs_sensor_core.render")
          .attr("CameraSensorPipeline");
      const py::object &scene =
          *static_cast<py::object *>(_scene->Handle());
      impl.pipeline = cls.attr("on_scene")(
          scene, _config.profile,
          py::arg("log") = log,
          py::arg("options_text") = py::dict(
              py::cast(std::map<std::string, std::string>(
                  _config.renderOptions.begin(),
                  _config.renderOptions.end()))));

      totalSplats = impl.pipeline.attr("total_splats").cast<uint64_t>();
      // This camera renders on its own lane, but what it uploaded (and
      // may share with other cameras) must not race their streams.
      SyncCuda();
      py::object profile = impl.pipeline.attr("profile");
      cam.width = profile.attr("width").cast<uint32_t>();
      cam.height = profile.attr("height").cast<uint32_t>();
      cam.fx = profile.attr("fx").cast<double>();
      cam.fy = profile.attr("fy").cast<double>();
      cam.cx = profile.attr("cx").cast<double>();
      cam.cy = profile.attr("cy").cast<double>();
      cam.distortionModel =
          profile.attr("distortion_model").cast<std::string>();
      cam.distortionCoeffs =
          profile.attr("distortion_coeffs").cast<std::vector<double>>();
      cam.frameId = profile.attr("frame_id").cast<std::string>();
      cam.updateRate = profile.attr("update_rate").cast<double>();
      py::object canvas = impl.pipeline.attr("canvas");
      cam.canvasWidth = canvas.attr("width").cast<uint32_t>();
      cam.canvasHeight = canvas.attr("height").cast<uint32_t>();
      cam.canvasFx = canvas.attr("fx").cast<double>();
      cam.canvasFy = canvas.attr("fy").cast<double>();
      cam.canvasCx = canvas.attr("cx").cast<double>();
      cam.canvasCy = canvas.attr("cy").cast<double>();
    }, lane);
  }
  catch (const std::exception &_e)
  {
    gzerr << "gs_camera [" << _sensorName
          << "]: failed to build the Python render pipeline:\n" << _e.what()
          << "\n";
    return nullptr;  // the destructor drops a half-built pipeline
  }
  return backend;
}

PythonBackend::~PythonBackend()
{
  // Dropping the last reference frees the model's GPU memory (once no
  // other camera shares it). Only the Python thread touches Python.
  if (this->impl)
  {
    Impl &impl = *this->impl;
    PythonThread::Instance().Call([&impl] { impl.pipeline = py::object(); },
                                  this->lane);
  }
  if (this->hasLane)
    PythonThread::Instance().ReleaseLane(this->lane);
}

bool PythonBackend::Render(const gz::math::Pose3d &_pose, GsFrame &_frame,
                           const OverlayProvider &_overlay)
{
  std::string problem;
  try
  {
    // Two calls: the splats, then (after waiting for the overlay, with the
    // Python thread free for other cameras) overlay + lens + noise.
    py::object splats;
    PythonThread::Instance().Call([&]
    {
      const auto &p = _pose.Pos();
      const auto &q = _pose.Rot();
      splats = this->impl->pipeline.attr("render_begin")(
          py::make_tuple(p.X(), p.Y(), p.Z()),
          py::make_tuple(q.X(), q.Y(), q.Z(), q.W()));
    }, this->lane);
    const OverlayFrame *overlay = _overlay ? _overlay() : nullptr;
    PythonThread::Instance().Call([&]
    {
      py::object overlayRgb = py::none(), overlayDepth = py::none();
      if (overlay)
      {
        const py::ssize_t h = overlay->height, w = overlay->width;
        // Copies: the arrays outlive nothing here, but stay simple.
        overlayRgb = py::array_t<uint8_t>({h, w, py::ssize_t(3)},
                                          overlay->rgb.data());
        overlayDepth = py::array_t<float>({h, w}, overlay->depth.data());
      }
      py::tuple out = this->impl->pipeline.attr("render_finish")(
          splats, overlayRgb, overlayDepth);
      splats = py::object();  // dropped on the Python thread

      auto rgb = out[0].cast<py::array_t<uint8_t, py::array::c_style>>();
      if (rgb.ndim() != 3 || rgb.shape(2) != 3)
      {
        problem = "unexpected RGB shape from the pipeline";
        return;
      }
      _frame.height = static_cast<uint32_t>(rgb.shape(0));
      _frame.width = static_cast<uint32_t>(rgb.shape(1));
      _frame.rgb.resize(rgb.nbytes());
      std::memcpy(_frame.rgb.data(), rgb.data(), rgb.nbytes());

      py::object depthObj = out[1];
      if (depthObj.is_none())
      {
        _frame.depthFormat = DepthFormat::kNone;
        _frame.depth.clear();
      }
      else
      {
        auto depth = depthObj.cast<py::array>();
        if (depth.dtype().is(py::dtype::of<uint16_t>()))
          _frame.depthFormat = DepthFormat::kUInt16Millimetres;
        else if (depth.dtype().is(py::dtype::of<float>()))
          _frame.depthFormat = DepthFormat::kFloat32Metres;
        else
        {
          problem = "unexpected depth dtype from the pipeline";
          return;
        }
        _frame.depth.resize(depth.nbytes());
        std::memcpy(_frame.depth.data(), depth.data(), depth.nbytes());
      }
      _frame.numRendered = out[2].cast<uint64_t>();
      _frame.renderSeconds = out[3].cast<double>();
      _frame.overlayPixels = out[4].cast<uint64_t>();
    }, this->lane);
  }
  catch (const std::exception &_e)
  {
    problem = _e.what();
  }
  if (!problem.empty())
  {
    gzerr << "gs_camera [" << this->sensorName << "]: render failed: "
          << problem << "\n";
    return false;
  }
  return true;
}
}  // namespace gs_sensors_gz
