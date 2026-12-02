#include "PythonBackend.hh"

#include <cstring>

#include <gz/common/Console.hh>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "PythonRuntime.hh"

namespace py = pybind11;

namespace gs_sensors_gz
{
struct PythonBackend::Impl
{
  /// gs_sensor_core.render.CameraSensorPipeline. Only touched with the GIL.
  py::object pipeline;
};

std::unique_ptr<PythonBackend> PythonBackend::Create(
    const GsCameraConfig &_config, const std::string &_sensorName)
{
  if (!EnsurePythonRuntime())
    return nullptr;

  std::unique_ptr<PythonBackend> backend(new PythonBackend());
  backend->impl = std::make_unique<Impl>();
  backend->sensorName = _sensorName;

  py::gil_scoped_acquire gil;
  try
  {
    const std::string name = _sensorName;
    py::cpp_function log([name](const std::string &_msg)
    {
      gzmsg << "gs_camera [" << name << "]: " << _msg << "\n";
    });
    auto cls = py::module_::import("gs_sensor_core.render")
        .attr("CameraSensorPipeline");
    backend->impl->pipeline = cls.attr("from_paths")(
        _config.model, _config.profile, _config.gsFrameTransform,
        py::arg("log") = log,
        py::arg("supersample") = _config.supersample,
        py::arg("sensor_noise") = _config.sensorNoise,
        py::arg("noise_seed") = _config.noiseSeed,
        py::arg("depth_encoding") = _config.depthEncoding);

    py::object profile = backend->impl->pipeline.attr("profile");
    CameraModel &cam = backend->camera;
    cam.width = profile.attr("width").cast<uint32_t>();
    cam.height = profile.attr("height").cast<uint32_t>();
    cam.fx = profile.attr("fx").cast<double>();
    cam.fy = profile.attr("fy").cast<double>();
    cam.cx = profile.attr("cx").cast<double>();
    cam.cy = profile.attr("cy").cast<double>();
    cam.distortionModel = profile.attr("distortion_model").cast<std::string>();
    cam.distortionCoeffs =
        profile.attr("distortion_coeffs").cast<std::vector<double>>();
    cam.frameId = profile.attr("frame_id").cast<std::string>();
    cam.updateRate = profile.attr("update_rate").cast<double>();
  }
  catch (const std::exception &_e)
  {
    gzerr << "gs_camera [" << _sensorName
          << "]: failed to build the Python render pipeline:\n" << _e.what()
          << "\n";
    backend->impl->pipeline = py::object();
    return nullptr;
  }
  return backend;
}

PythonBackend::~PythonBackend()
{
  if (this->impl && this->impl->pipeline)
  {
    // Dropping the last reference frees the model's GPU memory; Python
    // objects may only be released with the GIL held.
    py::gil_scoped_acquire gil;
    this->impl->pipeline = py::object();
  }
}

bool PythonBackend::Render(const gz::math::Pose3d &_pose, GsFrame &_frame)
{
  py::gil_scoped_acquire gil;
  try
  {
    const auto &p = _pose.Pos();
    const auto &q = _pose.Rot();
    py::tuple out = this->impl->pipeline.attr("render_encoded")(
        py::make_tuple(p.X(), p.Y(), p.Z()),
        py::make_tuple(q.X(), q.Y(), q.Z(), q.W()));

    auto rgb = out[0].cast<py::array_t<uint8_t, py::array::c_style>>();
    if (rgb.ndim() != 3 || rgb.shape(2) != 3)
    {
      gzerr << "gs_camera [" << this->sensorName
            << "]: unexpected RGB shape from the pipeline.\n";
      return false;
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
        gzerr << "gs_camera [" << this->sensorName
              << "]: unexpected depth dtype from the pipeline.\n";
        return false;
      }
      _frame.depth.resize(depth.nbytes());
      std::memcpy(_frame.depth.data(), depth.data(), depth.nbytes());
    }
    _frame.numRendered = out[2].cast<uint64_t>();
    _frame.renderSeconds = out[3].cast<double>();
  }
  catch (const std::exception &_e)
  {
    gzerr << "gs_camera [" << this->sensorName << "]: render failed:\n"
          << _e.what() << "\n";
    return false;
  }
  return true;
}
}  // namespace gs_sensors_gz
