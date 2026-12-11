#include "GsCameraConfig.hh"

#include <filesystem>
#include <set>
#include <vector>

#include <gz/sim/Util.hh>

#include <gz/common/Console.hh>

namespace fs = std::filesystem;

namespace gs_sensors_gz
{
namespace
{
/// Find _path: absolute as is; model:// and file:// URIs, and relative
/// paths, tried against the directory of the SDF file _elem came from (if
/// known: a world plugin's element or a spawned robot's has none), the
/// working directory, then each GZ_SIM_RESOURCE_PATH entry. Returns the
/// first that exists, else "" with the candidates tried in _tried.
std::string ResolvePath(const std::string &_path, const sdf::ElementPtr &_elem,
                        std::vector<std::string> &_tried)
{
  std::string rel = _path;
  bool fromFile = true;
  for (const char *scheme : {"model://", "file://"})
  {
    if (rel.rfind(scheme, 0) == 0)
    {
      rel = rel.substr(std::string(scheme).size());
      fromFile = std::string(scheme) == "file://";
    }
  }
  if (fs::path(rel).is_absolute())
    _tried.push_back(rel);
  else
  {
    if (fromFile && !_elem->FilePath().empty())
      _tried.push_back(fs::path(_elem->FilePath()).parent_path() / rel);
    if (fromFile)
      _tried.push_back(fs::current_path() / rel);
    for (const auto &dir : gz::sim::resourcePaths())
      _tried.push_back(fs::path(dir) / rel);
  }
  for (auto &candidate : _tried)
  {
    candidate = fs::path(candidate).lexically_normal().string();
    if (fs::exists(candidate))
      return candidate;
  }
  return "";
}

/// Read a required, existing file path; false (logged) if not.
bool RequiredPath(const sdf::ElementPtr &_elem, const char *_name,
                  const std::string &_where, std::string &_out)
{
  auto [value, found] = _elem->Get<std::string>(_name, "");
  if (!found || value.empty())
  {
    gzerr << _where << "<" << _name << "> is required.\n";
    return false;
  }
  std::vector<std::string> tried;
  _out = ResolvePath(value, _elem, tried);
  if (_out.empty())
  {
    std::string list;
    for (const auto &t : tried)
      list += "\n  " + t;
    gzerr << _where << "<" << _name << "> [" << value << "] not found; tried:"
          << list << "\n";
    return false;
  }
  return true;
}

/// Every child of _elem not in _skip, as (name, text); false on duplicates.
bool CollectOptions(const sdf::ElementPtr &_elem,
                    const std::set<std::string> &_skip,
                    const std::string &_where, OptionList &_out)
{
  bool ok = true;
  for (auto child = _elem->GetFirstElement(); child;
       child = child->GetNextElement())
  {
    std::string name = child->GetName();
    if (name.rfind("gz:", 0) == 0)
      name = name.substr(3);
    if (_skip.count(name))
      continue;
    std::string text;
    if (auto value = child->GetValue())
      text = value->GetAsString();
    for (const auto &[seen, _] : _out)
    {
      if (seen == name)
      {
        gzerr << _where << "<" << name << "> is given twice.\n";
        ok = false;
      }
    }
    _out.emplace_back(name, text);
  }
  return ok;
}
}  // namespace

std::optional<GsCameraConfig> ParseGsCameraConfig(
    const sdf::ElementPtr &_sensorElem, const std::string &_sensorName)
{
  const std::string where = "gs_camera sensor [" + _sensorName + "]: ";
  if (!_sensorElem || !_sensorElem->HasElement(kGsCameraElement))
  {
    gzerr << where << "missing <" << kGsCameraElement << "> block.\n";
    return std::nullopt;
  }
  auto elem = _sensorElem->FindElement(kGsCameraElement);

  GsCameraConfig cfg;
  bool ok = RequiredPath(elem, "profile", where, cfg.profile);
  cfg.debug = elem->Get<bool>("debug", cfg.debug).first;
  cfg.frameId = elem->Get<std::string>("frame_id", "").first;
  cfg.overlay = elem->Get<bool>("overlay", cfg.overlay).first;
  cfg.overlayTimeoutMs =
      elem->Get<double>("overlay_timeout_ms", cfg.overlayTimeoutMs).first;

  const std::string timing = elem->Get<std::string>("timing", "auto").first;
  if (timing == "auto")
  {
    cfg.timing = TimingMode::kAuto;
  }
  else if (timing == "sync")
  {
    cfg.timing = TimingMode::kSync;
  }
  else if (timing == "async")
  {
    cfg.timing = TimingMode::kAsync;
  }
  else
  {
    gzerr << where << "<timing> must be auto, sync or async, got [" << timing
          << "].\n";
    ok = false;
  }

  for (const char *name : {"model", "gs_frame_transform"})
  {
    if (elem->HasElement(name))
    {
      gzerr << where << "<" << name << "> belongs to the world: set it in "
            << "the GsCameraSystem <plugin> block, which every gs_camera in "
            << "the world renders from.\n";
      ok = false;
    }
  }
  ok &= CollectOptions(elem, {"profile", "frame_id", "timing", "debug", "model",
                              "gs_frame_transform", "overlay_timeout_ms"},
                       where, cfg.renderOptions);
  if (!ok)
    return std::nullopt;
  return cfg;
}

std::optional<GsSceneConfig> ParseGsSceneConfig(
    const sdf::ElementPtr &_pluginElem)
{
  const std::string where = "GsCameraSystem <plugin>: ";
  GsSceneConfig cfg;
  bool ok = RequiredPath(_pluginElem, "model", where, cfg.model);
  if (_pluginElem->HasElement("gs_frame_transform"))
    ok &= RequiredPath(_pluginElem, "gs_frame_transform", where,
                       cfg.gsFrameTransform);
  const int threads = _pluginElem->Get<int>("python_threads",
      static_cast<int>(kDefaultPythonThreads)).first;
  if (threads < 1 || threads > 16)
  {
    gzerr << where << "<python_threads> must be 1-16, got [" << threads
          << "].\n";
    ok = false;
  }
  cfg.pythonThreads = static_cast<unsigned int>(threads < 1 ? 1 : threads);
  ok &= CollectOptions(_pluginElem, {"model", "gs_frame_transform", "python_threads",
                                     "ground_mesh", "noground_mesh"},
                       where, cfg.options);
  // Spirula's ground split: paths, resolved like <model>, passed on as
  // scene options (gs_sensor_core render/ground_layer.py).
  for (const char *name : {"ground_mesh", "noground_mesh"})
  {
    if (!_pluginElem->HasElement(name))
      continue;
    std::string path;
    ok &= RequiredPath(_pluginElem, name, where, path);
    cfg.options.emplace_back(name, path);
  }
  if (!ok)
    return std::nullopt;
  return cfg;
}

}  // namespace gs_sensors_gz
