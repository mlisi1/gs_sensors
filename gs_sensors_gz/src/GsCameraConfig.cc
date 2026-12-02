#include "GsCameraConfig.hh"

#include <filesystem>
#include <set>

#include <gz/common/Console.hh>

namespace fs = std::filesystem;

namespace gs_sensors_gz
{
namespace
{
/// Elements the plugin itself reads; all others are render options.
const std::set<std::string> kPluginElements{
    "model", "profile", "gs_frame_transform", "timing", "debug"};

/// Resolve _path against the directory of the SDF file _elem came from.
std::string ResolvePath(const std::string &_path, const sdf::ElementPtr &_elem)
{
  fs::path p(_path);
  if (p.is_absolute() || _elem->FilePath().empty())
    return p.lexically_normal().string();
  return (fs::path(_elem->FilePath()).parent_path() / p)
      .lexically_normal().string();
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
  bool ok = true;

  // Required files must exist: fail at load time, not on the first render.
  auto requiredPath = [&](const char *_name, std::string &_out)
  {
    auto [value, found] = elem->Get<std::string>(_name, "");
    if (!found || value.empty())
    {
      gzerr << where << "<" << _name << "> is required.\n";
      ok = false;
      return;
    }
    _out = ResolvePath(value, elem);
    if (!fs::exists(_out))
    {
      gzerr << where << "<" << _name << "> [" << _out << "] does not exist.\n";
      ok = false;
    }
  };
  requiredPath("model", cfg.model);
  requiredPath("profile", cfg.profile);

  if (auto [value, found] = elem->Get<std::string>("gs_frame_transform", "");
      found && !value.empty())
  {
    cfg.gsFrameTransform = ResolvePath(value, elem);
    if (!fs::exists(cfg.gsFrameTransform))
    {
      gzerr << where << "<gs_frame_transform> [" << cfg.gsFrameTransform
            << "] does not exist.\n";
      ok = false;
    }
  }

  // Everything else is a render option, validated by the Python side.
  for (auto child = elem->GetFirstElement(); child;
       child = child->GetNextElement())
  {
    std::string name = child->GetName();
    if (name.rfind("gz:", 0) == 0)
      name = name.substr(3);
    if (kPluginElements.count(name))
      continue;
    std::string text;
    if (auto value = child->GetValue())
      text = value->GetAsString();
    for (const auto &[seen, _] : cfg.renderOptions)
    {
      if (seen == name)
      {
        gzerr << where << "<" << name << "> is given twice.\n";
        ok = false;
      }
    }
    cfg.renderOptions.emplace_back(name, text);
  }

  cfg.debug = elem->Get<bool>("debug", cfg.debug).first;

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

  if (!ok)
    return std::nullopt;
  return cfg;
}

}  // namespace gs_sensors_gz
