#include "GsCameraConfig.hh"

#include <filesystem>
#include <stdexcept>

#include <gz/common/Console.hh>

namespace fs = std::filesystem;

namespace gs_sensors_gz
{
namespace
{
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

  cfg.supersample = elem->Get<int>("supersample", cfg.supersample).first;
  if (cfg.supersample < 1)
  {
    gzerr << where << "<supersample> must be >= 1, got "
          << cfg.supersample << ".\n";
    ok = false;
  }
  cfg.sensorNoise = elem->Get<bool>("sensor_noise", cfg.sensorNoise).first;
  // sdf::Param has no int64 type; parse the text ourselves.
  if (auto [seed, found] = elem->Get<std::string>("noise_seed", "");
      found && !seed.empty())
  {
    try
    {
      size_t used = 0;
      cfg.noiseSeed = std::stoll(seed, &used);
      if (used != seed.size())
        throw std::invalid_argument(seed);
    }
    catch (const std::exception &)
    {
      gzerr << where << "<noise_seed> must be an integer, got [" << seed
            << "].\n";
      ok = false;
    }
  }

  cfg.depthEncoding = elem->Get<std::string>("depth_encoding", "").first;
  if (!cfg.depthEncoding.empty() && cfg.depthEncoding != "16UC1" &&
      cfg.depthEncoding != "32FC1")
  {
    gzerr << where << "<depth_encoding> must be 16UC1, 32FC1 or empty, got ["
          << cfg.depthEncoding << "].\n";
    ok = false;
  }

  cfg.debug = elem->Get<bool>("debug", cfg.debug).first;

  const std::string timing = elem->Get<std::string>("timing", "sync").first;
  if (timing == "sync")
  {
    cfg.timing = TimingMode::kSync;
  }
  else if (timing == "async")
  {
    // Accepted so the SDF schema is fixed now; the worker thread comes in
    // milestone 4.
    gzwarn << where << "<timing>async</timing> is not implemented yet, "
           << "rendering synchronously.\n";
    cfg.timing = TimingMode::kSync;
  }
  else
  {
    gzerr << where << "<timing> must be sync or async, got [" << timing
          << "].\n";
    ok = false;
  }

  if (!ok)
    return std::nullopt;
  return cfg;
}

}  // namespace gs_sensors_gz
