#include "OverlaySource.hh"

#include <chrono>
#include <cstdlib>
#include <cstring>

#include <gz/common/Console.hh>

namespace gs_sensors_gz
{
namespace
{
/// Frames kept: enough for a render that waits while the next ones arrive.
constexpr size_t kMaxFrames = 8;
}  // namespace

OverlaySource::OverlaySource(const std::string &_topic, uint32_t _width,
                             uint32_t _height)
  : width(_width), height(_height), topic(_topic)
{
  std::function<void(const gz::msgs::Image &)> rgbCb =
      [this](const gz::msgs::Image &_msg) { this->OnImage(_msg, false); };
  std::function<void(const gz::msgs::Image &)> depthCb =
      [this](const gz::msgs::Image &_msg) { this->OnImage(_msg, true); };
  if (!this->node.Subscribe(_topic + "/image", rgbCb) ||
      !this->node.Subscribe(_topic + "/depth_image", depthCb))
  {
    gzerr << "gs_camera overlay: cannot subscribe to [" << _topic << "/*].\n";
  }
}

void OverlaySource::OnImage(const gz::msgs::Image &_msg, bool _depth)
{
  const auto format = _msg.pixel_format_type();
  const bool formatOk = _depth ? format == gz::msgs::PixelFormatType::R_FLOAT32
                               : format == gz::msgs::PixelFormatType::RGB_INT8;
  const size_t bytes = size_t(this->width) * this->height * (_depth ? 4 : 3);
  std::lock_guard<std::mutex> lock(this->mutex);
  if (!formatOk || _msg.width() != this->width ||
      _msg.height() != this->height || _msg.data().size() != bytes)
  {
    ++this->rejected;
    if (!this->warnedFormat)
    {
      this->warnedFormat = true;
      gzerr << "gs_camera overlay [" << this->topic << "]: got a "
            << _msg.width() << "x" << _msg.height() << " frame (format "
            << format << "), need " << this->width << "x" << this->height
            << (_depth ? " R_FLOAT32" : " RGB_INT8") << "; ignoring.\n";
    }
    return;
  }
  const int64_t stamp = int64_t(_msg.header().stamp().sec()) * 1000000000LL +
                        _msg.header().stamp().nsec();
  Pending &p = this->frames[stamp];
  p.frame.width = this->width;
  p.frame.height = this->height;
  if (_depth)
  {
    p.frame.depth.resize(size_t(this->width) * this->height);
    std::memcpy(p.frame.depth.data(), _msg.data().data(), bytes);
    p.hasDepth = true;
  }
  else
  {
    p.frame.rgb.assign(_msg.data().begin(), _msg.data().end());
    p.hasRgb = true;
  }
  while (this->frames.size() > kMaxFrames)
    this->frames.erase(this->frames.begin());
  if (p.hasRgb && p.hasDepth)
    this->cv.notify_all();
}

std::map<int64_t, OverlaySource::Pending>::iterator OverlaySource::NewestUpTo(
    int64_t _stampNs)
{
  auto it = this->frames.upper_bound(_stampNs);
  while (it != this->frames.begin())
  {
    --it;
    if (it->second.hasRgb && it->second.hasDepth)
      return it;
  }
  return this->frames.end();
}

std::map<int64_t, OverlaySource::Pending>::iterator OverlaySource::Closest(
    int64_t _stampNs, int64_t _toleranceNs)
{
  auto best = this->frames.end();
  for (auto it = this->frames.lower_bound(_stampNs - _toleranceNs);
       it != this->frames.end() && it->first <= _stampNs + _toleranceNs; ++it)
  {
    if (!it->second.hasRgb || !it->second.hasDepth)
      continue;
    if (best == this->frames.end() ||
        std::llabs(it->first - _stampNs) < std::llabs(best->first - _stampNs))
      best = it;
  }
  return best;
}

OverlaySource::Match OverlaySource::Get(int64_t _stampNs, double _timeoutMs,
                                        int64_t _toleranceNs, int64_t _maxAgeNs,
                                        OverlayFrame &_out)
{
  std::unique_lock<std::mutex> lock(this->mutex);
  this->cv.wait_for(lock,
      std::chrono::duration<double, std::milli>(_timeoutMs),
      [&] { return this->Closest(_stampNs, _toleranceNs) != this->frames.end(); });
  Match match = Match::kExact;
  auto it = this->Closest(_stampNs, _toleranceNs);
  if (it == this->frames.end())
  {
    match = Match::kOlder;
    it = this->NewestUpTo(_stampNs);
    if (it == this->frames.end() || _stampNs - it->first > _maxAgeNs)
      return Match::kNone;
  }
  // Swap, not copy: a frame is used once (renders are at the same rate).
  std::swap(_out, it->second.frame);
  this->frames.erase(this->frames.begin(), std::next(it));
  return match;
}
}  // namespace gs_sensors_gz
