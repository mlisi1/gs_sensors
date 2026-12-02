#include "PlaceholderBackend.hh"

namespace gs_sensors_gz
{
PlaceholderBackend::PlaceholderBackend(uint32_t _width, uint32_t _height)
  : width(_width), height(_height)
{
}

bool PlaceholderBackend::Render(
    const gz::math::Pose3d &,
    const std::chrono::steady_clock::duration &_simTime, GsFrame &_frame)
{
  _frame.width = this->width;
  _frame.height = this->height;
  _frame.rgb.resize(static_cast<size_t>(this->width) * this->height * 3);
  _frame.depth.resize(static_cast<size_t>(this->width) * this->height);

  // Diagonal gradient scrolling at 64 px per sim second: a viewer shows
  // whether frames advance with sim time. Depth ramps 0.5 m -> 5 m
  // left to right.
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      _simTime).count();
  const uint32_t shift = static_cast<uint32_t>(ms * 64 / 1000);
  for (uint32_t v = 0; v < this->height; ++v)
  {
    for (uint32_t u = 0; u < this->width; ++u)
    {
      const size_t i = static_cast<size_t>(v) * this->width + u;
      _frame.rgb[3 * i + 0] = static_cast<uint8_t>(u + shift);
      _frame.rgb[3 * i + 1] = static_cast<uint8_t>(v);
      _frame.rgb[3 * i + 2] = static_cast<uint8_t>(u + v + shift);
      _frame.depth[i] = 0.5f + 4.5f * static_cast<float>(u) /
          static_cast<float>(this->width);
    }
  }
  return true;
}

}  // namespace gs_sensors_gz
