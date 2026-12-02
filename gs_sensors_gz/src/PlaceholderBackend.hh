// Milestone-1 stand-in for the real renderer: a moving test pattern, so the
// sensor plumbing (rate, stamps, topics, lifecycle) can be checked without
// Python or CUDA.
#ifndef GS_SENSORS_GZ_PLACEHOLDERBACKEND_HH_
#define GS_SENSORS_GZ_PLACEHOLDERBACKEND_HH_

#include "GsCameraBackend.hh"

namespace gs_sensors_gz
{
class PlaceholderBackend : public GsCameraBackend
{
public:
  PlaceholderBackend(uint32_t _width, uint32_t _height);

  bool Render(const gz::math::Pose3d &_opticalWorldPose,
              const std::chrono::steady_clock::duration &_simTime,
              GsFrame &_frame) override;

private:
  uint32_t width;
  uint32_t height;
};

}  // namespace gs_sensors_gz

#endif
