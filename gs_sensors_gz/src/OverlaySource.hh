// The frames of a gs_camera's overlay: an ordinary Ogre2 rgbd_camera that
// GsCameraSystem puts on the same link, with the splat canvas's size and
// intrinsics, rendering only what the splat model doesn't contain (robots,
// actors, spawned objects). Its RGB and depth arrive as separate
// gz-transport messages from gz-sim's Sensors system; this pairs them by
// stamp and hands a render the frame for its own sim time.
#ifndef GS_SENSORS_GZ_OVERLAYSOURCE_HH_
#define GS_SENSORS_GZ_OVERLAYSOURCE_HH_

#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

#include <gz/msgs/image.pb.h>
#include <gz/transport/Node.hh>

#include "GsCameraBackend.hh"

namespace gs_sensors_gz
{
class OverlaySource
{
public:
  /// \brief How Get() found its frame, for the debug log.
  enum class Match { kExact, kOlder, kNone };

  /// \param[in] _topic The overlay rgbd_camera's topic (it publishes
  /// _topic/image and _topic/depth_image).
  /// \param[in] _width, _height The canvas size every frame must have.
  OverlaySource(const std::string &_topic, uint32_t _width, uint32_t _height);

  /// \brief The overlay for sim time _stampNs: waits up to _timeoutMs for
  /// a frame stamped within _toleranceNs of it (the overlay camera is
  /// created a step after the gs_camera, so its stamps lag by one physics
  /// step), else takes the newest older one no more than _maxAgeNs old,
  /// else none.
  Match Get(int64_t _stampNs, double _timeoutMs, int64_t _toleranceNs,
            int64_t _maxAgeNs, OverlayFrame &_out);

  /// \brief Frames received with the wrong size or format (ignored).
  uint64_t Rejected() const { return this->rejected; }

private:
  struct Pending
  {
    OverlayFrame frame;
    bool hasRgb{false};
    bool hasDepth{false};
  };

  void OnImage(const gz::msgs::Image &_msg, bool _depth);

  /// \brief Complete frame closest to _stampNs within _toleranceNs, else
  /// end() (lock held).
  std::map<int64_t, Pending>::iterator Closest(int64_t _stampNs,
                                               int64_t _toleranceNs);

  /// \brief Newest complete frame with stamp <= _stampNs (lock held).
  std::map<int64_t, Pending>::iterator NewestUpTo(int64_t _stampNs);

  uint32_t width;
  uint32_t height;
  std::string topic;
  std::mutex mutex;
  std::condition_variable cv;
  /// By stamp (ns); a few frames only, old ones are dropped.
  std::map<int64_t, Pending> frames;
  uint64_t rejected{0};
  bool warnedFormat{false};
  gz::transport::Node node;
};
}  // namespace gs_sensors_gz

#endif
