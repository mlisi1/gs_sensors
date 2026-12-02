#include "GsCameraSensor.hh"

#include <cmath>
#include <cstring>
#include <limits>

#include <gz/common/Console.hh>
#include <gz/msgs/image.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/sensors/Util.hh>

#include "Frames.hh"
#include "PlaceholderBackend.hh"

namespace gs_sensors_gz
{
namespace
{
/// Pack a depth map into a gz.msgs.Image: 32FC1 metres (R_FLOAT32) or
/// 16UC1 millimetres (L_INT16), 0 = no return, as the phase-1 node does.
void PackDepth(const GsFrame &_frame, bool _millimetres, gz::msgs::Image &_msg)
{
  const size_t n = _frame.depth.size();
  _msg.set_width(_frame.width);
  _msg.set_height(_frame.height);
  if (!_millimetres)
  {
    _msg.set_pixel_format_type(gz::msgs::PixelFormatType::R_FLOAT32);
    _msg.set_step(_frame.width * sizeof(float));
    _msg.set_data(_frame.depth.data(), n * sizeof(float));
    return;
  }
  _msg.set_pixel_format_type(gz::msgs::PixelFormatType::L_INT16);
  _msg.set_step(_frame.width * sizeof(uint16_t));
  std::string &data = *_msg.mutable_data();
  data.resize(n * sizeof(uint16_t));
  auto *out = reinterpret_cast<uint16_t *>(data.data());
  constexpr float kMax = std::numeric_limits<uint16_t>::max();
  for (size_t i = 0; i < n; ++i)
  {
    const float mm = _frame.depth[i] * 1000.0f;
    out[i] = (std::isfinite(mm) && mm > 0.0f && mm <= kMax)
        ? static_cast<uint16_t>(std::lround(mm)) : 0;
  }
}
}  // namespace

bool GsCameraSensor::Load(const sdf::Sensor &_sdf)
{
  const std::string type = gz::sensors::customType(_sdf);
  if (type != kGsCameraType)
  {
    gzerr << "Trying to load [" << kGsCameraType << "] sensor, but got type ["
          << type << "] instead.\n";
    return false;
  }
  if (!gz::sensors::Sensor::Load(_sdf))
    return false;

  auto cfg = ParseGsCameraConfig(_sdf.Element(), this->Name());
  if (!cfg)
    return false;
  this->config = *cfg;

  // Milestone 1: a fixed-size test pattern. Milestone 3 replaces this with
  // the gs_sensor_core backend, sized by the profile.
  this->backend = std::make_unique<PlaceholderBackend>(640, 480);

  // Same topic layout as gz-sensors' RGBD camera: <topic>/image,
  // <topic>/depth_image (camera_info joins in milestone 3).
  this->imagePub = this->node.Advertise<gz::msgs::Image>(
      this->Topic() + "/image");
  this->depthPub = this->node.Advertise<gz::msgs::Image>(
      this->Topic() + "/depth_image");
  if (!this->imagePub || !this->depthPub)
  {
    gzerr << "gs_camera sensor [" << this->Name()
          << "]: failed to advertise on [" << this->Topic() << "/*].\n";
    return false;
  }

  if (this->config.debug)
  {
    this->opticalPosePub = this->node.Advertise<gz::msgs::Pose>(
        this->Topic() + "/optical_pose");
  }

  gzmsg << "gs_camera sensor [" << this->Name() << "] loaded: "
        << this->UpdateRate() << " Hz on [" << this->Topic() << "/*], model ["
        << this->config.model << "], profile [" << this->config.profile
        << "].\n";
  return true;
}

void GsCameraSensor::SetWorldPose(const gz::math::Pose3d &_pose)
{
  this->worldPose = _pose;
}

bool GsCameraSensor::Update(const std::chrono::steady_clock::duration &_now)
{
  const gz::math::Pose3d opticalPose = OpticalWorldPose(this->worldPose);
  if (!this->backend->Render(opticalPose, _now, this->frame))
  {
    gzerr << "gs_camera sensor [" << this->Name() << "]: render failed.\n";
    return false;
  }

  gz::msgs::Header header;
  *header.mutable_stamp() = gz::msgs::Convert(_now);
  auto *frameId = header.add_data();
  frameId->set_key("frame_id");
  frameId->add_value(this->FrameId());

  gz::msgs::Image rgbMsg;
  *rgbMsg.mutable_header() = header;
  this->AddSequence(rgbMsg.mutable_header(), "rgb");
  rgbMsg.set_width(this->frame.width);
  rgbMsg.set_height(this->frame.height);
  rgbMsg.set_step(this->frame.width * 3);
  rgbMsg.set_pixel_format_type(gz::msgs::PixelFormatType::RGB_INT8);
  rgbMsg.set_data(this->frame.rgb.data(), this->frame.rgb.size());
  this->imagePub.Publish(rgbMsg);

  // Placeholder default until the profile is read (milestone 3).
  const bool millimetres = this->config.depthEncoding == "16UC1";
  gz::msgs::Image depthMsg;
  *depthMsg.mutable_header() = header;
  this->AddSequence(depthMsg.mutable_header(), "depth");
  PackDepth(this->frame, millimetres, depthMsg);
  this->depthPub.Publish(depthMsg);

  if (this->opticalPosePub)
  {
    // The exact pose this frame was rendered at, in the world frame.
    gz::msgs::Pose poseMsg;
    *poseMsg.mutable_header()->mutable_stamp() = header.stamp();
    auto *poseFrame = poseMsg.mutable_header()->add_data();
    poseFrame->set_key("frame_id");
    poseFrame->add_value("world");
    poseMsg.set_name(this->Name());
    gz::msgs::Set(&poseMsg, opticalPose);
    this->opticalPosePub.Publish(poseMsg);
  }

  return true;
}

}  // namespace gs_sensors_gz
