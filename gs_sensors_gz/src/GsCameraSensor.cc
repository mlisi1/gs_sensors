#include "GsCameraSensor.hh"

#include <gz/common/Console.hh>
#include <gz/msgs/camera_info.pb.h>
#include <gz/msgs/image.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/sensors/Util.hh>

#include "Frames.hh"
#include "PythonBackend.hh"

namespace gs_sensors_gz
{
namespace
{
void SetHeaderFrameId(gz::msgs::Header *_header, const std::string &_frameId)
{
  auto *data = _header->add_data();
  data->set_key("frame_id");
  data->add_value(_frameId);
}

/// CameraInfo from the profile, as the phase-1 node publishes it
/// (ros_conversions.profile_to_camera_info): R = I, P = [K | 0].
gz::msgs::CameraInfo MakeCameraInfo(const CameraModel &_cam)
{
  gz::msgs::CameraInfo msg;
  msg.set_width(_cam.width);
  msg.set_height(_cam.height);
  auto *dist = msg.mutable_distortion();
  if (_cam.distortionModel == "rational_polynomial")
    dist->set_model(gz::msgs::CameraInfo::Distortion::RATIONAL_POLYNOMIAL);
  else if (_cam.distortionModel == "equidistant")
    dist->set_model(gz::msgs::CameraInfo::Distortion::EQUIDISTANT);
  else
    dist->set_model(gz::msgs::CameraInfo::Distortion::PLUMB_BOB);
  for (double k : _cam.distortionCoeffs)
    dist->add_k(k);
  for (double k : {_cam.fx, 0.0, _cam.cx, 0.0, _cam.fy, _cam.cy, 0.0, 0.0, 1.0})
    msg.mutable_intrinsics()->add_k(k);
  for (double p : {_cam.fx, 0.0, _cam.cx, 0.0, 0.0, _cam.fy, _cam.cy, 0.0,
                   0.0, 0.0, 1.0, 0.0})
    msg.mutable_projection()->add_p(p);
  for (double r : {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0})
    msg.add_rectification_matrix(r);
  return msg;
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

  this->backend = PythonBackend::Create(this->config, this->Name());
  if (!this->backend)
    return false;
  const CameraModel &cam = this->backend->Camera();

  // The profile describes the real camera; SDF can still override the
  // two values Gazebo has its own elements for.
  const sdf::ElementPtr elem = _sdf.Element();
  if (!elem->HasElement("update_rate") || this->UpdateRate() <= 0.0)
    this->SetUpdateRate(cam.updateRate);
  this->opticalFrameId =
      elem->HasElement("gz_frame_id") ? this->FrameId() : cam.frameId;

  // Same topic layout as gz-sensors' RGBD camera.
  this->imagePub = this->node.Advertise<gz::msgs::Image>(
      this->Topic() + "/image");
  this->depthPub = this->node.Advertise<gz::msgs::Image>(
      this->Topic() + "/depth_image");
  this->infoPub = this->node.Advertise<gz::msgs::CameraInfo>(
      this->Topic() + "/camera_info");
  if (!this->imagePub || !this->depthPub || !this->infoPub)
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
        << cam.width << "x" << cam.height << " at " << this->UpdateRate()
        << " Hz on [" << this->Topic() << "/*], frame_id ["
        << this->opticalFrameId << "].\n";
  return true;
}

void GsCameraSensor::SetWorldPose(const gz::math::Pose3d &_pose)
{
  this->worldPose = _pose;
}

bool GsCameraSensor::Update(const std::chrono::steady_clock::duration &_now)
{
  const gz::math::Pose3d opticalPose = OpticalWorldPose(this->worldPose);
  if (!this->backend->Render(opticalPose, this->frame))
    return false;

  gz::msgs::Header header;
  *header.mutable_stamp() = gz::msgs::Convert(_now);
  SetHeaderFrameId(&header, this->opticalFrameId);

  gz::msgs::Image rgbMsg;
  *rgbMsg.mutable_header() = header;
  this->AddSequence(rgbMsg.mutable_header(), "rgb");
  rgbMsg.set_width(this->frame.width);
  rgbMsg.set_height(this->frame.height);
  rgbMsg.set_step(this->frame.width * 3);
  rgbMsg.set_pixel_format_type(gz::msgs::PixelFormatType::RGB_INT8);
  rgbMsg.set_data(this->frame.rgb.data(), this->frame.rgb.size());
  this->imagePub.Publish(rgbMsg);

  if (this->frame.depthFormat != DepthFormat::kNone)
  {
    const bool mm = this->frame.depthFormat == DepthFormat::kUInt16Millimetres;
    gz::msgs::Image depthMsg;
    *depthMsg.mutable_header() = header;
    this->AddSequence(depthMsg.mutable_header(), "depth");
    depthMsg.set_width(this->frame.width);
    depthMsg.set_height(this->frame.height);
    depthMsg.set_step(this->frame.width * (mm ? 2 : 4));
    depthMsg.set_pixel_format_type(mm ? gz::msgs::PixelFormatType::L_INT16
                                      : gz::msgs::PixelFormatType::R_FLOAT32);
    depthMsg.set_data(this->frame.depth.data(), this->frame.depth.size());
    this->depthPub.Publish(depthMsg);
  }

  gz::msgs::CameraInfo infoMsg = MakeCameraInfo(this->backend->Camera());
  *infoMsg.mutable_header() = header;
  this->infoPub.Publish(infoMsg);

  if (this->opticalPosePub)
  {
    // The exact pose this frame was rendered at, in the world frame.
    gz::msgs::Pose poseMsg;
    *poseMsg.mutable_header()->mutable_stamp() = header.stamp();
    SetHeaderFrameId(poseMsg.mutable_header(), "world");
    poseMsg.set_name(this->Name());
    gz::msgs::Set(&poseMsg, opticalPose);
    this->opticalPosePub.Publish(poseMsg);
  }
  return true;
}

}  // namespace gs_sensors_gz
