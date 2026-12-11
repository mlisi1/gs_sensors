#include "GsCameraSensor.hh"

#include <iomanip>
#include <sstream>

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

void GsCameraSensor::SetScene(std::shared_ptr<PythonScene> _scene)
{
  this->scene = std::move(_scene);
}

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

  if (!this->scene)
  {
    gzerr << "gs_camera sensor [" << this->Name() << "]: no scene (the "
          << "GsCameraSystem <plugin> has no valid <model>).\n";
    return false;
  }
  this->backend =
      PythonBackend::Create(this->config, this->scene, this->Name());
  if (!this->backend)
    return false;
  const CameraModel &cam = this->backend->Camera();

  // The profile describes the real camera; SDF can still override the
  // two values Gazebo has its own elements for.
  const sdf::ElementPtr elem = _sdf.Element();
  if (!elem->HasElement("update_rate") || this->UpdateRate() <= 0.0)
    this->SetUpdateRate(cam.updateRate);
  if (!this->config.frameId.empty())
    this->opticalFrameId = this->config.frameId;
  else if (elem->HasElement("gz_frame_id"))
    this->opticalFrameId = this->FrameId();
  else
    this->opticalFrameId = cam.frameId;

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

GsCameraSensor::~GsCameraSensor()
{
  // Join the worker before the backend and publishers it uses go away.
  this->worker.reset();
}

void GsCameraSensor::EnableOverlay()
{
  const CameraModel &cam = this->backend->Camera();
  this->overlay = std::make_unique<OverlaySource>(
      this->OverlayTopic(), cam.canvasWidth, cam.canvasHeight);
}

void GsCameraSensor::SetWorldPose(const gz::math::Pose3d &_pose)
{
  this->worldPose = _pose;
}

void GsCameraSensor::SetSimTime(const Duration &_now)
{
  this->latestSimNs.store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(_now).count(),
      std::memory_order_relaxed);
}

void GsCameraSensor::WarmUp()
{
  const gz::math::Pose3d opticalPose = OpticalWorldPose(this->worldPose);
  std::ostringstream times;
  for (int i = 0; i < 2; ++i)
  {
    const auto t0 = WallClock::now();
    if (!this->backend->Render(opticalPose, this->frame))
      return;
    times << (i ? ", " : "") << std::fixed << std::setprecision(1)
          << std::chrono::duration<double, std::milli>(
                 WallClock::now() - t0).count() << " ms";
  }
  gzmsg << "gs_camera sensor [" << this->Name() << "] warm-up renders: "
        << times.str() << ".\n";
}

void GsCameraSensor::SetRealTimeFactor(double _rtf)
{
  this->realTimeFactor = _rtf;
}

TimingMode GsCameraSensor::EffectiveTiming() const
{
  if (this->config.timing != TimingMode::kAuto)
    return this->config.timing;
  // Async keeps physics at real time; uncapped or faster than real time,
  // physics outruns the renders and async frames lag by seconds.
  const bool capped = this->realTimeFactor > 0.0 && this->realTimeFactor <= 1.0;
  return capped ? TimingMode::kAsync : TimingMode::kSync;
}

void GsCameraSensor::CountDueFrame(bool _dropped)
{
  const auto now = WallClock::now();
  if (this->dueInWindow == 0)
    this->dropWindowStart = now;
  ++this->dueInWindow;
  if (_dropped)
    ++this->droppedInWindow;
  if (now - this->dropWindowStart < std::chrono::seconds(5))
    return;
  if (this->droppedInWindow * 20 > this->dueInWindow)  // > 5%
  {
    gzwarn << "gs_camera sensor [" << this->Name() << "]: dropped "
           << this->droppedInWindow << " of " << this->dueInWindow
           << " frames in the last "
           << std::chrono::duration_cast<std::chrono::seconds>(
                  now - this->dropWindowStart).count()
           << " s (async: renders can't keep " << this->UpdateRate()
           << " Hz). Lower update_rate/supersample, or use "
           << "<timing>sync</timing> to slow the world instead.\n";
  }
  this->dueInWindow = 0;
  this->droppedInWindow = 0;
}

bool GsCameraSensor::Update(const Duration &_now)
{
  const gz::math::Pose3d opticalPose = OpticalWorldPose(this->worldPose);
  const auto due = WallClock::now();
  const TimingMode timing = this->EffectiveTiming();
  if (this->config.timing == TimingMode::kAuto && timing != this->lastTiming)
  {
    gzmsg << "gs_camera sensor [" << this->Name() << "]: timing auto -> "
          << (timing == TimingMode::kAsync ? "async" : "sync")
          << " (real_time_factor " << this->realTimeFactor << ").\n";
  }
  this->lastTiming = timing;

  if (!this->worker)
    this->worker = std::make_unique<RenderWorker>();
  if (timing == TimingMode::kSync)
  {
    // After an auto switch from async, the worker may still be rendering
    // with the same backend and frame buffer. Then on the worker, not
    // here: GsCameraSystem starts every due sync camera before waiting
    // for any (FinishSync), so with <python_threads> > 1 they render at
    // once and the step waits for the slowest, not their sum.
    this->worker->WaitIdle();
    this->worker->TrySubmit([this, opticalPose, _now, due]
        { this->RenderAndPublish(opticalPose, _now, due, false); });
    this->syncInFlight = true;
    return true;
  }

  // Pose and stamp are this step's snapshot; the frame lands later.
  const bool accepted = this->worker->TrySubmit([this, opticalPose, _now, due]
      { this->RenderAndPublish(opticalPose, _now, due, true); });
  if (!accepted)
    this->dropped.fetch_add(1, std::memory_order_relaxed);
  this->CountDueFrame(!accepted);
  return true;
}

void GsCameraSensor::FinishSync()
{
  if (!this->syncInFlight)
    return;
  this->worker->WaitIdle();
  this->syncInFlight = false;
}

bool GsCameraSensor::RenderAndPublish(const gz::math::Pose3d &_opticalPose,
                                      const Duration &_now,
                                      WallClock::time_point _due, bool _async)
{
  // Called by the backend once the splats are rendered: waiting for the
  // overlay (Gazebo renders it meanwhile) overlaps the splat render.
  auto getOverlay = [&]() -> const OverlayFrame *
  {
    const OverlayFrame *overlayIn = nullptr;
    const int64_t stampNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(_now).count();
    const auto period = int64_t(1e9 / this->UpdateRate());
    // Sync blocks the simulation step, and Gazebo only renders this step's
    // overlay after the step: waiting would always time out (measured: the
    // full timeout every frame, RTF 0.72 -> 0.22). Take what has arrived,
    // the previous overlay frame (one camera period old) at worst.
    const double timeoutMs = _async ? this->config.overlayTimeoutMs : 0.0;
    switch (this->overlay->Get(stampNs, timeoutMs,
                               period / 4, 2 * period, this->overlayFrame))
    {
      case OverlaySource::Match::kExact:
        ++this->overlayExact;
        overlayIn = &this->overlayFrame;
        break;
      case OverlaySource::Match::kOlder:
        ++this->overlayOlder;
        overlayIn = &this->overlayFrame;
        break;
      case OverlaySource::Match::kNone:
        ++this->overlayNone;
        break;
    }
    const auto now = WallClock::now();
    if (overlayIn)
    {
      this->lastOverlaySeen = now;
      this->overlaySeenOnce = true;
    }
    else if (now - this->lastOverlaySeen >
                 std::chrono::seconds(this->overlaySeenOnce ? 5 : 20) &&
             now - this->lastOverlayWarning > std::chrono::seconds(10))
    {
      this->lastOverlayWarning = now;
      gzwarn << "gs_camera sensor [" << this->Name() << "]: no overlay frames "
             << "on [" << this->OverlayTopic() << "/*] for "
             << (this->overlaySeenOnce ? 5 : 20) << " s; rendering "
             << "without them. The world needs gz-sim's Sensors system with "
             << "<render_engine>ogre2</render_engine> (and gz sim "
             << "--headless-rendering without a display).\n";
    }
    return overlayIn;
  };
  OverlayProvider provider;
  if (this->overlay)
    provider = getOverlay;
  if (!this->backend->Render(_opticalPose, this->frame, provider))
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
    gz::msgs::Set(&poseMsg, _opticalPose);
    this->opticalPosePub.Publish(poseMsg);
  }

  this->ReportTiming(_now,
      std::chrono::duration<double>(WallClock::now() - _due).count(), _due,
      _async);
  return true;
}

void GsCameraSensor::ReportTiming(const Duration &_stamp,
                                  double _updateSeconds,
                                  WallClock::time_point _due, bool _async)
{
  const double periodMs = 1000.0 / this->UpdateRate();
  const double renderMs = this->frame.renderSeconds * 1000.0;
  const auto now = WallClock::now();
  const bool async = _async;

  // Always on, like the phase-1 node: the one number that says the
  // camera can't keep its rate in real time.
  if (renderMs > periodMs && now - this->lastBudgetWarning > std::chrono::seconds(5))
  {
    this->lastBudgetWarning = now;
    gzwarn << "gs_camera sensor [" << this->Name() << "]: render took "
           << std::fixed << std::setprecision(1) << renderMs
           << " ms, over the " << periodMs << " ms budget at "
           << this->UpdateRate() << " Hz; "
           << (async ? "frames will be dropped."
                     : "the simulation runs slower than real time.")
           << "\n";
  }

  if (!this->config.debug || now - this->lastDebugLog < std::chrono::seconds(1))
    return;
  this->lastDebugLog = now;
  std::ostringstream msg;
  msg << std::fixed << std::setprecision(1) << "gs_camera sensor ["
      << this->Name() << "]: rendered " << this->frame.numRendered << " / "
      << this->backend->TotalSplats() << " splats in " << renderMs
      << " ms (update " << _updateSeconds * 1000.0 << " ms)";
  if (async)
  {
    const auto stampNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(_stamp).count();
    const double simLagMs =
        (this->latestSimNs.load(std::memory_order_relaxed) - stampNs) / 1e6;
    msg << ", latency " << std::chrono::duration<double, std::milli>(
               now - _due).count()
        << " ms wall / " << simLagMs << " ms sim, dropped "
        << this->dropped.exchange(0, std::memory_order_relaxed)
        << " frames in the last second";
  }
  if (this->overlay)
  {
    msg << "; overlay: " << this->frame.overlayPixels << " px, frames exact "
        << this->overlayExact.exchange(0) << " / older "
        << this->overlayOlder.exchange(0) << " / none "
        << this->overlayNone.exchange(0) << " in the last second";
  }
  gzmsg << msg.str() << ".\n";
}

}  // namespace gs_sensors_gz
