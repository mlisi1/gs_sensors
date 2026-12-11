#include "GsCameraSystem.hh"

#include "PythonThread.hh"

#include <gz/common/Console.hh>
#include <gz/plugin/Register.hh>
#include <gz/sensors/Util.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/CustomSensor.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <gz/sim/components/Physics.hh>
#include <gz/sim/components/World.hh>
#include <gz/sim/components/Sensor.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/sim/SdfEntityCreator.hh>

#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

#include <sdf/Root.hh>
#include <sdf/Model.hh>
#include <sdf/Link.hh>

namespace gs_sensors_gz
{
GsCameraSystem::~GsCameraSystem()
{
  // Sensors first: they finish their renders and drop their pipelines on
  // the Python thread. Then gz-sim's thread gets its GIL back as it was.
  this->sensors.clear();
  this->scene.reset();
  PythonThread::ReturnBorrowedGil();
}

void GsCameraSystem::Configure(const gz::sim::Entity &,
                               const std::shared_ptr<const sdf::Element> &_sdf,
                               gz::sim::EntityComponentManager &,
                               gz::sim::EventManager &_eventMgr)
{
  this->eventMgr = &_eventMgr;
  // Clone: the parser takes a mutable element. gz-sim 8 hands world
  // plugins an element without its file path, so relative paths resolve
  // against the working directory and GZ_SIM_RESOURCE_PATH.
  auto cfg = ParseGsSceneConfig(_sdf->Clone());
  if (!cfg)
  {
    gzerr << "GsCameraSystem: no scene, gs_camera sensors in this world "
          << "won't be created.\n";
    return;
  }
  if (!PythonThread::SetThreadCount(cfg->pythonThreads) && cfg->pythonThreads != kDefaultPythonThreads)
  {
    gzwarn << "GsCameraSystem: <python_threads> ignored, Python already "
           << "started in this process.\n";
  }
  this->scene = PythonScene::Create(*cfg);
  if (this->scene)
  {
    gzmsg << "GsCameraSystem: scene loaded, " << this->scene->TotalSplats()
          << " splats from [" << cfg->model << "].\n";
  }
}

void GsCameraSystem::PreUpdate(const gz::sim::UpdateInfo &,
                               gz::sim::EntityComponentManager &_ecm)
{
  // gs_cameras with <overlay>, and their links.
  std::vector<std::pair<gz::sim::Entity, gz::sim::Entity>> overlays;
  _ecm.EachNew<gz::sim::components::CustomSensor,
               gz::sim::components::ParentEntity>(
    [&](const gz::sim::Entity &_entity,
        const gz::sim::components::CustomSensor *_custom,
        const gz::sim::components::ParentEntity *_parent) -> bool
    {
      // Other systems may own other custom sensor types in the same world.
      if (gz::sensors::customType(_custom->Data()) != kGsCameraType)
        return true;

      // Scoped name without the world, as gz-sim's own sensors use.
      const std::string scopedName = gz::sim::removeParentScope(
          gz::sim::scopedName(_entity, _ecm, "::", false), "::");
      sdf::Sensor data = _custom->Data();
      data.SetName(scopedName);
      if (data.Topic().empty())
        data.SetTopic(gz::sim::scopedName(_entity, _ecm) + "/gs_camera");

      // What SensorFactory::CreateSensor does, plus the scene.
      auto sensor = std::make_unique<GsCameraSensor>();
      sensor->SetScene(this->scene);
      if (!sensor->Load(data) || !sensor->Init())
      {
        gzerr << "Failed to create gs_camera sensor [" << scopedName
              << "].\n";
        return true;
      }
      const auto *parentName =
          _ecm.Component<gz::sim::components::Name>(_parent->Data());
      if (parentName)
        sensor->SetParent(parentName->Data());

      // Pay the first-render JIT cost now, at the real initial pose,
      // instead of stalling a later step.
      sensor->SetWorldPose(gz::sim::worldPose(_entity, _ecm));
      sensor->WarmUp();

      _ecm.CreateComponent(_entity,
          gz::sim::components::SensorTopic(sensor->Topic()));
      if (sensor->Config().overlay)
      {
        sensor->EnableOverlay();
        overlays.emplace_back(_entity, _parent->Data());
      }
      this->sensors.emplace(_entity, std::move(sensor));
      return true;
    });
  // Not inside EachNew: creating entities while iterating them.
  for (const auto &[entity, link] : overlays)
    this->CreateOverlayCamera(*this->sensors.at(entity), entity, link, _ecm);
}

void GsCameraSystem::CreateOverlayCamera(const GsCameraSensor &_sensor,
                                         gz::sim::Entity _sensorEntity,
                                         gz::sim::Entity _link,
                                         gz::sim::EntityComponentManager &_ecm)
{
  const CameraModel &cam = _sensor.Camera();
  gz::math::Pose3d pose;
  if (const auto *p = _ecm.Component<gz::sim::components::Pose>(_sensorEntity))
    pose = p->Data();
  // gz-rendering puts pixel centres at +0.5 (measured: a sphere lands
  // 0.50 px up-left of its ROS-convention projection otherwise).
  const double hfov = 2.0 * std::atan(cam.canvasWidth / (2.0 * cam.canvasFx));
  std::ostringstream xml;
  xml << std::setprecision(17)
      << "<sdf version='1.9'><model name='m'><link name='l'>"
      << "<sensor name='overlay' type='rgbd_camera'>"
      << "<pose>" << pose.Pos().X() << " " << pose.Pos().Y() << " "
      << pose.Pos().Z() << " " << pose.Rot().Roll() << " "
      << pose.Rot().Pitch() << " " << pose.Rot().Yaw() << "</pose>"
      << "<update_rate>" << _sensor.UpdateRate() << "</update_rate>"
      << "<always_on>1</always_on>"
      << "<topic>" << _sensor.OverlayTopic() << "</topic>"
      << "<camera><horizontal_fov>" << hfov << "</horizontal_fov>"
      << "<image><width>" << cam.canvasWidth << "</width><height>"
      << cam.canvasHeight << "</height><format>R8G8B8</format></image>"
      << "<clip><near>0.05</near><far>100</far></clip>"
      << "<lens><intrinsics><fx>" << cam.canvasFx << "</fx><fy>"
      << cam.canvasFy << "</fy><cx>" << cam.canvasCx + 0.5 << "</cx><cy>"
      << cam.canvasCy + 0.5 << "</cy><s>0</s></intrinsics></lens>"
      << "</camera></sensor></link></model></sdf>";
  sdf::Root root;
  const sdf::Errors errors = root.LoadSdfString(xml.str());
  const sdf::Sensor *sensorSdf =
      root.Model() && root.Model()->LinkByIndex(0)
          ? root.Model()->LinkByIndex(0)->SensorByIndex(0) : nullptr;
  if (!errors.empty() || !sensorSdf)
  {
    gzerr << "gs_camera sensor [" << _sensor.Name()
          << "]: cannot build its overlay camera:\n";
    for (const auto &e : errors)
      gzerr << "  " << e.Message() << "\n";
    return;
  }
  sdf::Sensor overlaySdf = *sensorSdf;
  // Named after the gs_camera so it's recognisable, e.g. in the GUI.
  const std::string &full = _sensor.Name();
  const auto colon = full.rfind("::");
  overlaySdf.SetName((colon == std::string::npos ? full : full.substr(colon + 2)) +
                     "_overlay");
  gz::sim::SdfEntityCreator creator(_ecm, *this->eventMgr);
  const gz::sim::Entity overlay = creator.CreateEntities(&overlaySdf);
  creator.SetParent(overlay, _link);
  gzmsg << "gs_camera sensor [" << _sensor.Name() << "]: overlay "
        << "rgbd_camera " << cam.canvasWidth << "x" << cam.canvasHeight
        << " on [" << _sensor.OverlayTopic() << "/*].\n";
}

void GsCameraSystem::PostUpdate(const gz::sim::UpdateInfo &_info,
                                const gz::sim::EntityComponentManager &_ecm)
{
  // The world's current real-time cap, for <timing>auto</timing>. The
  // Physics component follows runtime changes (set_physics service).
  double rtf = 1.0;
  const auto world = _ecm.EntityByComponents(gz::sim::components::World());
  if (const auto *physics =
        _ecm.Component<gz::sim::components::Physics>(world))
  {
    rtf = physics->Data().RealTimeFactor();
  }

  if (!_info.paused)
  {
    for (auto &[entity, sensor] : this->sensors)
    {
      sensor->SetRealTimeFactor(rtf);
      // Pose and render come from the same step: no pose lag, and the
      // stamp is exactly this step's sim time.
      sensor->SetSimTime(_info.simTime);
      sensor->SetWorldPose(gz::sim::worldPose(entity, _ecm));
      sensor->Update(_info.simTime, false);
    }
    // Sync frames were all started above; the step ends once they're out.
    for (auto &[entity, sensor] : this->sensors)
      sensor->FinishSync();
  }
  this->RemoveSensorEntities(_ecm);
}

void GsCameraSystem::Reset(const gz::sim::UpdateInfo &_info,
                           gz::sim::EntityComponentManager &)
{
  for (auto &[entity, sensor] : this->sensors)
    sensor->SetNextDataUpdateTime(_info.simTime);
}

void GsCameraSystem::RemoveSensorEntities(
    const gz::sim::EntityComponentManager &_ecm)
{
  _ecm.EachRemoved<gz::sim::components::CustomSensor>(
    [&](const gz::sim::Entity &_entity,
        const gz::sim::components::CustomSensor *) -> bool
    {
      if (this->sensors.erase(_entity) > 0)
        gzmsg << "Removed gs_camera sensor on entity [" << _entity
              << "].\n";
      return true;
    });
}

}  // namespace gs_sensors_gz

GZ_ADD_PLUGIN(gs_sensors_gz::GsCameraSystem, gz::sim::System,
              gs_sensors_gz::GsCameraSystem::ISystemConfigure,
              gs_sensors_gz::GsCameraSystem::ISystemPreUpdate,
              gs_sensors_gz::GsCameraSystem::ISystemPostUpdate,
              gs_sensors_gz::GsCameraSystem::ISystemReset)
