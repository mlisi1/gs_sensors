// gz-sim system that loads the world's splat model and creates, drives and
// removes the gs_camera sensors rendering it. Once per world:
//   <plugin filename="gs_sensors_gz" name="gs_sensors_gz::GsCameraSystem">
//     <model>path/to/model</model>
//     <gs_frame_transform>world_to_model.json</gs_frame_transform>
//     <!-- optional model-loading options: opacity_threshold, ... -->
//   </plugin>
#ifndef GS_SENSORS_GZ_GSCAMERASYSTEM_HH_
#define GS_SENSORS_GZ_GSCAMERASYSTEM_HH_

#include <memory>
#include <unordered_map>

#include <gz/sim/System.hh>

#include "GsCameraSensor.hh"
#include "PythonScene.hh"

namespace gs_sensors_gz
{
class GsCameraSystem : public gz::sim::System,
                       public gz::sim::ISystemConfigure,
                       public gz::sim::ISystemPreUpdate,
                       public gz::sim::ISystemPostUpdate,
                       public gz::sim::ISystemReset
{
public:
  /// \brief Destroys the sensors, then returns the GIL to gz-sim's thread.
  ~GsCameraSystem() override;

  /// \brief Load the scene, before the world's first step, so cameras
  /// (also on robots spawned later) only build their pipelines.
  void Configure(const gz::sim::Entity &_entity,
                 const std::shared_ptr<const sdf::Element> &_sdf,
                 gz::sim::EntityComponentManager &_ecm,
                 gz::sim::EventManager &_eventMgr) override;

  /// \brief Create sensors for new gs_camera entities.
  void PreUpdate(const gz::sim::UpdateInfo &_info,
                 gz::sim::EntityComponentManager &_ecm) override;

  /// \brief Feed each sensor its pose and render the ones that are due.
  void PostUpdate(const gz::sim::UpdateInfo &_info,
                  const gz::sim::EntityComponentManager &_ecm) override;

  /// \brief Re-arm rate gating after a world reset rewinds sim time.
  void Reset(const gz::sim::UpdateInfo &_info,
             gz::sim::EntityComponentManager &_ecm) override;

private:
  void RemoveSensorEntities(const gz::sim::EntityComponentManager &_ecm);

  /// \brief Put the overlay rgbd_camera of a gs_camera (<overlay>) on the
  /// same link and pose, with the splat canvas's size and intrinsics.
  void CreateOverlayCamera(const GsCameraSensor &_sensor,
                           gz::sim::Entity _sensorEntity,
                           gz::sim::Entity _link,
                           gz::sim::EntityComponentManager &_ecm);

  /// For creating overlay cameras (set in Configure, outlives the system).
  gz::sim::EventManager *eventMgr{nullptr};

  /// The world's model; null if the <plugin> block is invalid.
  std::shared_ptr<PythonScene> scene;

  std::unordered_map<gz::sim::Entity, std::unique_ptr<GsCameraSensor>>
      sensors;
};

}  // namespace gs_sensors_gz

#endif
