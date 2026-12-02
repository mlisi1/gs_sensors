// gz-sim system that creates, drives and removes gs_camera sensors. Load
// once per world:
//   <plugin filename="gs_sensors_gz" name="gs_sensors_gz::GsCameraSystem"/>
#ifndef GS_SENSORS_GZ_GSCAMERASYSTEM_HH_
#define GS_SENSORS_GZ_GSCAMERASYSTEM_HH_

#include <memory>
#include <unordered_map>

#include <gz/sim/System.hh>

#include "GsCameraSensor.hh"

namespace gs_sensors_gz
{
class GsCameraSystem : public gz::sim::System,
                       public gz::sim::ISystemPreUpdate,
                       public gz::sim::ISystemPostUpdate,
                       public gz::sim::ISystemReset
{
public:
  /// \brief Destroys the sensors, then returns the GIL to gz-sim's thread.
  ~GsCameraSystem() override;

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

  std::unordered_map<gz::sim::Entity, std::unique_ptr<GsCameraSensor>>
      sensors;
};

}  // namespace gs_sensors_gz

#endif
