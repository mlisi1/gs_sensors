cmake_minimum_required(VERSION 3.16)
project(gs_sensors_gz CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

# ROS 2 Jazzy ships Gazebo Harmonic through *_vendor packages; finding the
# vendor package puts the unversioned gz-* CMake configs on the path.
foreach(vendor gz_sim gz_sensors gz_plugin gz_transport gz_msgs gz_math sdformat)
  find_package(${vendor}_vendor REQUIRED)
endforeach()
find_package(gz-sim REQUIRED)
find_package(gz-sensors REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)
find_package(gz-transport REQUIRED)
find_package(gz-msgs REQUIRED)
find_package(gz-math REQUIRED)
find_package(sdformat REQUIRED)

# Option A of docs/phase2_plan.md: an embedded interpreter running
# gs_sensor_core (the same Python the phase-1 node runs).
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Embed)
find_package(pybind11 2.6 REQUIRED CONFIG)
# The runtime re-opens libpython RTLD_GLOBAL by its soname (PythonThread.cc).
get_filename_component(_libpython_real "${Python_LIBRARIES}" REALPATH)
get_filename_component(_libpython_name "${_libpython_real}" NAME)

# One plugin library: the gz::sim::System that creates and drives the
# gs_camera sensors. Load it in a world with
#   <plugin filename="gs_sensors_gz" name="gs_sensors_gz::GsCameraSystem"/>
add_library(${PROJECT_NAME} SHARED
  src/GsCameraConfig.cc
  src/GsCameraSensor.cc
  src/OverlaySource.cc
  src/GsCameraSystem.cc
  src/PythonBackend.cc
  src/PythonScene.cc
  src/PythonThread.cc
)
# pybind11 types must stay hidden; GZ_ADD_PLUGIN exports what gz needs.
set_target_properties(${PROJECT_NAME} PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(${PROJECT_NAME} PRIVATE
  GS_SENSORS_GZ_LIBPYTHON="${_libpython_name}")
target_link_libraries(${PROJECT_NAME} PRIVATE
  gz-sim::gz-sim
  gz-sensors::gz-sensors
  gz-plugin::register
  gz-transport::gz-transport
  gz-msgs::gz-msgs
  gz-math::gz-math
  sdformat::sdformat
  pybind11::embed
)

install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)
# worlds/ holds dev test worlds whose model/profile paths point into this
# source tree, so they are not installed; run them from the source tree.

# Sourcing the workspace lets gz-sim find the plugin by name.
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")

ament_package()
