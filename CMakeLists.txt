cmake_minimum_required(VERSION 3.16)
project(maniways_robot LANGUAGES CXX)

option(WITH_FRANKA "Build libfranka hardware targets (physical motion remains opt-in)" OFF)
set(FRANKA_DIR "" CACHE PATH "Path containing FrankaConfig.cmake")
find_package(Threads REQUIRED)

add_executable(franka_controller
    robot/franka_controller.cpp
    robot/safety_monitor.cpp
    robot/trajectory_generator.cpp)
target_compile_features(franka_controller PRIVATE cxx_std_17)
target_include_directories(franka_controller PRIVATE robot)
target_link_libraries(franka_controller PRIVATE Threads::Threads)

if(WITH_FRANKA)
    find_package(Franka REQUIRED CONFIG HINTS
        "${FRANKA_DIR}"
        "/opt/ros/noetic/lib/x86_64-linux-gnu/cmake/Franka"
        "/usr/local/lib/cmake/Franka")
    target_compile_definitions(franka_controller PRIVATE WITH_FRANKA)
    target_link_libraries(franka_controller PRIVATE Franka::Franka)

    add_executable(read_robot robot/read_robot.cpp)
    target_compile_features(read_robot PRIVATE cxx_std_17)
    target_link_libraries(read_robot PRIVATE Franka::Franka)
endif()

add_executable(trajectory_queue_test robot/trajectory_queue_test.cpp)
target_compile_features(trajectory_queue_test PRIVATE cxx_std_17)
target_include_directories(trajectory_queue_test PRIVATE robot)
target_link_libraries(trajectory_queue_test PRIVATE Threads::Threads)
