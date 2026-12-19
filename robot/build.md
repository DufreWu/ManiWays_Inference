cd ~/Github/ManiWays_Inference

rm -rf build

source /opt/ros/noetic/setup.bash

cmake -S . -B build \
    -DWITH_FRANKA=ON \
    -DFranka_DIR=/opt/ros/noetic/lib/x86_64-linux-gnu/cmake/Franka

cmake --build build --target read_robot -j4
cmake --build build --target franka_controller -j4