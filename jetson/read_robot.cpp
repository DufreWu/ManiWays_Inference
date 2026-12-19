#include <franka/robot.h>
#include <franka/exception.h>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: read_robot ROBOT_IP\n";
        return 1;
    }

    try {
        franka::Robot robot(argv[1]);
        auto state = robot.readOnce();

        for (int i = 0; i < 7; i++) {
            std::cout << "Joint " << i + 1
                      << ": " << state.q[i]
                      << " rad\n";
        }
    } catch (const franka::Exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }

    return 0;
}