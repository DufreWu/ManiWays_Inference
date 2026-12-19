#include "control.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#ifdef WITH_FRANKA
#include <franka/robot.h>

void execute(franka::Robot& robot, const Limits& limits, Q observed, Q step) {
    double elapsed = 0;
    Q start{};
    bool first = true;
    robot.control([&](const franka::RobotState& state, franka::Duration period)
                      -> franka::JointPositions {
        if (first) {
            start = state.q_d;
            limits.check(start, step);
            first = false;
        }
        limits.check(state.q, Q{});
        for (int i = 0; i < 7; ++i)
            if (std::abs(state.q[i] - state.q_d[i]) > 0.02 ||
                (elapsed == 0 && std::abs(observed[i] - state.q[i]) > 0.005))
                throw std::runtime_error("unexpected joint state");
        elapsed += period.toSec();
        franka::JointPositions command(interpolate(start, step, elapsed / limits.duration));
        if (elapsed >= limits.duration) return franka::MotionFinished(command);
        return command;
    });
}
#endif

int main(int argc, char** argv) try {
    if (argc != 19) throw std::runtime_error("launch via robot.robot_server");
    Limits limits{};
    limits.duration = std::stod(argv[3]);
    limits.delta = std::stod(argv[4]);
    for (int i = 0; i < 7; ++i) {
        limits.low[i] = std::stod(argv[5 + i]);
        limits.high[i] = std::stod(argv[12 + i]);
    }
    Q q{0, 0, 0, -1.5, 0, 1.5, 0};
#ifdef WITH_FRANKA
    std::unique_ptr<franka::Robot> robot;
    if (std::string(argv[1]) == "hardware")
        robot = std::make_unique<franka::Robot>(argv[2]);
    else
#endif
    if (std::string(argv[1]) != "sim") throw std::runtime_error("unsupported mode");
    bool ready = false;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "state") {
#ifdef WITH_FRANKA
            if (robot) q = robot->readOnce().q;
#endif
            limits.check(q, Q{});
            for (double x : q) std::cout << std::setprecision(17) << x << ' ';
            std::cout << std::endl;
            ready = true;
            continue;
        }
        std::istringstream input(line);
        std::string op;
        if (!ready || !(input >> op) || op != "move") return 2;
        ready = false;
        Q step{};
        for (auto& x : step) if (!(input >> x)) return 2;
        if (input >> op) return 2;
        limits.check(q, step);
        if (step != Q{}) {
#ifdef WITH_FRANKA
            if (robot) execute(*robot, limits, q, step);
            else
#endif
            q = interpolate(q, step, 1.);
        }
        std::cout << "done" << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
