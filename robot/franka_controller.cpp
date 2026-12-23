#include "control.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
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

void execute_trajectory(franka::Robot& robot, const Limits& limits,
                        const Q& observed, const std::vector<TrajectorySegment>& segments) {
    double elapsed = 0.;
    std::size_t active = 0;
    Q start{};
    Q command{};
    bool first = true;
    robot.control([&](const franka::RobotState& state, franka::Duration period)
                      -> franka::JointPositions {
        if (first) {
            start = state.q_d;
            command = start;
            for (int joint = 0; joint < 7; ++joint) {
                if (std::abs(observed[joint] - state.q[joint]) > 0.005)
                    throw std::runtime_error("unexpected trajectory start state");
            }
            first = false;
        }
        for (int joint = 0; joint < 7; ++joint) {
            if (std::abs(state.q[joint] - state.q_d[joint]) > 0.02)
                throw std::runtime_error("unexpected joint tracking state");
        }
        elapsed += period.toSec();
        if (elapsed >= segments[active].duration) {
            elapsed -= segments[active].duration;
            start = segments[active].target;
            ++active;
            if (active == segments.size())
                return franka::MotionFinished(franka::JointPositions(start));
        }
        const auto& segment = segments[active];
        command = interpolate(start, segment, elapsed / segment.duration);
        for (int joint = 0; joint < 7; ++joint) {
            if (!std::isfinite(command[joint]) || command[joint] < limits.low[joint]
                || command[joint] > limits.high[joint])
                throw std::runtime_error("trajectory command exceeds joint limits");
        }
        return franka::JointPositions(command);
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
        if (!ready || !(input >> op)) return 2;
        ready = false;
        if (op == "trajectory") {
            std::size_t count = 0;
            if (!(input >> count) || count == 0 || count > 64) return 2;
            std::vector<TrajectorySegment> segments(count);
            Q segment_start = q;
            for (auto& segment : segments) {
                if (!(input >> segment.duration) || !std::isfinite(segment.duration) || segment.duration <= 0)
                    return 2;
                for (auto& value : segment.target) if (!(input >> value)) return 2;
                for (auto& value : segment.start_velocity) if (!(input >> value)) return 2;
                for (auto& value : segment.end_velocity) if (!(input >> value)) return 2;
                for (auto& value : segment.start_acceleration) if (!(input >> value)) return 2;
                for (auto& value : segment.end_acceleration) if (!(input >> value)) return 2;
                Q step = segment.target;
                for (int joint = 0; joint < 7; ++joint) step[joint] -= segment_start[joint];
                for (int joint = 0; joint < 7; ++joint) {
                    if (!std::isfinite(segment.target[joint])
                        || segment.target[joint] < limits.low[joint]
                        || segment.target[joint] > limits.high[joint])
                        throw std::runtime_error("trajectory joint limit violation");
                }
                segment_start = segment.target;
            }
            if (input >> op) return 2;
            segment_start = q;
#ifdef WITH_FRANKA
            if (robot) {
                execute_trajectory(*robot, limits, q, segments);
                q = robot->readOnce().q;
                std::cout << "done" << std::endl;
                continue;
            }
#endif
            for (const auto& segment : segments) {
                const int samples = static_cast<int>(std::ceil(segment.duration / 0.001));
                for (int sample = 1; sample <= samples; ++sample) {
                    const double fraction = std::min(1., sample * 0.001 / segment.duration);
                    Q current = interpolate(segment_start, segment, fraction);
                    for (int joint = 0; joint < 7; ++joint) {
                        if (!std::isfinite(current[joint])
                            || current[joint] < limits.low[joint]
                            || current[joint] > limits.high[joint])
                            throw std::runtime_error("trajectory joint limit violation");
                    }
                }
                q = segment.target;
                segment_start = q;
            }
            std::cout << "done" << std::endl;
            continue;
        }
        if (op != "move") return 2;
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
