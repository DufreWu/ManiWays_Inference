#include "control.hpp"
#include "trajectory_queue.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
// The validated curve starts at the desired position q_d. A larger change between
// validation and execution means a different curve, which must be validated again.
constexpr double kPlannedStartTolerance = 1e-5;

struct ClosedLoopState {
    std::mutex mutex;
    Q measured{};   // q: joint encoders
    Q desired{};    // q_d: controller reference
    Q command{};    // last commanded position
    double segment_elapsed = 0.;
    bool active = false;
    bool completed = false;
    std::string error;
};
#ifdef WITH_FRANKA
#include <franka/robot.h>
#include <franka/gripper.h>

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

void check_planned_start(const Q& planned, const Q& desired) {
    for (int joint = 0; joint < 7; ++joint)
        if (std::abs(planned[joint] - desired[joint]) > kPlannedStartTolerance)
            throw std::runtime_error(
                "desired joint position changed since validation; validate the trajectory again");
}

void execute_trajectory(franka::Robot& robot, const Limits& limits, const Q& observed,
                        const Q& planned_start, const std::vector<TrajectorySegment>& segments) {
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
            check_planned_start(planned_start, start);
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

void execute_closed_loop(franka::Robot& robot, const Limits& limits,
                         const Q& observed, const Q& planned_start, TrajectoryQueue& queue,
                         ClosedLoopState& state) {
    double elapsed = 0.;
    Q start = observed;
    bool first = true;
    std::optional<TrajectorySegment> active_segment;
    try {
        robot.control([&](const franka::RobotState& robot_state,
                          franka::Duration period) -> franka::JointPositions {
            if (first) {
                start = robot_state.q_d;
                check_planned_start(planned_start, start);
                for (int joint = 0; joint < 7; ++joint) {
                    if (std::abs(observed[joint] - robot_state.q[joint]) > 0.005)
                        throw std::runtime_error("unexpected closed-loop start state");
                }
                active_segment = queue.advance_or_close();
                if (!active_segment)
                    throw std::runtime_error("closed-loop queue has no initial segment");
                first = false;
            }
            for (int joint = 0; joint < 7; ++joint) {
                if (std::abs(robot_state.q[joint] - robot_state.q_d[joint]) > 0.02)
                    throw std::runtime_error("unexpected closed-loop tracking state");
            }
            elapsed += period.toSec();
            if (elapsed >= active_segment->duration) {
                elapsed -= active_segment->duration;
                start = active_segment->target;
                active_segment = queue.advance_or_close();
                if (!active_segment) {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    state.measured = robot_state.q;
                    state.desired = robot_state.q_d;
                    state.command = start;
                    state.segment_elapsed = 0.;
                    return franka::MotionFinished(franka::JointPositions(start));
                }
            }
            Q command = interpolate(start, *active_segment,
                                    elapsed / active_segment->duration);
            for (int joint = 0; joint < 7; ++joint) {
                if (!std::isfinite(command[joint]) || command[joint] < limits.low[joint]
                    || command[joint] > limits.high[joint])
                    throw std::runtime_error("closed-loop command exceeds joint limits");
            }
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                state.measured = robot_state.q;
                state.desired = robot_state.q_d;
                state.command = command;
                state.segment_elapsed = elapsed;
            }
            return franka::JointPositions(command);
        });
        std::lock_guard<std::mutex> lock(state.mutex);
        state.active = false;
        state.completed = true;
    } catch (const std::exception& exc) {
        queue.close();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.active = false;
        state.completed = true;
        state.error = exc.what();
    }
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
    Q q{0, 0, 0, -1.5, 0, 1.5, 0};  // measured
    Q q_desired = q;
    Q q_command = q;
#ifdef WITH_FRANKA
    std::unique_ptr<franka::Robot> robot;
    if (std::string(argv[1]) == "hardware")
        robot = std::make_unique<franka::Robot>(argv[2]);
    else
#endif
    if (std::string(argv[1]) != "sim") throw std::runtime_error("unsupported mode");
#ifdef WITH_FRANKA
    std::unique_ptr<franka::Gripper> gripper;
    if (robot) gripper = std::make_unique<franka::Gripper>(argv[2]);
#endif
    double gripper_width = 0.08;
    bool gripper_is_grasped = false;
    bool ready = false;
    TrajectoryQueue trajectory_queue(2);
    ClosedLoopState closed_loop_state;
    std::thread closed_loop_thread;
    // Any exit path must let accepted motion finish: destroying a joinable thread
    // would terminate the process in the middle of a trajectory.
    struct JoinOnExit {
        TrajectoryQueue& queue;
        std::thread& thread;
        ~JoinOnExit() {
            queue.close();
            if (thread.joinable()) thread.join();
        }
    } join_on_exit{trajectory_queue, closed_loop_thread};
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "state") {
            // Three separate vectors: measured q, desired q_d, last command.
#ifdef WITH_FRANKA
            if (robot) {
                std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
                if (!closed_loop_state.error.empty()) {
                    std::cout << "error " << closed_loop_state.error << std::endl;
                    continue;
                }
                if (closed_loop_state.active) {
                    q = closed_loop_state.measured;
                    q_desired = closed_loop_state.desired;
                    q_command = closed_loop_state.command;
                } else {
                    const auto measured = robot->readOnce();
                    q = measured.q;
                    q_desired = measured.q_d;
                    q_command = closed_loop_state.completed ? closed_loop_state.command
                                                            : measured.q_d;
                }
            } else
#endif
            q_desired = q_command = q;
            limits.check(q, Q{});
            for (const Q* values : {&q, &q_desired, &q_command})
                for (double x : *values) std::cout << std::setprecision(17) << x << ' ';
            std::cout << std::endl;
            ready = true;
            continue;
        }
        if (line == "closed-loop-status") {
            const auto progress = trajectory_queue.progress();
            std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
            if (!closed_loop_state.error.empty()) {
                std::cout << "error " << closed_loop_state.error << std::endl;
                continue;
            }
            const char* name = closed_loop_state.active ? "active"
                : closed_loop_state.completed ? "completed" : "idle";
            double elapsed = 0.;
            if (closed_loop_state.active && progress.active_duration_s > 0.)
                elapsed = std::min(closed_loop_state.segment_elapsed, progress.active_duration_s);
            const double fraction = progress.active_duration_s > 0.
                ? elapsed / progress.active_duration_s : 0.;
            std::cout << std::setprecision(17) << name << ' ' << progress.depth << ' '
                      << progress.capacity << ' ' << progress.accepted_windows << ' '
                      << progress.completed_windows << ' ' << progress.accepted_segments << ' '
                      << progress.completed_segments + fraction << ' '
                      << progress.remaining_s - elapsed << std::endl;
            continue;
        }
        if (line == "gripper-state") {
#ifdef WITH_FRANKA
            if (gripper) {
                const auto measured = gripper->readOnce();
                gripper_width = measured.width;
                gripper_is_grasped = measured.is_grasped;
            }
#endif
            std::cout << std::setprecision(17) << gripper_width << ' '
                      << (gripper_is_grasped ? 1 : 0) << std::endl;
            ready = true;
            continue;
        }
        std::istringstream input(line);
        std::string op;
        if (!ready || !(input >> op)) return 2;
        ready = false;
        if (op == "gripper") {
            double command = 0.;
            if (!(input >> command) || !std::isfinite(command)
                || command < -1. || command > 1. || (input >> op)) return 2;
#ifdef WITH_FRANKA
            if (gripper) {
                if (command <= -0.25) {
                    const bool confirmed = gripper->grasp(0.0, 0.1, 20.0, 0.005, 0.005);
                    const auto measured = gripper->readOnce();
                    gripper_width = measured.width;
                    gripper_is_grasped = measured.is_grasped && confirmed;
                    std::cout << (gripper_is_grasped ? "grasped" : "grasp-failed") << std::endl;
                } else if (command >= 0.25) {
                    const bool completed = gripper->move(0.08, 0.1);
                    const auto measured = gripper->readOnce();
                    gripper_width = measured.width;
                    gripper_is_grasped = measured.is_grasped;
                    if (!completed) throw std::runtime_error("gripper opening did not complete");
                    std::cout << "open" << std::endl;
                } else {
                    std::cout << "open" << std::endl;
                }
            } else
#endif
            {
                if (command <= -0.25) {
                    gripper_width = 0.0;
                    gripper_is_grasped = true;
                    std::cout << "grasped" << std::endl;
                } else {
                    gripper_width = 0.04;
                    gripper_is_grasped = false;
                    std::cout << "open" << std::endl;
                }
            }
            ready = true;
            continue;
        }
        if (op == "trajectory") {
            Q planned_start{};
            for (auto& value : planned_start)
                if (!(input >> value) || !std::isfinite(value)) return 2;
            std::size_t count = 0;
            if (!(input >> count) || count == 0 || count > 64) return 2;
            std::vector<TrajectorySegment> segments(count);
            for (auto& segment : segments) {
                if (!(input >> segment.duration) || !std::isfinite(segment.duration) || segment.duration <= 0)
                    return 2;
                for (auto& value : segment.target) if (!(input >> value)) return 2;
                for (auto& value : segment.start_velocity) if (!(input >> value)) return 2;
                for (auto& value : segment.end_velocity) if (!(input >> value)) return 2;
                for (auto& value : segment.start_acceleration) if (!(input >> value)) return 2;
                for (auto& value : segment.end_acceleration) if (!(input >> value)) return 2;
                for (int joint = 0; joint < 7; ++joint) {
                    if (!std::isfinite(segment.target[joint])
                        || segment.target[joint] < limits.low[joint]
                        || segment.target[joint] > limits.high[joint])
                        throw std::runtime_error("trajectory joint limit violation");
                }
            }
            if (input >> op) return 2;
            for (int joint = 0; joint < 7; ++joint)
                if (std::abs(planned_start[joint] - q_desired[joint]) > kPlannedStartTolerance)
                    throw std::runtime_error("trajectory start differs from desired position");
            Q segment_start = planned_start;
#ifdef WITH_FRANKA
            if (robot) {
                execute_trajectory(*robot, limits, q, planned_start, segments);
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
        if (op == "queue") {
            // Reject bad windows without leaving the process: earlier windows may
            // still be executing.
            try {
                Q expected_start{};
                for (auto& value : expected_start)
                    if (!(input >> value) || !std::isfinite(value))
                        throw std::runtime_error("malformed queued trajectory start");
                std::size_t count = 0;
                if (!(input >> count) || count == 0 || count > 64)
                    throw std::runtime_error("malformed queued trajectory length");
                std::vector<TrajectorySegment> segments(count);
                for (auto& segment : segments) {
                    if (!(input >> segment.duration) || !std::isfinite(segment.duration)
                        || segment.duration <= 0)
                        throw std::runtime_error("malformed queued trajectory duration");
                    for (Q* values : {&segment.target, &segment.start_velocity,
                                      &segment.end_velocity, &segment.start_acceleration,
                                      &segment.end_acceleration})
                        for (auto& value : *values)
                            if (!(input >> value) || !std::isfinite(value))
                                throw std::runtime_error("malformed queued trajectory segment");
                    for (int joint = 0; joint < 7; ++joint)
                        if (segment.target[joint] < limits.low[joint]
                            || segment.target[joint] > limits.high[joint])
                            throw std::runtime_error("queued trajectory joint limit violation");
                }
                if (input >> op) throw std::runtime_error("malformed queued trajectory");
                // Later windows are checked against the queue tail inside append(),
                // also while the last segment is executing with nothing pending.
                if (!trajectory_queue.has_tail())
                    for (int joint = 0; joint < 7; ++joint)
                        if (std::abs(expected_start[joint] - q_desired[joint])
                            > kPlannedStartTolerance)
                            throw std::runtime_error(
                                "queued trajectory start differs from controller state");
                trajectory_queue.append(segments, expected_start);
#ifdef WITH_FRANKA
                if (robot && !closed_loop_thread.joinable()) {
                    {
                        std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
                        closed_loop_state.measured = q;
                        closed_loop_state.desired = q_desired;
                        closed_loop_state.command = q_command;
                        closed_loop_state.active = true;
                    }
                    closed_loop_thread = std::thread(
                        [&robot, &limits, observed = q, expected_start, &trajectory_queue,
                         &closed_loop_state] {
                            execute_closed_loop(*robot, limits, observed, expected_start,
                                                trajectory_queue, closed_loop_state);
                        });
                }
#endif
                std::cout << "queued " << trajectory_queue.depth() << std::endl;
            } catch (const std::exception& error) {
                std::cout << "error " << error.what() << std::endl;
            }
            ready = true;
            continue;
        }
        if (op == "queue-next") {
#ifdef WITH_FRANKA
             if (robot) throw std::runtime_error("trajectory queue is simulator-only");
#endif
            if (input >> op) return 2;
            try {
                const auto segment = trajectory_queue.pop_segment();
                Q segment_start = q;
                const int samples = static_cast<int>(std::ceil(segment.duration / 0.001));
                for (int sample = 1; sample <= samples; ++sample) {
                    const double fraction = std::min(1., sample * 0.001 / segment.duration);
                    Q current = interpolate(segment_start, segment, fraction);
                    for (int joint = 0; joint < 7; ++joint) {
                        if (!std::isfinite(current[joint])
                            || current[joint] < limits.low[joint]
                            || current[joint] > limits.high[joint])
                            throw std::runtime_error("queued trajectory joint limit violation");
                    }
                }
                q = segment.target;
                trajectory_queue.complete_active();
                std::cout << "done" << std::endl;
            } catch (const std::exception& error) {
                std::cout << "error " << error.what() << std::endl;
            }
            ready = true;
            continue;
        }
        if (op == "queue-clear") {
#ifdef WITH_FRANKA
            if (robot) throw std::runtime_error("trajectory queue is simulator-only");
#endif
            if (input >> op) return 2;
            trajectory_queue.clear();
            std::cout << "cleared" << std::endl;
            ready = true;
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
