#include "control.hpp"
#include "trajectory_queue.hpp"
#include <algorithm>
#include <csignal>
static volatile std::sig_atomic_t emergency = 0;
static void latch_stop(int) { emergency = 1; }
#include <atomic>
#include <chrono>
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

struct Feedback {
    Q dq{};
    std::array<double, 16> pose{};
    bool collision = false;
    std::chrono::steady_clock::time_point sampled{};
    long long executed_ns = 0;
    long long progress_ns = 0;
};

long long monotonic_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct ClosedLoopState {
    std::atomic<long long> heartbeat_ms{0};
    Feedback feedback;
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> retire{false};
    std::atomic<int> gripper_event{0};
    std::atomic<bool> grasp_expected{false};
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

Feedback feedback_of(const franka::RobotState& state) {
    auto hit = [](double x) { return x != 0.; };
    return {state.dq, state.O_T_EE,
            std::any_of(state.joint_collision.begin(), state.joint_collision.end(), hit) ||
            std::any_of(state.cartesian_collision.begin(), state.cartesian_collision.end(), hit),
            std::chrono::steady_clock::now()};
}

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
    long long executed_ns = 0;
    try {
        robot.control([&](const franka::RobotState& robot_state,
                          franka::Duration period) -> franka::JointPositions {
            auto feedback = feedback_of(robot_state);
            executed_ns += std::llround(period.toSec()*1e9);
            feedback.executed_ns = executed_ns;
            feedback.progress_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                feedback.sampled.time_since_epoch()).count();
            if (monotonic_ms() - state.heartbeat_ms > 500)
                throw std::runtime_error("Jetson execution heartbeat expired");
            if (period.toSec() >= 0.05)
                throw std::runtime_error("controller skipped a model interval");
            if (emergency || state.stop_requested || feedback.collision)
                throw std::runtime_error("closed-loop stop or collision");
            limits.check(robot_state.q, Q{});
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
                if (active_segment->gripper_event &&
                    std::any_of(feedback.dq.begin(), feedback.dq.end(),
                                [](double v){ return !std::isfinite(v) || std::abs(v) > .005; }))
                    throw std::runtime_error("jaw boundary still moving");
                int empty = 0;
                if (active_segment->gripper_event &&
                    !state.gripper_event.compare_exchange_strong(empty, active_segment->gripper_event))
                    throw std::runtime_error("gripper event overlapped an unconfirmed event");
                start = active_segment->target;
                active_segment = queue.advance_or_close();
                if (emergency || state.stop_requested)
                    throw std::runtime_error("stop during handoff");
                if (!active_segment) {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    // Clamp final period overshoot at the actual end of the last segment.
                    feedback.executed_ns -= std::llround(elapsed * 1e9);
                    state.feedback = feedback;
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
                state.feedback = feedback;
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
        state.stop_requested = true;
        queue.close();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.active = false;
        state.completed = true;
        if (state.error.empty()) state.error = exc.what();
    }
}
#endif

int main(int argc, char** argv) try {
    std::signal(SIGUSR1, latch_stop);
    if (argc != 19) throw std::runtime_error("launch via robot.robot_server");
    Limits limits{};
    limits.duration = std::stod(argv[3]);
    limits.delta = std::stod(argv[4]);
    for (int i = 0; i < 7; ++i) {
        limits.low[i] = std::stod(argv[5 + i]);
        limits.high[i] = std::stod(argv[12 + i]);
    }
    Q q{0, 0, 0, -1.5, 0, 1.5, 0};  // measured
    Feedback feedback;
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
    std::thread gripper_thread;
#ifdef WITH_FRANKA
    // Sampling the jaw must not stall arm feedback or the control dispatch loop.
    struct JawReader {
        std::mutex lock;
        std::mutex reader;
        std::atomic<bool> done{false};
        double width = 0.;
        bool grasped = false;
        long long sample_ns = 0;
        long long gap_ns = 0;
        long long read_ns = 0;
        long long sequence = 0;
        std::string error;
        std::thread worker;
        ~JawReader() { done = true; if (worker.joinable()) worker.join(); }
    } jaw;
    auto read_jaw = [&] {
        std::lock_guard<std::mutex> serial(jaw.reader);
        const auto begin = std::chrono::steady_clock::now().time_since_epoch();
        auto g = gripper->readOnce();
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        std::lock_guard<std::mutex> guard(jaw.lock);
        jaw.width = g.width;
        jaw.grasped = g.is_grasped;
        if (!closed_loop_state.gripper_event && closed_loop_state.grasp_expected && !jaw.grasped) {
            closed_loop_state.stop_requested = true;
            jaw.error = "grasp lost";
        }
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        jaw.read_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now-begin).count();
        jaw.gap_ns = jaw.sample_ns ? ns-jaw.sample_ns : 0;
        jaw.sample_ns = ns;
        ++jaw.sequence;
        return g;
    };
    if (gripper) {
        read_jaw();
        jaw.worker = std::thread([&, read_jaw] {
            try {
                while (!jaw.done) {
                    read_jaw();
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            } catch (const std::exception& e) {
                closed_loop_state.stop_requested = true;
                std::lock_guard<std::mutex> guard(jaw.lock);
                jaw.error = e.what();
            }
        });
    }
#endif
    // Latch stop before joining workers on EOF or protocol failure.
    struct JoinOnExit {
        TrajectoryQueue& queue;
        std::thread& thread;
        ClosedLoopState& state;
        std::thread& worker;
        ~JoinOnExit() {
            state.stop_requested = true;
            queue.close();
            if (thread.joinable()) thread.join();
            if (worker.joinable()) worker.join();
        }
    } join_on_exit{trajectory_queue, closed_loop_thread, closed_loop_state, gripper_thread};
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "state" || line == "feedback") {
            // q, q_d, last command, dq, column-major O_T_EE, collision, age.
#ifdef WITH_FRANKA
            if (robot) {
                std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
                if (!closed_loop_state.error.empty() && closed_loop_thread.joinable()) {
                    std::cout << "error " << closed_loop_state.error << std::endl;
                    continue;
                }
                if (closed_loop_state.active) {
                    feedback = closed_loop_state.feedback;
                    q = closed_loop_state.measured;
                    q_desired = closed_loop_state.desired;
                    q_command = closed_loop_state.command;
                } else {
                    const auto measured = robot->readOnce();
                    feedback = feedback_of(measured);
                    if (closed_loop_state.completed) {
                        feedback.executed_ns = closed_loop_state.feedback.executed_ns;
                        feedback.progress_ns = closed_loop_state.feedback.progress_ns;
                    }
                    q = measured.q;
                    q_desired = measured.q_d;
                    q_command = closed_loop_state.completed ? closed_loop_state.command
                                                            : measured.q_d;
                }
            } else
#endif
            {
                q_desired = q_command = q;
                feedback.sampled = std::chrono::steady_clock::now();
            }
            limits.check(q, Q{});
            for (const Q* values : {&q, &q_desired, &q_command, &feedback.dq})
                for (double x : *values) std::cout << std::setprecision(17) << x << ' ';
            for (double x : feedback.pose) std::cout << x << ' ';
            std::cout << feedback.collision << ' '
                      << std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                       - feedback.sampled).count();
            if (line == "feedback") {
                const auto ts = feedback.sampled.time_since_epoch();
                std::cout << ' ' << std::chrono::duration_cast<std::chrono::nanoseconds>(ts).count()
                          << ' ' << feedback.executed_ns << ' ' << feedback.progress_ns;
            }
            std::cout << std::endl;
            ready = true;
            continue;
        }
        if (line == "heartbeat") {
            closed_loop_state.heartbeat_ms = monotonic_ms();
            std::cout << "ok" << std::endl;
            continue;
        }
        if (line == "closed-loop-stop") {
            closed_loop_state.stop_requested = true;
            trajectory_queue.close();
#ifdef WITH_FRANKA
            if (robot && closed_loop_thread.joinable()) {
                bool active;
                {
                    std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
                    active = closed_loop_state.active;
                }
                if (active) robot->stop();
                if (closed_loop_state.gripper_event && !gripper->stop())
                    throw std::runtime_error("gripper stop unconfirmed");
                closed_loop_thread.join();
                if (gripper_thread.joinable()) gripper_thread.join();
            }
            if (robot) {
                const auto stopped = robot->readOnce();
                if (std::any_of(stopped.dq.begin(), stopped.dq.end(),
                                [](double v){ return !std::isfinite(v) || std::abs(v) > .005; })) {
                    std::cout << "error stop unconfirmed" << std::endl;
                    continue;
                }
            }
#endif
            std::cout << "stopped" << std::endl;
            continue;
        }
        if (line == "closed-loop-status") {
            const auto progress = trajectory_queue.progress();
            std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
            if (!closed_loop_state.error.empty()) {
                std::cout << "error " << closed_loop_state.error << std::endl;
                continue;
            }
            const char* name = (closed_loop_state.active || closed_loop_state.gripper_event) ? "active"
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
                      << progress.remaining_s - elapsed;
            if (progress.stop_steps)
                std::cout << ' ' << progress.stop_steps << ' ' << progress.braking;
            std::cout << std::endl;
            continue;
        }
        if (line == "gripper-feedback") {
            long long seq = 0, gap = 0, read = 0;
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
#ifdef WITH_FRANKA
            if (gripper) {
                std::lock_guard<std::mutex> guard(jaw.lock);
                if (!jaw.error.empty()) {
                    std::cout << "error " << jaw.error << std::endl;
                    continue;
                }
                ns = jaw.sample_ns;
                seq = jaw.sequence;
                gap = jaw.gap_ns;
                read = jaw.read_ns;
                gripper_width = jaw.width;
                gripper_is_grasped = jaw.grasped;
            }
#endif
            std::cout << std::setprecision(17) << gripper_width << ' '
                      << gripper_is_grasped << ' ' << ns << ' ' << seq
                      << ' ' << gap << ' ' << read << std::endl;
            ready = true;
            continue;
        }
        if (line == "gripper-state") {
#ifdef WITH_FRANKA
            if (gripper) {
                std::lock_guard<std::mutex> guard(jaw.lock);
                gripper_width = jaw.width;
                gripper_is_grasped = jaw.grasped;
                if (!closed_loop_state.stop_requested && !closed_loop_state.gripper_event &&
                    closed_loop_state.grasp_expected &&
                    !gripper_is_grasped) {
                    closed_loop_state.stop_requested = true;
                    std::cout << "error grasp lost" << std::endl;
                    continue;
                }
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
                    const auto measured = read_jaw();
                    gripper_width = measured.width;
                    gripper_is_grasped = measured.is_grasped && confirmed;
                    std::cout << (gripper_is_grasped ? "grasped" : "grasp-failed") << std::endl;
                } else if (command >= 0.25) {
                    const bool completed = gripper->move(0.08, 0.1);
                    const auto measured = read_jaw();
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
                    gripper_width = 0.08;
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
        if (op == "begin-run") {
            try {
                if (emergency || closed_loop_state.stop_requested || closed_loop_state.gripper_event)
                    throw std::runtime_error("execution latched or jaw pending");
                if (closed_loop_thread.joinable()) {
                    {
                        std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
                        if (!closed_loop_state.completed || !closed_loop_state.error.empty())
                            throw std::runtime_error("previous run not finished");
                    }
                    closed_loop_thread.join();
                    closed_loop_state.retire = true;
                    if (gripper_thread.joinable()) gripper_thread.join();
                    closed_loop_state.retire = false;
                    closed_loop_state.completed = false;
                    closed_loop_state.feedback.executed_ns = 0;
                    closed_loop_state.feedback.progress_ns = 0;
                }
                if (!trajectory_queue.empty()) throw std::runtime_error("pending motion");
                trajectory_queue.clear(true);
                std::cout << "ready" << std::endl;
            } catch (const std::exception& e) { std::cout << "error " << e.what() << std::endl; }
            continue;
        }
        if (op == "tail-event") {
            ready = true;
            try {
                int kind;
                long long deadline;
                if (emergency || closed_loop_state.stop_requested || !(input >> kind >> deadline))
                    throw std::runtime_error("jaw command rejected");
                trajectory_queue.tail_event(kind, deadline);
                std::cout << "armed" << std::endl;
            } catch (const std::exception& e) { std::cout << "error " << e.what() << std::endl; }
            continue;
        }
        if (op == "queue" || op == "commit" || op == "commit-stop") {
            // Reject bad windows without leaving the process: earlier windows may
            // still be executing.
            try {
                long long deadline = 0;
                if (op != "queue" && (!(input >> deadline) || deadline <= 0))
                    throw std::runtime_error("missing deadline");
                Q expected_start{};
                for (auto& value : expected_start)
                    if (!(input >> value) || !std::isfinite(value))
                        throw std::runtime_error("malformed queued trajectory start");
                std::size_t count = 0;
                if (!(input >> count) || count == 0 || count > 64)
                    throw std::runtime_error("malformed queued trajectory length");
                std::size_t backup = 0;
                if (op == "commit-stop" && (!(input >> backup) || !backup || backup > 64))
                    throw std::runtime_error("invalid stop length");
                std::vector<TrajectorySegment> segments(count + backup);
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
                    if (!(input >> segment.gripper_event) || segment.gripper_event < -1 ||
                        segment.gripper_event > 1)
                        throw std::runtime_error("invalid gripper event");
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
                if (emergency || closed_loop_state.stop_requested)
                    throw std::runtime_error("stop latched");
                std::vector<TrajectorySegment> stop(segments.begin()+count, segments.end());
                segments.resize(count);
                trajectory_queue.append(segments, expected_start, 1e-9, deadline, std::move(stop));
#ifdef WITH_FRANKA
                if (robot && !closed_loop_thread.joinable()) {
                    {
                        std::lock_guard<std::mutex> lock(closed_loop_state.mutex);
                        closed_loop_state.feedback = feedback;
                        closed_loop_state.measured = q;
                        closed_loop_state.desired = q_desired;
                        closed_loop_state.command = q_command;
                        closed_loop_state.heartbeat_ms = monotonic_ms();
                        closed_loop_state.active = true;
                    }
                    gripper_thread = std::thread([&] {
                        auto& state = closed_loop_state;
                        try {
                            while (!emergency && !state.stop_requested && !state.retire) {
                                const int event = state.gripper_event.load();
                                if (!event) {
                                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                                    continue;
                                }
                                if (emergency || state.stop_requested || monotonic_ms()-state.heartbeat_ms > 500)
                                    throw std::runtime_error("jaw execution permission expired");
                                const bool ok = event < 0
                                    ? gripper->grasp(0., 0.1, 20., 0.005, 0.005)
                                    : gripper->move(0.08, 0.1);
                                const auto measured = read_jaw();
                                if (!ok || (event < 0 ? !measured.is_grasped :
                                             measured.is_grasped || !(measured.width >= 0.079)))
                                    throw std::runtime_error("timed gripper feedback not confirmed");
                                std::lock_guard<std::mutex> guard(jaw.lock);
                                if (jaw.grasped != measured.is_grasped)
                                    throw std::runtime_error("gripper feedback changed");
                                state.grasp_expected = event < 0;
                                state.gripper_event = 0;
                            }
                        } catch (const std::exception& e) {
                            state.stop_requested = true;
                            std::lock_guard<std::mutex> guard(state.mutex);
                            state.error = e.what();
                        }
                    });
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
                if (segment.gripper_event) {
                    gripper_is_grasped = segment.gripper_event < 0;
                    gripper_width = gripper_is_grasped ? 0. : 0.08;
                }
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
