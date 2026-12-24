#pragma once
#include <array>
#include <vector>
using Q = std::array<double, 7>;
struct Limits {
    double duration, delta;
    Q low, high;
    void check(const Q& start, const Q& step) const;
};
struct TrajectorySegment {
    Q start_velocity;
    Q end_velocity;
    Q start_acceleration;
    Q end_acceleration;
    Q target;
    double duration;
    int gripper_event = 0;
};
Q interpolate(Q start, const Q& step, double fraction);
Q interpolate(const Q& start, const TrajectorySegment& segment, double fraction);
Q trajectory_velocity(const Q& start, const TrajectorySegment& segment, double fraction);
Q trajectory_acceleration(const Q& start, const TrajectorySegment& segment, double fraction);
