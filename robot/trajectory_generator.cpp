#include "control.hpp"
#include <algorithm>

Q interpolate(Q start, const Q& step, double fraction) {
    double t = std::clamp(fraction, 0., 1.);
    double blend = t*t*t*(10 + t*(-15 + 6*t));
    for (int i = 0; i < 7; ++i) start[i] += blend * step[i];
    return start;
}

namespace {
std::array<double, 6> coefficients(
    const Q& start, const TrajectorySegment& segment, int joint) {
    const double delta = segment.target[joint] - start[joint];
    const double duration = segment.duration;
    const double d2 = duration * duration;
    return {
        start[joint],
        duration * segment.start_velocity[joint],
        0.5 * d2 * segment.start_acceleration[joint],
        10. * delta - (6. * segment.start_velocity[joint] + 4. * segment.end_velocity[joint]) * duration
            + (-1.5 * segment.start_acceleration[joint] + 0.5 * segment.end_acceleration[joint]) * d2,
        -15. * delta + (8. * segment.start_velocity[joint] + 7. * segment.end_velocity[joint]) * duration
            + (1.5 * segment.start_acceleration[joint] - segment.end_acceleration[joint]) * d2,
        6. * delta - 3. * (segment.start_velocity[joint] + segment.end_velocity[joint]) * duration
            - 0.5 * (segment.start_acceleration[joint] - segment.end_acceleration[joint]) * d2,
    };
}
}

Q interpolate(const Q& start, const TrajectorySegment& segment, double fraction) {
    const double t = std::clamp(fraction, 0., 1.);
    Q result{};
    for (int joint = 0; joint < 7; ++joint) {
        const auto c = coefficients(start, segment, joint);
        result[joint] = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))));
    }
    return result;
}

Q trajectory_velocity(const Q& start, const TrajectorySegment& segment, double fraction) {
    Q result{};
    const double t = std::clamp(fraction, 0., 1.);
    for (int joint = 0; joint < 7; ++joint) {
        const auto c = coefficients(start, segment, joint);
        result[joint] = (c[1] + t * (2. * c[2] + t * (3. * c[3]
            + t * (4. * c[4] + t * 5. * c[5])))) / segment.duration;
    }
    return result;
}

Q trajectory_acceleration(const Q& start, const TrajectorySegment& segment, double fraction) {
    Q result{};
    const double t = std::clamp(fraction, 0., 1.);
    for (int joint = 0; joint < 7; ++joint) {
        const auto c = coefficients(start, segment, joint);
        result[joint] = (2. * c[2] + t * (6. * c[3]
            + t * (12. * c[4] + t * 20. * c[5]))) / (segment.duration * segment.duration);
    }
    return result;
}
