#pragma once
#include <array>
using Q = std::array<double, 7>;
struct Limits {
    double duration, delta;
    Q low, high;
    void check(const Q& start, const Q& step) const;
};
Q interpolate(Q start, const Q& step, double fraction);
