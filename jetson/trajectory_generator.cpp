#include "control.hpp"
#include <algorithm>

Q interpolate(Q start, const Q& step, double fraction) {
    double t = std::clamp(fraction, 0., 1.);
    double blend = t*t*t*(10 + t*(-15 + 6*t));
    for (int i = 0; i < 7; ++i) start[i] += blend * step[i];
    return start;
}
