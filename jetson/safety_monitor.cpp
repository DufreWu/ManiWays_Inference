#include "control.hpp"
#include <cmath>
#include <stdexcept>

void Limits::check(const Q& start, const Q& step) const {
    if (!(duration >= 0.5 && duration <= 10 && delta > 0 && delta <= 0.02))
        throw std::runtime_error("invalid duration or delta cap");
    for (int i = 0; i < 7; ++i) {
        double end = start[i] + step[i];
        if (!(std::isfinite(low[i]) && std::isfinite(high[i]) && low[i] < high[i]
              && std::abs(step[i]) <= delta && start[i] >= low[i] && start[i] <= high[i]
              && end >= low[i] && end <= high[i]))
            throw std::runtime_error("joint limit violation");
    }
}
