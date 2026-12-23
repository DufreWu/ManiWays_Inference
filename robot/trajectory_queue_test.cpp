#include "trajectory_queue.hpp"
#include <cassert>
#include <stdexcept>

int main() {
    TrajectorySegment segment{};
    segment.duration = 0.05;
    segment.target = {0.001, 0, 0, 0, 0, 0, 0};
    TrajectoryQueue queue(2);
    bool underflow = false;
    try { queue.pop_segment(); } catch (const std::runtime_error&) { underflow = true; }
    assert(underflow);

    const Q start{};
    queue.append({segment, segment}, start);
    queue.append({segment}, segment.target);
    assert(queue.depth() == 2);
    bool full = false;
    try { queue.append({segment}, segment.target); } catch (const std::runtime_error&) { full = true; }
    assert(full);
    for (int i = 0; i < 3; ++i) assert(queue.pop_segment().duration == 0.05);
    assert(queue.empty());

    TrajectoryQueue continuity(2);
    continuity.append({segment}, start);
    TrajectorySegment wrong_velocity = segment;
    wrong_velocity.start_velocity[0] = 0.1;
    bool bad_derivative = false;
    try { continuity.append({wrong_velocity}, segment.target); }
    catch (const std::runtime_error&) { bad_derivative = true; }
    assert(bad_derivative);

    bool bad_start = false;
    try { continuity.append({segment}, start); }
    catch (const std::runtime_error&) { bad_start = true; }
    assert(bad_start);
    return 0;
}
