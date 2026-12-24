#include "trajectory_queue.hpp"
#undef NDEBUG  // keep assertions active in optimized builds
#include <cassert>
#include <stdexcept>
#include <thread>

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

    // Appending while the last segment executes: nothing is pending, the tail is
    // still authoritative and the window must be executed.
    TrajectoryQueue handoff(2);
    handoff.append({segment}, start);
    assert(handoff.advance_or_close());
    assert(handoff.empty() && handoff.has_tail());
    auto progress = handoff.progress();
    assert(progress.accepted_windows == 1 && progress.completed_windows == 0);
    assert(progress.remaining_s == 0.05);
    handoff.append({segment, segment}, segment.target);
    assert(handoff.advance_or_close());
    assert(handoff.progress().completed_windows == 1);
    assert(handoff.advance_or_close());
    assert(handoff.progress().completed_windows == 1);
    assert(!handoff.advance_or_close());
    progress = handoff.progress();
    assert(progress.closed && progress.completed_windows == 2);
    assert(progress.completed_segments == 3 && progress.remaining_s == 0.);
    bool closed = false;
    try { handoff.append({segment}, segment.target); }
    catch (const std::runtime_error&) { closed = true; }
    assert(closed);

    TrajectoryQueue barrier;
    barrier.append({segment, segment}, start);
    assert(barrier.advance_or_close());
    try { barrier.tail_event(-1, 1); assert(false); } catch (const std::runtime_error&) {}
    barrier.tail_event(-1, 0);
    try { barrier.tail_event(-1, 0); assert(false); } catch (const std::runtime_error&) {}
    assert(barrier.advance_or_close()->gripper_event == -1);
    assert(!barrier.advance_or_close());
    barrier.clear(true);
    try { barrier.append({segment}, start, 1e-9, 1); assert(false); } catch (const std::runtime_error&) {}
    assert(!barrier.has_tail());

    // A replacement may win only before the prevalidated fallback is selected.
    auto moving = segment;
    moving.end_velocity[0] = 0.001;
    moving.end_acceleration[0] = 0.002;
    auto brake = segment;
    brake.start_velocity = moving.end_velocity;
    brake.start_acceleration = moving.end_acceleration;
    brake.target[0] = 0.0011;
    auto continuation = brake;
    continuation.target[0] = 0.0012;
    TrajectoryQueue armed;
    armed.append({moving},start,0,0,{brake});
    assert(armed.advance_or_close());
    try { armed.append({continuation},moving.target,0,1); assert(false); }
    catch (const std::runtime_error&) {}
    assert(armed.advance_or_close()->target == brake.target);
    assert(armed.progress().braking && armed.progress().stop_steps == 1);
    try { armed.append({continuation},moving.target); assert(false); }
    catch (const std::runtime_error&) {}
    assert(!armed.advance_or_close());
    armed.clear(true);
    try { armed.append({moving},start,0,0,{segment}); assert(false); }
    catch (const std::runtime_error&) {}
    assert(!armed.has_tail());
    for (int i=0; i<500; ++i) {
        TrajectoryQueue race;
        race.append({moving},start,0,0,{brake});
        assert(race.advance_or_close());
        std::optional<TrajectorySegment> next;
        std::thread consume([&] { next = race.advance_or_close(); });
        bool won = false;
        try { race.append({continuation}, moving.target); won = true; }
        catch (const std::runtime_error&) {}
        consume.join();
        assert(next && next->target == (won ? continuation.target : brake.target));
        assert(!race.advance_or_close());
        assert(race.progress().braking != won);
    }

    TrajectoryQueue halted;
    halted.append({segment, segment, segment}, start);
    assert(halted.advance_or_close());
    assert(std::abs(halted.progress().remaining_s - 0.15) < 1e-10);
    halted.close();
    assert(!halted.advance_or_close());
    assert(halted.progress().completed_segments == 0);
    bool rejected = false;
    try { halted.pop_segment(); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);

    // Every accepted window is executed, whichever side wins the closing race.
    for (int round = 0; round < 2000; ++round) {
        TrajectoryQueue race(2);
        race.append({segment}, start);
        std::size_t executed = 0;
        std::thread controller([&] { while (race.advance_or_close()) ++executed; });
        std::size_t accepted = 1;
        try { race.append({segment}, segment.target); ++accepted; }
        catch (const std::runtime_error&) {}
        controller.join();
        assert(executed == accepted);
        assert(race.progress().completed_windows == accepted);
    }
    return 0;
}
