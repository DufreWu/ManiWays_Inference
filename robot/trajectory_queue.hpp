#pragma once

#include "control.hpp"
#include <cmath>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

// Counters describe what the controller has actually executed, as opposed to what
// has merely been accepted. remaining_s includes the whole active segment.
struct QueueProgress {
    std::size_t depth = 0;
    std::size_t capacity = 0;
    std::size_t accepted_windows = 0;
    std::size_t completed_windows = 0;
    std::size_t accepted_segments = 0;
    std::size_t completed_segments = 0;
    double remaining_s = 0.;
    double active_duration_s = 0.;
    bool closed = false;
};

class TrajectoryQueue {
public:
    explicit TrajectoryQueue(std::size_t capacity = 2) : capacity_(capacity) {
        if (capacity_ == 0) throw std::invalid_argument("queue capacity must be positive");
    }

    void append(const std::vector<TrajectorySegment>& segments, const Q& start,
                double tolerance = 1e-9, long long deadline = 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) throw std::runtime_error("trajectory queue is closed");
        if (segments.empty()) throw std::invalid_argument("cannot append an empty window");
        if (queue_.size() >= capacity_) throw std::runtime_error("trajectory queue is full");
        if (has_tail_) {
            if (!same_position(start, tail_.target, tolerance))
                throw std::runtime_error("trajectory window start is discontinuous");
            if (!same_values(segments.front().start_velocity, tail_.end_velocity, tolerance)
                || !same_values(segments.front().start_acceleration,
                                tail_.end_acceleration, tolerance))
                throw std::runtime_error("trajectory window derivatives are discontinuous");
        }
        check_deadline(deadline);
        queue_.push_back(segments);
        tail_ = segments.back();
        has_tail_ = true;
        ++accepted_windows_;
        accepted_segments_ += segments.size();
        window_ends_.push_back(accepted_segments_);
    }

    void tail_event(int kind, long long deadline) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_ || queue_.empty() || tail_.gripper_event || (kind != -1 && kind != 1)
            || tail_.end_velocity != Q{} || tail_.end_acceleration != Q{})
            throw std::runtime_error("no pending stationary jaw boundary");
        check_deadline(deadline);
        queue_.back().back().gripper_event = tail_.gripper_event = kind;
    }

    // True once any window was accepted; the tail stays valid while the last
    // segment executes even though no segment is pending.
    bool has_tail() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return has_tail_;
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.empty();
    }
    std::size_t depth() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    TrajectorySegment pop_segment() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) throw std::runtime_error("trajectory queue is closed");
        if (queue_.empty()) throw std::runtime_error("trajectory queue underflow");
        return take_front();
    }

    // Report the segment returned by pop_segment() as fully executed.
    void complete_active() {
        std::lock_guard<std::mutex> lock(mutex_);
        finish_active();
    }

    // Real-time handoff: complete the active segment and take the next one. When
    // nothing is pending the queue closes under the same lock, so a concurrent
    // append is either executed or rejected, never silently dropped.
    std::optional<TrajectorySegment> advance_or_close() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) return std::nullopt;
        finish_active();
        if (queue_.empty()) {
            closed_ = true;
            return std::nullopt;
        }
        return take_front();
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }

    QueueProgress progress() const {
        std::lock_guard<std::mutex> lock(mutex_);
        QueueProgress result;
        result.depth = queue_.size();
        result.capacity = capacity_;
        result.accepted_windows = accepted_windows_;
        result.completed_windows = completed_windows_;
        result.accepted_segments = accepted_segments_;
        result.completed_segments = completed_segments_;
        result.closed = closed_;
        if (active_) result.active_duration_s = active_->duration;
        result.remaining_s = result.active_duration_s;
        std::size_t offset = front_index_;
        for (const auto& window : queue_) {
            for (std::size_t i = offset; i < window.size(); ++i)
                result.remaining_s += window[i].duration;
            offset = 0;
        }
        return result;
    }

    void clear(bool reopen = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (reopen) closed_ = false;
        queue_.clear();
        front_index_ = 0;
        window_ends_.clear();
        active_.reset();
        has_tail_ = false;
        accepted_windows_ = completed_windows_ = 0;
        accepted_segments_ = completed_segments_ = 0;
    }

private:
    static void check_deadline(long long deadline) {
        if (deadline && std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() >= deadline)
            throw std::runtime_error("commit expired");
    }

    TrajectorySegment take_front() {
        active_ = queue_.front()[front_index_];
        if (++front_index_ == queue_.front().size()) {
            queue_.pop_front();
            front_index_ = 0;
        }
        return *active_;
    }

    void finish_active() {
        if (!active_) return;
        active_.reset();
        ++completed_segments_;
        if (!window_ends_.empty() && completed_segments_ == window_ends_.front()) {
            window_ends_.pop_front();
            ++completed_windows_;
        }
    }

    static bool same_values(const Q& left, const Q& right, double tolerance) {
        for (std::size_t index = 0; index < left.size(); ++index)
            if (std::abs(left[index] - right[index]) > tolerance) return false;
        return true;
    }

    static bool same_position(const Q& left, const Q& right, double tolerance) {
        return same_values(left, right, tolerance);
    }

    std::size_t front_index_ = 0;
    std::size_t capacity_;
    std::deque<std::vector<TrajectorySegment>> queue_;
    TrajectorySegment tail_{};
    bool has_tail_ = false;
    bool closed_ = false;
    std::optional<TrajectorySegment> active_;
    std::deque<std::size_t> window_ends_;
    std::size_t accepted_windows_ = 0;
    std::size_t completed_windows_ = 0;
    std::size_t accepted_segments_ = 0;
    std::size_t completed_segments_ = 0;
    mutable std::mutex mutex_;
};
