#pragma once

#include "control.hpp"
#include <cmath>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

class TrajectoryQueue {
public:
    explicit TrajectoryQueue(std::size_t capacity = 2) : capacity_(capacity) {
        if (capacity_ == 0) throw std::invalid_argument("queue capacity must be positive");
    }

    void append(const std::vector<TrajectorySegment>& segments, const Q& start,
                double tolerance = 1e-9) {
        std::lock_guard<std::mutex> lock(mutex_);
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
        queue_.push_back(segments);
        tail_ = segments.back();
        has_tail_ = true;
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
        if (queue_.empty() || queue_.front().empty())
            throw std::runtime_error("trajectory queue underflow");
        auto segment = queue_.front().front();
        queue_.front().erase(queue_.front().begin());
        if (queue_.front().empty()) queue_.pop_front();
        return segment;
    }

    std::optional<TrajectorySegment> try_pop_segment() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.empty() || queue_.front().empty()) return std::nullopt;
        auto segment = queue_.front().front();
        queue_.front().erase(queue_.front().begin());
        if (queue_.front().empty()) queue_.pop_front();
        return segment;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.clear();
        has_tail_ = false;
    }

private:
    static bool same_values(const Q& left, const Q& right, double tolerance) {
        for (std::size_t index = 0; index < left.size(); ++index)
            if (std::abs(left[index] - right[index]) > tolerance) return false;
        return true;
    }

    static bool same_position(const Q& left, const Q& right, double tolerance) {
        return same_values(left, right, tolerance);
    }

    std::size_t capacity_;
    std::deque<std::vector<TrajectorySegment>> queue_;
    TrajectorySegment tail_{};
    bool has_tail_ = false;
    mutable std::mutex mutex_;
};
