#include "core/lio/frame_resequencer.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <set>

namespace lightning {

void FrameResequencer::Configure(const FrameResequenceOptions& options) {
    options_ = options;
    if (options_.window_ms <= 0.0) {
        LOG(ERROR) << "FrameResequencer: invalid window_ms=" << options_.window_ms << ", disabled";
        enabled_ = false;
        return;
    }
    if (options_.lookahead_ms < 2.0 * options_.window_ms) {
        LOG(WARNING) << "FrameResequencer: lookahead_ms=" << options_.lookahead_ms
                     << " is less than two windows; clamped to " << 2.0 * options_.window_ms;
        options_.lookahead_ms = 2.0 * options_.window_ms;
    }
    enabled_ = true;
    Reset();
    LOG(INFO) << "FrameResequencer enabled: window=" << options_.window_ms
              << " ms, lookahead=" << options_.lookahead_ms
              << " ms, min_points=" << options_.min_points
              << ", require_both_ring_groups=" << (options_.require_both_ring_groups ? "true" : "false")
              << ", ring_split=" << options_.ring_group_split;
}

void FrameResequencer::Reset() {
    points_.clear();
    imu_buffer_.clear();
    ref_msg_.reset();
    last_emitted_begin_ = -1.0;
    emitted_frames_ = 0;
    emitted_points_ = 0;
    dropped_windows_ = 0;
    incomplete_ring_windows_ = 0;
}

int FrameResequencer::FindFieldOffset(const sensor_msgs::msg::PointCloud2& msg, const std::string& name) {
    for (const auto& f : msg.fields) {
        if (f.name == name) {
            return static_cast<int>(f.offset);
        }
    }
    return -1;
}

void FrameResequencer::SetHeaderStamp(sensor_msgs::msg::PointCloud2& msg, double stamp) {
    const double sec_floor = std::floor(stamp);
    int64_t sec = static_cast<int64_t>(sec_floor);
    int64_t nsec = static_cast<int64_t>(std::llround((stamp - sec_floor) * 1e9));
    if (nsec >= 1000000000LL) {
        sec += 1;
        nsec -= 1000000000LL;
    } else if (nsec < 0) {
        sec -= 1;
        nsec += 1000000000LL;
    }
    msg.header.stamp.sec = static_cast<int32_t>(sec);
    msg.header.stamp.nanosec = static_cast<uint32_t>(nsec);
}

void FrameResequencer::IngestIMU(const IMUPtr& imu) {
    if (!enabled_ || !imu) {
        return;
    }
    imu_buffer_.push_back(imu);
}

std::vector<IMUPtr> FrameResequencer::TakeBufferedIMU() {
    std::vector<IMUPtr> out;
    out.reserve(imu_buffer_.size());
    while (!imu_buffer_.empty()) {
        out.push_back(imu_buffer_.front());
        imu_buffer_.pop_front();
    }
    return out;
}

sensor_msgs::msg::PointCloud2::SharedPtr FrameResequencer::BuildWindow(
    const sensor_msgs::msg::PointCloud2::SharedPtr& ref, size_t begin_index, size_t end_index,
    double window_begin, double window_end) {
    (void)window_end;
    if (!ref || begin_index >= end_index || end_index > points_.size()) {
        return nullptr;
    }
    const size_t count = end_index - begin_index;
    if (count < static_cast<size_t>(std::max(0, options_.min_points))) {
        dropped_windows_++;
        if (emitted_frames_ < 8) {
            LOG(WARNING) << "FrameResequencer: drop sparse window at " << std::fixed << std::setprecision(4)
                         << window_begin << " pts=" << count;
        }
        return nullptr;
    }

    std::set<int> low_rings;
    std::set<int> high_rings;
    for (size_t i = begin_index; i < end_index; ++i) {
        const int ring = points_[i].ring;
        if (ring < options_.ring_group_split) {
            low_rings.insert(ring);
        } else {
            high_rings.insert(ring);
        }
    }
    const bool both_groups = !low_rings.empty() && !high_rings.empty();
    if (!both_groups) {
        incomplete_ring_windows_++;
        if (!options_.require_both_ring_groups && emitted_frames_ < 8) {
            LOG(WARNING) << "FrameResequencer: window at " << std::fixed << std::setprecision(4) << window_begin
                         << " has only one ring group (low=" << low_rings.size() << ", high=" << high_rings.size()
                         << "); emitting because require_both_ring_groups=false";
        }
    }
    if (options_.require_both_ring_groups &&
        (static_cast<int>(low_rings.size()) < options_.min_rings_each_group ||
         static_cast<int>(high_rings.size()) < options_.min_rings_each_group)) {
        dropped_windows_++;
        if (emitted_frames_ < 20 || dropped_windows_ % 100 == 0) {
            LOG(WARNING) << "FrameResequencer: drop incomplete ring window at " << std::fixed << std::setprecision(4)
                         << window_begin << " pts=" << count << " rings low=" << low_rings.size()
                         << " high=" << high_rings.size();
        }
        return nullptr;
    }

    auto out = std::make_shared<sensor_msgs::msg::PointCloud2>();
    out->header.frame_id = ref->header.frame_id;
    SetHeaderStamp(*out, window_begin);
    out->height = 1;
    out->width = static_cast<uint32_t>(count);
    out->fields = ref->fields;
    out->is_bigendian = ref->is_bigendian;
    out->point_step = ref->point_step;
    out->row_step = static_cast<uint32_t>(count * ref->point_step);
    out->is_dense = ref->is_dense;
    out->data.resize(count * ref->point_step);
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(out->data.data() + i * ref->point_step, points_[begin_index + i].bytes.data(), ref->point_step);
    }

    if (last_emitted_begin_ >= 0.0 && window_begin <= last_emitted_begin_ + 1e-9) {
        LOG(ERROR) << "FrameResequencer: non-monotonic window begin " << std::fixed << std::setprecision(6)
                   << window_begin << " <= previous " << last_emitted_begin_;
    }
    last_emitted_begin_ = window_begin;
    emitted_frames_++;
    emitted_points_ += count;
    if (emitted_frames_ <= 8 || emitted_frames_ % 100 == 0) {
        LOG(INFO) << "FrameResequencer: emit #" << emitted_frames_ << " [" << std::fixed << std::setprecision(4)
                  << window_begin << "," << window_end << ") pts=" << count
                  << " rings low=" << low_rings.size() << " high=" << high_rings.size()
                  << " remaining=" << (points_.size() - end_index);
    }
    return out;
}

std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> FrameResequencer::IngestLidar(
    const sensor_msgs::msg::PointCloud2::SharedPtr& msg) {
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> out;
    if (!enabled_) {
        out.push_back(msg);
        return out;
    }
    if (!msg || msg->data.empty() || msg->point_step == 0) {
        return out;
    }

    const int ts_off = FindFieldOffset(*msg, "timestamp");
    const int ring_off = FindFieldOffset(*msg, "ring");
    if (ts_off < 0) {
        LOG(WARNING) << "FrameResequencer: PointCloud2 has no timestamp field, pass through unchanged";
        out.push_back(msg);
        return out;
    }
    if (!ref_msg_) {
        ref_msg_ = msg;
    }

    const size_t npts = static_cast<size_t>(msg->width) * static_cast<size_t>(msg->height);
    const size_t ps = static_cast<size_t>(msg->point_step);
    const uint8_t* raw = msg->data.data();
    const size_t expected = npts * ps;
    if (msg->data.size() < expected) {
        LOG(ERROR) << "FrameResequencer: truncated PointCloud2 data (" << msg->data.size() << " < " << expected
                   << "), ignoring message";
        return out;
    }

    points_.reserve(points_.size() + npts);
    size_t appended = 0;
    for (size_t i = 0; i < npts; ++i) {
        const uint8_t* ptr = raw + i * ps;
        double t = 0.0;
        std::memcpy(&t, ptr + ts_off, sizeof(double));
        if (!std::isfinite(t)) {
            continue;
        }
        uint16_t ring = 0;
        if (ring_off >= 0) {
            std::memcpy(&ring, ptr + ring_off, sizeof(uint16_t));
        }
        TimedPoint point;
        point.t_abs = t;
        point.ring = ring;
        point.bytes.assign(reinterpret_cast<const char*>(ptr), ps);
        points_.push_back(std::move(point));
        appended++;
    }
    if (appended == 0) {
        return out;
    }

    std::sort(points_.begin(), points_.end(),
              [](const TimedPoint& a, const TimedPoint& b) { return a.t_abs < b.t_abs; });

    const double window_s = options_.window_ms * 1e-3;
    const double lookahead_s = options_.lookahead_ms * 1e-3;

    while (points_.size() >= 2) {
        const double t0 = points_.front().t_abs;
        if (points_.back().t_abs - t0 + 1e-9 < lookahead_s) {
            break;
        }
        const double cut1 = t0 + window_s;
        const double cut2 = t0 + 2.0 * window_s;

        auto it1 = std::lower_bound(points_.begin(), points_.end(), cut1,
                                    [](const TimedPoint& p, double t) { return p.t_abs < t; });
        auto it2 = std::lower_bound(points_.begin(), points_.end(), cut2,
                                    [](const TimedPoint& p, double t) { return p.t_abs < t; });
        const size_t end1 = static_cast<size_t>(it1 - points_.begin());
        const size_t end2 = static_cast<size_t>(it2 - points_.begin());
        if (end2 == 0) {
            break;
        }

        auto frame_a = BuildWindow(msg, 0, end1, t0, cut1);
        if (frame_a) {
            out.push_back(frame_a);
        }
        auto frame_b = BuildWindow(msg, end1, end2, cut1, cut2);
        if (frame_b) {
            out.push_back(frame_b);
        }
        points_.erase(points_.begin(), points_.begin() + static_cast<std::ptrdiff_t>(end2));
    }
    return out;
}

std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> FrameResequencer::Flush() {
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> out;
    if (!enabled_ || points_.empty() || !ref_msg_) {
        return out;
    }
    std::sort(points_.begin(), points_.end(),
              [](const TimedPoint& a, const TimedPoint& b) { return a.t_abs < b.t_abs; });
    const double window_s = options_.window_ms * 1e-3;
    while (!points_.empty()) {
        const double begin = points_.front().t_abs;
        const double end = begin + window_s;
        auto it = std::lower_bound(points_.begin(), points_.end(), end,
                                   [](const TimedPoint& p, double t) { return p.t_abs < t; });
        const size_t count = static_cast<size_t>(it - points_.begin());
        if (count == 0) {
            break;
        }
        auto frame = BuildWindow(ref_msg_, 0, count, begin, end);
        if (frame) {
            out.push_back(frame);
        }
        points_.erase(points_.begin(), points_.begin() + static_cast<std::ptrdiff_t>(count));
    }
    LOG(INFO) << "FrameResequencer flush: frames=" << emitted_frames_ << " points=" << emitted_points_
              << " dropped_windows=" << dropped_windows_ << " incomplete_ring_windows=" << incomplete_ring_windows_;
    return out;
}

}  // namespace lightning
