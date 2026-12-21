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
    LOG(INFO) << "FrameResequencer enabled (per-ring-group): window=" << options_.window_ms
              << " ms, lookahead=" << options_.lookahead_ms << " ms, min_points=" << options_.min_points
              << ", require_both_ring_groups=" << (options_.require_both_ring_groups ? "true" : "false")
              << ", ring_split=" << options_.ring_group_split;
}

void FrameResequencer::Reset() {
    for (int g = 0; g < 2; ++g) {
        group_points_[g].clear();
        anchor_[g] = -1.0;
        next_frame_[g] = 0;
        ready_[g].clear();
    }
    imu_buffer_.clear();
    ref_msg_.reset();
    last_t_latest_ = 0.0;
    last_emitted_begin_ = -1.0;
    emitted_frames_ = 0;
    emitted_points_ = 0;
    dropped_frames_ = 0;
    lone_group_frames_ = 0;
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

sensor_msgs::msg::PointCloud2::SharedPtr FrameResequencer::BuildOutput(const std::vector<TimedPoint>& points,
                                                                      double frame_begin, double frame_end) {
    if (!ref_msg_ || points.empty() || points.size() < static_cast<size_t>(std::max(0, options_.min_points))) {
        dropped_frames_++;
        return nullptr;
    }

    std::set<int> low_rings;
    std::set<int> high_rings;
    for (const auto& p : points) {
        if (p.ring < options_.ring_group_split) {
            low_rings.insert(p.ring);
        } else {
            high_rings.insert(p.ring);
        }
    }
    const bool both_groups = !low_rings.empty() && !high_rings.empty();
    if (!both_groups) {
        lone_group_frames_++;
    }
    if (options_.require_both_ring_groups &&
        (static_cast<int>(low_rings.size()) < options_.min_rings_each_group ||
         static_cast<int>(high_rings.size()) < options_.min_rings_each_group)) {
        dropped_frames_++;
        if (emitted_frames_ < 8 || dropped_frames_ % 100 == 0) {
            LOG(WARNING) << "FrameResequencer: drop single/incomplete group frame at " << std::fixed
                         << std::setprecision(4) << frame_begin << " pts=" << points.size()
                         << " rings low=" << low_rings.size() << " high=" << high_rings.size();
        }
        return nullptr;
    }

    auto out = std::make_shared<sensor_msgs::msg::PointCloud2>();
    out->header.frame_id = ref_msg_->header.frame_id;
    SetHeaderStamp(*out, frame_begin);
    out->height = 1;
    out->width = static_cast<uint32_t>(points.size());
    out->fields = ref_msg_->fields;
    out->is_bigendian = ref_msg_->is_bigendian;
    out->point_step = ref_msg_->point_step;
    out->row_step = static_cast<uint32_t>(points.size() * ref_msg_->point_step);
    out->is_dense = ref_msg_->is_dense;
    out->data.resize(points.size() * ref_msg_->point_step);
    for (size_t i = 0; i < points.size(); ++i) {
        std::memcpy(out->data.data() + i * ref_msg_->point_step, points[i].bytes.data(), ref_msg_->point_step);
    }

    if (last_emitted_begin_ >= 0.0 && frame_begin <= last_emitted_begin_ + 1e-9) {
        LOG(ERROR) << "FrameResequencer: non-monotonic frame begin " << std::fixed << std::setprecision(6)
                   << frame_begin << " <= previous " << last_emitted_begin_;
    }
    last_emitted_begin_ = frame_begin;
    emitted_frames_++;
    emitted_points_ += points.size();
    if (emitted_frames_ <= 8 || emitted_frames_ % 100 == 0) {
        LOG(INFO) << "FrameResequencer: emit #" << emitted_frames_ << " [" << std::fixed << std::setprecision(4)
                  << frame_begin << "," << frame_end << ") pts=" << points.size()
                  << " rings low=" << low_rings.size() << " high=" << high_rings.size();
    }
    return out;
}

void FrameResequencer::BuildReadyFrames(double build_cut) {
    const double period = options_.window_ms * 1e-3;
    for (int g = 0; g < 2; ++g) {
        if (anchor_[g] < 0.0) {
            continue;
        }
        while (true) {
            const double begin = anchor_[g] + static_cast<double>(next_frame_[g]) * period;
            const double end = begin + period;
            if (end > build_cut + 1e-9) {
                break;
            }
            auto& pts = group_points_[g];
            auto it_end = std::lower_bound(pts.begin(), pts.end(), end,
                                           [](const TimedPoint& p, double t) { return p.t_abs < t; });
            if (it_end == pts.begin()) {
                // No points up to this window end (possibly a skipped scan or
                // a partial first scan before the anchor). Advance the grid.
                next_frame_[g]++;
                continue;
            }
            GroupFrame frame;
            frame.begin = begin;
            frame.end = end;
            frame.group = g;
            frame.points.assign(pts.begin(), it_end);
            pts.erase(pts.begin(), it_end);
            ready_[g].push_back(std::move(frame));
            next_frame_[g]++;
        }
    }
}

void FrameResequencer::PairAndEmit(double emit_cut, std::vector<sensor_msgs::msg::PointCloud2::SharedPtr>& out,
                                   bool flush) {
    const double period = options_.window_ms * 1e-3;
    auto can_emit = [&](double end) { return flush || end <= emit_cut + 1e-9; };

    while (true) {
        const bool has_low = !ready_[0].empty();
        const bool has_high = !ready_[1].empty();
        if (has_low && has_high) {
            GroupFrame& L = ready_[0].front();
            GroupFrame& H = ready_[1].front();
            const double overlap = std::min(L.end, H.end) - std::max(L.begin, H.begin);
            const double min_dur = std::min(L.end - L.begin, H.end - H.begin);
            if (overlap >= 0.5 * min_dur) {
                const double begin = std::min(L.begin, H.begin);
                const double end = std::max(L.end, H.end);
                if (!can_emit(end)) {
                    break;
                }
                std::vector<TimedPoint> pts;
                pts.reserve(L.points.size() + H.points.size());
                pts.insert(pts.end(), L.points.begin(), L.points.end());
                pts.insert(pts.end(), H.points.begin(), H.points.end());
                std::sort(pts.begin(), pts.end(),
                          [](const TimedPoint& a, const TimedPoint& b) { return a.t_abs < b.t_abs; });
                auto msg = BuildOutput(pts, begin, end);
                if (msg) {
                    out.push_back(msg);
                }
                ready_[0].pop_front();
                ready_[1].pop_front();
                continue;
            }
            if (H.end <= L.begin + 1e-6) {
                if (!can_emit(H.end)) {
                    break;
                }
                auto msg = BuildOutput(H.points, H.begin, H.end);
                if (msg) out.push_back(msg);
                ready_[1].pop_front();
                continue;
            }
            if (L.end <= H.begin + 1e-6) {
                if (!can_emit(L.end)) {
                    break;
                }
                auto msg = BuildOutput(L.points, L.begin, L.end);
                if (msg) out.push_back(msg);
                ready_[0].pop_front();
                continue;
            }
            // Partial overlap below the pairing threshold: keep the earlier frame alone.
            if (H.begin <= L.begin) {
                if (!can_emit(H.end)) {
                    break;
                }
                auto msg = BuildOutput(H.points, H.begin, H.end);
                if (msg) out.push_back(msg);
                ready_[1].pop_front();
            } else {
                if (!can_emit(L.end)) {
                    break;
                }
                auto msg = BuildOutput(L.points, L.begin, L.end);
                if (msg) out.push_back(msg);
                ready_[0].pop_front();
            }
            continue;
        }

        if (has_low) {
            GroupFrame& L = ready_[0].front();
            const double next_other_begin =
                (anchor_[1] >= 0.0) ? anchor_[1] + static_cast<double>(next_frame_[1]) * period : 1e100;
            if (!flush && !(L.end <= next_other_begin + 1e-6)) {
                break;
            }
            if (!can_emit(L.end)) {
                break;
            }
            auto msg = BuildOutput(L.points, L.begin, L.end);
            if (msg) out.push_back(msg);
            ready_[0].pop_front();
            continue;
        }
        if (has_high) {
            GroupFrame& H = ready_[1].front();
            const double next_other_begin =
                (anchor_[0] >= 0.0) ? anchor_[0] + static_cast<double>(next_frame_[0]) * period : 1e100;
            if (!flush && !(H.end <= next_other_begin + 1e-6)) {
                break;
            }
            if (!can_emit(H.end)) {
                break;
            }
            auto msg = BuildOutput(H.points, H.begin, H.end);
            if (msg) out.push_back(msg);
            ready_[1].pop_front();
            continue;
        }
        break;
    }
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

    std::vector<TimedPoint> msg_points[2];
    double group_min[2] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    double group_max[2] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    double t_latest_msg = -std::numeric_limits<double>::infinity();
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
        const int g = (static_cast<int>(ring) < options_.ring_group_split) ? 0 : 1;
        TimedPoint point;
        point.t_abs = t;
        point.ring = ring;
        point.bytes.assign(reinterpret_cast<const char*>(ptr), ps);
        msg_points[g].push_back(std::move(point));
        group_min[g] = std::min(group_min[g], t);
        group_max[g] = std::max(group_max[g], t);
        t_latest_msg = std::max(t_latest_msg, t);
    }
    if (!std::isfinite(t_latest_msg)) {
        return out;
    }
    last_t_latest_ = std::max(last_t_latest_, t_latest_msg);

    const double period = options_.window_ms * 1e-3;
    for (int g = 0; g < 2; ++g) {
        if (msg_points[g].empty()) {
            continue;
        }
        // Use the first reasonably full group segment as that group's own frame
        // anchor. The rear lidar's visible sector covers about 89 ms of its
        // 100 ms rotation (LibraryF), so requiring a 95 ms span delays the rear
        // anchor to the first 200 ms packet and drops ~2.6 s of rear points.
        // 60% of the period still rejects tiny startup fragments.
        if (anchor_[g] < 0.0 && (group_max[g] - group_min[g]) >= 0.60 * period) {
            anchor_[g] = group_min[g];
            LOG(INFO) << "FrameResequencer: group " << g << " anchor=" << std::fixed << std::setprecision(4)
                      << anchor_[g] << " (first full segment span=" << (group_max[g] - group_min[g]) * 1000.0
                      << " ms)";
        }
        auto& dst = group_points_[g];
        dst.insert(dst.end(), std::make_move_iterator(msg_points[g].begin()),
                   std::make_move_iterator(msg_points[g].end()));
        std::sort(dst.begin(), dst.end(),
                  [](const TimedPoint& a, const TimedPoint& b) { return a.t_abs < b.t_abs; });
    }

    const double lookahead_s = options_.lookahead_ms * 1e-3;
    const double build_cut = last_t_latest_ - (lookahead_s - period);
    BuildReadyFrames(build_cut);
    PairAndEmit(last_t_latest_ - lookahead_s, out, false);
    return out;
}

std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> FrameResequencer::Flush() {
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> out;
    if (!enabled_ || !ref_msg_) {
        return out;
    }
    const double period = options_.window_ms * 1e-3;
    for (int g = 0; g < 2; ++g) {
        if (group_points_[g].empty()) {
            continue;
        }
        if (anchor_[g] < 0.0) {
            anchor_[g] = group_points_[g].front().t_abs;
        }
        while (!group_points_[g].empty()) {
            const double begin = anchor_[g] + static_cast<double>(next_frame_[g]) * period;
            const double end = begin + period;
            auto& pts = group_points_[g];
            auto it_end = std::lower_bound(pts.begin(), pts.end(), end,
                                           [](const TimedPoint& p, double t) { return p.t_abs < t; });
            if (it_end == pts.begin()) {
                next_frame_[g]++;
                continue;
            }
            GroupFrame frame;
            frame.begin = begin;
            frame.end = end;
            frame.group = g;
            frame.points.assign(pts.begin(), it_end);
            pts.erase(pts.begin(), it_end);
            ready_[g].push_back(std::move(frame));
            next_frame_[g]++;
        }
    }
    PairAndEmit(1e100, out, true);
    LOG(INFO) << "FrameResequencer flush: frames=" << emitted_frames_ << " points=" << emitted_points_
              << " dropped_frames=" << dropped_frames_ << " lone_group_frames=" << lone_group_frames_;
    return out;
}

}  // namespace lightning
