#pragma once

#include <sensor_msgs/msg/point_cloud2.hpp>

#include <deque>
#include <string>
#include <vector>

#include "common/imu.h"

namespace lightning {

struct FrameResequenceOptions {
    double window_ms = 100.0;                 // nominal rotation period of each LiDAR group
    double lookahead_ms = 300.0;              // hold until data frontier is 300 ms past buffer start
    int min_points = 1000;                    // safety minimum for an emitted frame
    bool require_both_ring_groups = false;    // optionally drop frames that only contain one LiDAR group
    int ring_group_split = 96;                // M20 merged clouds: low 0..95 / high 96..191
    int min_rings_each_group = 84;            // tolerance for missing returns
};

/**
 * Convert merged dual-LiDAR PointCloud2 messages into time-aligned frames.
 *
 * IMPORTANT: rings 0..95 and rings 96..191 are two independent 10 Hz LiDAR
 * streams with different fields of view and (for M20 field/M20dataset) a 3.2 ms
 * phase offset. A shared 100 ms time grid cuts the late group in the middle of
 * its rotation, mixing a 3.2 ms tail of the previous rotation into the current
 * frame. Instead this class:
 *   1. splits points into the two ring-group streams;
 *   2. forms each stream's own 100 ms frames anchored at that stream's own
 *      first full rotation (no shared global grid, no hard cut at a global t0);
 *   3. merges frames from the two streams that overlap in time, keeping a lone
 *      frame when no partner overlaps (startup partial frame).
 *
 * LiDAR and IMU are buffered together and released together after the fixed
 * lookahead so both streams keep their original relative timing and timestamps.
 * This is a pure topic-layer converter; the downstream LIO keeps its existing
 * one-message-one-frame synchronization.
 */
class FrameResequencer {
   public:
    FrameResequencer() = default;

    void Configure(const FrameResequenceOptions& options);
    bool Enabled() const { return enabled_; }
    void Reset();

    /// Buffer one raw IMU sample; it is released later with the corresponding frames.
    void IngestIMU(const IMUPtr& imu);
    /// Take all buffered IMU samples in their original order.
    std::vector<IMUPtr> TakeBufferedIMU();

    /// Convert one raw merged PointCloud2 message into zero or more aligned frames.
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> IngestLidar(
        const sensor_msgs::msg::PointCloud2::SharedPtr& msg);

    /// End of stream: emit all remaining group frames and merge them.
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> Flush();

   private:
    struct TimedPoint {
        double t_abs = 0.0;  // absolute seconds
        uint16_t ring = 0;
        std::string bytes;   // original point_step bytes
    };

    struct GroupFrame {
        double begin = 0.0;
        double end = 0.0;
        int group = 0;  // 0 = low rings 0..95, 1 = high rings 96..191
        std::vector<TimedPoint> points;
    };

    static int FindFieldOffset(const sensor_msgs::msg::PointCloud2& msg, const std::string& name);
    static void SetHeaderStamp(sensor_msgs::msg::PointCloud2& msg, double stamp);
    static bool PointTimeLess(const TimedPoint& point, double t) { return point.t_abs < t; }

    sensor_msgs::msg::PointCloud2::SharedPtr BuildOutput(const std::vector<TimedPoint>& points,
                                                        double frame_begin, double frame_end);
    void BuildReadyFrames(double build_cut);
    void PairAndEmit(double emit_cut, std::vector<sensor_msgs::msg::PointCloud2::SharedPtr>& out, bool flush);

    FrameResequenceOptions options_;
    bool enabled_ = false;

    // Per-ring-group streams. Group 0 = low (0..95), group 1 = high (96..191).
    std::vector<TimedPoint> group_points_[2];
    double anchor_[2] = {-1.0, -1.0};   // first full-rotation start of each group
    size_t next_frame_[2] = {0, 0};     // next frame index for anchor + k*period
    std::deque<GroupFrame> ready_[2];

    std::deque<IMUPtr> imu_buffer_;

    sensor_msgs::msg::PointCloud2::SharedPtr ref_msg_;
    double last_t_latest_ = 0.0;
    double last_emitted_begin_ = -1.0;
    size_t emitted_frames_ = 0;
    size_t emitted_points_ = 0;
    size_t dropped_frames_ = 0;
    size_t lone_group_frames_ = 0;
};

}  // namespace lightning
