#pragma once

#include <sensor_msgs/msg/point_cloud2.hpp>

#include <deque>
#include <string>
#include <vector>

#include "common/imu.h"

namespace lightning {

struct FrameResequenceOptions {
    double window_ms = 100.0;                 // output frame length (one LiDAR rotation)
    double lookahead_ms = 300.0;              // hold until data frontier is 300 ms past buffer start
    int min_points = 1000;                    // safety minimum for an emitted window
    bool require_both_ring_groups = false;    // optionally require both 96-line groups
    int ring_group_split = 96;                // M20 merged clouds: 0..95 / 96..191
    int min_rings_each_group = 84;            // tolerance for missing rings in a partial sweep
};

/**
 * Convert merged dual-LiDAR PointCloud2 messages (100/200 ms mixed spans,
 * out-of-order points, possibly delayed complementary half-scans) into
 * contiguous 100 ms frames.
 *
 * LiDAR and IMU are buffered together and released together after a fixed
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

    /// Convert one raw merged PointCloud2 message into zero, one or two 100 ms frames.
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> IngestLidar(
        const sensor_msgs::msg::PointCloud2::SharedPtr& msg);

    /// End of stream: emit all remaining complete/partial 100 ms windows.
    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> Flush();

   private:
    struct TimedPoint {
        double t_abs = 0.0;  // absolute seconds
        uint16_t ring = 0;
        std::string bytes;   // original point_step bytes
    };

    static int FindFieldOffset(const sensor_msgs::msg::PointCloud2& msg, const std::string& name);
    static void SetHeaderStamp(sensor_msgs::msg::PointCloud2& msg, double stamp);
    static bool PointTimeLess(const TimedPoint& point, double t) { return point.t_abs < t; }

    sensor_msgs::msg::PointCloud2::SharedPtr BuildWindow(
        const sensor_msgs::msg::PointCloud2::SharedPtr& ref, size_t begin_index, size_t end_index,
        double window_begin, double window_end);

    FrameResequenceOptions options_;
    bool enabled_ = false;

    std::vector<TimedPoint> points_;
    std::deque<IMUPtr> imu_buffer_;

    sensor_msgs::msg::PointCloud2::SharedPtr ref_msg_;
    double last_emitted_begin_ = -1.0;
    size_t emitted_frames_ = 0;
    size_t emitted_points_ = 0;
    size_t dropped_windows_ = 0;
    size_t incomplete_ring_windows_ = 0;
};

}  // namespace lightning
