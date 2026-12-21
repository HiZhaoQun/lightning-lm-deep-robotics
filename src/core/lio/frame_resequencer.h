#pragma once

#include <sensor_msgs/msg/point_cloud2.hpp>

#include <deque>
#include <string>
#include <vector>

#include "common/imu.h"

namespace lightning {

struct FrameResequenceOptions {
    double window_ms = 100.0;                 // nominal rotation period, only used to split a same-group multi-rotation segment
    double lookahead_ms = 300.0;              // hold until data frontier is 300 ms past chunk end
    int min_points = 1000;                    // safety minimum for an emitted frame
    bool require_both_ring_groups = false;    // optionally drop frames that only contain one LiDAR group
    int ring_group_split = 96;                // M20 merged clouds: front 0..95 / rear 96..191
    int min_rings_each_group = 84;            // tolerance for missing returns
};

/**
 * B1: split every raw message into actual ring-group chunks, then merge
 * overlapping chunks; no shared 100 ms grid and no anchor+k*100 frames.
 *
 * Ring 0..95 and rings 96..191 are two independent 10 Hz RoboSense Airy
 * streams (front / rear, different fields of view). A raw message can contain
 * one front chunk and one rear chunk at different actual times (e.g. a 200 ms
 * frame: 0..103.1 ms + 103.1..200.3 ms), or several rotations of one group.
 *
 * Per message:
 *   - split points by ring group into front/rear;
 *   - within a group, a normal ~100 ms segment is ONE chunk with its actual
 *     [first point time, last point time]; only a same-group segment spanning
 *     more than one rotation (e.g. 200 ms rear) is split at ~period boundaries;
 *   - append chunks to pending, sort by actual chunk begin;
 *   - merge chunks whose time intervals overlap significantly (>=30% of the
 *     shorter chunk) into one frame [min begin, max end]; chunks that merely
 *     touch / do not overlap stay separate frames.
 *
 * Example: raw frame 0..200.3 -> chunks A 0..103.1 and B 103.1..200.3; next raw
 * frame 104..205 does NOT overlap A, but overlaps B (104..200.3), so B is merged
 * with the next chunk into frame 103.1..205; A stays a separate frame.
 *
 * LiDAR and IMU are buffered together and released after the 300 ms lookahead.
 */
class FrameResequencer {
   public:
    FrameResequencer() = default;

    void Configure(const FrameResequenceOptions& options);
    bool Enabled() const { return enabled_; }
    void Reset();

    void IngestIMU(const IMUPtr& imu);
    std::vector<IMUPtr> TakeBufferedIMU();

    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> IngestLidar(
        const sensor_msgs::msg::PointCloud2::SharedPtr& msg);

    std::vector<sensor_msgs::msg::PointCloud2::SharedPtr> Flush();

   private:
    struct TimedPoint {
        double t_abs = 0.0;
        uint16_t ring = 0;
        std::string bytes;
    };

    struct Chunk {
        double begin = 0.0;  // actual first point time
        double end = 0.0;    // actual last point time
        int group = 0;       // 0 = front 0..95, 1 = rear 96..191
        std::vector<TimedPoint> points;
    };

    static int FindFieldOffset(const sensor_msgs::msg::PointCloud2& msg, const std::string& name);
    static void SetHeaderStamp(sensor_msgs::msg::PointCloud2& msg, double stamp);

    sensor_msgs::msg::PointCloud2::SharedPtr BuildOutput(const std::vector<TimedPoint>& points,
                                                        double frame_begin, double frame_end);
    void DrainReady(double ready_cut, std::vector<sensor_msgs::msg::PointCloud2::SharedPtr>& out, bool flush);

    FrameResequenceOptions options_;
    bool enabled_ = false;

    std::vector<Chunk> pending_;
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
