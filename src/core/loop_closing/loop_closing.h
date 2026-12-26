//
// Created by xiang on 25-4-21.
//

#ifndef LIGHTNING_LOOP_CLOSING_H
#define LIGHTNING_LOOP_CLOSING_H

#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/async_message_process.h"

#include "core/graph/optimizer.h"
#include "core/types/edge_se3.h"
#include "core/loop_closing/local_loop_refiner.h"

#include <deque>
#include <map>
#include <set>
#include <utility>

namespace lightning {

/**
 * 基于grid ndt的回环检测
 */
class LoopClosing {
   public:
    struct Options {
        Options() {}

        bool verbose_ = true;       // 输出调试信息
        bool online_mode_ = false;  // 切换离线-在线模式

        int loop_kf_gap_ = 20;       // 每隔多少个关键帧检查一次
        int loop_retry_kf_gap_ = 5;  // Bounded retry after unsuccessful registration
        int min_id_interval_ = 20;   // 被检查的关键帧ID间隔
        int closest_id_th_ = 50;     // 历史关键帧与当前帧的ID间隔
        double max_range_ = 30.0;    // 候选帧的最大距离
        double ndt_score_th_ = 0.6;  // ndt位姿分值

        /// 图优化权重
        double motion_trans_noise_ = 0.1;               // 位移权重
        double motion_rot_noise_ = 3.0 * M_PI / 180.0;  // 旋转权重

        double loop_trans_noise_ = 0.2;               // 位移权重
        double loop_rot_noise_ = 3.0 * M_PI / 180.0;  // 旋转权重

        double rk_loop_th_ = 5.2 / 5;  // 回环的RK阈值

        bool with_height_ = true;
        bool optimize_on_every_keyframe_ = true;
        double height_noise_ = 0.1;
    };

    LoopClosing(Options options = Options()) { options_ = options; }
    ~LoopClosing();

    void Init(const std::string yaml_path);

    /// 向回环中添加一个关键帧
    void AddKF(Keyframe::Ptr kf);
    void WaitUntilIdle() { kf_thread_.WaitUntilIdle(); }
    /// Final batch robust optimization over all keyframes + all submitted loops
    /// with event-level weight normalisation (called once before SaveMap).
    void RunFinalGlobalOptimization();
    void RunLocalLoopBA();  // local point-cloud BA on the forced-loop region (L0113)

    /// 如果检测到新地回环并发生了优化，则调用回调
    using LoopClosedCallback = std::function<void()>;
    void SetLoopClosedCB(LoopClosedCallback cb) { loop_cb_ = cb; }

   protected:
    void HandleKF(Keyframe::Ptr kf);

    void DetectLoopCandidates();

    /// 计算回环候选位姿
    void ComputeLoopCandidates();

    /// 计算单个回环候选
    void ComputeForCandidate(LoopCandidate& c);
    void ComputeForCandidateAtYaw(LoopCandidate& c, double yaw_deg);
    std::vector<LoopCandidate> ComputeForCandidateYaws(const LoopCandidate& c,
                                                      const std::vector<double>& yaw_deg_list);
    std::vector<LoopCandidate> EvaluateQueryYaw(const std::vector<LoopCandidate>& cands,
                                                int query_id, double& chosen_yaw_deg);
    bool HasNearHistoryFrame(int query_id) const;

    // One entry per triggered frame: the frame ID and ALL of its high-score
    // NDT anchors.  The frame and its anchors are pushed and evicted together.
    struct DelayedLoopQueue {
        struct FrameEntry {
            int query_id = -1;
            std::vector<int> high_score_anchors;
            double best_yaw_deg = 0.0;  // query-level chosen yaw hypothesis
        };
        std::deque<FrameEntry> frames;
        int capacity = 5;
        void Push(int query_id, const std::vector<int>& anchors, double best_yaw_deg = 0.0) {
            FrameEntry entry;
            entry.query_id = query_id;
            entry.high_score_anchors = anchors;
            entry.best_yaw_deg = best_yaw_deg;
            frames.push_back(entry);
            while (static_cast<int>(frames.size()) > capacity) frames.pop_front();
        }
        int Size() const { return static_cast<int>(frames.size()); }
        bool Empty() const { return frames.empty(); }
        const FrameEntry& Front() const { return frames.front(); }
        const FrameEntry& Back() const { return frames.back(); }
        void Clear() { frames.clear(); }
    };

    void UpdateDelayedFlag();
    void PruneDelayedCache();
    bool RunDelayedDenseSearch(const std::vector<LoopCandidate>& scored,
                               std::vector<LoopCandidate>& accepted);
    bool RunDelayedTop3CorroborationSearch(std::vector<LoopCandidate>& accepted);

    /// 优化位姿
    void PoseOptimization();

    Options options_;

    Keyframe::Ptr last_kf_ = nullptr;
    Keyframe::Ptr last_loop_kf_ = nullptr;
    Keyframe::Ptr last_attempt_kf_ = nullptr;
    Keyframe::Ptr cur_kf_ = nullptr;
    std::vector<Keyframe::Ptr> all_keyframes_;
    std::vector<LoopCandidate> candidates_;

    AsyncMessageProcess<Keyframe::Ptr> kf_thread_;

    std::shared_ptr<miao::Optimizer> optimizer_ = nullptr;

    Mat6d info_motion_ = Mat6d::Identity();  // 关键帧间的运动信息阵
    Mat6d info_loops_ = Mat6d::Identity();   // 回环帧的信息矩阵

    std::vector<std::shared_ptr<miao::VertexSE3>> kf_vert_;
    std::vector<std::shared_ptr<miao::EdgeSE3>> edge_loops_;

    LoopClosedCallback loop_cb_;

    // Delayed-loop confirmation state (enabled by LIGHTNING_DELAYED_LOOP=1)
    bool delayed_loop_enabled_ = false;
    int delayed_queue_len_ = 5;
    int delayed_flag_span_ = 16;
    int delayed_topk_ = 2;
    int delayed_anchor_radius_ = 10;
    bool delayed_include_ties_ = false;
    double delayed_chi2_max_ = 100000.0;  // loose sanity cap; chi2 stays diagnostic
    std::vector<double> ndt_yaw_offsets_{-10.0, 0.0, 10.0};  // query-level yaw candidates (deg)
    std::vector<double> ndt_resolutions_{10.0, 5.0, 2.0, 1.0};  // NDT coarse-to-fine stages (m)
    double ndt_coarse_step_ = 2.0;       // step size for stages coarser than 10m
    int ndt_coarse_iterations_ = 100;    // iterations for stages coarser than 10m
    double near_xy_m_ = 10.0;                  // "near historical frame" XY radius (LIOPose XY, m)
    int near_history_loop_window_kf_ = 50;     // skip only if recent loop is within this window
    DelayedLoopQueue delayed_queue_;
    std::map<std::pair<int, int>, LoopCandidate> delayed_cache_;
    std::set<std::pair<int, int>> delayed_rejected_pairs_;
    int delayed_flag_ = 0;
    bool delayed_scan_pending_ = false;
    int delayed_last_miss_kf_ = -1;      // last frame with NO high-score NDT candidate
    bool delayed_detection_ran_ = false; // true only when Detect was not skipped
    bool delayed_pending_submit_ = false;
    std::vector<std::pair<int, int>> delayed_submitted_pairs_;
    std::vector<std::shared_ptr<miao::EdgeSE3>> delayed_submitted_edges_;

    struct DelayedSubmissionGroup {
        int submission_kf = -1;
        std::vector<std::shared_ptr<miao::EdgeSE3>> edges;
        std::vector<std::pair<int, int>> pairs;
    };
    std::vector<DelayedSubmissionGroup> delayed_submission_groups_;
    double final_loop_event_weight_ = 1.0;
    bool online_event_normalization_ = true;  // false: pure queue (L01)
    bool final_global_enabled_ = true;         // false: no final global (L01)
    bool persistent_group_enabled_ = false;    // final global: only accepted + persistent rejected block
    int persistent_min_events_ = 3;
    int persistent_window_kf_ = 40;
    double persistent_max_trans_ = 3.0;
    double persistent_max_rot_deg_ = 10.0;
    bool loop_surface_verify_enabled_ = false; // best1223-style loop surface support gate
    bool delayed_top3_corrob_enabled_ = false; // top3 anchor IDs + per-query >=2 anchor corroboration
    double surface_voxel_ = 0.30;
    double surface_inlier_dist_ = 0.40;
    double surface_min_overlap_ = 0.55;
    double surface_max_median_ = 0.25;
    int surface_min_inliers_ = 50;
    bool final_global_done_ = false;
    std::vector<LocalLoopConstraint> final_selected_loops_;
    bool local_loop_ba_enabled_ = false;
    bool final_force_lio_ = false;  // reproducibility: choose LIO basin for final global
    LocalLoopRefinerOptions local_loop_ba_options_;
};

}  // namespace lightning

#endif  // LIGHTNING_LOOP_CLOSING_H
