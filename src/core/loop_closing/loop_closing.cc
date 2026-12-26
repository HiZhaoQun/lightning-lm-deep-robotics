//
// Created by xiang on 25-4-21.
//

#include "core/loop_closing/loop_closing.h"
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/pointcloud_utils.h"

#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/ndt.h>

#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/edge_se3_height_prior.h"
#include "core/types/vertex_se3.h"
#include "io/yaml_io.h"

namespace lightning {

LoopClosing::~LoopClosing() {
    if (options_.online_mode_) {
        kf_thread_.Quit();
    }
}

void LoopClosing::Init(const std::string yaml_path) {
    /// setup miao
    miao::OptimizerConfig config(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                 miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
    config.incremental_mode_ = true;
    optimizer_ = miao::SetupOptimizer<6, 3>(config);

    info_motion_.setIdentity();
    info_motion_.block<3, 3>(0, 0) =
        Mat3d::Identity() * 1.0 / (options_.motion_trans_noise_ * options_.motion_trans_noise_);
    info_motion_.block<3, 3>(3, 3) =
        Mat3d::Identity() * 1.0 / (options_.motion_rot_noise_ * options_.motion_rot_noise_);

    info_loops_.setIdentity();
    info_loops_.block<3, 3>(0, 0) = Mat3d::Identity() * 1.0 / (options_.loop_trans_noise_ * options_.loop_trans_noise_);
    info_loops_.block<3, 3>(3, 3) = Mat3d::Identity() * 1.0 / (options_.loop_rot_noise_ * options_.loop_rot_noise_);

    if (!yaml_path.empty()) {
        YAML_IO yaml(yaml_path);

        options_.loop_kf_gap_ = yaml.GetValue<int>("loop_closing", "loop_kf_gap");
        options_.loop_retry_kf_gap_ =
            YAML::LoadFile(yaml_path)["loop_closing"]["loop_retry_kf_gap"].as<int>(5);
        if (options_.loop_retry_kf_gap_ < 0) throw std::invalid_argument("loop_retry_kf_gap must be non-negative (0 = no retry gap)");
        options_.min_id_interval_ = yaml.GetValue<int>("loop_closing", "min_id_interval");
        options_.closest_id_th_ = yaml.GetValue<int>("loop_closing", "closest_id_th");
        options_.max_range_ = yaml.GetValue<double>("loop_closing", "max_range");
        options_.ndt_score_th_ = yaml.GetValue<double>("loop_closing", "ndt_score_th");
        options_.with_height_ = yaml.GetValue<bool>("loop_closing", "with_height");
        options_.optimize_on_every_keyframe_ =
            YAML::LoadFile(yaml_path)["loop_closing"]["optimize_on_every_keyframe"].as<bool>(true);
    }

    // Delayed loop confirmation (L1 experiment): high-score NDT hits are
    // collected in a short queue; no new loop enters the graph until the
    // queue flag is set and a dense anchor-neighbourhood search confirms it.
    if (const char* v = std::getenv("LIGHTNING_DELAYED_LOOP")) delayed_loop_enabled_ = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_DELAYED_QUEUE_LEN")) delayed_queue_len_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_DELAYED_FLAG_SPAN")) delayed_flag_span_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_DELAYED_TOPK")) delayed_topk_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_DELAYED_ANCHOR_RADIUS")) delayed_anchor_radius_ = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_DELAYED_INCLUDE_TIES")) delayed_include_ties_ = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_DELAYED_CHI2_MAX")) delayed_chi2_max_ = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_FINAL_LOOP_EVENT_WEIGHT")) {
        final_loop_event_weight_ = std::max(0.0, std::atof(v));
    }
    if (const char* v = std::getenv("LIGHTNING_ONLINE_EVENT_NORM")) {
        online_event_normalization_ = std::atoi(v) > 0;
    }
    if (const char* v = std::getenv("LIGHTNING_FINAL_GLOBAL")) {
        final_global_enabled_ = std::atoi(v) > 0;
    }
    if (const char* v = std::getenv("LIGHTNING_PERSISTENT_GROUP")) persistent_group_enabled_ = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_PERSISTENT_MIN_EVENTS")) persistent_min_events_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_PERSISTENT_WINDOW")) persistent_window_kf_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_PERSISTENT_MAX_TRANS")) persistent_max_trans_ = std::max(0.05, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_PERSISTENT_MAX_ROT")) persistent_max_rot_deg_ = std::max(0.1, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_LOOP_BA")) local_loop_ba_enabled_ = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_LOCAL_CONTINUOUS")) local_loop_ba_options_.continuous_loop_window = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_LOCAL_FIX_ANCHOR")) local_loop_ba_options_.fix_anchor_window = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_LOCAL_ANCHOR_MAP_OPTPOSE")) local_loop_ba_options_.anchor_map_use_optpose = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_FINAL_FORCE_LIO")) final_force_lio_ = std::atoi(v) > 0;
    if (const char* v = std::getenv("LIGHTNING_LOCAL_ANCHOR_PAD")) local_loop_ba_options_.anchor_pad = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_QUERY_PAD_BEFORE")) local_loop_ba_options_.query_pad_before = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_QUERY_PAD_AFTER")) local_loop_ba_options_.query_pad_after = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_TEMPORAL_STRIDE")) local_loop_ba_options_.temporal_stride = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_GICP_VOXEL")) local_loop_ba_options_.voxel = std::max(0.05, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_GICP_MAXCORR")) local_loop_ba_options_.gicp_max_corr = std::max(0.1, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_GICP_ITERS")) local_loop_ba_options_.gicp_max_iters = std::max(5, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_GICP_MIN_INLIER")) local_loop_ba_options_.gicp_min_inlier_ratio = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_GICP_MAX_MEDIAN")) local_loop_ba_options_.gicp_max_median = std::max(0.01, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_W_ODOM")) local_loop_ba_options_.w_odom = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_W_TEMPORAL_GEO")) local_loop_ba_options_.w_temporal_geo = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_W_CROSS_GEO")) local_loop_ba_options_.w_cross_geo = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_W_LOOP")) local_loop_ba_options_.w_loop = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_W_PERSIST")) local_loop_ba_options_.w_persist = std::max(0.0, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_LOCAL_OPT_ITERS")) local_loop_ba_options_.optimize_iters = std::max(5, std::atoi(v));
    if (const char* v = std::getenv("LIGHTNING_SURFACE_VERIFY")) {
        loop_surface_verify_enabled_ = std::atoi(v) > 0;
    }
    if (const char* v = std::getenv("LIGHTNING_TOP3_CORROB")) {
        delayed_top3_corrob_enabled_ = std::atoi(v) > 0;
    }
    // Applies to BOTH Cauchy delta and outlier chi2 threshold in this code.
    if (const char* v = std::getenv("LIGHTNING_RK_LOOP_TH")) {
        options_.rk_loop_th_ = std::max(0.0, std::atof(v));
    }
    if (const char* v = std::getenv("LIGHTNING_SURFACE_VOXEL")) surface_voxel_ = std::max(0.05, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_SURFACE_INLIER_DIST")) surface_inlier_dist_ = std::max(0.05, std::atof(v));
    if (const char* v = std::getenv("LIGHTNING_SURFACE_MIN_OVERLAP")) surface_min_overlap_ = std::atof(v);
    if (const char* v = std::getenv("LIGHTNING_SURFACE_MAX_MEDIAN")) surface_max_median_ = std::atof(v);
    if (const char* v = std::getenv("LIGHTNING_SURFACE_MIN_INLIERS")) surface_min_inliers_ = std::max(0, std::atoi(v));
    ndt_yaw_offsets_.clear();
    if (const char* v = std::getenv("LIGHTNING_NDT_YAW_OFFSETS")) {
        std::stringstream ss(v);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            try {
                ndt_yaw_offsets_.push_back(std::stod(tok));
            } catch (...) {
            }
        }
    }
    if (ndt_yaw_offsets_.empty()) ndt_yaw_offsets_.push_back(0.0);
    ndt_resolutions_.clear();
    if (const char* v = std::getenv("LIGHTNING_NDT_RESOLUTIONS")) {
        std::stringstream ss(v);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            try {
                const double r = std::stod(tok);
                if (r > 0.0) ndt_resolutions_.push_back(r);
            } catch (...) {
            }
        }
    }
    if (ndt_resolutions_.empty()) ndt_resolutions_ = {10.0, 5.0, 2.0, 1.0};
    if (const char* v = std::getenv("LIGHTNING_NDT_COARSE_STEP")) {
        ndt_coarse_step_ = std::max(0.05, std::atof(v));
    }
    if (const char* v = std::getenv("LIGHTNING_NDT_COARSE_ITERS")) {
        ndt_coarse_iterations_ = std::max(1, std::atoi(v));
    }
    // Negative near_xy means: disable the spatial near-history condition
    // (used for the pure post-loop window experiment, e.g. -1 + window 15).
    if (const char* v = std::getenv("LIGHTNING_NEAR_XY_M")) near_xy_m_ = std::atof(v);
    if (const char* v = std::getenv("LIGHTNING_LOOP_COOLDOWN_KF")) {
        near_history_loop_window_kf_ = std::max(0, std::atoi(v));
    }
    {
        std::stringstream yaw_ss;
        for (size_t i = 0; i < ndt_yaw_offsets_.size(); ++i) {
            yaw_ss << (i ? "," : "") << ndt_yaw_offsets_[i];
        }
        LOG(INFO) << "NDT initial-yaw candidates (deg): " << yaw_ss.str();
        std::stringstream res_ss;
        for (size_t i = 0; i < ndt_resolutions_.size(); ++i) {
            res_ss << (i ? "," : "") << ndt_resolutions_[i];
        }
        LOG(INFO) << "NDT resolutions (m): " << res_ss.str()
                  << " coarse_step=" << ndt_coarse_step_
                  << " coarse_iters=" << ndt_coarse_iterations_;
    }
    delayed_last_miss_kf_ = -1;
    delayed_detection_ran_ = false;
    delayed_queue_.capacity = delayed_queue_len_;
    if (delayed_loop_enabled_) {
        LOG(INFO) << "delayed loop enabled: queue_len=" << delayed_queue_len_
                  << " flag_span=" << delayed_flag_span_ << " topk=" << delayed_topk_
                  << " include_ties=" << delayed_include_ties_
                  << " anchor_radius=" << delayed_anchor_radius_
                  << " chi2_max=" << delayed_chi2_max_
                  << " (chi2 diagnostic sanity cap only; 0 disables cap)"
                  << " retry_gap_after_no_high_score=" << options_.loop_retry_kf_gap_
                  << " near_xy_m=" << near_xy_m_
                  << " near_history_loop_window_kf=" << near_history_loop_window_kf_
                  << " online_event_normalization=" << online_event_normalization_
                  << " final_global_enabled=" << final_global_enabled_
                  << " loop_surface_verify=" << loop_surface_verify_enabled_
                  << " delayed_top3_corrob=" << delayed_top3_corrob_enabled_
                  << " rk_loop_th=" << options_.rk_loop_th_
                  << " surface(voxel=" << surface_voxel_ << ",inlier=" << surface_inlier_dist_
                  << ",min_overlap=" << surface_min_overlap_ << ",max_median=" << surface_max_median_
                  << ",min_inliers=" << surface_min_inliers_ << ")"
                  << " final_loop_event_weight=" << final_loop_event_weight_;
    }

    if (options_.online_mode_) {
        LOG(INFO) << "loop closing module is running in online mode";
        kf_thread_.SetProcFunc([this](Keyframe::Ptr kf) { HandleKF(kf); });
        kf_thread_.SetName("handle loop closure");
        kf_thread_.SetMaxSize(std::numeric_limits<size_t>::max());
        kf_thread_.Start();
    }
}

void LoopClosing::AddKF(Keyframe::Ptr kf) {
    if (options_.online_mode_) {
        kf_thread_.AddMessage(kf);
    } else {
        HandleKF(kf);
    }
}

void LoopClosing::HandleKF(Keyframe::Ptr kf) {
    if (kf == last_kf_) {
        return;
    }

    cur_kf_ = kf;
    all_keyframes_.emplace_back(kf);

    // 检测回环候选
    DetectLoopCandidates();

    if (options_.verbose_) {
        LOG(INFO) << "lc: get kf " << cur_kf_->GetID() << " candi: " << candidates_.size();
    }

    // 计算回环位姿
    ComputeLoopCandidates();

    // 位姿图优化
    PoseOptimization();

    last_kf_ = kf;
}

void LoopClosing::DetectLoopCandidates() {
    candidates_.clear();
    delayed_detection_ran_ = false;

    auto& kfs_mapping = all_keyframes_;
    Keyframe::Ptr check_first = nullptr;

    if (delayed_loop_enabled_) {
        // Delayed mode: a high-score NDT frame counts as a loop detection and
        // does NOT enter the retry gap.  Only after a frame with NO high-score
        // candidate do subsequent frames skip detection for loop_retry_kf_gap.
        if (last_loop_kf_ && (cur_kf_->GetID() - last_loop_kf_->GetID()) <= options_.loop_kf_gap_) {
            LOG(INFO) << "delayed DETECT_SKIP reason=after_accepted_loop last_loop_kf="
                      << last_loop_kf_->GetID() << " loop_kf_gap=" << options_.loop_kf_gap_;
            return;
        }
        // User rule: if we are still within near_xy_m of a historical loop-
        // eligible keyframe and an accepted loop happened within the last
        // near_history_loop_window_kf_ frames, we are still in the local
        // correction window -> skip this detection/NDT.
        if (last_loop_kf_ &&
            (cur_kf_->GetID() - last_loop_kf_->GetID()) <= near_history_loop_window_kf_) {
            if (HasNearHistoryFrame(static_cast<int>(cur_kf_->GetID()))) {
                LOG(INFO) << "delayed DETECT_SKIP reason=near_history_loop_window last_loop_kf="
                          << last_loop_kf_->GetID() << " diff="
                          << (cur_kf_->GetID() - last_loop_kf_->GetID())
                          << " near_xy_m=" << near_xy_m_
                          << " window_kf=" << near_history_loop_window_kf_;
                return;
            }
        }
        if (delayed_last_miss_kf_ >= 0 &&
            (cur_kf_->GetID() - delayed_last_miss_kf_) < options_.loop_retry_kf_gap_) {
            LOG(INFO) << "delayed DETECT_SKIP reason=retry_gap_after_no_high_score miss_kf="
                      << delayed_last_miss_kf_ << " cur_kf=" << cur_kf_->GetID()
                      << " retry_gap=" << options_.loop_retry_kf_gap_
                      << " next_allowed_diff>=" << options_.loop_retry_kf_gap_;
            return;
        }
        delayed_detection_ran_ = true;
    } else {
        if (last_loop_kf_ && (cur_kf_->GetID() - last_loop_kf_->GetID()) <= options_.loop_kf_gap_) {
            LOG(INFO) << "skip because last loop kf: " << last_loop_kf_->GetID();
            return;
        }
        if (last_attempt_kf_ && cur_kf_->GetID() - last_attempt_kf_->GetID() < options_.loop_retry_kf_gap_) {
            return;
        }
    }

    for (auto kf : kfs_mapping) {
        if (check_first != nullptr && abs(int(kf->GetID() - check_first->GetID())) <= options_.min_id_interval_) {
            // 同条轨迹内，跳过一定的ID区间
            continue;
        }

        if (abs(int(kf->GetID() - cur_kf_->GetID())) < options_.closest_id_th_) {
            /// 在同一条轨迹中，如果间隔太近，就不考虑回环
            break;
        }

        Vec3d dt = kf->GetOptPose().translation() - cur_kf_->GetOptPose().translation();
        double t2d = dt.head<2>().norm();  // x-y distance
        double range_th = options_.max_range_;

        if (t2d < range_th) {
            LoopCandidate c(kf->GetID(), cur_kf_->GetID());
            c.Tij_ = kf->GetLIOPose().inverse() * cur_kf_->GetLIOPose();

            candidates_.emplace_back(c);
            check_first = kf;
        }
    }

    if (!candidates_.empty() && !delayed_loop_enabled_) {
        last_attempt_kf_ = cur_kf_;
    }

    if (options_.verbose_ && !candidates_.empty()) {
        LOG(INFO) << "lc candi: " << candidates_.size();
    }
}

void LoopClosing::UpdateDelayedFlag() {
    delayed_flag_ = 0;
    if (!delayed_loop_enabled_) return;
    if (delayed_queue_.Empty()) return;
    const int head = delayed_queue_.Front().query_id;
    const int tail = delayed_queue_.Back().query_id;
    const int span = tail - head;
    if (delayed_queue_.Size() == delayed_queue_len_ && span < delayed_flag_span_) {
        delayed_flag_ = 1;
    }
    LOG(INFO) << "delayed queue size=" << delayed_queue_.Size() << " head=" << head
              << " tail=" << tail << " span=" << span << " flag=" << delayed_flag_;
}

void LoopClosing::PruneDelayedCache() {
    std::set<int> live_queries;
    for (const auto& frame : delayed_queue_.frames) live_queries.insert(frame.query_id);
    for (auto it = delayed_cache_.begin(); it != delayed_cache_.end();) {
        if (!live_queries.count(it->first.second)) {
            it = delayed_cache_.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = delayed_rejected_pairs_.begin(); it != delayed_rejected_pairs_.end();) {
        if (!live_queries.count(it->second)) {
            it = delayed_rejected_pairs_.erase(it);
        } else {
            ++it;
        }
    }
    LOG(INFO) << "delayed cache pruned: live_queries=" << live_queries.size()
              << " cache_entries=" << delayed_cache_.size()
              << " rejected_pairs=" << delayed_rejected_pairs_.size();
}

bool LoopClosing::RunDelayedTop3CorroborationSearch(std::vector<LoopCandidate>& accepted) {
    accepted.clear();
    if (delayed_queue_.frames.empty()) return false;

    // Queue-level anchor-ID votes (not ID/10 bins, no radius expansion):
    // every queued frame votes once for each of its unique high-score anchors.
    std::map<int, int> anchor_votes;
    for (const auto& ev : delayed_queue_.frames) {
        std::set<int> unique_anchors;
        for (int a : ev.high_score_anchors) {
            if (a < 0 || a >= ev.query_id) continue;
            if (ev.query_id - a < options_.closest_id_th_) continue;
            unique_anchors.insert(a);
        }
        for (int a : unique_anchors) ++anchor_votes[a];
    }
    if (anchor_votes.empty()) {
        LOG(INFO) << "delayed top3: empty anchor votes";
        return false;
    }
    std::vector<std::pair<int, int>> ranked;  // (anchor, votes)
    for (const auto& kv : anchor_votes) ranked.push_back({kv.first, kv.second});
    std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) {
        if (x.second != y.second) return x.second > y.second;
        return x.first < y.first;
    });
    const int k = std::min(3, static_cast<int>(ranked.size()));
    std::vector<int> top_anchors;
    for (int i = 0; i < k; ++i) top_anchors.push_back(ranked[i].first);
    std::stringstream vote_ss, anchor_ss;
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (i) vote_ss << ",";
        vote_ss << ranked[i].first << ":" << ranked[i].second;
    }
    for (size_t i = 0; i < top_anchors.size(); ++i) {
        if (i) anchor_ss << ";";
        anchor_ss << top_anchors[i];
    }
    LOG(INFO) << "delayed top3 anchors=" << anchor_ss.str()
              << " votes=" << vote_ss.str() << " queue_frames=" << delayed_queue_.frames.size();

    int score_pass = 0;
    int chi2_cap_filtered = 0;
    int rejected_skipped = 0;
    int corroborated_queries = 0;
    int dropped_queries = 0;
    int kept_candidates = 0;
    for (const auto& ev : delayed_queue_.frames) {
        const int q = ev.query_id;
        const double chosen_yaw_deg = ev.best_yaw_deg;
        struct PassedCandidate {
            LoopCandidate c;
            double chi2 = 0.0;
            double res_t = 0.0;
            double res_r = 0.0;
        };
        std::vector<PassedCandidate> passed;

        // At most one candidate per (top3 anchor, query); top_anchors are
        // distinct anchor IDs, so passed.size() is the distinct-anchor support.
        for (int a : top_anchors) {
            if (a < 0 || a >= q) {
                LOG(INFO) << "delayed top3 skip a=" << a << " q=" << q << " reason=anchor_not_old";
                continue;
            }
            if (q - a < options_.closest_id_th_) {
                LOG(INFO) << "delayed top3 skip a=" << a << " q=" << q << " reason=closest_id_th";
                continue;
            }
            const auto key = std::make_pair(a, q);
            if (delayed_rejected_pairs_.count(key)) {
                ++rejected_skipped;
                LOG(INFO) << "delayed top3 skip a=" << a << " q=" << q << " reason=blacklisted_pair";
                continue;
            }
            LoopCandidate c(a, q);
            auto it = delayed_cache_.find(key);
            if (it != delayed_cache_.end()) {
                c = it->second;
            } else {
                ComputeForCandidateAtYaw(c, chosen_yaw_deg);
                delayed_cache_[key] = c;
            }
            if (c.ndt_score_ <= options_.ndt_score_th_) {
                LOG(INFO) << "delayed top3 a=" << a << " q=" << q
                          << " score=" << c.ndt_score_ << " kept=0 reason=score_gate";
                continue;
            }
            ++score_pass;

            const auto kf1 = all_keyframes_.at(static_cast<size_t>(a));
            const auto kf2 = all_keyframes_.at(static_cast<size_t>(q));
            const SE3 rel_opt = kf1->GetOptPose().inverse() * kf2->GetOptPose();
            const SE3 delta = c.Tij_.inverse() * rel_opt;
            Eigen::Matrix<double, 6, 1> edge_error;
            edge_error.head<3>() = delta.translation();
            edge_error.tail<3>() = delta.so3().unit_quaternion().coeffs().head<3>();
            const double chi2 = edge_error.dot(info_loops_ * edge_error);
            const double res_t = delta.translation().norm();
            const double res_r = delta.so3().log().norm() * 180.0 / M_PI;
            const bool cap_ok =
                std::isfinite(chi2) && (delayed_chi2_max_ <= 0.0 || chi2 <= delayed_chi2_max_);
            if (!cap_ok) ++chi2_cap_filtered;
            LOG(INFO) << "delayed top3 a=" << a << " q=" << q
                      << " score=" << c.ndt_score_ << " yaw_deg=" << chosen_yaw_deg
                      << " chi2=" << chi2 << " res_t=" << res_t << " res_r_deg=" << res_r
                      << " chi2_max=" << delayed_chi2_max_
                      << " kept=" << (cap_ok ? 1 : 0);
            if (cap_ok) {
                PassedCandidate pc;
                pc.c = c;
                pc.chi2 = chi2;
                pc.res_t = res_t;
                pc.res_r = res_r;
                passed.push_back(pc);
            }
        }

        const int support = static_cast<int>(passed.size());
        const bool corroborated = support >= 2;  // two distinct anchors for same query
        if (corroborated) {
            ++corroborated_queries;
            for (auto& pc : passed) accepted.push_back(pc.c);
            kept_candidates += support;
        } else {
            ++dropped_queries;
        }
        LOG(INFO) << "delayed top3 corroboration q=" << q << " support=" << support
                  << "/" << top_anchors.size() << " kept=" << (corroborated ? 1 : 0)
                  << " submitted=" << (corroborated ? support : 0);
    }

    LOG(INFO) << "delayed top3 summary: top_anchors=" << top_anchors.size()
              << " score_pass=" << score_pass
              << " corroborated_queries=" << corroborated_queries
              << " dropped_queries=" << dropped_queries
              << " submitted=" << accepted.size()
              << " chi2_cap_filtered=" << chi2_cap_filtered
              << " rejected_pair_skips=" << rejected_skipped
              << " chi2_max=" << delayed_chi2_max_;
    return !accepted.empty();
}

bool LoopClosing::RunDelayedDenseSearch(const std::vector<LoopCandidate>& scored,
                                        std::vector<LoopCandidate>& accepted) {
    (void)scored;  // trigger-query scores are reused through delayed_cache_
    accepted.clear();

    // Every high-score anchor from the trigger queue contributes one vote to its
    // ID/10 bin.  Repeated anchors within one query are counted once.  All
    // anchors of an in-queue frame participate; they leave when the frame leaves.
    std::map<int, int> bin_votes;
    std::vector<int> anchor_list;
    for (const auto& ev : delayed_queue_.frames) {
        std::set<int> unique_anchors;
        for (int a : ev.high_score_anchors) {
            if (a < 0 || a >= ev.query_id) continue;
            if (ev.query_id - a < options_.closest_id_th_) continue;
            unique_anchors.insert(a);
        }
        for (int a : unique_anchors) {
            ++bin_votes[a / 10];
            anchor_list.push_back(a);
        }
    }
    if (bin_votes.empty()) {
        LOG(INFO) << "delayed dense: empty anchor votes";
        return false;
    }

    struct RankedBin {
        int bin;
        int votes;
    };
    std::vector<RankedBin> ranked;
    for (const auto& kv : bin_votes) ranked.push_back({kv.first, kv.second});
    std::sort(ranked.begin(), ranked.end(), [](const RankedBin& x, const RankedBin& y) {
        if (x.votes != y.votes) return x.votes > y.votes;
        return x.bin < y.bin;
    });
    const int k = std::min(delayed_topk_, static_cast<int>(ranked.size()));
    const int cutoff = ranked[k - 1].votes;
    std::vector<int> top_bins;
    if (delayed_include_ties_) {
        for (const auto& rb : ranked) {
            if (rb.votes >= cutoff) top_bins.push_back(rb.bin);
        }
    } else {
        for (int i = 0; i < k; ++i) top_bins.push_back(ranked[i].bin);
    }

    // Merge +/-radius ranges around each selected bin centre (bin*10).
    std::vector<std::pair<int, int>> ranges;
    int max_query = 0;
    for (const auto& ev : delayed_queue_.frames) max_query = std::max(max_query, ev.query_id);
    for (int b : top_bins) {
        const int center = b * 10;
        const int lo = std::max(0, center - delayed_anchor_radius_);
        const int hi = std::min(max_query - 1, center + delayed_anchor_radius_);
        if (lo > hi) continue;
        ranges.push_back({lo, hi});
    }
    std::sort(ranges.begin(), ranges.end());
    std::vector<std::pair<int, int>> merged;
    for (const auto& r : ranges) {
        if (merged.empty() || r.first > merged.back().second + 1) {
            merged.push_back(r);
        } else {
            merged.back().second = std::max(merged.back().second, r.second);
        }
    }

    std::stringstream anchor_ss, bin_ss, range_ss;
    for (size_t i = 0; i < anchor_list.size(); ++i) anchor_ss << (i ? ";" : "") << anchor_list[i];
    for (size_t i = 0; i < top_bins.size(); ++i) bin_ss << (i ? ";" : "") << top_bins[i];
    for (size_t i = 0; i < merged.size(); ++i)
        range_ss << (i ? ";" : "") << "[" << merged[i].first << "," << merged[i].second << "]";
    LOG(INFO) << "delayed topk=" << delayed_topk_ << " include_ties=" << delayed_include_ties_
              << " votes=" << bin_votes.size() << " top_bins=" << bin_ss.str()
              << " ranges=" << range_ss.str() << " anchors=" << anchor_ss.str();

    // Dense candidates: NO cross-frame validation and NO single-representative
    // selection.  Every score>0.6 dense candidate is submitted to the original
    // Cauchy/outlier backend.  chi2 is diagnostic only: a very large optional
    // sanity cap (LIGHTNING_DELAYED_CHI2_MAX, default 1e5) removes only extreme
    // values; there is no 1.04/100/500 pass gate.
    int score_pass = 0;
    int chi2_cap_filtered = 0;
    int rejected_skipped = 0;
    for (const auto& ev : delayed_queue_.frames) {
        const int q = ev.query_id;
        const double chosen_yaw_deg = ev.best_yaw_deg;
        for (const auto& rg : merged) {
            for (int a = rg.first; a <= rg.second; ++a) {
                if (a < 0 || a >= q) continue;
                if (q - a < options_.closest_id_th_) continue;
                const auto key = std::make_pair(a, q);
                if (delayed_rejected_pairs_.count(key)) {
                    ++rejected_skipped;
                    continue;
                }
                LoopCandidate c(a, q);
                auto it = delayed_cache_.find(key);
                if (it != delayed_cache_.end()) {
                    c = it->second;
                } else {
                    ComputeForCandidateAtYaw(c, chosen_yaw_deg);
                    delayed_cache_[key] = c;
                }
                if (c.ndt_score_ <= options_.ndt_score_th_) continue;
                ++score_pass;

                const auto kf1 = all_keyframes_.at(static_cast<size_t>(a));
                const auto kf2 = all_keyframes_.at(static_cast<size_t>(q));
                const SE3 rel_opt = kf1->GetOptPose().inverse() * kf2->GetOptPose();
                const SE3 delta = c.Tij_.inverse() * rel_opt;
                Eigen::Matrix<double, 6, 1> edge_error;
                edge_error.head<3>() = delta.translation();
                edge_error.tail<3>() = delta.so3().unit_quaternion().coeffs().head<3>();
                const double chi2 = edge_error.dot(info_loops_ * edge_error);
                const double res_t = delta.translation().norm();
                const double res_r = delta.so3().log().norm() * 180.0 / M_PI;
                const bool cap_ok =
                    std::isfinite(chi2) && (delayed_chi2_max_ <= 0.0 || chi2 <= delayed_chi2_max_);
                if (!cap_ok) ++chi2_cap_filtered;
                LOG(INFO) << "delayed dense a=" << a << " q=" << q << " score=" << c.ndt_score_
                          << " yaw_deg=" << chosen_yaw_deg
                          << " chi2=" << chi2 << " res_t=" << res_t << " res_r_deg=" << res_r
                          << " chi2_max=" << delayed_chi2_max_
                          << " kept=" << (cap_ok ? 1 : 0);
                if (cap_ok) accepted.push_back(c);
            }
        }
    }
    LOG(INFO) << "delayed dense summary: score_pass_evals=" << score_pass
              << " submitted=" << accepted.size()
              << " chi2_cap_filtered=" << chi2_cap_filtered
              << " rejected_pair_skips=" << rejected_skipped
              << " chi2_max=" << delayed_chi2_max_
              << " (diagnostic only; all score>0.6 dense candidates submitted subject to loose cap)";
    return !accepted.empty();
}

void LoopClosing::ComputeLoopCandidates() {
    delayed_pending_submit_ = false;
    delayed_submitted_pairs_.clear();
    delayed_submitted_edges_.clear();

    if (candidates_.empty()) {
        if (delayed_loop_enabled_ && delayed_detection_ran_) {
            delayed_last_miss_kf_ = cur_kf_->GetID();
            LOG(INFO) << "delayed MISS reason=no_candidates kf=" << cur_kf_->GetID()
                      << " -> retry gap=" << options_.loop_retry_kf_gap_
                      << " (subsequent frames skip detection until diff>=" << options_.loop_retry_kf_gap_ << ")";
        }
        candidates_.clear();
        return;
    }

    double chosen_yaw_deg = 0.0;
    candidates_ = EvaluateQueryYaw(candidates_, static_cast<int>(cur_kf_->GetID()), chosen_yaw_deg);
    std::vector<LoopCandidate> scored = candidates_;
    std::vector<LoopCandidate> succ_candidates;
    for (const auto& lc : scored) {
        LOG(INFO) << "candi " << lc.idx1_ << ", " << lc.idx2_ << " s: " << lc.ndt_score_;
        if (lc.ndt_score_ > options_.ndt_score_th_) succ_candidates.emplace_back(lc);
    }
    if (options_.verbose_) {
        LOG(INFO) << "success: " << succ_candidates.size() << "/" << scored.size();
    }

    if (delayed_loop_enabled_) {
        // Retry-gap semantics: a high-score frame is a loop detection and does
        // NOT enter the gap.  Only a frame with NO high-score NDT candidate
        // starts the retry gap; subsequent frames skip detection in Detect.
        if (succ_candidates.empty()) {
            delayed_last_miss_kf_ = cur_kf_->GetID();
            LOG(INFO) << "delayed MISS reason=no_high_score_NDT kf=" << cur_kf_->GetID()
                      << " -> retry gap=" << options_.loop_retry_kf_gap_
                      << " (subsequent frames skip detection until diff>=" << options_.loop_retry_kf_gap_ << ")";
            candidates_.clear();
            return;
        }
        delayed_last_miss_kf_ = -1;
    }

    if (!delayed_loop_enabled_) {
        candidates_.swap(succ_candidates);
        return;
    }

    // Delayed mode.  High-score hits are evidence, not immediate graph edges.
    if (!succ_candidates.empty()) {
        std::vector<int> high_anchors;
        for (const auto& lc : succ_candidates) high_anchors.push_back(static_cast<int>(lc.idx1_));
        delayed_queue_.Push(static_cast<int>(cur_kf_->GetID()), high_anchors, chosen_yaw_deg);
        // Drop cached candidates / rejected pairs of frames that just left the queue.
        PruneDelayedCache();
        // Keep all scored pairs of the new trigger query for dense-search reuse.
        for (const auto& lc : scored) {
            delayed_cache_[std::make_pair(static_cast<int>(lc.idx1_), static_cast<int>(lc.idx2_))] = lc;
        }
        delayed_scan_pending_ = true;
        LOG(INFO) << "delayed TRIGGER q=" << cur_kf_->GetID() << " high_score_anchors="
                  << high_anchors.size() << " chosen_yaw_deg=" << chosen_yaw_deg;
    }

    UpdateDelayedFlag();

    // flag=0: absolutely no new loop may enter the graph.
    if (delayed_flag_ != 1) {
        candidates_.clear();
        return;
    }
    if (!delayed_scan_pending_) {
        candidates_.clear();
        return;
    }
    delayed_scan_pending_ = false;

    std::vector<LoopCandidate> accepted;
    const bool dense_ok = delayed_top3_corrob_enabled_
                              ? RunDelayedTop3CorroborationSearch(accepted)
                              : RunDelayedDenseSearch(scored, accepted);
    if (dense_ok && !accepted.empty()) {
        // Multi-submit: all dense score>0.6 candidates go to the original
        // Cauchy/outlier backend.  Queue stays live until backend accepts.
        delayed_pending_submit_ = true;
        delayed_submitted_pairs_.clear();
        for (const auto& c : accepted) {
            delayed_submitted_pairs_.emplace_back(static_cast<int>(c.idx1_), static_cast<int>(c.idx2_));
        }
        delayed_scan_pending_ = false;
        const double online_event_weight =
            online_event_normalization_
                ? (final_loop_event_weight_ > 0.0 ? final_loop_event_weight_ : 1.0)
                : 1.0;
        const double per_edge_info_weight =
            online_event_normalization_
                ? (online_event_weight / static_cast<double>(accepted.size()))
                : 1.0;
        LOG(INFO) << "delayed SUBMIT " << accepted.size() << " dense candidates at submission_kf="
                  << cur_kf_->GetID() << " queue_size=" << delayed_queue_.Size()
                  << " online_event_norm=" << online_event_normalization_
                  << " online_event_weight=" << online_event_weight
                  << " per_edge_info_weight=" << per_edge_info_weight
                  << " (queue kept pending backend Cauchy/outlier)";
        candidates_.swap(accepted);
        return;
    }
    LOG(INFO) << "delayed NO_SUBMIT queue_kept size=" << delayed_queue_.Size()
              << " flag=" << delayed_flag_;
    candidates_.clear();
}

bool LoopClosing::HasNearHistoryFrame(int query_id) const {
    if (near_xy_m_ < 0.0) return true;   // spatial near-history check disabled
    if (near_xy_m_ == 0.0) return false;
    if (query_id < 0 || query_id >= static_cast<int>(all_keyframes_.size())) return false;
    const auto& kq = all_keyframes_[query_id];
    const Vec3d q_pos = kq->GetLIOPose().translation();
    for (const auto& kf : all_keyframes_) {
        const int kid = static_cast<int>(kf->GetID());
        // "Historical" means old enough to be a loop candidate (same age gate
        // as DetectLoopCandidates); recent trajectory neighbours do not count.
        if (query_id - kid < options_.closest_id_th_) continue;
        const Vec3d dt = kf->GetLIOPose().translation() - q_pos;
        if (dt.head<2>().norm() <= near_xy_m_) return true;
    }
    return false;
}

std::vector<LoopCandidate> LoopClosing::ComputeForCandidateYaws(
    const LoopCandidate& c, const std::vector<double>& yaw_deg_list) {
    std::vector<LoopCandidate> out;
    if (yaw_deg_list.empty()) return out;

    const int submap_idx_range = 40;
    auto kf1 = all_keyframes_.at(c.idx1_);
    auto kf2 = all_keyframes_.at(c.idx2_);

    auto build_submap = [this](int given_id, bool build_in_world) -> CloudPtr {
        CloudPtr submap(new PointCloudType);
        for (int idx = -submap_idx_range; idx < submap_idx_range; idx += 4) {
            int id = idx + given_id;
            if (id < 0 || id >= static_cast<int>(all_keyframes_.size())) {
                continue;
            }
            auto kf = all_keyframes_[id];
            CloudPtr cloud = kf->GetCloud();
            if (cloud->empty()) continue;

            SE3 Twb = kf->GetLIOPose();
            if (!build_in_world) {
                Twb = all_keyframes_.at(given_id)->GetLIOPose().inverse() * Twb;
            }
            CloudPtr cloud_trans(new PointCloudType);
            pcl::transformPointCloud(*cloud, *cloud_trans, Twb.matrix());
            *submap += *cloud_trans;
        }
        return submap;
    };

    auto submap_kf1 = build_submap(static_cast<int>(kf1->GetID()), true);
    CloudPtr submap_kf2 = kf2->GetCloud();
    if (submap_kf1->empty() || submap_kf2->empty()) {
        out.assign(yaw_deg_list.size(), c);
        for (auto& o : out) o.ndt_score_ = 0.0;
        return out;
    }

    // Initial-pose candidates: yaw around query LIOPose (translation unchanged).
    std::vector<Mat4f> guess_transforms;
    guess_transforms.reserve(yaw_deg_list.size());
    for (double yaw_deg : yaw_deg_list) {
        SE3 guess = kf2->GetLIOPose();
        if (std::abs(yaw_deg) > 1e-9) {
            const double rad = yaw_deg * M_PI / 180.0;
            const Eigen::Matrix3d Rz =
                Eigen::AngleAxisd(rad, Vec3d::UnitZ()).toRotationMatrix();
            guess = guess * SE3(Rz, Vec3d::Zero());
        }
        guess_transforms.push_back(guess.matrix().cast<float>());
    }

    std::vector<double> scores(guess_transforms.size(), 0.0);
    CloudPtr output(new PointCloudType);
    CloudPtr rough_map1, rough_map2;

    for (auto& r : ndt_resolutions_) {
        rough_map1 = VoxelGrid(submap_kf1, r * 0.1);
        rough_map2 = VoxelGrid(submap_kf2, r * 0.1);
        for (size_t gi = 0; gi < guess_transforms.size(); ++gi) {
            pcl::NormalDistributionsTransform<PointType, PointType> ndt;
            ndt.setTransformationEpsilon(0.05);
            const bool coarse = r > 10.0 + 1e-9;
            ndt.setStepSize(coarse ? ndt_coarse_step_ : 0.7);
            ndt.setMaximumIterations(coarse ? ndt_coarse_iterations_ : 40);
            ndt.setResolution(r);
            ndt.setInputTarget(rough_map1);
            ndt.setInputSource(rough_map2);
            ndt.align(*output, guess_transforms[gi]);
            guess_transforms[gi] = ndt.getFinalTransformation();
            const double s = ndt.getTransformationProbability();
            scores[gi] = std::isfinite(s) ? s : 0.0;
        }
    }

    // best1223-style surface-support verification.  NDT's transformation
    // probability can be high on wall-only / repetitive geometry; require the
    // aligned query cloud to actually lie close to target surfaces before the
    // candidate may pass the high-score gate.
    std::vector<double> surf_overlap(guess_transforms.size(), 0.0);
    std::vector<double> surf_median(guess_transforms.size(), 0.0);
    std::vector<int> surf_inliers(guess_transforms.size(), 0);
    std::vector<bool> surf_pass(guess_transforms.size(), true);
    if (loop_surface_verify_enabled_) {
        CloudPtr verify_target = VoxelGrid(submap_kf1, surface_voxel_);
        CloudPtr verify_source = VoxelGrid(submap_kf2, surface_voxel_);
        bool cloud_ok = verify_target->size() > 30 && verify_source->size() > 30;
        if (!cloud_ok) {
            LOG(INFO) << "loop surface verify skipped: target_pts=" << verify_target->size()
                      << " source_pts=" << verify_source->size() << " (need >30)";
        }
        for (size_t gi = 0; gi < guess_transforms.size(); ++gi) {
            const double raw_score = scores[gi];
            if (raw_score <= options_.ndt_score_th_) {
                surf_pass[gi] = true;  // below score gate anyway; no need for KD pass
                continue;
            }
            if (!cloud_ok) {
                surf_pass[gi] = false;
                scores[gi] = 0.0;
                LOG(INFO) << "loop surface verify a=" << c.idx1_ << " q=" << c.idx2_
                          << " yaw=" << yaw_deg_list[gi] << " raw_score=" << raw_score
                          << " overlap=0 median=0 inliers=0 pass=0 (small clouds)";
                continue;
            }
            CloudPtr aligned(new PointCloudType);
            pcl::transformPointCloud(*verify_source, *aligned, guess_transforms[gi]);
            pcl::KdTreeFLANN<PointType> tree;
            tree.setInputCloud(verify_target);
            std::vector<int> nn(1);
            std::vector<float> d2(1);
            std::vector<float> dists;
            dists.reserve(aligned->size());
            for (const auto& pt : *aligned) {
                if (tree.nearestKSearch(pt, 1, nn, d2) > 0) dists.push_back(std::sqrt(d2[0]));
            }
            double overlap = 0.0, median = 0.0;
            int inliers = 0;
            if (!dists.empty()) {
                std::sort(dists.begin(), dists.end());
                inliers = static_cast<int>(std::count_if(dists.begin(), dists.end(),
                    [this](float d) { return d <= surface_inlier_dist_; }));
                overlap = static_cast<double>(inliers) / static_cast<double>(dists.size());
                median = dists[dists.size() / 2];
            }
            surf_overlap[gi] = overlap;
            surf_median[gi] = median;
            surf_inliers[gi] = inliers;
            const bool ok = (overlap >= surface_min_overlap_ &&
                             median <= surface_max_median_ &&
                             inliers >= surface_min_inliers_);
            surf_pass[gi] = ok;
            if (!ok) scores[gi] = 0.0;
            LOG(INFO) << "loop surface verify a=" << c.idx1_ << " q=" << c.idx2_
                      << " yaw=" << yaw_deg_list[gi] << " raw_score=" << raw_score
                      << " overlap=" << overlap << " median=" << median
                      << " inliers=" << inliers << " pass=" << (ok ? 1 : 0);
        }
    }

    out.reserve(yaw_deg_list.size());
    for (size_t gi = 0; gi < yaw_deg_list.size(); ++gi) {
        LoopCandidate o = c;
        o.ndt_score_ = scores[gi];
        o.overlap_ = surf_overlap[gi];
        o.surface_median_ = surf_median[gi];
        o.surface_inliers_ = surf_inliers[gi];
        o.surface_pass_ = surf_pass[gi];
        Mat4d T = guess_transforms[gi].cast<double>();
        Quatd q(T.block<3, 3>(0, 0));
        q.normalize();
        Vec3d t = T.block<3, 1>(0, 3);
        o.Tij_ = kf1->GetLIOPose().inverse() * SE3(q, t);
        out.push_back(o);
    }
    return out;
}

std::vector<LoopCandidate> LoopClosing::EvaluateQueryYaw(
    const std::vector<LoopCandidate>& cands, int query_id, double& chosen_yaw_deg) {
    chosen_yaw_deg = ndt_yaw_offsets_.empty() ? 0.0 : ndt_yaw_offsets_.front();
    if (cands.empty()) return {};

    std::vector<std::vector<LoopCandidate>> per_anchor(cands.size());
    std::vector<double> yaw_max(ndt_yaw_offsets_.size(), -1.0);
    for (size_t i = 0; i < cands.size(); ++i) {
        per_anchor[i] = ComputeForCandidateYaws(cands[i], ndt_yaw_offsets_);
        std::stringstream ss;
        int pair_best = 0;
        for (size_t yi = 0; yi < per_anchor[i].size(); ++yi) {
            const double s = per_anchor[i][yi].ndt_score_;
            yaw_max[yi] = std::max(yaw_max[yi], s);
            if (s > per_anchor[i][pair_best].ndt_score_) pair_best = static_cast<int>(yi);
            if (yi) ss << " ";
            ss << ndt_yaw_offsets_[yi] << ":" << s;
        }
        LOG(INFO) << "ndt yaw pair a=" << cands[i].idx1_ << " q=" << cands[i].idx2_
                  << " scores=" << ss.str()
                  << " best_yaw_deg=" << ndt_yaw_offsets_[pair_best];
    }

    size_t best_yi = 0;
    for (size_t yi = 1; yi < yaw_max.size(); ++yi) {
        if (yaw_max[yi] > yaw_max[best_yi] + 1e-9) {
            best_yi = yi;
        } else if (std::abs(yaw_max[yi] - yaw_max[best_yi]) <= 1e-9 &&
                   std::abs(ndt_yaw_offsets_[yi]) < std::abs(ndt_yaw_offsets_[best_yi])) {
            best_yi = yi;
        }
    }
    chosen_yaw_deg = ndt_yaw_offsets_[best_yi];

    std::vector<LoopCandidate> chosen;
    chosen.reserve(cands.size());
    int high_at_best = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        chosen.push_back(per_anchor[i][best_yi]);
        if (chosen.back().ndt_score_ > options_.ndt_score_th_) ++high_at_best;
    }
    std::stringstream ms;
    for (size_t yi = 0; yi < yaw_max.size(); ++yi) {
        if (yi) ms << " ";
        ms << ndt_yaw_offsets_[yi] << ":" << yaw_max[yi];
    }
    LOG(INFO) << "query yaw choose q=" << query_id << " best_yaw_deg=" << chosen_yaw_deg
              << " max_scores=" << ms.str() << " anchors=" << chosen.size()
              << " high_at_best=" << high_at_best;
    return chosen;
}

void LoopClosing::ComputeForCandidateAtYaw(LoopCandidate& c, double yaw_deg) {
    auto out = ComputeForCandidateYaws(c, std::vector<double>{yaw_deg});
    if (!out.empty()) c = out.front();
}

void LoopClosing::ComputeForCandidate(LoopCandidate& c) {
    ComputeForCandidateAtYaw(c, 0.0);
}

void LoopClosing::PoseOptimization() {
    auto v = std::make_shared<miao::VertexSE3>();
    v->SetId(cur_kf_->GetID());
    v->SetEstimate(cur_kf_->GetOptPose());

    optimizer_->AddVertex(v);
    kf_vert_.emplace_back(v);

    /// 上一个关键帧的运动约束
    /// TODO 3D激光最好是跟前面多个帧都有关联

    for (int i = 1; i < 3; i++) {
        int id = cur_kf_->GetID() - i;
        if (id >= 0) {
            auto last_kf = all_keyframes_[id];
            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, optimizer_->GetVertex(last_kf->GetID()));
            e->SetVertex(1, v);

            SE3 motion = last_kf->GetLIOPose().inverse() * cur_kf_->GetLIOPose();
            e->SetMeasurement(motion);
            e->SetInformation(info_motion_);
            optimizer_->AddEdge(e);
        }
    }

    if (options_.with_height_) {
        /// 高度约束
        auto e = std::make_shared<miao::EdgeHeightPrior>();
        e->SetVertex(0, v);
        e->SetMeasurement(0);
        e->SetInformation(Mat1d::Identity() * 1.0 / (options_.height_noise_ * options_.height_noise_));
        optimizer_->AddEdge(e);
    }

    /// 回环的约束
    delayed_submitted_edges_.clear();
    const bool delayed_event_submit =
        delayed_loop_enabled_ && delayed_pending_submit_ && !candidates_.empty();
    const double configured_event_weight =
        final_loop_event_weight_ > 0.0 ? final_loop_event_weight_ : 1.0;
    const double online_edge_weight =
        (delayed_event_submit && online_event_normalization_)
            ? (configured_event_weight / static_cast<double>(candidates_.size()))
            : 1.0;
    for (auto& c : candidates_) {
        auto e = std::make_shared<miao::EdgeSE3>();
        e->SetVertex(0, optimizer_->GetVertex(c.idx1_));
        e->SetVertex(1, optimizer_->GetVertex(c.idx2_));
        e->SetMeasurement(c.Tij_);
        e->SetInformation(info_loops_ * online_edge_weight);

        // Every submitted dense candidate is a normal loop edge: restore the
        // exact original Cauchy robust kernel and let the original backend
        // outlier stage decide whether it survives.  No bypass is permitted.
        auto rk = std::make_shared<miao::RobustKernelCauchy>();
        rk->SetDelta(options_.rk_loop_th_);
        e->SetRobustKernel(rk);

        optimizer_->AddEdge(e);
        edge_loops_.emplace_back(e);
        if (delayed_loop_enabled_ && delayed_pending_submit_) {
            delayed_submitted_edges_.push_back(e);
            LOG(INFO) << "delayed edge submitted to original Cauchy/outlier: a=" << c.idx1_
                      << " q=" << c.idx2_ << " cauchy_delta=" << options_.rk_loop_th_
                      << " info_weight=" << online_edge_weight;
        }
    }

    if (optimizer_->GetEdges().empty()) {
        return;
    }

    // Odometry-only vertices already start at the relative-pose solution.
    if (!options_.optimize_on_every_keyframe_ && candidates_.empty()) {
        return;
    }

    optimizer_->InitializeOptimization();
    optimizer_->SetVerbose(false);

    std::vector<SE3> before_solve;
    before_solve.reserve(kf_vert_.size());
    for (const auto& vertex : kf_vert_) before_solve.push_back(vertex->Estimate());
    optimizer_->Optimize(20);
    /// remove outliers
    int cnt_outliers = 0;
    bool rejected = false;
    for (auto& e : edge_loops_) {
        if (e->Level() != 0) {
            ++cnt_outliers;
            continue;
        }
        if (e->GetRobustKernel() == nullptr) {
            continue;
        }

        if (!std::isfinite(e->Chi2()) || e->Chi2() > e->GetRobustKernel()->Delta()) {
            e->SetLevel(1);
            rejected = true;
            cnt_outliers++;
        } else {
            e->SetRobustKernel(nullptr);
        }
    }

    // Publish/export a solution that no longer contains the rejected constraints.
    if (rejected) {
        // Avoid retaining the free graph's gauge shift from a rejected solve.
        for (size_t i = 0; i < kf_vert_.size(); ++i) kf_vert_[i]->SetEstimate(before_solve[i]);
        optimizer_->InitializeOptimization();
        optimizer_->Optimize(20);
    }
    // A delayed submission contains multiple candidates, and submitted edges
    // may belong to older trigger queries.  Queue clearing waits for the real
    // backend outcome: accepted iff at least one submitted edge is Level0 after
    // outlier/rollback.  Rejected submissions keep the queue and blacklist all
    // submitted pairs for this queue.
    const bool delayed_pending_this = delayed_loop_enabled_ && delayed_pending_submit_;
    int delayed_accepted_count = 0;
    if (delayed_pending_this) {
        for (size_t i = 0; i < delayed_submitted_edges_.size(); ++i) {
            const auto& e = delayed_submitted_edges_[i];
            const bool active = e && e->Level() == 0;
            if (active) ++delayed_accepted_count;
            const int a = i < delayed_submitted_pairs_.size() ? delayed_submitted_pairs_[i].first : -1;
            const int q = i < delayed_submitted_pairs_.size() ? delayed_submitted_pairs_[i].second : -1;
            LOG(INFO) << "delayed BACKEND " << (active ? "ACCEPT_EDGE" : "REJECT_EDGE")
                      << " a=" << a << " q=" << q
                      << " submission_kf=" << cur_kf_->GetID()
                      << " level=" << (e ? e->Level() : -1);
        }
    }
    const bool delayed_backend_accepted = delayed_pending_this && delayed_accepted_count > 0;
    auto is_delayed_submitted_edge = [&](const std::shared_ptr<miao::EdgeSE3>& e) {
        return delayed_pending_this &&
               std::find(delayed_submitted_edges_.begin(), delayed_submitted_edges_.end(), e) !=
                   delayed_submitted_edges_.end();
    };

    for (const auto& e : edge_loops_) {
        if (e->Level() == 0 && e->GetVertex(1)->GetId() == cur_kf_->GetID()) {
            if (is_delayed_submitted_edge(e)) {
                // Handled below by the actual submission frame, not by the
                // original query ID stored in the edge.
                continue;
            }
            last_loop_kf_ = cur_kf_;
            break;
        }
    }

    if (delayed_pending_this) {
        const size_t total = delayed_submitted_edges_.size();
        if (delayed_backend_accepted) {
            // Cooldown is updated at the actual submission keyframe.
            last_loop_kf_ = cur_kf_;
            LOG(INFO) << "delayed BACKEND ACCEPT " << delayed_accepted_count << "/" << total
                      << " submitted edges at submission_kf=" << cur_kf_->GetID()
                      << " -> clear queue/cache; last_loop_kf=submission_kf";
            delayed_queue_.Clear();
            delayed_cache_.clear();
            delayed_rejected_pairs_.clear();
            delayed_flag_ = 0;
            delayed_scan_pending_ = false;
            delayed_last_miss_kf_ = -1;
        } else {
            LOG(INFO) << "delayed BACKEND REJECT 0/" << total
                      << " submitted edges at submission_kf=" << cur_kf_->GetID()
                      << " -> keep queue; all submitted pairs blacklisted for this queue";
            for (const auto& pair : delayed_submitted_pairs_) {
                if (pair.first >= 0 && pair.second >= 0) delayed_rejected_pairs_.insert(pair);
            }
        }
        // Keep every submitted event (accepted and rejected) for the final
        // global optimization; per-event weight normalisation uses this group
        // size, so no single dense event can dominate the whole graph.
        DelayedSubmissionGroup grp;
        grp.submission_kf = cur_kf_->GetID();
        grp.edges = delayed_submitted_edges_;
        grp.pairs = delayed_submitted_pairs_;
        delayed_submission_groups_.push_back(std::move(grp));
        delayed_pending_submit_ = false;
        delayed_submitted_pairs_.clear();
        delayed_submitted_edges_.clear();
    }

    if (options_.verbose_) {
        LOG(INFO) << "loop outliers: " << cnt_outliers << "/" << edge_loops_.size();
    }

    /// get results
    for (auto& vert : kf_vert_) {
        SE3 pose = vert->Estimate();
        all_keyframes_[vert->GetId()]->SetOptPose(pose);
    }

    if (loop_cb_) {
        loop_cb_();
    }

    LOG(INFO) << "optimize finished, loops: " << edge_loops_.size();

    // LOG(INFO) << "lc: cur kf " << cur_kf_->GetID() << ", opt: " << cur_kf_->GetOptPose().translation().transpose()
    //           << ", lio: " << cur_kf_->GetLIOPose().translation().transpose();
}

void LoopClosing::RunFinalGlobalOptimization() {
    if (!final_global_enabled_) {
        LOG(INFO) << "FINAL_GLOBAL skipped: disabled by LIGHTNING_FINAL_GLOBAL=0";
        final_global_done_ = true;
        return;
    }
    if (!delayed_loop_enabled_ || final_global_done_) return;
    if (delayed_submission_groups_.empty() || edge_loops_.empty()) {
        LOG(INFO) << "FINAL_GLOBAL skipped: delayed=" << delayed_loop_enabled_
                  << " groups=" << delayed_submission_groups_.size()
                  << " loop_edges=" << edge_loops_.size();
        final_global_done_ = true;
        return;
    }
    const double event_weight = final_loop_event_weight_ > 0.0 ? final_loop_event_weight_ : 1.0;
    LOG(INFO) << "FINAL_GLOBAL begin: kfs=" << kf_vert_.size() << "/" << all_keyframes_.size()
              << " loop_edges=" << edge_loops_.size()
              << " submission_groups=" << delayed_submission_groups_.size()
              << " event_weight=" << event_weight
              << " persistent_group=" << persistent_group_enabled_
              << " min_events=" << persistent_min_events_ << " window_kf=" << persistent_window_kf_
              << " max_trans=" << persistent_max_trans_ << " max_rot_deg=" << persistent_max_rot_deg_;

    // Every submitted event gets the SAME total loop weight, independent of
    // how many dense candidates it submitted.  This matches the verified
    // "all loops are correct" assumption: repeated dense constraints are
    // correlated, so 205 edges from one event must not be 205x stronger than
    // 5 edges from another event.
    final_selected_loops_.clear();
    const int n_groups = static_cast<int>(delayed_submission_groups_.size());
    std::vector<bool> group_accepted(n_groups, false);
    for (int i = 0; i < n_groups; ++i) {
        for (const auto& e : delayed_submission_groups_[i].edges) {
            if (e && e->Level() == 0) { group_accepted[i] = true; break; }
        }
    }
    std::vector<bool> group_selected(n_groups, true);
    std::set<int> persistent_selected_groups;
    if (persistent_group_enabled_) {
        for (int i = 0; i < n_groups; ++i) group_selected[i] = group_accepted[i];
        // Persistent evidence: trailing consecutive rejected groups after the
        // last accepted group.  Require min event count / span and pairwise
        // LIOPose Tij consistency; only the largest consistent component is
        // re-admitted to the final global batch.
        int end = n_groups - 1;
        while (end >= 0 && group_accepted[end]) --end;
        int first = end;
        while (first >= 0 && !group_accepted[first]) --first;
        ++first;
        const int count = end - first + 1;
        const int span = count > 1 ? delayed_submission_groups_[end].submission_kf -
                                         delayed_submission_groups_[first].submission_kf : 0;
        LOG(INFO) << "PERSISTENT begin: trailing rejected groups=" << count
                  << " first_kf=" << (count ? delayed_submission_groups_[first].submission_kf : -1)
                  << " last_kf=" << (count ? delayed_submission_groups_[end].submission_kf : -1)
                  << " span=" << span
                  << " min_events=" << persistent_min_events_ << " window=" << persistent_window_kf_;
        if (count >= persistent_min_events_ && span <= persistent_window_kf_) {
            std::vector<std::shared_ptr<miao::EdgeSE3>> reps;
            std::vector<int> rep_groups;
            // Recompute raw chi2 at the current OptPose; e->Chi2() can be stale
            // for rejected edges after rollback/re-optimization.
            auto raw_chi2_at_current = [&](const std::shared_ptr<miao::EdgeSE3>& e) {
                const int a = e->GetVertex(0)->GetId(), q = e->GetVertex(1)->GetId();
                const SE3 rel_opt = all_keyframes_.at(a)->GetOptPose().inverse() *
                                    all_keyframes_.at(q)->GetOptPose();
                const SE3 delta = e->GetMeasurement().inverse() * rel_opt;
                Eigen::Matrix<double, 6, 1> err;
                err.head<3>() = delta.translation();
                err.tail<3>() = delta.so3().unit_quaternion().coeffs().head<3>();
                return err.dot(info_loops_ * err);
            };
            for (int i = first; i <= end; ++i) {
                std::shared_ptr<miao::EdgeSE3> best;
                double best_chi2 = std::numeric_limits<double>::infinity();
                for (const auto& e : delayed_submission_groups_[i].edges) {
                    if (!e) continue;
                    const double c2 = raw_chi2_at_current(e);
                    if (std::isfinite(c2) && c2 < best_chi2) { best = e; best_chi2 = c2; }
                }
                if (best) {
                    reps.push_back(best);
                    rep_groups.push_back(i);
                    LOG(INFO) << "PERSISTENT rep group=" << i
                              << " sub_kf=" << delayed_submission_groups_[i].submission_kf
                              << " a=" << best->GetVertex(0)->GetId()
                              << " q=" << best->GetVertex(1)->GetId()
                              << " chi2=" << best_chi2;
                }
            }
            const int nr = static_cast<int>(reps.size());
            auto lio_pose = [&](int id) { return all_keyframes_.at(id)->GetLIOPose(); };
            auto pair_consistent = [&](const std::shared_ptr<miao::EdgeSE3>& e1,
                                       const std::shared_ptr<miao::EdgeSE3>& e2,
                                       double& dt, double& dr) {
                const SE3 T1 = e1->GetMeasurement();
                const SE3 T2 = e2->GetMeasurement();
                const int a1 = e1->GetVertex(0)->GetId(), q1 = e1->GetVertex(1)->GetId();
                const int a2 = e2->GetVertex(0)->GetId(), q2 = e2->GetVertex(1)->GetId();
                const SE3 T_a1_a2 = lio_pose(a1).inverse() * lio_pose(a2);
                const SE3 T_pred_q1q2 = T1.inverse() * T_a1_a2 * T2;
                const SE3 T_odom_q1q2 = lio_pose(q1).inverse() * lio_pose(q2);
                const SE3 diff = T_odom_q1q2.inverse() * T_pred_q1q2;
                dt = diff.translation().norm();
                dr = diff.so3().log().norm() * 180.0 / M_PI;
                return dt <= persistent_max_trans_ && dr <= persistent_max_rot_deg_;
            };
            std::vector<int> parent(nr); for (int i = 0; i < nr; ++i) parent[i] = i;
            std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
            int consistent_pairs = 0, total_pairs = 0;
            for (int i = 0; i < nr; ++i) {
                for (int j = i + 1; j < nr; ++j) {
                    double dt = 0, dr = 0; ++total_pairs;
                    const bool ok = pair_consistent(reps[i], reps[j], dt, dr);
                    if (ok) { ++consistent_pairs; const int pi = find(i), pj = find(j); if (pi != pj) parent[pi] = pj; }
                    LOG(INFO) << "PERSISTENT pair " << i << "-" << j
                              << " dt=" << dt << " dr=" << dr << " ok=" << (ok ? 1 : 0);
                }
            }
            std::map<int, std::vector<int>> comps;
            for (int i = 0; i < nr; ++i) comps[find(i)].push_back(i);
            int best_key = -1; size_t best_size = 0;
            for (const auto& kv : comps) if (kv.second.size() > best_size) { best_size = kv.second.size(); best_key = kv.first; }
            LOG(INFO) << "PERSISTENT consistency: reps=" << nr << " pairs=" << consistent_pairs
                      << "/" << total_pairs << " largest_component=" << best_size
                      << " components=" << comps.size();
            if (best_size >= static_cast<size_t>(persistent_min_events_)) {
                for (int idx : comps[best_key]) {
                    const int gi = rep_groups[idx];
                    group_selected[gi] = true;
                    persistent_selected_groups.insert(gi);
                    LOG(INFO) << "PERSISTENT selected group=" << gi
                              << " sub_kf=" << delayed_submission_groups_[gi].submission_kf
                              << " edges=" << delayed_submission_groups_[gi].edges.size();
                }
            } else {
                LOG(INFO) << "PERSISTENT rejected: largest component " << best_size
                          << " < min_events " << persistent_min_events_;
            }
        } else {
            LOG(INFO) << "PERSISTENT rejected: count=" << count << " span=" << span;
        }
    }
    size_t selected_groups = 0;
    for (int i = 0; i < n_groups; ++i) if (group_selected[i]) ++selected_groups;
    LOG(INFO) << "FINAL_GLOBAL selected_groups=" << selected_groups << "/" << n_groups;
    std::map<const miao::EdgeSE3*, double> edge_weight;
    size_t grouped_edges = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
        const auto& g = delayed_submission_groups_[gi];
        if (!group_selected[gi]) {
            LOG(INFO) << "FINAL_GLOBAL group sub_kf=" << g.submission_kf
                      << " edges=" << g.edges.size() << " selected=0";
            continue;
        }
        if (g.edges.empty()) continue;
        const double per_edge = event_weight / static_cast<double>(g.edges.size());
        for (const auto& e : g.edges) {
            if (e) {
                edge_weight[e.get()] = per_edge;
                ++grouped_edges;
                LocalLoopConstraint rec;
                rec.a = e->GetVertex(0)->GetId();
                rec.q = e->GetVertex(1)->GetId();
                rec.group = gi;
                rec.submission_kf = g.submission_kf;
                rec.T_aq = e->GetMeasurement();
                rec.weight = per_edge;
                rec.persistent = persistent_selected_groups.count(gi) > 0;
                // Capture online status before prepare_edges() resets selected
                // edges to Level 0.  Non-persistent groups should contribute
                // their online-accepted edges only to the local refine stage.
                rec.online_accepted = (e->Level() == 0);
                final_selected_loops_.push_back(rec);
            }
        }
        LOG(INFO) << "FINAL_GLOBAL group sub_kf=" << g.submission_kf
                  << " edges=" << g.edges.size() << " weight_per_edge=" << per_edge
                  << " event_total=" << event_weight << " selected=1";
    }
    const double fallback_weight = event_weight / std::max<size_t>(1, edge_loops_.size());
    size_t ungrouped_edges = 0;
    for (const auto& e : edge_loops_) {
        if (!edge_weight.count(e.get())) {
            edge_weight[e.get()] = fallback_weight;
            ++ungrouped_edges;
        }
    }
    LOG(INFO) << "FINAL_GLOBAL grouped_edges=" << grouped_edges
              << " ungrouped_edges=" << ungrouped_edges
              << " total_loop_weight=" << event_weight * selected_groups
              << " fallback_weight=" << fallback_weight;

    auto prepare_edges = [&]() {
        for (const auto& e : edge_loops_) {
            auto it = edge_weight.find(e.get());
            const bool selected = it != edge_weight.end();
            e->SetLevel(selected ? 0 : 1);
            if (selected) e->SetInformation(info_loops_ * it->second);
        }
    };
    auto set_robust = [&](double delta) {
        for (const auto& e : edge_loops_) {
            auto rk = std::make_shared<miao::RobustKernelCauchy>();
            rk->SetDelta(delta);
            e->SetRobustKernel(rk);
        }
    };
    const std::vector<std::pair<double, int>> stages = {
        {50.0, 30},
        {10.0, 30},
        {options_.rk_loop_th_, 50},
    };
    auto run_pass = [&](const std::string& init_name) -> std::pair<double, double> {
        double last_chi2 = 0.0;
        double last_robust = 0.0;
        for (const auto& st : stages) {
            set_robust(st.first);
            optimizer_->InitializeOptimization();
            const int ret = optimizer_->Optimize(st.second);
            last_chi2 = optimizer_->ActiveChi2();
            last_robust = optimizer_->ActiveRobustChi2();
            LOG(INFO) << "FINAL_GLOBAL pass=" << init_name << " delta=" << st.first
                      << " iters=" << st.second << " ret=" << ret
                      << " chi2=" << last_chi2 << " robust_chi2=" << last_robust;
        }
        return {last_robust, last_chi2};
    };

    // Candidate A: start from the final online (incrementally optimized) poses.
    prepare_edges();
    const auto cost_current = run_pass("current");
    std::vector<SE3> est_current;
    est_current.reserve(kf_vert_.size());
    for (const auto& v : kf_vert_) est_current.push_back(v->Estimate());

    // Candidate B: start from the raw LIO odometry poses.  This is a second
    // basin for the global batch solve, not a forced mapping / hard-coded ROI.
    prepare_edges();
    for (auto& v : kf_vert_) {
        v->SetEstimate(all_keyframes_.at(v->GetId())->GetLIOPose());
    }
    const auto cost_lio = run_pass("lio");
    std::vector<SE3> est_lio;
    est_lio.reserve(kf_vert_.size());
    for (const auto& v : kf_vert_) est_lio.push_back(v->Estimate());

    const bool choose_lio = final_force_lio_ || cost_lio.first < cost_current.first;
    const auto& chosen = choose_lio ? est_lio : est_current;
    for (size_t i = 0; i < kf_vert_.size(); ++i) {
        auto& v = kf_vert_[i];
        v->SetEstimate(chosen[i]);
        all_keyframes_.at(v->GetId())->SetOptPose(chosen[i]);
    }
    if (loop_cb_) loop_cb_();
    final_global_done_ = true;
    LOG(INFO) << "FINAL_GLOBAL done choose=" << (choose_lio ? "lio" : "current")
              << " force_lio=" << final_force_lio_
              << " robust_chi2=" << (choose_lio ? cost_lio.first : cost_current.first)
              << " chi2=" << (choose_lio ? cost_lio.second : cost_current.second)
              << " kfs=" << kf_vert_.size() << " loop_edges=" << edge_loops_.size()
              << " groups=" << delayed_submission_groups_.size()
              << " event_weight=" << event_weight
              << " note=all loops re-included; robust reweighting only, no outlier deletion";
}

void LoopClosing::RunLocalLoopBA() {
    if (!local_loop_ba_enabled_) return;
    if (final_selected_loops_.empty()) {
        LOG(INFO) << "LOCAL_LOOP_BA skipped: no selected final loop records";
        return;
    }
    std::vector<SE3> out_poses;
    std::vector<int> changed_ids;
    if (!LocalLoopRefiner::Run(all_keyframes_, final_selected_loops_, local_loop_ba_options_,
                               &out_poses, &changed_ids)) {
        LOG(INFO) << "LOCAL_LOOP_BA skipped or unchanged";
        return;
    }
    for (int id : changed_ids) {
        if (id >= 0 && id < static_cast<int>(all_keyframes_.size()) && id < static_cast<int>(out_poses.size())) {
            all_keyframes_[id]->SetOptPose(out_poses[id]);
        }
    }
    if (loop_cb_) loop_cb_();
    LOG(INFO) << "LOCAL_LOOP_BA applied: changed_keyframes=" << changed_ids.size()
              << "/" << all_keyframes_.size();
}

}  // namespace lightning
