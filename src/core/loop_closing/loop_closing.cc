//
// Created by xiang on 25-4-21.
//

#include "core/loop_closing/loop_closing.h"
#include "core/loop_closing/revisit_surface_refine.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/pointcloud_utils.h"

#include <pcl/common/transforms.h>
#include <pcl/registration/ndt.h>

#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/robust_kernel/huber.h"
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
    // Deterministic accumulation order for the online graph; pose estimates
    // should not depend on the worker scheduling of the graph solve.
    config.parallel_ = false;
    optimizer_ = miao::SetupOptimizer<6, 3>(config);

    // Anisotropic 6-DoF information: gravity/IMU makes roll/pitch and Z more
    // trustworthy than yaw/XY, and loop rotation is not isotropic either.
    constexpr double kDeg = M_PI / 180.0;
    info_motion_.setZero();
    info_motion_(0, 0) = info_motion_(1, 1) = 1.0 / (0.08 * 0.08);
    info_motion_(2, 2) = 1.0 / (0.15 * 0.15);
    info_motion_(3, 3) = info_motion_(4, 4) = 1.0 / std::pow(0.20 * kDeg, 2);
    info_motion_(5, 5) = 1.0 / std::pow(0.75 * kDeg, 2);
    info_loops_.setZero();
    info_loops_(0, 0) = info_loops_(1, 1) = info_loops_(2, 2) = 1.0 / (0.15 * 0.15);
    info_loops_(3, 3) = info_loops_(4, 4) = 1.0 / std::pow(0.80 * kDeg, 2);
    info_loops_(5, 5) = 1.0 / std::pow(1.50 * kDeg, 2);

    if (!yaml_path.empty()) {
        YAML_IO yaml(yaml_path);

        options_.loop_kf_gap_ = yaml.GetValue<int>("loop_closing", "loop_kf_gap");
        options_.loop_retry_kf_gap_ =
            YAML::LoadFile(yaml_path)["loop_closing"]["loop_retry_kf_gap"].as<int>(5);
        if (options_.loop_retry_kf_gap_ < 1) throw std::invalid_argument("loop_retry_kf_gap must be positive");
        options_.min_id_interval_ = yaml.GetValue<int>("loop_closing", "min_id_interval");
        options_.closest_id_th_ = yaml.GetValue<int>("loop_closing", "closest_id_th");
        options_.max_range_ = yaml.GetValue<double>("loop_closing", "max_range");
        options_.ndt_score_th_ = yaml.GetValue<double>("loop_closing", "ndt_score_th");
        options_.with_height_ = yaml.GetValue<bool>("loop_closing", "with_height");
        options_.optimize_on_every_keyframe_ =
            YAML::LoadFile(yaml_path)["loop_closing"]["optimize_on_every_keyframe"].as<bool>(true);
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

    auto& kfs_mapping = all_keyframes_;
    Keyframe::Ptr check_first = nullptr;

    if (last_loop_kf_ && (cur_kf_->GetID() - last_loop_kf_->GetID()) <= options_.loop_kf_gap_) {
        LOG(INFO) << "skip because last loop kf: " << last_loop_kf_->GetID();
        return;
    }
    if (last_attempt_kf_ && cur_kf_->GetID() - last_attempt_kf_->GetID() < options_.loop_retry_kf_gap_) {
        return;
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
            // Candidate initial guess comes from the current optimized graph,
            // not from the drifted raw odometry frame. Legacy ablation flag
            // keeps the old frame for diagnostics only.
            if (std::getenv("LIGHTNING_LEGACY_LOOP_FRAME")) {
                c.Tij_ = kf->GetLIOPose().inverse() * cur_kf_->GetLIOPose();
            } else {
                c.Tij_ = kf->GetOptPose().inverse() * cur_kf_->GetOptPose();
            }

            candidates_.emplace_back(c);
            check_first = kf;
        }
    }

    if (!candidates_.empty()) {
        last_attempt_kf_ = cur_kf_;
    }

    if (options_.verbose_ && !candidates_.empty()) {
        LOG(INFO) << "lc candi: " << candidates_.size();
    }
}

void LoopClosing::ComputeLoopCandidates() {
    if (candidates_.empty()) {
        return;
    }

    // 执行计算
    std::for_each(candidates_.begin(), candidates_.end(), [this](LoopCandidate& c) { ComputeForCandidate(c); });
    // 保存成功的候选
    std::vector<LoopCandidate> succ_candidates;
    for (const auto& lc : candidates_) {
        LOG(INFO) << "candi " << lc.idx1_ << ", " << lc.idx2_ << " s: " << lc.ndt_score_;
        if (lc.ndt_score_ > options_.ndt_score_th_ &&
            (std::getenv("LIGHTNING_LEGACY_LOOP_FRAME") || lc.overlap_ >= 0.55)) {
            succ_candidates.emplace_back(lc);
        }
    }
    // Phase-2 consistency:
    //  - strong surface overlap still needs >=2 independent anchors;
    //  - weak (0.40..0.55) candidates enter pending and require PCM: an
    //    independent loop whose local SE(3) cycle closes to <=0.38m / 2deg.
    // This recovers real main-library revisits without accepting every
    // repetitive wall match.
    if (!std::getenv("LIGHTNING_LEGACY_LOOP_FRAME") && !std::getenv("LIGHTNING_ALLOW_SINGLE_LOOP")) {
        std::map<int, int> per_query;
        for (const auto& lc : succ_candidates) ++per_query[lc.idx2_];
        std::vector<LoopCandidate> accepted;
        std::vector<LoopCandidate> weak;
        for (const auto& lc : succ_candidates) {
            if (lc.overlap_ >= 0.55) {
                // PR6-style commit rule: a small correction relative to the
                // current graph can be accepted from a single strong anchor;
                // larger corrections still need >=2 independent anchors.
                const SE3 pred = all_keyframes_.at(lc.idx1_)->GetOptPose().inverse() *
                                 all_keyframes_.at(lc.idx2_)->GetOptPose();
                const SE3 corr = pred.inverse() * lc.Tij_;
                const bool small = corr.translation().norm() <= 1.0 &&
                                   corr.so3().log().norm() * 180.0 / M_PI <= 3.5;
                if (per_query[lc.idx2_] >= 2 || small) accepted.emplace_back(lc);
                else LOG(INFO) << "Revisit rejected: no corroborating anchor for query " << lc.idx2_;
            } else {
                weak.emplace_back(lc);
            }
        }
        auto pcm_ok = [this](const LoopCandidate& c, const LoopCandidate& p) {
            if (c.idx2_ <= p.idx2_) return false;
            const int64_t d2 = static_cast<int64_t>(c.idx2_) - static_cast<int64_t>(p.idx2_);
            const int64_t d1 = std::abs(static_cast<int64_t>(c.idx1_) - static_cast<int64_t>(p.idx1_));
            if (d2 < 3 || d2 > 45 || d1 > 45) return false;
            const SE3 T_p1_c1 = all_keyframes_.at(p.idx1_)->GetLIOPose().inverse() * all_keyframes_.at(c.idx1_)->GetLIOPose();
            const SE3 T_p2_c2 = all_keyframes_.at(p.idx2_)->GetLIOPose().inverse() * all_keyframes_.at(c.idx2_)->GetLIOPose();
            const SE3 cycle = p.Tij_.inverse() * T_p1_c1 * c.Tij_ * T_p2_c2.inverse();
            return cycle.translation().norm() <= 0.38 && cycle.so3().log().norm() * 180.0 / M_PI <= 2.0;
        };
        auto try_pcm = [&](const LoopCandidate& c, const std::vector<LoopCandidate>& pool) {
            for (const auto& p : pool) {
                if (pcm_ok(c, p)) {
                    LOG(INFO) << "PCM confirmed " << c.idx1_ << "->" << c.idx2_ << " by " << p.idx1_ << "->" << p.idx2_;
                    return true;
                }
            }
            return false;
        };
        // Strong accepted anchors are immediately available to confirm weak pending loops.
        pcm_pool_.insert(pcm_pool_.end(), accepted.begin(), accepted.end());
        if (pcm_pool_.size() > 80) pcm_pool_.erase(pcm_pool_.begin(), pcm_pool_.end() - 80);
        for (auto& c : weak) {
            if (try_pcm(c, pcm_pool_)) {
                accepted.emplace_back(c);
            } else {
                pending_loops_.emplace_back(c);
                LOG(INFO) << "PCM pending " << c.idx1_ << "->" << c.idx2_ << " overlap=" << c.overlap_;
            }
        }
        // Retry pending loops against the newly accepted pool.
        std::vector<LoopCandidate> still_pending;
        for (const auto& c : pending_loops_) {
            if (try_pcm(c, accepted)) {
                accepted.emplace_back(c);
            } else if (static_cast<int64_t>(cur_kf_->GetID()) <= static_cast<int64_t>(c.idx2_) + 45) {
                still_pending.emplace_back(c);
            }
        }
        pending_loops_.swap(still_pending);
        pcm_pool_.insert(pcm_pool_.end(), accepted.begin(), accepted.end());
        succ_candidates.swap(accepted);
    }

    if (options_.verbose_) {
        LOG(INFO) << "success: " << succ_candidates.size() << "/" << candidates_.size();
    }

    candidates_.swap(succ_candidates);
}

void LoopClosing::ComputeForCandidate(lightning::LoopCandidate& c) {
    LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
    if (std::getenv("LIGHTNING_LEGACY_LOOP_FRAME")) {
        const int submap_idx_range = 40;
        auto kf1 = all_keyframes_.at(c.idx1_), kf2 = all_keyframes_.at(c.idx2_);
        auto build_submap = [this](int given_id, bool build_in_world) -> CloudPtr {
            CloudPtr submap(new PointCloudType);
            for (int idx = -submap_idx_range; idx < submap_idx_range; idx += 4) {
                int id = idx + given_id;
                if (id < 0 || id >= all_keyframes_.size()) continue;
                auto kf = all_keyframes_[id];
                CloudPtr cloud = kf->GetCloud();
                if (cloud->empty()) continue;
                SE3 Twb = kf->GetLIOPose();
                if (!build_in_world) Twb = all_keyframes_.at(given_id)->GetLIOPose().inverse() * Twb;
                CloudPtr cloud_trans(new PointCloudType);
                pcl::transformPointCloud(*cloud, *cloud_trans, Twb.matrix());
                *submap += *cloud_trans;
            }
            return submap;
        };
        auto submap_kf1 = build_submap(kf1->GetID(), true);
        CloudPtr submap_kf2 = kf2->GetCloud();
        if (submap_kf1->empty() || submap_kf2->empty()) {
            c.ndt_score_ = 0;
            return;
        }
        Mat4f Tw2 = kf2->GetLIOPose().matrix().cast<float>();
        CloudPtr output(new PointCloudType);
        for (auto& r : std::vector<double>{10.0, 5.0, 2.0, 1.0}) {
            pcl::NormalDistributionsTransform<PointType, PointType> ndt;
            ndt.setTransformationEpsilon(0.05);
            ndt.setStepSize(0.7);
            ndt.setMaximumIterations(40);
            ndt.setResolution(r);
            auto rough_map1 = VoxelGrid(submap_kf1, r * 0.1);
            auto rough_map2 = VoxelGrid(submap_kf2, r * 0.1);
            ndt.setInputTarget(rough_map1);
            ndt.setInputSource(rough_map2);
            ndt.align(*output, Tw2);
            Tw2 = ndt.getFinalTransformation();
            c.ndt_score_ = ndt.getTransformationProbability();
        }
        Mat4d T = Tw2.cast<double>();
        Quatd q(T.block<3, 3>(0, 0));
        q.normalize();
        c.Tij_ = kf1->GetLIOPose().inverse() * SE3(q, Vec3d(T.block<3, 1>(0, 3)));
        return;
    }
    constexpr int kHistoricalRadius = 40;
    auto kf1 = all_keyframes_.at(c.idx1_), kf2 = all_keyframes_.at(c.idx2_);
    c.ndt_score_ = 0.0;
    if (c.idx1_ == c.idx2_ || c.idx2_ - c.idx1_ < options_.closest_id_th_) return;

    // The keyframe cloud is in LiDAR axes; graph vertices are IMU/body poses.
    // Register everything in the historical anchor kf1's body frame.
    const SE3 T_w_i1 = kf1->GetOptPose();
    const SE3 T_i1_w = T_w_i1.inverse();
    const auto state2 = kf2->GetState();
    const SE3 T_i2_l2(state2.offset_R_lidar_, state2.offset_t_lidar_);
    CloudPtr target(new PointCloudType);
    for (int offset = -kHistoricalRadius; offset < kHistoricalRadius; offset += 4) {
        const int id = static_cast<int>(c.idx1_) + offset;
        if (id < 0 || id >= static_cast<int>(all_keyframes_.size())) continue;
        // Never let the target contain the query or the near-current path.
        if (id >= static_cast<int>(c.idx2_) ||
            static_cast<int>(c.idx2_) - id < options_.closest_id_th_) {
            continue;
        }
        const auto& kf = all_keyframes_[id];
        const auto cloud = kf->GetCloud();
        if (!cloud || cloud->empty()) continue;
        const auto state = kf->GetState();
        const SE3 T_i_l(state.offset_R_lidar_, state.offset_t_lidar_);
        const SE3 T_i1_l = T_i1_w * kf->GetOptPose() * T_i_l;
        CloudPtr transformed(new PointCloudType);
        pcl::transformPointCloud(*cloud, *transformed, T_i1_l.matrix());
        *target += *transformed;
    }
    const auto source = kf2->GetCloud();
    if (target->empty() || !source || source->empty()) return;

    Mat4f T_i1_l2 = (T_i1_w * kf2->GetOptPose() * T_i2_l2).matrix().cast<float>();
    const auto valid_rigid = [](const Mat4f& T) {
        if (!T.allFinite()) return false;
        const Mat3f R = T.block<3, 3>(0, 0);
        return (T.row(3) - Eigen::RowVector4f(0, 0, 0, 1)).norm() < 1e-4f &&
               (R.transpose() * R - Mat3f::Identity()).norm() < 1e-3f &&
               std::abs(R.determinant() - 1.0f) < 1e-3f;
    };
    if (!valid_rigid(T_i1_l2)) return;

    CloudPtr output(new PointCloudType);
    double score = 0.0;
    // Own coarse-to-fine schedule; each level must remain a valid rigid
    // transform and converge before the next finer level is attempted.
    for (double resolution : {10.0, 5.0, 2.0, 1.0}) {
        auto rough_target = VoxelGrid(target, resolution * 0.1);
        auto rough_source = VoxelGrid(source, resolution * 0.1);
        if (rough_target->size() < 8 || rough_source->size() < 8) return;
        pcl::NormalDistributionsTransform<PointType, PointType> ndt;
        ndt.setTransformationEpsilon(0.05);
        ndt.setStepSize(0.7);
        ndt.setMaximumIterations(40);
        ndt.setResolution(resolution);
        ndt.setInputTarget(rough_target);
        ndt.setInputSource(rough_source);
        ndt.align(*output, T_i1_l2);
        const Mat4f result = ndt.getFinalTransformation();
        score = ndt.getTransformationProbability();
        if (!ndt.hasConverged() || !valid_rigid(result) || !std::isfinite(score)) {
            LOG(INFO) << "loop registration rejected at resolution " << resolution
                      << ", converged=" << ndt.hasConverged() << ", score=" << score;
            c.ndt_score_ = 0.0;
            return;
        }
        T_i1_l2 = result;
    }

    // Ground-based loop z correction. Vertical walls nearly determine XY/yaw
    // but not z/roll-pitch; compare the lowest dense surface in each XY cell
    // between the anchor submap and the aligned query, and correct the loop
    // measurement's z before it enters the graph. XY/yaw are left untouched.
    if (target && source && target->size() > 100 && source->size() > 100) {
        CloudPtr source_i1(new PointCloudType);
        pcl::transformPointCloud(*source, *source_i1, T_i1_l2);
        const auto cellKey = [](const PointType& p) {
            return std::make_pair(static_cast<int>(std::floor(p.x / 1.0f)),
                                  static_cast<int>(std::floor(p.y / 1.0f)));
        };
        std::map<std::pair<int, int>, float> tgt_low, src_low;
        for (const auto& p : *target) {
            if (!std::isfinite(p.z) || p.z < -2.8f || p.z > -0.65f) continue;
            auto it = tgt_low.find(cellKey(p));
            if (it == tgt_low.end() || p.z < it->second) tgt_low[cellKey(p)] = p.z;
        }
        for (const auto& p : *source_i1) {
            if (!std::isfinite(p.z) || p.z < -2.8f || p.z > -0.65f) continue;
            auto it = src_low.find(cellKey(p));
            if (it == src_low.end() || p.z < it->second) src_low[cellKey(p)] = p.z;
        }
        std::vector<float> dzs;
        for (const auto& [key, zt] : tgt_low) {
            auto it = src_low.find(key);
            if (it == src_low.end()) continue;
            const float dz = zt - it->second;
            if (std::isfinite(dz) && std::abs(dz) < 1.5f) dzs.push_back(dz);
        }
        if (dzs.size() >= 30) {
            std::sort(dzs.begin(), dzs.end());
            const float dz = dzs[dzs.size() / 2];
            LOG(INFO) << "loop ground-z " << c.idx1_ << "->" << c.idx2_ << " cells=" << dzs.size()
                      << " dz=" << dz;
            if (std::abs(dz) > 0.01f) {
                T_i1_l2(2, 3) += dz;
            }
        }
    }

    const Mat4d result = T_i1_l2.cast<double>();
    Quatd q(result.block<3, 3>(0, 0));
    q.normalize();
    // NDT estimates historical-IMU <- current-LiDAR. The graph stores
    // IMU->IMU relative constraints, so remove the source LiDAR->IMU offset.
    c.Tij_ = SE3(q, Vec3d(result.block<3, 1>(0, 3))) * T_i2_l2.inverse();
    c.ndt_score_ = score;

    // Surface support of the final NDT pose. Wall-only matches can have high
    // probability but poor vertical support; reject loops lacking dense
    // nearest-surface inliers before they can enter the pose graph.
    auto verify_target = VoxelGrid(target, 0.30f);
    auto verify_source = VoxelGrid(source, 0.30f);
    if (verify_target->size() > 30 && verify_source->size() > 30) {
        CloudPtr aligned(new PointCloudType);
        pcl::transformPointCloud(*verify_source, *aligned, T_i1_l2);
        pcl::KdTreeFLANN<PointType> tree;
        tree.setInputCloud(verify_target);
        std::vector<int> nn(1);
        std::vector<float> d2(1);
        std::vector<float> dists;
        dists.reserve(aligned->size());
        for (const auto& p : *aligned) {
            if (tree.nearestKSearch(p, 1, nn, d2) > 0) dists.push_back(std::sqrt(d2[0]));
        }
        if (!dists.empty()) {
            std::sort(dists.begin(), dists.end());
            const size_t inliers = std::count_if(dists.begin(), dists.end(), [](float d) { return d <= 0.40f; });
            c.overlap_ = static_cast<double>(inliers) / static_cast<double>(dists.size());
            const double median = dists[dists.size() / 2];
            LOG(INFO) << "loop verify " << c.idx1_ << "->" << c.idx2_ << " overlap=" << c.overlap_
                      << " median=" << median << " score=" << c.ndt_score_;
            if (c.overlap_ < 0.55 || median > 0.25 || inliers < 50) c.ndt_score_ = 0.0;
        }
    } else {
        c.ndt_score_ = 0.0;
    }
}

void LoopClosing::PoseOptimization() {
    auto v = std::make_shared<miao::VertexSE3>();
    v->SetId(cur_kf_->GetID());
    v->SetEstimate(cur_kf_->GetOptPose());

    optimizer_->AddVertex(v);
    kf_vert_.emplace_back(v);

    /// 上一个关键帧的运动约束
    /// TODO 3D激光最好是跟前面多个帧都有关联

    for (int i = 1; i < 2; i++) {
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
    for (auto& c : candidates_) {
        auto e = std::make_shared<miao::EdgeSE3>();
        e->SetVertex(0, optimizer_->GetVertex(c.idx1_));
        e->SetVertex(1, optimizer_->GetVertex(c.idx2_));
        e->SetMeasurement(c.Tij_);
        e->SetInformation(info_loops_);

        auto rk = std::make_shared<miao::RobustKernelHuber>();
        rk->SetDelta(options_.rk_loop_th_);
        e->SetRobustKernel(rk);

        optimizer_->AddEdge(e);
        edge_loops_.emplace_back(e);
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
    for (const auto& e : edge_loops_) {
        if (e->Level() == 0 && e->GetVertex(1)->GetId() == cur_kf_->GetID()) {
            last_loop_kf_ = cur_kf_;
            break;
        }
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

void LoopClosing::Finalize() {
    WaitUntilIdle();
    if (options_.with_height_ || all_keyframes_.empty() ||
        finalized_geometry_keyframes_ == all_keyframes_.size()) {
        return;
    }
    if (std::getenv("LIGHTNING_NO_REVISIT_REFINE")) {
        LOG(INFO) << "loop finalize geometry: revisit refinement disabled by env";
        finalized_geometry_keyframes_ = all_keyframes_.size();
        return;
    }
    revisit_surface::Settings settings;
    if (const char* gb = std::getenv("LIGHTNING_GROUND_BA"); gb && std::string(gb) == "1") {
        settings.ground_only = true;
        settings.full_6dof = true;
        settings.pair_information = 2400.0;
        settings.max_factors_per_pair = 360;
        settings.max_anchors_per_query = 5;
        settings.min_matches_per_pair = 20;
        settings.voxel_leaf = 0.35;
    }
    const auto result = revisit_surface::RefineSurfaces(all_keyframes_, edge_loops_, info_motion_, info_loops_, settings);
    if (result.changed) {
        for (size_t i = 0; i < kf_vert_.size() && i < all_keyframes_.size(); ++i) {
            kf_vert_[i]->SetEstimate(all_keyframes_[i]->GetOptPose());
        }
        if (loop_cb_) loop_cb_();
    }
    LOG(INFO) << "loop finalize geometry: rounds=" << result.rounds << " pairs=" << result.pairs
              << " factors=" << result.factors << " changed=" << (result.changed ? "true" : "false")
              << " keyframes=" << all_keyframes_.size();
    // Repeated saves without new data must not apply the same pass twice.
    finalized_geometry_keyframes_ = all_keyframes_.size();
}

}  // namespace lightning
