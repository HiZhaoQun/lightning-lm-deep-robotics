//
// Created by xiang on 25-4-21.
//

#include "core/loop_closing/loop_closing.h"
#include <fstream>
#include <chrono>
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
#include "core/loop_closing/point_plane_ba.h"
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
    if (const char* forced_file = std::getenv("LIGHTNING_FORCE_LOOPS")) {
        std::ifstream fin(forced_file);
        int a = -1, b = -1;
        while (fin >> a >> b) {
            if (b == static_cast<int>(cur_kf_->GetID()) && a >= 0 && a < static_cast<int>(all_keyframes_.size())) {
                LoopCandidate c(static_cast<uint64_t>(a), cur_kf_->GetID());
                c.Tij_ = all_keyframes_[a]->GetLIOPose().inverse() * cur_kf_->GetLIOPose();
                candidates_.emplace_back(c);
            }
        }
        if (!candidates_.empty()) {
            LOG(INFO) << "forced loops for query " << cur_kf_->GetID() << ": " << candidates_.size();
            last_attempt_kf_ = cur_kf_;
            return;
        }
    }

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
            c.Tij_ = kf->GetLIOPose().inverse() * cur_kf_->GetLIOPose();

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
        if (lc.ndt_score_ > options_.ndt_score_th_ && lc.overlap_ >= 0.55) {
            succ_candidates.emplace_back(lc);
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "success: " << succ_candidates.size() << "/" << candidates_.size();
    }
    for (const auto& lc : succ_candidates) {
        loop_quality_[{static_cast<int>(lc.idx1_), static_cast<int>(lc.idx2_)}] =
            lc.overlap_ - 2.0 * lc.median_ + 0.05 * std::min(2.0, std::max(0.0, lc.ndt_score_));
    }

    candidates_.swap(succ_candidates);
}

void LoopClosing::ComputeForCandidate(lightning::LoopCandidate& c) {
    LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
    const int submap_idx_range = 40;
    auto kf1 = all_keyframes_.at(c.idx1_), kf2 = all_keyframes_.at(c.idx2_);

    auto build_submap = [this](int given_id, bool build_in_world) -> CloudPtr {
        CloudPtr submap(new PointCloudType);
        for (int idx = -submap_idx_range; idx < submap_idx_range; idx += 4) {
            int id = idx + given_id;
            if (id < 0 || id >= all_keyframes_.size()) {
                continue;
            }

            auto kf = all_keyframes_[id];
            CloudPtr cloud = kf->GetCloud();

            // RemoveGround(cloud, 0.1);

            if (cloud->empty()) {
                continue;
            }

            // 转到世界系下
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

    auto submap_kf1 = build_submap(kf1->GetID(), true);

    CloudPtr submap_kf2 = kf2->GetCloud();

    if (submap_kf1->empty() || submap_kf2->empty()) {
        c.ndt_score_ = 0;
        return;
    }

    Mat4f Tw2 = kf2->GetLIOPose().matrix().cast<float>();

    /// 不同分辨率下的匹配
    CloudPtr output(new PointCloudType);
    std::vector<double> res{10.0, 5.0, 2.0, 1.0};

    CloudPtr rough_map1, rough_map2;

    for (auto& r : res) {
        pcl::NormalDistributionsTransform<PointType, PointType> ndt;
        ndt.setTransformationEpsilon(0.05);
        ndt.setStepSize(0.7);
        ndt.setMaximumIterations(40);

        ndt.setResolution(r);
        rough_map1 = VoxelGrid(submap_kf1, r * 0.1);
        rough_map2 = VoxelGrid(submap_kf2, r * 0.1);
        ndt.setInputTarget(rough_map1);
        ndt.setInputSource(rough_map2);

        ndt.align(*output, Tw2);
        Tw2 = ndt.getFinalTransformation();

        c.ndt_score_ = ndt.getTransformationProbability();
    }

    Mat4d T = Tw2.cast<double>();
    Quatd q(T.block<3, 3>(0, 0));
    q.normalize();
    Vec3d t = T.block<3, 1>(0, 3);

    c.Tij_ = kf1->GetLIOPose().inverse() * SE3(q, t);
    // Verify the final NDT pose against the target surface. A high NDT
    // probability on a wall-only alignment is not enough when the candidate
    // range is enlarged to recover distant short loops.
    if (rough_map1 && rough_map2 && rough_map1->size() > 30 && rough_map2->size() > 30) {
        CloudPtr aligned(new PointCloudType);
        pcl::transformPointCloud(*rough_map2, *aligned, Tw2);
        pcl::KdTreeFLANN<PointType> tree;
        tree.setInputCloud(rough_map1);
        std::vector<int> nn(1);
        std::vector<float> d2(1);
        std::vector<float> dists;
        for (const auto& p : *aligned) {
            if (tree.nearestKSearch(p, 1, nn, d2) > 0) dists.push_back(std::sqrt(d2[0]));
        }
        if (!dists.empty()) {
            std::sort(dists.begin(), dists.end());
            const size_t inl = std::count_if(dists.begin(), dists.end(), [](float d) { return d <= 0.40f; });
            c.overlap_ = static_cast<double>(inl) / static_cast<double>(dists.size());
            const double med = dists[dists.size() / 2];
            c.median_ = med;
            LOG(INFO) << "loop verify " << c.idx1_ << "->" << c.idx2_ << " overlap=" << c.overlap_
                      << " median=" << med << " score=" << c.ndt_score_;
            if (c.overlap_ < 0.55 || med > 0.25 || inl < 50) c.ndt_score_ = 0.0;
        } else {
            c.ndt_score_ = 0.0;
        }
    } else {
        c.ndt_score_ = 0.0;
    }

    // pcl::io::savePCDFileBinaryCompressed(
    //     "./data/lc_" + std::to_string(c.idx1_) + "_" + std::to_string(c.idx2_) + "_out.pcd", *output);
    // pcl::io::savePCDFileBinaryCompressed(
    //     "./data/lc_" + std::to_string(c.idx1_) + "_" + std::to_string(c.idx2_) + "_tgt.pcd", *rough_map1);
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
    for (auto& c : candidates_) {
        auto e = std::make_shared<miao::EdgeSE3>();
        e->SetVertex(0, optimizer_->GetVertex(c.idx1_));
        e->SetVertex(1, optimizer_->GetVertex(c.idx2_));
        e->SetMeasurement(c.Tij_);
        e->SetInformation(info_loops_);

        auto rk = std::make_shared<miao::RobustKernelCauchy>();
        rk->SetDelta(options_.rk_loop_th_);
        e->SetRobustKernel(rk);

        optimizer_->AddEdge(e);
        edge_loops_.emplace_back(e);
        LOG(INFO) << "loop edge add " << c.idx1_ << "->" << c.idx2_ << " score=" << c.ndt_score_;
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
            LOG(INFO) << "loop edge outlier " << e->GetVertex(0)->GetId() << "->" << e->GetVertex(1)->GetId();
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

void LoopClosing::RefineGap5Surface() {
    if (!std::getenv("LIGHTNING_GAP5_SURFACE")) return;
    struct AcceptedLoop {
        int anchor = -1;
        int query = -1;
        SE3 measurement;
        double quality = 1.0;
    };
    std::vector<AcceptedLoop> active;
    for (const auto& e : edge_loops_) {
        if (!e || e->Level() != 0) continue;
        AcceptedLoop a;
        a.anchor = static_cast<int>(e->GetVertex(0)->GetId());
        a.query = static_cast<int>(e->GetVertex(1)->GetId());
        a.measurement = e->GetMeasurement();
        auto it = loop_quality_.find({a.anchor, a.query});
        if (it != loop_quality_.end()) a.quality = it->second;
        active.emplace_back(a);
    }
    std::sort(active.begin(), active.end(), [](const AcceptedLoop& a, const AcceptedLoop& b) {
        if (a.query != b.query) return a.query < b.query;
        return a.anchor < b.anchor;
    });
    struct EventBest {
        int start_query = -1;
        int anchor = -1;
        AcceptedLoop best;
        double best_quality = -1e9;
    };
    std::vector<EventBest> events;
    for (const auto& a : active) {
        EventBest* hit = nullptr;
        for (auto& ev : events) {
            if (a.query - ev.start_query <= 18 && std::abs(a.anchor - ev.anchor) <= 20) {
                hit = &ev;
                break;
            }
        }
        if (hit) {
            if (a.quality > hit->best_quality) {
                hit->best = a;
                hit->best_quality = a.quality;
                hit->anchor = a.anchor;
            }
        } else {
            EventBest ev;
            ev.start_query = a.query;
            ev.anchor = a.anchor;
            ev.best = a;
            ev.best_quality = a.quality;
            events.emplace_back(ev);
        }
    }
    std::sort(events.begin(), events.end(), [](const EventBest& a, const EventBest& b) {
        return a.best.query < b.best.query;
    });
    std::vector<loop_surface::RepLoop> reps;
    for (const auto& ev : events) {
        loop_surface::RepLoop r;
        r.anchor = ev.best.anchor;
        r.query = ev.best.query;
        r.measurement = ev.best.measurement;
        r.quality = ev.best_quality;
        reps.emplace_back(r);
        LOG(INFO) << "gap5 surface rep: " << r.anchor << "->" << r.query << " quality=" << r.quality;
    }
    LOG(INFO) << "gap5 surface: active=" << active.size() << " events=" << events.size() << " reps=" << reps.size();
    if (reps.empty()) return;

    const int checkpoint = std::getenv("LIGHTNING_SURFACE_CHECKPOINT")
        ? std::max(1, std::atoi(std::getenv("LIGHTNING_SURFACE_CHECKPOINT"))) : 20;
    const auto sync_poses = [this]() {
        for (size_t i = 0; i < kf_vert_.size() && i < all_keyframes_.size(); ++i) {
            kf_vert_[i]->SetEstimate(all_keyframes_[i]->GetOptPose());
        }
    };
    for (size_t upto = checkpoint; upto < reps.size(); upto += checkpoint) {
        std::vector<loop_surface::RepLoop> subset(reps.begin(), reps.begin() + upto);
        const auto t0 = std::chrono::steady_clock::now();
        auto res = loop_surface::Refine(all_keyframes_, subset, info_motion_, info_loops_);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LOG(INFO) << "gap5 surface checkpoint: reps=" << upto << " rounds=" << res.rounds
                  << " pairs=" << res.pairs << " factors=" << res.factors
                  << " changed=" << (res.changed ? "true" : "false") << " time=" << sec << "s";
        sync_poses();
        if (!res.changed) break;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto res = loop_surface::Refine(all_keyframes_, reps, info_motion_, info_loops_);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOG(INFO) << "gap5 surface final: reps=" << reps.size() << " rounds=" << res.rounds
              << " pairs=" << res.pairs << " factors=" << res.factors
              << " changed=" << (res.changed ? "true" : "false") << " time=" << sec << "s";
    sync_poses();
    if (res.changed && loop_cb_) loop_cb_();
}

}  // namespace lightning
