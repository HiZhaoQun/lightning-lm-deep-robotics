// Local, clean-room point-to-plane bundle refinement around accepted revisits.
// Inspired by multi-view plane factors used in recent LiDAR mapping work
// (GLIM / BALM-style plane residuals, X-ICP-style support checks); all code
// here is written specifically for this project's Keyframe/Miao interfaces.
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

#include <Eigen/Eigenvalues>
#include <pcl/kdtree/kdtree_flann.h>

#include "common/keyframe.h"
#include "core/graph/base_binary_edge.h"
#include "core/graph/optimizer.h"
#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/vertex_se3.h"
#include "utils/pointcloud_utils.h"

namespace lightning::revisit_refine {

struct Params {
    double pair_information = 100.0;
    double voxel_size = 0.60;
    int rounds = 1;
    int max_factors_per_pair = 160;
    int keyframe_stride = 1;
    int max_anchors_per_query = 3;
    int min_factor_pairs = 25;
    int min_total_factors = 100;
    double max_translation_m = 2.0;
    double max_angle_rad = 0.20;
};

struct Result {
    int rounds = 0;
    size_t pairs = 0;
    size_t factors = 0;
    bool changed = false;
};

// Point-to-plane residual between two keyframe anchors. The plane is observed
// in anchor i's body frame; anchor j observes the point in its own body frame.
// Both vertices are IMU poses; point cloud coordinates are LiDAR frame and are
// converted to body frame by the caller before this factor is used.
class PointPlaneConstraint : public miao::BaseBinaryEdge<1, double, miao::VertexSE3, miao::VertexSE3> {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Vec3d point = Vec3d::Zero();
    Vec3d center = Vec3d::Zero();
    Vec3d normal = Vec3d::UnitZ();

    void ComputeError() override {
        const auto& anchor = static_cast<miao::VertexSE3*>(vertices_[0])->Estimate();
        const auto& query = static_cast<miao::VertexSE3*>(vertices_[1])->Estimate();
        error_[0] = normal.dot(anchor.inverse() * (query * point) - center);
    }

    void LinearizeOplus() override {
        const auto& anchor = static_cast<miao::VertexSE3*>(vertices_[0])->Estimate();
        const auto& query = static_cast<miao::VertexSE3*>(vertices_[1])->Estimate();
        const Mat3d R_a = anchor.rotationMatrix().transpose();
        const Vec3d q = anchor.inverse() * (query * point);
        jacobian_oplus_xi_.head<3>() = -normal.transpose() * R_a;
        jacobian_oplus_xi_.tail<3>() = normal.transpose() * SO3::hat(q);
        jacobian_oplus_xj_.head<3>() = normal.transpose() * R_a;
        jacobian_oplus_xj_.tail<3>() = -normal.transpose() * R_a * query.rotationMatrix() * SO3::hat(point);
    }

    Eigen::Matrix<double, 1, 6> Ja() const { return jacobian_oplus_xi_; }
    Eigen::Matrix<double, 1, 6> Jb() const { return jacobian_oplus_xj_; }
    double Residual() {
        ComputeError();
        return error_[0];
    }
};

struct Geometry {
    CloudPtr cloud;
    pcl::KdTreeFLANN<PointType> tree;
    std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> centers;
    std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> normals;
    std::vector<bool> valid;
};

inline std::unique_ptr<Geometry> PrepareGeometry(const Keyframe::Ptr& frame, double voxel) {
    auto geom = std::make_unique<Geometry>();
    if (!frame || !frame->GetCloud()) return geom;
    const auto state = frame->GetState();
    const SE3 lidar_to_body(state.offset_R_lidar_, state.offset_t_lidar_);
    CloudPtr body(new PointCloudType);
    body->reserve(frame->GetCloud()->size());
    for (const auto& p : *frame->GetCloud()) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        const Vec3d q = lidar_to_body * p.getVector3fMap().cast<double>();
        if (q.norm() < 2.0 || q.norm() > 45.0) continue;
        PointType v{};
        v.x = q.x();
        v.y = q.y();
        v.z = q.z();
        v.data[3] = 1;
        v.intensity = p.intensity;
        body->push_back(v);
    }
    geom->cloud = VoxelGrid(body, voxel);
    if (geom->cloud->empty()) return geom;
    geom->tree.setInputCloud(geom->cloud);
    const size_t n = geom->cloud->size();
    geom->valid.assign(n, false);
    geom->centers.resize(n);
    geom->normals.resize(n);
    std::vector<int> indices(8);
    std::vector<float> dist2(8);
    for (size_t i = 0; i < n; ++i) {
        if (geom->tree.nearestKSearch((*geom->cloud)[i], 8, indices, dist2) < 6 || dist2[5] > 1.35 * 1.35)
            continue;
        Vec3d center = Vec3d::Zero();
        int count = 0;
        for (size_t k = 0; k < indices.size() && dist2[k] <= 1.35 * 1.35; ++k) {
            center += (*geom->cloud)[indices[k]].getVector3fMap().cast<double>();
            ++count;
        }
        if (count < 6) continue;
        center /= count;
        Mat3d cov = Mat3d::Zero();
        for (int k = 0; k < count; ++k) {
            const Vec3d d = (*geom->cloud)[indices[k]].getVector3fMap().cast<double>() - center;
            cov += d * d.transpose();
        }
        cov /= count;
        Eigen::SelfAdjointEigenSolver<Mat3d> eig(cov);
        const Vec3d ev = eig.eigenvalues();
        // Require a real 2D patch (not a line/point) and a thin plane.
        if (ev[1] < 0.02 || ev[0] > 0.025 * ev.sum() || ev[0] > 0.025 * 0.025) continue;
        geom->valid[i] = true;
        geom->normals[i] = eig.eigenvectors().col(0);
        geom->centers[i] = center;
    }
    return geom;
}

inline bool ExpandRevisitPairs(const std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>>& locations,
                               std::set<std::pair<int, int>>& pairs) {
    const size_t budget = std::max(pairs.size(), locations.size() * size_t(64));
    auto proposed = pairs;
    std::vector<std::pair<int, int>> pending(pairs.begin(), pairs.end());
    for (size_t next = 0; next < pending.size(); ++next) {
        const auto [a, b] = pending[next];
        for (int da = -1; da <= 1; ++da) {
            for (int db = -1; db <= 1; ++db) {
                if (da == 0 && db == 0) continue;
                const int i = a + da;
                const int j = b + db;
                if (i < 0 || j < 0 || i >= int(locations.size()) || j >= int(locations.size()) || j - i < 20) continue;
                if (!locations[i].allFinite() || !locations[j].allFinite() ||
                    (locations[i] - locations[j]).norm() > 20.0) continue;
                if (proposed.emplace(i, j).second) {
                    if (proposed.size() > budget) return false;
                    pending.emplace_back(i, j);
                }
            }
        }
    }
    pairs.swap(proposed);
    return true;
}

inline Result Refine(const std::vector<Keyframe::Ptr>& frames,
                     const std::vector<std::shared_ptr<miao::EdgeSE3>>& loops,
                     const Mat6d& motion_information, const Mat6d& loop_information,
                     const Params& params = Params()) {
    Result result;
    if (frames.size() < 3) return result;

    // Only neighbourhoods of already accepted revisits are eligible. The
    // selection is by graph node ids, never by scene coordinates.
    std::set<std::pair<int, int>> eligible;
    for (const auto& loop : loops) {
        if (!loop || loop->Level() != 0) continue;
        const int a = loop->GetVertex(0)->GetId();
        const int b = loop->GetVertex(1)->GetId();
        for (int db = -12; db <= 12; db += params.keyframe_stride) {
            for (int da = -12; da <= 12; da += params.keyframe_stride) {
                const int i = a + da;
                const int j = b + db;
                if (i < 0 || j < 0 || i >= int(frames.size()) || j >= int(frames.size()) || j - i < 20) continue;
                if ((frames[i]->GetOptPose().translation() - frames[j]->GetOptPose().translation()).norm() > 20.0)
                    continue;
                eligible.emplace(i, j);
            }
        }
    }
    if (eligible.empty()) return result;

    std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> locations;
    locations.reserve(frames.size());
    for (const auto& frame : frames) locations.push_back(frame->GetOptPose().translation());
    const size_t seeded_pairs = eligible.size();
    const bool expanded = ExpandRevisitPairs(locations, eligible);
    LOG(INFO) << "revisit_refine connected_coverage seeds=" << seeded_pairs << " expanded=" << eligible.size()
              << " completed=" << expanded;

    std::map<int, std::vector<std::pair<double, int>>> by_query;
    for (auto [i, j] : eligible) {
        by_query[j].emplace_back(
            (frames[i]->GetOptPose().translation() - frames[j]->GetOptPose().translation()).squaredNorm(), i);
    }
    std::vector<std::pair<int, int>> ordered_pairs;
    for (auto& [j, items] : by_query) {
        std::sort(items.begin(), items.end());
        for (const auto& item : items) ordered_pairs.emplace_back(item.second, j);
    }

    std::map<int, std::unique_ptr<Geometry>> geometry;
    for (auto [i, j] : eligible) {
        for (int k : {i, j}) {
            if (!geometry.count(k)) geometry[k] = PrepareGeometry(frames[k], params.voxel_size);
        }
    }

    std::vector<SE3> initial;
    initial.reserve(frames.size());
    for (const auto& frame : frames) initial.push_back(frame->GetOptPose());

    for (int round = 0; round < params.rounds; ++round) {
        miao::OptimizerConfig cfg(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                  miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
        cfg.incremental_mode_ = false;
        cfg.parallel_ = false;
        auto optimizer = miao::SetupOptimizer<6, 3>(cfg);
        std::vector<std::shared_ptr<miao::VertexSE3>> vertices;
        vertices.reserve(frames.size());
        for (size_t i = 0; i < frames.size(); ++i) {
            auto v = std::make_shared<miao::VertexSE3>();
            v->SetId(i);
            v->SetEstimate(frames[i]->GetOptPose());
            if (i == 0) v->SetFixed(true);
            optimizer->AddVertex(v);
            vertices.push_back(v);
        }
        for (size_t j = 1; j < frames.size(); ++j) {
            for (int lag = 1; lag < 3 && lag <= int(j); ++lag) {
                const size_t i = j - lag;
                auto e = std::make_shared<miao::EdgeSE3>();
                e->SetVertex(0, vertices[i]);
                e->SetVertex(1, vertices[j]);
                e->SetMeasurement(frames[i]->GetLIOPose().inverse() * frames[j]->GetLIOPose());
                e->SetInformation(motion_information);
                optimizer->AddEdge(e);
            }
        }
        // Preserve the accepted loop constraints and their robust kernel state.
        for (const auto& old : loops) {
            if (!old || old->Level() != 0) continue;
            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, vertices.at(old->GetVertex(0)->GetId()));
            e->SetVertex(1, vertices.at(old->GetVertex(1)->GetId()));
            e->SetMeasurement(old->GetMeasurement());
            e->SetInformation(old->Information());
            e->SetRobustKernel(old->GetRobustKernel());
            optimizer->AddEdge(e);
        }

        const double max_distance = round == 0 ? 0.85 : 0.55;
        size_t factor_count = 0, pair_count = 0;
        double before_cost = 0.0;
        std::vector<std::shared_ptr<PointPlaneConstraint>> factors;
        std::map<int, int> accepted_anchors;
        for (auto [i, j] : ordered_pairs) {
            if (accepted_anchors[j] >= params.max_anchors_per_query) continue;
            const auto& target_it = geometry.find(i);
            const auto& source_it = geometry.find(j);
            if (target_it == geometry.end() || source_it == geometry.end()) continue;
            const auto& target = *target_it->second;
            const auto& source = *source_it->second;
            if (!target.cloud || !source.cloud || target.cloud->empty() || source.cloud->empty()) continue;

            const SE3 T = vertices[i]->Estimate().inverse() * vertices[j]->Estimate();
            std::vector<std::shared_ptr<PointPlaneConstraint>> pair;
            const size_t stride = std::max<size_t>(1, source.cloud->size() / static_cast<size_t>(params.max_factors_per_pair));
            std::vector<int> idx(1);
            std::vector<float> d2(1);
            for (size_t k = 0; k < source.cloud->size(); k += stride) {
                const Vec3d p = (*source.cloud)[k].getVector3fMap().cast<double>();
                const Vec3d q = T * p;
                PointType probe{};
                probe.x = q.x();
                probe.y = q.y();
                probe.z = q.z();
                if (target.tree.nearestKSearch(probe, 1, idx, d2) < 1 ||
                    d2[0] > max_distance * max_distance || !target.valid[idx[0]])
                    continue;
                const Vec3d n = target.normals[idx[0]];
                const Vec3d c = target.centers[idx[0]];
                if (std::abs(n.dot(q - c)) > 0.5) continue;
                auto e = std::make_shared<PointPlaneConstraint>();
                e->SetVertex(0, vertices[i]);
                e->SetVertex(1, vertices[j]);
                e->point = p;
                e->normal = n;
                e->center = c;
                pair.push_back(e);
            }
            LOG(INFO) << "revisit_refine support i=" << i << " j=" << j << " matches=" << pair.size();
            if (pair.size() < static_cast<size_t>(params.min_factor_pairs)) continue;
            ++accepted_anchors[j];
            const double info = params.pair_information / static_cast<double>(pair.size());
            for (auto& e : pair) {
                e->SetInformation(Mat1d::Identity() * info);
                auto rk = std::make_shared<miao::RobustKernelCauchy>();
                rk->SetDelta(0.15 * std::sqrt(info));
                e->SetRobustKernel(rk);
                const double r = e->Residual();
                before_cost += r * r * info;
                optimizer->AddEdge(e);
                factors.push_back(e);
            }
            ++pair_count;
            factor_count += pair.size();
        }
        if (factor_count < static_cast<size_t>(params.min_total_factors)) break;

        optimizer->InitializeOptimization();
        optimizer->SetVerbose(false);
        const int iterations = optimizer->Optimize(12);
        double after_cost = 0.0;
        double max_translation = 0.0;
        double max_angle = 0.0;
        bool finite = iterations >= 0;
        for (const auto& e : factors) {
            const double r = e->Residual();
            after_cost += r * r * e->Information()(0, 0);
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            const SE3 d = initial[i].inverse() * vertices[i]->Estimate();
            finite = finite && d.matrix().allFinite();
            max_translation = std::max(max_translation, d.translation().norm());
            max_angle = std::max(max_angle, d.so3().log().norm());
        }
        LOG(INFO) << "revisit_refine round=" << round << " pairs=" << pair_count << " factors=" << factors.size()
                  << " info_budget=" << params.pair_information << " before=" << before_cost << " after=" << after_cost
                  << " max_dt=" << max_translation << " max_angle=" << max_angle;
        if (!finite || !std::isfinite(after_cost) || after_cost > before_cost || before_cost <= 0.0 ||
            max_translation > params.max_translation_m || max_angle > params.max_angle_rad) {
            break;
        }
        for (size_t i = 0; i < frames.size(); ++i) frames[i]->SetOptPose(vertices[i]->Estimate());
        result.rounds = round + 1;
        result.pairs = pair_count;
        result.factors = factor_count;
        result.changed = true;
    }
    return result;
}

}  // namespace lightning::revisit_refine
