#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>
#include <pcl/kdtree/kdtree_flann.h>

#include "common/eigen_types.h"
#include "common/keyframe.h"
#include "common/point_def.h"
#include "core/graph/base_binary_edge.h"
#include "core/graph/optimizer.h"
#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/vertex_se3.h"
#include "utils/pointcloud_utils.h"

namespace lightning {
namespace loop_surface {

// Point-to-plane factor: residual is the signed distance of a query point to a
// local planar patch in the anchor frame. Both poses are free variables.
class PointPlaneEdge : public miao::BaseBinaryEdge<1, double, miao::VertexSE3, miao::VertexSE3> {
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
        const Mat3d RaT = anchor.rotationMatrix().transpose();
        const Vec3d q = anchor.inverse() * (query * point);
        jacobian_oplus_xi_.head<3>() = -normal.transpose() * RaT;
        jacobian_oplus_xi_.tail<3>() = normal.transpose() * SO3::hat(q);
        jacobian_oplus_xj_.head<3>() = normal.transpose() * RaT;
        jacobian_oplus_xj_.tail<3>() = -normal.transpose() * RaT * query.rotationMatrix() * SO3::hat(point);
    }

    double EvalResidual() {
        ComputeError();
        return error_[0];
    }
};

struct SurfaceSet {
    CloudPtr cloud;
    pcl::KdTreeFLANN<PointType> tree;
    std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> centers;
    std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> normals;
    std::vector<bool> valid;
};

inline std::unique_ptr<SurfaceSet> BuildSurfaceSet(const Keyframe::Ptr& frame, float leaf = 0.42f) {
    auto set = std::make_unique<SurfaceSet>();
    if (!frame || !frame->GetCloud() || frame->GetCloud()->empty()) return set;
    CloudPtr raw(new PointCloudType);
    raw->reserve(frame->GetCloud()->size());
    for (const auto& p : *frame->GetCloud()) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        const double r = p.getVector3fMap().cast<double>().norm();
        if (r < 2.0 || r > 42.0) continue;
        raw->push_back(p);
    }
    set->cloud = VoxelGrid(raw, leaf);
    if (!set->cloud || set->cloud->empty()) return set;
    set->tree.setInputCloud(set->cloud);
    const size_t n = set->cloud->size();
    set->centers.assign(n, Vec3d::Zero());
    set->normals.assign(n, Vec3d::UnitZ());
    set->valid.assign(n, false);
    std::vector<int> idx(8);
    std::vector<float> d2(8);
    for (size_t i = 0; i < n; ++i) {
        if (set->tree.nearestKSearch((*set->cloud)[i], 8, idx, d2) < 6 || d2[5] > 1.45f * 1.45f) continue;
        Vec3d c = Vec3d::Zero();
        int cnt = 0;
        for (size_t k = 0; k < idx.size() && d2[k] <= 1.45f * 1.45f; ++k) {
            c += (*set->cloud)[idx[k]].getVector3fMap().cast<double>();
            ++cnt;
        }
        if (cnt < 6) continue;
        c /= static_cast<double>(cnt);
        Mat3d cov = Mat3d::Zero();
        for (size_t k = 0; k < idx.size() && d2[k] <= 1.45f * 1.45f; ++k) {
            const Vec3d d = (*set->cloud)[idx[k]].getVector3fMap().cast<double>() - c;
            cov += d * d.transpose();
        }
        cov /= static_cast<double>(cnt);
        Eigen::SelfAdjointEigenSolver<Mat3d> es(cov);
        const Vec3d ev = es.eigenvalues();
        const double sum = ev[0] + ev[1] + ev[2];
        if (ev[1] < 0.02 || ev[0] > 0.025 * sum || ev[0] > 0.025 * 0.025) continue;
        set->valid[i] = true;
        set->centers[i] = c;
        set->normals[i] = es.eigenvectors().col(0).normalized();
    }
    return set;
}

struct RepLoop {
    int anchor = -1;
    int query = -1;
    SE3 measurement;
    double quality = 0.0;
};

struct SurfaceResult {
    bool changed = false;
    int rounds = 0;
    int pairs = 0;
    size_t factors = 0;
};

inline SurfaceResult Refine(const std::vector<Keyframe::Ptr>& frames,
                            const std::vector<RepLoop>& reps,
                            const Mat6d& motion_information,
                            const Mat6d& loop_information,
                            int max_anchors_per_query = 3,
                            double pair_info_budget = 480.0,
                            int max_factors_per_pair = 200,
                            int max_pairs_budget_per_frame = 32) {
    SurfaceResult out;
    if (frames.size() < 25 || reps.empty()) return out;

    std::set<std::pair<int, int>> pairs;
    for (const auto& r : reps) {
        for (int da = -10; da <= 10; da += 2) {
            for (int db = -10; db <= 10; db += 2) {
                const int i = r.anchor + da;
                const int j = r.query + db;
                if (i < 0 || j < 0 || i >= static_cast<int>(frames.size()) || j >= static_cast<int>(frames.size())) continue;
                if (j - i < 20) continue;
                const Vec3d dp = frames[i]->GetOptPose().translation() - frames[j]->GetOptPose().translation();
                if (dp.norm() <= 16.0 && std::abs(dp.z()) <= 1.2) pairs.emplace(i, j);
            }
        }
    }
    if (pairs.empty()) return out;

    // Grow only through contiguous revisit corridors (already close in the loop graph).
    {
        const size_t budget = std::max(pairs.size(), frames.size() * static_cast<size_t>(max_pairs_budget_per_frame));
        std::vector<Vec3d, Eigen::aligned_allocator<Vec3d>> pos;
        pos.reserve(frames.size());
        for (const auto& f : frames) pos.push_back(f->GetOptPose().translation());
        std::vector<std::pair<int, int>> queue(pairs.begin(), pairs.end());
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            const auto [a, b] = queue[qi];
            for (int da = -1; da <= 1; ++da) {
                for (int db = -1; db <= 1; ++db) {
                    if (da == 0 && db == 0) continue;
                    const int i = a + da;
                    const int j = b + db;
                    if (i < 0 || j < 0 || i >= static_cast<int>(frames.size()) || j >= static_cast<int>(frames.size())) continue;
                    if (j - i < 20) continue;
                    const Vec3d dp = pos[i] - pos[j];
                    if (dp.norm() > 16.0 || std::abs(dp.z()) > 1.2) continue;
                    if (pairs.emplace(i, j).second) {
                        if (pairs.size() >= budget) break;
                        queue.emplace_back(i, j);
                    }
                }
                if (pairs.size() >= budget) break;
            }
            if (pairs.size() >= budget) break;
        }
    }

    std::map<int, std::vector<std::pair<double, int>>> by_query;
    for (auto [i, j] : pairs) {
        const double d2 = (frames[i]->GetOptPose().translation() - frames[j]->GetOptPose().translation()).squaredNorm();
        by_query[j].emplace_back(d2, i);
    }
    std::vector<std::pair<int, int>> ordered;
    for (auto& [j, items] : by_query) {
        std::sort(items.begin(), items.end());
        for (auto& [d2, i] : items) ordered.emplace_back(i, j);
    }

    std::map<int, std::unique_ptr<SurfaceSet>> cache;
    for (const auto& [i, j] : ordered) {
        for (int k : {i, j}) {
            if (!cache.count(k)) cache[k] = BuildSurfaceSet(frames[k], 0.42f);
        }
    }

    std::vector<SE3> initial(frames.size());
    for (size_t i = 0; i < frames.size(); ++i) initial[i] = frames[i]->GetOptPose();

    static const double round_dist[3] = {0.90, 0.50, 0.28};
    for (int round = 0; round < 3; ++round) {
        miao::OptimizerConfig oc(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                 miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
        oc.incremental_mode_ = false;
        oc.parallel_ = false;
        auto opt = miao::SetupOptimizer<6, 3>(oc);
        std::vector<std::shared_ptr<miao::VertexSE3>> verts;
        verts.reserve(frames.size());
        for (size_t i = 0; i < frames.size(); ++i) {
            auto v = std::make_shared<miao::VertexSE3>();
            v->SetId(static_cast<int>(i));
            v->SetEstimate(frames[i]->GetOptPose());
            if (i == 0) v->SetFixed(true);  // global gauge only; all other keyframes free
            opt->AddVertex(v);
            verts.push_back(v);
        }
        for (size_t j = 1; j < frames.size(); ++j) {
            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, verts[j - 1]);
            e->SetVertex(1, verts[j]);
            e->SetMeasurement(frames[j - 1]->GetLIOPose().inverse() * frames[j]->GetLIOPose());
            e->SetInformation(motion_information);
            opt->AddEdge(e);
        }
        for (const auto& r : reps) {
            if (r.anchor < 0 || r.query < 0 || r.query >= static_cast<int>(frames.size())) continue;
            auto e = std::make_shared<miao::EdgeSE3>();
            e->SetVertex(0, verts[r.anchor]);
            e->SetVertex(1, verts[r.query]);
            e->SetMeasurement(r.measurement);
            e->SetInformation(loop_information);
            auto rk = std::make_shared<miao::RobustKernelCauchy>();
            rk->SetDelta(1.04);
            e->SetRobustKernel(rk);
            opt->AddEdge(e);
        }

        const double md2 = round_dist[round] * round_dist[round];
        std::vector<std::shared_ptr<PointPlaneEdge>> factors;
        std::map<int, int> anchors;
        int pair_cnt = 0;
        double before_cost = 0.0;
        std::vector<int> ni(1);
        std::vector<float> nd2(1);
        for (auto [i, j] : ordered) {
            if (anchors[j] >= max_anchors_per_query) continue;
            const auto& tgt = *cache.at(i);
            const auto& src = *cache.at(j);
            if (!tgt.cloud || !src.cloud || tgt.cloud->empty() || src.cloud->empty()) continue;
            const SE3 T_ij = verts[i]->Estimate().inverse() * verts[j]->Estimate();
            std::vector<std::shared_ptr<PointPlaneEdge>> pedges;
            const size_t stride = std::max<size_t>(1, src.cloud->size() / static_cast<size_t>(max_factors_per_pair));
            for (size_t k = 0; k < src.cloud->size(); k += stride) {
                const Vec3d p = src.cloud->points[k].getVector3fMap().cast<double>();
                const Vec3d q = T_ij * p;
                PointType probe{};
                probe.x = static_cast<float>(q.x());
                probe.y = static_cast<float>(q.y());
                probe.z = static_cast<float>(q.z());
                if (tgt.tree.nearestKSearch(probe, 1, ni, nd2) < 1 || nd2[0] > md2) continue;
                const int ti = ni[0];
                if (!tgt.valid[ti]) continue;
                const Vec3d& n = tgt.normals[ti];
                const Vec3d& c = tgt.centers[ti];
                if (std::abs(n.dot(q - c)) > 0.45) continue;
                auto e = std::make_shared<PointPlaneEdge>();
                e->SetVertex(0, verts[i]);
                e->SetVertex(1, verts[j]);
                e->point = p;
                e->normal = n;
                e->center = c;
                pedges.push_back(e);
            }
            if (pedges.size() < 25) continue;
            ++anchors[j];
            ++pair_cnt;
            const double info = pair_info_budget / static_cast<double>(pedges.size());
            for (auto& e : pedges) {
                e->SetInformation(Mat1d::Identity() * info);
                auto rk = std::make_shared<miao::RobustKernelCauchy>();
                rk->SetDelta(0.08 * std::sqrt(info));
                e->SetRobustKernel(rk);
                const double r = e->EvalResidual();
                before_cost += r * r * info;
                opt->AddEdge(e);
                factors.push_back(e);
            }
        }
        if (factors.size() < 100) break;

        opt->InitializeOptimization();
        opt->SetVerbose(false);
        opt->Optimize(12);
        double after_cost = 0.0, max_dt = 0.0, max_dr_deg = 0.0;
        bool finite = true;
        for (const auto& e : factors) {
            const double r = e->EvalResidual();
            after_cost += r * r * e->Information()(0, 0);
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            const SE3 d = initial[i].inverse() * verts[i]->Estimate();
            finite = finite && d.matrix().allFinite();
            max_dt = std::max(max_dt, d.translation().norm());
            max_dr_deg = std::max(max_dr_deg, d.so3().log().norm() * 180.0 / M_PI);
        }
        LOG(INFO) << "point_plane_ba round=" << round << " pairs=" << pair_cnt << " factors=" << factors.size()
                  << " cost=" << before_cost << "->" << after_cost << " max_dt=" << max_dt
                  << " max_dr_deg=" << max_dr_deg;
        if (!finite || !std::isfinite(after_cost) || before_cost <= 0.0 || after_cost > before_cost ||
            max_dt > 0.85 || max_dr_deg > 2.5) {
            break;
        }
        for (size_t i = 0; i < frames.size(); ++i) frames[i]->SetOptPose(verts[i]->Estimate());
        out.changed = true;
        out.rounds = round + 1;
        out.pairs = pair_cnt;
        out.factors = factors.size();
    }
    return out;
}

}  // namespace loop_surface
}  // namespace lightning
