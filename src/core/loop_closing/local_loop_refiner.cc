#include "core/loop_closing/local_loop_refiner.h"

#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/vertex_se3.h"
#include "utils/pointcloud_utils.h"

#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/gicp.h>

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace lightning {

namespace {

Mat6d MakeInfo(double trans_noise, double rot_noise) {
    Mat6d info = Mat6d::Identity();
    info.block<3, 3>(0, 0) = Mat3d::Identity() / (trans_noise * trans_noise);
    info.block<3, 3>(3, 3) = Mat3d::Identity() / (rot_noise * rot_noise);
    return info;
}

struct GicpResult {
    bool converged = false;
    SE3 T_meas;
    double inlier_ratio = 0.0;
    double median = 1e9;
    int inliers = 0;
    int source_points = 0;
    double trans_delta = 0.0;
    double rot_delta_deg = 0.0;
};

void RunGicp(const CloudPtr& target, const CloudPtr& source, const SE3& init,
             const LocalLoopRefinerOptions& opt, GicpResult* out) {
    out->converged = false;
    out->inlier_ratio = 0.0;
    out->median = 1e9;
    out->inliers = 0;
    out->source_points = source ? static_cast<int>(source->size()) : 0;
    if (!target || !source || target->size() < static_cast<size_t>(opt.gicp_min_points) ||
        source->size() < static_cast<size_t>(opt.gicp_min_points)) {
        return;
    }
    pcl::GeneralizedIterativeClosestPoint<PointType, PointType> gicp;
    gicp.setInputTarget(target);
    gicp.setInputSource(source);
    gicp.setMaximumIterations(std::max(5, opt.gicp_max_iters));
    gicp.setMaxCorrespondenceDistance(opt.gicp_max_corr);
    gicp.setTransformationEpsilon(1e-4);
    gicp.setCorrespondenceRandomness(10);
    CloudPtr aligned(new PointCloudType);
    gicp.align(*aligned, init.matrix().cast<float>());
    if (!gicp.hasConverged() || !aligned || aligned->empty()) return;
    const Eigen::Matrix4f tf = gicp.getFinalTransformation();
    if (!tf.allFinite()) return;
    const Eigen::Matrix4d tfd = tf.cast<double>();
    out->T_meas = SE3(Eigen::Quaterniond(tfd.block<3, 3>(0, 0)).normalized(),
                      tfd.block<3, 1>(0, 3));
    const SE3 delta = init.inverse() * out->T_meas;
    out->trans_delta = delta.translation().norm();
    out->rot_delta_deg = delta.so3().log().norm() * 180.0 / M_PI;

    // Geometry validation: aligned source vs target nearest-neighbour distance.
    pcl::KdTreeFLANN<PointType> tree;
    tree.setInputCloud(target);
    std::vector<float> dists;
    dists.reserve(aligned->size());
    std::vector<int> nn(1);
    std::vector<float> d2(1);
    int inliers = 0;
    const double inlier_d2 = opt.gicp_inlier_dist * opt.gicp_inlier_dist;
    for (const auto& p : aligned->points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        if (tree.nearestKSearch(p, 1, nn, d2) > 0) {
            dists.push_back(std::sqrt(std::max(0.0f, d2[0])));
            if (d2[0] <= inlier_d2) ++inliers;
        }
    }
    if (dists.empty()) return;
    std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
    out->median = dists[dists.size() / 2];
    out->inliers = inliers;
    out->inlier_ratio = static_cast<double>(inliers) / static_cast<double>(source->size());
    out->converged = true;
}

}  // namespace

bool LocalLoopRefiner::Run(const std::vector<Keyframe::Ptr>& kfs,
                           const std::vector<LocalLoopConstraint>& selected_loops,
                           const LocalLoopRefinerOptions& opt,
                           std::vector<SE3>* out_poses,
                           std::vector<int>* changed_ids) {
    if (!out_poses || !changed_ids || kfs.empty()) return false;
    const int n = static_cast<int>(kfs.size());
    out_poses->resize(n);
    changed_ids->clear();
    for (int i = 0; i < n; ++i) (*out_poses)[i] = kfs[i]->GetOptPose();

    // 1) persistent loop region: anchors and query/submission frames determine
    //    the two local windows.
    int a_min = n, a_max = -1, q_min = n, q_max = -1;
    int n_persistent = 0;
    for (const auto& c : selected_loops) {
        if (!c.persistent) continue;
        if (c.a < 0 || c.a >= n || c.q < 0 || c.q >= n) continue;
        ++n_persistent;
        a_min = std::min(a_min, c.a); a_max = std::max(a_max, c.a);
        q_min = std::min(q_min, c.q); q_max = std::max(q_max, c.q);
        if (c.submission_kf >= 0) q_max = std::max(q_max, c.submission_kf);
    }
    if (n_persistent == 0) {
        LOG(INFO) << "LOCAL_LOOP_BA skipped: no persistent loop constraints";
        return false;
    }
    const int a0 = std::max(0, a_min - opt.anchor_pad);
    const int a1 = std::min(n - 1, a_max + opt.anchor_pad);
    const int q0 = std::max(0, q_min - opt.query_pad_before);
    const int q1 = std::min(n - 1, q_max + opt.query_pad_after);

    std::vector<bool> is_free(n, false);
    if (opt.fix_anchor_window) {
        // Keep the old anchor region fixed at its L0112 poses; only the query
        // window moves and is aligned by point cloud to the anchor map.
        for (int i = q0; i <= q1; ++i) is_free[i] = true;
        LOG(INFO) << "LOCAL_LOOP_BA fix_anchor mode: anchor=[" << a0 << "," << a1
                  << "] fixed; query=[" << q0 << "," << q1 << "] free";
    } else if (opt.continuous_loop_window) {
        const int c0 = std::max(0, std::min(a_min, q_min) - opt.anchor_pad);
        const int c1 = std::min(n - 1, std::max(a_max, q_max) + opt.query_pad_after);
        for (int i = c0; i <= c1; ++i) is_free[i] = true;
        LOG(INFO) << "LOCAL_LOOP_BA continuous window=[" << c0 << "," << c1 << "]";
    } else {
        for (int i = a0; i <= a1; ++i) is_free[i] = true;
        for (int i = q0; i <= q1; ++i) is_free[i] = true;
    }

    std::set<int> vertex_ids;
    for (int i = 0; i < n; ++i) {
        if (!is_free[i]) continue;
        vertex_ids.insert(i);
        if (i > 0 && !is_free[i - 1]) vertex_ids.insert(i - 1);
        if (i + 1 < n && !is_free[i + 1]) vertex_ids.insert(i + 1);
    }
    if (opt.fix_anchor_window) {
        for (int i = a0; i <= a1; ++i) vertex_ids.insert(i);
    }
    int free_count = 0, boundary_count = 0;
    for (int id : vertex_ids) {
        if (is_free[id]) ++free_count; else ++boundary_count;
    }
    if (free_count < 5 || boundary_count == 0) {
        LOG(WARNING) << "LOCAL_LOOP_BA skipped: free=" << free_count
                     << " boundary=" << boundary_count << " windows=[" << a0 << "," << a1
                     << "] [" << q0 << "," << q1 << "]";
        return false;
    }
    LOG(INFO) << "LOCAL_LOOP_BA begin: free=" << free_count << " boundary=" << boundary_count
              << " anchor_window=[" << a0 << "," << a1 << "] query_window=[" << q0 << "," << q1
              << "] persistent_loop_edges=" << n_persistent;

    // 2) Local optimizer. Non-incremental: fixed boundary vertices are needed.
    miao::OptimizerConfig config(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                 miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
    config.incremental_mode_ = false;
    auto optimizer = miao::SetupOptimizer<6, 3>(config);
    const Mat6d info_motion = MakeInfo(0.10, 3.0 * M_PI / 180.0);
    const Mat6d info_loop = MakeInfo(0.20, 3.0 * M_PI / 180.0);

    std::map<int, std::shared_ptr<miao::VertexSE3>> verts;
    for (int id : vertex_ids) {
        auto v = std::make_shared<miao::VertexSE3>();
        v->SetId(id);
        v->SetEstimate(kfs[id]->GetOptPose());
        v->SetFixed(!is_free[id]);
        optimizer->AddVertex(v);
        verts[id] = v;
    }

    int odom_edges = 0;
    for (const auto& kv : verts) {
        const int i = kv.first;
        if (!verts.count(i + 1)) continue;
        if (!is_free[i] && !is_free[i + 1]) continue;
        auto e = std::make_shared<miao::EdgeSE3>();
        e->SetVertex(0, verts[i]);
        e->SetVertex(1, verts[i + 1]);
        e->SetMeasurement(kfs[i]->GetLIOPose().inverse() * kfs[i + 1]->GetLIOPose());
        e->SetInformation(info_motion * opt.w_odom);
        optimizer->AddEdge(e);
        ++odom_edges;
    }

    // 3) Candidate GICP pairs.
    //    - temporal pairs inside free runs (stride)
    //    - cross revisit pairs from selected forced/accepted loop edges + small
    //      (a/q neighbour) expansion; only pairs with both ends free.
    std::map<std::pair<int, int>, bool> gicp_pairs;  // pair -> is_cross
    for (int i = 0; i < n; ++i) {
        if (!is_free[i] || !verts.count(i)) continue;
        int j = i + std::max(1, opt.temporal_stride);
        if (j < n && is_free[j] && verts.count(j)) {
            gicp_pairs[{i, j}] = false;
        }
    }
    auto is_anchor_fixed = [&](int id) {
        return opt.fix_anchor_window && id >= a0 && id <= a1;
    };
    auto add_cross_pair = [&](int a, int q) {
        if (a < 0 || q < 0 || a >= n || q >= n || a == q) return;
        const bool a_ok = is_free[a] || is_anchor_fixed(a);
        const bool q_ok = is_free[q];
        if (!a_ok || !q_ok || !verts.count(a) || !verts.count(q)) return;
        if (a > q) std::swap(a, q);
        gicp_pairs[{a, q}] = true;
    };
    int selected_loop_edges = 0;
    for (const auto& c : selected_loops) {
        if (!(c.persistent || c.online_accepted)) continue;
        if (c.a < 0 || c.a >= n || c.q < 0 || c.q >= n) continue;
        if (!verts.count(c.a) || !verts.count(c.q)) continue;
        ++selected_loop_edges;
        // Loop factor: soft, event weight; persistent explicitly downweighted.
        const double lw = c.weight * (c.persistent ? opt.w_persist : opt.w_loop);
        if (lw > 0.0) {
            auto le = std::make_shared<miao::EdgeSE3>();
            le->SetVertex(0, verts[c.a]);
            le->SetVertex(1, verts[c.q]);
            le->SetMeasurement(c.T_aq);
            le->SetInformation(info_loop * lw);
            auto rk = std::make_shared<miao::RobustKernelCauchy>();
            rk->SetDelta(opt.cauchy_loop);
            le->SetRobustKernel(rk);
            optimizer->AddEdge(le);
        }
        if (is_free[c.a] && is_free[c.q]) {
            add_cross_pair(c.a, c.q);
            if (opt.expand_cross_q) {
                add_cross_pair(c.a, c.q - 1);
                add_cross_pair(c.a, c.q + 1);
            }
            if (opt.expand_cross_a) {
                add_cross_pair(c.a - 1, c.q);
                add_cross_pair(c.a + 1, c.q);
            }
        }
    }

    // 4) Downsample keyframe clouds lazily.
    std::map<int, CloudPtr> clouds;
    auto get_cloud = [&](int id) -> CloudPtr {
        auto it = clouds.find(id);
        if (it != clouds.end()) return it->second;
        CloudPtr c = kfs[id]->GetCloud();
        CloudPtr out = (c && !c->empty()) ? VoxelGrid(c, static_cast<float>(opt.voxel)) : nullptr;
        clouds[id] = out;
        return out;
    };

    // Anchor local map for cross/revisit GICP: union of a +/- anchor_map_pad
    // window transformed into anchor a's LIO frame (the same construction used
    // by loop detection's target submap).  A single keyframe cloud does not
    // cover a revisit and is therefore not a valid target for cross pairs.
    std::map<int, CloudPtr> anchor_maps;
    auto get_anchor_map = [&](int anchor) -> CloudPtr {
        auto it = anchor_maps.find(anchor);
        if (it != anchor_maps.end()) return it->second;
        CloudPtr map(new PointCloudType);
        const int pad = std::max(1, opt.anchor_map_pad);
        const int step = std::max(1, opt.anchor_map_step);
        const int start = std::max(0, anchor - pad);
        const int end = std::min(n - 1, anchor + pad);
        const SE3 Ta_inv = opt.anchor_map_use_optpose ? kfs[anchor]->GetOptPose().inverse()
                                                      : kfs[anchor]->GetLIOPose().inverse();
        for (int k = start; k <= end; k += step) {
            CloudPtr c = kfs[k]->GetCloud();
            if (!c || c->empty()) continue;
            const SE3 T_k = opt.anchor_map_use_optpose ? kfs[k]->GetOptPose() : kfs[k]->GetLIOPose();
            const SE3 T_ak = Ta_inv * T_k;
            CloudPtr ct(new PointCloudType);
            pcl::transformPointCloud(*c, *ct, T_ak.matrix());
            *map += *ct;
        }
        CloudPtr down = map->empty() ? nullptr : VoxelGrid(map, static_cast<float>(opt.voxel));
        anchor_maps[anchor] = down;
        LOG(INFO) << "LOCAL_LOOP_BA anchor_map anchor=" << anchor
                  << " frames=[" << start << "," << end << "] step=" << step
                  << " points=" << (down ? down->size() : 0);
        return down;
    };

    int gicp_ok = 0, gicp_fail = 0, gicp_conv_fail = 0;
    for (const auto& pr : gicp_pairs) {
        const int i = pr.first.first, j = pr.first.second;
        const bool cross = pr.second;
        const SE3 init_rel = kfs[i]->GetOptPose().inverse() * kfs[j]->GetOptPose();
        const CloudPtr target = cross ? get_anchor_map(i) : get_cloud(i);
        const CloudPtr source = get_cloud(j);
        GicpResult res;
        RunGicp(target, source, init_rel, opt, &res);
        if (!res.converged) {
            ++gicp_conv_fail;
            LOG(INFO) << "LOCAL_LOOP_BA gicp fail a=" << i << " q=" << j
                      << " kind=" << (cross ? "cross" : "temporal")
                      << " reason=not_converged_or_small src=" << (source ? source->size() : 0);
            continue;
        }
        const bool pass = res.inlier_ratio >= opt.gicp_min_inlier_ratio &&
                          res.median <= opt.gicp_max_median &&
                          res.inliers >= opt.gicp_min_points;
        if (!pass) {
            ++gicp_fail;
            LOG(INFO) << "LOCAL_LOOP_BA gicp reject a=" << i << " q=" << j
                      << " kind=" << (cross ? "cross" : "temporal")
                      << " inlier_ratio=" << res.inlier_ratio << " median=" << res.median
                      << " inliers=" << res.inliers
                      << " dt=" << res.trans_delta << " dr_deg=" << res.rot_delta_deg;
            continue;
        }
        const double gw = cross ? opt.w_cross_geo : opt.w_temporal_geo;
        if (gw <= 0.0) continue;
        auto e = std::make_shared<miao::EdgeSE3>();
        e->SetVertex(0, verts[i]);
        e->SetVertex(1, verts[j]);
        e->SetMeasurement(res.T_meas);
        e->SetInformation(info_loop * gw);
        auto rk = std::make_shared<miao::RobustKernelCauchy>();
        rk->SetDelta(opt.cauchy_geo);
        e->SetRobustKernel(rk);
        optimizer->AddEdge(e);
        ++gicp_ok;
        LOG(INFO) << "LOCAL_LOOP_BA gicp accept a=" << i << " q=" << j
                  << " kind=" << (cross ? "cross" : "temporal")
                  << " inlier_ratio=" << res.inlier_ratio << " median=" << res.median
                  << " inliers=" << res.inliers
                  << " dt=" << res.trans_delta << " dr_deg=" << res.rot_delta_deg
                  << " weight=" << gw;
    }
    LOG(INFO) << "LOCAL_LOOP_BA graph: vertices=" << vertex_ids.size()
              << " free=" << free_count << " boundary=" << boundary_count
              << " odom_edges=" << odom_edges << " selected_loop_edges=" << selected_loop_edges
              << " loop_factors_added=included_above gicp_pairs=" << gicp_pairs.size()
              << " gicp_ok=" << gicp_ok << " gicp_rejected=" << gicp_fail
              << " gicp_conv_fail=" << gicp_conv_fail;
    if (gicp_ok == 0) {
        LOG(WARNING) << "LOCAL_LOOP_BA skipped optimization: no accepted GICP factors";
        return false;
    }
    optimizer->InitializeOptimization();
    optimizer->SetVerbose(false);
    const int ret = optimizer->Optimize(std::max(5, opt.optimize_iters));
    const double chi2 = optimizer->ActiveChi2();
    const double robust_chi2 = optimizer->ActiveRobustChi2();
    LOG(INFO) << "LOCAL_LOOP_BA optimize: ret=" << ret << " chi2=" << chi2
              << " robust_chi2=" << robust_chi2 << " iters=" << opt.optimize_iters;

    double max_trans = 0.0, max_rot = 0.0;
    for (int id : vertex_ids) {
        if (!is_free[id]) continue;
        const SE3 updated = verts[id]->Estimate();
        (*out_poses)[id] = updated;
        changed_ids->push_back(id);
        const SE3 delta = kfs[id]->GetOptPose().inverse() * updated;
        max_trans = std::max(max_trans, delta.translation().norm());
        max_rot = std::max(max_rot, delta.so3().log().norm() * 180.0 / M_PI);
    }
    LOG(INFO) << "LOCAL_LOOP_BA done: changed=" << changed_ids->size()
              << " max_trans=" << max_trans << " m max_rot=" << max_rot << " deg";
    return true;
}

}  // namespace lightning
