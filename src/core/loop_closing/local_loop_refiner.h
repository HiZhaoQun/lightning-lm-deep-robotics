#ifndef LIGHTNING_LOCAL_LOOP_REFINER_H
#define LIGHTNING_LOCAL_LOOP_REFINER_H

#include "common/eigen_types.h"
#include "common/keyframe.h"

#include <vector>

namespace lightning {

/// One selected loop edge carried from the stage-1 final global solve.
struct LocalLoopConstraint {
    int a = -1;
    int q = -1;
    int group = -1;
    int submission_kf = -1;
    SE3 T_aq;
    double weight = 1.0;          // per-edge weight after stage-1 event normalization
    bool persistent = false;      // from persistent rejected group
    bool online_accepted = true;  // online edge was accepted before final-global re-inclusion
};

struct LocalLoopRefinerOptions {
    int anchor_pad = 15;          // anchor window pad around persistent-loop anchors
    int query_pad_before = 21;    // query window pad before earliest persistent query
    int query_pad_after = 16;     // query window pad after latest persistent query/submission
    int temporal_stride = 2;      // GICP temporal pair spacing inside each free window
    double voxel = 0.25;          // keyframe cloud voxel for GICP
    int gicp_max_iters = 25;
    double gicp_max_corr = 0.8;
    double gicp_inlier_dist = 0.45;
    double gicp_min_inlier_ratio = 0.45;
    double gicp_max_median = 0.45;
    int gicp_min_points = 50;
    bool expand_cross_q = true;   // add (a, q-1) and (a, q+1) cross GICP pairs
    bool expand_cross_a = true;   // add (a-1, q) and (a+1, q) cross GICP pairs
    int anchor_map_pad = 40;     // anchor local map +/- around loop anchor (like loop detection)
    bool continuous_loop_window = false;  // true: free = [min anchor - pad, max query + pad], no gap
    bool fix_anchor_window = false;       // true: anchor window fixed at L0112 poses, only query window free
    bool anchor_map_use_optpose = false;  // true: build anchor map from OptPose (fixed anchor mode)
    int anchor_map_step = 4;     // keyframe stride for anchor local map
    double w_odom = 1.0;
    double w_temporal_geo = 0.35;
    double w_cross_geo = 0.70;
    double w_loop = 1.0;          // online-accepted loop edge scaling
    double w_persist = 0.25;      // persistent forced-loop edge scaling (still soft)
    double cauchy_geo = 5.0;
    double cauchy_loop = 5.0;
    int optimize_iters = 40;
};

class LocalLoopRefiner {
   public:
    /// Local point-cloud BA around the persistent/rejected loop region.
    /// - input poses: current stage-1 OptPose (L0112)
    /// - persistent loop constraints determine anchor/query windows
    /// - outside S is fixed; inside S all poses are free
    /// - GICP factors use keyframe body clouds directly (target anchor cloud,
    ///   source query cloud; EdgeSE3 measurement = T_target^{-1} T_source)
    static bool Run(const std::vector<Keyframe::Ptr>& kfs,
                    const std::vector<LocalLoopConstraint>& selected_loops,
                    const LocalLoopRefinerOptions& opt,
                    std::vector<SE3>* out_poses,
                    std::vector<int>* changed_ids);
};

}  // namespace lightning

#endif  // LIGHTNING_LOCAL_LOOP_REFINER_H
