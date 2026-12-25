//
// Created by xiang on 25-3-12.
//

#ifndef LIGHTNING_LOOP_CANDIDATE_H
#define LIGHTNING_LOOP_CANDIDATE_H

#include "common/eigen_types.h"

namespace lightning {

/**
 * 回环检测候选帧
 */
struct LoopCandidate {
    LoopCandidate() {}
    LoopCandidate(uint64_t id1, uint64_t id2) : idx1_(id1), idx2_(id2) {}

    uint64_t idx1_ = 0;
    uint64_t idx2_ = 0;
    SE3 Tij_;

    double ndt_score_ = 0.0;
    // Surface-support verification (best1223-style): query cloud at the final
    // NDT pose vs target nearest-neighbour distances (0.30m voxel, 0.40m inlier).
    double overlap_ = 0.0;
    double surface_median_ = 0.0;
    int surface_inliers_ = 0;
    bool surface_pass_ = false;
};

}  // namespace lightning

#endif  // LIGHTNING_LOOP_CANDIDATE_H
