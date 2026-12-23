#pragma once

#include "bse_types.h"

#include <array>
#include <vector>

namespace libbse
{

// One screened-kernel k pair (k1, k2) with its transfer q = k2 - k1 on the
// uniform fine mesh. kernel_q_index is the linear index of q on that mesh.
struct KernelPair
{
    int kernel_q_index;
    int kernel_k1;
    int kernel_k2;
};

// Linear index (qx * ny + qy) * nz + qz of an integer mesh vector.
int kernel_q_linear_index(const std::array<int, 3> &kernel_q_mesh_vector,
                          const std::array<int, 3> &kernel_qmesh_shape);

// Fractional coordinates {qx/nx, qy/ny, qz/nz} of a linear q index; the same
// representation as canonical_uniform_q().
KPoint kernel_q_point(int kernel_q_index, const std::array<int, 3> &kernel_qmesh_shape);

// True if the k pair is computed explicitly when A(k2,k1) = A(k1,k2)^H is
// used to fill the partner block:
//   q != -q : keep the pair whose q has the smaller linear index than -q;
//   q == -q : keep k1 <= k2 (the pair and its partner share the same q).
// With this rule W(q) is needed for only one member of every {q, -q}.
bool kernel_pair_is_retained(int kernel_q_index, int kernel_minus_q_index,
                             int kernel_k1, int kernel_k2);

// Rank-local screened k pairs with "q ownership".
// All k pairs (all nk^2, or the retained half when kernel_hermitian_half is
// set) are ordered by (q, k1) and cut into kernel_rank_count contiguous
// slices of equal length; the result is slice kernel_rank. Pairs of one q are
// therefore held by one rank (two at a slice boundary), so each W(q) is built
// about once in the whole job, and every rank gets the same number of pairs.
// kernel_global_pair_count returns the number of pairs of all ranks.
// The k points must form a complete uniform mesh of shape kernel_qmesh_shape.
std::vector<KernelPair> build_local_kernel_pairs(
    const std::vector<KPoint> &kernel_kpoints,
    const std::array<int, 3> &kernel_qmesh_shape,
    bool kernel_hermitian_half,
    int kernel_rank, int kernel_rank_count,
    unsigned long long &kernel_global_pair_count);

} // namespace libbse
