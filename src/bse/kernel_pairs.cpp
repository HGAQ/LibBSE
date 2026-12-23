#include "kernel_pairs.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace libbse
{
namespace
{

// Wrap an integer mesh coordinate into [0, kernel_axis_size).
int kernel_wrap_mesh_index(long long kernel_mesh_value, int kernel_axis_size)
{
    long long kernel_wrapped_value = kernel_mesh_value % kernel_axis_size;
    if (kernel_wrapped_value < 0) kernel_wrapped_value += kernel_axis_size;
    return static_cast<int>(kernel_wrapped_value);
}

// Linear q index of the transfer k2 - k1 between two mesh sites.
int kernel_transfer_q_index(const std::array<int, 3> &kernel_k1_site,
                            const std::array<int, 3> &kernel_k2_site,
                            const std::array<int, 3> &kernel_qmesh_shape)
{
    std::array<int, 3> kernel_q_mesh_vector{};
    for (int axis = 0; axis < 3; ++axis)
        kernel_q_mesh_vector[axis] = kernel_wrap_mesh_index(
            static_cast<long long>(kernel_k2_site[axis]) - kernel_k1_site[axis],
            kernel_qmesh_shape[axis]);
    return kernel_q_linear_index(kernel_q_mesh_vector, kernel_qmesh_shape);
}

} // namespace

int kernel_q_linear_index(const std::array<int, 3> &kernel_q_mesh_vector,
                          const std::array<int, 3> &kernel_qmesh_shape)
{
    return (kernel_q_mesh_vector[0] * kernel_qmesh_shape[1] + kernel_q_mesh_vector[1])
               * kernel_qmesh_shape[2]
           + kernel_q_mesh_vector[2];
}

KPoint kernel_q_point(int kernel_q_index, const std::array<int, 3> &kernel_qmesh_shape)
{
    const int kernel_qz = kernel_q_index % kernel_qmesh_shape[2];
    const int kernel_qy = (kernel_q_index / kernel_qmesh_shape[2]) % kernel_qmesh_shape[1];
    const int kernel_qx = kernel_q_index / (kernel_qmesh_shape[1] * kernel_qmesh_shape[2]);
    return KPoint{static_cast<double>(kernel_qx) / kernel_qmesh_shape[0],
                  static_cast<double>(kernel_qy) / kernel_qmesh_shape[1],
                  static_cast<double>(kernel_qz) / kernel_qmesh_shape[2]};
}

bool kernel_pair_is_retained(int kernel_q_index, int kernel_minus_q_index,
                             int kernel_k1, int kernel_k2)
{
    if (kernel_q_index == kernel_minus_q_index) return kernel_k1 <= kernel_k2;
    return kernel_q_index < kernel_minus_q_index;
}

std::vector<KernelPair> build_local_kernel_pairs(
    const std::vector<KPoint> &kernel_kpoints,
    const std::array<int, 3> &kernel_qmesh_shape,
    bool kernel_hermitian_half,
    int kernel_rank, int kernel_rank_count,
    unsigned long long &kernel_global_pair_count)
{
    if (kernel_qmesh_shape[0] <= 0 || kernel_qmesh_shape[1] <= 0 || kernel_qmesh_shape[2] <= 0)
        throw std::invalid_argument("q-owned k pairs need a uniform k mesh");
    if (kernel_rank < 0 || kernel_rank >= kernel_rank_count)
        throw std::invalid_argument("invalid MPI rank for the k-pair distribution");
    const std::size_t kernel_nk = kernel_kpoints.size();
    const std::size_t kernel_nq = static_cast<std::size_t>(kernel_qmesh_shape[0])
                                  * kernel_qmesh_shape[1] * kernel_qmesh_shape[2];
    if (kernel_nk != kernel_nq)
        throw std::invalid_argument("the k points do not fill the uniform mesh");

    // Integer mesh site of every k point relative to the first one; a common
    // mesh shift cancels in k2 - k1.
    std::vector<std::array<int, 3>> kernel_mesh_sites(kernel_nk);
    for (std::size_t kernel_k = 0; kernel_k < kernel_nk; ++kernel_k)
        for (int axis = 0; axis < 3; ++axis)
        {
            const double kernel_scaled_offset =
                (kernel_kpoints[kernel_k][axis] - kernel_kpoints[0][axis])
                * kernel_qmesh_shape[axis];
            kernel_mesh_sites[kernel_k][axis] = kernel_wrap_mesh_index(
                std::llround(kernel_scaled_offset), kernel_qmesh_shape[axis]);
        }

    // Linear index of -q for every q.
    std::vector<int> kernel_minus_q_indices(kernel_nq);
    for (int kernel_qx = 0; kernel_qx < kernel_qmesh_shape[0]; ++kernel_qx)
        for (int kernel_qy = 0; kernel_qy < kernel_qmesh_shape[1]; ++kernel_qy)
            for (int kernel_qz = 0; kernel_qz < kernel_qmesh_shape[2]; ++kernel_qz)
            {
                const std::array<int, 3> kernel_q_mesh_vector{kernel_qx, kernel_qy, kernel_qz};
                const std::array<int, 3> kernel_minus_q_mesh_vector{
                    kernel_wrap_mesh_index(-kernel_qx, kernel_qmesh_shape[0]),
                    kernel_wrap_mesh_index(-kernel_qy, kernel_qmesh_shape[1]),
                    kernel_wrap_mesh_index(-kernel_qz, kernel_qmesh_shape[2])};
                kernel_minus_q_indices[static_cast<std::size_t>(kernel_q_linear_index(
                    kernel_q_mesh_vector, kernel_qmesh_shape))] =
                    kernel_q_linear_index(kernel_minus_q_mesh_vector, kernel_qmesh_shape);
            }

    // Pass 1: number of pairs of every q.
    std::vector<unsigned long long> kernel_q_pair_counts(kernel_nq, 0);
    for (std::size_t kernel_k1 = 0; kernel_k1 < kernel_nk; ++kernel_k1)
        for (std::size_t kernel_k2 = 0; kernel_k2 < kernel_nk; ++kernel_k2)
        {
            const int kernel_q_index = kernel_transfer_q_index(
                kernel_mesh_sites[kernel_k1], kernel_mesh_sites[kernel_k2], kernel_qmesh_shape);
            if (kernel_hermitian_half
                && !kernel_pair_is_retained(
                       kernel_q_index,
                       kernel_minus_q_indices[static_cast<std::size_t>(kernel_q_index)],
                       static_cast<int>(kernel_k1), static_cast<int>(kernel_k2)))
                continue;
            ++kernel_q_pair_counts[static_cast<std::size_t>(kernel_q_index)];
        }

    // Position of the first pair of every q in the global (q, k1) order.
    std::vector<unsigned long long> kernel_q_pair_cursors(kernel_nq, 0);
    unsigned long long kernel_pair_total = 0;
    for (std::size_t kernel_q = 0; kernel_q < kernel_nq; ++kernel_q)
    {
        kernel_q_pair_cursors[kernel_q] = kernel_pair_total;
        kernel_pair_total += kernel_q_pair_counts[kernel_q];
    }
    kernel_global_pair_count = kernel_pair_total;

    // Slice of this rank: positions [begin, end) of the global order.
    const unsigned long long kernel_slice_begin =
        kernel_pair_total * static_cast<unsigned long long>(kernel_rank)
        / static_cast<unsigned long long>(kernel_rank_count);
    const unsigned long long kernel_slice_end =
        kernel_pair_total * static_cast<unsigned long long>(kernel_rank + 1)
        / static_cast<unsigned long long>(kernel_rank_count);

    // Pass 2: k1 ascends in the outer loop, so within one q the positions
    // follow k1; keep the pairs whose position falls into this rank's slice.
    std::vector<KernelPair> kernel_local_pairs(
        static_cast<std::size_t>(kernel_slice_end - kernel_slice_begin));
    for (std::size_t kernel_k1 = 0; kernel_k1 < kernel_nk; ++kernel_k1)
        for (std::size_t kernel_k2 = 0; kernel_k2 < kernel_nk; ++kernel_k2)
        {
            const int kernel_q_index = kernel_transfer_q_index(
                kernel_mesh_sites[kernel_k1], kernel_mesh_sites[kernel_k2], kernel_qmesh_shape);
            if (kernel_hermitian_half
                && !kernel_pair_is_retained(
                       kernel_q_index,
                       kernel_minus_q_indices[static_cast<std::size_t>(kernel_q_index)],
                       static_cast<int>(kernel_k1), static_cast<int>(kernel_k2)))
                continue;
            const unsigned long long kernel_pair_position =
                kernel_q_pair_cursors[static_cast<std::size_t>(kernel_q_index)]++;
            if (kernel_pair_position < kernel_slice_begin
                || kernel_pair_position >= kernel_slice_end)
                continue;
            kernel_local_pairs[static_cast<std::size_t>(
                kernel_pair_position - kernel_slice_begin)] = KernelPair{
                kernel_q_index, static_cast<int>(kernel_k1), static_cast<int>(kernel_k2)};
        }
    return kernel_local_pairs;
}

} // namespace libbse
