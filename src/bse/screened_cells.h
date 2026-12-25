#pragma once

#include "bse_types.h"
#include "utils/node_shared_array.h"

#include <RI/global/Tensor.h>

#include <mpi.h>

#include <array>
#include <cstddef>
#include <vector>

namespace libbse
{

// Also used for bare V(R), with the SCF period and its own window.
// Screened interaction W_{PQ}(R) of ALL auxiliary functions (all atoms) on
// the BvK cells, stored once per compute node (MPI shared memory).
//
// Cells are the centred cells used by LibRI (cell % period): on an axis of
// period n the cell coordinate runs over R = -(n/2) ... (n-1)/2, and
// c = R + n/2 is its index. Layout (row major):
//   screened_cell_values[(c1 * n2 + c2) * n3 + c3][P][Q] = W_{PQ}(R1, R2, R3)
// with P, Q the auxiliary functions of all atoms in atom order.
//
// Fourier interpolation to a transfer q (fractional q1, q2, q3):
//   W_{PQ}(q) = sum_R f1(q1, R1) f2(q2, R2) f3(q3, R3) W_{PQ}(R)
//   f_a(q, R) = exp(i 2 pi q R)
// With boundary averaging, the cell R = -n/2 of an even axis stands for the
// two images -n/2 and +n/2 and takes their mean phase f_a = cos(2 pi q R)
// (w_boundary_phase_delta). The sum is done in two steps, because the k
// pairs of a rank are ordered by q and neighbours share (q1, q2):
//   S_{PQ}(q1, q2; R3) = sum_{R1 R2} f1 f2 W_{PQ}(R)       (build_axis_sums)
//   W_{PQ}(q)          = sum_{R3} f3 S_{PQ}(q1, q2; R3)    (build_interaction_q)
class ScreenedCellStore
{
public:
    // Collective over screened_comm. The values are not initialized.
    void allocate(MPI_Comm screened_comm, const std::array<int, 3> &screened_period,
                  const std::vector<std::size_t> &screened_atom_auxiliary_counts,
                  const char *label = "screened_cell_values");
    // Collective over the ranks of one node.
    void release();
    bool allocated() const { return screened_cell_values_.allocated(); }

    // Zero this rank's share of the values. Every rank of the node calls it,
    // then wait_for_node(), before the first store_pair_block().
    void zero_local_share();
    // Copy the atom-pair block W_{IJ}(R) (row major, n_I x n_J); R may be any
    // periodic image of its centred cell. Each block is written by one rank.
    void store_pair_block(int screened_iat, int screened_jat, const Cell &screened_cell,
                          const RI::Tensor<Complex> &screened_pair_block);
    // Disjoint contiguous auxiliary rows, in row-major layout. Intended
    // for producers whose distribution is independent of the atom sizes.
    void store_rows(const Cell &cell, std::size_t first, std::size_t count, const Complex *values);
    int node_rank() const { return screened_cell_values_.node_rank(); }
    int node_size() const { return screened_cell_values_.node_size(); }
    // Wait until every rank of the node has finished its writes.
    void wait_for_node() const;

    // (S + S^T) / 2 of the real part of the on-site block S = W_mu,mu(R = 0),
    // row-major. All writes to the store must be finished.
    std::vector<double> onsite_interaction(std::size_t screened_atom) const;
    // Go over to the smaller auxiliary basis of AuxiliaryCompression:
    //   W_ab(R) = sum_PQ B_mu(P, a) W_PQ(R) B_nu(Q, b)
    // In place; collective over the ranks of one node.
    void compress_auxiliary(const std::vector<std::size_t> &compressed_auxiliary_counts,
                            const std::vector<std::vector<double>> &compression_vectors);

    std::size_t auxiliary_total() const { return screened_auxiliary_total_; }
    // Bytes of the buffer filled by build_axis_sums().
    std::size_t axis_sum_bytes() const;

    // screened_axis_sums[c3][P][Q] = sum_{R1 R2} f1(q1, R1) f2(q2, R2) W_{PQ}(R)
    void build_axis_sums(double screened_q1, double screened_q2,
                         bool screened_average_boundary,
                         std::vector<Complex> &screened_axis_sums) const;
    // screened_interaction_q[P][Q] = sum_{R3} f3(q3, R3) screened_axis_sums[c3][P][Q]
    void build_interaction_q(double screened_q3, bool screened_average_boundary,
                             const std::vector<Complex> &screened_axis_sums,
                             std::vector<Complex> &screened_interaction_q) const;
    // screened_interaction_q[P][Q] = sum_R f1(q1, R1) f2(q2, R2) f3(q3, R3) W_{PQ}(R)
    // in one pass over all cells, without the buffer of build_axis_sums().
    // For a large auxiliary basis, where that buffer (n3 matrices per rank)
    // costs more memory than the repeated pass costs time.
    void build_interaction_q_direct(double screened_q1, double screened_q2,
                                    double screened_q3, bool screened_average_boundary,
                                    std::vector<Complex> &screened_interaction_q) const;

private:
    Complex *cell_data(const Cell &cell);
    NodeSharedComplexArray screened_cell_values_;
    std::array<int, 3> screened_period_{0, 0, 0};
    std::vector<std::size_t> screened_atom_auxiliary_counts_;
    std::vector<std::size_t> screened_atom_auxiliary_offsets_;
    std::size_t screened_auxiliary_total_ = 0;
    // Values from one cell to the next; larger than the matrix of one cell
    // after compress_auxiliary().
    std::size_t screened_cell_stride_ = 0;
};

} // namespace libbse
