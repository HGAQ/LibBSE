// Node-shared W(R) store: the Fourier sum to a transfer q must give the same
// W(q) by the two-step sum (partial sums over two axes, then the third axis)
// and by the one-pass sum over all cells, and both must match a plain
// reference sum written out here.
#include "bse/screened_cells.h"

#include <RI/global/Tensor.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

// BvK periods of the test: one odd axis and two even axes, so that the
// boundary cell R = -n/2 (mean phase with boundary averaging) is covered.
const std::array<int, 3> store_test_period{3, 4, 2};
// Auxiliary functions of the two test atoms.
const std::size_t store_test_auxiliary_counts[2] = {3, 2};
const std::size_t store_test_auxiliary_offsets[2] = {0, 3};
const std::size_t store_test_auxiliary_total = 5;

// Test value W_{PQ}(R) for global auxiliary indices P, Q and a centred cell.
libbse::Complex store_test_value(std::size_t store_row, std::size_t store_column,
                                 const libbse::Cell &store_cell)
{
    const double store_cell_part =
        0.3 * store_cell[0] - 0.2 * store_cell[1] + 0.7 * store_cell[2];
    return libbse::Complex(
        1.0 + 0.1 * static_cast<double>(store_row) - 0.05 * static_cast<double>(store_column)
            + store_cell_part,
        0.02 * static_cast<double>(store_row * 5 + store_column) - 0.4 * store_cell_part);
}

// Centred cell coordinate R = c - n/2 of index c on an axis of period n.
int store_test_cell_coordinate(std::size_t store_cell_index, int store_axis_period)
{
    return static_cast<int>(store_cell_index) - store_axis_period / 2;
}

// Phase factor of one axis: exp(i 2 pi q R); with boundary averaging the
// cell R = -n/2 of an even axis takes cos(2 pi q R).
libbse::Complex store_test_phase(double store_q_fraction, int store_cell_coordinate,
                                 int store_axis_period, bool store_average_boundary)
{
    const double store_angle =
        2.0 * M_PI * store_q_fraction * static_cast<double>(store_cell_coordinate);
    const bool store_is_boundary =
        store_axis_period % 2 == 0 && store_cell_coordinate == -(store_axis_period / 2);
    if (store_average_boundary && store_is_boundary)
        return libbse::Complex(std::cos(store_angle), 0.0);
    return libbse::Complex(std::cos(store_angle), std::sin(store_angle));
}

// Reference: W_{PQ}(q) = sum_R f1 f2 f3 W_{PQ}(R), element by element.
std::vector<libbse::Complex> build_store_test_reference(const libbse::KPoint &store_q,
                                                        bool store_average_boundary)
{
    std::vector<libbse::Complex> store_reference(
        store_test_auxiliary_total * store_test_auxiliary_total, libbse::Complex(0.0, 0.0));
    for (std::size_t c1 = 0; c1 < static_cast<std::size_t>(store_test_period[0]); ++c1)
    {
        for (std::size_t c2 = 0; c2 < static_cast<std::size_t>(store_test_period[1]); ++c2)
        {
            for (std::size_t c3 = 0; c3 < static_cast<std::size_t>(store_test_period[2]); ++c3)
            {
                const libbse::Cell store_cell{
                    store_test_cell_coordinate(c1, store_test_period[0]),
                    store_test_cell_coordinate(c2, store_test_period[1]),
                    store_test_cell_coordinate(c3, store_test_period[2])};
                const libbse::Complex store_factor =
                    store_test_phase(store_q[0], store_cell[0], store_test_period[0],
                                     store_average_boundary)
                    * store_test_phase(store_q[1], store_cell[1], store_test_period[1],
                                       store_average_boundary)
                    * store_test_phase(store_q[2], store_cell[2], store_test_period[2],
                                       store_average_boundary);
                for (std::size_t store_row = 0; store_row < store_test_auxiliary_total;
                     ++store_row)
                    for (std::size_t store_column = 0;
                         store_column < store_test_auxiliary_total; ++store_column)
                        store_reference[store_row * store_test_auxiliary_total + store_column] +=
                            store_factor * store_test_value(store_row, store_column, store_cell);
            }
        }
    }
    return store_reference;
}

// Largest |a - b| over two arrays of equal length.
double largest_store_test_difference(const std::vector<libbse::Complex> &store_first,
                                     const std::vector<libbse::Complex> &store_second)
{
    if (store_first.size() != store_second.size())
        throw std::runtime_error("W(q) arrays of different size");
    double store_largest = 0.0;
    for (std::size_t store_index = 0; store_index < store_first.size(); ++store_index)
        store_largest =
            std::max(store_largest, std::abs(store_first[store_index] - store_second[store_index]));
    return store_largest;
}

void run_screened_cell_store_test()
{
    int store_test_rank = 0;
    int store_test_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &store_test_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &store_test_size);

    libbse::ScreenedCellStore store_test_cells;
    const std::vector<std::size_t> store_atom_auxiliary_counts(
        store_test_auxiliary_counts, store_test_auxiliary_counts + 2);
    store_test_cells.allocate(MPI_COMM_WORLD, store_test_period, store_atom_auxiliary_counts);
    store_test_cells.zero_local_share();
    store_test_cells.wait_for_node();

    // Every (I, J, R) block is written by one rank; the cells are given as
    // periodic images (shifted by one period) to exercise the folding.
    std::size_t store_block_number = 0;
    for (std::size_t c1 = 0; c1 < static_cast<std::size_t>(store_test_period[0]); ++c1)
    {
        for (std::size_t c2 = 0; c2 < static_cast<std::size_t>(store_test_period[1]); ++c2)
        {
            for (std::size_t c3 = 0; c3 < static_cast<std::size_t>(store_test_period[2]); ++c3)
            {
                const libbse::Cell store_cell{
                    store_test_cell_coordinate(c1, store_test_period[0]),
                    store_test_cell_coordinate(c2, store_test_period[1]),
                    store_test_cell_coordinate(c3, store_test_period[2])};
                for (int store_iat = 0; store_iat < 2; ++store_iat)
                {
                    for (int store_jat = 0; store_jat < 2; ++store_jat)
                    {
                        const bool store_block_is_local =
                            store_block_number % static_cast<std::size_t>(store_test_size)
                            == static_cast<std::size_t>(store_test_rank);
                        ++store_block_number;
                        if (!store_block_is_local) continue;
                        const std::size_t store_block_rows = store_test_auxiliary_counts[store_iat];
                        const std::size_t store_block_columns =
                            store_test_auxiliary_counts[store_jat];
                        RI::Tensor<libbse::Complex> store_pair_block(
                            {store_block_rows, store_block_columns});
                        for (std::size_t store_row = 0; store_row < store_block_rows; ++store_row)
                            for (std::size_t store_column = 0;
                                 store_column < store_block_columns; ++store_column)
                                store_pair_block(store_row, store_column) = store_test_value(
                                    store_test_auxiliary_offsets[store_iat] + store_row,
                                    store_test_auxiliary_offsets[store_jat] + store_column,
                                    store_cell);
                        const libbse::Cell store_image_cell{
                            store_cell[0] + store_test_period[0],
                            store_cell[1] - store_test_period[1],
                            store_cell[2] + 2 * store_test_period[2]};
                        store_test_cells.store_pair_block(store_iat, store_jat, store_image_cell,
                                                          store_pair_block);
                    }
                }
            }
        }
    }
    store_test_cells.wait_for_node();

    const libbse::KPoint store_test_q_points[4] = {
        {0.0, 0.0, 0.0}, {1.0 / 3.0, 0.25, 0.5}, {0.125, -0.375, 0.25}, {-0.2, 0.7, 0.05}};
    std::vector<libbse::Complex> store_axis_sums;
    std::vector<libbse::Complex> store_two_step_q;
    std::vector<libbse::Complex> store_direct_q;
    for (int store_average = 0; store_average < 2; ++store_average)
    {
        const bool store_average_boundary = store_average == 1;
        for (const libbse::KPoint &store_q : store_test_q_points)
        {
            // Two-step sum: S(q1, q2; R3), then W(q) = sum_{R3} f3 S.
            store_test_cells.build_axis_sums(store_q[0], store_q[1], store_average_boundary,
                                             store_axis_sums);
            store_test_cells.build_interaction_q(store_q[2], store_average_boundary,
                                                 store_axis_sums, store_two_step_q);
            // One-pass sum over all cells.
            store_test_cells.build_interaction_q_direct(store_q[0], store_q[1], store_q[2],
                                                        store_average_boundary, store_direct_q);
            const std::vector<libbse::Complex> store_reference =
                build_store_test_reference(store_q, store_average_boundary);
            const double store_two_step_error =
                largest_store_test_difference(store_two_step_q, store_reference);
            const double store_direct_error =
                largest_store_test_difference(store_direct_q, store_reference);
            if (store_two_step_error > 1.0e-12 || store_direct_error > 1.0e-12)
                throw std::runtime_error(
                    "W(q) differs from the reference sum: two-step "
                    + std::to_string(store_two_step_error) + ", one-pass "
                    + std::to_string(store_direct_error));
        }
    }
    store_test_cells.release();
}

} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int store_test_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &store_test_rank);
    int store_test_status = 0;
    try
    {
        run_screened_cell_store_test();
    }
    catch (const std::exception &store_test_error)
    {
        std::cerr << "test_screened_cell_store failed on rank " << store_test_rank << ": "
                  << store_test_error.what() << std::endl;
        store_test_status = 1;
    }
    if (store_test_status != 0) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Finalize();
    if (store_test_rank == 0) std::cout << "test_screened_cell_store passed\n";
    return 0;
}
