#include "screened_cells.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace libbse
{
namespace
{

// Rows of W handled together by one thread: a piece of 32 rows of one cell
// is a contiguous stream, and the target piece stays in the thread's cache.
constexpr std::size_t screened_rows_per_piece = 32;

// Index c = R + n/2 of the centred image R in -(n/2) ... (n-1)/2 of a cell
// coordinate on an axis of period n (the LibRI convention cell % period).
std::size_t centred_cell_index(int screened_cell_coordinate, int screened_axis_period)
{
    int screened_wrapped =
        ((screened_cell_coordinate % screened_axis_period) + screened_axis_period)
        % screened_axis_period;
    if (screened_wrapped > (screened_axis_period - 1) / 2)
        screened_wrapped -= screened_axis_period;
    return static_cast<std::size_t>(screened_wrapped + screened_axis_period / 2);
}

// Phase factors f(q, R) of all centred cells of one axis:
//   f(q, R) = exp(i 2 pi q R)
// and, with boundary averaging on an even axis, the cell R = -n/2 takes the
// mean phase of its two images: f(q, -n/2) = cos(2 pi q n/2).
std::vector<Complex> build_axis_phase_factors(double screened_q_fraction,
                                              int screened_axis_period,
                                              bool screened_average_boundary)
{
    std::vector<Complex> screened_axis_factors(
        static_cast<std::size_t>(screened_axis_period));
    for (int screened_index = 0; screened_index < screened_axis_period; ++screened_index)
    {
        const int screened_cell_coordinate = screened_index - screened_axis_period / 2;
        const double screened_angle =
            2.0 * M_PI * screened_q_fraction * static_cast<double>(screened_cell_coordinate);
        const bool screened_is_boundary =
            screened_axis_period % 2 == 0
            && screened_cell_coordinate == -(screened_axis_period / 2);
        if (screened_average_boundary && screened_is_boundary)
            screened_axis_factors[static_cast<std::size_t>(screened_index)] =
                Complex(std::cos(screened_angle), 0.0);
        else
            screened_axis_factors[static_cast<std::size_t>(screened_index)] =
                Complex(std::cos(screened_angle), std::sin(screened_angle));
    }
    return screened_axis_factors;
}

// screened_target[e] += screened_factor * screened_source[e], written with
// real numbers so that the loop vectorizes.
void add_scaled_complex_values(const Complex screened_factor,
                               const Complex *screened_source,
                               std::size_t screened_value_count,
                               Complex *screened_target)
{
    const double screened_factor_real = screened_factor.real();
    const double screened_factor_imag = screened_factor.imag();
    // std::complex<double> is stored as {real, imag}.
    const double *screened_source_parts = reinterpret_cast<const double *>(screened_source);
    double *screened_target_parts = reinterpret_cast<double *>(screened_target);
    for (std::size_t screened_value = 0; screened_value < screened_value_count;
         ++screened_value)
    {
        const double screened_source_real = screened_source_parts[2 * screened_value];
        const double screened_source_imag = screened_source_parts[2 * screened_value + 1];
        // (fr + i fi) (sr + i si) = (fr sr - fi si) + i (fr si + fi sr)
        screened_target_parts[2 * screened_value] +=
            screened_factor_real * screened_source_real
            - screened_factor_imag * screened_source_imag;
        screened_target_parts[2 * screened_value + 1] +=
            screened_factor_real * screened_source_imag
            + screened_factor_imag * screened_source_real;
    }
}

} // namespace

void ScreenedCellStore::allocate(
    MPI_Comm screened_comm, const std::array<int, 3> &screened_period,
    const std::vector<std::size_t> &screened_atom_auxiliary_counts)
{
    for (int axis = 0; axis < 3; ++axis)
        if (screened_period[axis] <= 0)
            throw std::invalid_argument("the W(R) store needs a positive BvK period");
    screened_period_ = screened_period;
    screened_atom_auxiliary_counts_ = screened_atom_auxiliary_counts;
    screened_atom_auxiliary_offsets_.clear();
    screened_auxiliary_total_ = 0;
    for (const std::size_t screened_atom_auxiliary_count : screened_atom_auxiliary_counts_)
    {
        screened_atom_auxiliary_offsets_.push_back(screened_auxiliary_total_);
        screened_auxiliary_total_ += screened_atom_auxiliary_count;
    }
    const std::size_t screened_cell_count =
        static_cast<std::size_t>(screened_period_[0])
        * static_cast<std::size_t>(screened_period_[1])
        * static_cast<std::size_t>(screened_period_[2]);
    screened_cell_values_.allocate(
        screened_comm,
        screened_cell_count * screened_auxiliary_total_ * screened_auxiliary_total_,
        "screened_cell_values");
}

void ScreenedCellStore::release()
{
    screened_cell_values_.release();
}

void ScreenedCellStore::zero_local_share()
{
    // Node rank r of m zeroes the values [size * r / m, size * (r + 1) / m).
    const unsigned long long screened_value_count = screened_cell_values_.size();
    const unsigned long long screened_node_rank =
        static_cast<unsigned long long>(screened_cell_values_.node_rank());
    const unsigned long long screened_node_size =
        static_cast<unsigned long long>(screened_cell_values_.node_size());
    const long long screened_zero_begin = static_cast<long long>(
        screened_value_count / screened_node_size * screened_node_rank
        + screened_value_count % screened_node_size * screened_node_rank
              / screened_node_size);
    const long long screened_zero_end = static_cast<long long>(
        screened_value_count / screened_node_size * (screened_node_rank + 1)
        + screened_value_count % screened_node_size * (screened_node_rank + 1)
              / screened_node_size);
    Complex *screened_values = screened_cell_values_.data();
#pragma omp parallel for schedule(static)
    for (long long screened_value = screened_zero_begin; screened_value < screened_zero_end;
         ++screened_value)
        screened_values[screened_value] = Complex(0.0, 0.0);
}

void ScreenedCellStore::store_pair_block(int screened_iat, int screened_jat,
                                         const Cell &screened_cell,
                                         const RI::Tensor<Complex> &screened_pair_block)
{
    if (screened_iat < 0
        || static_cast<std::size_t>(screened_iat) >= screened_atom_auxiliary_counts_.size()
        || screened_jat < 0
        || static_cast<std::size_t>(screened_jat) >= screened_atom_auxiliary_counts_.size())
        throw std::out_of_range("W(R) block of an unknown atom");
    const std::size_t screened_block_rows =
        screened_atom_auxiliary_counts_[static_cast<std::size_t>(screened_iat)];
    const std::size_t screened_block_columns =
        screened_atom_auxiliary_counts_[static_cast<std::size_t>(screened_jat)];
    if (screened_pair_block.shape.size() != 2
        || screened_pair_block.shape[0] != screened_block_rows
        || screened_pair_block.shape[1] != screened_block_columns)
        throw std::runtime_error(
            "W(R) block of atoms " + std::to_string(screened_iat) + ", "
            + std::to_string(screened_jat)
            + " does not match the auxiliary sizes of its atoms");

    // cell index = (c1 * n2 + c2) * n3 + c3 of the centred image of R
    const std::size_t screened_cell_index =
        (centred_cell_index(screened_cell[0], screened_period_[0])
             * static_cast<std::size_t>(screened_period_[1])
         + centred_cell_index(screened_cell[1], screened_period_[1]))
            * static_cast<std::size_t>(screened_period_[2])
        + centred_cell_index(screened_cell[2], screened_period_[2]);
    const std::size_t screened_row_offset =
        screened_atom_auxiliary_offsets_[static_cast<std::size_t>(screened_iat)];
    const std::size_t screened_column_offset =
        screened_atom_auxiliary_offsets_[static_cast<std::size_t>(screened_jat)];
    Complex *screened_cell_matrix =
        screened_cell_values_.data()
        + screened_cell_index * screened_auxiliary_total_ * screened_auxiliary_total_;
    const Complex *screened_block_values = screened_pair_block.ptr();
    for (std::size_t screened_row = 0; screened_row < screened_block_rows; ++screened_row)
        std::copy(screened_block_values + screened_row * screened_block_columns,
                  screened_block_values + (screened_row + 1) * screened_block_columns,
                  screened_cell_matrix
                      + (screened_row_offset + screened_row) * screened_auxiliary_total_
                      + screened_column_offset);
}

void ScreenedCellStore::wait_for_node() const
{
    MPI_Barrier(screened_cell_values_.node_comm());
}

std::size_t ScreenedCellStore::axis_sum_bytes() const
{
    return static_cast<std::size_t>(screened_period_[2]) * screened_auxiliary_total_
           * screened_auxiliary_total_ * sizeof(Complex);
}

void ScreenedCellStore::build_axis_sums(double screened_q1, double screened_q2,
                                        bool screened_average_boundary,
                                        std::vector<Complex> &screened_axis_sums) const
{
    const std::size_t screened_n1 = static_cast<std::size_t>(screened_period_[0]);
    const std::size_t screened_n2 = static_cast<std::size_t>(screened_period_[1]);
    const std::size_t screened_n3 = static_cast<std::size_t>(screened_period_[2]);
    const std::size_t screened_matrix_size =
        screened_auxiliary_total_ * screened_auxiliary_total_;
    screened_axis_sums.resize(screened_n3 * screened_matrix_size);

    const std::vector<Complex> screened_axis1_factors = build_axis_phase_factors(
        screened_q1, screened_period_[0], screened_average_boundary);
    const std::vector<Complex> screened_axis2_factors = build_axis_phase_factors(
        screened_q2, screened_period_[1], screened_average_boundary);
    const Complex *screened_values = screened_cell_values_.data();
    Complex *screened_sum_values = screened_axis_sums.data();
    const long long screened_piece_count = static_cast<long long>(
        (screened_auxiliary_total_ + screened_rows_per_piece - 1) / screened_rows_per_piece);

#pragma omp parallel for schedule(static)
    for (long long screened_piece = 0; screened_piece < screened_piece_count; ++screened_piece)
    {
        const std::size_t screened_row_begin =
            static_cast<std::size_t>(screened_piece) * screened_rows_per_piece;
        const std::size_t screened_row_end = std::min(
            screened_row_begin + screened_rows_per_piece, screened_auxiliary_total_);
        const std::size_t screened_piece_offset = screened_row_begin * screened_auxiliary_total_;
        const std::size_t screened_piece_values =
            (screened_row_end - screened_row_begin) * screened_auxiliary_total_;
        for (std::size_t c3 = 0; c3 < screened_n3; ++c3)
        {
            Complex *screened_target =
                screened_sum_values + c3 * screened_matrix_size + screened_piece_offset;
            std::fill(screened_target, screened_target + screened_piece_values,
                      Complex(0.0, 0.0));
            for (std::size_t c1 = 0; c1 < screened_n1; ++c1)
            {
                for (std::size_t c2 = 0; c2 < screened_n2; ++c2)
                {
                    // S(q1, q2; R3) += f1(q1, R1) f2(q2, R2) W(R1, R2, R3)
                    const Complex screened_factor =
                        screened_axis1_factors[c1] * screened_axis2_factors[c2];
                    const Complex *screened_source =
                        screened_values
                        + ((c1 * screened_n2 + c2) * screened_n3 + c3) * screened_matrix_size
                        + screened_piece_offset;
                    add_scaled_complex_values(screened_factor, screened_source,
                                              screened_piece_values, screened_target);
                }
            }
        }
    }
}

void ScreenedCellStore::build_interaction_q(
    double screened_q3, bool screened_average_boundary,
    const std::vector<Complex> &screened_axis_sums,
    std::vector<Complex> &screened_interaction_q) const
{
    const std::size_t screened_n3 = static_cast<std::size_t>(screened_period_[2]);
    const std::size_t screened_matrix_size =
        screened_auxiliary_total_ * screened_auxiliary_total_;
    if (screened_axis_sums.size() != screened_n3 * screened_matrix_size)
        throw std::invalid_argument("the partial W(q) sums have the wrong size");
    screened_interaction_q.resize(screened_matrix_size);

    const std::vector<Complex> screened_axis3_factors = build_axis_phase_factors(
        screened_q3, screened_period_[2], screened_average_boundary);
    const Complex *screened_sum_values = screened_axis_sums.data();
    Complex *screened_q_values = screened_interaction_q.data();
    const long long screened_piece_count = static_cast<long long>(
        (screened_auxiliary_total_ + screened_rows_per_piece - 1) / screened_rows_per_piece);

#pragma omp parallel for schedule(static)
    for (long long screened_piece = 0; screened_piece < screened_piece_count; ++screened_piece)
    {
        const std::size_t screened_row_begin =
            static_cast<std::size_t>(screened_piece) * screened_rows_per_piece;
        const std::size_t screened_row_end = std::min(
            screened_row_begin + screened_rows_per_piece, screened_auxiliary_total_);
        const std::size_t screened_piece_offset = screened_row_begin * screened_auxiliary_total_;
        const std::size_t screened_piece_values =
            (screened_row_end - screened_row_begin) * screened_auxiliary_total_;
        Complex *screened_target = screened_q_values + screened_piece_offset;
        std::fill(screened_target, screened_target + screened_piece_values, Complex(0.0, 0.0));
        for (std::size_t c3 = 0; c3 < screened_n3; ++c3)
        {
            // W(q) += f3(q3, R3) S(q1, q2; R3)
            add_scaled_complex_values(
                screened_axis3_factors[c3],
                screened_sum_values + c3 * screened_matrix_size + screened_piece_offset,
                screened_piece_values, screened_target);
        }
    }
}

void ScreenedCellStore::build_interaction_q_direct(
    double screened_q1, double screened_q2, double screened_q3,
    bool screened_average_boundary, std::vector<Complex> &screened_interaction_q) const
{
    const std::size_t screened_n1 = static_cast<std::size_t>(screened_period_[0]);
    const std::size_t screened_n2 = static_cast<std::size_t>(screened_period_[1]);
    const std::size_t screened_n3 = static_cast<std::size_t>(screened_period_[2]);
    const std::size_t screened_matrix_size =
        screened_auxiliary_total_ * screened_auxiliary_total_;
    screened_interaction_q.resize(screened_matrix_size);

    const std::vector<Complex> screened_axis1_factors = build_axis_phase_factors(
        screened_q1, screened_period_[0], screened_average_boundary);
    const std::vector<Complex> screened_axis2_factors = build_axis_phase_factors(
        screened_q2, screened_period_[1], screened_average_boundary);
    const std::vector<Complex> screened_axis3_factors = build_axis_phase_factors(
        screened_q3, screened_period_[2], screened_average_boundary);
    const Complex *screened_values = screened_cell_values_.data();
    Complex *screened_q_values = screened_interaction_q.data();
    const long long screened_piece_count = static_cast<long long>(
        (screened_auxiliary_total_ + screened_rows_per_piece - 1) / screened_rows_per_piece);

#pragma omp parallel for schedule(static)
    for (long long screened_piece = 0; screened_piece < screened_piece_count; ++screened_piece)
    {
        const std::size_t screened_row_begin =
            static_cast<std::size_t>(screened_piece) * screened_rows_per_piece;
        const std::size_t screened_row_end = std::min(
            screened_row_begin + screened_rows_per_piece, screened_auxiliary_total_);
        const std::size_t screened_piece_offset = screened_row_begin * screened_auxiliary_total_;
        const std::size_t screened_piece_values =
            (screened_row_end - screened_row_begin) * screened_auxiliary_total_;
        Complex *screened_target = screened_q_values + screened_piece_offset;
        std::fill(screened_target, screened_target + screened_piece_values, Complex(0.0, 0.0));
        for (std::size_t c1 = 0; c1 < screened_n1; ++c1)
        {
            for (std::size_t c2 = 0; c2 < screened_n2; ++c2)
            {
                const Complex screened_plane_factor =
                    screened_axis1_factors[c1] * screened_axis2_factors[c2];
                for (std::size_t c3 = 0; c3 < screened_n3; ++c3)
                {
                    // W(q) += f1(q1, R1) f2(q2, R2) f3(q3, R3) W(R1, R2, R3)
                    const Complex *screened_source =
                        screened_values
                        + ((c1 * screened_n2 + c2) * screened_n3 + c3) * screened_matrix_size
                        + screened_piece_offset;
                    add_scaled_complex_values(
                        screened_plane_factor * screened_axis3_factors[c3],
                        screened_source, screened_piece_values, screened_target);
                }
            }
        }
    }
}

} // namespace libbse
