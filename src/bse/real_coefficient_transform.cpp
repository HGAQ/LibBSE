#include "real_coefficient_transform.h"

#include <RI/global/Array_Operator.h>
#include <RI/global/Blas_Interface.h>
#include <RI/global/Tensor.h>
#include <RI/ri/Cell_Nearest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace libbse
{
namespace
{

// The Fourier sum handles the (P, s, t) values in blocks of this size. The
// tensor values of one block and all cells are gathered into one matrix that
// stays in the L2 cache, so each real tensor is read from memory once per
// chunk of k points instead of once per k point.
const std::size_t kernel_fourier_block_values = 256;

int kernel_transform_blas_dimension(std::size_t kernel_transform_dimension)
{
    if (kernel_transform_dimension > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("AO->MO transform BLAS dimension exceeds the int range");
    return static_cast<int>(kernel_transform_dimension);
}

} // namespace

std::vector<std::vector<KernelRealCoefficientCell>> list_real_coefficient_cells(
    const librpa_int::Dataset &dataset,
    const std::vector<RealCoefficientView> &kernel_coefficient_views, int kernel_row_atom)
{
    using namespace RI::Array_Operator;

    const std::vector<std::size_t> kernel_atom_orbital_counts =
        dataset.basis_wfc.get_atom_nbs();
    const std::vector<std::size_t> kernel_atom_auxiliary_counts =
        dataset.basis_aux.get_atom_nbs();
    const std::size_t kernel_atom_total = kernel_atom_orbital_counts.size();
    std::vector<std::vector<KernelRealCoefficientCell>> kernel_atom_cells(kernel_atom_total);

    // Same nearest-image search as remap_to_nearest_bvk_cell(): it only serves
    // the duplicate-key check below, because the fold into the centred BvK cell
    // gives the same cell for a tensor and for its nearest image.
    std::map<int, std::array<double, 3>> kernel_atom_positions;
    for (const auto &[kernel_position_atom, kernel_position] : dataset.atoms.coords)
    {
        kernel_atom_positions[static_cast<int>(kernel_position_atom)] = {
            kernel_position.x, kernel_position.y, kernel_position.z};
    }
    RI::Cell_Nearest<int, int, 3, double, 3> kernel_nearest_cells;
    kernel_nearest_cells.init(kernel_atom_positions, dataset.pbc.latvec_array,
                              dataset.pbc.period_array);
    std::set<Cell> kernel_bvk_cells;
    for (const auto &kernel_bvk_cell : dataset.pbc.Rlist)
        kernel_bvk_cells.insert({kernel_bvk_cell.x, kernel_bvk_cell.y, kernel_bvk_cell.z});

    // Tensors ordered by (nu, folded cell): the order of LibRI's Fourier sum.
    std::set<AtomCell> kernel_nearest_keys;
    // Views of one (nu, folded cell) keep the (J, R) order of the list.
    std::multimap<AtomCell, const RealCoefficientView *> kernel_folded_tensors;
    for (const RealCoefficientView &kernel_coefficient_view : kernel_coefficient_views)
    {
        if (kernel_coefficient_view.coefficient_iat != kernel_row_atom) continue;
        const int kernel_column_atom = kernel_coefficient_view.coefficient_jat;
        const Cell kernel_tensor_cell = kernel_coefficient_view.coefficient_cell;
        if (kernel_column_atom < 0
            || static_cast<std::size_t>(kernel_column_atom) >= kernel_atom_total)
            throw std::runtime_error("RI coefficient tensor names an unknown atom");
        const std::size_t kernel_row_index = static_cast<std::size_t>(kernel_row_atom);
        const std::size_t kernel_column_index = static_cast<std::size_t>(kernel_column_atom);
        if (kernel_coefficient_view.coefficient_auxiliary_count
                != kernel_atom_auxiliary_counts[kernel_row_index]
            || kernel_coefficient_view.coefficient_row_orbitals
                   != kernel_atom_orbital_counts[kernel_row_index]
            || kernel_coefficient_view.coefficient_column_orbitals
                   != kernel_atom_orbital_counts[kernel_column_index])
            throw std::runtime_error(
                "RI coefficient tensor of atoms " + std::to_string(kernel_row_atom) + " and "
                + std::to_string(kernel_column_atom) + " does not match the basis sizes");

        Cell kernel_nearest_cell = kernel_tensor_cell;
        if (kernel_bvk_cells.count(kernel_tensor_cell) != 0)
        {
            double kernel_nearest_distance = 0.0;
            kernel_nearest_cell = kernel_nearest_cells.cell_nearest_direction(
                kernel_row_atom, kernel_column_atom, kernel_tensor_cell,
                kernel_nearest_distance);
        }
        const bool kernel_key_is_new =
            kernel_nearest_keys.insert({kernel_column_atom, kernel_nearest_cell}).second;
        if (!kernel_key_is_new)
            throw std::runtime_error("nearest-cell remap produced a duplicate tensor key");

        // LibRI keeps the tensor of cell R under R % period (centred modulo)
        // and its phase exp(i 2 pi k.R) uses that folded cell.
        const Cell kernel_phase_cell = kernel_nearest_cell % dataset.pbc.period_array;
        kernel_folded_tensors.insert(
            {{kernel_column_atom, kernel_phase_cell}, &kernel_coefficient_view});
    }

    for (const auto &[kernel_folded_key, kernel_folded_view] : kernel_folded_tensors)
    {
        KernelRealCoefficientCell kernel_real_cell;
        kernel_real_cell.phase_cell = kernel_folded_key.second;
        kernel_real_cell.coefficient_values = kernel_folded_view->coefficient_values;
        kernel_atom_cells[static_cast<std::size_t>(kernel_folded_key.first)].push_back(
            kernel_real_cell);
    }
    return kernel_atom_cells;
}

void add_real_coefficient_transform(
    const std::vector<KernelRealCoefficientCell> &kernel_pair_cells,
    std::size_t kernel_pair_row_count,
    std::size_t kernel_column_orbital_count,
    const std::vector<KPoint> &kernel_chunk_kpoints,
    const std::vector<const Complex *> &kernel_chunk_wavefunctions,
    std::size_t kernel_wavefunction_stride,
    std::size_t kernel_band_total,
    const std::vector<Complex *> &kernel_chunk_coefficients,
    std::vector<Complex> &kernel_fourier_work)
{
    const std::size_t kernel_chunk_count = kernel_chunk_kpoints.size();
    const std::size_t kernel_cell_count = kernel_pair_cells.size();
    const std::size_t kernel_pair_value_count = kernel_pair_row_count * kernel_column_orbital_count;
    if (kernel_chunk_wavefunctions.size() != kernel_chunk_count
        || kernel_chunk_coefficients.size() != kernel_chunk_count)
        throw std::invalid_argument("inconsistent k chunk for the AO->MO transform");
    if (kernel_chunk_count == 0 || kernel_cell_count == 0 || kernel_pair_value_count == 0)
        return;

    // Phase exp(i 2 pi k.R) of every (chunk k, cell) pair, k in fractional
    // coordinates and R in lattice vectors. Row 2c holds cos(2 pi k_c.R) and
    // row 2c + 1 holds sin(2 pi k_c.R); the columns are the cells.
    const double kernel_two_pi = 2.0 * std::acos(-1.0);
    std::vector<double> kernel_phase_table(2 * kernel_chunk_count * kernel_cell_count);
    for (std::size_t kernel_chunk_k = 0; kernel_chunk_k < kernel_chunk_count; ++kernel_chunk_k)
    {
        const KPoint &kernel_kpoint = kernel_chunk_kpoints[kernel_chunk_k];
        for (std::size_t kernel_cell = 0; kernel_cell < kernel_cell_count; ++kernel_cell)
        {
            const Cell &kernel_phase_cell = kernel_pair_cells[kernel_cell].phase_cell;
            const double kernel_phase_angle =
                kernel_two_pi * (kernel_kpoint[0] * kernel_phase_cell[0]
                                 + kernel_kpoint[1] * kernel_phase_cell[1]
                                 + kernel_kpoint[2] * kernel_phase_cell[2]);
            kernel_phase_table[(2 * kernel_chunk_k) * kernel_cell_count + kernel_cell] =
                std::cos(kernel_phase_angle);
            kernel_phase_table[(2 * kernel_chunk_k + 1) * kernel_cell_count + kernel_cell] =
                std::sin(kernel_phase_angle);
        }
    }

    // C_k(P, s, t) = sum_R exp(i 2 pi k.R) C_P(s, t; nu, R), for all k of the
    // chunk at once and block by block over the (P, s, t) values. The blocks
    // are independent and are shared among the OpenMP threads.
    kernel_fourier_work.resize(kernel_chunk_count * kernel_pair_value_count);
    const std::size_t kernel_block_count =
        (kernel_pair_value_count + kernel_fourier_block_values - 1) / kernel_fourier_block_values;
    const int kernel_blas_phase_rows = kernel_transform_blas_dimension(2 * kernel_chunk_count);
    const int kernel_blas_cells = kernel_transform_blas_dimension(kernel_cell_count);
    const int kernel_blas_block_stride =
        kernel_transform_blas_dimension(kernel_fourier_block_values);
#pragma omp parallel
    {
        // Work arrays of one thread: the tensor values of one block, cells x
        // values, and the real and imaginary parts of its Fourier sums,
        // (2 x chunk k) x values.
        std::vector<double> kernel_cell_block_values(kernel_cell_count
                                                     * kernel_fourier_block_values);
        std::vector<double> kernel_fourier_block_parts(2 * kernel_chunk_count
                                                       * kernel_fourier_block_values);
#pragma omp for schedule(static)
        for (std::size_t kernel_block = 0; kernel_block < kernel_block_count; ++kernel_block)
        {
            const std::size_t kernel_block_first = kernel_block * kernel_fourier_block_values;
            std::size_t kernel_block_size = kernel_fourier_block_values;
            if (kernel_block_first + kernel_block_size > kernel_pair_value_count)
                kernel_block_size = kernel_pair_value_count - kernel_block_first;
            for (std::size_t kernel_cell = 0; kernel_cell < kernel_cell_count; ++kernel_cell)
                std::copy_n(
                    kernel_pair_cells[kernel_cell].coefficient_values + kernel_block_first,
                    kernel_block_size,
                    kernel_cell_block_values.data() + kernel_cell * kernel_fourier_block_values);

            // Re C_k = sum_R cos(2 pi k.R) C(R), Im C_k = sum_R sin(2 pi k.R) C(R):
            // (2 x chunk k) x cells times cells x values, one real matrix product.
            RI::Blas_Interface::gemm(
                'N', 'N', kernel_blas_phase_rows,
                kernel_transform_blas_dimension(kernel_block_size), kernel_blas_cells,
                1.0, kernel_phase_table.data(), kernel_blas_cells,
                kernel_cell_block_values.data(), kernel_blas_block_stride,
                0.0, kernel_fourier_block_parts.data(), kernel_blas_block_stride);

            for (std::size_t kernel_chunk_k = 0; kernel_chunk_k < kernel_chunk_count;
                 ++kernel_chunk_k)
            {
                Complex *kernel_fourier_values =
                    kernel_fourier_work.data() + kernel_chunk_k * kernel_pair_value_count
                    + kernel_block_first;
                const double *kernel_k_real_parts =
                    kernel_fourier_block_parts.data()
                    + (2 * kernel_chunk_k) * kernel_fourier_block_values;
                const double *kernel_k_imaginary_parts =
                    kernel_k_real_parts + kernel_fourier_block_values;
                for (std::size_t kernel_value = 0; kernel_value < kernel_block_size;
                     ++kernel_value)
                    kernel_fourier_values[kernel_value] = Complex(
                        kernel_k_real_parts[kernel_value],
                        kernel_k_imaginary_parts[kernel_value]);
            }
        }
    }

    // C_k(P, s, m) += sum_t C_k(P, s, t) c_k(m, t): one matrix product per k,
    // (P s) x t times the transpose of m x t.
    const int kernel_blas_rows = kernel_transform_blas_dimension(kernel_pair_row_count);
    const int kernel_blas_orbitals = kernel_transform_blas_dimension(kernel_column_orbital_count);
    const int kernel_blas_bands = kernel_transform_blas_dimension(kernel_band_total);
    const int kernel_blas_stride = kernel_transform_blas_dimension(kernel_wavefunction_stride);
#pragma omp parallel for schedule(static)
    for (std::size_t kernel_chunk_k = 0; kernel_chunk_k < kernel_chunk_count; ++kernel_chunk_k)
    {
        RI::Blas_Interface::gemm(
            'N', 'T', kernel_blas_rows, kernel_blas_bands, kernel_blas_orbitals,
            Complex(1.0, 0.0),
            kernel_fourier_work.data() + kernel_chunk_k * kernel_pair_value_count,
            kernel_blas_orbitals,
            kernel_chunk_wavefunctions[kernel_chunk_k], kernel_blas_stride,
            Complex(1.0, 0.0),
            kernel_chunk_coefficients[kernel_chunk_k], kernel_blas_bands);
    }
}

} // namespace libbse
