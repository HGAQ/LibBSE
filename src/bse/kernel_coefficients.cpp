#include "kernel_coefficients.h"

#include <RI/global/Blas_Interface.h>

#include <algorithm>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>

namespace libbse
{
namespace
{

int kernel_blas_dimension(std::size_t kernel_dimension)
{
    if (kernel_dimension > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("kernel coefficient BLAS dimension exceeds the int range");
    return static_cast<int>(kernel_dimension);
}

} // namespace

void KernelCoefficientStore::allocate(
    MPI_Comm kernel_comm, std::size_t kernel_nk,
    const std::vector<std::size_t> &kernel_atom_auxiliary_counts,
    const std::vector<std::size_t> &kernel_atom_orbital_counts,
    std::size_t nocc, std::size_t nvirt)
{
    if (kernel_atom_auxiliary_counts.size() != kernel_atom_orbital_counts.size())
        throw std::invalid_argument("inconsistent atom lists for the kernel coefficient store");
    kernel_atom_auxiliary_counts_ = kernel_atom_auxiliary_counts;
    kernel_atom_orbital_counts_ = kernel_atom_orbital_counts;
    kernel_nk_ = kernel_nk;
    nocc_ = nocc;
    nvirt_ = nvirt;

    const std::size_t kernel_atom_total = kernel_atom_auxiliary_counts_.size();
    kernel_atom_auxiliary_offsets_.assign(kernel_atom_total, 0);
    kernel_atom_orbital_offsets_.assign(kernel_atom_total, 0);
    kernel_atom_value_offsets_.assign(kernel_atom_total, 0);
    kernel_auxiliary_total_ = 0;
    kernel_orbital_total_ = 0;
    kernel_values_per_k_ = 0;
    for (std::size_t kernel_atom = 0; kernel_atom < kernel_atom_total; ++kernel_atom)
    {
        kernel_atom_auxiliary_offsets_[kernel_atom] = kernel_auxiliary_total_;
        kernel_atom_orbital_offsets_[kernel_atom] = kernel_orbital_total_;
        kernel_atom_value_offsets_[kernel_atom] = kernel_values_per_k_;
        kernel_auxiliary_total_ += kernel_atom_auxiliary_counts_[kernel_atom];
        kernel_orbital_total_ += kernel_atom_orbital_counts_[kernel_atom];
        // One (k, atom) block: P x (nocc + nvirt) x s values.
        kernel_values_per_k_ += kernel_atom_auxiliary_counts_[kernel_atom] * (nocc_ + nvirt_)
                                * kernel_atom_orbital_counts_[kernel_atom];
    }

    kernel_wavefunction_values_.assign(
        kernel_nk_ * (nocc_ + nvirt_) * kernel_orbital_total_, Complex(0.0, 0.0));
    kernel_coefficient_values_.allocate(kernel_comm, kernel_nk_ * kernel_values_per_k_,
                                        "kernel_coefficient_values");
}

void KernelCoefficientStore::release()
{
    kernel_coefficient_values_.release();
    std::vector<Complex>().swap(kernel_wavefunction_values_);
}

void KernelCoefficientStore::fill_range(int &kernel_fill_first, int &kernel_fill_count) const
{
    // Node rank r of m ranks transforms k in [nk r / m, nk (r + 1) / m).
    const std::size_t kernel_node_rank =
        static_cast<std::size_t>(kernel_coefficient_values_.node_rank());
    const std::size_t kernel_node_size =
        static_cast<std::size_t>(kernel_coefficient_values_.node_size());
    const std::size_t kernel_range_begin = kernel_nk_ * kernel_node_rank / kernel_node_size;
    const std::size_t kernel_range_end =
        kernel_nk_ * (kernel_node_rank + 1) / kernel_node_size;
    kernel_fill_first = static_cast<int>(kernel_range_begin);
    kernel_fill_count = static_cast<int>(kernel_range_end - kernel_range_begin);
}

void KernelCoefficientStore::store_atom_coefficients(
    int kernel_k, int kernel_atom, const RI::Tensor<Complex> &kernel_csk_ao_mo)
{
    const std::size_t kernel_atom_index = static_cast<std::size_t>(kernel_atom);
    const std::size_t kernel_auxiliary_count = kernel_atom_auxiliary_counts_[kernel_atom_index];
    const std::size_t kernel_orbital_count = kernel_atom_orbital_counts_[kernel_atom_index];
    const std::size_t kernel_band_total = nocc_ + nvirt_;
    if (kernel_csk_ao_mo.shape.size() != 3
        || kernel_csk_ao_mo.shape[0] != kernel_auxiliary_count
        || kernel_csk_ao_mo.shape[1] != kernel_orbital_count
        || kernel_csk_ao_mo.shape[2] != kernel_band_total)
        throw std::runtime_error(
            "AO->MO RI coefficients of atom " + std::to_string(kernel_atom)
            + " do not match the kernel coefficient store");

    Complex *kernel_block_values =
        kernel_coefficient_values_.data()
        + static_cast<std::size_t>(kernel_k) * kernel_values_per_k_
        + kernel_atom_value_offsets_[kernel_atom_index];
    const Complex *kernel_tensor_values = kernel_csk_ao_mo.ptr();
    // Tensor layout (P, s, m) -> store layout (P, m, s); the occupied bands
    // come first, so the occupied and virtual parts are contiguous in (P, m).
    //   X^O_k[(P, o)][s] = C_k(P, s, o),  X^V_k[(P, v)][s] = C_k(P, s, nocc + v)
    Complex *kernel_occupied_values = kernel_block_values;
    Complex *kernel_virtual_values =
        kernel_block_values + kernel_auxiliary_count * nocc_ * kernel_orbital_count;
    for (std::size_t kernel_p = 0; kernel_p < kernel_auxiliary_count; ++kernel_p)
        for (std::size_t kernel_s = 0; kernel_s < kernel_orbital_count; ++kernel_s)
        {
            const Complex *kernel_tensor_row =
                kernel_tensor_values
                + (kernel_p * kernel_orbital_count + kernel_s) * kernel_band_total;
            for (std::size_t kernel_o = 0; kernel_o < nocc_; ++kernel_o)
                kernel_occupied_values[(kernel_p * nocc_ + kernel_o) * kernel_orbital_count
                                       + kernel_s] = kernel_tensor_row[kernel_o];
            for (std::size_t kernel_v = 0; kernel_v < nvirt_; ++kernel_v)
                kernel_virtual_values[(kernel_p * nvirt_ + kernel_v) * kernel_orbital_count
                                      + kernel_s] = kernel_tensor_row[nocc_ + kernel_v];
        }
}

void KernelCoefficientStore::finish_fill()
{
    MPI_Barrier(kernel_coefficient_values_.node_comm());
}

void KernelCoefficientStore::set_wavefunctions(int kernel_k,
                                               const Complex *kernel_k_wavefunctions)
{
    const std::size_t kernel_values_per_k_point = (nocc_ + nvirt_) * kernel_orbital_total_;
    std::copy(kernel_k_wavefunctions, kernel_k_wavefunctions + kernel_values_per_k_point,
              kernel_wavefunction_values_.data()
                  + static_cast<std::size_t>(kernel_k) * kernel_values_per_k_point);
}

void KernelCoefficientStore::compress_auxiliary(
    const std::vector<std::size_t> &compressed_auxiliary_counts,
    const std::vector<std::vector<double>> &compression_vectors)
{
    if (compressed_auxiliary_counts.size() != atom_count()
        || compression_vectors.size() != atom_count())
        throw std::invalid_argument("the auxiliary compression does not match the atoms");
    std::size_t largest_block_values = 0;
    for (std::size_t kernel_atom = 0; kernel_atom < atom_count(); ++kernel_atom)
    {
        const std::size_t kernel_auxiliary_count = kernel_atom_auxiliary_counts_[kernel_atom];
        const std::size_t compressed_count = compressed_auxiliary_counts[kernel_atom];
        if (compressed_count > kernel_auxiliary_count
            || compression_vectors[kernel_atom].size()
                   != kernel_auxiliary_count * compressed_count)
            throw std::invalid_argument("invalid auxiliary compression vectors");
        largest_block_values = std::max(
            largest_block_values, compressed_count * (nocc_ + nvirt_)
                                      * kernel_atom_orbital_counts_[kernel_atom]);
    }

    // Every rank of the node handles its own k points. The (k, atom) blocks
    // keep their places; a compressed block fills only the start of its place.
    int kernel_range_first = 0;
    int kernel_range_count = 0;
    fill_range(kernel_range_first, kernel_range_count);
    MPI_Barrier(kernel_coefficient_values_.node_comm());
#pragma omp parallel
    {
        std::vector<Complex> compressed_block(largest_block_values);
#pragma omp for schedule(static)
        for (int kernel_k = kernel_range_first;
             kernel_k < kernel_range_first + kernel_range_count; ++kernel_k)
        {
            for (std::size_t kernel_atom = 0; kernel_atom < atom_count(); ++kernel_atom)
            {
                const std::size_t kernel_auxiliary_count =
                    kernel_atom_auxiliary_counts_[kernel_atom];
                const std::size_t compressed_count = compressed_auxiliary_counts[kernel_atom];
                const std::size_t kernel_orbital_count =
                    kernel_atom_orbital_counts_[kernel_atom];
                if (compressed_count == 0 || kernel_orbital_count == 0) continue;
                Complex *kernel_block_values =
                    kernel_coefficient_values_.data()
                    + static_cast<std::size_t>(kernel_k) * kernel_values_per_k_
                    + kernel_atom_value_offsets_[kernel_atom];
                // The occupied part comes first, then the virtual part.
                std::size_t source_offset = 0;
                std::size_t target_offset = 0;
                for (int band_type = 0; band_type < 2; ++band_type)
                {
                    const std::size_t kernel_band_total = band_type == 0 ? nocc_ : nvirt_;
                    // X'[a][(m, s)] = sum_P T(P, a) X[P][(m, s)]. T is real, so
                    // the complex columns count as pairs of real columns.
                    const int real_columns = kernel_blas_dimension(
                        2 * kernel_band_total * kernel_orbital_count);
                    RI::Blas_Interface::gemm(
                        'T', 'N', kernel_blas_dimension(compressed_count), real_columns,
                        kernel_blas_dimension(kernel_auxiliary_count), 1.0,
                        compression_vectors[kernel_atom].data(),
                        kernel_blas_dimension(compressed_count),
                        reinterpret_cast<const double *>(kernel_block_values + source_offset),
                        real_columns, 0.0,
                        reinterpret_cast<double *>(compressed_block.data() + target_offset),
                        real_columns);
                    source_offset +=
                        kernel_auxiliary_count * kernel_band_total * kernel_orbital_count;
                    target_offset +=
                        compressed_count * kernel_band_total * kernel_orbital_count;
                }
                std::copy(compressed_block.begin(),
                          compressed_block.begin() + static_cast<std::ptrdiff_t>(target_offset),
                          kernel_block_values);
            }
        }
    }
    MPI_Barrier(kernel_coefficient_values_.node_comm());

    kernel_atom_auxiliary_counts_ = compressed_auxiliary_counts;
    kernel_auxiliary_total_ = 0;
    for (std::size_t kernel_atom = 0; kernel_atom < atom_count(); ++kernel_atom)
    {
        kernel_atom_auxiliary_offsets_[kernel_atom] = kernel_auxiliary_total_;
        kernel_auxiliary_total_ += kernel_atom_auxiliary_counts_[kernel_atom];
    }
}

const Complex *KernelCoefficientStore::coefficient_block(
    int kernel_k, std::size_t kernel_atom, bool kernel_band_is_virtual) const
{
    const Complex *kernel_block_values =
        kernel_coefficient_values_.data()
        + static_cast<std::size_t>(kernel_k) * kernel_values_per_k_
        + kernel_atom_value_offsets_[kernel_atom];
    if (!kernel_band_is_virtual) return kernel_block_values;
    return kernel_block_values
           + kernel_atom_auxiliary_counts_[kernel_atom] * nocc_
                 * kernel_atom_orbital_counts_[kernel_atom];
}

const Complex *KernelCoefficientStore::wavefunction_block(
    int kernel_k, std::size_t kernel_atom, bool kernel_band_is_virtual) const
{
    const std::size_t kernel_first_band = kernel_band_is_virtual ? nocc_ : 0;
    return kernel_wavefunction_values_.data()
           + (static_cast<std::size_t>(kernel_k) * (nocc_ + nvirt_) + kernel_first_band)
                 * kernel_orbital_total_
           + kernel_atom_orbital_offsets_[kernel_atom];
}

void KernelCoefficientStore::write_pair_coefficients(
    int kernel_k_left, int kernel_k_right,
    bool kernel_first_is_virtual, bool kernel_second_is_virtual,
    bool kernel_conjugate,
    Complex *kernel_pair_coefficients,
    std::size_t kernel_row_stride, std::size_t kernel_column_offset,
    std::vector<Complex> &kernel_left_product_work,
    std::vector<Complex> &kernel_right_product_work) const
{
    const std::size_t kernel_first_count = band_count(kernel_first_is_virtual);
    const std::size_t kernel_second_count = band_count(kernel_second_is_virtual);
    const int kernel_orbital_stride = kernel_blas_dimension(kernel_orbital_total_);

    for (std::size_t kernel_atom = 0; kernel_atom < kernel_atom_auxiliary_counts_.size();
         ++kernel_atom)
    {
        const std::size_t kernel_auxiliary_count = kernel_atom_auxiliary_counts_[kernel_atom];
        const std::size_t kernel_orbital_count = kernel_atom_orbital_counts_[kernel_atom];
        if (kernel_auxiliary_count == 0 || kernel_orbital_count == 0) continue;
        const std::size_t kernel_left_rows = kernel_auxiliary_count * kernel_first_count;
        const std::size_t kernel_right_rows = kernel_auxiliary_count * kernel_second_count;
        kernel_left_product_work.resize(kernel_left_rows * kernel_second_count);
        kernel_right_product_work.resize(kernel_right_rows * kernel_first_count);

        // left_product[(P, m1)][m2] = sum_s C_kL(P, s, m1) conj(c_kR(m2, s))
        RI::Blas_Interface::gemm(
            'N', 'C',
            kernel_blas_dimension(kernel_left_rows),
            kernel_blas_dimension(kernel_second_count),
            kernel_blas_dimension(kernel_orbital_count),
            Complex(1.0, 0.0),
            coefficient_block(kernel_k_left, kernel_atom, kernel_first_is_virtual),
            kernel_blas_dimension(kernel_orbital_count),
            wavefunction_block(kernel_k_right, kernel_atom, kernel_second_is_virtual),
            kernel_orbital_stride,
            Complex(0.0, 0.0),
            kernel_left_product_work.data(), kernel_blas_dimension(kernel_second_count));
        // right_product[(P, m2)][m1] = sum_s C_kR(P, s, m2) conj(c_kL(m1, s))
        RI::Blas_Interface::gemm(
            'N', 'C',
            kernel_blas_dimension(kernel_right_rows),
            kernel_blas_dimension(kernel_first_count),
            kernel_blas_dimension(kernel_orbital_count),
            Complex(1.0, 0.0),
            coefficient_block(kernel_k_right, kernel_atom, kernel_second_is_virtual),
            kernel_blas_dimension(kernel_orbital_count),
            wavefunction_block(kernel_k_left, kernel_atom, kernel_first_is_virtual),
            kernel_orbital_stride,
            Complex(0.0, 0.0),
            kernel_right_product_work.data(), kernel_blas_dimension(kernel_first_count));

        // M^P_{m1 m2} = right_product[(P, m2)][m1] + conj(left_product[(P, m1)][m2])
        for (std::size_t kernel_p = 0; kernel_p < kernel_auxiliary_count; ++kernel_p)
        {
            Complex *kernel_output_row =
                kernel_pair_coefficients
                + (kernel_atom_auxiliary_offsets_[kernel_atom] + kernel_p) * kernel_row_stride
                + kernel_column_offset;
            for (std::size_t kernel_m1 = 0; kernel_m1 < kernel_first_count; ++kernel_m1)
                for (std::size_t kernel_m2 = 0; kernel_m2 < kernel_second_count; ++kernel_m2)
                {
                    const Complex kernel_pair_value =
                        kernel_right_product_work[
                            (kernel_p * kernel_second_count + kernel_m2) * kernel_first_count
                            + kernel_m1]
                        + std::conj(kernel_left_product_work[
                              (kernel_p * kernel_first_count + kernel_m1) * kernel_second_count
                              + kernel_m2]);
                    kernel_output_row[kernel_m1 * kernel_second_count + kernel_m2] =
                        kernel_conjugate ? std::conj(kernel_pair_value) : kernel_pair_value;
                }
        }
    }
}

} // namespace libbse
