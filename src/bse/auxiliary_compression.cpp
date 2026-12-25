#include "utils/memory_views.h"
#include "auxiliary_compression.h"

#include <RI/global/Blas_Interface.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

extern "C"
{
// C = alpha A^T A + beta C for a real matrix A (column-major), one triangle.
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *beta, double *c, const int *ldc);
// Eigenvalues (ascending) and eigenvectors of a real symmetric matrix.
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a,
             const int *lda, double *w, double *work, const int *lwork,
             int *iwork, const int *liwork, int *info);
}

namespace libbse
{
namespace
{

// At most this many k points are sampled; all k pairs between them are used.
const std::size_t compression_sample_limit = 64;

// k pairs per matrix product.
const std::size_t compression_batch_pairs = 16;

// Sampled k points: all of them for a small mesh, else the points
//   k_j = floor(nk * frac(j * 0.618...)) ,
// which cover the mesh evenly along all three axes.
std::vector<int> choose_sample_kpoints(std::size_t kernel_nk)
{
    std::vector<int> compression_sample_kpoints;
    if (kernel_nk <= compression_sample_limit)
    {
        for (std::size_t kernel_k = 0; kernel_k < kernel_nk; ++kernel_k)
            compression_sample_kpoints.push_back(static_cast<int>(kernel_k));
        return compression_sample_kpoints;
    }
    const double golden_fraction = 0.6180339887498949;
    for (std::size_t sample = 0; sample < compression_sample_limit; ++sample)
    {
        const double sample_position = static_cast<double>(sample) * golden_fraction;
        const double sample_fraction = sample_position - std::floor(sample_position);
        const std::size_t kernel_k = std::min(
            kernel_nk - 1,
            static_cast<std::size_t>(sample_fraction * static_cast<double>(kernel_nk)));
        compression_sample_kpoints.push_back(static_cast<int>(kernel_k));
    }
    return compression_sample_kpoints;
}

// Eigenvalues (ascending) of a real symmetric matrix; the eigenvectors replace
// the matrix, one after the other.
std::vector<double> diagonalize_symmetric(std::vector<double> &symmetric_matrix,
                                          int symmetric_dimension)
{
    const char with_vectors = 'V';
    const char upper_triangle = 'U';
    const int real_work_size =
        1 + 6 * symmetric_dimension + 2 * symmetric_dimension * symmetric_dimension;
    const int integer_work_size = 3 + 5 * symmetric_dimension;
    std::vector<double> symmetric_eigenvalues(static_cast<std::size_t>(symmetric_dimension));
    std::vector<double> lapack_real_work(static_cast<std::size_t>(real_work_size));
    std::vector<int> lapack_integer_work(static_cast<std::size_t>(integer_work_size));
    int lapack_status = 0;
    dsyevd_(&with_vectors, &upper_triangle, &symmetric_dimension, symmetric_matrix.data(),
            &symmetric_dimension, symmetric_eigenvalues.data(), lapack_real_work.data(),
            &real_work_size, lapack_integer_work.data(), &integer_work_size, &lapack_status);
    if (lapack_status != 0)
        throw std::runtime_error("dsyevd failed for the auxiliary compression: status "
                                 + std::to_string(lapack_status));
    return symmetric_eigenvalues;
}

// S^(1/2) and S^(-1/2) from S = Q s Q^T. Eigenvalues below 1e-12 of the
// largest one are raised to that value, so both matrices stay finite; their
// product is the unit matrix in any case.
void build_interaction_roots(const std::vector<double> &onsite_interaction, int atom_dimension,
                             std::vector<double> &interaction_root,
                             std::vector<double> &interaction_inverse_root)
{
    std::vector<double> onsite_vectors = onsite_interaction;
    const std::vector<double> onsite_eigenvalues =
        diagonalize_symmetric(onsite_vectors, atom_dimension);
    const std::size_t atom_size = static_cast<std::size_t>(atom_dimension);
    const double smallest_eigenvalue = 1.0e-12 * onsite_eigenvalues.back();
    if (smallest_eigenvalue <= 0.0)
        throw std::runtime_error("the on-site screened interaction is not positive");
    std::vector<double> root_scaled_vectors(onsite_vectors.size());
    std::vector<double> inverse_scaled_vectors(onsite_vectors.size());
    for (std::size_t eigenvector = 0; eigenvector < atom_size; ++eigenvector)
    {
        const double eigenvalue_root =
            std::sqrt(std::max(smallest_eigenvalue, onsite_eigenvalues[eigenvector]));
        for (std::size_t row = 0; row < atom_size; ++row)
        {
            const std::size_t element = eigenvector * atom_size + row;
            root_scaled_vectors[element] = onsite_vectors[element] * eigenvalue_root;
            inverse_scaled_vectors[element] = onsite_vectors[element] / eigenvalue_root;
        }
    }
    // Eigenvectors are the rows of the row-major matrices: S^(1/2) = Q^T (s^(1/2) Q)
    interaction_root.resize(onsite_vectors.size());
    interaction_inverse_root.resize(onsite_vectors.size());
    RI::Blas_Interface::gemm('T', 'N', atom_dimension, atom_dimension, atom_dimension, 1.0,
                             onsite_vectors.data(), atom_dimension, root_scaled_vectors.data(),
                             atom_dimension, 0.0, interaction_root.data(), atom_dimension);
    RI::Blas_Interface::gemm('T', 'N', atom_dimension, atom_dimension, atom_dimension, 1.0,
                             onsite_vectors.data(), atom_dimension,
                             inverse_scaled_vectors.data(), atom_dimension, 0.0,
                             interaction_inverse_root.data(), atom_dimension);
}

// T and B of one atom from sum M M^H (upper triangle in column-major order).
// The dropped eigenvalues of G add up to at most compression_threshold^2
// times its trace.
void select_atom_vectors(std::vector<double> &pair_gram,
                         const std::vector<double> &onsite_interaction, int atom_dimension,
                         double compression_threshold, std::size_t &atom_compressed_count,
                         std::vector<double> &atom_coefficient_vectors,
                         std::vector<double> &atom_interaction_vectors)
{
    const std::size_t atom_size = static_cast<std::size_t>(atom_dimension);
    for (std::size_t column = 0; column < atom_size; ++column)
        for (std::size_t row = 0; row < column; ++row)
            pair_gram[row * atom_size + column] = pair_gram[column * atom_size + row];

    std::vector<double> interaction_root;
    std::vector<double> interaction_inverse_root;
    build_interaction_roots(onsite_interaction, atom_dimension, interaction_root,
                            interaction_inverse_root);

    // G = S^(1/2) (sum M M^H) S^(1/2)
    std::vector<double> half_weighted_gram(pair_gram.size());
    std::vector<double> weighted_gram(pair_gram.size());
    RI::Blas_Interface::gemm('N', 'N', atom_dimension, atom_dimension, atom_dimension, 1.0,
                             pair_gram.data(), atom_dimension, interaction_root.data(),
                             atom_dimension, 0.0, half_weighted_gram.data(), atom_dimension);
    RI::Blas_Interface::gemm('N', 'N', atom_dimension, atom_dimension, atom_dimension, 1.0,
                             interaction_root.data(), atom_dimension, half_weighted_gram.data(),
                             atom_dimension, 0.0, weighted_gram.data(), atom_dimension);
    const std::vector<double> gram_eigenvalues =
        diagonalize_symmetric(weighted_gram, atom_dimension);

    double gram_trace = 0.0;
    for (const double gram_eigenvalue : gram_eigenvalues)
        gram_trace += std::max(0.0, gram_eigenvalue);
    // Ascending order: drop from the front while the dropped sum stays small.
    const double dropped_limit = compression_threshold * compression_threshold * gram_trace;
    double dropped_sum = 0.0;
    std::size_t dropped_count = 0;
    while (dropped_count + 1 < atom_size)
    {
        const double next_eigenvalue = std::max(0.0, gram_eigenvalues[dropped_count]);
        if (dropped_sum + next_eigenvalue > dropped_limit) break;
        dropped_sum += next_eigenvalue;
        ++dropped_count;
    }
    atom_compressed_count = atom_size - dropped_count;

    // The kept eigenvectors are the last rows of weighted_gram:
    //   T(P, a) = sum_P' S^(1/2)(P, P') U(P', a) ,  B(P, a) = sum_P' S^(-1/2)(P, P') U(P', a)
    const int kept_dimension = static_cast<int>(atom_compressed_count);
    const double *kept_vectors = weighted_gram.data() + dropped_count * atom_size;
    atom_coefficient_vectors.resize(atom_size * atom_compressed_count);
    atom_interaction_vectors.resize(atom_size * atom_compressed_count);
    RI::Blas_Interface::gemm('N', 'T', atom_dimension, kept_dimension, atom_dimension, 1.0,
                             interaction_root.data(), atom_dimension, kept_vectors,
                             atom_dimension, 0.0, atom_coefficient_vectors.data(),
                             kept_dimension);
    RI::Blas_Interface::gemm('N', 'T', atom_dimension, kept_dimension, atom_dimension, 1.0,
                             interaction_inverse_root.data(), atom_dimension, kept_vectors,
                             atom_dimension, 0.0, atom_interaction_vectors.data(),
                             kept_dimension);
}

} // namespace

AuxiliaryCompression build_auxiliary_compression(
    const KernelCoefficientStore &kernel_coefficients, std::size_t kernel_nk,
    const std::vector<std::vector<double>> &onsite_interactions,
    double compression_threshold, MPI_Comm compression_comm)
{
    if (onsite_interactions.size() != kernel_coefficients.atom_count())
        throw std::invalid_argument("the on-site interactions do not match the atoms");
    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(compression_comm, &rank);
    MPI_Comm_size(compression_comm, &mpi_size);

    const std::size_t atom_total = kernel_coefficients.atom_count();
    const std::size_t auxiliary_total = kernel_coefficients.auxiliary_total();
    const std::size_t nocc = kernel_coefficients.band_count(false);
    const std::size_t nvirt = kernel_coefficients.band_count(true);
    const std::size_t pair_columns = nocc * nocc + nvirt * nvirt;
    const std::size_t batch_columns = compression_batch_pairs * pair_columns;

    std::vector<std::vector<double>> compression_gram(atom_total);
    auto compression_gram_memory = watch_memory("compression_gram", compression_gram);
    for (std::size_t atom = 0; atom < atom_total; ++atom)
    {
        const std::size_t atom_auxiliary_count = kernel_coefficients.auxiliary_count(atom);
        compression_gram[atom].assign(atom_auxiliary_count * atom_auxiliary_count, 0.0);
    }

    // The sampled k pairs (kL, kR), dealt out to the ranks in turn.
    const std::vector<int> compression_sample_kpoints = choose_sample_kpoints(kernel_nk);
    const std::size_t sample_count = compression_sample_kpoints.size();
    const std::size_t sample_pair_count = sample_count * sample_count;
    std::vector<Complex> compression_pair_coefficients(auxiliary_total * batch_columns);
    auto compression_pair_coefficients_memory =
        watch_memory("compression_pair_coefficients", compression_pair_coefficients);
    std::vector<Complex> compression_left_work;
    std::vector<Complex> compression_right_work;
    std::size_t next_pair = static_cast<std::size_t>(rank);
    while (next_pair < sample_pair_count)
    {
        // M^P_{m1 m2}(kL, kR) for the occupied pairs, then the virtual pairs.
        std::fill(compression_pair_coefficients.begin(), compression_pair_coefficients.end(),
                  Complex{});
        std::size_t batch_pair = 0;
        while (batch_pair < compression_batch_pairs && next_pair < sample_pair_count)
        {
            const int kernel_k_left = compression_sample_kpoints[next_pair / sample_count];
            const int kernel_k_right = compression_sample_kpoints[next_pair % sample_count];
            const std::size_t occupied_column = batch_pair * pair_columns;
            kernel_coefficients.write_pair_coefficients(
                kernel_k_left, kernel_k_right, false, false, false,
                compression_pair_coefficients.data(), batch_columns, occupied_column,
                compression_left_work, compression_right_work);
            kernel_coefficients.write_pair_coefficients(
                kernel_k_left, kernel_k_right, true, true, false,
                compression_pair_coefficients.data(), batch_columns,
                occupied_column + nocc * nocc,
                compression_left_work, compression_right_work);
            ++batch_pair;
            next_pair += static_cast<std::size_t>(mpi_size);
        }

        // Re (M M^H)(P, P') += sum_x Re M(P, x) Re M(P', x) + Im M(P, x) Im M(P', x)
        for (std::size_t atom = 0; atom < atom_total; ++atom)
        {
            const int gram_dimension =
                static_cast<int>(kernel_coefficients.auxiliary_count(atom));
            const int real_columns = static_cast<int>(2 * batch_columns);
            const char upper_triangle = 'U';
            const char transpose = 'T';
            const double blas_one = 1.0;
            const Complex *atom_pair_coefficients =
                compression_pair_coefficients.data()
                + kernel_coefficients.auxiliary_offset(atom) * batch_columns;
            // std::complex<double> is stored as {real, imag}.
            dsyrk_(&upper_triangle, &transpose, &gram_dimension, &real_columns, &blas_one,
                   reinterpret_cast<const double *>(atom_pair_coefficients), &real_columns,
                   &blas_one, compression_gram[atom].data(), &gram_dimension);
        }
    }
    MemoryTracker::instance().checkpoint();

    // Rank 0 selects the vectors, so that all ranks use the same ones.
    AuxiliaryCompression auxiliary_compression;
    auxiliary_compression.compressed_auxiliary_counts.assign(atom_total, 0);
    auxiliary_compression.coefficient_vectors.resize(atom_total);
    auxiliary_compression.interaction_vectors.resize(atom_total);
    for (std::size_t atom = 0; atom < atom_total; ++atom)
    {
        const std::size_t atom_auxiliary_count = kernel_coefficients.auxiliary_count(atom);
        const int gram_values = static_cast<int>(compression_gram[atom].size());
        if (rank == 0)
            MPI_Reduce(MPI_IN_PLACE, compression_gram[atom].data(), gram_values, MPI_DOUBLE,
                       MPI_SUM, 0, compression_comm);
        else
            MPI_Reduce(compression_gram[atom].data(), nullptr, gram_values, MPI_DOUBLE,
                       MPI_SUM, 0, compression_comm);

        unsigned long long atom_compressed_count = 0;
        std::vector<double> &atom_coefficient_vectors =
            auxiliary_compression.coefficient_vectors[atom];
        std::vector<double> &atom_interaction_vectors =
            auxiliary_compression.interaction_vectors[atom];
        if (rank == 0)
        {
            std::size_t selected_count = 0;
            select_atom_vectors(compression_gram[atom], onsite_interactions[atom],
                                static_cast<int>(atom_auxiliary_count), compression_threshold,
                                selected_count, atom_coefficient_vectors,
                                atom_interaction_vectors);
            atom_compressed_count = static_cast<unsigned long long>(selected_count);
        }
        MPI_Bcast(&atom_compressed_count, 1, MPI_UNSIGNED_LONG_LONG, 0, compression_comm);
        auxiliary_compression.compressed_auxiliary_counts[atom] =
            static_cast<std::size_t>(atom_compressed_count);
        const std::size_t atom_vector_values =
            atom_auxiliary_count * static_cast<std::size_t>(atom_compressed_count);
        atom_coefficient_vectors.resize(atom_vector_values);
        atom_interaction_vectors.resize(atom_vector_values);
        MPI_Bcast(atom_coefficient_vectors.data(), static_cast<int>(atom_vector_values),
                  MPI_DOUBLE, 0, compression_comm);
        MPI_Bcast(atom_interaction_vectors.data(), static_cast<int>(atom_vector_values),
                  MPI_DOUBLE, 0, compression_comm);
    }
    return auxiliary_compression;
}

} // namespace libbse
