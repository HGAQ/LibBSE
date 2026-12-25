#include "utils/memory_views.h"
#include "lanczos_spectrum.h"
#include "interface/librpa_api.h"

#include <RI/global/Blas_Interface.h>

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

extern "C"
{
// Eigenvalues and eigenvectors of a real symmetric tridiagonal matrix.
void dstevd_(const char *jobz, const int *n, double *d, double *e, double *z,
             const int *ldz, double *work, const int *lwork, int *iwork,
             const int *liwork, int *info);
}

namespace libbse
{
namespace
{

// Steps between two convergence checks. The loop stops after two checks in a
// row below the tolerance.
const int lanczos_check_interval = 20;

// Rows of a piece of the local matrix that is used twice in a row: 256 rows of
// a 72-column block are 295 KB and stay in the level-2 cache of a core.
const int lanczos_piece_rows = 256;

// Recursion coefficients of one start vector:
//   A q_m = beta_m q_(m-1) + alpha_m q_m + beta_(m+1) q_(m+1)
struct LanczosRecursion
{
    double start_norm = 0.0;
    std::vector<double> alpha;
    // beta[m] couples q_m and q_(m+1).
    std::vector<double> beta;
    // The recursion ended by itself: the Krylov space is invariant under A.
    bool finished = false;
};

// Broadened spectral function of the first `step_count` recursion steps,
//   D(w) = -(1/pi) |u|^2 Im G(w + i g) ,
//   G(z) = 1 / (z - alpha_0 - beta_0^2 / (z - alpha_1 - beta_1^2 / ...)) .
// This is the Lorentz-broadened sum over the poles of the tridiagonal matrix,
// without a diagonalization.
double broadened_lanczos_density(const LanczosRecursion &recursion, int step_count,
                                 double energy_ry, double half_width_ry)
{
    const int used_steps = std::min(step_count, static_cast<int>(recursion.alpha.size()));
    if (used_steps == 0)
        return 0.0;

    const Complex lanczos_energy(energy_ry, half_width_ry);
    Complex lanczos_denominator = lanczos_energy - recursion.alpha[used_steps - 1];
    for (int step = used_steps - 2; step >= 0; --step)
    {
        lanczos_denominator = lanczos_energy - recursion.alpha[step]
                              - recursion.beta[step] * recursion.beta[step]
                                    / lanczos_denominator;
    }
    const Complex lanczos_resolvent = 1.0 / lanczos_denominator;
    return -recursion.start_norm * recursion.start_norm * lanczos_resolvent.imag()
           / PARAM.constants.pi;
}

// Largest change of the broadened spectral functions between two numbers of
// steps, relative to the maximum of each function.
double lanczos_density_change(const std::vector<LanczosRecursion> &recursions,
                              int previous_steps, int current_steps, double half_width_ry)
{
    // Gershgorin interval of the tridiagonal matrices: it holds all poles.
    double lowest_energy = std::numeric_limits<double>::max();
    double highest_energy = std::numeric_limits<double>::lowest();
    for (const LanczosRecursion &recursion : recursions)
    {
        const int used_steps = static_cast<int>(recursion.alpha.size());
        for (int step = 0; step < used_steps; ++step)
        {
            double row_radius = 0.0;
            if (step > 0)
                row_radius += recursion.beta[step - 1];
            if (step + 1 < used_steps)
                row_radius += recursion.beta[step];
            lowest_energy = std::min(lowest_energy, recursion.alpha[step] - row_radius);
            highest_energy = std::max(highest_energy, recursion.alpha[step] + row_radius);
        }
    }
    if (highest_energy < lowest_energy)
        return 0.0;

    // Two points per half width resolve every Lorentzian.
    const double energy_step = 0.5 * half_width_ry;
    const int energy_count =
        static_cast<int>(std::ceil((highest_energy - lowest_energy) / energy_step)) + 1;
    double largest_change = 0.0;
    for (const LanczosRecursion &recursion : recursions)
    {
        double density_maximum = 0.0;
        double density_change = 0.0;
#pragma omp parallel for schedule(static) reduction(max : density_maximum, density_change)
        for (int energy_index = 0; energy_index < energy_count; ++energy_index)
        {
            const double energy_ry = lowest_energy + energy_index * energy_step;
            const double current_density =
                broadened_lanczos_density(recursion, current_steps, energy_ry, half_width_ry);
            const double previous_density =
                broadened_lanczos_density(recursion, previous_steps, energy_ry, half_width_ry);
            density_maximum = std::max(density_maximum, std::abs(current_density));
            density_change =
                std::max(density_change, std::abs(current_density - previous_density));
        }
        if (density_maximum > 0.0)
            largest_change = std::max(largest_change, density_change / density_maximum);
    }
    return largest_change;
}

// Contribution of the local matrix elements to Y = A X, from the lower
// triangle of the Hermitian A only (blocks with block row >= block column):
//   Y(i, r) += A(i, j) X(j, r)          for the rows i below the diagonal block,
//   Y(j, r) += conj(A(i, j)) X(i, r)    for the columns j, diagonal block included.
// Each element is read from memory once and used twice while it is in the
// cache, which halves the memory traffic. row_vectors and column_vectors hold
// X at the local rows and columns; row_products and column_products receive Y
// there. thread_row_products is work space, local rows x vectors per thread.
void multiply_local_lower(const std::vector<Complex> &matrix_local,
                          const librpa_int::ArrayDesc &descriptor, int vector_count,
                          const std::vector<Complex> &row_vectors,
                          const std::vector<Complex> &column_vectors,
                          std::vector<Complex> &thread_row_products,
                          std::vector<Complex> &row_products,
                          std::vector<Complex> &column_products)
{
    const int local_rows = descriptor.m_loc();
    const int local_columns = descriptor.n_loc();
    std::fill(row_products.begin(), row_products.end(), Complex{});
    std::fill(column_products.begin(), column_products.end(), Complex{});
    if (local_rows == 0 || local_columns == 0)
        return;

    const int matrix_leading_dimension = descriptor.lld();
    const int block_size = descriptor.nb();
    const int column_block_count = (local_columns + block_size - 1) / block_size;
    const std::size_t row_product_elements = static_cast<std::size_t>(local_rows) * vector_count;
    const char conjugate_transpose = 'C';
    const char no_transpose = 'N';
    const Complex blas_one(1.0, 0.0);
    const std::vector<int> &global_rows = descriptor.l2g_r();
#pragma omp parallel
    {
        const std::size_t thread = static_cast<std::size_t>(omp_get_thread_num());
        Complex *thread_products = thread_row_products.data() + thread * row_product_elements;
        std::fill(thread_products, thread_products + row_product_elements, Complex{});
#pragma omp for schedule(dynamic)
        for (int column_block = 0; column_block < column_block_count; ++column_block)
        {
            const int first_column = column_block * block_size;
            const int block_columns = std::min(block_size, local_columns - first_column);
            const int global_block = descriptor.indx_l2g_c(first_column) / block_size;
            // Local rows ascend with the global rows: the rows of the diagonal
            // block and the rows below it are contiguous ranges.
            const int diagonal_begin = static_cast<int>(
                std::lower_bound(global_rows.begin(), global_rows.begin() + local_rows,
                                 global_block * block_size)
                - global_rows.begin());
            const int below_begin = static_cast<int>(
                std::lower_bound(global_rows.begin() + diagonal_begin,
                                 global_rows.begin() + local_rows,
                                 (global_block + 1) * block_size)
                - global_rows.begin());
            const Complex *block_values =
                matrix_local.data()
                + static_cast<std::size_t>(first_column) * matrix_leading_dimension;
            int piece_begin = diagonal_begin;
            while (piece_begin < local_rows)
            {
                const bool diagonal_piece = piece_begin < below_begin;
                const int piece_end = diagonal_piece
                    ? below_begin : std::min(piece_begin + lanczos_piece_rows, local_rows);
                const int piece_rows = piece_end - piece_begin;
                // Y(j, r) += sum_i conj(A(i, j)) X(i, r)
                zgemm_(&conjugate_transpose, &no_transpose, &block_columns, &vector_count,
                       &piece_rows, &blas_one, block_values + piece_begin,
                       &matrix_leading_dimension, row_vectors.data() + piece_begin, &local_rows,
                       &blas_one, column_products.data() + first_column, &local_columns);
                // Y(i, r) += sum_j A(i, j) X(j, r)
                if (!diagonal_piece)
                    zgemm_(&no_transpose, &no_transpose, &piece_rows, &vector_count,
                           &block_columns, &blas_one, block_values + piece_begin,
                           &matrix_leading_dimension, column_vectors.data() + first_column,
                           &local_columns, &blas_one, thread_products + piece_begin,
                           &local_rows);
                piece_begin = piece_end;
            }
        }
        const std::size_t thread_total = static_cast<std::size_t>(omp_get_num_threads());
#pragma omp for schedule(static)
        for (std::size_t element = 0; element < row_product_elements; ++element)
        {
            for (std::size_t source_thread = 0; source_thread < thread_total; ++source_thread)
                row_products[element] +=
                    thread_row_products[source_thread * row_product_elements + element];
        }
    }
}

// Poles of the tridiagonal matrix T of one recursion:
//   T s_j = theta_j s_j ,   weight_j = |u|^2 s_j(1)^2 .
LanczosPoles diagonalize_lanczos_recursion(const LanczosRecursion &recursion)
{
    LanczosPoles recursion_poles;
    const int step_count = static_cast<int>(recursion.alpha.size());
    if (step_count == 0)
        return recursion_poles;

    std::vector<double> tridiagonal_diagonal = recursion.alpha;
    std::vector<double> tridiagonal_coupling = recursion.beta;
    tridiagonal_coupling.resize(static_cast<std::size_t>(step_count), 0.0);
    std::vector<double> tridiagonal_vectors(static_cast<std::size_t>(step_count) * step_count);
    auto tridiagonal_vectors_memory =
        watch_memory("lanczos_spectrum.tridiagonal_vectors", tridiagonal_vectors);
    const char with_vectors = 'V';
    const int real_work_size = 1 + 4 * step_count + step_count * step_count;
    const int integer_work_size = 3 + 5 * step_count;
    std::vector<double> lapack_real_work(static_cast<std::size_t>(real_work_size));
    std::vector<int> lapack_integer_work(static_cast<std::size_t>(integer_work_size));
    int lapack_status = 0;
    dstevd_(&with_vectors, &step_count, tridiagonal_diagonal.data(),
            tridiagonal_coupling.data(), tridiagonal_vectors.data(), &step_count,
            lapack_real_work.data(), &real_work_size, lapack_integer_work.data(),
            &integer_work_size, &lapack_status);
    if (lapack_status != 0)
        throw std::runtime_error("dstevd failed for the Lanczos matrix: status "
                                 + std::to_string(lapack_status));

    recursion_poles.energies_ry = tridiagonal_diagonal;
    recursion_poles.weights.resize(static_cast<std::size_t>(step_count));
    for (int pole = 0; pole < step_count; ++pole)
    {
        const double first_component =
            tridiagonal_vectors[static_cast<std::size_t>(pole) * step_count];
        recursion_poles.weights[pole] = recursion.start_norm * recursion.start_norm
                                        * first_component * first_component;
    }
    return recursion_poles;
}

} // namespace

LanczosSolution solve_lanczos_poles(const std::vector<Complex> &matrix_local,
                                    const librpa_int::ArrayDesc &descriptor,
                                    const std::vector<Complex> &start_vectors,
                                    int start_vector_count, double half_width_ry,
                                    double tolerance, int maximum_steps)
{
    const int dimension = descriptor.m();
    const std::size_t vector_elements = static_cast<std::size_t>(dimension) * start_vector_count;
    if (dimension != descriptor.n() || descriptor.mb() != descriptor.nb()
        || start_vector_count <= 0
        || start_vectors.size() != vector_elements
        || matrix_local.size() != static_cast<std::size_t>(descriptor.lld()) * descriptor.n_loc()
        || half_width_ry <= 0.0 || tolerance <= 0.0 || maximum_steps <= 0)
        throw std::invalid_argument("invalid Lanczos input");
    if (2 * vector_elements > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("the Lanczos vectors exceed the MPI count limit");

    const MPI_Comm lanczos_comm = descriptor.comm();
    int rank = 0;
    MPI_Comm_rank(lanczos_comm, &rank);
    const int local_rows = descriptor.m_loc();
    const int local_columns = descriptor.n_loc();

    // q_m, q_(m-1) and A q_m, each dimension x count and replicated: O(N) per
    // rank, against O(N^2 / ranks) for the matrix.
    std::vector<Complex> lanczos_current(vector_elements);
    auto lanczos_current_memory =
        watch_memory("lanczos_spectrum.lanczos_current", lanczos_current);
    std::vector<Complex> lanczos_previous(vector_elements, Complex{});
    auto lanczos_previous_memory =
        watch_memory("lanczos_spectrum.lanczos_previous", lanczos_previous);
    std::vector<Complex> lanczos_product(vector_elements);
    auto lanczos_product_memory =
        watch_memory("lanczos_spectrum.lanczos_product", lanczos_product);
    // The parts of q_m and A q_m that belong to the local rows and columns.
    const std::size_t row_vector_elements =
        static_cast<std::size_t>(local_rows) * start_vector_count;
    const std::size_t column_vector_elements =
        static_cast<std::size_t>(local_columns) * start_vector_count;
    std::vector<Complex> lanczos_row_vectors(row_vector_elements);
    auto lanczos_row_vectors_memory =
        watch_memory("lanczos_spectrum.lanczos_row_vectors", lanczos_row_vectors);
    std::vector<Complex> lanczos_column_vectors(column_vector_elements);
    auto lanczos_column_vectors_memory =
        watch_memory("lanczos_spectrum.lanczos_column_vectors", lanczos_column_vectors);
    std::vector<Complex> lanczos_row_products(row_vector_elements);
    auto lanczos_row_products_memory =
        watch_memory("lanczos_spectrum.lanczos_row_products", lanczos_row_products);
    std::vector<Complex> lanczos_column_products(column_vector_elements);
    auto lanczos_column_products_memory =
        watch_memory("lanczos_spectrum.lanczos_column_products", lanczos_column_products);
    std::vector<Complex> lanczos_thread_products(
        row_vector_elements * static_cast<std::size_t>(omp_get_max_threads()));
    auto lanczos_thread_products_memory =
        watch_memory("lanczos_spectrum.lanczos_thread_products", lanczos_thread_products);

    // The replicated vectors must stay identical on all ranks. Every scalar of
    // the recursion is therefore computed on rank 0 and broadcast.
    std::vector<LanczosRecursion> recursions(static_cast<std::size_t>(start_vector_count));
    std::vector<double> recursion_scalars(static_cast<std::size_t>(start_vector_count), 0.0);

    // q_0 = u / |u|
    for (int vector = 0; vector < start_vector_count; ++vector)
    {
        const Complex *start_vector =
            start_vectors.data() + static_cast<std::size_t>(vector) * dimension;
        double squared_norm = 0.0;
        for (int row = 0; row < dimension; ++row)
            squared_norm += std::norm(start_vector[row]);
        recursion_scalars[vector] = std::sqrt(squared_norm);
    }
    MPI_Bcast(recursion_scalars.data(), start_vector_count, MPI_DOUBLE, 0, lanczos_comm);
    for (int vector = 0; vector < start_vector_count; ++vector)
    {
        const std::size_t vector_offset = static_cast<std::size_t>(vector) * dimension;
        const double start_norm = recursion_scalars[vector];
        if (!std::isfinite(start_norm))
            throw std::runtime_error("a Lanczos start vector is not finite");
        recursions[vector].start_norm = start_norm;
        recursions[vector].finished = start_norm == 0.0;
        for (int row = 0; row < dimension; ++row)
        {
            lanczos_current[vector_offset + row] =
                start_norm == 0.0 ? Complex{}
                                  : start_vectors[vector_offset + row] / start_norm;
        }
    }

    LanczosSolution lanczos_solution;
    int checks_below_tolerance = 0;
    for (int step = 0; step < maximum_steps; ++step)
    {
        // w = A q_m
        const double product_start = MPI_Wtime();
        for (int vector = 0; vector < start_vector_count; ++vector)
        {
            const Complex *current_vector =
                lanczos_current.data() + static_cast<std::size_t>(vector) * dimension;
            for (int local_row = 0; local_row < local_rows; ++local_row)
                lanczos_row_vectors[static_cast<std::size_t>(vector) * local_rows + local_row] =
                    current_vector[descriptor.indx_l2g_r(local_row)];
            for (int local_column = 0; local_column < local_columns; ++local_column)
                lanczos_column_vectors[static_cast<std::size_t>(vector) * local_columns
                                       + local_column] =
                    current_vector[descriptor.indx_l2g_c(local_column)];
        }
        multiply_local_lower(matrix_local, descriptor, start_vector_count, lanczos_row_vectors,
                             lanczos_column_vectors, lanczos_thread_products,
                             lanczos_row_products, lanczos_column_products);
        const double reduction_start = MPI_Wtime();
        std::fill(lanczos_product.begin(), lanczos_product.end(), Complex{});
        for (int vector = 0; vector < start_vector_count; ++vector)
        {
            Complex *product_vector =
                lanczos_product.data() + static_cast<std::size_t>(vector) * dimension;
            for (int local_row = 0; local_row < local_rows; ++local_row)
                product_vector[descriptor.indx_l2g_r(local_row)] +=
                    lanczos_row_products[static_cast<std::size_t>(vector) * local_rows
                                         + local_row];
            for (int local_column = 0; local_column < local_columns; ++local_column)
                product_vector[descriptor.indx_l2g_c(local_column)] +=
                    lanczos_column_products[static_cast<std::size_t>(vector) * local_columns
                                            + local_column];
        }
        MPI_Allreduce(MPI_IN_PLACE, lanczos_product.data(), static_cast<int>(2 * vector_elements),
                      MPI_DOUBLE, MPI_SUM, lanczos_comm);
        const double reduction_end = MPI_Wtime();
        lanczos_solution.lanczos_product_seconds += reduction_start - product_start;
        lanczos_solution.lanczos_reduction_seconds += reduction_end - reduction_start;

        // alpha_m = <q_m | w>
        for (int vector = 0; vector < start_vector_count; ++vector)
        {
            const std::size_t vector_offset = static_cast<std::size_t>(vector) * dimension;
            double diagonal_element = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : diagonal_element)
            for (int row = 0; row < dimension; ++row)
            {
                diagonal_element += (std::conj(lanczos_current[vector_offset + row])
                                     * lanczos_product[vector_offset + row])
                                        .real();
            }
            recursion_scalars[vector] = diagonal_element;
        }
        MPI_Bcast(recursion_scalars.data(), start_vector_count, MPI_DOUBLE, 0, lanczos_comm);
        // w <- w - alpha_m q_m - beta_(m-1) q_(m-1)
        for (int vector = 0; vector < start_vector_count; ++vector)
        {
            if (recursions[vector].finished)
                continue;
            const std::size_t vector_offset = static_cast<std::size_t>(vector) * dimension;
            const double diagonal_element = recursion_scalars[vector];
            const double previous_coupling = step > 0 ? recursions[vector].beta[step - 1] : 0.0;
            recursions[vector].alpha.push_back(diagonal_element);
#pragma omp parallel for schedule(static)
            for (int row = 0; row < dimension; ++row)
            {
                lanczos_product[vector_offset + row] -=
                    diagonal_element * lanczos_current[vector_offset + row]
                    + previous_coupling * lanczos_previous[vector_offset + row];
            }
        }
        // beta_m = |w|
        for (int vector = 0; vector < start_vector_count; ++vector)
        {
            const std::size_t vector_offset = static_cast<std::size_t>(vector) * dimension;
            double squared_norm = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : squared_norm)
            for (int row = 0; row < dimension; ++row)
                squared_norm += std::norm(lanczos_product[vector_offset + row]);
            recursion_scalars[vector] = std::sqrt(squared_norm);
        }
        MPI_Bcast(recursion_scalars.data(), start_vector_count, MPI_DOUBLE, 0, lanczos_comm);
        // q_(m+1) = w / beta_m ;  q_m becomes q_(m-1)
        lanczos_previous.swap(lanczos_current);
        int active_vectors = 0;
        for (int vector = 0; vector < start_vector_count; ++vector)
        {
            const std::size_t vector_offset = static_cast<std::size_t>(vector) * dimension;
            LanczosRecursion &recursion = recursions[vector];
            const double next_coupling = recursion_scalars[vector];
            if (!recursion.finished)
            {
                if (!std::isfinite(next_coupling))
                    throw std::runtime_error("the Lanczos recursion is not finite");
                // |w| at rounding level: the Krylov space is complete.
                const double coupling_scale =
                    std::abs(recursion.alpha.back())
                    + (step > 0 ? recursion.beta[step - 1] : 0.0);
                if (next_coupling <= 1.0e-13 * coupling_scale)
                    recursion.finished = true;
                else
                    recursion.beta.push_back(next_coupling);
            }
            if (!recursion.finished)
                ++active_vectors;
            const double inverse_coupling = recursion.finished ? 0.0 : 1.0 / next_coupling;
#pragma omp parallel for schedule(static)
            for (int row = 0; row < dimension; ++row)
            {
                lanczos_current[vector_offset + row] =
                    lanczos_product[vector_offset + row] * inverse_coupling;
            }
        }
        lanczos_solution.lanczos_steps = step + 1;

        if (active_vectors == 0)
        {
            lanczos_solution.lanczos_spectrum_change = 0.0;
            lanczos_solution.lanczos_converged = true;
            break;
        }
        if ((step + 1) % lanczos_check_interval == 0 && step + 1 > lanczos_check_interval)
        {
            // The scalars of the recursion are the same on all ranks, and so
            // is this number up to rounding; rank 0 decides.
            double spectrum_change = lanczos_density_change(
                recursions, step + 1 - lanczos_check_interval, step + 1, half_width_ry);
            MPI_Bcast(&spectrum_change, 1, MPI_DOUBLE, 0, lanczos_comm);
            lanczos_solution.lanczos_spectrum_change = spectrum_change;
            if (spectrum_change < tolerance)
                ++checks_below_tolerance;
            else
                checks_below_tolerance = 0;
            if (checks_below_tolerance == 2)
            {
                lanczos_solution.lanczos_converged = true;
                break;
            }
        }
    }

    if (rank == 0)
    {
        for (const LanczosRecursion &recursion : recursions)
            lanczos_solution.lanczos_poles.push_back(diagonalize_lanczos_recursion(recursion));
    }
    return lanczos_solution;
}

} // namespace libbse
