#include "utils/memory_views.h"
#include "elpa_solver.h"
#include "interface/librpa_api.h"
#include <../src/math/scalapack_connector.h>

#include <elpa/elpa.h>

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Distributed triangular solve. The LibRPA connector only declares PZPOTRF.
extern "C" void pztrsm_(const char *, const char *, const char *, const char *,
                        const int *, const int *, const std::complex<double> *,
                        const std::complex<double> *, const int *, const int *, const int *,
                        std::complex<double> *, const int *, const int *, const int *);

namespace libbse
{
namespace
{

void check_elpa(int status, const char *operation)
{
    if (status != ELPA_OK)
        throw std::runtime_error(std::string("ELPA failure in ") + operation
                                 + ": status " + std::to_string(status));
}

elpa_t make_elpa_handle(const librpa_int::ArrayDesc &descriptor, int nev)
{
    int status = ELPA_OK;
    const auto handle = elpa_allocate(&status);
    check_elpa(status, "allocation");
    elpa_set(handle, "na", descriptor.m(), &status);
    check_elpa(status, "setting matrix dimension");
    elpa_set(handle, "nev", nev, &status);
    check_elpa(status, "setting nev");
    elpa_set(handle, "local_nrows", descriptor.m_loc(), &status);
    check_elpa(status, "setting local rows");
    elpa_set(handle, "local_ncols", descriptor.n_loc(), &status);
    check_elpa(status, "setting local columns");
    elpa_set(handle, "nblk", descriptor.mb(), &status);
    check_elpa(status, "setting block size");
    elpa_set(handle, "mpi_comm_parent", MPI_Comm_c2f(descriptor.comm()), &status);
    check_elpa(status, "setting MPI communicator");
    elpa_set(handle, "blacs_context", descriptor.ictxt(), &status);
    check_elpa(status, "setting BLACS context");
    elpa_set(handle, "process_row", descriptor.myprow(), &status);
    check_elpa(status, "setting process row");
    elpa_set(handle, "process_col", descriptor.mypcol(), &status);
    check_elpa(status, "setting process column");
    elpa_set(handle, "solver", ELPA_SOLVER_2STAGE, &status);
    check_elpa(status, "selecting two-stage solver");
    elpa_set(handle, "omp_threads", omp_get_max_threads(), &status);
    // MPI-only ELPA builds accept exactly one thread even if the calling
    // program and its RI contractions use OpenMP.
    if (status == ELPA_ERROR_ENTRY_INVALID_VALUE && omp_get_max_threads() > 1)
        elpa_set(handle, "omp_threads", 1, &status);
    check_elpa(status, "setting OpenMP threads");
    check_elpa(elpa_setup(handle), "setup");
    return handle;
}

template <typename Function>
void fill_pair_block(const std::vector<Complex> &matrix_a,
                     const std::vector<Complex> &matrix_b,
                     const librpa_int::ArrayDesc &pair_descriptor,
                     std::vector<double> &temporary,
                     Function &&function)
{
#pragma omp parallel for schedule(static)
    for (int column = 0; column < pair_descriptor.n_loc(); ++column)
    {
        for (int row = 0; row < pair_descriptor.m_loc(); ++row)
        {
            const auto index = static_cast<std::size_t>(column)
                               * pair_descriptor.lld() + row;
            temporary[index] = function(matrix_a[index], matrix_b[index]);
        }
    }
}

void copy_pair_block(const std::vector<double> &source,
                     const librpa_int::ArrayDesc &pair_descriptor,
                     std::vector<double> &target,
                     const librpa_int::ArrayDesc &full_descriptor,
                     int target_row, int target_column)
{
    LibRPA_API::redistribute(
        pair_descriptor.m(), pair_descriptor.n(), source.data(), 1, 1,
        pair_descriptor, target.data(), target_row, target_column,
        full_descriptor);
}

void hermitian_eigenvectors(Complex *matrix_local,
                            const librpa_int::ArrayDesc &descriptor,
                            int nev, double *eigenvalues, Complex *eigenvectors_local)
{
    if (descriptor.m() != descriptor.n())
        throw std::invalid_argument("ELPA Hermitian eigensolver needs a square matrix");
    if (descriptor.mb() != descriptor.nb())
        throw std::invalid_argument("ELPA needs equal row and column block sizes");

    // ELPA requires a nonempty local tile on every participating rank.
    // Removing process rows/columns beyond the last block preserves the
    // local layout, so a small problem needs no matrix redistribution.
    const int n = descriptor.m();
    const int blocks = 1 + (n - 1) / descriptor.mb();
    const int rows = std::min(blocks, descriptor.nprows());
    const int cols = std::min(blocks, descriptor.npcols());
    if (rows < descriptor.nprows() || cols < descriptor.npcols())
    {
        if (descriptor.irsrc() || descriptor.icsrc())
            throw std::invalid_argument("ELPA needs a grid starting at (0,0)");
        const bool active = descriptor.myprow() < rows && descriptor.mypcol() < cols;
        MPI_Comm comm;
        MPI_Comm_split(descriptor.comm(), active ? 0 : MPI_UNDEFINED,
                       descriptor.myprow() * cols + descriptor.mypcol(), &comm);
        int failed = 0;
        if (active)
        {
            try
            {
                librpa_int::BlacsCtxtHandler grid(comm);
                grid.init();
                grid.set_grid(rows, cols);
                librpa_int::ArrayDesc compact(grid);
                if (compact.init(n, n, descriptor.mb(), descriptor.nb(), 0, 0) != 0)
                    throw std::runtime_error("cannot initialize compact ELPA grid");
                hermitian_eigenvectors(matrix_local, compact, nev, eigenvalues, eigenvectors_local);
            }
            catch (const std::exception &) { failed = 1; }
            MPI_Comm_free(&comm);
        }
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, descriptor.comm());
        if (failed) throw std::runtime_error("ELPA failed on the compact process grid");
        MPI_Bcast(eigenvalues, n, MPI_DOUBLE, descriptor.get_pnum(0, 0), descriptor.comm());
        return;
    }

    int status = ELPA_OK;
    const auto elpa_hermitian_handle = make_elpa_handle(descriptor, nev);
    // matrix * Z = Z * diag(lambda), lambda ascending.
    elpa_eigenvectors(elpa_hermitian_handle, matrix_local, eigenvalues,
                      eigenvectors_local, &status);
    const int solve_status = status;
    elpa_deallocate(elpa_hermitian_handle, &status);
    check_elpa(solve_status, "Hermitian eigenvectors");
    check_elpa(status, "deallocation");
}

} // namespace

void solve_hermitian_eigenvectors_elpa(Complex *matrix_local,
                                       const librpa_int::ArrayDesc &descriptor,
                                       double *eigenvalues,
                                       Complex *eigenvectors_local)
{
    hermitian_eigenvectors(matrix_local, descriptor, descriptor.m(), eigenvalues,
                           eigenvectors_local);
}

void solve_symmetric_eigenvectors_elpa(double *matrix_local,
                                       const librpa_int::ArrayDesc &descriptor,
                                       double *eigenvalues,
                                       double *eigenvectors_local)
{
    if (descriptor.m() != descriptor.n())
        throw std::invalid_argument("ELPA symmetric eigensolver needs a square matrix");
    if (descriptor.mb() != descriptor.nb())
        throw std::invalid_argument("ELPA needs equal row and column block sizes");

    int status = ELPA_OK;
    // Request all eigenpairs: nev = matrix dimension.
    const auto elpa_symmetric_handle = make_elpa_handle(descriptor, descriptor.m());
    // matrix * Z = Z * diag(lambda), lambda ascending.
    elpa_eigenvectors(elpa_symmetric_handle, matrix_local, eigenvalues,
                      eigenvectors_local, &status);
    check_elpa(status, "symmetric eigenvectors");
    elpa_deallocate(elpa_symmetric_handle, &status);
    check_elpa(status, "deallocation");
}

EigenSolution solve_tda_elpa(std::vector<Complex> &matrix,
                             librpa_int::ArrayDesc &descriptor,
                             int nstates)
{
    const int dimension = descriptor.m();
    if (dimension != descriptor.n())
        throw std::invalid_argument("TDA matrix must be square");
    if (nstates < 0) nstates = dimension;
    if (nstates == 0 || nstates > dimension)
        throw std::invalid_argument("invalid number of requested TDA states");

    EigenSolution result;
    auto result_memory = watch_memory("elpa_solver.result", result);
    result.energies_ry.resize(static_cast<std::size_t>(dimension));
    result.vectors_local.resize(static_cast<std::size_t>(descriptor.lld())
                                * descriptor.n_loc());
    MemoryTracker::instance().checkpoint();
    hermitian_eigenvectors(matrix.data(), descriptor, nstates, result.energies_ry.data(),
                           result.vectors_local.data());
    result.energies_ry.resize(static_cast<std::size_t>(nstates));
    return result;
}

EigenSolution solve_full_finite_q_elpa(
    std::vector<Complex> &a_q, std::vector<Complex> &a_minus_q, std::vector<Complex> &b_q,
    const librpa_int::ArrayDesc &pair, librpa_int::ArrayDesc &full, int nstates,
    std::vector<double> *opposite_energies)
{
    const int n = pair.m();
    int size = full.m();
    if (n <= 0 || n != pair.n() || size != 2LL * n || size != full.n()
        || full.mb() != full.nb())
        throw std::invalid_argument("invalid finite-Q BSE descriptors");
    if (nstates < 0) nstates = n;
    if (nstates == 0 || nstates > n)
        throw std::invalid_argument("invalid number of requested finite-Q BSE states");
    const auto block_size = static_cast<std::size_t>(pair.lld()) * pair.n_loc();
    if (a_q.size() != block_size || a_minus_q.size() != block_size || b_q.size() != block_size)
        throw std::invalid_argument("invalid distributed finite-Q BSE blocks");

    // PZPOTRF only reads the upper triangle. In particular the implicit
    // lower-left block is B_Q^H, even when B_Q != B_Q^T.
    const auto local_size = static_cast<std::size_t>(full.lld()) * full.n_loc();
    std::vector<Complex> u(local_size);
    auto u_memory = watch_memory("elpa_solver.finite_q_factor", u);
    const auto put = [&](std::vector<Complex> &block, int row, int column) {
        LibRPA_API::redistribute(n, n, block.data(), 1, 1, pair,
                                 u.data(), row, column, full);
        std::vector<Complex>().swap(block);
    };
    put(a_q, 1, 1);
    put(b_q, 1, n + 1);
    for (auto &value : a_minus_q) value = std::conj(value);
    put(a_minus_q, n + 1, n + 1);
    int one = 1, info = 0;
    char upper = 'U';
    pzpotrf_(&upper, &size, u.data(), &one, &one, full.desc, &info);
    if (info < 0) throw std::runtime_error("invalid finite-Q BSE Cholesky argument");
    if (info > 0)
        throw std::runtime_error("finite-Q BSE stability matrix is not positive definite"
                                 " at leading minor " + std::to_string(info));

    // M = U^H U. U (J M) U^-1 = U J U^H is Hermitian. Use the eigenvector
    // buffer for U J until the multiply is complete. PZPOTRF leaves the
    // strict lower triangle untouched, so clear it before the dense GEMM.
    EigenSolution result;
    auto result_memory = watch_memory("elpa_solver.finite_q_result", result);
    result.vectors_local.resize(local_size);
#pragma omp parallel for schedule(static)
    for (int col = 0; col < full.n_loc(); ++col)
    {
        const int j = full.indx_l2g_c(col);
        const auto offset = static_cast<std::size_t>(col) * full.lld();
        for (int row = 0; row < full.m_loc(); ++row)
        {
            auto &value = u[offset + row];
            if (full.indx_l2g_r(row) > j) value = Complex{};
            result.vectors_local[offset + row] = j < n ? value : -value;
        }
    }
    std::vector<Complex> h(local_size);
    auto h_memory = watch_memory("elpa_solver.finite_q_hermitian", h);
    MemoryTracker::instance().checkpoint();
    LibRPA_API::multiply('N', 'C', size, size, size, Complex(1.), result.vectors_local.data(),
                         full, u.data(), full, Complex{}, h.data(), full);
    std::vector<double> energies(size);
    // Congruence with J guarantees exactly n negative eigenvalues. ELPA
    // returns the lowest nev columns, including the whole negative sector.
    hermitian_eigenvectors(h.data(), full, n + nstates, energies.data(),
                           result.vectors_local.data());
    std::vector<Complex>().swap(h);
    if (!(energies[n - 1] < 0. && energies[n] > 0.)
        || !std::all_of(energies.begin(), energies.end(), [](double e) { return std::isfinite(e); }))
        throw std::runtime_error("invalid inertia or non-finite finite-Q BSE spectrum");
    result.energies_ry.assign(energies.begin() + n, energies.begin() + n + nstates);

    // U z = sqrt(|omega|) y gives z^H J z = sign(omega). For a paired
    // request the negative modes closest to zero describe -Q in reverse order.
    const int first = opposite_energies ? n - nstates : n;
    const int count = n + nstates - first;
    if (opposite_energies)
    {
        opposite_energies->resize(nstates);
        for (int i = 0; i < nstates; ++i)
            (*opposite_energies)[i] = -energies[n - 1 - i];
    }
    for (int col = 0; col < full.n_loc(); ++col)
    {
        const int j = full.indx_l2g_c(col);
        if (j < first || j >= n + nstates) continue;
        const auto offset = static_cast<std::size_t>(col) * full.lld();
        const double scale = std::sqrt(std::abs(energies[j]));
        for (int row = 0; row < full.m_loc(); ++row)
            result.vectors_local[offset + row] *= scale;
    }
    const int first_column = first + 1;
    const Complex alpha(1.);
    pztrsm_("L", "U", "N", "N", &size, &count, &alpha, u.data(), &one, &one,
            full.desc, result.vectors_local.data(), &one, &first_column, full.desc);
    return result;
}

EigenSolution solve_full_elpa(std::vector<Complex> &matrix_a,
                              std::vector<Complex> &matrix_b,
                              const librpa_int::ArrayDesc &pair_descriptor,
                              librpa_int::ArrayDesc &full_descriptor,
                              int nstates)
{
    const int pair_dimension = pair_descriptor.m();
    if (pair_dimension != pair_descriptor.n())
        throw std::invalid_argument("full-BSE A/B matrices must be square");
    if (nstates < 0) nstates = pair_dimension;
    if (nstates == 0 || nstates > pair_dimension)
        throw std::invalid_argument("invalid number of requested full-BSE states");

    const int full_dimension = 2 * pair_dimension;
    if (full_descriptor.m() != full_dimension
        || full_descriptor.n() != full_dimension)
        throw std::invalid_argument("invalid full-BSE matrix descriptor");
    const std::size_t pair_local_size = static_cast<std::size_t>(pair_descriptor.lld())
                                        * pair_descriptor.n_loc();
    if (matrix_a.size() != pair_local_size || matrix_b.size() != pair_local_size)
        throw std::invalid_argument("invalid distributed A/B matrix storage");

    // Real Hamiltonian representation:
    // M = {{Re(A+B), Im(A-B)}, {-Im(A+B), Re(A-B)}}.
    const std::size_t full_local_size = static_cast<std::size_t>(full_descriptor.lld())
                                        * full_descriptor.n_loc();
    std::vector<double> matrix_m(full_local_size, 0.0);
    auto matrix_m_memory = libbse::watch_memory("elpa_solver.matrix_m", matrix_m);
    std::vector<double> temporary(pair_local_size, 0.0);
    auto temporary_memory = libbse::watch_memory("elpa_solver.temporary", temporary);
    fill_pair_block(matrix_a, matrix_b, pair_descriptor, temporary,
                    [](Complex a, Complex b) { return a.real() + b.real(); });
    copy_pair_block(temporary, pair_descriptor, matrix_m, full_descriptor, 1, 1);
    fill_pair_block(matrix_a, matrix_b, pair_descriptor, temporary,
                    [](Complex a, Complex b) { return a.imag() - b.imag(); });
    copy_pair_block(temporary, pair_descriptor, matrix_m, full_descriptor,
                    1, pair_dimension + 1);
    fill_pair_block(matrix_a, matrix_b, pair_descriptor, temporary,
                    [](Complex a, Complex b) { return -a.imag() - b.imag(); });
    copy_pair_block(temporary, pair_descriptor, matrix_m, full_descriptor,
                    pair_dimension + 1, 1);
    fill_pair_block(matrix_a, matrix_b, pair_descriptor, temporary,
                    [](Complex a, Complex b) { return a.real() - b.real(); });
    copy_pair_block(temporary, pair_descriptor, matrix_m, full_descriptor,
                    pair_dimension + 1, pair_dimension + 1);
    libbse::MemoryTracker::instance().checkpoint();
    matrix_a.clear();
    libbse::MemoryTracker::instance().checkpoint();
    matrix_b.clear();
    matrix_a.shrink_to_fit();
    matrix_b.shrink_to_fit();
    libbse::MemoryTracker::instance().checkpoint();
    temporary.clear();
    temporary.shrink_to_fit();

    // Symplectic metric J = {{0,I},{-I,0}}.
    std::vector<double> matrix_j(full_local_size, 0.0);
    auto matrix_j_memory = libbse::watch_memory("elpa_solver.matrix_j", matrix_j);
#pragma omp parallel for schedule(static)
    for (int column = 0; column < full_descriptor.n_loc(); ++column)
    {
        const int global_column = full_descriptor.indx_l2g_c(column);
        for (int row = 0; row < full_descriptor.m_loc(); ++row)
        {
            const int global_row = full_descriptor.indx_l2g_r(row);
            if (global_column - global_row == pair_dimension)
                matrix_j[static_cast<std::size_t>(column) * full_descriptor.lld() + row] = 1.0;
            else if (global_row - global_column == pair_dimension)
                matrix_j[static_cast<std::size_t>(column) * full_descriptor.lld() + row] = -1.0;
        }
    }

    int status = ELPA_OK;
    const auto handle = make_elpa_handle(full_descriptor, full_dimension);
    elpa_cholesky(handle, matrix_m.data(), &status);
    check_elpa(status, "full-BSE Cholesky factorization");

    // matrix_m is the upper-triangular Cholesky factor U. Form U J U^T.
    std::vector<double> uj(full_local_size, 0.0);
    auto uj_memory = libbse::watch_memory("elpa_solver.uj", uj);
    LibRPA_API::multiply('N', 'N', full_dimension, full_dimension,
                         full_dimension, 1.0, matrix_m.data(), full_descriptor,
                         matrix_j.data(), full_descriptor, 0.0, uj.data(),
                         full_descriptor);
    LibRPA_API::multiply('N', 'T', full_dimension, full_dimension,
                         full_dimension, 1.0, uj.data(), full_descriptor,
                         matrix_m.data(), full_descriptor, 0.0, matrix_j.data(),
                         full_descriptor);
    libbse::MemoryTracker::instance().checkpoint();
    uj.clear();
    uj.shrink_to_fit();

    std::vector<double> all_energies(static_cast<std::size_t>(full_dimension));
    auto all_energies_memory = libbse::watch_memory("elpa_solver.all_energies", all_energies);
    // ELPA stores real and imaginary parts of skew eigenvectors in two planes.
    std::vector<double> skew_vectors(2 * full_local_size, 0.0);
    auto skew_vectors_memory = libbse::watch_memory("elpa_solver.skew_vectors", skew_vectors);
    elpa_skew_eigenvectors(handle, matrix_j.data(), all_energies.data(),
                           skew_vectors.data(), &status);
    check_elpa(status, "full-BSE skew eigenvectors");
    libbse::MemoryTracker::instance().checkpoint();
    matrix_j.clear();
    matrix_j.shrink_to_fit();

#pragma omp parallel for schedule(static)
    for (int column = 0; column < full_descriptor.n_loc(); ++column)
    {
        const int global_column = full_descriptor.indx_l2g_c(column);
        const double scale = std::sqrt(std::abs(all_energies[global_column]));
        if (scale == 0.0)
            continue;
        for (int row = 0; row < full_descriptor.m_loc(); ++row)
        {
            const std::size_t index = static_cast<std::size_t>(column)
                                      * full_descriptor.lld() + row;
            skew_vectors[index] /= scale;
            skew_vectors[index + full_local_size] /= scale;
        }
    }

    std::vector<double> lz_real(full_local_size, 0.0);
    auto lz_real_memory = libbse::watch_memory("elpa_solver.lz_real", lz_real);
    std::vector<double> lz_imag(full_local_size, 0.0);
    auto lz_imag_memory = libbse::watch_memory("elpa_solver.lz_imag", lz_imag);
    LibRPA_API::multiply('T', 'N', full_dimension, full_dimension,
                         full_dimension, 1.0, matrix_m.data(), full_descriptor,
                         skew_vectors.data(), full_descriptor, 0.0,
                         lz_real.data(), full_descriptor);
    LibRPA_API::multiply('T', 'N', full_dimension, full_dimension,
                         full_dimension, 1.0, matrix_m.data(), full_descriptor,
                         skew_vectors.data() + full_local_size, full_descriptor,
                         0.0, lz_imag.data(), full_descriptor);
    libbse::MemoryTracker::instance().checkpoint();
    matrix_m.clear();
    matrix_m.shrink_to_fit();
    libbse::MemoryTracker::instance().checkpoint();
    skew_vectors.clear();
    skew_vectors.shrink_to_fit();

    std::vector<Complex> lz(full_local_size);
    auto lz_memory = libbse::watch_memory("elpa_solver.lz", lz);
#pragma omp parallel for schedule(static)
    for (std::size_t index = 0; index < full_local_size; ++index)
        lz[index] = Complex(lz_real[index], lz_imag[index]);
    libbse::MemoryTracker::instance().checkpoint();
    lz_real.clear();
    libbse::MemoryTracker::instance().checkpoint();
    lz_imag.clear();
    lz_real.shrink_to_fit();
    lz_imag.shrink_to_fit();

    // Q = {{I,-iI},{-I,-iI}} / sqrt(2), then v = Q L z |Omega|^-1/2.
    std::vector<Complex> q(full_local_size, Complex{});
    auto q_memory = libbse::watch_memory("elpa_solver.q", q);
    const double inv_sqrt_two = 1.0 / std::sqrt(2.0);
#pragma omp parallel for schedule(static)
    for (int column = 0; column < full_descriptor.n_loc(); ++column)
    {
        const int global_column = full_descriptor.indx_l2g_c(column);
        for (int row = 0; row < full_descriptor.m_loc(); ++row)
        {
            const int global_row = full_descriptor.indx_l2g_r(row);
            Complex value{};
            if (global_column < pair_dimension && global_row == global_column)
                value = inv_sqrt_two;
            else if (global_column >= pair_dimension && global_row == global_column)
                value = Complex(0.0, -inv_sqrt_two);
            else if (global_row - global_column == pair_dimension)
                value = -inv_sqrt_two;
            else if (global_column - global_row == pair_dimension)
                value = Complex(0.0, -inv_sqrt_two);
            q[static_cast<std::size_t>(column) * full_descriptor.lld() + row] = value;
        }
    }

    EigenSolution result;
    auto result_memory = watch_memory("elpa_solver.result", result);
    result.vectors_local.resize(full_local_size);
    MemoryTracker::instance().checkpoint();
    LibRPA_API::multiply('N', 'N', full_dimension, full_dimension,
                         full_dimension, Complex(1.0), q.data(), full_descriptor,
                         lz.data(), full_descriptor, Complex(0.0),
                         result.vectors_local.data(), full_descriptor);

    result.energies_ry.assign(all_energies.begin() + pair_dimension,
                              all_energies.begin() + pair_dimension + nstates);
    elpa_deallocate(handle, &status);
    check_elpa(status, "deallocation");
    return result;
}

} // namespace libbse
