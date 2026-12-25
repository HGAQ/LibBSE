#include "bse/distributed_amplitudes.h"
#include "bse/elpa_solver.h"
#include "bse/matrix_checks.h"
#include "bse/spectrum.h"
#include "interface/librpa_api.h"

#include <mpi.h>

#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using libbse::Complex;

void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

void require_close(double actual, double expected, double tolerance,
                   const std::string &message)
{
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error(message + ": actual=" + std::to_string(actual)
                                 + ", expected=" + std::to_string(expected));
}

void require_close(Complex actual, Complex expected, double tolerance,
                   const std::string &message)
{
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error(message);
}

librpa_int::ArrayDesc make_descriptor(const librpa_int::BlacsCtxtHandler &blacs,
                                      int dimension)
{
    librpa_int::ArrayDesc descriptor(blacs);
    if (descriptor.init(dimension, dimension, 1, 1, 0, 0) != 0)
        throw std::runtime_error("failed to initialize test matrix descriptor");
    return descriptor;
}

std::vector<Complex> localize(const std::vector<Complex> &global,
                              const librpa_int::ArrayDesc &descriptor)
{
    require(global.size() == static_cast<std::size_t>(descriptor.m()) * descriptor.n(),
            "invalid dense matrix supplied to localize");
    std::vector<Complex> local(static_cast<std::size_t>(descriptor.lld())
                               * descriptor.n_loc());
    for (int local_column = 0; local_column < descriptor.n_loc(); ++local_column)
    {
        const int global_column = descriptor.indx_l2g_c(local_column);
        for (int local_row = 0; local_row < descriptor.m_loc(); ++local_row)
        {
            const int global_row = descriptor.indx_l2g_r(local_row);
            local[static_cast<std::size_t>(local_row)
                  + local_column * descriptor.lld()]
                = global[static_cast<std::size_t>(global_row)
                         + global_column * descriptor.m()];
        }
    }
    return local;
}

std::vector<Complex> globalize(const std::vector<Complex> &local,
                               const librpa_int::ArrayDesc &descriptor)
{
    require(local.size() == static_cast<std::size_t>(descriptor.lld())
                                * descriptor.n_loc(),
            "invalid local matrix supplied to globalize");
    std::vector<Complex> global(static_cast<std::size_t>(descriptor.m())
                                * descriptor.n());
    for (int local_column = 0; local_column < descriptor.n_loc(); ++local_column)
    {
        const int global_column = descriptor.indx_l2g_c(local_column);
        for (int local_row = 0; local_row < descriptor.m_loc(); ++local_row)
        {
            const int global_row = descriptor.indx_l2g_r(local_row);
            global[static_cast<std::size_t>(global_row)
                   + global_column * descriptor.m()]
                = local[static_cast<std::size_t>(local_row)
                        + local_column * descriptor.lld()];
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, global.data(), static_cast<int>(global.size()),
                  MPI_C_DOUBLE_COMPLEX, MPI_SUM, descriptor.comm());
    return global;
}

std::vector<Complex> deterministic_hermitian(int dimension)
{
    std::vector<Complex> matrix(static_cast<std::size_t>(dimension) * dimension);
    for (int column = 0; column < dimension; ++column)
    {
        for (int row = column; row < dimension; ++row)
        {
            Complex value;
            if (row == column)
                value = Complex(20.0 + 0.2 * row, 0.0);
            else
                value = Complex(0.05 * (row + column + 1),
                                0.03 * (row - column));
            matrix[static_cast<std::size_t>(row) + column * dimension] = value;
            matrix[static_cast<std::size_t>(column) + row * dimension]
                = std::conj(value);
        }
    }
    return matrix;
}

std::vector<Complex> deterministic_symmetric(int dimension)
{
    std::vector<Complex> matrix(static_cast<std::size_t>(dimension) * dimension);
    for (int column = 0; column < dimension; ++column)
    {
        for (int row = column; row < dimension; ++row)
        {
            const Complex value(0.02 * (row + column + 1),
                                0.01 * (row + 2 * column + 1));
            matrix[static_cast<std::size_t>(row) + column * dimension] = value;
            matrix[static_cast<std::size_t>(column) + row * dimension] = value;
        }
    }
    return matrix;
}

std::vector<Complex> full_bse_matrix(const std::vector<Complex> &a,
                                     const std::vector<Complex> &a_minus,
                                     const std::vector<Complex> &b,
                                     int dimension)
{
    const int full_dimension = 2 * dimension;
    std::vector<Complex> result(static_cast<std::size_t>(full_dimension)
                                * full_dimension);
    for (int column = 0; column < dimension; ++column)
        for (int row = 0; row < dimension; ++row)
        {
            const Complex av = a[static_cast<std::size_t>(row) + column * dimension];
            const Complex bv = b[static_cast<std::size_t>(row) + column * dimension];
            result[static_cast<std::size_t>(row) + column * full_dimension] = av;
            result[static_cast<std::size_t>(row)
                   + (column + dimension) * full_dimension] = bv;
            result[static_cast<std::size_t>(row + dimension)
                   + column * full_dimension] = -std::conj(b[column + row * dimension]);
            result[static_cast<std::size_t>(row + dimension)
                   + (column + dimension) * full_dimension] = -std::conj(a_minus[row + column * dimension]);
        }
    return result;
}

void test_distributed_matrix_checks(
    const librpa_int::BlacsCtxtHandler &blacs)
{
    constexpr int dimension = 5;
    constexpr double threshold = 1.0e-12;
    const auto descriptor = make_descriptor(blacs, dimension);

    auto global_a = deterministic_hermitian(dimension);
    auto local_a = localize(global_a, descriptor);
    const auto hermitian = libbse::check_hermitian(
        local_a, descriptor, threshold);
    require(hermitian.passed, "distributed Hermitian check rejected A");
    require(hermitian.difference_norm < threshold,
            "Hermitian difference norm is too large");

    global_a[1] += Complex(0.1, 0.2);
    local_a = localize(global_a, descriptor);
    const auto nonhermitian = libbse::check_hermitian(
        local_a, descriptor, threshold);
    require(!nonhermitian.passed,
            "distributed Hermitian check accepted a non-Hermitian A");
    require(nonhermitian.difference_norm > threshold,
            "non-Hermitian difference norm is too small");

    auto global_b = deterministic_symmetric(dimension);
    auto local_b = localize(global_b, descriptor);
    const auto symmetric = libbse::check_symmetric(
        local_b, descriptor, threshold);
    require(symmetric.passed, "distributed symmetric check rejected B");
    require(symmetric.difference_norm < threshold,
            "symmetric difference norm is too large");

    global_b[1] += Complex(0.1, 0.2);
    local_b = localize(global_b, descriptor);
    const auto nonsymmetric = libbse::check_symmetric(
        local_b, descriptor, threshold);
    require(!nonsymmetric.passed,
            "distributed symmetric check accepted a nonsymmetric B");
    require(nonsymmetric.difference_norm > threshold,
            "nonsymmetric difference norm is too small");
}

void test_skew_solver_reference(const librpa_int::BlacsCtxtHandler &blacs)
{
    constexpr int dimension = 2;
    auto pair_descriptor = make_descriptor(blacs, dimension);
    auto full_descriptor = make_descriptor(blacs, 2 * dimension);
    const std::vector<Complex> global_a = {
        {3.0, 0.0}, {0.5, -1.0}, {0.5, 1.0}, {6.0, 0.0}};
    const std::vector<Complex> global_b = {
        {1.2, 0.6}, {0.4, 0.5}, {0.4, 0.5}, {1.4, 0.3}};
    auto a = localize(global_a, pair_descriptor);
    auto b = localize(global_b, pair_descriptor);

    const auto solution = libbse::solve_full_elpa(
        a, b, pair_descriptor, full_descriptor, dimension);
    require(solution.energies_ry.size() == dimension,
            "full solver returned the wrong number of positive eigenvalues");
    // Stores the negative branch first. LibBSE exposes the equivalent
    // positive branch used for excitation energies.
    require_close(solution.energies_ry[0], 2.299184312, 1.0e-8,
                  "first skew-solver reference eigenvalue differs");
    require_close(solution.energies_ry[1], 6.127295611, 1.0e-8,
                  "second skew-solver reference eigenvalue differs");
}

void test_batched_redistribution(const librpa_int::BlacsCtxtHandler &blacs)
{
    require(libbse::amplitude_offset(367415, 15309, 15308) == 5624771543ULL,
            "large amplitude offset overflowed before conversion");
    librpa_int::ArrayDesc descriptor(blacs);
    require(descriptor.init(11, 13, 2, 3, 0, 0) == 0, "invalid rectangular descriptor");
    std::vector<Complex> global(11 * 13);
    for (int c = 0; c < 13; ++c)
        for (int r = 0; r < 11; ++r)
            global[r + 11 * c] = Complex(1000 * c + r, c - 7 * r);
    const auto source = localize(global, descriptor);
    // Nonzero offsets, unequal pair partitions, and incomplete last batches.
    for (int dimension : {7, 1})
    {
        const auto reference = libbse::redistribute_amplitudes(
            MPI_COMM_WORLD, source, descriptor, 2, 3, dimension, 9);
        for (int budget : {dimension, 2 * dimension})
        {
            const auto chunked = libbse::redistribute_amplitudes(
                MPI_COMM_WORLD, source, descriptor, 2, 3, dimension, 9, budget);
            require(chunked.values == reference.values, "batch sizes changed eigenvectors");
            for (int state = 0; state < 9; ++state)
                for (int pair = 0; pair < chunked.local_pairs; ++pair)
                    require(chunked(state, pair) == global[
                        2 + chunked.first_pair + pair + 11 * (3 + state)],
                        "batched submatrix differs from independent global reference");
        }
    }
    require(source == localize(global, descriptor), "redistribution modified source");
}

void test_tda_solver_residual(const librpa_int::BlacsCtxtHandler &blacs)
{
    constexpr int dimension = 5;
    auto descriptor = make_descriptor(blacs, dimension);
    const auto original = deterministic_hermitian(dimension);
    auto matrix = localize(original, descriptor);
    const auto solution = libbse::solve_tda_elpa(matrix, descriptor, dimension);
    const auto vectors = globalize(solution.vectors_local, descriptor);
    const auto distributed = libbse::redistribute_amplitudes(
        MPI_COMM_WORLD, solution.vectors_local, descriptor,
        0, 0, dimension, dimension, dimension);

    for (int state = 0; state < dimension; ++state)
        for (int local_pair = 0; local_pair < distributed.local_pairs;
             ++local_pair)
        {
            const int pair = distributed.first_pair + local_pair;
            require_close(
                distributed(state, local_pair),
                vectors[static_cast<std::size_t>(pair)
                        + state * dimension],
                1.0e-13,
                "distributed TDA amplitude differs from ELPA eigenvector");
        }

    const auto one_batch = libbse::redistribute_amplitudes(
        MPI_COMM_WORLD, solution.vectors_local, descriptor, 0, 0, dimension, dimension);
    require(one_batch.values == distributed.values, "ELPA vectors changed under batching");
    libbse::InputParameters options;
    options.nocc = 1;
    options.nvirt = dimension;
    libbse::FineVelocityMo velocity;
    velocity.nk = 1;
    velocity.nbands = dimension + 1;
    velocity.first_pair = distributed.first_pair;
    velocity.local_pairs = distributed.local_pairs;
    velocity.gaps_ha.assign(distributed.local_pairs, 0.75);
    velocity.values.resize(3 * distributed.local_pairs);
    for (int axis = 0; axis < 3; ++axis)
        for (int pair = 0; pair < distributed.local_pairs; ++pair)
            velocity.values[axis * distributed.local_pairs + pair] =
                Complex((axis + 1) * (pair + distributed.first_pair + 1), axis - pair);
    const auto d1 = libbse::velocity_gauge_transition_dipoles_mpi(
        MPI_COMM_WORLD, options, velocity, one_batch, nullptr);
    const auto dn = libbse::velocity_gauge_transition_dipoles_mpi(
        MPI_COMM_WORLD, options, velocity, distributed, nullptr);
    const auto p1 = libbse::tda_transition_momenta_mpi(
        MPI_COMM_WORLD, options, velocity, one_batch);
    const auto pn = libbse::tda_transition_momenta_mpi(
        MPI_COMM_WORLD, options, velocity, distributed);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        require(d1 == dn && p1 == pn, "batching changed x/y/z optical contractions");
        const auto s1 = libbse::broaden_oscillator_spectrum(options,
            libbse::calculate_oscillator_strengths(solution.energies_ry, d1, 1));
        const auto sn = libbse::broaden_oscillator_spectrum(options,
            libbse::calculate_oscillator_strengths(solution.energies_ry, dn, 1));
        require(s1.size() == sn.size(), "spectrum dimensions changed");
        for (std::size_t i = 0; i < s1.size(); ++i)
            require(s1[i].energy_ev == sn[i].energy_ev
                    && s1[i].directional == sn[i].directional,
                    "batching changed x/y/z broadened spectra");
    }

    for (int state = 0; state < dimension; ++state)
        for (int row = 0; row < dimension; ++row)
        {
            Complex hv{};
            for (int column = 0; column < dimension; ++column)
                hv += original[static_cast<std::size_t>(row) + column * dimension]
                      * vectors[static_cast<std::size_t>(column) + state * dimension];
            const Complex omega_v = solution.energies_ry[state]
                                    * vectors[static_cast<std::size_t>(row)
                                              + state * dimension];
            require_close(hv, omega_v, 1.0e-10, "TDA ELPA residual exceeds tolerance");
        }

    // A single transition leaves empty tiles on every multi-rank grid.
    auto tiny = make_descriptor(blacs, 1);
    auto scalar = localize({Complex(2.5)}, tiny);
    const auto one = libbse::solve_tda_elpa(scalar, tiny, 1);
    require_close(one.energies_ry.at(0), 2.5, 1.e-12, "incorrect scalar TDA energy");
    require_close(std::abs(globalize(one.vectors_local, tiny).at(0)), 1., 1.e-12,
                  "incorrect scalar TDA amplitude");
}

void test_full_solver_residual_and_metric(
    const librpa_int::BlacsCtxtHandler &blacs, bool finite_q)
{
    constexpr int dimension = 5;
    constexpr int full_dimension = 2 * dimension;
    auto pair_descriptor = make_descriptor(blacs, dimension);
    auto full_descriptor = make_descriptor(blacs, full_dimension);
    const auto original_a = deterministic_hermitian(dimension);
    auto original_minus = original_a;
    auto original_b = deterministic_symmetric(dimension);
    if (finite_q)
    {
        // A(-Q) differs in energies and phases. B(Q) is not symmetric.
        original_minus[0] += 1.5;
        original_minus[1] += Complex(0.3, -0.5);
        original_minus[dimension] = std::conj(original_minus[1]);
        original_b[1] += Complex(0.9, 0.2);
    }
    auto a = localize(original_a, pair_descriptor);
    auto b = localize(original_b, pair_descriptor);
    auto am = localize(original_minus, pair_descriptor);
    const auto solution = finite_q
        ? libbse::solve_full_finite_q_elpa(a, am, b, pair_descriptor, full_descriptor, -1)
        : libbse::solve_full_elpa(a, b, pair_descriptor, full_descriptor, dimension);
    const auto hamiltonian = full_bse_matrix(original_a, original_minus, original_b, dimension);
    const auto vectors = globalize(solution.vectors_local, full_descriptor);
    const auto distributed_x = libbse::redistribute_amplitudes(
        MPI_COMM_WORLD, solution.vectors_local, full_descriptor,
        0, dimension, dimension, dimension, 2 * dimension);
    const auto distributed_y = libbse::redistribute_amplitudes(
        MPI_COMM_WORLD, solution.vectors_local, full_descriptor,
        dimension, dimension, dimension, dimension, 2 * dimension);

    for (int state = 0; state < dimension; ++state)
        for (int local_pair = 0;
             local_pair < distributed_x.local_pairs; ++local_pair)
        {
            const int pair = distributed_x.first_pair + local_pair;
            const auto column_offset = static_cast<std::size_t>(dimension + state)
                                       * full_dimension;
            require_close(distributed_x(state, local_pair),
                          vectors[column_offset + pair], 1.0e-13,
                          "distributed full-BSE X amplitude differs");
            require_close(distributed_y(state, local_pair),
                          vectors[column_offset + dimension + pair], 1.0e-13,
                          "distributed full-BSE Y amplitude differs");
        }

    for (int state = 0; state < dimension; ++state)
    {
        const int vector_column = dimension + state;
        for (int row = 0; row < full_dimension; ++row)
        {
            Complex hv{};
            for (int column = 0; column < full_dimension; ++column)
                hv += hamiltonian[static_cast<std::size_t>(row)
                                  + column * full_dimension]
                      * vectors[static_cast<std::size_t>(column)
                                + vector_column * full_dimension];
            const Complex omega_v = solution.energies_ry[state]
                                    * vectors[static_cast<std::size_t>(row)
                                              + vector_column * full_dimension];
            require_close(hv, omega_v, 1.0e-9,
                          "full-BSE ELPA residual exceeds tolerance");
        }
    }

    for (int left = 0; left < dimension; ++left)
        for (int right = 0; right < dimension; ++right)
        {
            Complex metric{};
            for (int row = 0; row < dimension; ++row)
            {
                const Complex left_x = vectors[
                    static_cast<std::size_t>(row)
                    + (dimension + left) * full_dimension];
                const Complex right_x = vectors[
                    static_cast<std::size_t>(row)
                    + (dimension + right) * full_dimension];
                const Complex left_y = vectors[
                    static_cast<std::size_t>(row + dimension)
                    + (dimension + left) * full_dimension];
                const Complex right_y = vectors[
                    static_cast<std::size_t>(row + dimension)
                    + (dimension + right) * full_dimension];
                metric += std::conj(left_x) * right_x
                          - std::conj(left_y) * right_y;
            }
            require_close(metric, left == right ? Complex(1.0) : Complex{}, 1.0e-9,
                          "full-BSE symplectic eigenvector metric is incorrect");
        }

    if (!finite_q) return;
    // Partial spectrum with a block boundary cutting through the Q/-Q split.
    librpa_int::ArrayDesc blocked(blacs);
    require(blocked.init(full_dimension, full_dimension, 2, 2, 0, 0) == 0,
            "cannot initialize blocked descriptor");
    a = localize(original_a, pair_descriptor);
    b = localize(original_b, pair_descriptor);
    am = localize(original_minus, pair_descriptor);
    std::vector<double> opposite;
    const auto partial = libbse::solve_full_finite_q_elpa(
        a, am, b, pair_descriptor, blocked, 2, &opposite);
    require(partial.energies_ry.size() == 2, "incorrect number of positive roots");
    require(opposite.size() == 2 && opposite[0] > 0. && opposite[0] <= opposite[1],
            "incorrect opposite spectrum");
    const auto partial_vectors = globalize(partial.vectors_local, blocked);
    for (int state = 0; state < 2; ++state)
    {
        require_close(partial.energies_ry[state], solution.energies_ry[state], 1.e-10,
                      "incorrect partial spectrum");
        Complex overlap{};
        for (int row = 0; row < full_dimension; ++row)
        {
            const auto i = row + (dimension + state) * full_dimension;
            overlap += (row < dimension ? 1. : -1.) * std::conj(vectors[i]) * partial_vectors[i];
        }
        require_close(std::abs(overlap), 1., 1.e-9, "incorrect partial eigenvector");
        const int start = (dimension - 1 - state) * full_dimension;
        double metric = 0.;
        for (int row = 0; row < full_dimension; ++row)
        {
            Complex hv{};
            for (int col = 0; col < full_dimension; ++col)
                hv += hamiltonian[row + col * full_dimension] * partial_vectors[start + col];
            const Complex z = partial_vectors[start + row];
            require_close(hv, -opposite[state] * z, 1.e-9, "incorrect opposite eigenvector");
            metric += (row < dimension ? 1. : -1.) * std::norm(z);
        }
        require_close(metric, -1., 1.e-9, "incorrect negative mode metric");
    }
    auto unstable = original_a;
    unstable[0] = -1.;
    a = localize(unstable, pair_descriptor);
    b = localize(original_b, pair_descriptor);
    am = localize(original_minus, pair_descriptor);
    try { libbse::solve_full_finite_q_elpa(a, am, b, pair_descriptor, full_descriptor, -1); }
    catch (const std::runtime_error &e)
    {
        if (std::string(e.what()).find("not positive definite") != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("indefinite stability matrix was accepted");
}

// Coulomb square-root eigensolver helpers: all eigenpairs, ascending order,
// residual H z = lambda z and orthonormal Z^H Z = I, complex and real.
void test_coulomb_eigenvector_helpers(const librpa_int::BlacsCtxtHandler &blacs)
{
    constexpr int dimension = 7;
    auto descriptor = make_descriptor(blacs, dimension);
    const auto coulomb_test_hermitian = deterministic_hermitian(dimension);
    const std::size_t coulomb_test_local_size =
        static_cast<std::size_t>(descriptor.lld()) * descriptor.n_loc();

    // Complex Hermitian helper.
    auto coulomb_test_matrix_local = localize(coulomb_test_hermitian, descriptor);
    std::vector<Complex> coulomb_test_vectors_local(coulomb_test_local_size);
    std::vector<double> coulomb_test_eigenvalues(dimension);
    libbse::solve_hermitian_eigenvectors_elpa(coulomb_test_matrix_local.data(), descriptor,
                                              coulomb_test_eigenvalues.data(),
                                              coulomb_test_vectors_local.data());
    const auto coulomb_test_vectors = globalize(coulomb_test_vectors_local, descriptor);

    // Real symmetric helper on Re(H); the real local arrays use the same layout.
    std::vector<double> coulomb_test_real_local(coulomb_test_local_size);
    const auto coulomb_test_hermitian_local = localize(coulomb_test_hermitian, descriptor);
    for (std::size_t index = 0; index < coulomb_test_local_size; ++index)
    {
        coulomb_test_real_local[index] = coulomb_test_hermitian_local[index].real();
    }
    std::vector<double> coulomb_test_real_vectors_local(coulomb_test_local_size);
    std::vector<double> coulomb_test_real_eigenvalues(dimension);
    libbse::solve_symmetric_eigenvectors_elpa(coulomb_test_real_local.data(), descriptor,
                                              coulomb_test_real_eigenvalues.data(),
                                              coulomb_test_real_vectors_local.data());
    std::vector<Complex> coulomb_test_real_vectors_as_complex_local(coulomb_test_local_size);
    for (std::size_t index = 0; index < coulomb_test_local_size; ++index)
    {
        coulomb_test_real_vectors_as_complex_local[index] =
            Complex(coulomb_test_real_vectors_local[index], 0.0);
    }
    const auto coulomb_test_real_vectors =
        globalize(coulomb_test_real_vectors_as_complex_local, descriptor);

    for (int case_index = 0; case_index < 2; ++case_index)
    {
        const bool real_case = case_index == 1;
        const auto &eigenvalues = real_case ? coulomb_test_real_eigenvalues
                                            : coulomb_test_eigenvalues;
        const auto &vectors = real_case ? coulomb_test_real_vectors : coulomb_test_vectors;
        for (int state = 1; state < dimension; ++state)
            require(eigenvalues[state] >= eigenvalues[state - 1],
                    "ELPA Coulomb eigenvalues are not ascending");
        for (int state = 0; state < dimension; ++state)
        {
            for (int row = 0; row < dimension; ++row)
            {
                // (H z)_row, with H = Re(H) in the real case
                Complex coulomb_test_hz{};
                for (int column = 0; column < dimension; ++column)
                {
                    Complex coulomb_test_element =
                        coulomb_test_hermitian[static_cast<std::size_t>(row) + column * dimension];
                    if (real_case) coulomb_test_element = coulomb_test_element.real();
                    coulomb_test_hz += coulomb_test_element
                                       * vectors[static_cast<std::size_t>(column)
                                                 + state * dimension];
                }
                const Complex coulomb_test_lambda_z =
                    eigenvalues[state] * vectors[static_cast<std::size_t>(row) + state * dimension];
                require_close(coulomb_test_hz, coulomb_test_lambda_z, 1.0e-10,
                              "ELPA Coulomb eigenpair residual exceeds tolerance");
            }
            for (int other_state = 0; other_state < dimension; ++other_state)
            {
                // (Z^H Z)_{state, other_state} = delta
                Complex coulomb_test_overlap{};
                for (int row = 0; row < dimension; ++row)
                    coulomb_test_overlap +=
                        std::conj(vectors[static_cast<std::size_t>(row) + state * dimension])
                        * vectors[static_cast<std::size_t>(row) + other_state * dimension];
                require_close(coulomb_test_overlap,
                              Complex(state == other_state ? 1.0 : 0.0, 0.0), 1.0e-12,
                              "ELPA Coulomb eigenvectors are not orthonormal");
            }
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int local_status = 0;
    bool librpa_initialized = false;
    try
    {
        if (provided < MPI_THREAD_FUNNELED)
            throw std::runtime_error("MPI does not provide MPI_THREAD_FUNNELED");
        LibRPA_API::initialize();
        librpa_initialized = true;
        {
            librpa_int::BlacsCtxtHandler blacs(MPI_COMM_WORLD);
            blacs.init();
            blacs.set_square_grid();
            test_batched_redistribution(blacs);
            test_distributed_matrix_checks(blacs);
            test_skew_solver_reference(blacs);
            test_tda_solver_residual(blacs);
            test_full_solver_residual_and_metric(blacs, false);
            test_full_solver_residual_and_metric(blacs, true);
            test_coulomb_eigenvector_helpers(blacs);
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << "rank " << rank << ": " << error.what() << '\n';
        local_status = 1;
    }

    if (librpa_initialized) LibRPA_API::finalize();
    int global_status = 0;
    MPI_Allreduce(&local_status, &global_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return global_status;
}
