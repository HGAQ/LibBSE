#include "bse/elpa_solver.h"
#include "bse/lanczos_spectrum.h"
#include "interface/librpa_api.h"

#include <mpi.h>

#include <cmath>
#include <complex>
#include <iostream>
#include <random>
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

// Lorentz-broadened pole sum: D(w) = sum_j weight_j (g/pi) / ((w - E_j)^2 + g^2)
double broadened_pole_sum(const std::vector<double> &pole_energies,
                          const std::vector<double> &pole_weights, double energy,
                          double half_width)
{
    double pole_sum = 0.0;
    for (std::size_t pole = 0; pole < pole_energies.size(); ++pole)
    {
        const double energy_difference = energy - pole_energies[pole];
        pole_sum += pole_weights[pole] * half_width
                    / (libbse::Constants::pi
                       * (energy_difference * energy_difference + half_width * half_width));
    }
    return pole_sum;
}

// Lanczos poles against the eigenstates of ELPA for a random Hermitian matrix.
void test_random_hermitian_matrix(const librpa_int::BlacsCtxtHandler &blacs, int dimension,
                                  int block_size, int rank)
{
    librpa_int::ArrayDesc descriptor(blacs);
    require(descriptor.init(dimension, dimension, block_size, block_size, 0, 0) == 0,
            "failed to initialize the test descriptor");

    // The same random numbers on every rank: A_ij = conj(A_ji), spectrum in about [1, 3].
    std::mt19937 random_generator(20261224);
    std::uniform_real_distribution<double> random_element(-1.0, 1.0);
    const double element_scale = 0.4 / std::sqrt(static_cast<double>(dimension));
    std::vector<Complex> hermitian_matrix(static_cast<std::size_t>(dimension) * dimension);
    for (int column = 0; column < dimension; ++column)
    {
        for (int row = 0; row <= column; ++row)
        {
            Complex matrix_element(element_scale * random_element(random_generator),
                                   element_scale * random_element(random_generator));
            if (row == column)
                matrix_element = 2.0 + matrix_element.real();
            hermitian_matrix[static_cast<std::size_t>(column) * dimension + row] = matrix_element;
            hermitian_matrix[static_cast<std::size_t>(row) * dimension + column] =
                std::conj(matrix_element);
        }
    }
    std::vector<Complex> matrix_local(static_cast<std::size_t>(descriptor.lld())
                                      * descriptor.n_loc());
    for (int local_column = 0; local_column < descriptor.n_loc(); ++local_column)
    {
        for (int local_row = 0; local_row < descriptor.m_loc(); ++local_row)
        {
            matrix_local[static_cast<std::size_t>(local_column) * descriptor.lld() + local_row] =
                hermitian_matrix[static_cast<std::size_t>(descriptor.indx_l2g_c(local_column))
                                     * dimension
                                 + descriptor.indx_l2g_r(local_row)];
        }
    }

    // Eigenstates A X_S = W_S X_S (ELPA overwrites its input).
    std::vector<Complex> elpa_matrix_local = matrix_local;
    std::vector<Complex> eigenvectors_local(matrix_local.size());
    std::vector<double> eigenvalues(static_cast<std::size_t>(dimension));
    libbse::solve_hermitian_eigenvectors_elpa(elpa_matrix_local.data(), descriptor,
                                              eigenvalues.data(), eigenvectors_local.data());

    // Start vectors: two random ones, the zero vector, and a unit vector.
    const int start_vector_count = 4;
    std::vector<Complex> start_vectors(static_cast<std::size_t>(start_vector_count) * dimension);
    for (int row = 0; row < dimension; ++row)
    {
        start_vectors[row] =
            Complex(random_element(random_generator), random_element(random_generator));
        start_vectors[static_cast<std::size_t>(dimension) + row] =
            Complex(random_element(random_generator), 0.3 * row / dimension);
    }
    start_vectors[static_cast<std::size_t>(3) * dimension + dimension / 2] = 2.0;

    // weight_S = |<u|X_S>|^2
    std::vector<Complex> state_overlaps(static_cast<std::size_t>(start_vector_count) * dimension);
    for (int vector = 0; vector < start_vector_count; ++vector)
    {
        for (int local_column = 0; local_column < descriptor.n_loc(); ++local_column)
        {
            Complex local_overlap{};
            for (int local_row = 0; local_row < descriptor.m_loc(); ++local_row)
            {
                local_overlap +=
                    std::conj(start_vectors[static_cast<std::size_t>(vector) * dimension
                                            + descriptor.indx_l2g_r(local_row)])
                    * eigenvectors_local[static_cast<std::size_t>(local_column) * descriptor.lld()
                                         + local_row];
            }
            state_overlaps[static_cast<std::size_t>(vector) * dimension
                           + descriptor.indx_l2g_c(local_column)] = local_overlap;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, state_overlaps.data(), 2 * start_vector_count * dimension,
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    const double half_width = 0.02;
    const libbse::LanczosSolution lanczos_solution = libbse::solve_lanczos_poles(
        matrix_local, descriptor, start_vectors, start_vector_count, half_width, 1.0e-12, 2000);
    require(lanczos_solution.lanczos_converged, "the Lanczos recursion did not converge");
    if (rank != 0) return;
    require(static_cast<int>(lanczos_solution.lanczos_poles.size()) == start_vector_count,
            "wrong number of Lanczos pole sets");
    require(lanczos_solution.lanczos_poles[2].energies_ry.empty(),
            "the zero start vector has poles");

    for (int vector = 0; vector < start_vector_count; ++vector)
    {
        std::vector<double> exact_weights(static_cast<std::size_t>(dimension));
        double exact_weight_sum = 0.0;
        for (int state = 0; state < dimension; ++state)
        {
            exact_weights[state] =
                std::norm(state_overlaps[static_cast<std::size_t>(vector) * dimension + state]);
            exact_weight_sum += exact_weights[state];
        }
        const libbse::LanczosPoles &poles = lanczos_solution.lanczos_poles[vector];
        double pole_weight_sum = 0.0;
        for (const double pole_weight : poles.weights)
            pole_weight_sum += pole_weight;
        require(std::abs(pole_weight_sum - exact_weight_sum) <= 1.0e-10 * (1.0 + exact_weight_sum),
                "the Lanczos weights do not sum to the squared norm of the start vector");
        for (double energy = 0.5; energy < 3.5; energy += 0.01)
        {
            const double exact_density =
                broadened_pole_sum(eigenvalues, exact_weights, energy, half_width);
            const double lanczos_density =
                broadened_pole_sum(poles.energies_ry, poles.weights, energy, half_width);
            require(std::abs(lanczos_density - exact_density) <= 1.0e-8 * (1.0 + exact_weight_sum),
                    "the Lanczos spectrum differs from the spectrum of the eigenstates");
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
    LibRPA_API::initialize();
    int status = 0;
    try
    {
        librpa_int::BlacsCtxtHandler blacs(MPI_COMM_WORLD);
        blacs.init();
        blacs.set_square_grid();
        // A short recursion that ends by itself, and a longer one.
        test_random_hermitian_matrix(blacs, 12, 2, rank);
        test_random_hermitian_matrix(blacs, 301, 8, rank);
    }
    catch (const std::exception &error)
    {
        std::cerr << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        status = 1;
    }
    LibRPA_API::finalize();
    MPI_Finalize();
    return status;
}
