// Smaller auxiliary basis for the screened kernel. The test coefficients of an
// atom are built from fewer functions than its auxiliary basis has. The
// compression must find exactly that number, and the kernel elements
//   K(x, y) = sum_PQ M^P_x(kL, kR) W_PQ(q) conj(M^Q_y(kL, kR))
// (x: occupied pairs, y: virtual pairs) must stay the same.
#include "bse/auxiliary_compression.h"
#include "bse/screened_cells.h"

#include <RI/global/Tensor.h>

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using libbse::Complex;

const std::vector<std::size_t> test_auxiliary_counts{9, 7};
const std::vector<std::size_t> test_orbital_counts{3, 2};
// Independent auxiliary functions in the coefficients of each atom.
const std::vector<std::size_t> test_independent_counts{4, 3};
const std::size_t test_orbital_total = 5;
const std::size_t test_nk = 6;
const std::size_t test_nocc = 2;
const std::size_t test_nvirt = 3;
const std::array<int, 3> test_period{2, 3, 1};

void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

// The same random numbers on every rank.
class TestRandom
{
public:
    explicit TestRandom(unsigned int test_seed) : test_generator_(test_seed) {}
    double real_value() { return test_distribution_(test_generator_); }
    Complex complex_value()
    {
        const double real_part = real_value();
        const double imaginary_part = real_value();
        return Complex(real_part, imaginary_part);
    }

private:
    std::mt19937 test_generator_;
    std::uniform_real_distribution<double> test_distribution_{-1.0, 1.0};
};

// C_k(P, s, m) = sum_a V(P, a) c_k(a, s, m) with few functions a and a real V.
void fill_test_coefficients(libbse::KernelCoefficientStore &test_coefficients)
{
    test_coefficients.allocate(MPI_COMM_WORLD, test_nk, test_auxiliary_counts,
                               test_orbital_counts, test_nocc, test_nvirt);
    int fill_first = 0;
    int fill_count = 0;
    test_coefficients.fill_range(fill_first, fill_count);
    const std::size_t band_total = test_nocc + test_nvirt;
    TestRandom test_random(20261224);
    for (std::size_t atom = 0; atom < test_auxiliary_counts.size(); ++atom)
    {
        const std::size_t independent_count = test_independent_counts[atom];
        std::vector<double> test_functions(test_auxiliary_counts[atom] * independent_count);
        for (double &function_value : test_functions)
            function_value = test_random.real_value();
        const std::size_t columns = test_orbital_counts[atom] * band_total;
        for (std::size_t kernel_k = 0; kernel_k < test_nk; ++kernel_k)
        {
            std::vector<Complex> independent_coefficients(independent_count * columns);
            for (Complex &coefficient : independent_coefficients)
                coefficient = test_random.complex_value();
            RI::Tensor<Complex> atom_tensor(
                RI::Shape_Vector{test_auxiliary_counts[atom], test_orbital_counts[atom],
                                 band_total});
            for (std::size_t row = 0; row < test_auxiliary_counts[atom]; ++row)
                for (std::size_t column = 0; column < columns; ++column)
                {
                    Complex tensor_value(0.0, 0.0);
                    for (std::size_t function = 0; function < independent_count; ++function)
                        tensor_value += test_functions[row * independent_count + function]
                                        * independent_coefficients[function * columns + column];
                    atom_tensor.ptr()[row * columns + column] = tensor_value;
                }
            const int k_index = static_cast<int>(kernel_k);
            if (k_index >= fill_first && k_index < fill_first + fill_count)
                test_coefficients.store_atom_coefficients(k_index, static_cast<int>(atom),
                                                          atom_tensor);
        }
    }
    for (std::size_t kernel_k = 0; kernel_k < test_nk; ++kernel_k)
    {
        std::vector<Complex> test_wavefunctions(band_total * test_orbital_total);
        for (Complex &wavefunction_value : test_wavefunctions)
            wavefunction_value = test_random.complex_value();
        test_coefficients.set_wavefunctions(static_cast<int>(kernel_k),
                                            test_wavefunctions.data());
    }
    test_coefficients.finish_fill();
}

// Random W_PQ(R); the on-site block W_mu,mu(R = 0) is symmetric and positive.
void fill_test_interaction(libbse::ScreenedCellStore &test_interaction, int rank, int mpi_size)
{
    test_interaction.allocate(MPI_COMM_WORLD, test_period, test_auxiliary_counts);
    test_interaction.zero_local_share();
    test_interaction.wait_for_node();
    TestRandom test_random(577);
    int block_index = 0;
    for (std::size_t row_atom = 0; row_atom < test_auxiliary_counts.size(); ++row_atom)
        for (std::size_t column_atom = 0; column_atom < test_auxiliary_counts.size();
             ++column_atom)
            for (int cell1 = 0; cell1 < test_period[0]; ++cell1)
                for (int cell2 = 0; cell2 < test_period[1]; ++cell2)
                {
                    const std::size_t rows = test_auxiliary_counts[row_atom];
                    const std::size_t columns = test_auxiliary_counts[column_atom];
                    RI::Tensor<Complex> pair_block(RI::Shape_Vector{rows, columns});
                    for (std::size_t row = 0; row < rows; ++row)
                        for (std::size_t column = 0; column < columns; ++column)
                            pair_block.ptr()[row * columns + column] =
                                0.1 * test_random.real_value();
                    if (row_atom == column_atom && cell1 == 0 && cell2 == 0)
                    {
                        for (std::size_t row = 0; row < rows; ++row)
                        {
                            for (std::size_t column = 0; column < row; ++column)
                                pair_block.ptr()[row * columns + column] =
                                    pair_block.ptr()[column * columns + row];
                            // Very different sizes on the diagonal, as in a real basis.
                            pair_block.ptr()[row * columns + row] =
                                1.0 + 5.0 * static_cast<double>(row);
                        }
                    }
                    if (block_index % mpi_size == rank)
                        test_interaction.store_pair_block(
                            static_cast<int>(row_atom), static_cast<int>(column_atom),
                            libbse::Cell{cell1, cell2, 0}, pair_block);
                    ++block_index;
                }
    test_interaction.wait_for_node();
}

// K(x, y) of all sampled k pairs, one after the other.
std::vector<Complex> build_test_kernel(const libbse::KernelCoefficientStore &test_coefficients,
                                       const libbse::ScreenedCellStore &test_interaction)
{
    const std::size_t auxiliary_total = test_coefficients.auxiliary_total();
    require(test_interaction.auxiliary_total() == auxiliary_total,
            "the coefficients and W(R) have different auxiliary bases");
    const std::size_t occupied_pairs = test_nocc * test_nocc;
    const std::size_t virtual_pairs = test_nvirt * test_nvirt;
    std::vector<Complex> occupied_coefficients(auxiliary_total * occupied_pairs);
    std::vector<Complex> virtual_coefficients(auxiliary_total * virtual_pairs);
    std::vector<Complex> left_work;
    std::vector<Complex> right_work;
    std::vector<Complex> interaction_q;
    std::vector<Complex> test_kernel;
    for (int k_left = 0; k_left < static_cast<int>(test_nk); ++k_left)
        for (int k_right = 0; k_right < static_cast<int>(test_nk); ++k_right)
        {
            test_coefficients.write_pair_coefficients(
                k_left, k_right, false, false, false, occupied_coefficients.data(),
                occupied_pairs, 0, left_work, right_work);
            test_coefficients.write_pair_coefficients(
                k_left, k_right, true, true, false, virtual_coefficients.data(),
                virtual_pairs, 0, left_work, right_work);
            test_interaction.build_interaction_q_direct(0.1 * k_left, 0.15 * k_right, 0.0, true,
                                                        interaction_q);
            for (std::size_t x = 0; x < occupied_pairs; ++x)
                for (std::size_t y = 0; y < virtual_pairs; ++y)
                {
                    Complex kernel_element(0.0, 0.0);
                    for (std::size_t row = 0; row < auxiliary_total; ++row)
                        for (std::size_t column = 0; column < auxiliary_total; ++column)
                            kernel_element +=
                                occupied_coefficients[row * occupied_pairs + x]
                                * interaction_q[row * auxiliary_total + column]
                                * std::conj(virtual_coefficients[column * virtual_pairs + y]);
                    test_kernel.push_back(kernel_element);
                }
        }
    return test_kernel;
}

void test_compression(double compression_threshold, int rank, int mpi_size)
{
    libbse::KernelCoefficientStore test_coefficients;
    fill_test_coefficients(test_coefficients);
    libbse::ScreenedCellStore test_interaction;
    fill_test_interaction(test_interaction, rank, mpi_size);
    const std::vector<Complex> full_kernel =
        build_test_kernel(test_coefficients, test_interaction);

    std::vector<std::vector<double>> onsite_interactions;
    for (std::size_t atom = 0; atom < test_auxiliary_counts.size(); ++atom)
        onsite_interactions.push_back(test_interaction.onsite_interaction(atom));
    const libbse::AuxiliaryCompression test_compression_vectors =
        libbse::build_auxiliary_compression(test_coefficients, test_nk, onsite_interactions,
                                            compression_threshold, MPI_COMM_WORLD);
    test_coefficients.compress_auxiliary(test_compression_vectors.compressed_auxiliary_counts,
                                         test_compression_vectors.coefficient_vectors);
    test_interaction.compress_auxiliary(test_compression_vectors.compressed_auxiliary_counts,
                                        test_compression_vectors.interaction_vectors);

    // Threshold 0 keeps every function that has any weight at all; above the
    // rounding noise only the independent functions are left.
    if (compression_threshold > 0.0)
        require(test_compression_vectors.compressed_auxiliary_counts == test_independent_counts,
                "the compression did not find the independent functions");

    const std::vector<Complex> compressed_kernel =
        build_test_kernel(test_coefficients, test_interaction);
    // The partial sums over two axes must give the same W(q) after compression.
    std::vector<Complex> axis_sums;
    std::vector<Complex> two_step_interaction;
    std::vector<Complex> one_pass_interaction;
    test_interaction.build_axis_sums(0.2, 0.3, true, axis_sums);
    test_interaction.build_interaction_q(0.0, true, axis_sums, two_step_interaction);
    test_interaction.build_interaction_q_direct(0.2, 0.3, 0.0, true, one_pass_interaction);
    double largest_interaction_difference = 0.0;
    for (std::size_t element = 0; element < one_pass_interaction.size(); ++element)
        largest_interaction_difference =
            std::max(largest_interaction_difference,
                     std::abs(two_step_interaction[element] - one_pass_interaction[element]));
    require(largest_interaction_difference < 1.0e-12,
            "the two sums to W(q) differ after the compression");

    double largest_element = 0.0;
    double largest_difference = 0.0;
    for (std::size_t element = 0; element < full_kernel.size(); ++element)
    {
        largest_element = std::max(largest_element, std::abs(full_kernel[element]));
        largest_difference = std::max(
            largest_difference, std::abs(full_kernel[element] - compressed_kernel[element]));
    }
    require(largest_difference < 1.0e-10 * largest_element,
            "the compressed kernel differs from the full kernel");
    test_coefficients.release();
    test_interaction.release();
}

} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    try
    {
        test_compression(1.0e-6, rank, mpi_size);
        test_compression(0.0, rank, mpi_size);
        if (rank == 0) std::cout << "auxiliary compression tests passed\n";
    }
    catch (const std::exception &error)
    {
        std::cerr << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
