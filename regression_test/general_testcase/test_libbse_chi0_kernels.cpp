// Formula checks of the built-in chi0 path (screened_format libbse_chi0) that
// need no producer files: grid relations, transition weights and the
// definiteness-preserving interpolation of chi0 between coarse q grids.
#include "io/libbse_chi0_kernels.h"

#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

void test_grid_relations()
{
    using libbse::Chi0Grid;
    require(libbse::chi0_grid_divides(Chi0Grid{4, 4, 4}, Chi0Grid{2, 2, 2}), "2 divides 4");
    require(libbse::chi0_grid_divides(Chi0Grid{4, 6, 1}, Chi0Grid{4, 3, 1}), "mixed divisors");
    require(!libbse::chi0_grid_divides(Chi0Grid{4, 4, 4}, Chi0Grid{3, 4, 4}), "3 does not divide 4");
    require(!libbse::chi0_grid_divides(Chi0Grid{4, 4, 4}, Chi0Grid{0, 4, 4}), "zero is invalid");

    const auto test_q_points = libbse::chi0_uniform_q_points(Chi0Grid{2, 1, 3});
    require(test_q_points.size() == 6, "2x1x3 grid has six q points");
    // x is the slowest index and z the fastest, as in LibRPA.
    require(std::abs(test_q_points[1][2] - 1.0 / 3.0) < 1.e-15 && test_q_points[1][0] == 0.0,
            "z must be the fastest grid index");
    require(std::abs(test_q_points[3][0] - 0.5) < 1.e-15, "x must be the slowest grid index");
    require(libbse::chi0_point_on_grid({0.5, 0.0, 2.0 / 3.0}, Chi0Grid{2, 1, 3}),
            "grid point was not recognised");
    require(!libbse::chi0_point_on_grid({0.25, 0.0, 0.0}, Chi0Grid{2, 1, 3}),
            "off-grid point was accepted");
}

void test_transition_weight()
{
    // Static limit, occupied -> empty: (2/N_k - 0) / (e_v - e_c) is negative.
    const auto test_static_weight = libbse::chi0_transition_weight(2.0, 0.0, -0.3, 0.2, 0.0);
    require(std::abs(test_static_weight - libbse::Chi0Complex(-4.0, 0.0)) < 1.e-14,
            "static occupied->empty weight");
    // The reverse direction has the same weight: (0 - 2) / (e_c - e_v).
    const auto test_reverse_weight = libbse::chi0_transition_weight(0.0, 2.0, 0.2, -0.3, 0.0);
    require(std::abs(test_reverse_weight - test_static_weight) < 1.e-14,
            "empty->occupied weight must equal the forward weight");
    // Imaginary frequency: both directions together give 2 f dE / (dE^2 + omega^2).
    const double test_omega = 0.1;
    const auto test_forward = libbse::chi0_transition_weight(2.0, 0.0, -0.3, 0.2, test_omega);
    const auto test_backward = libbse::chi0_transition_weight(0.0, 2.0, 0.2, -0.3, test_omega);
    const double test_gap = 0.5;
    const double test_expected = -2.0 * 2.0 * test_gap / (test_gap * test_gap + test_omega * test_omega);
    require(std::abs(test_forward + test_backward - libbse::Chi0Complex(test_expected, 0.0)) < 1.e-13,
            "imaginary-frequency weight sum");
    // Equal occupations never contribute, even for degenerate energies.
    require(libbse::chi0_transition_weight(2.0, 2.0, 0.1, 0.1, 0.0) == libbse::Chi0Complex(0.0, 0.0),
            "filled-filled pair must vanish");
    bool test_threw = false;
    try
    {
        (void)libbse::chi0_transition_weight(2.0, 0.0, 0.1, 0.1, 0.0);
    }
    catch (const std::runtime_error &)
    {
        test_threw = true;
    }
    require(test_threw, "zero static denominator with different occupations must be rejected");
}

void test_fractional_difference()
{
    // fcc lattice rows; tau_J - tau_I = 0.25 * (a0 + a1 + a2) must give (1/4, 1/4, 1/4).
    const libbse::Chi0Lattice test_lattice = {{{0.0, 2.7, 2.7}, {2.7, 0.0, 2.7}, {2.7, 2.7, 0.0}}};
    const libbse::Chi0Vector test_row_atom = {0.1, -0.2, 0.3};
    const libbse::Chi0Vector test_column_atom = {0.1 + 1.35, -0.2 + 1.35, 0.3 + 1.35};
    const auto test_fractional =
        libbse::chi0_fractional_difference(test_row_atom, test_column_atom, test_lattice);
    for (int axis = 0; axis < 3; ++axis)
    {
        require(std::abs(test_fractional[axis] - 0.25) < 1.e-13, "fractional pair difference");
    }
}

// The interpolated chi0 must stay negative semidefinite: two atoms with one
// auxiliary function each, rank-one chi0(q_s) = -u_s u_s^H on a 2x2x2 grid.
void test_interpolation_keeps_negative_semidefinite()
{
    const libbse::Chi0Lattice test_lattice = {{{0.0, 2.7, 2.7}, {2.7, 0.0, 2.7}, {2.7, 2.7, 0.0}}};
    const std::array<libbse::Chi0Vector, 2> test_atoms = {
        {{0.0, 0.0, 0.0}, {1.35, 1.35, 1.35}}};
    const libbse::Chi0Grid test_source_grid = {2, 2, 2};
    const auto test_source_q_points = libbse::chi0_uniform_q_points(test_source_grid);
    const libbse::Chi0Vector test_target_q = {0.25, 0.75, 0.6};
    libbse::Chi0Complex test_chi0_target[2][2] = {};
    for (int row_atom = 0; row_atom < 2; ++row_atom)
    {
        for (int column_atom = 0; column_atom < 2; ++column_atom)
        {
            const auto test_kernel = libbse::chi0_interpolation_kernel(
                test_atoms[row_atom], test_atoms[column_atom], test_lattice, test_source_grid,
                test_source_q_points, test_target_q);
            for (std::size_t source = 0; source < test_source_q_points.size(); ++source)
            {
                // u_s = (1, exp(i * (0.7 * s + 0.3))): strongly q-dependent relative phase.
                const libbse::Chi0Complex test_vector[2] = {
                    libbse::Chi0Complex(1.0, 0.0), std::polar(1.0 + 0.1 * source, 0.7 * source + 0.3)};
                const libbse::Chi0Complex test_chi0_source =
                    -test_vector[row_atom] * std::conj(test_vector[column_atom]);
                test_chi0_target[row_atom][column_atom] += test_kernel[source] * test_chi0_source;
            }
        }
    }
    require(std::abs(test_chi0_target[0][1] - std::conj(test_chi0_target[1][0])) < 1.e-12,
            "interpolated chi0 must be Hermitian");
    // A Hermitian 2x2 matrix is negative semidefinite iff trace <= 0 and det >= 0.
    const double test_trace = test_chi0_target[0][0].real() + test_chi0_target[1][1].real();
    const double test_determinant =
        (test_chi0_target[0][0] * test_chi0_target[1][1]
         - test_chi0_target[0][1] * test_chi0_target[1][0]).real();
    require(test_trace < 0.0 && test_determinant > -1.e-12,
            "interpolated chi0 must stay negative semidefinite");

    // Same-atom weights are plain multilinear weights: real, non-negative, sum 1.
    const auto test_diagonal_kernel = libbse::chi0_interpolation_kernel(
        test_atoms[0], test_atoms[0], test_lattice, test_source_grid, test_source_q_points,
        test_target_q);
    for (const auto &test_weight : test_diagonal_kernel)
    {
        require(std::abs(test_weight.imag()) < 1.e-14 && test_weight.real() > -1.e-14,
                "same-atom interpolation weights must be real and non-negative");
    }
}

void test_interpolation_kernel()
{
    const libbse::Chi0Lattice test_lattice = {{{0.0, 2.7, 2.7}, {2.7, 0.0, 2.7}, {2.7, 2.7, 0.0}}};
    const libbse::Chi0Vector test_row_atom = {0.0, 0.0, 0.0};
    const libbse::Chi0Vector test_column_atom = {1.35, 1.35, 1.35};
    const libbse::Chi0Grid test_source_grid = {2, 2, 2};
    const auto test_source_q_points = libbse::chi0_uniform_q_points(test_source_grid);

    // A target on the source grid reproduces the source sample exactly.
    for (std::size_t target = 0; target < test_source_q_points.size(); ++target)
    {
        const auto test_kernel = libbse::chi0_interpolation_kernel(
            test_row_atom, test_column_atom, test_lattice, test_source_grid, test_source_q_points,
            test_source_q_points[target]);
        for (std::size_t source = 0; source < test_source_q_points.size(); ++source)
        {
            const double test_expected = source == target ? 1.0 : 0.0;
            require(std::abs(test_kernel[source] - libbse::Chi0Complex(test_expected, 0.0)) < 1.e-12,
                    "kernel must be a Kronecker delta on the source grid");
        }
    }

    // A function with only the R = 0 Fourier component (constant in q) is reproduced anywhere.
    const libbse::Chi0Vector test_offgrid_q = {0.25, 0.0, 0.75};
    const auto test_offgrid_kernel = libbse::chi0_interpolation_kernel(
        test_row_atom, test_row_atom, test_lattice, test_source_grid, test_source_q_points,
        test_offgrid_q);
    libbse::Chi0Complex test_kernel_sum(0.0, 0.0);
    for (const auto &test_kernel_value : test_offgrid_kernel)
    {
        test_kernel_sum += test_kernel_value;
    }
    // sum_source K = P(q_target, R = 0) = 1.
    require(std::abs(test_kernel_sum - libbse::Chi0Complex(1.0, 0.0)) < 1.e-12,
            "a q-independent chi0 block must be interpolated exactly");

    // Hermiticity: K_JI(q, q_s) = conj(K_IJ(q, q_s)) keeps chi0_JI = chi0_IJ^H.
    const auto test_forward_kernel = libbse::chi0_interpolation_kernel(
        test_row_atom, test_column_atom, test_lattice, test_source_grid, test_source_q_points,
        test_offgrid_q);
    const auto test_reverse_kernel = libbse::chi0_interpolation_kernel(
        test_column_atom, test_row_atom, test_lattice, test_source_grid, test_source_q_points,
        test_offgrid_q);
    for (std::size_t source = 0; source < test_source_q_points.size(); ++source)
    {
        require(std::abs(test_reverse_kernel[source] - std::conj(test_forward_kernel[source])) < 1.e-12,
                "interpolation must preserve the Hermiticity of chi0");
    }
}

} // namespace

int main()
{
    try
    {
        test_grid_relations();
        test_transition_weight();
        test_fractional_difference();
        test_interpolation_keeps_negative_semidefinite();
        test_interpolation_kernel();
    }
    catch (const std::exception &error)
    {
        std::cerr << "libbse_chi0 kernel test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "libbse_chi0 kernel tests passed\n";
    return 0;
}
