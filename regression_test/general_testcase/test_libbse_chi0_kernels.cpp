// Formula checks of the built-in chi0 path (screened_format libbse_chi0) that
// need no producer files: grid relations, transition weights and the
// minimum-image Fourier interpolation of chi0 between coarse q grids.
#include "io/libbse_chi0_kernels.h"

#include <cmath>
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

void test_minimum_images()
{
    // Simple cubic cell, two atoms; period 2: cell 1 and cell -1 of the same atom tie.
    const libbse::Chi0Lattice test_lattice = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    const libbse::Chi0Vector test_origin_atom = {0.0, 0.0, 0.0};
    const libbse::Chi0Vector test_shifted_atom = {0.3, 0.0, 0.0};
    const auto test_tied_images = libbse::chi0_minimum_images(
        test_origin_atom, test_origin_atom, {1, 0, 0}, libbse::Chi0Grid{2, 1, 1}, test_lattice);
    // Period 1 along y and z makes every y/z image distinct in distance, so only x ties.
    require(test_tied_images.size() == 2, "x = +1 and x = -1 must tie for the same atom");
    // For the shifted column atom the image at -1 (distance 0.7) beats +1 (1.3).
    const auto test_unique_images = libbse::chi0_minimum_images(
        test_origin_atom, test_shifted_atom, {1, 0, 0}, libbse::Chi0Grid{2, 1, 1}, test_lattice);
    require(test_unique_images.size() == 1 && test_unique_images[0][0] == -1,
            "minimum image of the shifted atom pair");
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
        test_minimum_images();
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
