#pragma once

// Small, dependency-free pieces of the built-in chi0 -> W path (screened_format
// libbse_chi0). They are kept header-only so that the unit test can check the
// formulas without producer files.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace libbse
{

using Chi0Complex = std::complex<double>;
using Chi0Grid = std::array<int, 3>;
using Chi0Vector = std::array<double, 3>;
using Chi0Lattice = std::array<std::array<double, 3>, 3>;

constexpr double chi0_two_pi = 6.283185307179586476925286766559;

// True when every axis of chi0_sub_grid divides the same axis of chi0_full_grid,
// i.e. the sub grid is a subset of the q points of the full grid.
inline bool chi0_grid_divides(const Chi0Grid &chi0_full_grid, const Chi0Grid &chi0_sub_grid)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        if (chi0_sub_grid[axis] <= 0)
        {
            return false;
        }
        if (chi0_full_grid[axis] % chi0_sub_grid[axis] != 0)
        {
            return false;
        }
    }
    return true;
}

// Fractional q points of a Gamma-centred uniform grid, x slowest and z fastest
// (the order of LibRPA build_uniform_kmesh_frac).
inline std::vector<Chi0Vector> chi0_uniform_q_points(const Chi0Grid &chi0_grid)
{
    std::vector<Chi0Vector> chi0_q_points;
    for (int ix = 0; ix < chi0_grid[0]; ++ix)
    {
        for (int iy = 0; iy < chi0_grid[1]; ++iy)
        {
            for (int iz = 0; iz < chi0_grid[2]; ++iz)
            {
                Chi0Vector chi0_q_point;
                chi0_q_point[0] = static_cast<double>(ix) / chi0_grid[0];
                chi0_q_point[1] = static_cast<double>(iy) / chi0_grid[1];
                chi0_q_point[2] = static_cast<double>(iz) / chi0_grid[2];
                chi0_q_points.push_back(chi0_q_point);
            }
        }
    }
    return chi0_q_points;
}

// True when the fractional point lies on the uniform grid (modulo reciprocal vectors).
inline bool chi0_point_on_grid(const Chi0Vector &chi0_q_point, const Chi0Grid &chi0_grid)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        const double chi0_scaled = chi0_q_point[axis] * chi0_grid[axis];
        if (std::abs(chi0_scaled - std::round(chi0_scaled)) > 1.e-8)
        {
            return false;
        }
    }
    return true;
}

// Weight of one transition bra (n, k) -> ket (m, k+q) in the independent-particle
// response on the imaginary frequency axis:
//   w = (f_bra - f_ket) / (e_bra - e_ket + i*omega)
// Occupations already contain the spin degeneracy and the 1/N_k normalisation.
// Energies and omega are in Hartree. Pairs with equal occupations do not contribute.
inline Chi0Complex chi0_transition_weight(double chi0_bra_occupation, double chi0_ket_occupation,
                                          double chi0_bra_energy, double chi0_ket_energy,
                                          double chi0_omega)
{
    const double chi0_occupation_difference = chi0_bra_occupation - chi0_ket_occupation;
    if (std::abs(chi0_occupation_difference) < 1.e-12)
    {
        return Chi0Complex(0.0, 0.0);
    }
    const Chi0Complex chi0_denominator(chi0_bra_energy - chi0_ket_energy, chi0_omega);
    if (std::abs(chi0_denominator) < 1.e-12)
    {
        throw std::runtime_error(
            "chi0: degenerate transition with different occupations (metallic or "
            "fractionally occupied degenerate states are not supported at omega = 0)");
    }
    return chi0_occupation_difference / chi0_denominator;
}

// Fractional coordinates of tau_column - tau_row (rows of the lattice are the
// lattice vectors): solves difference_cartesian = sum_a f_a * lattice[a].
inline Chi0Vector chi0_fractional_difference(const Chi0Vector &chi0_row_position,
                                             const Chi0Vector &chi0_column_position,
                                             const Chi0Lattice &chi0_lattice)
{
    Chi0Vector chi0_difference;
    for (int component = 0; component < 3; ++component)
    {
        chi0_difference[component] =
            chi0_column_position[component] - chi0_row_position[component];
    }
    // Reciprocal rows b_a = (a_b x a_c) / det, so that f_a = difference . b_a.
    const Chi0Vector &a0 = chi0_lattice[0];
    const Chi0Vector &a1 = chi0_lattice[1];
    const Chi0Vector &a2 = chi0_lattice[2];
    const Chi0Vector chi0_cross_12 = {a1[1] * a2[2] - a1[2] * a2[1], a1[2] * a2[0] - a1[0] * a2[2],
                                      a1[0] * a2[1] - a1[1] * a2[0]};
    const Chi0Vector chi0_cross_20 = {a2[1] * a0[2] - a2[2] * a0[1], a2[2] * a0[0] - a2[0] * a0[2],
                                      a2[0] * a0[1] - a2[1] * a0[0]};
    const Chi0Vector chi0_cross_01 = {a0[1] * a1[2] - a0[2] * a1[1], a0[2] * a1[0] - a0[0] * a1[2],
                                      a0[0] * a1[1] - a0[1] * a1[0]};
    const double chi0_cell_volume =
        a0[0] * chi0_cross_12[0] + a0[1] * chi0_cross_12[1] + a0[2] * chi0_cross_12[2];
    if (std::abs(chi0_cell_volume) < 1.e-14)
    {
        throw std::runtime_error("chi0: singular lattice");
    }
    Chi0Vector chi0_fractional;
    chi0_fractional[0] = (chi0_difference[0] * chi0_cross_12[0] + chi0_difference[1] * chi0_cross_12[1]
                          + chi0_difference[2] * chi0_cross_12[2]) / chi0_cell_volume;
    chi0_fractional[1] = (chi0_difference[0] * chi0_cross_20[0] + chi0_difference[1] * chi0_cross_20[1]
                          + chi0_difference[2] * chi0_cross_20[2]) / chi0_cell_volume;
    chi0_fractional[2] = (chi0_difference[0] * chi0_cross_01[0] + chi0_difference[1] * chi0_cross_01[1]
                          + chi0_difference[2] * chi0_cross_01[2]) / chi0_cell_volume;
    return chi0_fractional;
}

// Interpolation kernel of one atom pair from the chi0 grid to one target q:
//   chi0_IJ(q_target) = sum_{q_source} K_IJ(q_target, q_source) * chi0_IJ(q_source)
//   K_IJ(q_target, q_source) = sum_{corners c -> q_source} w_c
//                              * exp(-2*pi*i*(q_target - q_c).(tau_J - tau_I))
// The corners q_c are the 8 chi0-grid points around q_target (not folded into the
// first cell) and w_c >= 0 are the multilinear weights, sum_c w_c = 1. The phase
// interpolates the smooth atom-centred form exp(+2*pi*i*q.(tau_J - tau_I)) * chi0_IJ(q).
// Every term is a unitary congruence D chi0(q_c) D^H with a non-negative weight, so
// the interpolated chi0 stays Hermitian negative semidefinite and the dielectric
// matrix 1 - sqrt(V) chi0 sqrt(V) stays positive definite. (A Fourier interpolation
// with atom-pair minimum images does not have this property.) For a target on the
// source grid the kernel is a Kronecker delta.
inline std::vector<Chi0Complex> chi0_interpolation_kernel(
    const Chi0Vector &chi0_row_position, const Chi0Vector &chi0_column_position,
    const Chi0Lattice &chi0_lattice, const Chi0Grid &chi0_source_grid,
    const std::vector<Chi0Vector> &chi0_source_q_points, const Chi0Vector &chi0_target_q_point)
{
    const std::size_t chi0_source_count = chi0_source_q_points.size();
    std::vector<Chi0Complex> chi0_kernel(chi0_source_count, Chi0Complex(0.0, 0.0));
    const Chi0Vector chi0_pair_fractional =
        chi0_fractional_difference(chi0_row_position, chi0_column_position, chi0_lattice);

    // Lower grid index and the linear weight of the upper neighbour on every axis.
    std::array<int, 3> chi0_lower_index{};
    std::array<double, 3> chi0_upper_weight{};
    for (int axis = 0; axis < 3; ++axis)
    {
        const double chi0_grid_coordinate = chi0_target_q_point[axis] * chi0_source_grid[axis];
        chi0_lower_index[axis] = static_cast<int>(std::floor(chi0_grid_coordinate + 1.e-9));
        chi0_upper_weight[axis] = chi0_grid_coordinate - chi0_lower_index[axis];
        if (chi0_upper_weight[axis] < 1.e-9)
        {
            chi0_upper_weight[axis] = 0.0;
        }
    }

    for (int cx = 0; cx < 2; ++cx)
    {
        for (int cy = 0; cy < 2; ++cy)
        {
            for (int cz = 0; cz < 2; ++cz)
            {
                const std::array<int, 3> chi0_corner = {cx, cy, cz};
                double chi0_corner_weight = 1.0;
                double chi0_phase_angle = 0.0;
                std::size_t chi0_source_index = 0;
                for (int axis = 0; axis < 3; ++axis)
                {
                    // Multilinear weight: t for the upper corner, 1 - t for the lower one.
                    chi0_corner_weight *= chi0_corner[axis] == 1 ? chi0_upper_weight[axis]
                                                                 : 1.0 - chi0_upper_weight[axis];
                    const int chi0_corner_index = chi0_lower_index[axis] + chi0_corner[axis];
                    const double chi0_corner_q =
                        static_cast<double>(chi0_corner_index) / chi0_source_grid[axis];
                    // -2*pi*(q_target - q_c).(tau_J - tau_I) in fractional coordinates
                    chi0_phase_angle -= chi0_two_pi * (chi0_target_q_point[axis] - chi0_corner_q)
                                        * chi0_pair_fractional[axis];
                    // chi0 is periodic in q: fold the corner onto the stored grid
                    // (x slowest, z fastest, as chi0_uniform_q_points).
                    int chi0_folded_index = chi0_corner_index % chi0_source_grid[axis];
                    if (chi0_folded_index < 0)
                    {
                        chi0_folded_index += chi0_source_grid[axis];
                    }
                    chi0_source_index = chi0_source_index * chi0_source_grid[axis]
                                        + static_cast<std::size_t>(chi0_folded_index);
                }
                if (chi0_corner_weight == 0.0)
                {
                    continue;
                }
                chi0_kernel[chi0_source_index] +=
                    chi0_corner_weight * std::polar(1.0, chi0_phase_angle);
            }
        }
    }
    return chi0_kernel;
}

} // namespace libbse
