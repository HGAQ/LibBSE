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

// Cartesian length of tau_column - tau_row + cell * lattice (rows of the lattice
// are the lattice vectors).
inline double chi0_pair_distance(const Chi0Vector &chi0_row_position,
                                 const Chi0Vector &chi0_column_position,
                                 const std::array<int, 3> &chi0_cell,
                                 const Chi0Lattice &chi0_lattice)
{
    double chi0_distance_squared = 0.0;
    for (int component = 0; component < 3; ++component)
    {
        double chi0_difference = chi0_column_position[component] - chi0_row_position[component];
        for (int axis = 0; axis < 3; ++axis)
        {
            chi0_difference += chi0_cell[axis] * chi0_lattice[axis][component];
        }
        chi0_distance_squared += chi0_difference * chi0_difference;
    }
    return std::sqrt(chi0_distance_squared);
}

// All periodic images cell + period * T of one BvK cell that have the smallest
// distance between the two atoms (minimum-image convention; several images when
// the pair sits exactly on the supercell boundary).
inline std::vector<std::array<int, 3>> chi0_minimum_images(const Chi0Vector &chi0_row_position,
                                                           const Chi0Vector &chi0_column_position,
                                                           const std::array<int, 3> &chi0_cell,
                                                           const Chi0Grid &chi0_period,
                                                           const Chi0Lattice &chi0_lattice)
{
    std::vector<std::array<int, 3>> chi0_candidate_cells;
    std::vector<double> chi0_candidate_distances;
    double chi0_minimum_distance = -1.0;
    for (int tx = -2; tx <= 2; ++tx)
    {
        for (int ty = -2; ty <= 2; ++ty)
        {
            for (int tz = -2; tz <= 2; ++tz)
            {
                std::array<int, 3> chi0_image_cell;
                chi0_image_cell[0] = chi0_cell[0] + tx * chi0_period[0];
                chi0_image_cell[1] = chi0_cell[1] + ty * chi0_period[1];
                chi0_image_cell[2] = chi0_cell[2] + tz * chi0_period[2];
                const double chi0_image_distance = chi0_pair_distance(
                    chi0_row_position, chi0_column_position, chi0_image_cell, chi0_lattice);
                chi0_candidate_cells.push_back(chi0_image_cell);
                chi0_candidate_distances.push_back(chi0_image_distance);
                if (chi0_minimum_distance < 0.0 || chi0_image_distance < chi0_minimum_distance)
                {
                    chi0_minimum_distance = chi0_image_distance;
                }
            }
        }
    }
    const double chi0_distance_tolerance = 1.e-6 * (1.0 + chi0_minimum_distance);
    std::vector<std::array<int, 3>> chi0_nearest_cells;
    for (std::size_t candidate = 0; candidate < chi0_candidate_cells.size(); ++candidate)
    {
        if (chi0_candidate_distances[candidate] <= chi0_minimum_distance + chi0_distance_tolerance)
        {
            chi0_nearest_cells.push_back(chi0_candidate_cells[candidate]);
        }
    }
    return chi0_nearest_cells;
}

// Fourier interpolation kernel of one atom pair from the chi0 grid to one target q:
//   chi0_IJ(q_target) = sum_{q_source} K_IJ(q_target, q_source) * chi0_IJ(q_source)
//   K_IJ(q_target, q_source) = (1/N_source) * sum_R P_IJ(q_target, R) * exp(-2*pi*i*q_source.R)
//   P_IJ(q_target, R) = average over the minimum images R' of R of exp(+2*pi*i*q_target.R')
// This is chi0(R) = (1/N) sum_q exp(-2*pi*i*q.R) chi0(q) followed by
// chi0(q') = sum_R exp(+2*pi*i*q'.R) chi0(R), with R taken as the minimum image
// of the atom pair. For a target on the source grid the kernel is a Kronecker delta.
inline std::vector<Chi0Complex> chi0_interpolation_kernel(
    const Chi0Vector &chi0_row_position, const Chi0Vector &chi0_column_position,
    const Chi0Lattice &chi0_lattice, const Chi0Grid &chi0_source_grid,
    const std::vector<Chi0Vector> &chi0_source_q_points, const Chi0Vector &chi0_target_q_point)
{
    const std::size_t chi0_source_count = chi0_source_q_points.size();
    std::vector<Chi0Complex> chi0_kernel(chi0_source_count, Chi0Complex(0.0, 0.0));
    for (int rx = 0; rx < chi0_source_grid[0]; ++rx)
    {
        for (int ry = 0; ry < chi0_source_grid[1]; ++ry)
        {
            for (int rz = 0; rz < chi0_source_grid[2]; ++rz)
            {
                const std::array<int, 3> chi0_cell = {rx, ry, rz};
                const auto chi0_image_cells =
                    chi0_minimum_images(chi0_row_position, chi0_column_position, chi0_cell,
                                        chi0_source_grid, chi0_lattice);
                // P_IJ(q_target, R): averaged phase of the degenerate minimum images.
                Chi0Complex chi0_target_phase(0.0, 0.0);
                for (const auto &chi0_image_cell : chi0_image_cells)
                {
                    const double chi0_target_angle =
                        chi0_two_pi * (chi0_target_q_point[0] * chi0_image_cell[0] +
                                       chi0_target_q_point[1] * chi0_image_cell[1] +
                                       chi0_target_q_point[2] * chi0_image_cell[2]);
                    chi0_target_phase += std::polar(1.0, chi0_target_angle);
                }
                chi0_target_phase /= static_cast<double>(chi0_image_cells.size());
                for (std::size_t source = 0; source < chi0_source_count; ++source)
                {
                    // exp(-2*pi*i*q_source.R): any image gives the same value on the source grid.
                    const double chi0_source_angle =
                        -chi0_two_pi * (chi0_source_q_points[source][0] * chi0_cell[0] +
                                        chi0_source_q_points[source][1] * chi0_cell[1] +
                                        chi0_source_q_points[source][2] * chi0_cell[2]);
                    chi0_kernel[source] += chi0_target_phase * std::polar(1.0, chi0_source_angle);
                }
            }
        }
    }
    for (std::size_t source = 0; source < chi0_source_count; ++source)
    {
        chi0_kernel[source] /= static_cast<double>(chi0_source_count);
    }
    return chi0_kernel;
}

} // namespace libbse
