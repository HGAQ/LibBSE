#include "utils/memory_views.h"
#include "libbse_chi0.h"
#include "libbse_chi0_kernels.h"
#include "chi0_screening.h"
#include "interface/librpa_api.h"

#include <../src/math/lapack_connector.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace libbse
{
using librpa_int::Matz;
namespace
{

// SCF k points as integer positions on the SCF grid, and the reverse lookup.
struct Chi0KGrid
{
    Chi0Grid period{};
    std::vector<Chi0Vector> k_fractional;
    std::vector<std::array<int, 3>> k_grid_index;
    std::vector<int> grid_to_k;

    int flat_index(const std::array<int, 3> &chi0_grid_index) const
    {
        return (chi0_grid_index[0] * period[1] + chi0_grid_index[1]) * period[2] +
               chi0_grid_index[2];
    }
};

// Energies (Hartree) and occupations (spin degeneracy and 1/N_k included) of the
// states entering chi0, indexed by (spin, k, state).
struct Chi0BandData
{
    int spin_count = 0;
    int k_count = 0;
    int state_count = 0;
    std::vector<double> energies_ha;
    std::vector<double> occupations;

    std::size_t offset(int spin, int ik, int state) const
    {
        return (static_cast<std::size_t>(spin) * k_count + ik) * state_count + state;
    }
};

// Half-transformed RI coefficients of one (spin, k, aux atom I):
//   B^mu_{n i}(k) = sum_{J, R, j in J} exp(2*pi*i*k.R) C^mu_{i(0), j(R)} c_{n j}(k)
// Column-major matrix with rows (state n, aux mu) -> n * n_aux_I + mu and columns AO i of atom I.
using Chi0HalfCoefficients = std::vector<std::vector<std::vector<Complex>>>;

int positive_modulo(int value, int period)
{
    const int remainder = value % period;
    return remainder < 0 ? remainder + period : remainder;
}

Chi0Grid resolve_coarse_grid(const std::array<int, 3> &requested_grid,
                             const Chi0Grid &default_grid, const Chi0Grid &scf_grid,
                             const std::string &grid_name)
{
    Chi0Grid chi0_resolved_grid = requested_grid;
    if (requested_grid[0] == 0 && requested_grid[1] == 0 && requested_grid[2] == 0)
    {
        chi0_resolved_grid = default_grid;
    }
    if (!chi0_grid_divides(scf_grid, chi0_resolved_grid))
    {
        throw std::invalid_argument(
            grid_name + " " + std::to_string(chi0_resolved_grid[0]) + " " +
            std::to_string(chi0_resolved_grid[1]) + " " + std::to_string(chi0_resolved_grid[2]) +
            " must divide the SCF k grid " + std::to_string(scf_grid[0]) + " " +
            std::to_string(scf_grid[1]) + " " + std::to_string(scf_grid[2]) +
            " (k+q must be an SCF k point and V(q) is stored only on the SCF q points)");
    }
    return chi0_resolved_grid;
}

Chi0KGrid build_scf_k_grid(const librpa_int::Dataset &dataset)
{
    Chi0KGrid chi0_k_grid;
    chi0_k_grid.period = dataset.pbc.period_array;
    const int chi0_cell_count =
        chi0_k_grid.period[0] * chi0_k_grid.period[1] * chi0_k_grid.period[2];
    const int chi0_k_count = dataset.mf.get_n_kpoints();
    if (chi0_k_count != chi0_cell_count ||
        static_cast<int>(dataset.pbc.kfrac_list.size()) != chi0_k_count)
    {
        throw std::runtime_error(
            "libbse_chi0 needs KS states on the complete SCF k grid (no symmetry reduction)");
    }
    chi0_k_grid.grid_to_k.assign(static_cast<std::size_t>(chi0_cell_count), -1);
    // A shifted grid is allowed: positions are counted from the first k point.
    const auto &chi0_origin = dataset.pbc.kfrac_list.front();
    for (int ik = 0; ik < chi0_k_count; ++ik)
    {
        const auto &chi0_k = dataset.pbc.kfrac_list[static_cast<std::size_t>(ik)];
        const Chi0Vector chi0_k_fractional = {chi0_k.x, chi0_k.y, chi0_k.z};
        const Chi0Vector chi0_k_relative = {chi0_k.x - chi0_origin.x, chi0_k.y - chi0_origin.y,
                                            chi0_k.z - chi0_origin.z};
        std::array<int, 3> chi0_grid_index{};
        for (int axis = 0; axis < 3; ++axis)
        {
            const double chi0_scaled = chi0_k_relative[axis] * chi0_k_grid.period[axis];
            const double chi0_rounded = std::round(chi0_scaled);
            if (std::abs(chi0_scaled - chi0_rounded) > 1.e-6)
            {
                throw std::runtime_error("libbse_chi0: SCF k point is not on a uniform grid");
            }
            chi0_grid_index[axis] =
                positive_modulo(static_cast<int>(chi0_rounded), chi0_k_grid.period[axis]);
        }
        const int chi0_flat = chi0_k_grid.flat_index(chi0_grid_index);
        if (chi0_k_grid.grid_to_k[static_cast<std::size_t>(chi0_flat)] != -1)
        {
            throw std::runtime_error("libbse_chi0: duplicate SCF k point");
        }
        chi0_k_grid.grid_to_k[static_cast<std::size_t>(chi0_flat)] = ik;
        chi0_k_grid.k_fractional.push_back(chi0_k_fractional);
        chi0_k_grid.k_grid_index.push_back(chi0_grid_index);
    }
    return chi0_k_grid;
}

// Index of k + q on the SCF grid; q is given in units of the SCF grid spacing.
int find_k_plus_q(const Chi0KGrid &chi0_k_grid, int ik, const std::array<int, 3> &q_grid_step)
{
    std::array<int, 3> chi0_sum_index{};
    for (int axis = 0; axis < 3; ++axis)
    {
        chi0_sum_index[axis] = positive_modulo(
            chi0_k_grid.k_grid_index[static_cast<std::size_t>(ik)][axis] + q_grid_step[axis],
            chi0_k_grid.period[axis]);
    }
    return chi0_k_grid.grid_to_k[static_cast<std::size_t>(chi0_k_grid.flat_index(chi0_sum_index))];
}

// BSE-grid k point (QP table) equal to one SCF k point modulo reciprocal vectors; -1 if absent.
int find_qp_k_point(const librpa_int::Dataset &dataset, int qp_k_count,
                    const Chi0Vector &scf_k_fractional)
{
    for (int iqp = 0; iqp < qp_k_count; ++iqp)
    {
        const auto &chi0_qp_k = dataset.kfrac_band_list[static_cast<std::size_t>(iqp)];
        const double chi0_difference[3] = {chi0_qp_k.x - scf_k_fractional[0],
                                           chi0_qp_k.y - scf_k_fractional[1],
                                           chi0_qp_k.z - scf_k_fractional[2]};
        bool chi0_matches = true;
        for (int axis = 0; axis < 3; ++axis)
        {
            if (std::abs(chi0_difference[axis] - std::round(chi0_difference[axis])) > 1.e-6)
            {
                chi0_matches = false;
            }
        }
        if (chi0_matches)
        {
            return iqp;
        }
    }
    return -1;
}

Chi0BandData collect_band_data(const InputParameters &options, const librpa_int::Dataset &dataset,
                               const QuasiparticleBands &qp_bands, const Chi0KGrid &chi0_k_grid)
{
    const auto &chi0_meanfield = dataset.mf;
    if (chi0_meanfield.get_n_spinor() != 1)
    {
        throw std::runtime_error("libbse_chi0 does not support spinor wavefunctions");
    }
    Chi0BandData chi0_band_data;
    chi0_band_data.spin_count = chi0_meanfield.get_n_spins();
    chi0_band_data.k_count = chi0_meanfield.get_n_kpoints();
    chi0_band_data.state_count = chi0_meanfield.get_n_states();
    if (options.chi0_nstates > 0)
    {
        chi0_band_data.state_count = std::min(chi0_band_data.state_count, options.chi0_nstates);
    }
    const std::size_t chi0_total = static_cast<std::size_t>(chi0_band_data.spin_count) *
                                   chi0_band_data.k_count * chi0_band_data.state_count;
    chi0_band_data.energies_ha.assign(chi0_total, 0.0);
    chi0_band_data.occupations.assign(chi0_total, 0.0);
    for (int spin = 0; spin < chi0_band_data.spin_count; ++spin)
    {
        const auto &chi0_ks_energies = chi0_meanfield.get_eigenvals()[static_cast<std::size_t>(spin)];
        const auto &chi0_ks_weights = chi0_meanfield.get_weight()[static_cast<std::size_t>(spin)];
        for (int ik = 0; ik < chi0_band_data.k_count; ++ik)
        {
            for (int state = 0; state < chi0_band_data.state_count; ++state)
            {
                const std::size_t chi0_offset = chi0_band_data.offset(spin, ik, state);
                chi0_band_data.energies_ha[chi0_offset] = chi0_ks_energies(ik, state);
                // LibRPA weights are occupations (0..2 without spin polarisation) / N_k.
                chi0_band_data.occupations[chi0_offset] = chi0_ks_weights(ik, state);
            }
        }
    }
    if (options.chi0_energy_source == "ks")
    {
        return chi0_band_data;
    }

    // chi0_energy_source qp: QP energies replace the KS energies inside the BSE
    // band window; states below (above) the window are shifted rigidly by the
    // QP correction of the lowest (highest) window state at the same k point.
    if (chi0_band_data.spin_count != 1)
    {
        throw std::runtime_error("chi0_energy_source qp supports only one spin channel");
    }
    const int chi0_window_first = qp_bands.ncore;
    const int chi0_window_last = qp_bands.ncore + qp_bands.nbands - 1;
    if (chi0_window_last >= chi0_band_data.state_count)
    {
        throw std::runtime_error("chi0_energy_source qp: QP band window exceeds chi0_nstates");
    }
    double chi0_shift_sum_first = 0.0;
    double chi0_shift_sum_last = 0.0;
    for (int ik = 0; ik < chi0_band_data.k_count; ++ik)
    {
        const int iqp = find_qp_k_point(dataset, qp_bands.nk,
                                        chi0_k_grid.k_fractional[static_cast<std::size_t>(ik)]);
        if (iqp < 0)
        {
            throw std::runtime_error(
                "chi0_energy_source qp needs a QP energy at every SCF k point; the BSE k "
                "grid does not contain the SCF grid (use chi0_energy_source ks)");
        }
        const std::size_t chi0_qp_offset = static_cast<std::size_t>(iqp) * qp_bands.nbands;
        // QP table is in Rydberg; chi0 uses Hartree.
        const double chi0_first_shift =
            qp_bands.energies_ry[chi0_qp_offset] / PARAM.constants.ha_to_ry -
            chi0_band_data.energies_ha[chi0_band_data.offset(0, ik, chi0_window_first)];
        const double chi0_last_shift =
            qp_bands.energies_ry[chi0_qp_offset + qp_bands.nbands - 1] / PARAM.constants.ha_to_ry -
            chi0_band_data.energies_ha[chi0_band_data.offset(0, ik, chi0_window_last)];
        chi0_shift_sum_first += chi0_first_shift;
        chi0_shift_sum_last += chi0_last_shift;
        for (int state = 0; state < chi0_band_data.state_count; ++state)
        {
            const std::size_t chi0_offset = chi0_band_data.offset(0, ik, state);
            if (state < chi0_window_first)
            {
                chi0_band_data.energies_ha[chi0_offset] += chi0_first_shift;
            }
            else if (state > chi0_window_last)
            {
                chi0_band_data.energies_ha[chi0_offset] += chi0_last_shift;
            }
            else
            {
                chi0_band_data.energies_ha[chi0_offset] =
                    qp_bands.energies_ry[chi0_qp_offset + state - chi0_window_first] /
                    PARAM.constants.ha_to_ry;
            }
        }
    }
    if (dataset.comm_h.myid == 0)
    {
        const double chi0_ha_to_ev = PARAM.constants.ha_to_ry * PARAM.constants.ry_to_ev;
        std::cout << "libbse_chi0: QP energies in chi0; mean QP-KS shift of the lowest/highest "
                     "BSE-window state (eV): "
                  << chi0_shift_sum_first / chi0_band_data.k_count * chi0_ha_to_ev << " / "
                  << chi0_shift_sum_last / chi0_band_data.k_count * chi0_ha_to_ev << '\n';
    }
    return chi0_band_data;
}

// First state that is not completely filled and one past the last state that is
// not completely empty, over all spins and k points. For an insulator both are
// the number of valence states.
void find_occupation_ranges(const Chi0BandData &chi0_band_data, int &chi0_first_unfilled_state,
                            int &chi0_occupied_state_end)
{
    double chi0_full_occupation = 0.0;
    for (const double chi0_occupation : chi0_band_data.occupations)
    {
        chi0_full_occupation = std::max(chi0_full_occupation, chi0_occupation);
    }
    const double chi0_occupation_tolerance = 1.e-8 * std::max(chi0_full_occupation, 1.e-300);
    chi0_first_unfilled_state = chi0_band_data.state_count;
    chi0_occupied_state_end = 0;
    for (int spin = 0; spin < chi0_band_data.spin_count; ++spin)
    {
        for (int ik = 0; ik < chi0_band_data.k_count; ++ik)
        {
            for (int state = 0; state < chi0_band_data.state_count; ++state)
            {
                const double chi0_occupation =
                    chi0_band_data.occupations[chi0_band_data.offset(spin, ik, state)];
                if (chi0_occupation < chi0_full_occupation - chi0_occupation_tolerance)
                {
                    chi0_first_unfilled_state = std::min(chi0_first_unfilled_state, state);
                }
                if (chi0_occupation > chi0_occupation_tolerance)
                {
                    chi0_occupied_state_end = std::max(chi0_occupied_state_end, state + 1);
                }
            }
        }
    }
    if (chi0_occupied_state_end == 0 || chi0_first_unfilled_state == chi0_band_data.state_count)
    {
        throw std::runtime_error("libbse_chi0 needs both occupied and unoccupied states");
    }
}

// MPI sum of a complex buffer in pieces that fit the int count of MPI.
void sum_complex_over_ranks(std::vector<Complex> &chi0_buffer, MPI_Comm communicator)
{
    const std::size_t chi0_piece_size = static_cast<std::size_t>(1) << 27;
    std::size_t chi0_start = 0;
    while (chi0_start < chi0_buffer.size())
    {
        const std::size_t chi0_count = std::min(chi0_piece_size, chi0_buffer.size() - chi0_start);
        MPI_Allreduce(MPI_IN_PLACE, chi0_buffer.data() + chi0_start, static_cast<int>(chi0_count),
                      MPI_C_DOUBLE_COMPLEX, MPI_SUM, communicator);
        chi0_start += chi0_count;
    }
}

// B^mu_{n i}(k) for every spin, k point and aux atom (see Chi0HalfCoefficients).
// MPI: uniquely owned C(R) keys (distributed reader) are summed over ranks for
// every k; replicated C(R) is evaluated for a rank-local subset of k points.
// Either way one MPI sum completes the array on every rank.
std::vector<Chi0HalfCoefficients> build_half_coefficients(
    const librpa_int::Dataset &dataset, const Chi0KGrid &chi0_k_grid,
    const Chi0BandData &chi0_band_data, bool chi0_coefficients_distributed)
{
    const int chi0_atom_count = static_cast<int>(dataset.basis_aux.n_atoms);
    const auto chi0_ao_sizes = dataset.basis_wfc.get_atom_nbs();
    std::vector<std::size_t> chi0_ao_offsets(chi0_ao_sizes.size() + 1, 0);
    for (std::size_t iat = 0; iat < chi0_ao_sizes.size(); ++iat)
    {
        chi0_ao_offsets[iat + 1] = chi0_ao_offsets[iat] + chi0_ao_sizes[iat];
    }
    const int chi0_state_count = chi0_band_data.state_count;
    const int chi0_k_count = chi0_band_data.k_count;
    const int chi0_rank = dataset.comm_h.myid;
    const int chi0_rank_count = dataset.comm_h.nprocs;

    std::vector<Chi0HalfCoefficients> chi0_half_coefficients(
        static_cast<std::size_t>(chi0_band_data.spin_count));
    for (int spin = 0; spin < chi0_band_data.spin_count; ++spin)
    {
        auto &chi0_spin_coefficients = chi0_half_coefficients[static_cast<std::size_t>(spin)];
        chi0_spin_coefficients.resize(static_cast<std::size_t>(chi0_k_count));
        for (int ik = 0; ik < chi0_k_count; ++ik)
        {
            chi0_spin_coefficients[static_cast<std::size_t>(ik)].resize(
                static_cast<std::size_t>(chi0_atom_count));
            for (int iat = 0; iat < chi0_atom_count; ++iat)
            {
                const std::size_t chi0_rows =
                    static_cast<std::size_t>(chi0_state_count) * dataset.basis_aux[iat];
                chi0_spin_coefficients[static_cast<std::size_t>(ik)][static_cast<std::size_t>(iat)]
                    .assign(chi0_rows * chi0_ao_sizes[static_cast<std::size_t>(iat)],
                            Complex(0.0, 0.0));
            }
        }

        for (int ik = 0; ik < chi0_k_count; ++ik)
        {
            if (!chi0_coefficients_distributed && ik % chi0_rank_count != chi0_rank)
            {
                continue;
            }
            const auto *chi0_eigenvectors = dataset.mf.find_wfc(spin, 0, ik);
            if (chi0_eigenvectors == nullptr)
            {
                throw std::runtime_error("libbse_chi0: SCF eigenvectors are missing at k point " +
                                         std::to_string(ik));
            }
            if (chi0_eigenvectors->nr < chi0_state_count ||
                chi0_eigenvectors->nc != static_cast<int>(chi0_ao_offsets.back()))
            {
                throw std::runtime_error("libbse_chi0: unexpected SCF eigenvector dimensions");
            }
            const Chi0Vector &chi0_k = chi0_k_grid.k_fractional[static_cast<std::size_t>(ik)];

            for (const auto &[chi0_row_atom, chi0_atom_blocks] : dataset.cs_data.data_libri)
            {
                const int iat = static_cast<int>(chi0_row_atom);
                const int chi0_aux_size = static_cast<int>(dataset.basis_aux[iat]);
                const int chi0_row_ao_size =
                    static_cast<int>(chi0_ao_sizes[static_cast<std::size_t>(iat)]);
                const int chi0_aux_ao_size = chi0_aux_size * chi0_row_ao_size;
                auto &chi0_atom_coefficients =
                    chi0_spin_coefficients[static_cast<std::size_t>(ik)][static_cast<std::size_t>(iat)];
                const std::size_t chi0_coefficient_rows =
                    static_cast<std::size_t>(chi0_state_count) * chi0_aux_size;

                // The key map is sorted by (column atom, cell): process one column atom at a time.
                auto chi0_block = chi0_atom_blocks.begin();
                while (chi0_block != chi0_atom_blocks.end())
                {
                    const int jat = static_cast<int>(chi0_block->first.first);
                    const int chi0_column_ao_size =
                        static_cast<int>(chi0_ao_sizes[static_cast<std::size_t>(jat)]);
                    // A^mu_{i j}(k) = sum_R exp(2*pi*i*k.R) C^mu_{i(0), j(R)}; stored as
                    // the column-major matrix [j][(mu, i)], which is the tensor memory order.
                    std::vector<Complex> chi0_bloch_coefficients(
                        static_cast<std::size_t>(chi0_aux_ao_size) * chi0_column_ao_size,
                        Complex(0.0, 0.0));
                    while (chi0_block != chi0_atom_blocks.end() &&
                           static_cast<int>(chi0_block->first.first) == jat)
                    {
                        const auto &chi0_cell = chi0_block->first.second;
                        const auto &chi0_tensor = chi0_block->second;
                        if (static_cast<int>(chi0_tensor.shape[0]) != chi0_aux_size ||
                            static_cast<int>(chi0_tensor.shape[1]) != chi0_row_ao_size ||
                            static_cast<int>(chi0_tensor.shape[2]) != chi0_column_ao_size)
                        {
                            throw std::runtime_error(
                                "libbse_chi0: RI coefficient block does not match the basis");
                        }
                        const double chi0_angle =
                            chi0_two_pi * (chi0_k[0] * chi0_cell[0] + chi0_k[1] * chi0_cell[1] +
                                           chi0_k[2] * chi0_cell[2]);
                        const double chi0_phase_cos = std::cos(chi0_angle);
                        const double chi0_phase_sin = std::sin(chi0_angle);
                        const double *chi0_tensor_values = chi0_tensor.ptr();
                        const long chi0_element_count =
                            static_cast<long>(chi0_bloch_coefficients.size());
#pragma omp parallel for schedule(static)
                        for (long element = 0; element < chi0_element_count; ++element)
                        {
                            chi0_bloch_coefficients[static_cast<std::size_t>(element)] +=
                                Complex(chi0_phase_cos * chi0_tensor_values[element],
                                        chi0_phase_sin * chi0_tensor_values[element]);
                        }
                        ++chi0_block;
                    }

                    // c_{n j}(k) for the AOs j of the column atom, column-major [n][j].
                    std::vector<Complex> chi0_column_eigenvectors(
                        static_cast<std::size_t>(chi0_state_count) * chi0_column_ao_size);
                    for (int j = 0; j < chi0_column_ao_size; ++j)
                    {
                        for (int state = 0; state < chi0_state_count; ++state)
                        {
                            chi0_column_eigenvectors[static_cast<std::size_t>(j) * chi0_state_count +
                                                     state] = (*chi0_eigenvectors)(
                                state, static_cast<int>(chi0_ao_offsets[static_cast<std::size_t>(jat)]) + j);
                        }
                    }
                    // partial[n][(mu, i)] = sum_j c_{n j}(k) * A^mu_{i j}(k)
                    std::vector<Complex> chi0_partial_coefficients(
                        static_cast<std::size_t>(chi0_state_count) * chi0_aux_ao_size);
                    librpa_int::LapackConnector::gemm_f(
                        'N', 'N', chi0_state_count, chi0_aux_ao_size, chi0_column_ao_size,
                        Complex(1.0, 0.0), chi0_column_eigenvectors.data(), chi0_state_count,
                        chi0_bloch_coefficients.data(), chi0_column_ao_size, Complex(0.0, 0.0),
                        chi0_partial_coefficients.data(), chi0_state_count);
                    // B[(n, mu)][i] += partial[n][(mu, i)]
#pragma omp parallel for schedule(static)
                    for (int i = 0; i < chi0_row_ao_size; ++i)
                    {
                        for (int mu = 0; mu < chi0_aux_size; ++mu)
                        {
                            const std::size_t chi0_partial_column =
                                static_cast<std::size_t>(mu) * chi0_row_ao_size + i;
                            for (int state = 0; state < chi0_state_count; ++state)
                            {
                                chi0_atom_coefficients[static_cast<std::size_t>(i) *
                                                           chi0_coefficient_rows +
                                                       static_cast<std::size_t>(state) *
                                                           chi0_aux_size +
                                                       mu] +=
                                    chi0_partial_coefficients[chi0_partial_column *
                                                                  chi0_state_count +
                                                              state];
                            }
                        }
                    }
                }
            }
        }

        if (chi0_rank_count > 1)
        {
            for (int ik = 0; ik < chi0_k_count; ++ik)
            {
                for (int iat = 0; iat < chi0_atom_count; ++iat)
                {
                    sum_complex_over_ranks(chi0_spin_coefficients[static_cast<std::size_t>(ik)]
                                                                 [static_cast<std::size_t>(iat)],
                                           dataset.comm_h.comm);
                }
            }
        }
    }
    return chi0_half_coefficients;
}

// conj(c_{n i}(k)) for the AOs i of one atom, column-major [i][n].
std::vector<Complex> atom_eigenvector_adjoint(const librpa_int::ComplexMatrix &chi0_eigenvectors,
                                              int chi0_ao_offset, int chi0_ao_size,
                                              int chi0_state_count)
{
    std::vector<Complex> chi0_adjoint(static_cast<std::size_t>(chi0_ao_size) * chi0_state_count);
    for (int state = 0; state < chi0_state_count; ++state)
    {
        for (int i = 0; i < chi0_ao_size; ++i)
        {
            chi0_adjoint[static_cast<std::size_t>(state) * chi0_ao_size + i] =
                std::conj(chi0_eigenvectors(state, chi0_ao_offset + i));
        }
    }
    return chi0_adjoint;
}

// Everything the per-k accumulation needs that does not change with q or k.
struct Chi0Workspace
{
    const librpa_int::Dataset *dataset = nullptr;
    const Chi0KGrid *k_grid = nullptr;
    const Chi0BandData *band_data = nullptr;
    const std::vector<Chi0HalfCoefficients> *half_coefficients = nullptr;
    std::vector<std::size_t> ao_sizes;
    std::vector<std::size_t> ao_offsets;
    int aux_total = 0;
    int first_unfilled_state = 0;
    int occupied_state_end = 0;
    double omega = 0.0;
};

// Add the transitions bra (n, k) -> ket (m, k+q) of one bra/ket state range to
// the column-major accumulator chi0_accumulated(mu, nu):
//   M^mu_{nm}(k, q) = sum_{i in I} conj(c_{n i}(k)) B^mu_{m i}(k+q)
//                   + sum_{i in I} c_{m i}(k+q) conj(B^mu_{n i}(k))          (mu on atom I)
//   chi0_{mu nu}(q) += sum_{n m} w_{nm} M^mu_{nm} conj(M^nu_{nm})
// M is the RI expansion of conj(psi_{n k}) psi_{m k+q} in Bloch sums of the
// auxiliary functions; the two terms are the two centres of the localized RI.
// skip_first_direction_pairs: leave out pairs already covered by the
// occupied -> unoccupied direction (overlapping ranges of partially filled bands).
void accumulate_transition_range(const Chi0Workspace &chi0_workspace, int spin, int ik, int ikq,
                                 int chi0_bra_first, int chi0_bra_end, int chi0_ket_first,
                                 int chi0_ket_end, bool skip_first_direction_pairs,
                                 std::vector<Complex> &chi0_accumulated)
{
    const auto &dataset = *chi0_workspace.dataset;
    const auto &chi0_band_data = *chi0_workspace.band_data;
    const int chi0_state_count = chi0_band_data.state_count;
    const int chi0_aux_total = chi0_workspace.aux_total;
    const int chi0_atom_count = static_cast<int>(dataset.basis_aux.n_atoms);
    const int chi0_ket_count = chi0_ket_end - chi0_ket_first;
    if (chi0_ket_count <= 0 || chi0_bra_end <= chi0_bra_first)
    {
        return;
    }
    const auto &chi0_k_coefficients =
        (*chi0_workspace.half_coefficients)[static_cast<std::size_t>(spin)][static_cast<std::size_t>(ik)];
    const auto &chi0_kq_coefficients =
        (*chi0_workspace.half_coefficients)[static_cast<std::size_t>(spin)][static_cast<std::size_t>(ikq)];
    const auto &chi0_k_eigenvectors = *dataset.mf.find_wfc(spin, 0, ik);
    const auto &chi0_kq_eigenvectors = *dataset.mf.find_wfc(spin, 0, ikq);

    // Bound the pair-density buffers (two aux x pairs matrices) to about 1 GiB.
    const std::size_t chi0_pair_bytes =
        static_cast<std::size_t>(chi0_aux_total) * chi0_ket_count * sizeof(Complex) * 2;
    const int chi0_bra_chunk = static_cast<int>(
        std::max<std::size_t>(1, (static_cast<std::size_t>(1) << 30) / chi0_pair_bytes));

    for (int chi0_chunk_first = chi0_bra_first; chi0_chunk_first < chi0_bra_end;
         chi0_chunk_first += chi0_bra_chunk)
    {
        const int chi0_chunk_end = std::min(chi0_bra_end, chi0_chunk_first + chi0_bra_chunk);
        const int chi0_chunk_count = chi0_chunk_end - chi0_chunk_first;
        const int chi0_pair_count = chi0_chunk_count * chi0_ket_count;

        // w_{nm} = (f_n(k) - f_m(k+q)) / (e_n(k) - e_m(k+q) + i*omega)
        std::vector<Complex> chi0_pair_weights(static_cast<std::size_t>(chi0_pair_count));
        bool chi0_any_weight = false;
        for (int bra = chi0_chunk_first; bra < chi0_chunk_end; ++bra)
        {
            for (int ket = chi0_ket_first; ket < chi0_ket_end; ++ket)
            {
                Complex chi0_weight(0.0, 0.0);
                const bool chi0_in_first_direction = bra < chi0_workspace.occupied_state_end &&
                                                     ket >= chi0_workspace.first_unfilled_state;
                if (!(skip_first_direction_pairs && chi0_in_first_direction))
                {
                    chi0_weight = chi0_transition_weight(
                        chi0_band_data.occupations[chi0_band_data.offset(spin, ik, bra)],
                        chi0_band_data.occupations[chi0_band_data.offset(spin, ikq, ket)],
                        chi0_band_data.energies_ha[chi0_band_data.offset(spin, ik, bra)],
                        chi0_band_data.energies_ha[chi0_band_data.offset(spin, ikq, ket)],
                        chi0_workspace.omega);
                }
                chi0_pair_weights[static_cast<std::size_t>(bra - chi0_chunk_first) * chi0_ket_count +
                                  (ket - chi0_ket_first)] = chi0_weight;
                if (chi0_weight != Complex(0.0, 0.0))
                {
                    chi0_any_weight = true;
                }
            }
        }
        if (!chi0_any_weight)
        {
            continue;
        }

        // Pair densities M[mu][pair], pair = (n - chunk_first) * ket_count + (m - ket_first).
        std::vector<Complex> chi0_pair_density(static_cast<std::size_t>(chi0_aux_total) *
                                               chi0_pair_count);
        for (int iat = 0; iat < chi0_atom_count; ++iat)
        {
            const int chi0_aux_size = static_cast<int>(dataset.basis_aux[iat]);
            const int chi0_ao_size =
                static_cast<int>(chi0_workspace.ao_sizes[static_cast<std::size_t>(iat)]);
            const int chi0_ao_offset =
                static_cast<int>(chi0_workspace.ao_offsets[static_cast<std::size_t>(iat)]);
            const int chi0_coefficient_rows = chi0_state_count * chi0_aux_size;
            const auto chi0_k_adjoint = atom_eigenvector_adjoint(
                chi0_k_eigenvectors, chi0_ao_offset, chi0_ao_size, chi0_state_count);
            const auto chi0_kq_adjoint = atom_eigenvector_adjoint(
                chi0_kq_eigenvectors, chi0_ao_offset, chi0_ao_size, chi0_state_count);

            // first[(m, mu)][n] = sum_i B^mu_{m i}(k+q) conj(c_{n i}(k))
            std::vector<Complex> chi0_first_centre(
                static_cast<std::size_t>(chi0_ket_count) * chi0_aux_size * chi0_chunk_count);
            librpa_int::LapackConnector::gemm_f(
                'N', 'N', chi0_ket_count * chi0_aux_size, chi0_chunk_count, chi0_ao_size,
                Complex(1.0, 0.0),
                chi0_kq_coefficients[static_cast<std::size_t>(iat)].data() +
                    static_cast<std::size_t>(chi0_ket_first) * chi0_aux_size,
                chi0_coefficient_rows,
                chi0_k_adjoint.data() + static_cast<std::size_t>(chi0_chunk_first) * chi0_ao_size,
                chi0_ao_size, Complex(0.0, 0.0), chi0_first_centre.data(),
                chi0_ket_count * chi0_aux_size);
            // second[(n, mu)][m] = sum_i B^mu_{n i}(k) conj(c_{m i}(k+q)); its conjugate enters M.
            std::vector<Complex> chi0_second_centre(
                static_cast<std::size_t>(chi0_chunk_count) * chi0_aux_size * chi0_ket_count);
            librpa_int::LapackConnector::gemm_f(
                'N', 'N', chi0_chunk_count * chi0_aux_size, chi0_ket_count, chi0_ao_size,
                Complex(1.0, 0.0),
                chi0_k_coefficients[static_cast<std::size_t>(iat)].data() +
                    static_cast<std::size_t>(chi0_chunk_first) * chi0_aux_size,
                chi0_coefficient_rows,
                chi0_kq_adjoint.data() + static_cast<std::size_t>(chi0_ket_first) * chi0_ao_size,
                chi0_ao_size, Complex(0.0, 0.0), chi0_second_centre.data(),
                chi0_chunk_count * chi0_aux_size);

            const std::size_t chi0_first_rows =
                static_cast<std::size_t>(chi0_ket_count) * chi0_aux_size;
            const std::size_t chi0_second_rows =
                static_cast<std::size_t>(chi0_chunk_count) * chi0_aux_size;
#pragma omp parallel for schedule(static)
            for (int pair = 0; pair < chi0_pair_count; ++pair)
            {
                const int chi0_bra_local = pair / chi0_ket_count;
                const int chi0_ket_local = pair % chi0_ket_count;
                Complex *chi0_pair_column =
                    chi0_pair_density.data() + static_cast<std::size_t>(pair) * chi0_aux_total;
                for (int mu = 0; mu < chi0_aux_size; ++mu)
                {
                    const std::size_t chi0_global_mu = dataset.basis_aux.get_global_index(
                        iat, static_cast<std::size_t>(mu));
                    const Complex chi0_first_value =
                        chi0_first_centre[static_cast<std::size_t>(chi0_bra_local) *
                                              chi0_first_rows +
                                          static_cast<std::size_t>(chi0_ket_local) * chi0_aux_size +
                                          mu];
                    const Complex chi0_second_value =
                        chi0_second_centre[static_cast<std::size_t>(chi0_ket_local) *
                                               chi0_second_rows +
                                           static_cast<std::size_t>(chi0_bra_local) *
                                               chi0_aux_size +
                                           mu];
                    chi0_pair_column[chi0_global_mu] =
                        chi0_first_value + std::conj(chi0_second_value);
                }
            }
        }

        // weighted[mu][pair] = M[mu][pair] * w[pair]
        std::vector<Complex> chi0_weighted_density(chi0_pair_density.size());
#pragma omp parallel for schedule(static)
        for (int pair = 0; pair < chi0_pair_count; ++pair)
        {
            const Complex chi0_weight = chi0_pair_weights[static_cast<std::size_t>(pair)];
            const std::size_t chi0_column_start = static_cast<std::size_t>(pair) * chi0_aux_total;
            for (int mu = 0; mu < chi0_aux_total; ++mu)
            {
                chi0_weighted_density[chi0_column_start + mu] =
                    chi0_pair_density[chi0_column_start + mu] * chi0_weight;
            }
        }
        // chi0(mu, nu) += sum_pair weighted[mu][pair] * conj(M[nu][pair])
        librpa_int::LapackConnector::gemm_f(
            'N', 'C', chi0_aux_total, chi0_aux_total, chi0_pair_count, Complex(1.0, 0.0),
            chi0_weighted_density.data(), chi0_aux_total, chi0_pair_density.data(), chi0_aux_total,
            Complex(1.0, 0.0), chi0_accumulated.data(), chi0_aux_total);
    }
}

// chi0_{mu nu}(q, i*omega) = sum_{spin, k, n, m} w_{nm}(k, q) M^mu_{nm}(k, q) conj(M^nu_{nm}(k, q))
// in the convention chi0(q) = sum_R exp(+2*pi*i*q.R) chi0_{mu(0), nu(R)} shared by
// the Coulomb matrices and the other chi0 readers. k points are split over MPI ranks.
Matz build_chi0_q(const Chi0Workspace &chi0_workspace, const std::array<int, 3> &q_grid_step)
{
    const auto &dataset = *chi0_workspace.dataset;
    const auto &chi0_band_data = *chi0_workspace.band_data;
    const int chi0_aux_total = chi0_workspace.aux_total;
    const int chi0_state_count = chi0_band_data.state_count;
    std::vector<Complex> chi0_accumulated(
        static_cast<std::size_t>(chi0_aux_total) * chi0_aux_total, Complex(0.0, 0.0));
    auto chi0_accumulated_memory = watch_memory("chi0_accumulated", chi0_accumulated);

    for (int spin = 0; spin < chi0_band_data.spin_count; ++spin)
    {
        for (int ik = 0; ik < chi0_band_data.k_count; ++ik)
        {
            if (ik % dataset.comm_h.nprocs != dataset.comm_h.myid)
            {
                continue;
            }
            const int ikq = find_k_plus_q(*chi0_workspace.k_grid, ik, q_grid_step);
            // Occupied bra at k, unoccupied ket at k+q.
            accumulate_transition_range(chi0_workspace, spin, ik, ikq, 0,
                                        chi0_workspace.occupied_state_end,
                                        chi0_workspace.first_unfilled_state, chi0_state_count,
                                        false, chi0_accumulated);
            // Unoccupied bra at k, occupied ket at k+q.
            accumulate_transition_range(chi0_workspace, spin, ik, ikq,
                                        chi0_workspace.first_unfilled_state, chi0_state_count, 0,
                                        chi0_workspace.occupied_state_end, true, chi0_accumulated);
        }
    }
    sum_complex_over_ranks(chi0_accumulated, dataset.comm_h.comm);

    // Column-major accumulator -> row-major dense matrix expected by Chi0Screening.
    Matz chi0_q(chi0_aux_total, chi0_aux_total, librpa_int::MAJOR::ROW);
#pragma omp parallel for schedule(static)
    for (int mu = 0; mu < chi0_aux_total; ++mu)
    {
        for (int nu = 0; nu < chi0_aux_total; ++nu)
        {
            chi0_q(mu, nu) =
                chi0_accumulated[static_cast<std::size_t>(nu) * chi0_aux_total + mu];
        }
    }
    return chi0_q;
}

// chi0 on one W-grid q point from chi0 on the chi0 coarse grid (Fourier
// interpolation per atom pair with minimum-image cells, see chi0_interpolation_kernel).
Matz interpolate_chi0_q(const librpa_int::Dataset &dataset, const Chi0Grid &chi0_source_grid,
                        const std::vector<Chi0Vector> &chi0_source_q_points,
                        const std::vector<Matz> &chi0_source_matrices,
                        const Chi0Vector &chi0_target_q_point)
{
    const int chi0_aux_total = static_cast<int>(dataset.basis_aux.nb_total);
    const int chi0_atom_count = static_cast<int>(dataset.basis_aux.n_atoms);
    Matz chi0_target_matrix(chi0_aux_total, chi0_aux_total, librpa_int::MAJOR::ROW);
    for (int iat = 0; iat < chi0_atom_count; ++iat)
    {
        const auto &chi0_row_coordinate = dataset.atoms.coords.at(iat);
        const Chi0Vector chi0_row_position = {chi0_row_coordinate.x, chi0_row_coordinate.y,
                                              chi0_row_coordinate.z};
        for (int jat = 0; jat < chi0_atom_count; ++jat)
        {
            const auto &chi0_column_coordinate = dataset.atoms.coords.at(jat);
            const Chi0Vector chi0_column_position = {chi0_column_coordinate.x,
                                                     chi0_column_coordinate.y,
                                                     chi0_column_coordinate.z};
            const auto chi0_kernel = chi0_interpolation_kernel(
                chi0_row_position, chi0_column_position, dataset.pbc.latvec_array,
                chi0_source_grid, chi0_source_q_points, chi0_target_q_point);
            const int chi0_row_size = static_cast<int>(dataset.basis_aux[iat]);
            const int chi0_column_size = static_cast<int>(dataset.basis_aux[jat]);
            for (std::size_t source = 0; source < chi0_source_matrices.size(); ++source)
            {
                const Complex chi0_kernel_value = chi0_kernel[source];
                if (std::abs(chi0_kernel_value) < 1.e-15)
                {
                    continue;
                }
                const Matz &chi0_source_matrix = chi0_source_matrices[source];
#pragma omp parallel for schedule(static)
                for (int a = 0; a < chi0_row_size; ++a)
                {
                    const int mu = static_cast<int>(
                        dataset.basis_aux.get_global_index(iat, static_cast<std::size_t>(a)));
                    for (int b = 0; b < chi0_column_size; ++b)
                    {
                        const int nu = static_cast<int>(
                            dataset.basis_aux.get_global_index(jat, static_cast<std::size_t>(b)));
                        // chi0_IJ(q_target) += K_IJ(q_target, q_source) * chi0_IJ(q_source)
                        chi0_target_matrix(mu, nu) += chi0_kernel_value * chi0_source_matrix(mu, nu);
                    }
                }
            }
        }
    }
    return chi0_target_matrix;
}

std::array<int, 3> grid_step_on_scf(const Chi0Vector &q_fractional, const Chi0Grid &scf_grid)
{
    std::array<int, 3> chi0_step{};
    for (int axis = 0; axis < 3; ++axis)
    {
        chi0_step[axis] = static_cast<int>(std::lround(q_fractional[axis] * scf_grid[axis]));
    }
    return chi0_step;
}

std::size_t half_coefficient_bytes(const std::vector<Chi0HalfCoefficients> &chi0_half_coefficients)
{
    std::size_t chi0_bytes = 0;
    for (const auto &chi0_spin_coefficients : chi0_half_coefficients)
    {
        for (const auto &chi0_k_coefficients : chi0_spin_coefficients)
        {
            for (const auto &chi0_atom_coefficients : chi0_k_coefficients)
            {
                chi0_bytes += chi0_atom_coefficients.size() * sizeof(Complex);
            }
        }
    }
    return chi0_bytes;
}

} // namespace

TensorMap<Complex> build_libbse_chi0_screened_interaction(
    const InputParameters &options, librpa_int::Dataset &dataset,
    const QuasiparticleBands &qp_bands, const std::vector<int> &local_i_atoms,
    const std::vector<int> &local_j_atoms, Chi0Screening &screening,
    std::array<int, 3> &screened_period)
{
    const bool chi0_is_root = dataset.comm_h.myid == 0;
    const Chi0KGrid chi0_k_grid = build_scf_k_grid(dataset);
    const Chi0Grid chi0_scf_grid = chi0_k_grid.period;
    const Chi0Grid chi0_source_grid = resolve_coarse_grid(options.chi0_coarse_grid, chi0_scf_grid,
                                                          chi0_scf_grid, "chi0_coarse_grid");
    const Chi0Grid chi0_w_grid = resolve_coarse_grid(options.w_coarse_grid, chi0_source_grid,
                                                     chi0_scf_grid, "w_coarse_grid");
    const bool chi0_same_grids = chi0_source_grid == chi0_w_grid;
    const double chi0_omega = options.chi0_frequency_ha;

    const Chi0BandData chi0_band_data =
        collect_band_data(options, dataset, qp_bands, chi0_k_grid);
    auto chi0_band_energies_memory = watch_memory("chi0_band_energies", chi0_band_data.energies_ha);

    Chi0Workspace chi0_workspace;
    chi0_workspace.dataset = &dataset;
    chi0_workspace.k_grid = &chi0_k_grid;
    chi0_workspace.band_data = &chi0_band_data;
    chi0_workspace.ao_sizes = dataset.basis_wfc.get_atom_nbs();
    chi0_workspace.ao_offsets.assign(chi0_workspace.ao_sizes.size() + 1, 0);
    for (std::size_t iat = 0; iat < chi0_workspace.ao_sizes.size(); ++iat)
    {
        chi0_workspace.ao_offsets[iat + 1] =
            chi0_workspace.ao_offsets[iat] + chi0_workspace.ao_sizes[iat];
    }
    chi0_workspace.aux_total = static_cast<int>(dataset.basis_aux.nb_total);
    chi0_workspace.omega = chi0_omega;
    find_occupation_ranges(chi0_band_data, chi0_workspace.first_unfilled_state,
                           chi0_workspace.occupied_state_end);

    if (chi0_is_root)
    {
        std::cout << "libbse_chi0: building chi0 inside LibBSE (sum over states in k space)\n"
                  << "  SCF k grid:        " << chi0_scf_grid[0] << ' ' << chi0_scf_grid[1] << ' '
                  << chi0_scf_grid[2] << " (k summation)\n"
                  << "  chi0 coarse grid:  " << chi0_source_grid[0] << ' ' << chi0_source_grid[1]
                  << ' ' << chi0_source_grid[2] << '\n'
                  << "  W coarse grid:     " << chi0_w_grid[0] << ' ' << chi0_w_grid[1] << ' '
                  << chi0_w_grid[2]
                  << (chi0_same_grids ? "" : " (chi0 Fourier-interpolated to this grid)") << '\n'
                  << "  states in chi0:    " << chi0_band_data.state_count << " (occupied up to "
                  << chi0_workspace.occupied_state_end << ", unoccupied from "
                  << chi0_workspace.first_unfilled_state + 1 << ")\n"
                  << "  energies:          " << options.chi0_energy_source << '\n'
                  << "  frequency (Ha):    i*" << chi0_omega << std::endl;
    }

    // The chi0 formats with head/wing read uniquely owned C(R) keys (see read_dataset).
    const bool chi0_coefficients_distributed = options.chi0_headwing;
    const double chi0_coefficients_start_time = MPI_Wtime();
    const std::vector<Chi0HalfCoefficients> chi0_half_coefficients = build_half_coefficients(
        dataset, chi0_k_grid, chi0_band_data, chi0_coefficients_distributed);
    chi0_workspace.half_coefficients = &chi0_half_coefficients;
    if (chi0_is_root)
    {
        std::cout << "libbse_chi0: half-transformed RI coefficients for "
                  << chi0_band_data.k_count << " k points: "
                  << half_coefficient_bytes(chi0_half_coefficients) / (1024.0 * 1024.0 * 1024.0)
                  << " GiB per MPI rank, " << MPI_Wtime() - chi0_coefficients_start_time << " s"
                  << std::endl;
    }

    // chi0 on its own coarse grid. With identical grids every chi0(q) is screened
    // immediately and only one dense chi0 matrix is alive at a time.
    const std::vector<Chi0Vector> chi0_source_q_points = chi0_uniform_q_points(chi0_source_grid);
    const std::vector<Chi0Vector> chi0_w_q_points = chi0_uniform_q_points(chi0_w_grid);
    std::vector<Matz> chi0_source_matrices;
    auto chi0_source_matrices_memory = watch_memory("chi0_source_matrices", chi0_source_matrices);
    if (!chi0_same_grids)
    {
        for (std::size_t iq = 0; iq < chi0_source_q_points.size(); ++iq)
        {
            const double chi0_q_start_time = MPI_Wtime();
            chi0_source_matrices.push_back(build_chi0_q(
                chi0_workspace, grid_step_on_scf(chi0_source_q_points[iq], chi0_scf_grid)));
            if (chi0_is_root)
            {
                std::cout << "libbse_chi0: chi0 q #" << iq + 1 << " / "
                          << chi0_source_q_points.size() << " = ("
                          << chi0_source_q_points[iq][0] << ", " << chi0_source_q_points[iq][1]
                          << ", " << chi0_source_q_points[iq][2] << "), "
                          << MPI_Wtime() - chi0_q_start_time << " s" << std::endl;
            }
        }
    }

    // W(q) on the W coarse grid, then W(R) on the BvK cell of that grid.
    auto chi0_w_pbc = dataset.pbc;
    chi0_w_pbc.set_period(chi0_w_grid[0], chi0_w_grid[1], chi0_w_grid[2]);
    chi0_w_pbc.map_irk_ks.clear();
    LibRPA_API::ScreenedQBlocks chi0_w_q_blocks;
    auto chi0_w_q_blocks_memory = watch_memory("chi0_w_q_blocks", chi0_w_q_blocks);
    for (std::size_t iq = 0; iq < chi0_w_q_points.size(); ++iq)
    {
        const Chi0Vector &chi0_w_q_point = chi0_w_q_points[iq];
        const librpa_int::Vector3_Order<double> chi0_q_fractional(
            chi0_w_q_point[0], chi0_w_q_point[1], chi0_w_q_point[2]);
        const auto chi0_q_cartesian = chi0_q_fractional * dataset.pbc.G;
        const double chi0_q_start_time = MPI_Wtime();
        Matz chi0_q_matrix;
        if (chi0_same_grids)
        {
            chi0_q_matrix =
                build_chi0_q(chi0_workspace, grid_step_on_scf(chi0_w_q_point, chi0_scf_grid));
        }
        else
        {
            chi0_q_matrix = interpolate_chi0_q(dataset, chi0_source_grid, chi0_source_q_points,
                                               chi0_source_matrices, chi0_w_q_point);
        }
        auto chi0_q_matrix_memory = watch_memory("chi0_q_matrix", chi0_q_matrix);
        if (chi0_is_root)
        {
            std::cout << "libbse_chi0: chi0 for W q #" << iq + 1 << " / " << chi0_w_q_points.size()
                      << " = (" << chi0_w_q_point[0] << ", " << chi0_w_q_point[1] << ", "
                      << chi0_w_q_point[2] << ") "
                      << (chi0_same_grids ? "built" : "interpolated") << " in "
                      << MPI_Wtime() - chi0_q_start_time << " s" << std::endl;
        }
        // epsilon = 1 - sqrt(V) chi0 sqrt(V), W = sqrt(V_cut) epsilon^-1 sqrt(V_cut)
        auto chi0_owned_w = screening.screen(chi0_q_matrix, chi0_q_cartesian, chi0_omega);
        chi0_w_pbc.map_irk_ks[chi0_q_cartesian].push_back(chi0_q_cartesian);
        for (auto &[chi0_owned_pair, chi0_owned_block] : chi0_owned_w)
        {
            chi0_w_q_blocks[chi0_owned_pair.first][chi0_owned_pair.second][chi0_q_cartesian] =
                std::move(chi0_owned_block);
        }
    }
    chi0_source_matrices.clear();
    screening.pbc = chi0_w_pbc;
    screened_period = chi0_w_grid;

    // W(R) = (1/N_q) sum_q exp(-2*pi*i*q.R) W(q) on the owner ranks, then to the
    // ranks whose LibRI atom lists need it.
    const auto chi0_owned_w_r =
        LibRPA_API::transform_screened_q_to_r(dataset, chi0_w_pbc, chi0_w_q_blocks);
    chi0_w_q_blocks.clear();
    return distribute_screened_real_space(chi0_owned_w_r, local_i_atoms, local_j_atoms,
                                          dataset.comm_h.comm);
}

} // namespace libbse
