#pragma once

#include "bse_types.h"
#include "io/node_shared_coefficients.h"

#include <librpa_file_reader.hpp>

#include <cstddef>
#include <vector>

namespace libbse
{

// One real RI coefficient tensor C_P(s, t; nu, R) of a row atom mu, as LibRPA
// read it, together with the cell that its Fourier phase uses.
struct KernelRealCoefficientCell
{
    // R folded into the centred BvK cell, as LibRI stores it (cell % period).
    Cell phase_cell{0, 0, 0};
    // Row-major (P, s, t) values owned by the source of the views.
    const double *coefficient_values = nullptr;
};

// Real RI tensors of row atom kernel_row_atom among kernel_coefficient_views
// (ordered by (I, J, R): of Dataset::cs_data or of a node-shared store),
// grouped by the column atom nu: the returned vector has one list per atom.
// The tensors stay owned by their source and must outlive the returned lists.
std::vector<std::vector<KernelRealCoefficientCell>> list_real_coefficient_cells(
    const librpa_int::Dataset &dataset,
    const std::vector<RealCoefficientView> &kernel_coefficient_views, int kernel_row_atom);

// AO->MO transform of the real RI tensors of one (row atom mu, column atom nu)
// pair for a chunk of k points, without a complex copy of the tensors:
//   C_k(P, s, t) = sum_R exp(i 2 pi k.R) C_P(s, t; nu, R)
//   C_k(P, s, m) += sum_t C_k(P, s, t) c_k(m, t)
// (the same two steps as LibRI LRI_k::cal_Csk_ao_mo).
//   kernel_pair_cells               tensors of the pair, each (P s) x t row-major
//   kernel_pair_row_count           number of (P, s) rows
//   kernel_column_orbital_count     number of orbitals t of atom nu
//   kernel_chunk_kpoints[c]         fractional k of chunk entry c
//   kernel_chunk_wavefunctions[c]   c_k(m, t) of atom nu: kernel_band_total rows
//                                   with row stride kernel_wavefunction_stride
//   kernel_chunk_coefficients[c]    C_k(P, s, m), row-major (P s) x m, added to
//   kernel_fourier_work             work array of the caller, resized here
void add_real_coefficient_transform(
    const std::vector<KernelRealCoefficientCell> &kernel_pair_cells,
    std::size_t kernel_pair_row_count,
    std::size_t kernel_column_orbital_count,
    const std::vector<KPoint> &kernel_chunk_kpoints,
    const std::vector<const Complex *> &kernel_chunk_wavefunctions,
    std::size_t kernel_wavefunction_stride,
    std::size_t kernel_band_total,
    const std::vector<Complex *> &kernel_chunk_coefficients,
    std::vector<Complex> &kernel_fourier_work);

} // namespace libbse
