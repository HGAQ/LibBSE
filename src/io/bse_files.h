#pragma once

#include "bse/bse_types.h"

namespace librpa_int
{
class Dataset;
}

namespace libbse
{

QuasiparticleBands read_qp_bands(const InputParameters &options,
                                 const librpa_int::Dataset &dataset);

TensorMap<Complex> read_screened_interaction(const InputParameters &options,
                                             const TensorMap<Complex> &bare_coulomb,
                                             std::size_t cell_count,
                                             const std::vector<int> &local_i_atoms,
                                             const std::vector<int> &local_j_atoms);

// Velocity on consecutive fine k points, in the storage of LibRPA's velocity_matrix
// (element [row][column] = <column|v|row>, Hartree atomic units).
struct FineVelocityWindow
{
    int first_k = 0;
    int k_count = 0;
    int nbands = 0;
    std::vector<Complex> velocity_elements;

    const Complex &element(int ik, int direction, int row, int column) const;
};

// Read k points [first_k, first_k + k_count) of a velocity file on the fine k list
// (band_kpath_info order); text and binary v1 formats of velocity_matrix.
// The file must hold exactly fine_nk k points, one spin and at least last_band bands.
FineVelocityWindow read_fine_velocity_window(const std::string &velocity_path, int fine_nk,
                                             int last_band, int first_k, int k_count);

TensorMap<Complex> convert_lri_coefficients(librpa_int::Dataset &dataset);

void remap_to_nearest_bvk_cell(TensorMap<Complex> &tensors, const librpa_int::Dataset &dataset);

// Same minimum-image remap for tensors that are periodic on another BvK cell
// than the SCF one (W built on a coarser q grid): every stored cell is replaced
// by its image cell + period * T closest to the atom pair.
void remap_to_nearest_bvk_cell(TensorMap<Complex> &tensors, const librpa_int::Dataset &dataset,
                               const std::array<int, 3> &tensor_period);

} // namespace libbse
