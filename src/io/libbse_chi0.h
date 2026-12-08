#pragma once

#include "bse/bse_types.h"

#include <array>
#include <vector>

namespace librpa_int
{
class Dataset;
}

namespace libbse
{
class Chi0Screening;

// screened_format libbse_chi0: build the independent-particle response chi0(q)
// inside LibBSE from the SCF-grid KS eigenvectors, the RI coefficients C(R) and
// KS (or QP) energies, as the periodic BSE of FHI-aims does, then screen it:
//   chi0(q) on chi0_coarse_grid  ->  [multilinear q interpolation]  ->  chi0(q) on w_coarse_grid
//   W(q) = sqrt(V_cut) (1 - sqrt(V) chi0 sqrt(V))^-1 sqrt(V_cut)  ->  W(R) on the W BvK cell.
// Both grids must divide the SCF k grid: k+q has to be an SCF k point and V(q)
// is only stored on the SCF q points. The later interpolation of W(R) to the
// dense BSE k grid is unchanged.
// Returns W(R) for the LibRI atom lists of this rank; screened_period receives
// the BvK period of the returned W(R) (the W coarse grid).
TensorMap<Complex> build_libbse_chi0_screened_interaction(
    const InputParameters &options, librpa_int::Dataset &dataset,
    const QuasiparticleBands &qp_bands, const std::vector<int> &local_i_atoms,
    const std::vector<int> &local_j_atoms, Chi0Screening &screening,
    std::array<int, 3> &screened_period);

} // namespace libbse
