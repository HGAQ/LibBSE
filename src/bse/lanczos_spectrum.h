#pragma once

#include "bse_types.h"

#include <librpa_file_reader.hpp>

#include <vector>

namespace libbse
{

// Poles of one spectral function
//   D_u(w) = <u| delta(w - A) |u>  ~  sum_j weights[j] delta(w - energies_ry[j]),
// from the Lanczos tridiagonal matrix T of A and the start vector u:
//   T s_j = energies_ry[j] s_j ,   weights[j] = |u|^2 |s_j(1)|^2 .
// The poles are Ritz values, not eigenstates of A. Their sums over a window
// that is wide against the energy resolution are those of A.
struct LanczosPoles
{
    std::vector<double> energies_ry;
    std::vector<double> weights;
};

struct LanczosSolution
{
    // One entry per start vector; filled on rank 0 only.
    std::vector<LanczosPoles> lanczos_poles;
    int lanczos_steps = 0;
    // Largest change of a broadened spectral function in the last check
    // interval, relative to its maximum.
    double lanczos_spectrum_change = 0.0;
    bool lanczos_converged = false;
    // Wall seconds on rank 0: local matrix products and their MPI sums.
    double lanczos_product_seconds = 0.0;
    double lanczos_reduction_seconds = 0.0;
};

// Lanczos recursion for several start vectors at once. The vectors have
// separate recursions and share the reads of the matrix.
//   matrix_local     distributed Hermitian matrix A (Ry), not changed
//   start_vectors    replicated on all ranks, column-major (dimension x count)
//   half_width_ry    Lorentz half width of the spectrum that has to converge
//   tolerance        relative change of that spectrum at which the loop stops
LanczosSolution solve_lanczos_poles(const std::vector<Complex> &matrix_local,
                                    const librpa_int::ArrayDesc &descriptor,
                                    const std::vector<Complex> &start_vectors,
                                    int start_vector_count, double half_width_ry,
                                    double tolerance, int maximum_steps);

} // namespace libbse
