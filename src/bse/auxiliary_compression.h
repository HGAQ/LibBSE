#pragma once

#include "kernel_coefficients.h"

#include <mpi.h>

#include <cstddef>
#include <vector>

namespace libbse
{

// Smaller auxiliary basis for the screened kernel (natural auxiliary
// functions). The kernel needs the RI coefficients of the selected bands only:
//   M^P_{m1 m2}(kL, kR) ,  m1 m2 = occupied pairs and virtual pairs.
// For atom mu they fill a space smaller than its auxiliary functions P. What
// counts is their size in the interaction, so they are weighted with the
// on-site block S_mu = W_mu,mu(R = 0):
//   N = S^(1/2) M ,   G_mu = Re sum_{kL kR m1 m2} N N^H .
// The eigenvectors U_mu of G_mu with the largest eigenvalues are kept:
//   c^a     = sum_P T_mu(P, a) M^P ,             T = S^(1/2)  U ,
//   W_ab(R) = sum_PQ B_mu(P, a) W_PQ(R) B_nu(Q, b) ,  B = S^(-1/2) U ,
//   sum_PQ M^P W_PQ conj(M^Q) ~ sum_ab c^a W_ab conj(c^b) .
// T and B are real, so conj(M) needs no second transformation. Without
// truncation the result is exact.
struct AuxiliaryCompression
{
    // Number of kept functions a of every atom.
    std::vector<std::size_t> compressed_auxiliary_counts;
    // T_mu(P, a) and B_mu(P, a), row-major auxiliary_count(mu) x compressed
    // count, one matrix per atom.
    std::vector<std::vector<double>> coefficient_vectors;
    std::vector<std::vector<double>> interaction_vectors;
};

// Collective over compression_comm; every rank gets the same vectors.
// onsite_interactions[mu] is S_mu (real symmetric, row-major).
// compression_threshold is the largest allowed ||N - U U^T N|| / ||N|| of an
// atom (Frobenius norm over the sampled k pairs).
AuxiliaryCompression build_auxiliary_compression(
    const KernelCoefficientStore &kernel_coefficients, std::size_t kernel_nk,
    const std::vector<std::vector<double>> &onsite_interactions,
    double compression_threshold, MPI_Comm compression_comm);

} // namespace libbse
