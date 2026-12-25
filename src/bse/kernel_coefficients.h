#pragma once

#include "bse_types.h"
#include "utils/node_shared_array.h"

#include <RI/global/Tensor.h>

#include <mpi.h>

#include <cstddef>
#include <vector>

namespace libbse
{

// AO->MO RI coefficients of ALL k points and ALL atoms, stored once per
// compute node (MPI shared memory), plus the selected KS wavefunctions.
//
// For atom mu with auxiliary functions P, orbitals s and bands m:
//   C_k(P, s, m) = sum_{nu, R, t} C^mu_P(s, t; nu, R) exp(i 2 pi k.R) c_k(m, t)
// (LibRI LRI_k::cal_Csk_ao_mo). The store keeps it as two row-major matrices
// per (k, atom), with the orbital index s last so that every MO-pair
// coefficient is one matrix product over s:
//   occupied part X^O_k[(P, o)][s] = C_k(P, s, o)
//   virtual  part X^V_k[(P, v)][s] = C_k(P, s, nocc + v)
class KernelCoefficientStore
{
public:
    // Collective over kernel_comm. kernel_atom_auxiliary_counts[mu] and
    // kernel_atom_orbital_counts[mu] are the numbers of P and s of atom mu.
    void allocate(MPI_Comm kernel_comm, std::size_t kernel_nk,
                  const std::vector<std::size_t> &kernel_atom_auxiliary_counts,
                  const std::vector<std::size_t> &kernel_atom_orbital_counts,
                  std::size_t nocc, std::size_t nvirt);
    // Collective over the ranks of one node.
    void release();
    bool allocated() const { return kernel_coefficient_values_.allocated(); }

    // k points [kernel_fill_first, kernel_fill_first + kernel_fill_count)
    // that this rank transforms and writes: the ranks of a node split all k.
    void fill_range(int &kernel_fill_first, int &kernel_fill_count) const;
    // Copy the LibRI tensor C_k(P, s, m) of one (k, atom) into the store.
    void store_atom_coefficients(int kernel_k, int kernel_atom,
                                 const RI::Tensor<Complex> &kernel_csk_ao_mo);
    // Wait until every rank of the node has finished writing.
    void finish_fill();

    // Selected wavefunctions c_k(m, s) of one k point, row-major
    // (nocc + nvirt) x (all orbitals), replicated on every rank (small).
    void set_wavefunctions(int kernel_k, const Complex *kernel_k_wavefunctions);

    // Replace the auxiliary functions P of every atom by fewer functions a:
    //   C_k(a, s, m) = sum_P T_mu(P, a) C_k(P, s, m)
    // T_mu is real, row-major auxiliary_count(mu) x compressed_auxiliary_counts[mu]
    // (AuxiliaryCompression). In place; collective over the ranks of one node.
    void compress_auxiliary(const std::vector<std::size_t> &compressed_auxiliary_counts,
                            const std::vector<std::vector<double>> &compression_vectors);

    std::size_t atom_count() const { return kernel_atom_auxiliary_counts_.size(); }
    std::size_t auxiliary_total() const { return kernel_auxiliary_total_; }
    std::size_t auxiliary_offset(std::size_t kernel_atom) const
    {
        return kernel_atom_auxiliary_offsets_[kernel_atom];
    }
    std::size_t auxiliary_count(std::size_t kernel_atom) const
    {
        return kernel_atom_auxiliary_counts_[kernel_atom];
    }
    std::size_t band_count(bool kernel_band_is_virtual) const
    {
        return kernel_band_is_virtual ? nvirt_ : nocc_;
    }

    // MO-pair RI coefficients of one k pair, for all atoms stacked over P:
    //   M^P_{m1 m2}(kL, kR) = sum_s conj(c_kL(m1, s)) C_kR(P, s, m2)
    //                       + sum_s conj(C_kL(P, s, m1)) c_kR(m2, s)
    // (RI::Cs_ao_mo_to_Cs_mo with is_left_conj; its other branch is conj(M)).
    // Written to
    //   kernel_pair_coefficients[P * kernel_row_stride + kernel_column_offset
    //                            + m1 * n2 + m2]
    // as M, or as conj(M) when kernel_conjugate is set. m1 (m2) runs over the
    // occupied or virtual bands as selected by the two flags. The two work
    // vectors belong to the calling thread.
    void write_pair_coefficients(
        int kernel_k_left, int kernel_k_right,
        bool kernel_first_is_virtual, bool kernel_second_is_virtual,
        bool kernel_conjugate,
        Complex *kernel_pair_coefficients,
        std::size_t kernel_row_stride, std::size_t kernel_column_offset,
        std::vector<Complex> &kernel_left_product_work,
        std::vector<Complex> &kernel_right_product_work) const;

private:
    // X^O_k (or X^V_k) of one atom: rows (P, m), columns s.
    const Complex *coefficient_block(int kernel_k, std::size_t kernel_atom,
                                     bool kernel_band_is_virtual) const;
    // c_k(m, s) restricted to one band type and one atom; the row stride of
    // the returned matrix is kernel_orbital_total_.
    const Complex *wavefunction_block(int kernel_k, std::size_t kernel_atom,
                                      bool kernel_band_is_virtual) const;

    NodeSharedComplexArray kernel_coefficient_values_;
    std::vector<Complex> kernel_wavefunction_values_;
    std::vector<std::size_t> kernel_atom_auxiliary_counts_;
    std::vector<std::size_t> kernel_atom_auxiliary_offsets_;
    std::vector<std::size_t> kernel_atom_orbital_counts_;
    std::vector<std::size_t> kernel_atom_orbital_offsets_;
    // Offset of the (k, atom) block inside the values of one k point.
    std::vector<std::size_t> kernel_atom_value_offsets_;
    std::size_t kernel_values_per_k_ = 0;
    std::size_t kernel_auxiliary_total_ = 0;
    std::size_t kernel_orbital_total_ = 0;
    std::size_t kernel_nk_ = 0;
    std::size_t nocc_ = 0;
    std::size_t nvirt_ = 0;
};

} // namespace libbse
