#pragma once

#include "utils/node_shared_array.h"

#include <../src/core/ri.h>

#include <mpi.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace libbse
{

// One real RI tensor C^I_P(s, t; J, R) of LibRPA: coefficient_auxiliary_count
// x coefficient_row_orbitals x coefficient_column_orbitals values, row major
// in (P, s, t). Non-owning: coefficient_values points into a LibRPA tensor or
// into a NodeSharedCoefficients store.
struct RealCoefficientView
{
    int coefficient_iat = 0;
    int coefficient_jat = 0;
    std::array<int, 3> coefficient_cell{0, 0, 0};
    std::size_t coefficient_auxiliary_count = 0;
    std::size_t coefficient_row_orbitals = 0;
    std::size_t coefficient_column_orbitals = 0;
    const double *coefficient_values = nullptr;
};

// Views of all tensors of a LibRPA coefficient map (this rank's own copies),
// ordered by (I, J, R) as the map itself.
std::vector<RealCoefficientView> list_real_coefficients(
    const librpa_int::Cs_LRI &coefficient_source);

// The real RI tensors of all atom pairs and cells, stored once per compute
// node in MPI shared memory instead of once per MPI rank.
//
// Life cycle: take_tensors() moves the tensors that the ranks of a node hold
// between them into the store; from then on the store is read only, until
// release().
class NodeSharedCoefficients
{
public:
    // Collective over parent_comm. The ranks of one node must hold disjoint
    // sets of tensors in coefficient_source (each tensor on exactly one rank
    // of the node). The tensors are copied into one array shared by the node
    // and coefficient_source is cleared.
    // Returns false, with no store and coefficient_source unchanged on every
    // rank, if two ranks of some node hold a tensor with the same (I, J, R).
    bool take_tensors(MPI_Comm parent_comm, librpa_int::Cs_LRI &coefficient_source,
                      const std::string &memory_name);
    // Collective over the ranks of one node. Safe to call when not allocated.
    void release();
    bool allocated() const { return shared_coefficient_pairs_.allocated(); }

    std::size_t tensor_count() const { return shared_coefficient_tensors_.size(); }
    // Views of all tensors ordered by (I, J, R); valid until release().
    const std::vector<RealCoefficientView> &list_tensors() const
    {
        return shared_coefficient_tensors_;
    }
    // Private copies of all tensors in LibRPA's map of this rank.
    void copy_to_coefficients(librpa_int::Cs_LRI &coefficient_target) const;

private:
    // The values of all tensors, one after the other. The array type is
    // complex: two consecutive real values share one complex element (a
    // std::complex<double> array is layout-compatible with a double array of
    // twice the length).
    NodeSharedComplexArray shared_coefficient_pairs_;
    // Tensor list with coefficient_values pointing into shared_coefficient_pairs_.
    std::vector<RealCoefficientView> shared_coefficient_tensors_;
};

} // namespace libbse
