#pragma once

#include "utils/node_shared_array.h"

#include <../src/core/ri.h>

#include <mpi.h>

#include <complex>
#include <cstddef>
#include <string>
#include <vector>

namespace libbse
{

// One Coulomb block V_IJ(q): coulomb_rows x coulomb_columns values, row major.
// Non-owning: coulomb_values points into a LibRPA matrix or into a
// NodeSharedCoulomb store.
struct CoulombBlockView
{
    int coulomb_iat = 0;
    int coulomb_jat = 0;
    librpa_int::Vector3_Order<double> coulomb_q;
    std::size_t coulomb_rows = 0;
    std::size_t coulomb_columns = 0;
    const std::complex<double> *coulomb_values = nullptr;
};

// Views of all blocks of a LibRPA Coulomb map (this rank's own copies).
std::vector<CoulombBlockView> list_coulomb_blocks(
    const librpa_int::atpair_k_cplx_mat_t &coulomb_blocks);

// The Coulomb blocks V_IJ(q) of all atom pairs and q points, stored once per
// compute node in MPI shared memory instead of once per MPI rank.
//
// Life cycle: allocate() with the list of blocks, zero_local_share() and
// wait_for_node() on every rank, then ranks write disjoint elements through
// block_values(), wait_for_node() again, and from then on the store is read
// only. drop_block() removes a block from list_blocks() and copy_to_blocks().
class NodeSharedCoulomb
{
public:
    // Collective over parent_comm. coulomb_block_layout lists the blocks in
    // an order that is the same on every rank; its coulomb_values are ignored.
    void allocate(MPI_Comm parent_comm,
                  const std::vector<CoulombBlockView> &coulomb_block_layout,
                  const std::string &memory_name);
    // Collective over the ranks of one node. Safe to call when not allocated.
    void release();
    bool allocated() const { return shared_coulomb_values_.allocated(); }

    // Zero this rank's share of the values; every rank of the node calls it.
    void zero_local_share();
    // Wait until every rank of the node has finished its writes.
    void wait_for_node() const;

    std::size_t block_count() const { return shared_coulomb_blocks_.size(); }
    const CoulombBlockView &block_layout(std::size_t coulomb_block_index) const
    {
        return shared_coulomb_blocks_[coulomb_block_index];
    }
    std::complex<double> *block_values(std::size_t coulomb_block_index);
    // Exclude a block from list_blocks() and copy_to_blocks(). Every rank of
    // the node must drop the same blocks.
    void drop_block(std::size_t coulomb_block_index);

    // Views of the kept blocks; valid until release().
    std::vector<CoulombBlockView> list_blocks() const;
    // Private copies of the kept blocks in LibRPA's map of this rank.
    void copy_to_blocks(librpa_int::atpair_k_cplx_mat_t &coulomb_blocks) const;

    MPI_Comm node_comm() const { return shared_coulomb_values_.node_comm(); }
    int node_rank() const { return shared_coulomb_values_.node_rank(); }
    int node_size() const { return shared_coulomb_values_.node_size(); }

private:
    NodeSharedComplexArray shared_coulomb_values_;
    // Block list with coulomb_values pointing into shared_coulomb_values_.
    std::vector<CoulombBlockView> shared_coulomb_blocks_;
    // 1 for a kept block, 0 after drop_block().
    std::vector<char> shared_coulomb_block_kept_;
};

} // namespace libbse
