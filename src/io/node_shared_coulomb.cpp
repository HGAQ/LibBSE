#include "node_shared_coulomb.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace libbse
{

std::vector<CoulombBlockView> list_coulomb_blocks(
    const librpa_int::atpair_k_cplx_mat_t &coulomb_blocks)
{
    std::vector<CoulombBlockView> coulomb_block_views;
    for (const auto &[iat, coulomb_j_blocks] : coulomb_blocks)
    {
        for (const auto &[jat, coulomb_q_matrices] : coulomb_j_blocks)
        {
            for (const auto &[q, coulomb_q_matrix] : coulomb_q_matrices)
            {
                CoulombBlockView coulomb_block_view;
                coulomb_block_view.coulomb_iat = static_cast<int>(iat);
                coulomb_block_view.coulomb_jat = static_cast<int>(jat);
                coulomb_block_view.coulomb_q = q;
                coulomb_block_view.coulomb_rows =
                    static_cast<std::size_t>(coulomb_q_matrix->nr);
                coulomb_block_view.coulomb_columns =
                    static_cast<std::size_t>(coulomb_q_matrix->nc);
                coulomb_block_view.coulomb_values = coulomb_q_matrix->c;
                coulomb_block_views.push_back(coulomb_block_view);
            }
        }
    }
    return coulomb_block_views;
}

void NodeSharedCoulomb::allocate(MPI_Comm parent_comm,
                                 const std::vector<CoulombBlockView> &coulomb_block_layout,
                                 const std::string &memory_name)
{
    release();

    // Offset of every block in the shared array: blocks follow one another.
    std::vector<std::size_t> coulomb_block_offsets(coulomb_block_layout.size(), 0);
    std::size_t coulomb_value_total = 0;
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < coulomb_block_layout.size();
         ++coulomb_block_index)
    {
        coulomb_block_offsets[coulomb_block_index] = coulomb_value_total;
        coulomb_value_total += coulomb_block_layout[coulomb_block_index].coulomb_rows
                               * coulomb_block_layout[coulomb_block_index].coulomb_columns;
    }
    shared_coulomb_values_.allocate(parent_comm, coulomb_value_total, memory_name);

    shared_coulomb_blocks_ = coulomb_block_layout;
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < shared_coulomb_blocks_.size();
         ++coulomb_block_index)
    {
        shared_coulomb_blocks_[coulomb_block_index].coulomb_values =
            shared_coulomb_values_.data() + coulomb_block_offsets[coulomb_block_index];
    }
    shared_coulomb_block_kept_.assign(shared_coulomb_blocks_.size(), 1);
}

void NodeSharedCoulomb::release()
{
    shared_coulomb_values_.release();
    shared_coulomb_blocks_.clear();
    shared_coulomb_block_kept_.clear();
}

void NodeSharedCoulomb::zero_local_share()
{
    // Node rank r zeroes elements [r * n / size, (r + 1) * n / size).
    const std::size_t coulomb_value_total = shared_coulomb_values_.size();
    const std::size_t coulomb_node_size = static_cast<std::size_t>(node_size());
    const std::size_t coulomb_node_rank = static_cast<std::size_t>(node_rank());
    const std::size_t coulomb_share_begin =
        coulomb_value_total * coulomb_node_rank / coulomb_node_size;
    const std::size_t coulomb_share_end =
        coulomb_value_total * (coulomb_node_rank + 1) / coulomb_node_size;
    std::fill(shared_coulomb_values_.data() + coulomb_share_begin,
              shared_coulomb_values_.data() + coulomb_share_end,
              std::complex<double>(0.0, 0.0));
}

void NodeSharedCoulomb::wait_for_node() const
{
    if (!allocated()) return;
    MPI_Barrier(node_comm());
}

std::complex<double> *NodeSharedCoulomb::block_values(std::size_t coulomb_block_index)
{
    if (coulomb_block_index >= shared_coulomb_blocks_.size())
        throw std::out_of_range("Coulomb block index is outside the node-shared store");
    // The view pointer is const for readers; the store itself may write.
    return shared_coulomb_values_.data()
           + (shared_coulomb_blocks_[coulomb_block_index].coulomb_values
              - shared_coulomb_values_.data());
}

void NodeSharedCoulomb::drop_block(std::size_t coulomb_block_index)
{
    if (coulomb_block_index >= shared_coulomb_block_kept_.size())
        throw std::out_of_range("Coulomb block index is outside the node-shared store");
    shared_coulomb_block_kept_[coulomb_block_index] = 0;
}

std::vector<CoulombBlockView> NodeSharedCoulomb::list_blocks() const
{
    std::vector<CoulombBlockView> coulomb_block_views;
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < shared_coulomb_blocks_.size();
         ++coulomb_block_index)
    {
        if (shared_coulomb_block_kept_[coulomb_block_index] != 0)
            coulomb_block_views.push_back(shared_coulomb_blocks_[coulomb_block_index]);
    }
    return coulomb_block_views;
}

void NodeSharedCoulomb::copy_to_blocks(librpa_int::atpair_k_cplx_mat_t &coulomb_blocks) const
{
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < shared_coulomb_blocks_.size();
         ++coulomb_block_index)
    {
        if (shared_coulomb_block_kept_[coulomb_block_index] == 0) continue;
        const CoulombBlockView &coulomb_block_view = shared_coulomb_blocks_[coulomb_block_index];
        std::shared_ptr<librpa_int::ComplexMatrix> coulomb_private_block =
            std::make_shared<librpa_int::ComplexMatrix>();
        coulomb_private_block->create(static_cast<int>(coulomb_block_view.coulomb_rows),
                                      static_cast<int>(coulomb_block_view.coulomb_columns));
        std::copy(coulomb_block_view.coulomb_values,
                  coulomb_block_view.coulomb_values
                      + coulomb_block_view.coulomb_rows * coulomb_block_view.coulomb_columns,
                  coulomb_private_block->c);
        coulomb_blocks[static_cast<librpa_int::atom_t>(coulomb_block_view.coulomb_iat)]
                      [static_cast<librpa_int::atom_t>(coulomb_block_view.coulomb_jat)]
                      [coulomb_block_view.coulomb_q] = coulomb_private_block;
    }
}

} // namespace libbse
