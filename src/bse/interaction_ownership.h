#pragma once

#include <mpi.h>

#include <cstddef>

namespace libbse
{

// Decides which MPI rank of a compute node builds the real-space interaction
// block (atom I, atom J, cell index). Every block is then built by exactly
// one rank of each node and kept once per node in shared memory, instead of
// being built and stored by every rank.
struct InteractionOwnership
{
    int ownership_atom_count = 0;
    std::size_t ownership_cell_count = 0;
    int ownership_node_rank = 0;
    int ownership_node_size = 1;

    // The blocks are numbered t = (I * nat + J) * ncell + cell_index and cut
    // into node_size contiguous slices of equal length:
    //   owner(t) = floor(t * node_size / (nat * nat * ncell)).
    bool owns(int ownership_iat, int ownership_jat,
              std::size_t ownership_cell_index) const;
};

// Collective over parent_comm. The ranks of one shared-memory node are
// numbered in the order of their parent ranks, as in NodeSharedComplexArray.
InteractionOwnership build_interaction_ownership(MPI_Comm parent_comm,
                                                 int ownership_atom_count,
                                                 std::size_t ownership_cell_count);

} // namespace libbse
