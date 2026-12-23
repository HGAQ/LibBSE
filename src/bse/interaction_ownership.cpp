#include "interaction_ownership.h"

#include <stdexcept>

namespace libbse
{

bool InteractionOwnership::owns(int ownership_iat, int ownership_jat,
                                std::size_t ownership_cell_index) const
{
    if (ownership_iat < 0 || ownership_iat >= ownership_atom_count
        || ownership_jat < 0 || ownership_jat >= ownership_atom_count
        || ownership_cell_index >= ownership_cell_count)
        throw std::out_of_range("interaction block is outside the ownership range");

    const unsigned long long ownership_atoms =
        static_cast<unsigned long long>(ownership_atom_count);
    const unsigned long long ownership_cells =
        static_cast<unsigned long long>(ownership_cell_count);
    const unsigned long long ownership_task_count =
        ownership_atoms * ownership_atoms * ownership_cells;
    // t = (I * nat + J) * ncell + cell_index
    const unsigned long long ownership_task =
        (static_cast<unsigned long long>(ownership_iat) * ownership_atoms
         + static_cast<unsigned long long>(ownership_jat)) * ownership_cells
        + static_cast<unsigned long long>(ownership_cell_index);
    // owner(t) = floor(t * node_size / task_count)
    const unsigned long long ownership_owner =
        ownership_task * static_cast<unsigned long long>(ownership_node_size)
        / ownership_task_count;
    return ownership_owner == static_cast<unsigned long long>(ownership_node_rank);
}

InteractionOwnership build_interaction_ownership(MPI_Comm parent_comm,
                                                 int ownership_atom_count,
                                                 std::size_t ownership_cell_count)
{
    InteractionOwnership interaction_ownership;
    interaction_ownership.ownership_atom_count = ownership_atom_count;
    interaction_ownership.ownership_cell_count = ownership_cell_count;

    // Same split as NodeSharedComplexArray::allocate, so the node ranks agree.
    MPI_Comm ownership_node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(parent_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &ownership_node_comm);
    MPI_Comm_rank(ownership_node_comm, &interaction_ownership.ownership_node_rank);
    MPI_Comm_size(ownership_node_comm, &interaction_ownership.ownership_node_size);
    MPI_Comm_free(&ownership_node_comm);
    return interaction_ownership;
}

} // namespace libbse
