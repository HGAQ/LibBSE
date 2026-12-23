#pragma once

#include "memory.h"

#include <mpi.h>

#include <complex>
#include <cstddef>
#include <memory>
#include <string>

namespace libbse
{

// One complex array per compute node, mapped into every MPI rank of that
// node through an MPI-3 shared-memory window. Read-only kernel data that
// every rank needs (for example the AO->MO RI coefficients of all k points)
// is then stored once per node instead of once per rank.
//
// Ownership: node rank 0 owns the storage; the other node ranks hold a
// mapping of the same pages. The values are NOT initialized by allocate().
// Ranks may write disjoint parts concurrently; after the fill, a barrier on
// node_comm() must separate the last write from the first read.
class NodeSharedComplexArray
{
public:
    NodeSharedComplexArray() = default;
    ~NodeSharedComplexArray();
    NodeSharedComplexArray(const NodeSharedComplexArray &) = delete;
    NodeSharedComplexArray &operator=(const NodeSharedComplexArray &) = delete;

    // Collective over parent_comm. memory_name is the memory-tracker label.
    void allocate(MPI_Comm parent_comm, std::size_t node_shared_element_count,
                  const std::string &memory_name);
    // Collective over the ranks of one node. Safe to call when not allocated.
    void release();

    bool allocated() const { return node_shared_window_ != MPI_WIN_NULL; }
    std::complex<double> *data() { return node_shared_values_; }
    const std::complex<double> *data() const { return node_shared_values_; }
    std::size_t size() const { return node_shared_element_count_; }
    // Communicator of the ranks that share this array (one node).
    MPI_Comm node_comm() const { return node_comm_; }
    int node_rank() const { return node_rank_; }
    int node_size() const { return node_size_; }

private:
    MPI_Comm node_comm_ = MPI_COMM_NULL;
    MPI_Win node_shared_window_ = MPI_WIN_NULL;
    std::complex<double> *node_shared_values_ = nullptr;
    std::size_t node_shared_element_count_ = 0;
    int node_rank_ = 0;
    int node_size_ = 1;
    // Registered on node rank 0 only, so the bytes are counted once per node.
    std::unique_ptr<MemoryWatch> node_shared_values_memory_;
};

} // namespace libbse
