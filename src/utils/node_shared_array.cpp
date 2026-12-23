#include "node_shared_array.h"

#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>

namespace libbse
{
namespace
{

// Memory-tracker view of the node-shared storage (named observer, no lambda).
struct NodeSharedValuesMemoryObserver
{
    const std::complex<double> *node_shared_values;
    std::uint64_t node_shared_bytes;
    std::string memory_name;

    void operator()(MemoryVisitor &memory_visitor) const
    {
        memory_visitor.add(node_shared_values, node_shared_bytes, memory_name);
    }
};

} // namespace

NodeSharedComplexArray::~NodeSharedComplexArray()
{
    // MPI_Win_free is collective. During exception unwinding the other ranks
    // of the node do not reach this point, so leave the window to MPI_Abort.
    if (std::uncaught_exceptions() > 0) return;
    int mpi_is_finalized = 0;
    MPI_Finalized(&mpi_is_finalized);
    if (mpi_is_finalized) return;
    release();
}

void NodeSharedComplexArray::allocate(MPI_Comm parent_comm,
                                      std::size_t node_shared_element_count,
                                      const std::string &memory_name)
{
    release();

    // All ranks that can map the same physical memory form one node group.
    MPI_Comm_split_type(parent_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &node_comm_);
    MPI_Comm_rank(node_comm_, &node_rank_);
    MPI_Comm_size(node_comm_, &node_size_);

    const std::size_t node_shared_bytes =
        node_shared_element_count * sizeof(std::complex<double>);
    if (node_shared_bytes
        > static_cast<std::size_t>(std::numeric_limits<MPI_Aint>::max()))
        throw std::overflow_error("node-shared array exceeds the MPI address range");

    // Node rank 0 allocates everything; the others attach with size zero.
    const MPI_Aint node_shared_local_bytes =
        node_rank_ == 0 ? static_cast<MPI_Aint>(node_shared_bytes) : 0;
    void *node_shared_local_base = nullptr;
    // Report an allocation failure (e.g. /dev/shm too small) as an exception.
    MPI_Comm_set_errhandler(node_comm_, MPI_ERRORS_RETURN);
    const int node_shared_allocate_status = MPI_Win_allocate_shared(
        node_shared_local_bytes, static_cast<int>(sizeof(std::complex<double>)),
        MPI_INFO_NULL, node_comm_, &node_shared_local_base, &node_shared_window_);
    MPI_Comm_set_errhandler(node_comm_, MPI_ERRORS_ARE_FATAL);
    if (node_shared_allocate_status != MPI_SUCCESS)
    {
        node_shared_window_ = MPI_WIN_NULL;
        throw std::runtime_error(
            "cannot allocate the node-shared array " + memory_name + " ("
            + std::to_string(node_shared_bytes / (1024.0 * 1024.0 * 1024.0))
            + " GiB); check the shared-memory backing directory (/dev/shm)");
    }

    // Every rank maps the segment of node rank 0.
    MPI_Aint node_shared_segment_bytes = 0;
    int node_shared_displacement_unit = 0;
    void *node_shared_segment_base = nullptr;
    MPI_Win_shared_query(node_shared_window_, 0, &node_shared_segment_bytes,
                         &node_shared_displacement_unit, &node_shared_segment_base);
    if (node_shared_element_count > 0
        && (node_shared_segment_base == nullptr
            || static_cast<std::size_t>(node_shared_segment_bytes) < node_shared_bytes))
        throw std::runtime_error("cannot map the node-shared array " + memory_name);

    node_shared_values_ = static_cast<std::complex<double> *>(node_shared_segment_base);
    node_shared_element_count_ = node_shared_element_count;
    if (node_rank_ == 0)
        node_shared_values_memory_ = std::make_unique<MemoryWatch>(
            NodeSharedValuesMemoryObserver{
                node_shared_values_, static_cast<std::uint64_t>(node_shared_bytes),
                memory_name});
}

void NodeSharedComplexArray::release()
{
    node_shared_values_memory_.reset();
    if (node_shared_window_ != MPI_WIN_NULL) MPI_Win_free(&node_shared_window_);
    if (node_comm_ != MPI_COMM_NULL) MPI_Comm_free(&node_comm_);
    node_shared_window_ = MPI_WIN_NULL;
    node_comm_ = MPI_COMM_NULL;
    node_shared_values_ = nullptr;
    node_shared_element_count_ = 0;
    node_rank_ = 0;
    node_size_ = 1;
}

} // namespace libbse
