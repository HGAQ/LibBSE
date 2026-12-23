#pragma once

#include "molecular_lri_comm.h"
#include "utils/memory.h"

#include <mpi.h>

#include <cstddef>
#include <vector>

namespace libbse
{

// Adds k-pair blocks to the block-cyclic BSE matrix without global rounds.
//   A(k1 ia, k2 jb) += factor * block(k1, k2)(ia, jb),
//   factor = coefficient * (Hartree -> Rydberg) / nk   (as transform_k_2dlocal)
// transform_k_2dlocal is collective: all ranks must reach it together, so a
// rank that is done with its batch waits for the slowest rank of that batch.
// Here a rank sends the parts owned by other ranks as soon as it has them
// (non-blocking) and takes in what has arrived whenever it calls
// receive_available(). Ranks only meet in finish().
// Each matrix element gets the same single contribution as with
// transform_k_2dlocal, so the matrix is identical.
class KernelBlockExchange
{
public:
    // exchange_message_value_limit: a message is sent when it holds this many
    // values (default 64 MiB; its count stays far below the MPI int limit).
    // exchange_hold_value_limit: a message with fewer values (default 64 KiB)
    // stays open after send_blocks and leaves with later blocks or in
    // finish(), so many small batches do not turn into many small messages.
    KernelBlockExchange(std::vector<Complex> &exchange_matrix,
                        const librpa_int::ArrayDesc &exchange_descriptor,
                        int exchange_nk, int exchange_pair_dimension,
                        double exchange_coefficient,
                        std::size_t exchange_message_value_limit =
                            static_cast<std::size_t>(4) * 1024 * 1024,
                        std::size_t exchange_hold_value_limit = 4096);
    ~KernelBlockExchange();
    KernelBlockExchange(const KernelBlockExchange &) = delete;
    KernelBlockExchange &operator=(const KernelBlockExchange &) = delete;

    // Add the blocks of this rank: parts owned by this rank go into the local
    // matrix, the other parts are sent to their owners. Waits (while taking
    // in messages) only if more than the previous call's messages, and more
    // than one full message, are still on their way: the send buffers stay
    // within about two batches.
    void send_blocks(const KMatrixMap &exchange_blocks);
    // Take in all messages that can be taken in now: repeats its rounds until
    // nothing changes any more, but does not wait for a busy rank. A receive
    // that is open gets more rounds (this rank copies a message of its own
    // node piece by piece) and a short wait, at most a tenth of the time
    // since the previous call (a message from another node arrives without
    // calls of this rank). The receive buffers stay near one full message.
    void receive_available();
    // After the last send_blocks of this rank: take in messages until every
    // rank has called finish() and all messages have arrived.
    void finish();
    // Largest size of all exchange buffers of this rank so far, in bytes.
    std::size_t peak_buffer_bytes() const;
    // Seconds of this rank so far: waiting in send_blocks until earlier
    // messages have arrived; cutting blocks into local parts and messages;
    // all calls of receive_available (the wait above and finish() included);
    // adding received blocks to the matrix (a part of the receive seconds).
    double flow_wait_seconds() const;
    double pack_seconds() const;
    double receive_seconds() const;
    double add_seconds() const;
    // Messages sent by this rank and calls of receive_available so far.
    unsigned long long sent_message_count() const;
    unsigned long long poll_count() const;

private:
    // Walk all blocks cut at the ScaLAPACK block borders. Count mode adds the
    // message values per destination rank to exchange_destination_values;
    // otherwise the parts are added to the local matrix or to the messages.
    void distribute_blocks(const KMatrixMap &exchange_blocks, bool exchange_count_only,
                           std::vector<std::size_t> &exchange_destination_values);
    // Send the open message of one destination rank (non-blocking).
    void start_send(int exchange_destination);
    // Add the blocks of one received message to the local matrix.
    void add_received_values(const std::vector<Complex> &exchange_message_values);
    void update_peak_buffer_values();

    std::vector<Complex> &exchange_matrix_;
    const librpa_int::ArrayDesc &exchange_descriptor_;
    int exchange_pair_dimension_;
    double exchange_factor_;
    std::size_t exchange_message_value_limit_;
    std::size_t exchange_hold_value_limit_;
    // Private copy of the matrix communicator: the messages of this exchange
    // cannot be mixed up with other traffic.
    MPI_Comm exchange_comm_;
    int exchange_rank_;
    int exchange_size_;
    bool exchange_finished_;

    // Open message per destination rank. A message is a sequence of parts:
    //   (global_row, global_column), (rows, columns), rows * columns values
    // with the two index pairs stored as complex numbers.
    std::vector<std::vector<Complex>> exchange_fill_values_;
    // Messages on their way to other ranks, and their requests.
    std::vector<std::vector<Complex>> exchange_send_values_;
    std::vector<MPI_Request> exchange_send_requests_;
    // Messages being received from other ranks, and their requests.
    std::vector<std::vector<Complex>> exchange_receive_values_;
    std::vector<MPI_Request> exchange_receive_requests_;
    MemoryWatch exchange_fill_values_memory_;
    MemoryWatch exchange_send_values_memory_;
    MemoryWatch exchange_receive_values_memory_;

    // Messages sent to / received from every rank (for finish()).
    std::vector<int> exchange_sent_message_counts_;
    std::vector<int> exchange_received_message_counts_;
    // Values in the open messages of all destination ranks.
    std::size_t exchange_open_values_;
    std::size_t exchange_send_values_in_flight_;
    std::size_t exchange_receive_values_in_flight_;
    std::size_t exchange_previous_call_values_;
    std::size_t exchange_peak_buffer_values_;
    // Seconds and counts for the timing report.
    double exchange_seconds_flow_wait_;
    double exchange_seconds_pack_;
    double exchange_seconds_receive_;
    double exchange_seconds_add_;
    unsigned long long exchange_sent_messages_;
    unsigned long long exchange_poll_count_;
    // MPI_Wtime at the end of the previous receive_available call; the time
    // since then sets how long a look may wait for an open receive.
    double exchange_previous_look_end_time_;
};

} // namespace libbse
