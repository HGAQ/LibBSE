#include "kernel_block_exchange.h"

#include "parameter/parameter.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace libbse
{
namespace
{

// Tag of the block messages on the private communicator.
const int exchange_message_tag = 4711;

// Remove entry exchange_index from a message list and its request list by
// moving the last entry into its place.
void remove_exchange_message(std::size_t exchange_index,
                             std::vector<std::vector<Complex>> &exchange_message_values,
                             std::vector<MPI_Request> &exchange_message_requests)
{
    exchange_message_values[exchange_index].swap(exchange_message_values.back());
    exchange_message_values.pop_back();
    exchange_message_requests[exchange_index] = exchange_message_requests.back();
    exchange_message_requests.pop_back();
}

// Indices of the requests that are complete, in ascending order.
std::vector<int> completed_exchange_requests(std::vector<MPI_Request> &exchange_message_requests)
{
    std::vector<int> exchange_completed_indices;
    if (exchange_message_requests.empty())
        return exchange_completed_indices;
    const int exchange_request_count = static_cast<int>(exchange_message_requests.size());
    exchange_completed_indices.resize(exchange_message_requests.size());
    int exchange_completed_count = 0;
    MPI_Testsome(exchange_request_count, exchange_message_requests.data(),
                 &exchange_completed_count, exchange_completed_indices.data(),
                 MPI_STATUSES_IGNORE);
    if (exchange_completed_count == MPI_UNDEFINED || exchange_completed_count < 0)
        exchange_completed_count = 0;
    exchange_completed_indices.resize(static_cast<std::size_t>(exchange_completed_count));
    std::sort(exchange_completed_indices.begin(), exchange_completed_indices.end());
    return exchange_completed_indices;
}

} // namespace

KernelBlockExchange::KernelBlockExchange(std::vector<Complex> &exchange_matrix,
                                         const librpa_int::ArrayDesc &exchange_descriptor,
                                         int exchange_nk, int exchange_pair_dimension,
                                         double exchange_coefficient,
                                         std::size_t exchange_message_value_limit,
                                         std::size_t exchange_hold_value_limit)
    : exchange_matrix_(exchange_matrix),
      exchange_descriptor_(exchange_descriptor),
      exchange_pair_dimension_(exchange_pair_dimension),
      // factor = coefficient * (Hartree -> Rydberg) / nk, as transform_k_2dlocal
      exchange_factor_(exchange_coefficient * PARAM.constants.ha_to_ry
                       / static_cast<double>(exchange_nk)),
      exchange_message_value_limit_(exchange_message_value_limit),
      exchange_hold_value_limit_(exchange_hold_value_limit),
      exchange_comm_(MPI_COMM_NULL),
      exchange_rank_(0),
      exchange_size_(1),
      exchange_finished_(false),
      exchange_fill_values_memory_(watch_memory("exchange_fill_values", exchange_fill_values_)),
      exchange_send_values_memory_(watch_memory("exchange_send_values", exchange_send_values_)),
      exchange_receive_values_memory_(
          watch_memory("exchange_receive_values", exchange_receive_values_)),
      exchange_open_values_(0),
      exchange_send_values_in_flight_(0),
      exchange_receive_values_in_flight_(0),
      exchange_previous_call_values_(0),
      exchange_peak_buffer_values_(0),
      exchange_seconds_flow_wait_(0.0),
      exchange_seconds_pack_(0.0),
      exchange_seconds_receive_(0.0),
      exchange_seconds_add_(0.0),
      exchange_sent_messages_(0),
      exchange_poll_count_(0),
      exchange_previous_look_end_time_(MPI_Wtime())
{
    if (exchange_matrix.size()
        != static_cast<std::size_t>(exchange_descriptor.lld()) * exchange_descriptor.n_loc())
        throw std::invalid_argument("invalid local BSE matrix storage");
    if (exchange_nk <= 0 || exchange_pair_dimension <= 0 || exchange_message_value_limit == 0)
        throw std::invalid_argument("invalid BSE block exchange dimensions");
    MPI_Comm_dup(exchange_descriptor.comm(), &exchange_comm_);
    MPI_Comm_rank(exchange_comm_, &exchange_rank_);
    MPI_Comm_size(exchange_comm_, &exchange_size_);
    exchange_fill_values_.resize(static_cast<std::size_t>(exchange_size_));
    exchange_sent_message_counts_.assign(static_cast<std::size_t>(exchange_size_), 0);
    exchange_received_message_counts_.assign(static_cast<std::size_t>(exchange_size_), 0);
}

KernelBlockExchange::~KernelBlockExchange()
{
    // Messages still on their way (an error is being passed up): the
    // communicator is left alone, the job is about to stop.
    if (exchange_comm_ != MPI_COMM_NULL && exchange_send_requests_.empty()
        && exchange_receive_requests_.empty())
        MPI_Comm_free(&exchange_comm_);
}

std::size_t KernelBlockExchange::peak_buffer_bytes() const
{
    return exchange_peak_buffer_values_ * sizeof(Complex);
}

double KernelBlockExchange::flow_wait_seconds() const
{
    return exchange_seconds_flow_wait_;
}

double KernelBlockExchange::pack_seconds() const
{
    return exchange_seconds_pack_;
}

double KernelBlockExchange::receive_seconds() const
{
    return exchange_seconds_receive_;
}

double KernelBlockExchange::add_seconds() const
{
    return exchange_seconds_add_;
}

unsigned long long KernelBlockExchange::sent_message_count() const
{
    return exchange_sent_messages_;
}

unsigned long long KernelBlockExchange::poll_count() const
{
    return exchange_poll_count_;
}

void KernelBlockExchange::update_peak_buffer_values()
{
    exchange_peak_buffer_values_ = std::max(
        exchange_peak_buffer_values_,
        exchange_open_values_ + exchange_send_values_in_flight_
            + exchange_receive_values_in_flight_);
}

void KernelBlockExchange::start_send(int exchange_destination)
{
    std::vector<Complex> &exchange_open_values =
        exchange_fill_values_[static_cast<std::size_t>(exchange_destination)];
    if (exchange_open_values.empty())
        return;
    if (exchange_open_values.size()
        > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("BSE matrix block message exceeds the MPI count limit");
    // The message keeps its storage when the list grows: only the vector
    // objects move, not the values a request points to.
    exchange_send_values_.push_back(std::vector<Complex>());
    exchange_send_values_.back().swap(exchange_open_values);
    const std::vector<Complex> &exchange_message_values = exchange_send_values_.back();
    MPI_Request exchange_send_request = MPI_REQUEST_NULL;
    MPI_Isend(exchange_message_values.data(), static_cast<int>(exchange_message_values.size()),
              MPI_C_DOUBLE_COMPLEX, exchange_destination, exchange_message_tag, exchange_comm_,
              &exchange_send_request);
    exchange_send_requests_.push_back(exchange_send_request);
    exchange_open_values_ -= exchange_message_values.size();
    exchange_send_values_in_flight_ += exchange_message_values.size();
    ++exchange_sent_message_counts_[static_cast<std::size_t>(exchange_destination)];
    ++exchange_sent_messages_;
}

void KernelBlockExchange::distribute_blocks(
    const KMatrixMap &exchange_blocks, bool exchange_count_only,
    std::vector<std::size_t> &exchange_destination_values)
{
    const int exchange_row_block = exchange_descriptor_.mb();
    const int exchange_column_block = exchange_descriptor_.nb();
    const std::size_t exchange_block_values_expected =
        static_cast<std::size_t>(exchange_pair_dimension_)
        * static_cast<std::size_t>(exchange_pair_dimension_);
    const std::size_t exchange_local_stride =
        static_cast<std::size_t>(exchange_descriptor_.lld());

    for (KMatrixMap::const_iterator exchange_k1_entry = exchange_blocks.begin();
         exchange_k1_entry != exchange_blocks.end(); ++exchange_k1_entry)
    {
        const int exchange_row_base = exchange_k1_entry->first * exchange_pair_dimension_;
        const std::map<int, RI::Tensor<Complex>> &exchange_k2_blocks = exchange_k1_entry->second;
        for (std::map<int, RI::Tensor<Complex>>::const_iterator exchange_k2_entry =
                 exchange_k2_blocks.begin();
             exchange_k2_entry != exchange_k2_blocks.end(); ++exchange_k2_entry)
        {
            const RI::Tensor<Complex> &exchange_block = exchange_k2_entry->second;
            if (exchange_block.shape.get_shape_all() != exchange_block_values_expected)
                throw std::runtime_error("BSE k-pair block with unexpected dimensions");
            const Complex *exchange_block_values = exchange_block.ptr();
            const int exchange_column_base = exchange_k2_entry->first * exchange_pair_dimension_;

            // Cut the block at the ScaLAPACK block borders: every part has
            // one owner rank.
            int exchange_column = 0;
            while (exchange_column < exchange_pair_dimension_)
            {
                const int exchange_global_column = exchange_column_base + exchange_column;
                const int exchange_next_column = std::min(
                    (exchange_global_column / exchange_column_block + 1) * exchange_column_block
                        - exchange_column_base,
                    exchange_pair_dimension_);
                int exchange_row = 0;
                while (exchange_row < exchange_pair_dimension_)
                {
                    const int exchange_global_row = exchange_row_base + exchange_row;
                    const int exchange_next_row = std::min(
                        (exchange_global_row / exchange_row_block + 1) * exchange_row_block
                            - exchange_row_base,
                        exchange_pair_dimension_);
                    const int exchange_destination = exchange_descriptor_.get_pnum(
                        exchange_descriptor_.g2p_r()[static_cast<std::size_t>(exchange_global_row)],
                        exchange_descriptor_.g2p_c()[static_cast<std::size_t>(
                            exchange_global_column)]);
                    const int exchange_part_rows = exchange_next_row - exchange_row;
                    const int exchange_part_columns = exchange_next_column - exchange_column;
                    // Two index pairs in front of the values of a part.
                    const std::size_t exchange_part_values =
                        2 + static_cast<std::size_t>(exchange_part_rows)
                                * static_cast<std::size_t>(exchange_part_columns);

                    if (exchange_count_only)
                    {
                        if (exchange_destination != exchange_rank_)
                            exchange_destination_values[static_cast<std::size_t>(
                                exchange_destination)] += exchange_part_values;
                    }
                    else if (exchange_destination == exchange_rank_)
                    {
                        const int exchange_local_row =
                            exchange_descriptor_.indx_g2l_r(exchange_global_row);
                        const int exchange_local_column =
                            exchange_descriptor_.indx_g2l_c(exchange_global_column);
                        // A(k1 ia, k2 jb) += factor * block(ia, jb)
                        for (int exchange_part_column = 0;
                             exchange_part_column < exchange_part_columns; ++exchange_part_column)
                        {
                            const std::size_t exchange_matrix_offset =
                                static_cast<std::size_t>(exchange_local_row)
                                + static_cast<std::size_t>(exchange_local_column
                                                           + exchange_part_column)
                                      * exchange_local_stride;
                            const std::size_t exchange_block_offset =
                                static_cast<std::size_t>(exchange_row)
                                + static_cast<std::size_t>(exchange_column + exchange_part_column)
                                      * static_cast<std::size_t>(exchange_pair_dimension_);
                            for (int exchange_part_row = 0; exchange_part_row < exchange_part_rows;
                                 ++exchange_part_row)
                            {
                                exchange_matrix_[exchange_matrix_offset
                                                 + static_cast<std::size_t>(exchange_part_row)] +=
                                    exchange_block_values[exchange_block_offset
                                                          + static_cast<std::size_t>(
                                                              exchange_part_row)]
                                    * exchange_factor_;
                            }
                        }
                    }
                    else
                    {
                        std::vector<Complex> &exchange_open_values =
                            exchange_fill_values_[static_cast<std::size_t>(exchange_destination)];
                        std::size_t &exchange_remaining_values =
                            exchange_destination_values[static_cast<std::size_t>(
                                exchange_destination)];
                        if (exchange_open_values.empty())
                            exchange_open_values.reserve(
                                std::min(exchange_remaining_values,
                                         exchange_message_value_limit_)
                                + exchange_part_values);
                        std::size_t exchange_cursor = exchange_open_values.size();
                        exchange_open_values.resize(exchange_cursor + exchange_part_values);
                        exchange_open_values_ += exchange_part_values;
                        exchange_open_values[exchange_cursor] =
                            Complex(static_cast<double>(exchange_global_row),
                                    static_cast<double>(exchange_global_column));
                        exchange_open_values[exchange_cursor + 1] =
                            Complex(static_cast<double>(exchange_part_rows),
                                    static_cast<double>(exchange_part_columns));
                        exchange_cursor += 2;
                        // The factor is applied by the sender.
                        for (int exchange_part_column = 0;
                             exchange_part_column < exchange_part_columns; ++exchange_part_column)
                        {
                            const std::size_t exchange_block_offset =
                                static_cast<std::size_t>(exchange_row)
                                + static_cast<std::size_t>(exchange_column + exchange_part_column)
                                      * static_cast<std::size_t>(exchange_pair_dimension_);
                            for (int exchange_part_row = 0; exchange_part_row < exchange_part_rows;
                                 ++exchange_part_row)
                            {
                                exchange_open_values[exchange_cursor] =
                                    exchange_block_values[exchange_block_offset
                                                          + static_cast<std::size_t>(
                                                              exchange_part_row)]
                                    * exchange_factor_;
                                ++exchange_cursor;
                            }
                        }
                        exchange_remaining_values -=
                            std::min(exchange_remaining_values, exchange_part_values);
                        if (exchange_open_values.size() >= exchange_message_value_limit_)
                            start_send(exchange_destination);
                    }
                    exchange_row = exchange_next_row;
                }
                exchange_column = exchange_next_column;
            }
        }
    }
}

void KernelBlockExchange::send_blocks(const KMatrixMap &exchange_blocks)
{
    if (exchange_finished_)
        throw std::logic_error("BSE block exchange used after finish()");
    // Flow control: the messages of the previous call may still be on their
    // way, older ones must have arrived before more are packed. One full
    // message may always be on its way: small batches never wait for a rank
    // that is busy and takes in messages only now and then.
    const std::size_t exchange_flight_value_limit =
        std::max(exchange_previous_call_values_, exchange_message_value_limit_);
    const double exchange_flow_wait_start = MPI_Wtime();
    while (exchange_send_values_in_flight_ > exchange_flight_value_limit)
        receive_available();
    const double exchange_pack_start = MPI_Wtime();
    exchange_seconds_flow_wait_ += exchange_pack_start - exchange_flow_wait_start;

    std::vector<std::size_t> exchange_destination_values(
        static_cast<std::size_t>(exchange_size_), 0);
    distribute_blocks(exchange_blocks, true, exchange_destination_values);
    std::size_t exchange_call_values = 0;
    for (std::size_t exchange_destination = 0;
         exchange_destination < exchange_destination_values.size(); ++exchange_destination)
        exchange_call_values += exchange_destination_values[exchange_destination];

    distribute_blocks(exchange_blocks, false, exchange_destination_values);
    // A small open message waits for the blocks of later calls.
    for (int exchange_destination = 0; exchange_destination < exchange_size_;
         ++exchange_destination)
    {
        if (exchange_fill_values_[static_cast<std::size_t>(exchange_destination)].size()
            >= exchange_hold_value_limit_)
            start_send(exchange_destination);
    }
    exchange_previous_call_values_ = exchange_call_values;
    update_peak_buffer_values();
    exchange_seconds_pack_ += MPI_Wtime() - exchange_pack_start;
    receive_available();
}

void KernelBlockExchange::add_received_values(
    const std::vector<Complex> &exchange_message_values)
{
    const std::size_t exchange_local_stride =
        static_cast<std::size_t>(exchange_descriptor_.lld());
    std::size_t exchange_cursor = 0;
    while (exchange_cursor < exchange_message_values.size())
    {
        if (exchange_cursor + 2 > exchange_message_values.size())
            throw std::runtime_error("truncated BSE matrix block message");
        const int exchange_global_row =
            static_cast<int>(std::lround(exchange_message_values[exchange_cursor].real()));
        const int exchange_global_column =
            static_cast<int>(std::lround(exchange_message_values[exchange_cursor].imag()));
        const int exchange_part_rows =
            static_cast<int>(std::lround(exchange_message_values[exchange_cursor + 1].real()));
        const int exchange_part_columns =
            static_cast<int>(std::lround(exchange_message_values[exchange_cursor + 1].imag()));
        exchange_cursor += 2;
        const int exchange_local_row = exchange_descriptor_.indx_g2l_r(exchange_global_row);
        const int exchange_local_column = exchange_descriptor_.indx_g2l_c(exchange_global_column);
        if (exchange_local_row < 0 || exchange_local_column < 0 || exchange_part_rows <= 0
            || exchange_part_columns <= 0)
            throw std::runtime_error("received a BSE matrix block on the wrong MPI rank");
        const std::size_t exchange_part_values =
            static_cast<std::size_t>(exchange_part_rows)
            * static_cast<std::size_t>(exchange_part_columns);
        if (exchange_cursor + exchange_part_values > exchange_message_values.size())
            throw std::runtime_error("truncated BSE matrix block message");
        // A(k1 ia, k2 jb) += value (the sender applied the factor)
        for (int exchange_part_column = 0; exchange_part_column < exchange_part_columns;
             ++exchange_part_column)
        {
            const std::size_t exchange_matrix_offset =
                static_cast<std::size_t>(exchange_local_row)
                + static_cast<std::size_t>(exchange_local_column + exchange_part_column)
                      * exchange_local_stride;
            const std::size_t exchange_message_offset =
                exchange_cursor
                + static_cast<std::size_t>(exchange_part_column)
                      * static_cast<std::size_t>(exchange_part_rows);
            for (int exchange_part_row = 0; exchange_part_row < exchange_part_rows;
                 ++exchange_part_row)
            {
                exchange_matrix_[exchange_matrix_offset
                                 + static_cast<std::size_t>(exchange_part_row)] +=
                    exchange_message_values[exchange_message_offset
                                            + static_cast<std::size_t>(exchange_part_row)];
            }
        }
        exchange_cursor += exchange_part_values;
    }
}

void KernelBlockExchange::receive_available()
{
    const double exchange_receive_start = MPI_Wtime();
    ++exchange_poll_count_;
    // One round: start a receive for the messages that wait, add the blocks
    // of the complete receives, free the buffers of the sends that have
    // arrived. Each MPI call of a round moves the MPI library forward by one
    // step only, and one step brings in a few waiting messages or completes
    // about one large message (measured with Open MPI 5 and UCX). So rounds
    // are repeated until exchange_idle_round_limit rounds in a row changed
    // nothing: a look takes in all that can be taken in now. A receive that
    // needs the sender's part stays open for the next look.
    // A large message from a rank of the same node is copied by the receiver,
    // one piece per MPI call (measured: about 1 MiB per call, 63 calls for
    // 64 MiB, also while the sender is busy), and a round sees no change
    // until the last piece. So an open receive adds idle rounds:
    //   idle round limit = 3 + open receive values / exchange_round_value_count
    // With 4096 values (64 KiB) per round the limit is far above the calls
    // that the copy needs; rounds that do nothing cost well below 1 us each.
    const std::size_t exchange_idle_round_base = 3;
    const std::size_t exchange_round_value_count = 4096;
    std::size_t exchange_idle_round_limit = exchange_idle_round_base;
    std::size_t exchange_idle_rounds = 0;
    // A large message from another node is moved by the network card without
    // calls of this rank (measured: 64 MiB in 2.3 ms, about 32000 rounds
    // without a change), so the idle round limit alone took in one message
    // per look. So a look also stays with an open receive for a short time
    // after the last change:
    //   wait allowance = min(exchange_wait_seconds_limit,
    //                        exchange_wait_fraction * seconds since the previous look)
    // The fraction bounds the cost of a receive that needs the sender's part.
    const double exchange_wait_fraction = 0.1;
    const double exchange_wait_seconds_limit = 0.1;
    double exchange_wait_allowance =
        exchange_wait_fraction * (exchange_receive_start - exchange_previous_look_end_time_);
    if (exchange_wait_allowance > exchange_wait_seconds_limit)
        exchange_wait_allowance = exchange_wait_seconds_limit;
    double exchange_last_change_time = exchange_receive_start;
    bool exchange_look_open = true;
    while (exchange_look_open)
    {
        bool exchange_round_active = false;
        // 1. Start a receive for the messages that have arrived, while the
        //    receive buffers are below one full message. Only this thread
        //    receives on the private communicator, so the receive posted for
        //    (source, tag) takes exactly the message that was probed.
        //    (MPI_Improbe/MPI_Imrecv are not used: with Open MPI 5.0.9 and
        //    UCX a request of MPI_Imrecv crashes in MPI_Testsome.)
        while (exchange_receive_values_in_flight_ < exchange_message_value_limit_)
        {
            int exchange_message_waiting = 0;
            MPI_Status exchange_message_status;
            MPI_Iprobe(MPI_ANY_SOURCE, exchange_message_tag, exchange_comm_,
                       &exchange_message_waiting, &exchange_message_status);
            if (!exchange_message_waiting)
                break;
            int exchange_message_count = 0;
            MPI_Get_count(&exchange_message_status, MPI_C_DOUBLE_COMPLEX,
                          &exchange_message_count);
            if (exchange_message_count == MPI_UNDEFINED || exchange_message_count < 0)
                throw std::runtime_error("BSE matrix block message of unknown size");
            exchange_receive_values_.push_back(
                std::vector<Complex>(static_cast<std::size_t>(exchange_message_count)));
            MPI_Request exchange_receive_request = MPI_REQUEST_NULL;
            MPI_Irecv(exchange_receive_values_.back().data(), exchange_message_count,
                      MPI_C_DOUBLE_COMPLEX, exchange_message_status.MPI_SOURCE,
                      exchange_message_tag, exchange_comm_, &exchange_receive_request);
            exchange_receive_requests_.push_back(exchange_receive_request);
            exchange_receive_values_in_flight_ +=
                static_cast<std::size_t>(exchange_message_count);
            ++exchange_received_message_counts_[static_cast<std::size_t>(
                exchange_message_status.MPI_SOURCE)];
            exchange_round_active = true;
        }
        update_peak_buffer_values();

        // 2. Add the blocks of the complete receives and free their buffers.
        //    Highest index first: removal moves the last entry into the gap.
        const std::vector<int> exchange_completed_receives =
            completed_exchange_requests(exchange_receive_requests_);
        const double exchange_add_start = MPI_Wtime();
        for (std::size_t exchange_position = exchange_completed_receives.size();
             exchange_position > 0; --exchange_position)
        {
            const std::size_t exchange_index =
                static_cast<std::size_t>(exchange_completed_receives[exchange_position - 1]);
            add_received_values(exchange_receive_values_[exchange_index]);
            exchange_receive_values_in_flight_ -= exchange_receive_values_[exchange_index].size();
            remove_exchange_message(exchange_index, exchange_receive_values_,
                                    exchange_receive_requests_);
        }
        if (!exchange_completed_receives.empty())
        {
            exchange_seconds_add_ += MPI_Wtime() - exchange_add_start;
            exchange_round_active = true;
        }

        // 3. Free the buffers of the sends that have arrived.
        const std::vector<int> exchange_completed_sends =
            completed_exchange_requests(exchange_send_requests_);
        for (std::size_t exchange_position = exchange_completed_sends.size();
             exchange_position > 0; --exchange_position)
        {
            const std::size_t exchange_index =
                static_cast<std::size_t>(exchange_completed_sends[exchange_position - 1]);
            exchange_send_values_in_flight_ -= exchange_send_values_[exchange_index].size();
            remove_exchange_message(exchange_index, exchange_send_values_,
                                    exchange_send_requests_);
        }
        if (!exchange_completed_sends.empty())
            exchange_round_active = true;

        if (exchange_round_active)
        {
            exchange_idle_rounds = 0;
            exchange_last_change_time = MPI_Wtime();
        }
        else
        {
            ++exchange_idle_rounds;
        }
        exchange_idle_round_limit =
            exchange_idle_round_base
            + exchange_receive_values_in_flight_ / exchange_round_value_count;
        // The look goes on below the idle round limit, and with an open
        // receive also inside the wait allowance.
        exchange_look_open = (exchange_idle_rounds < exchange_idle_round_limit);
        if (!exchange_look_open && exchange_receive_values_in_flight_ > 0)
        {
            exchange_look_open =
                (MPI_Wtime() - exchange_last_change_time < exchange_wait_allowance);
        }
    }
    exchange_previous_look_end_time_ = MPI_Wtime();
    exchange_seconds_receive_ += exchange_previous_look_end_time_ - exchange_receive_start;
}

void KernelBlockExchange::finish()
{
    if (exchange_finished_)
        return;
    // The small messages that were held back for more blocks leave now; the
    // message counts below include them.
    for (int exchange_destination = 0; exchange_destination < exchange_size_;
         ++exchange_destination)
        start_send(exchange_destination);
    update_peak_buffer_values();
    // Every rank learns how many messages it gets from every other rank. The
    // counts travel without blocking, so a rank that is done early keeps
    // taking in the messages of the ranks that still work.
    std::vector<int> exchange_expected_message_counts(static_cast<std::size_t>(exchange_size_),
                                                      0);
    MPI_Request exchange_counts_request = MPI_REQUEST_NULL;
    MPI_Ialltoall(exchange_sent_message_counts_.data(), 1, MPI_INT,
                  exchange_expected_message_counts.data(), 1, MPI_INT, exchange_comm_,
                  &exchange_counts_request);
    bool exchange_counts_known = false;
    bool exchange_all_arrived = false;
    while (!exchange_all_arrived)
    {
        receive_available();
        if (!exchange_counts_known)
        {
            int exchange_counts_complete = 0;
            MPI_Test(&exchange_counts_request, &exchange_counts_complete, MPI_STATUS_IGNORE);
            exchange_counts_known = (exchange_counts_complete != 0);
        }
        if (exchange_counts_known && exchange_send_requests_.empty()
            && exchange_receive_requests_.empty())
        {
            exchange_all_arrived = true;
            for (std::size_t exchange_source = 0;
                 exchange_source < exchange_expected_message_counts.size(); ++exchange_source)
            {
                if (exchange_received_message_counts_[exchange_source]
                    != exchange_expected_message_counts[exchange_source])
                    exchange_all_arrived = false;
            }
        }
    }
    exchange_finished_ = true;
}

} // namespace libbse
