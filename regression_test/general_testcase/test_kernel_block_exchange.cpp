// KernelBlockExchange against transform_k_2dlocal: the same k-pair blocks, added
// once with the collective transform and once with the exchange without global
// rounds (several calls per rank, a different number of calls on every rank, one
// rank that has no blocks, small messages so that a call sends several messages).
// The two local matrices must be identical on every rank.
#include "bse/kernel_block_exchange.h"
#include "bse/molecular_lri_comm.h"
#include "interface/librpa_api.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

// Value (i, j) of the test block of the k pair (k1, k2).
libbse::Complex exchange_test_block_value(int exchange_k1, int exchange_k2, int exchange_row,
                                          int exchange_column)
{
    return libbse::Complex(100.0 * exchange_k1 + 10.0 * exchange_k2 + 2.0 * exchange_column
                               + exchange_row + 1.0,
                           0.01 * (exchange_k1 - exchange_k2 + exchange_row - exchange_column));
}

RI::Tensor<libbse::Complex> build_exchange_test_block(int exchange_k1, int exchange_k2,
                                                      int exchange_pair_dimension)
{
    RI::Tensor<libbse::Complex> exchange_test_block(
        {static_cast<std::size_t>(exchange_pair_dimension),
         static_cast<std::size_t>(exchange_pair_dimension)});
    for (int exchange_column = 0; exchange_column < exchange_pair_dimension; ++exchange_column)
    {
        for (int exchange_row = 0; exchange_row < exchange_pair_dimension; ++exchange_row)
        {
            (*exchange_test_block.data)[static_cast<std::size_t>(
                exchange_row + exchange_column * exchange_pair_dimension)] =
                exchange_test_block_value(exchange_k1, exchange_k2, exchange_row,
                                          exchange_column);
        }
    }
    return exchange_test_block;
}

// One comparison on a matrix of exchange_nk k points with pair blocks of
// exchange_pair_dimension and ScaLAPACK blocks of exchange_block_size.
void run_exchange_test_case(int exchange_nk, int exchange_pair_dimension,
                            int exchange_block_size, std::size_t exchange_message_value_limit,
                            std::size_t exchange_hold_value_limit)
{
    int exchange_rank = 0;
    int exchange_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &exchange_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &exchange_size);
    const int exchange_dimension = exchange_nk * exchange_pair_dimension;
    const double exchange_coefficient = 0.75;
    // factor = coefficient * (Hartree -> Rydberg) / nk
    const double exchange_factor = 2.0 * exchange_coefficient / exchange_nk;

    librpa_int::BlacsCtxtHandler exchange_blacs(MPI_COMM_WORLD);
    exchange_blacs.init();
    exchange_blacs.set_square_grid();
    librpa_int::ArrayDesc exchange_descriptor(exchange_blacs);
    if (exchange_descriptor.init(exchange_dimension, exchange_dimension, exchange_block_size,
                                 exchange_block_size, 0, 0)
        != 0)
        throw std::runtime_error("failed to initialize the exchange-test descriptor");

    // The k pairs of this rank: pair number (k1 * nk + k2) belongs to rank
    // (pair number) modulo (size - 1), so the last rank has no blocks when
    // there are at least two ranks.
    const int exchange_owner_count = exchange_size > 1 ? exchange_size - 1 : 1;
    std::vector<int> exchange_own_k1;
    std::vector<int> exchange_own_k2;
    for (int exchange_k1 = 0; exchange_k1 < exchange_nk; ++exchange_k1)
    {
        for (int exchange_k2 = 0; exchange_k2 < exchange_nk; ++exchange_k2)
        {
            if ((exchange_k1 * exchange_nk + exchange_k2) % exchange_owner_count
                == exchange_rank)
            {
                exchange_own_k1.push_back(exchange_k1);
                exchange_own_k2.push_back(exchange_k2);
            }
        }
    }

    const std::size_t exchange_local_values =
        static_cast<std::size_t>(exchange_descriptor.lld()) * exchange_descriptor.n_loc();

    // Reference: all blocks of this rank in one collective transform.
    std::vector<libbse::Complex> exchange_reference_matrix(exchange_local_values,
                                                           libbse::Complex(0.0, 0.0));
    {
        libbse::KMatrixMap exchange_reference_blocks;
        for (std::size_t exchange_pair = 0; exchange_pair < exchange_own_k1.size();
             ++exchange_pair)
        {
            exchange_reference_blocks[exchange_own_k1[exchange_pair]]
                                     [exchange_own_k2[exchange_pair]] =
                build_exchange_test_block(exchange_own_k1[exchange_pair],
                                          exchange_own_k2[exchange_pair],
                                          exchange_pair_dimension);
        }
        libbse::transform_k_2dlocal(exchange_reference_matrix, exchange_reference_blocks,
                                    exchange_descriptor, exchange_nk, exchange_pair_dimension,
                                    exchange_coefficient);
    }

    // Exchange without global rounds: batches of (3 + 2 * rank) pairs, so every
    // rank makes a different number of calls.
    std::vector<libbse::Complex> exchange_tested_matrix(exchange_local_values,
                                                        libbse::Complex(0.0, 0.0));
    std::size_t exchange_peak_bytes = 0;
    {
        libbse::KernelBlockExchange exchange_tested(
            exchange_tested_matrix, exchange_descriptor, exchange_nk, exchange_pair_dimension,
            exchange_coefficient, exchange_message_value_limit, exchange_hold_value_limit);
        const std::size_t exchange_batch_pairs = static_cast<std::size_t>(3 + 2 * exchange_rank);
        for (std::size_t exchange_batch_begin = 0; exchange_batch_begin < exchange_own_k1.size();
             exchange_batch_begin += exchange_batch_pairs)
        {
            const std::size_t exchange_batch_end = std::min(
                exchange_batch_begin + exchange_batch_pairs, exchange_own_k1.size());
            libbse::KMatrixMap exchange_batch_blocks;
            for (std::size_t exchange_pair = exchange_batch_begin;
                 exchange_pair < exchange_batch_end; ++exchange_pair)
            {
                exchange_batch_blocks[exchange_own_k1[exchange_pair]]
                                     [exchange_own_k2[exchange_pair]] =
                    build_exchange_test_block(exchange_own_k1[exchange_pair],
                                              exchange_own_k2[exchange_pair],
                                              exchange_pair_dimension);
            }
            exchange_tested.receive_available();
            exchange_tested.send_blocks(exchange_batch_blocks);
        }
        exchange_tested.finish();
        exchange_peak_bytes = exchange_tested.peak_buffer_bytes();
    }

    // Every local element: identical to the collective transform and equal to
    // factor * block value.
    for (int exchange_local_column = 0; exchange_local_column < exchange_descriptor.n_loc();
         ++exchange_local_column)
    {
        const int exchange_global_column = exchange_descriptor.indx_l2g_c(exchange_local_column);
        const int exchange_k2 = exchange_global_column / exchange_pair_dimension;
        const int exchange_column = exchange_global_column % exchange_pair_dimension;
        for (int exchange_local_row = 0; exchange_local_row < exchange_descriptor.m_loc();
             ++exchange_local_row)
        {
            const int exchange_global_row = exchange_descriptor.indx_l2g_r(exchange_local_row);
            const int exchange_k1 = exchange_global_row / exchange_pair_dimension;
            const int exchange_row = exchange_global_row % exchange_pair_dimension;
            const std::size_t exchange_local_index =
                static_cast<std::size_t>(exchange_local_column) * exchange_descriptor.lld()
                + static_cast<std::size_t>(exchange_local_row);
            const libbse::Complex exchange_tested_value =
                exchange_tested_matrix[exchange_local_index];
            if (exchange_tested_value != exchange_reference_matrix[exchange_local_index])
                throw std::runtime_error(
                    "KernelBlockExchange differs from transform_k_2dlocal");
            const libbse::Complex exchange_expected_value =
                exchange_test_block_value(exchange_k1, exchange_k2, exchange_row,
                                          exchange_column)
                * exchange_factor;
            if (std::abs(exchange_tested_value - exchange_expected_value) > 1.0e-13)
                throw std::runtime_error("KernelBlockExchange differs from the dense reference");
        }
    }
    // With more than one rank some parts must have travelled as messages.
    unsigned long long exchange_peak_bytes_local = exchange_peak_bytes;
    unsigned long long exchange_peak_bytes_total = 0;
    MPI_Allreduce(&exchange_peak_bytes_local, &exchange_peak_bytes_total, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (exchange_size > 1 && exchange_peak_bytes_total == 0)
        throw std::runtime_error("KernelBlockExchange sent no message between ranks");
}

} // namespace

int main(int argc, char **argv)
{
    int exchange_thread_support = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &exchange_thread_support);
    int exchange_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &exchange_rank);

    int exchange_failed = 0;
    bool exchange_librpa_initialized = false;
    try
    {
        LibRPA_API::initialize();
        exchange_librpa_initialized = true;
        // Pair blocks smaller than, larger than and not aligned with the
        // ScaLAPACK blocks. Hold limit 1: every call sends its messages (tiny
        // messages, several per call, or one per destination and call). Hold
        // limit 4096: small messages wait for later calls or for finish().
        const std::size_t exchange_large_message_values =
            static_cast<std::size_t>(4) * 1024 * 1024;
        run_exchange_test_case(13, 5, 3, 40, 1);
        run_exchange_test_case(9, 7, 16, 40, 4096);
        run_exchange_test_case(6, 16, 5, exchange_large_message_values, 1);
        run_exchange_test_case(6, 16, 5, exchange_large_message_values, 4096);
    }
    catch (const std::exception &exchange_error)
    {
        std::cerr << "rank " << exchange_rank << ": " << exchange_error.what() << '\n';
        exchange_failed = 1;
        // The other ranks may wait in finish() for this rank: stop the job.
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (exchange_librpa_initialized)
        LibRPA_API::finalize();
    int exchange_any_failed = 0;
    MPI_Allreduce(&exchange_failed, &exchange_any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return exchange_any_failed;
}
