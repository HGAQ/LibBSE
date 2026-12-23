// Adapted from LibRPA driver/reader/file_reader.cpp (commit 0d7f2c26, LGPL-3.0).
// Difference: SCF-grid KS eigenvectors and velocity are read only when a run uses them.
#include "calculation_reader.h"
#include "coulomb_text_reader.h"
#include "node_shared_coefficients.h"
#include "node_shared_coulomb.h"

#include <../driver/reader/read_data.h>
#include <../driver/reader/reader_coulomb.h>
#include <../driver/reader/reader_eigenvec.h>
#include <../driver/reader/reader_lri.h>
#include <../driver/reader/reader_structure.h>
#include <../src/api/instance_manager.h>

#include <omp.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{
namespace reader = librpa::reader;

void require_calculation_file(const fs::path &calculation_path)
{
    if (!fs::is_regular_file(calculation_path))
        throw std::runtime_error("required input file is missing: " + calculation_path.string());
}

void read_scf_meanfield(reader::ReaderContext &ctx, const fs::path &path)
{
    librpa_int::MeanField meanfield;
    reader::read_scf_occ_eigenvalues(path.string(), meanfield, false);

    ctx.state.n_spins = meanfield.get_n_spins();
    ctx.state.n_kpoints = meanfield.get_n_kpoints();
    ctx.state.n_ibz_kpoints = ctx.state.n_kpoints;
    ctx.state.n_states = meanfield.get_n_states();
    ctx.state.n_basis_wfc = meanfield.get_n_aos();
    ctx.state.n_basis_ao = meanfield.get_n_aos();
    ctx.state.n_spinor = meanfield.get_n_spinor();
    ctx.state.iks_eigvec_this.resize(static_cast<std::size_t>(ctx.state.n_kpoints));
    for (int ik = 0; ik != ctx.state.n_kpoints; ++ik)
    {
        ctx.state.iks_eigvec_this[static_cast<std::size_t>(ik)] = ik;
    }

    const std::size_t block_size = static_cast<std::size_t>(ctx.state.n_kpoints)
                                   * static_cast<std::size_t>(ctx.state.n_states);
    std::vector<double> eigenvalues(static_cast<std::size_t>(ctx.state.n_spins) * block_size);
    std::vector<double> occupations(eigenvalues.size());
    for (int is = 0; is != ctx.state.n_spins; ++is)
    {
        const auto &eigenvalues_spin
            = meanfield.get_eigenvals()[static_cast<std::size_t>(is)];
        const auto &occupations_spin
            = meanfield.get_weight()[static_cast<std::size_t>(is)];
        for (std::size_t index = 0; index != block_size; ++index)
        {
            eigenvalues[static_cast<std::size_t>(is) * block_size + index]
                = eigenvalues_spin.c[index];
            // The file reader normalizes weights, while Handler performs this
            // normalization when setting the dataset. Restore the file values.
            occupations[static_cast<std::size_t>(is) * block_size + index]
                = occupations_spin.c[index] * ctx.state.n_kpoints;
        }
    }

    ctx.h.set_scf_dimension(ctx.state.n_spins, ctx.state.n_kpoints,
                                ctx.state.n_states, ctx.state.n_basis_ao,
                                ctx.state.n_spinor);
    ctx.h.set_wg_ekb_efermi(ctx.state.n_spins, ctx.state.n_kpoints,
                               ctx.state.n_states, occupations.data(),
                               eigenvalues.data(), meanfield.get_efermi());
}

// One Coulomb block V_IJ(q) in the fixed order shared by all ranks.
struct CoulombBlockSlot
{
    librpa_int::atom_t coulomb_iat = 0;
    librpa_int::atom_t coulomb_jat = 0;
    std::size_t coulomb_iq = 0;
    std::size_t coulomb_rows = 0;
    std::size_t coulomb_columns = 0;
};

// The block of one slot in a LibRPA Coulomb map, or nullptr if it is absent.
const librpa_int::ComplexMatrix *find_coulomb_slot_block(
    const librpa_int::atpair_k_cplx_mat_t &coulomb_blocks, const librpa_int::Dataset &dataset,
    const CoulombBlockSlot &coulomb_slot)
{
    const auto coulomb_i_entry = coulomb_blocks.find(coulomb_slot.coulomb_iat);
    if (coulomb_i_entry == coulomb_blocks.end()) return nullptr;
    const auto coulomb_j_entry = coulomb_i_entry->second.find(coulomb_slot.coulomb_jat);
    if (coulomb_j_entry == coulomb_i_entry->second.end()) return nullptr;
    const auto coulomb_q_entry =
        coulomb_j_entry->second.find(dataset.pbc.klist[coulomb_slot.coulomb_iq]);
    if (coulomb_q_entry == coulomb_j_entry->second.end()) return nullptr;
    return coulomb_q_entry->second.get();
}

// File names that LibRPA's legacy Coulomb reader accepts: "<prefix>...txt".
bool is_coulomb_text_file_name(const std::string &coulomb_file_name,
                               const std::string &coulomb_prefix)
{
    const std::string coulomb_suffix = ".txt";
    return coulomb_file_name.compare(0, coulomb_prefix.size(), coulomb_prefix) == 0
           && coulomb_file_name.size() >= coulomb_suffix.size()
           && coulomb_file_name.compare(coulomb_file_name.size() - coulomb_suffix.size(),
                                        coulomb_suffix.size(), coulomb_suffix) == 0;
}

// Parse the legacy Coulomb text files of one node in byte ranges: the bytes of
// all files, as one sequence, are cut into one piece per (MPI rank of the
// node, OpenMP thread), and every block is parsed by the piece that holds the
// start of its header (coulomb_text_reader.h). Each rank ends with the same
// kind of partial blocks in coulomb_blocks as after LibRPA's read_Vq_row on a
// part of the files. Collective over the communicator of the dataset.
//
// Returns false, with coulomb_blocks empty on every rank, when the files are
// binary, when a rank meets text that is not laid out as expected, or when
// the parsed blocks do not cover every byte of the files; the caller then
// reads the files with LibRPA's reader.
bool read_coulomb_text_distributed(const librpa_int::Dataset &dataset,
                                   const std::vector<fs::path> &coulomb_files,
                                   const std::string &coulomb_prefix,
                                   const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
                                   MPI_Comm coulomb_reader_comm, int coulomb_node_rank,
                                   int coulomb_node_size,
                                   librpa_int::atpair_k_cplx_mat_t &coulomb_blocks)
{
    const MPI_Comm coulomb_comm = dataset.comm_h.comm;
    const int coulomb_rank = dataset.comm_h.myid;
    const int coulomb_rank_count = dataset.comm_h.nprocs;

    int coulomb_parse_failed = 0;
    std::string coulomb_failure_message;
    unsigned long long coulomb_total_bytes = 0;
    unsigned long long coulomb_covered_bytes = 0;
    try
    {
        std::vector<fs::path> coulomb_text_files;
        std::vector<std::uintmax_t> coulomb_text_file_bytes;
        for (const fs::path &coulomb_file : coulomb_files)
        {
            if (!is_coulomb_text_file_name(coulomb_file.filename().string(), coulomb_prefix))
                continue;
            coulomb_text_files.push_back(coulomb_file);
            coulomb_text_file_bytes.push_back(fs::file_size(coulomb_file));
            coulomb_total_bytes += coulomb_text_file_bytes.back();
        }
        if (coulomb_text_files.empty())
            throw std::runtime_error("no file name ends in .txt");
        if (reader::check_coulomb_file_binary(coulomb_text_files.front().string()))
            throw std::runtime_error("the files are binary");
        const std::vector<CoulombTextRange> coulomb_text_ranges = split_coulomb_text_ranges(
            coulomb_text_files, coulomb_text_file_bytes,
            static_cast<std::size_t>(coulomb_node_rank),
            static_cast<std::size_t>(coulomb_node_size),
            static_cast<std::size_t>(std::max(1, omp_get_max_threads())));
        coulomb_covered_bytes = read_coulomb_text_ranges(
            coulomb_text_ranges, dataset.basis_aux, dataset.pbc.klist, coulomb_atom_pairs,
            coulomb_blocks);
    }
    catch (const std::exception &coulomb_text_exception)
    {
        coulomb_parse_failed = 1;
        coulomb_failure_message = coulomb_text_exception.what();
    }

    // Lowest rank whose parse failed (the number of ranks if none failed).
    int coulomb_failed_rank = coulomb_parse_failed ? coulomb_rank : coulomb_rank_count;
    MPI_Allreduce(MPI_IN_PLACE, &coulomb_failed_rank, 1, MPI_INT, MPI_MIN, coulomb_comm);
    // Every byte of every file must belong to exactly one parsed block:
    //   sum over the ranks of the node of the covered bytes = size of the files.
    unsigned long long coulomb_node_covered_bytes = 0;
    MPI_Allreduce(&coulomb_covered_bytes, &coulomb_node_covered_bytes, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, coulomb_reader_comm);
    if (coulomb_failed_rank == coulomb_rank_count)
    {
        if (coulomb_node_covered_bytes != coulomb_total_bytes)
        {
            coulomb_parse_failed = 1;
            coulomb_failure_message = "the parsed blocks do not cover the files";
        }
        coulomb_failed_rank = coulomb_parse_failed ? coulomb_rank : coulomb_rank_count;
        MPI_Allreduce(MPI_IN_PLACE, &coulomb_failed_rank, 1, MPI_INT, MPI_MIN, coulomb_comm);
    }
    if (coulomb_failed_rank == coulomb_rank_count) return true;

    coulomb_blocks.clear();
    if (coulomb_failed_rank == coulomb_rank)
    {
        std::printf("Coulomb files %s: not read in byte ranges (%s); using LibRPA's reader\n",
                    coulomb_prefix.c_str(), coulomb_failure_message.c_str());
        std::fflush(stdout);
    }
    return false;
}

// Read V(q) so that every Coulomb file is parsed once per compute node
// instead of once per MPI rank, and keep the result once per node:
//   1. text files of the legacy format are cut into byte ranges, one per
//      (rank of the node, thread), and parsed by LibBSE
//      (read_coulomb_text_distributed);
//   2. other files, and text that step 1 rejects, are parsed by LibRPA's
//      read_Vq_row: the files with the prefix are dealt out to the ranks of
//      a node, file i to node rank i mod (ranks of the node), and each rank
//      parses its files through a private directory of symbolic links (that
//      parser takes a directory, not a file list);
//   3. a block V_IJ(q) read from a part of the files is zero where the other
//      parts hold its elements, so every rank copies its nonzero elements
//      into a node-shared array that starts as zero: the array then holds
//      the complete blocks;
//   4. the keep rule max|Re V_IJ(q)| >= threshold of LibRPA is applied to
//      the complete blocks.
// With coulomb_store_target the blocks stay in that node-shared store and
// the LibRPA map of the dataset stays empty. Without it every rank gets its
// own copy in the map, as after a full read.
void read_coulomb_distributed(reader::ReaderContext &ctx, librpa_int::Dataset &dataset,
                              const std::string &input_dir,
                              const std::string &coulomb_prefix,
                              double coulomb_threshold,
                              const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
                              bool coulomb_is_cut, const std::string &coulomb_view_dir,
                              NodeSharedCoulomb *coulomb_store_target)
{
    const MPI_Comm coulomb_comm = dataset.comm_h.comm;
    const int coulomb_rank = dataset.comm_h.myid;
    librpa_int::atpair_k_cplx_mat_t &coulomb_blocks =
        coulomb_is_cut ? dataset.vq_cut : dataset.vq;

    // The ranks of one node share the files of that node's copy of V(q).
    MPI_Comm coulomb_reader_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(coulomb_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &coulomb_reader_comm);
    int coulomb_node_rank = 0;
    int coulomb_node_size = 1;
    MPI_Comm_rank(coulomb_reader_comm, &coulomb_node_rank);
    MPI_Comm_size(coulomb_reader_comm, &coulomb_node_size);

    // Files in name order. Every name that starts with the prefix is listed;
    // step 1 takes the names LibRPA's legacy reader accepts, and in step 2
    // LibRPA's own file filter selects among the links.
    std::vector<fs::path> coulomb_files;
    for (const fs::directory_entry &coulomb_entry : fs::directory_iterator(input_dir))
    {
        const std::string coulomb_file_name = coulomb_entry.path().filename().string();
        if (coulomb_file_name.compare(0, coulomb_prefix.size(), coulomb_prefix) == 0
            && fs::is_regular_file(coulomb_entry.path()))
            coulomb_files.push_back(coulomb_entry.path());
    }
    std::sort(coulomb_files.begin(), coulomb_files.end());
    long long coulomb_file_count_range[2] = {
        static_cast<long long>(coulomb_files.size()),
        -static_cast<long long>(coulomb_files.size())};
    MPI_Allreduce(MPI_IN_PLACE, coulomb_file_count_range, 2, MPI_LONG_LONG, MPI_MAX,
                  coulomb_comm);
    if (coulomb_file_count_range[0] != -coulomb_file_count_range[1])
        throw std::runtime_error("the MPI ranks see different Coulomb files");
    const int coulomb_reader_version =
        reader::detect_coulomb_reader_version(input_dir, coulomb_prefix);

    // 1. Legacy text files: byte ranges parsed by all ranks and threads.
    const double coulomb_parse_start = MPI_Wtime();
    bool coulomb_text_ranges_parsed = false;
    if (coulomb_reader_version == 0)
        coulomb_text_ranges_parsed = read_coulomb_text_distributed(
            dataset, coulomb_files, coulomb_prefix, coulomb_atom_pairs, coulomb_reader_comm,
            coulomb_node_rank, coulomb_node_size, coulomb_blocks);

    // 2. Otherwise parse this rank's files through its link directory.
    if (!coulomb_text_ranges_parsed)
    {
        const fs::path coulomb_rank_view =
            fs::path(coulomb_view_dir) / ("rank_" + std::to_string(coulomb_rank));
        fs::remove_all(coulomb_rank_view);
        fs::create_directories(coulomb_rank_view);
        std::size_t coulomb_local_file_count = 0;
        for (std::size_t coulomb_file = 0; coulomb_file < coulomb_files.size(); ++coulomb_file)
        {
            if (static_cast<int>(coulomb_file % static_cast<std::size_t>(coulomb_node_size))
                != coulomb_node_rank)
                continue;
            fs::create_symlink(fs::absolute(coulomb_files[coulomb_file]),
                               coulomb_rank_view / coulomb_files[coulomb_file].filename());
            ++coulomb_local_file_count;
        }
        if (coulomb_local_file_count > 0)
        {
            // Threshold 0 keeps every partial block.
            reader::read_Vq_row(ctx, coulomb_rank_view.string() + "/", coulomb_prefix, 0.0,
                                coulomb_atom_pairs, coulomb_is_cut, coulomb_reader_version,
                                false);
        }
        fs::remove_all(coulomb_rank_view);
    }
    const double coulomb_parse_seconds = MPI_Wtime() - coulomb_parse_start;

    // 3. Blocks that some rank of the node has read, in the slot order.
    const double coulomb_store_start = MPI_Wtime();
    std::vector<CoulombBlockSlot> coulomb_slots;
    for (const librpa_int::atpair_t &coulomb_atom_pair : coulomb_atom_pairs)
    {
        for (std::size_t coulomb_iq = 0; coulomb_iq < dataset.pbc.klist.size(); ++coulomb_iq)
        {
            CoulombBlockSlot coulomb_slot;
            coulomb_slot.coulomb_iat = coulomb_atom_pair.first;
            coulomb_slot.coulomb_jat = coulomb_atom_pair.second;
            coulomb_slot.coulomb_iq = coulomb_iq;
            coulomb_slot.coulomb_rows = dataset.basis_aux[coulomb_atom_pair.first];
            coulomb_slot.coulomb_columns = dataset.basis_aux[coulomb_atom_pair.second];
            coulomb_slots.push_back(coulomb_slot);
        }
    }
    if (coulomb_slots.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("the number of Coulomb blocks exceeds the MPI count range");
    const int coulomb_slot_count = static_cast<int>(coulomb_slots.size());
    // Per slot: 1 if this rank read a part of the block, and the number of
    // nonzero elements of that part.
    std::vector<int> coulomb_slot_present(coulomb_slots.size(), 0);
    std::vector<long long> coulomb_slot_part_nonzeros(coulomb_slots.size(), 0);
    for (std::size_t coulomb_slot_index = 0; coulomb_slot_index < coulomb_slots.size();
         ++coulomb_slot_index)
    {
        const CoulombBlockSlot &coulomb_slot = coulomb_slots[coulomb_slot_index];
        const librpa_int::ComplexMatrix *coulomb_partial_block =
            find_coulomb_slot_block(coulomb_blocks, dataset, coulomb_slot);
        if (coulomb_partial_block == nullptr) continue;
        if (static_cast<std::size_t>(coulomb_partial_block->nr) != coulomb_slot.coulomb_rows
            || static_cast<std::size_t>(coulomb_partial_block->nc) != coulomb_slot.coulomb_columns)
            throw std::runtime_error("Coulomb block size differs from the auxiliary basis");
        const std::size_t coulomb_slot_values =
            coulomb_slot.coulomb_rows * coulomb_slot.coulomb_columns;
        long long coulomb_nonzero_count = 0;
        for (std::size_t coulomb_value = 0; coulomb_value < coulomb_slot_values; ++coulomb_value)
        {
            const std::complex<double> coulomb_element = coulomb_partial_block->c[coulomb_value];
            if (coulomb_element.real() != 0.0 || coulomb_element.imag() != 0.0)
                ++coulomb_nonzero_count;
        }
        coulomb_slot_present[coulomb_slot_index] = 1;
        coulomb_slot_part_nonzeros[coulomb_slot_index] = coulomb_nonzero_count;
    }
    MPI_Allreduce(MPI_IN_PLACE, coulomb_slot_present.data(), coulomb_slot_count, MPI_INT,
                  MPI_MAX, coulomb_reader_comm);
    MPI_Allreduce(MPI_IN_PLACE, coulomb_slot_part_nonzeros.data(), coulomb_slot_count,
                  MPI_LONG_LONG, MPI_SUM, coulomb_reader_comm);

    // The node-shared store holds the present blocks, in the slot order.
    std::vector<CoulombBlockView> coulomb_store_layout;
    std::vector<std::size_t> coulomb_store_slots;
    for (std::size_t coulomb_slot_index = 0; coulomb_slot_index < coulomb_slots.size();
         ++coulomb_slot_index)
    {
        if (coulomb_slot_present[coulomb_slot_index] == 0) continue;
        const CoulombBlockSlot &coulomb_slot = coulomb_slots[coulomb_slot_index];
        CoulombBlockView coulomb_block_view;
        coulomb_block_view.coulomb_iat = static_cast<int>(coulomb_slot.coulomb_iat);
        coulomb_block_view.coulomb_jat = static_cast<int>(coulomb_slot.coulomb_jat);
        coulomb_block_view.coulomb_q = dataset.pbc.klist[coulomb_slot.coulomb_iq];
        coulomb_block_view.coulomb_rows = coulomb_slot.coulomb_rows;
        coulomb_block_view.coulomb_columns = coulomb_slot.coulomb_columns;
        coulomb_store_layout.push_back(coulomb_block_view);
        coulomb_store_slots.push_back(coulomb_slot_index);
    }
    NodeSharedCoulomb coulomb_local_store;
    NodeSharedCoulomb &coulomb_store =
        coulomb_store_target != nullptr ? *coulomb_store_target : coulomb_local_store;
    coulomb_store.allocate(coulomb_comm, coulomb_store_layout,
                           "node_shared_" + coulomb_prefix);
    coulomb_store.zero_local_share();
    coulomb_store.wait_for_node();

    // Each element of a block comes from exactly one file, so the ranks of
    // the node write disjoint elements: V_IJ(q) = sum of the partial blocks.
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < coulomb_store_slots.size();
         ++coulomb_block_index)
    {
        const CoulombBlockSlot &coulomb_slot =
            coulomb_slots[coulomb_store_slots[coulomb_block_index]];
        const librpa_int::ComplexMatrix *coulomb_partial_block =
            find_coulomb_slot_block(coulomb_blocks, dataset, coulomb_slot);
        if (coulomb_partial_block == nullptr) continue;
        const std::size_t coulomb_slot_values =
            coulomb_slot.coulomb_rows * coulomb_slot.coulomb_columns;
        std::complex<double> *coulomb_store_values =
            coulomb_store.block_values(coulomb_block_index);
        for (std::size_t coulomb_value = 0; coulomb_value < coulomb_slot_values; ++coulomb_value)
        {
            const std::complex<double> coulomb_element = coulomb_partial_block->c[coulomb_value];
            if (coulomb_element.real() != 0.0 || coulomb_element.imag() != 0.0)
                coulomb_store_values[coulomb_value] = coulomb_element;
        }
    }
    // The partial blocks of this rank are no longer needed.
    coulomb_blocks.clear();
    coulomb_store.wait_for_node();

    // 4. Check and keep rule on the complete blocks; block b is examined by
    // node rank b mod (ranks of the node).
    std::vector<long long> coulomb_block_nonzeros(coulomb_store_slots.size(), 0);
    std::vector<double> coulomb_block_real_absmax(coulomb_store_slots.size(), 0.0);
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < coulomb_store_slots.size();
         ++coulomb_block_index)
    {
        if (static_cast<int>(coulomb_block_index % static_cast<std::size_t>(coulomb_node_size))
            != coulomb_node_rank)
            continue;
        const CoulombBlockView &coulomb_block_view = coulomb_store.block_layout(coulomb_block_index);
        const std::size_t coulomb_block_values =
            coulomb_block_view.coulomb_rows * coulomb_block_view.coulomb_columns;
        long long coulomb_nonzero_count = 0;
        double coulomb_real_absmax = 0.0;
        for (std::size_t coulomb_value = 0; coulomb_value < coulomb_block_values; ++coulomb_value)
        {
            const std::complex<double> coulomb_element =
                coulomb_block_view.coulomb_values[coulomb_value];
            if (coulomb_element.real() != 0.0 || coulomb_element.imag() != 0.0)
                ++coulomb_nonzero_count;
            coulomb_real_absmax = std::max(coulomb_real_absmax, std::abs(coulomb_element.real()));
        }
        coulomb_block_nonzeros[coulomb_block_index] = coulomb_nonzero_count;
        coulomb_block_real_absmax[coulomb_block_index] = coulomb_real_absmax;
    }
    if (!coulomb_store_slots.empty())
    {
        MPI_Allreduce(MPI_IN_PLACE, coulomb_block_nonzeros.data(),
                      static_cast<int>(coulomb_store_slots.size()), MPI_LONG_LONG, MPI_SUM,
                      coulomb_reader_comm);
        MPI_Allreduce(MPI_IN_PLACE, coulomb_block_real_absmax.data(),
                      static_cast<int>(coulomb_store_slots.size()), MPI_DOUBLE, MPI_MAX,
                      coulomb_reader_comm);
    }
    for (std::size_t coulomb_block_index = 0; coulomb_block_index < coulomb_store_slots.size();
         ++coulomb_block_index)
    {
        // Disjoint parts: the number of nonzero elements of the complete
        // block equals the sum of the numbers of its parts.
        if (coulomb_block_nonzeros[coulomb_block_index]
            != coulomb_slot_part_nonzeros[coulomb_store_slots[coulomb_block_index]])
            throw std::runtime_error(
                "Coulomb files with prefix " + coulomb_prefix
                + " hold the same matrix element more than once; they cannot be "
                  "read one file per MPI rank");
        // LibRPA keeps a block if max|Re V_IJ(q)| >= threshold.
        if (coulomb_block_real_absmax[coulomb_block_index] < coulomb_threshold)
            coulomb_store.drop_block(coulomb_block_index);
    }

    if (coulomb_store_target == nullptr)
    {
        // Every rank gets its own copy, as after a full read.
        coulomb_store.copy_to_blocks(coulomb_blocks);
        coulomb_store.release();
    }
    const double coulomb_store_seconds = MPI_Wtime() - coulomb_store_start;
    MPI_Comm_free(&coulomb_reader_comm);

    double coulomb_parse_seconds_max = 0.0;
    MPI_Reduce(&coulomb_parse_seconds, &coulomb_parse_seconds_max, 1, MPI_DOUBLE, MPI_MAX, 0,
               coulomb_comm);
    if (coulomb_rank == 0)
    {
        // The link directory is empty again once every rank removed its own.
        std::error_code coulomb_remove_error;
        fs::remove(fs::path(coulomb_view_dir), coulomb_remove_error);
        if (coulomb_text_ranges_parsed)
            std::printf("Coulomb files %s: %zu files, text cut into byte ranges for %d MPI "
                        "ranks x %d threads of a node; parse %.2f s (slowest rank), "
                        "node-shared blocks %.2f s%s\n",
                        coulomb_prefix.c_str(), coulomb_files.size(), coulomb_node_size,
                        std::max(1, omp_get_max_threads()), coulomb_parse_seconds_max,
                        coulomb_store_seconds,
                        coulomb_store_target != nullptr ? ", kept once per node" : "");
        else
            std::printf("Coulomb files %s: %zu files, each parsed by one of %d MPI ranks of a "
                        "node; parse %.2f s (slowest rank), node-shared blocks %.2f s%s\n",
                        coulomb_prefix.c_str(), coulomb_files.size(), coulomb_node_size,
                        coulomb_parse_seconds_max, coulomb_store_seconds,
                        coulomb_store_target != nullptr ? ", kept once per node" : "");
        std::fflush(stdout);
    }
}

// File names that LibRPA's coefficient reader takes for the full RI
// coefficients: "<prefix>...", without the files of the shrink family when
// its prefix starts with the full prefix (discover_Cs_files_for_keyword).
bool is_coefficient_file_name(const std::string &coefficient_file_name,
                              const std::string &coefficient_prefix,
                              const std::string &coefficient_shrink_prefix)
{
    if (coefficient_file_name.compare(0, coefficient_prefix.size(), coefficient_prefix) != 0)
        return false;
    const bool coefficient_shrink_extends_prefix =
        !coefficient_shrink_prefix.empty()
        && coefficient_shrink_prefix.compare(0, coefficient_prefix.size(), coefficient_prefix) == 0;
    if (coefficient_shrink_extends_prefix
        && coefficient_file_name.compare(0, coefficient_shrink_prefix.size(),
                                         coefficient_shrink_prefix) == 0)
        return false;
    return true;
}

// Orders file indices by decreasing file size; equal sizes by increasing index.
struct CoefficientFileSizeOrder
{
    const std::vector<std::uintmax_t> *coefficient_file_bytes;

    bool operator()(std::size_t coefficient_left_file, std::size_t coefficient_right_file) const
    {
        const std::uintmax_t coefficient_left_bytes =
            (*coefficient_file_bytes)[coefficient_left_file];
        const std::uintmax_t coefficient_right_bytes =
            (*coefficient_file_bytes)[coefficient_right_file];
        if (coefficient_left_bytes != coefficient_right_bytes)
            return coefficient_left_bytes > coefficient_right_bytes;
        return coefficient_left_file < coefficient_right_file;
    }
};

// The node rank that reads each file: the files go, largest first, to the
// rank with the fewest bytes so far (the lowest such rank).
std::vector<int> deal_coefficient_files(const std::vector<std::uintmax_t> &coefficient_file_bytes,
                                        int coefficient_node_size)
{
    std::vector<std::size_t> coefficient_files_by_size(coefficient_file_bytes.size());
    for (std::size_t coefficient_file = 0; coefficient_file < coefficient_file_bytes.size();
         ++coefficient_file)
        coefficient_files_by_size[coefficient_file] = coefficient_file;
    CoefficientFileSizeOrder coefficient_size_order;
    coefficient_size_order.coefficient_file_bytes = &coefficient_file_bytes;
    std::sort(coefficient_files_by_size.begin(), coefficient_files_by_size.end(),
              coefficient_size_order);

    std::vector<std::uintmax_t> coefficient_rank_bytes(
        static_cast<std::size_t>(coefficient_node_size), 0);
    std::vector<int> coefficient_file_ranks(coefficient_file_bytes.size(), 0);
    for (const std::size_t coefficient_file : coefficient_files_by_size)
    {
        int coefficient_lightest_rank = 0;
        for (int coefficient_node_rank = 1; coefficient_node_rank < coefficient_node_size;
             ++coefficient_node_rank)
        {
            if (coefficient_rank_bytes[static_cast<std::size_t>(coefficient_node_rank)]
                < coefficient_rank_bytes[static_cast<std::size_t>(coefficient_lightest_rank)])
                coefficient_lightest_rank = coefficient_node_rank;
        }
        coefficient_file_ranks[coefficient_file] = coefficient_lightest_rank;
        coefficient_rank_bytes[static_cast<std::size_t>(coefficient_lightest_rank)] +=
            coefficient_file_bytes[coefficient_file];
    }
    return coefficient_file_ranks;
}

// Read the real RI tensors so that every tensor is read once per compute
// node instead of once per MPI rank, and keep them in a node-shared store
// (Dataset::cs_data stays empty). Collective over the communicator of the
// dataset. The parsers are LibRPA's:
//   - binary v1 files: read_Cs_evenly_distribute with the rank and the size
//     of the node, which gives every kept tensor to one rank of the node;
//   - other files: the files are dealt out to the ranks of a node
//     (deal_coefficient_files) and each rank reads its files with read_Cs
//     through a private directory of symbolic links.
// If two ranks of a node then hold a tensor with the same (I, J, R) (stored
// in two files, where a full read keeps the later one), or if the files
// cannot be dealt out, node rank 0 reads all files with read_Cs instead.
void read_coefficients_node_shared(reader::ReaderContext &ctx, librpa_int::Dataset &dataset,
                                   const std::string &input_dir,
                                   const librpa::FileReaderOptions &opts,
                                   const std::vector<librpa_int::atpair_t> &coefficient_atom_pairs,
                                   const std::string &coefficient_view_dir,
                                   NodeSharedCoefficients &coefficient_store)
{
    const MPI_Comm coefficient_comm = dataset.comm_h.comm;
    const int coefficient_rank = dataset.comm_h.myid;
    const std::string &coefficient_prefix = opts.prefix_lri_coeff;
    const std::string coefficient_memory_name = "node_shared_" + coefficient_prefix;

    MPI_Comm coefficient_node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(coefficient_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &coefficient_node_comm);
    int coefficient_node_rank = 0;
    int coefficient_node_size = 1;
    MPI_Comm_rank(coefficient_node_comm, &coefficient_node_rank);
    MPI_Comm_size(coefficient_node_comm, &coefficient_node_size);
    MPI_Comm_free(&coefficient_node_comm);

    // Files in name order, with their sizes.
    std::vector<fs::path> coefficient_files;
    for (const fs::directory_entry &coefficient_entry : fs::directory_iterator(input_dir))
    {
        const std::string coefficient_file_name = coefficient_entry.path().filename().string();
        if (is_coefficient_file_name(coefficient_file_name, coefficient_prefix,
                                     opts.prefix_lri_coeff_shrink)
            && fs::is_regular_file(coefficient_entry.path()))
            coefficient_files.push_back(coefficient_entry.path());
    }
    std::sort(coefficient_files.begin(), coefficient_files.end());
    std::vector<std::uintmax_t> coefficient_file_bytes(coefficient_files.size(), 0);
    long long coefficient_byte_total = 0;
    bool coefficient_file_is_empty = false;
    for (std::size_t coefficient_file = 0; coefficient_file < coefficient_files.size();
         ++coefficient_file)
    {
        coefficient_file_bytes[coefficient_file] = fs::file_size(coefficient_files[coefficient_file]);
        coefficient_byte_total += static_cast<long long>(coefficient_file_bytes[coefficient_file]);
        if (coefficient_file_bytes[coefficient_file] == 0) coefficient_file_is_empty = true;
    }
    // Every rank must deal out the same files: compare counts and bytes.
    long long coefficient_file_ranges[4] = {
        static_cast<long long>(coefficient_files.size()),
        -static_cast<long long>(coefficient_files.size()), coefficient_byte_total,
        -coefficient_byte_total};
    MPI_Allreduce(MPI_IN_PLACE, coefficient_file_ranges, 4, MPI_LONG_LONG, MPI_MAX,
                  coefficient_comm);
    if (coefficient_file_ranges[0] != -coefficient_file_ranges[1]
        || coefficient_file_ranges[2] != -coefficient_file_ranges[3])
        throw std::runtime_error("the MPI ranks see different RI coefficient files");
    const int coefficient_reader_version =
        reader::detect_Cs_reader_version(ctx, input_dir, coefficient_prefix);

    const double coefficient_read_start = MPI_Wtime();
    bool coefficient_tensors_taken = false;
    // True once the tensors have been read by several ranks of a node.
    bool coefficient_read_was_shared = false;
    const char *coefficient_route = "all files read by rank 0 of a node";
    double coefficient_store_seconds = 0.0;
    if (coefficient_reader_version == 1)
    {
        // Kept tensors are shared out by their bytes among the node's ranks.
        reader::read_Cs_evenly_distribute(ctx, input_dir, opts.cs_threshold,
                                          coefficient_node_rank, coefficient_node_size,
                                          coefficient_prefix, coefficient_reader_version);
        coefficient_route = "binary tensors shared out among the MPI ranks of a node";
        coefficient_read_was_shared = true;
        const double coefficient_store_start = MPI_Wtime();
        coefficient_tensors_taken = coefficient_store.take_tensors(
            coefficient_comm, dataset.cs_data, coefficient_memory_name);
        coefficient_store_seconds += MPI_Wtime() - coefficient_store_start;
    }
    else if (!coefficient_view_dir.empty() && !coefficient_file_is_empty)
    {
        const std::vector<int> coefficient_file_ranks =
            deal_coefficient_files(coefficient_file_bytes, coefficient_node_size);
        const fs::path coefficient_rank_view =
            fs::path(coefficient_view_dir)
            / ("coefficients_rank_" + std::to_string(coefficient_rank));
        fs::remove_all(coefficient_rank_view);
        fs::create_directories(coefficient_rank_view);
        std::size_t coefficient_local_file_count = 0;
        for (std::size_t coefficient_file = 0; coefficient_file < coefficient_files.size();
             ++coefficient_file)
        {
            if (coefficient_file_ranks[coefficient_file] != coefficient_node_rank) continue;
            fs::create_symlink(fs::absolute(coefficient_files[coefficient_file]),
                               coefficient_rank_view
                                   / coefficient_files[coefficient_file].filename());
            ++coefficient_local_file_count;
        }
        if (coefficient_local_file_count > 0)
            reader::read_Cs(ctx, coefficient_rank_view.string() + "/", opts.cs_threshold,
                            coefficient_atom_pairs, coefficient_prefix,
                            coefficient_reader_version);
        fs::remove_all(coefficient_rank_view);
        coefficient_route = "each read by one MPI rank of a node";
        coefficient_read_was_shared = true;
        const double coefficient_store_start = MPI_Wtime();
        coefficient_tensors_taken = coefficient_store.take_tensors(
            coefficient_comm, dataset.cs_data, coefficient_memory_name);
        coefficient_store_seconds += MPI_Wtime() - coefficient_store_start;
    }
    if (!coefficient_tensors_taken)
    {
        // As a full read on one rank of every node; the other ranks hold nothing.
        if (coefficient_read_was_shared && coefficient_rank == 0)
        {
            std::printf("RI coefficient files %s: a tensor is stored more than once; reading "
                        "all files on one MPI rank of each node\n",
                        coefficient_prefix.c_str());
            std::fflush(stdout);
        }
        dataset.cs_data.clear();
        if (coefficient_node_rank == 0)
            reader::read_Cs(ctx, input_dir, opts.cs_threshold, coefficient_atom_pairs,
                            coefficient_prefix, coefficient_reader_version);
        coefficient_route = "all files read by rank 0 of a node";
        const double coefficient_store_start = MPI_Wtime();
        coefficient_tensors_taken = coefficient_store.take_tensors(
            coefficient_comm, dataset.cs_data, coefficient_memory_name);
        coefficient_store_seconds += MPI_Wtime() - coefficient_store_start;
        if (!coefficient_tensors_taken)
            throw std::runtime_error("the RI coefficients could not be stored once per node");
    }
    const double coefficient_read_seconds =
        MPI_Wtime() - coefficient_read_start - coefficient_store_seconds;

    double coefficient_read_seconds_max = 0.0;
    MPI_Reduce(&coefficient_read_seconds, &coefficient_read_seconds_max, 1, MPI_DOUBLE, MPI_MAX,
               0, coefficient_comm);
    if (coefficient_rank == 0)
    {
        // The link directory is empty again once every rank removed its own.
        if (!coefficient_view_dir.empty())
        {
            std::error_code coefficient_remove_error;
            fs::remove(fs::path(coefficient_view_dir), coefficient_remove_error);
        }
        std::printf("RI coefficient files %s: %zu files, %s (%d ranks); read %.2f s (slowest "
                    "rank), node-shared tensors %.2f s; %zu tensors kept once per node\n",
                    coefficient_prefix.c_str(), coefficient_files.size(), coefficient_route,
                    coefficient_node_size, coefficient_read_seconds_max,
                    coefficient_store_seconds, coefficient_store.tensor_count());
        std::fflush(stdout);
    }
}

// First item of part band_reader_part when band_reader_item_count items are
// cut into band_reader_part_count contiguous ranges:
//   begin(part) = item_count * part / part_count
long long band_reader_range_begin(long long band_reader_item_count, int band_reader_part_count,
                                  int band_reader_part)
{
    return band_reader_item_count * static_cast<long long>(band_reader_part)
           / static_cast<long long>(band_reader_part_count);
}

// File of one band k point; LibRPA numbers them from 1 with five digits.
std::string band_reader_file_path(const std::string &input_dir, const char *band_reader_prefix,
                                  long long band_reader_ik)
{
    char band_reader_number[32];
    std::snprintf(band_reader_number, sizeof(band_reader_number), "%05lld", band_reader_ik + 1);
    return input_dir + band_reader_prefix + band_reader_number + ".txt";
}

// Occupations and eigenvalues of one band k point (text file). Same fields as
// LibRPA reader::read_band_eigenvalues: five per state, the third is the
// occupation and the fourth the eigenvalue. Output order: [spin][state].
void read_band_energy_file(const std::string &band_energy_path, int band_spin_count,
                           int band_state_count, double *band_occupations,
                           double *band_eigenvalues)
{
    std::ifstream band_energy_stream(band_energy_path);
    if (!band_energy_stream.good())
        throw std::runtime_error("cannot open band eigenvalue file " + band_energy_path);
    std::string band_field_spin_label;
    std::string band_field_state_label;
    std::string band_field_occupation;
    std::string band_field_eigenvalue;
    std::string band_field_eigenvalue_ev;
    for (int band_spin = 0; band_spin < band_spin_count; ++band_spin)
    {
        for (int band_state = 0; band_state < band_state_count; ++band_state)
        {
            band_energy_stream >> band_field_spin_label >> band_field_state_label
                >> band_field_occupation >> band_field_eigenvalue >> band_field_eigenvalue_ev;
            if (!band_energy_stream)
                throw std::runtime_error("too few states in band eigenvalue file "
                                         + band_energy_path);
            const std::size_t band_energy_index =
                static_cast<std::size_t>(band_spin) * static_cast<std::size_t>(band_state_count)
                + static_cast<std::size_t>(band_state);
            band_occupations[band_energy_index] = std::stod(band_field_occupation);
            band_eigenvalues[band_energy_index] = std::stod(band_field_eigenvalue);
        }
    }
}

// Eigenvectors of one band k point: the whole file as raw complex doubles.
void read_band_vector_file(const std::string &band_vector_path,
                           std::size_t band_vector_value_count,
                           std::complex<double> *band_vector_values)
{
    std::ifstream band_vector_stream(band_vector_path, std::ios::in | std::ios::binary);
    if (!band_vector_stream.good())
        throw std::runtime_error("cannot open band eigenvector file " + band_vector_path);
    const std::streamsize band_vector_bytes = static_cast<std::streamsize>(
        band_vector_value_count * sizeof(std::complex<double>));
    band_vector_stream.read(reinterpret_cast<char *>(band_vector_values), band_vector_bytes);
    if (!band_vector_stream || band_vector_stream.gcount() != band_vector_bytes)
        throw std::runtime_error("failed to read band eigenvector file " + band_vector_path);
}

// Collective. Throws on every rank if reading failed on any rank, so that no
// rank waits in the gather for a rank that has stopped.
void check_band_reader_errors(MPI_Comm band_reader_comm, const std::string &band_reader_error)
{
    int band_reader_failed = band_reader_error.empty() ? 0 : 1;
    int band_reader_failed_any = 0;
    MPI_Allreduce(&band_reader_failed, &band_reader_failed_any, 1, MPI_INT, MPI_MAX,
                  band_reader_comm);
    if (band_reader_failed != 0) throw std::runtime_error(band_reader_error);
    if (band_reader_failed_any != 0)
        throw std::runtime_error("band states could not be read on another MPI rank");
}

// Collective. Every rank has filled the records of its own items (the range
// of band_reader_range_begin); afterwards every rank holds all records. One
// record is band_record_value_count values of band_value_type.
void gather_band_reader_records(MPI_Comm band_reader_comm, long long band_item_count,
                                int band_record_value_count, MPI_Datatype band_value_type,
                                void *band_records)
{
    int band_reader_size = 1;
    MPI_Comm_size(band_reader_comm, &band_reader_size);
    // Counts and offsets are in records, so they stay small for large records.
    MPI_Datatype band_record_type = MPI_DATATYPE_NULL;
    MPI_Type_contiguous(band_record_value_count, band_value_type, &band_record_type);
    MPI_Type_commit(&band_record_type);
    std::vector<int> band_rank_item_counts(static_cast<std::size_t>(band_reader_size), 0);
    std::vector<int> band_rank_item_offsets(static_cast<std::size_t>(band_reader_size), 0);
    for (int band_reader_part = 0; band_reader_part < band_reader_size; ++band_reader_part)
    {
        const long long band_part_begin =
            band_reader_range_begin(band_item_count, band_reader_size, band_reader_part);
        const long long band_part_end =
            band_reader_range_begin(band_item_count, band_reader_size, band_reader_part + 1);
        band_rank_item_counts[static_cast<std::size_t>(band_reader_part)] =
            static_cast<int>(band_part_end - band_part_begin);
        band_rank_item_offsets[static_cast<std::size_t>(band_reader_part)] =
            static_cast<int>(band_part_begin);
    }
    // In place: the records of this rank already sit at its offset.
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, band_records,
                   band_rank_item_counts.data(), band_rank_item_offsets.data(),
                   band_record_type, band_reader_comm);
    MPI_Type_free(&band_record_type);
}

// Hand the eigenvectors of one band k point to LibRPA, with the index order
// of LibRPA reader::read_band_meanfield_data:
//   scalar: file[spin][state][basis]      -> c_spin[state][basis]
//   spinor: file[state][basis][component] -> c_component[state][basis]
void set_band_vector_record(reader::ReaderContext &ctx, int band_ik,
                            const std::complex<double> *band_vector_record,
                            std::vector<std::complex<double>> &band_vector_spin_values)
{
    const std::size_t band_state_count = static_cast<std::size_t>(ctx.state.n_states);
    const std::size_t band_basis_count = static_cast<std::size_t>(ctx.state.n_basis_ao);
    const std::size_t band_component_values = band_state_count * band_basis_count;
    const bool band_is_spinor = ctx.params.use_spinor_wfc;
    const std::size_t band_component_count = band_is_spinor ? 2 : 1;
    band_vector_spin_values.resize(band_state_count
                                   * static_cast<std::size_t>(ctx.state.n_basis_wfc));
    for (int band_spin = 0; band_spin < ctx.state.n_spins; ++band_spin)
    {
        for (std::size_t band_state = 0; band_state < band_state_count; ++band_state)
        {
            for (std::size_t band_basis = 0; band_basis < band_basis_count; ++band_basis)
            {
                for (std::size_t band_component = 0; band_component < band_component_count;
                     ++band_component)
                {
                    const std::size_t band_target_index = band_component * band_component_values
                                                          + band_state * band_basis_count
                                                          + band_basis;
                    std::size_t band_source_index = 0;
                    if (band_is_spinor)
                        band_source_index = band_state * band_basis_count * band_component_count
                                            + band_basis * band_component_count
                                            + band_component;
                    else
                        band_source_index = static_cast<std::size_t>(band_spin)
                                                * band_basis_count * band_state_count
                                            + band_state * band_basis_count + band_basis;
                    band_vector_spin_values[band_target_index] =
                        band_vector_record[band_source_index];
                }
            }
        }
        if (band_is_spinor)
            ctx.h.set_wfc_band_spinor_packed(band_ik, ctx.state.n_states, ctx.state.n_basis_ao,
                                             band_vector_spin_values.data(),
                                             band_vector_spin_values.data()
                                                 + band_component_values);
        else
            ctx.h.set_wfc_band_packed(band_spin, band_ik, ctx.state.n_states,
                                      ctx.state.n_basis_ao, band_vector_spin_values.data());
    }
}

// Band-grid occupations, eigenvalues and eigenvectors with every k point read
// by ONE MPI rank. LibRPA's reader::read_band_meanfield_data opens two small
// files per k point on every rank (16^3 k points on 32 ranks: 262144 opens,
// 13.8 s on a network file system, and slower with more ranks). Here rank r
// reads the k points [nk r / size, nk (r + 1) / size) and the records are
// gathered; the dataset gets the same values through the same LibRPA setters.
// Collective over band_reader_comm.
void read_band_states_distributed(reader::ReaderContext &ctx, MPI_Comm band_reader_comm,
                                  const std::string &input_dir)
{
    if (ctx.state.n_kpoints_band == 0)
        throw std::runtime_error("the number of band k points is not set");
    int band_reader_rank = 0;
    int band_reader_size = 1;
    MPI_Comm_rank(band_reader_comm, &band_reader_rank);
    MPI_Comm_size(band_reader_comm, &band_reader_size);
    const long long band_k_count = ctx.state.n_kpoints_band;
    const std::size_t band_spin_count = static_cast<std::size_t>(ctx.state.n_spins);
    const std::size_t band_state_count = static_cast<std::size_t>(ctx.state.n_states);
    // As in LibRPA with k-parallel eigenvectors switched off: all k on every rank.
    ctx.state.iks_band_eigvec_this.clear();
    for (int band_ik = 0; band_ik < ctx.state.n_kpoints_band; ++band_ik)
        ctx.state.iks_band_eigvec_this.push_back(band_ik);

    double band_reader_seconds_read = 0.0;
    const double band_reader_start = MPI_Wtime();

    // Occupations and eigenvalues: one record per k point holds
    // [occupation(spin, state)] followed by [eigenvalue(spin, state)].
    const std::size_t band_energy_values = band_spin_count * band_state_count;
    const std::size_t band_energy_record_values = 2 * band_energy_values;
    std::vector<double> band_energy_records(
        static_cast<std::size_t>(band_k_count) * band_energy_record_values, 0.0);
    {
        const long long band_owned_begin =
            band_reader_range_begin(band_k_count, band_reader_size, band_reader_rank);
        const long long band_owned_end =
            band_reader_range_begin(band_k_count, band_reader_size, band_reader_rank + 1);
        std::string band_reader_error;
        const double band_energy_read_start = MPI_Wtime();
        try
        {
            for (long long band_ik = band_owned_begin; band_ik < band_owned_end; ++band_ik)
            {
                double *band_energy_record = band_energy_records.data()
                                             + static_cast<std::size_t>(band_ik)
                                                   * band_energy_record_values;
                read_band_energy_file(
                    band_reader_file_path(input_dir, "band_KS_eigenvalue_k_", band_ik),
                    ctx.state.n_spins, ctx.state.n_states, band_energy_record,
                    band_energy_record + band_energy_values);
            }
        }
        catch (const std::exception &band_energy_error)
        {
            band_reader_error = band_energy_error.what();
        }
        band_reader_seconds_read += MPI_Wtime() - band_energy_read_start;
        check_band_reader_errors(band_reader_comm, band_reader_error);
        gather_band_reader_records(band_reader_comm, band_k_count,
                                   static_cast<int>(band_energy_record_values), MPI_DOUBLE,
                                   band_energy_records.data());
    }
    // LibRPA order of both arrays: [spin][k][state].
    std::vector<double> band_occupations(band_spin_count * static_cast<std::size_t>(band_k_count)
                                         * band_state_count);
    std::vector<double> band_eigenvalues(band_occupations.size());
    for (std::size_t band_spin = 0; band_spin < band_spin_count; ++band_spin)
    {
        for (std::size_t band_ik = 0; band_ik < static_cast<std::size_t>(band_k_count); ++band_ik)
        {
            const double *band_energy_record =
                band_energy_records.data() + band_ik * band_energy_record_values;
            for (std::size_t band_state = 0; band_state < band_state_count; ++band_state)
            {
                const std::size_t band_target_index =
                    (band_spin * static_cast<std::size_t>(band_k_count) + band_ik)
                        * band_state_count
                    + band_state;
                const std::size_t band_record_index = band_spin * band_state_count + band_state;
                band_occupations[band_target_index] = band_energy_record[band_record_index];
                band_eigenvalues[band_target_index] =
                    band_energy_record[band_energy_values + band_record_index];
            }
        }
    }
    // Must come before the eigenvectors: it sizes the band eigenvector storage.
    ctx.h.set_band_occ_eigval(ctx.state.n_spins, ctx.state.n_kpoints_band, ctx.state.n_states,
                              band_occupations.data(), band_eigenvalues.data());

    // Eigenvectors: one record per k point is the whole file. The k points
    // are gathered in groups whose records stay below about 256 MiB.
    const std::size_t band_vector_record_values =
        band_state_count * static_cast<std::size_t>(ctx.state.n_basis_wfc) * band_spin_count;
    const std::size_t band_gather_byte_target = static_cast<std::size_t>(256) << 20;
    const long long band_group_k_limit = std::max<long long>(
        1, static_cast<long long>(band_gather_byte_target
                                  / (band_vector_record_values * sizeof(std::complex<double>))));
    std::vector<std::complex<double>> band_vector_records;
    std::vector<std::complex<double>> band_vector_spin_values;
    for (long long band_group_begin = 0; band_group_begin < band_k_count;
         band_group_begin += band_group_k_limit)
    {
        const long long band_group_count =
            std::min(band_group_k_limit, band_k_count - band_group_begin);
        band_vector_records.resize(static_cast<std::size_t>(band_group_count)
                                   * band_vector_record_values);
        // This rank reads the k points [begin, end) of the group.
        const long long band_owned_begin =
            band_reader_range_begin(band_group_count, band_reader_size, band_reader_rank);
        const long long band_owned_end =
            band_reader_range_begin(band_group_count, band_reader_size, band_reader_rank + 1);
        std::string band_reader_error;
        const double band_vector_read_start = MPI_Wtime();
        try
        {
            for (long long band_group_ik = band_owned_begin; band_group_ik < band_owned_end;
                 ++band_group_ik)
                read_band_vector_file(
                    band_reader_file_path(input_dir, "band_KS_eigenvector_k_",
                                          band_group_begin + band_group_ik),
                    band_vector_record_values,
                    band_vector_records.data()
                        + static_cast<std::size_t>(band_group_ik) * band_vector_record_values);
        }
        catch (const std::exception &band_vector_error)
        {
            band_reader_error = band_vector_error.what();
        }
        band_reader_seconds_read += MPI_Wtime() - band_vector_read_start;
        check_band_reader_errors(band_reader_comm, band_reader_error);
        gather_band_reader_records(band_reader_comm, band_group_count,
                                   static_cast<int>(band_vector_record_values),
                                   MPI_C_DOUBLE_COMPLEX, band_vector_records.data());
        for (long long band_group_ik = 0; band_group_ik < band_group_count; ++band_group_ik)
            set_band_vector_record(
                ctx, static_cast<int>(band_group_begin + band_group_ik),
                band_vector_records.data()
                    + static_cast<std::size_t>(band_group_ik) * band_vector_record_values,
                band_vector_spin_values);
    }

    const double band_reader_seconds_total = MPI_Wtime() - band_reader_start;
    double band_reader_seconds_read_max = 0.0;
    MPI_Reduce(&band_reader_seconds_read, &band_reader_seconds_read_max, 1, MPI_DOUBLE, MPI_MAX,
               0, band_reader_comm);
    if (band_reader_rank == 0)
    {
        std::printf("Band states: %lld k points, each read by one MPI rank (%d ranks); read "
                    "%.2f s (slowest rank), all %.2f s\n",
                    band_k_count, band_reader_size, band_reader_seconds_read_max,
                    band_reader_seconds_total);
        std::fflush(stdout);
    }
}

// Reads every requested group; reader_stage names the group for error messages.
void read_calculation_groups(reader::ReaderContext &ctx,
                             const CalculationReadOptions &read_options,
                             const std::string &input_dir, std::string &reader_stage)
{
    const librpa::FileReaderOptions &opts = read_options.librpa_files;
    const fs::path input_path(input_dir);
    // Wall seconds of each group of files on this rank; rank 0 prints them.
    double reader_seconds_structure = 0.0;
    double reader_seconds_coulomb = 0.0;
    double reader_seconds_ri_coefficients = 0.0;
    double reader_seconds_scf_states = 0.0;
    double reader_seconds_band_states = 0.0;
    double reader_group_start = MPI_Wtime();

    reader_stage = "structure and basis";
    require_calculation_file(input_path / opts.fn_eigocc_scf);
    require_calculation_file(input_path / opts.fn_stru);
    read_scf_meanfield(ctx, input_path / opts.fn_eigocc_scf);
    reader::reader_structure(ctx, (input_path / opts.fn_stru).string());
    if (fs::is_regular_file(input_path / opts.fn_bz_sampling))
        reader::read_bz_sampling(ctx, (input_path / opts.fn_bz_sampling).string());
    else
        reader::read_bz_sampling_from_stru(ctx, (input_path / opts.fn_stru).string());
    reader::read_basis_wfc_aux(ctx, input_dir, opts.fn_basis, opts.fn_basis_wfc,
                               opts.fn_basis_aux);

    auto pds = librpa_int::api::get_dataset_instance(ctx.h.get_c_handler());
    const auto aux_sizes = pds->basis_aux.get_atom_nbs();
    if (aux_sizes.size() != pds->atoms.size())
        throw std::runtime_error(
            "auxiliary-basis atom partition is inconsistent: "
            + std::to_string(aux_sizes.size()) + " basis blocks for "
            + std::to_string(pds->atoms.size()) + " atoms");
    reader_seconds_structure = MPI_Wtime() - reader_group_start;

    if (opts.read_ri)
    {
        reader_group_start = MPI_Wtime();
        const auto all_pairs = librpa_int::generate_atom_pair_from_nat(ctx.state.n_atoms, false);
        // With several MPI ranks and a scratch directory, each Coulomb file
        // is parsed by one rank; otherwise every rank parses every file.
        const bool coulomb_read_distributed =
            !read_options.coulomb_view_dir.empty() && pds->comm_h.nprocs > 1;
        reader_stage = opts.prefix_coul_cut;
        if (coulomb_read_distributed)
            read_coulomb_distributed(ctx, *pds, input_dir, opts.prefix_coul_cut,
                                     opts.coulomb_threshold, all_pairs, true,
                                     read_options.coulomb_view_dir,
                                     read_options.shared_cut_coulomb);
        else
            reader::read_Vq_row(ctx, input_dir, opts.prefix_coul_cut, opts.coulomb_threshold,
                                all_pairs, true, -1, false);
        if (opts.read_full_coulomb)
        {
            reader_stage = "coulomb_mat";
            if (coulomb_read_distributed)
                read_coulomb_distributed(ctx, *pds, input_dir, "coulomb_mat",
                                         opts.coulomb_threshold, all_pairs, false,
                                         read_options.coulomb_view_dir, nullptr);
            else
                reader::read_Vq_row(ctx, input_dir, "coulomb_mat", opts.coulomb_threshold,
                                    all_pairs, false, -1, false);
        }
        reader_seconds_coulomb = MPI_Wtime() - reader_group_start;
        reader_group_start = MPI_Wtime();
        // Analytic head/wing construction sums partial C(q) across ranks. Unique
        // ownership prevents replicated coefficients being summed once per MPI rank.
        // Keep replicated loading as the default.
        reader_stage = opts.prefix_lri_coeff;
        if (opts.distribute_lri)
            reader::read_Cs_evenly_distribute(ctx, input_dir, opts.cs_threshold,
                                              pds->comm_h.myid, pds->comm_h.nprocs,
                                              opts.prefix_lri_coeff, -1);
        else if (read_options.shared_real_coefficients != nullptr && pds->comm_h.nprocs > 1)
            // Replicated tensors: one copy per node instead of one per rank.
            read_coefficients_node_shared(ctx, *pds, input_dir, opts, all_pairs,
                                          read_options.coulomb_view_dir,
                                          *read_options.shared_real_coefficients);
        else
            reader::read_Cs(ctx, input_dir, opts.cs_threshold, all_pairs,
                            opts.prefix_lri_coeff, -1);
        reader_seconds_ri_coefficients = MPI_Wtime() - reader_group_start;
    }

    reader_group_start = MPI_Wtime();
    if (read_options.read_scf_optics || read_options.read_scf_eigenvectors)
    {
        reader_stage = "coarse KS eigenvectors";
        if (reader::read_eigenvector(ctx, input_dir, pds->mf, false) != 0)
            throw std::runtime_error("failed to read coarse-grid KS eigenvectors");
    }
    if (read_options.read_scf_optics)
    {
        reader_stage = opts.fn_velocity;
        require_calculation_file(input_path / opts.fn_velocity);
        reader::read_velocity(ctx, (input_path / opts.fn_velocity).string(), pds->mf,
                              pds->velocity_matrix);
    }
    reader_seconds_scf_states = MPI_Wtime() - reader_group_start;

    reader_group_start = MPI_Wtime();
    if (opts.read_band_data)
    {
        reader_stage = opts.fn_band_kpath_info;
        require_calculation_file(input_path / opts.fn_band_kpath_info);
        reader::read_band_kpath_info(ctx, (input_path / opts.fn_band_kpath_info).string());
        reader_stage = "band meanfield";
        // One record of eigenvectors must fit an MPI count for the gather.
        const std::size_t band_record_value_limit =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        const std::size_t band_record_values = static_cast<std::size_t>(ctx.state.n_states)
                                               * static_cast<std::size_t>(ctx.state.n_basis_wfc)
                                               * static_cast<std::size_t>(ctx.state.n_spins);
        if (pds->comm_h.nprocs > 1 && band_record_values <= band_record_value_limit)
            read_band_states_distributed(ctx, pds->comm_h.comm, input_dir);
        else
            reader::read_band_meanfield_data(ctx, input_dir);
    }
    else
    {
        pds->kfrac_band_list = pds->pbc.kfrac_list;
        pds->mf_band = pds->mf;
    }
    reader_seconds_band_states = MPI_Wtime() - reader_group_start;

    if (pds->comm_h.myid == 0)
    {
        std::printf("Reader seconds on rank 0: structure and basis %.2f, Coulomb %.2f, "
                    "RI coefficients %.2f, SCF eigenvectors and velocity %.2f, "
                    "band states %.2f\n",
                    reader_seconds_structure, reader_seconds_coulomb,
                    reader_seconds_ri_coefficients, reader_seconds_scf_states,
                    reader_seconds_band_states);
        std::fflush(stdout);
    }
}
} // namespace

std::shared_ptr<librpa_int::Dataset> read_calculation_files(
    MPI_Comm comm, const CalculationReadOptions &read_options)
{
    const librpa::FileReaderOptions &opts = read_options.librpa_files;
    if (opts.input_dir.empty())
        throw std::runtime_error("input directory must not be empty");
    // A single-grid run uses the SCF eigenvectors as BSE wavefunctions.
    if (!opts.read_band_data && !read_options.read_scf_optics
        && !read_options.read_scf_eigenvectors)
        throw std::runtime_error("a single-grid run needs the SCF eigenvectors");
    const std::string input_dir
        = opts.input_dir.back() == '/' ? opts.input_dir : opts.input_dir + '/';

    librpa::Handler handler(comm);
    reader::ReaderState state;
    reader::ReaderParameters params;
    params.prefix_lri_coeff = opts.prefix_lri_coeff;
    params.prefix_lri_coeff_shrink = opts.prefix_lri_coeff_shrink;
    params.prefix_eigvecs_scf = opts.prefix_eigvecs_scf;
    librpa::Options runtime_options;
    runtime_options.parallel_routing = LIBRPA_ROUTING_LIBRI;
    runtime_options.vq_threshold = opts.coulomb_threshold;
    runtime_options.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    reader::ReaderContext ctx{handler, state, params, runtime_options,
                              librpa_int::MpiCommHandler(comm, true)};

    std::string reader_stage;
    try
    {
        read_calculation_groups(ctx, read_options, input_dir, reader_stage);
    }
    catch (const std::exception &reader_error)
    {
        throw std::runtime_error("reading '" + reader_stage + "' failed: " + reader_error.what());
    }
    return librpa_int::api::get_dataset_instance(handler.get_c_handler());
}

} // namespace libbse
