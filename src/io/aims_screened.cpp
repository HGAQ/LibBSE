#include "utils/memory_views.h"
#include "aims_screened.h"
#include "aims_text_parser.h"
#include "aims_symmetry_all.h"
#include "interface/librpa_api.h"
#include "chi0_screening.h"
#include "bse/interaction_ownership.h"
#include "io/node_shared_coulomb.h"
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace libbse
{
namespace
{
namespace fs = std::filesystem;
constexpr double q_tolerance = 1.e-8;
struct Header
{
    int naux = 0, nfreq = 0, iq = 0;
    KPoint q{};
};

// Read the header of an aims W or chi0 file, and check that it is consistent with the expected quantity and units.
Header read_header(const fs::path &file, const std::string &expected)
{
    std::ifstream in(file);
    if (!in)
    {
        throw std::runtime_error("cannot open aims W file: " + file.string());
    }
    Header h;
    bool quantity = false, dimensions = false, coordinates = false, units = false;
    std::string line;
    while (std::getline(in, line) && !line.empty() && line[0] == '#')
    {
        if (line.rfind("# quantity:", 0) == 0)
        {
            std::istringstream s(line.substr(11));
            std::string value;
            s >> value;
            quantity = value == expected;
        }
        else if (line.rfind("# n_basbas n_freq q_index:", 0) == 0)
        {
            std::istringstream s(line.substr(line.find(':') + 1));
            dimensions = bool(s >> h.naux >> h.nfreq >> h.iq);
        }
        else if (line.rfind("# q_fractional:", 0) == 0)
        {
            std::istringstream s(line.substr(line.find(':') + 1));
            coordinates = bool(s >> h.q[0] >> h.q[1] >> h.q[2]);
        }
        else if (line.find("Original RI auxiliary basis; atomic units;") != std::string::npos)
        {
            units = true;
        }
    }
    if (!quantity || !dimensions || !coordinates || !units || h.naux <= 0 || h.nfreq <= 0)
    {
        throw std::runtime_error(
            "invalid response header (expected aims RI basis and atomic units): " + file.string());
    }
    return h;
}

double distance(double a, double b)
{
    const double x = a - b;
    return std::abs(x - std::round(x));
}

// Return the uniform-grid index of a q point, or throw if it is not in the grid.
int grid_index(const KPoint &q, const std::vector<librpa_int::Vector3_Order<double>> &grid)
{
    for (std::size_t i = 0; i < grid.size(); ++i)
    {
        if (distance(q[0], grid[i].x) < q_tolerance && distance(q[1], grid[i].y) < q_tolerance &&
            distance(q[2], grid[i].z) < q_tolerance)
        {
            return static_cast<int>(i);
        }
    }
    throw std::runtime_error("aims W q point does not belong to the coarse GW/RI mesh");
}
// The file frequency index is not a physical frequency. Select by |omega|,
// even when the producer's quadrature nodes are not sorted by index.
std::pair<int, double> lowest_frequency(const fs::path &file, int nfreq)
{
    std::ifstream in(file);
    std::map<int, double> frequencies;
    std::string line;
    while (std::getline(in, line))
    {
        if (line.empty() || line[0] == '#')
        {
            continue;
        }
        const char *aims_cursor = line.c_str();
        const int iw = aims_read_integer(aims_cursor);
        const double omega = aims_read_real(aims_cursor);
        if (iw < 1 || iw > nfreq)
        {
            throw std::runtime_error("invalid frequency in " + file.string());
        }
        const auto [it, inserted] = frequencies.emplace(iw, omega);
        if (!inserted && it->second != omega)
        {
            throw std::runtime_error("inconsistent frequency index in " + file.string());
        }
    }
    if (in.bad())
    {
        throw std::runtime_error("failed reading aims frequency grid: " + file.string());
    }
    if (frequencies.size() != static_cast<std::size_t>(nfreq))
    {
        throw std::runtime_error("missing frequency nodes in " + file.string());
    }
    auto lowest = frequencies.begin();
    for (auto frequency = frequencies.begin(); frequency != frequencies.end(); ++frequency)
    {
        if (std::abs(frequency->second) < std::abs(lowest->second))
        {
            lowest = frequency;
        }
    }
    return *lowest;
}

// Read one representative q on its owner. All producer blocks are assembled
// before any symmetry restoration or collective chi0 screening is performed.
void read_aims_q_matrix(std::vector<fs::path> aims_paths, const Header &aims_header,
                        std::vector<Complex> &aims_q_matrix, double &aims_q_omega)
{
    std::sort(aims_paths.begin(), aims_paths.end());
    std::pair<int, double> aims_node{1, std::numeric_limits<double>::quiet_NaN()};
    if (aims_header.nfreq > 1)
    {
        bool aims_found_frequency = false;
        for (const auto &aims_path : aims_paths)
        {
            std::ifstream aims_input(aims_path);
            if (!aims_input)
            {
                throw std::runtime_error("cannot open aims matrix: " + aims_path.string());
            }
            std::string aims_line;
            while (std::getline(aims_input, aims_line))
            {
                if (!aims_line.empty() && aims_line[0] != '#')
                {
                    aims_node = lowest_frequency(aims_path, aims_header.nfreq);
                    aims_found_frequency = true;
                    break;
                }
            }
            if (aims_found_frequency)
            {
                break;
            }
        }
        if (!aims_found_frequency)
        {
            throw std::runtime_error("aims q point has no matrix entries");
        }
    }

    const std::size_t aims_naux = static_cast<std::size_t>(aims_header.naux);
    aims_q_matrix.assign(aims_naux * aims_naux, Complex{});
    std::vector<bool> aims_entry_seen(aims_q_matrix.size(), false);
    auto aims_entry_seen_memory = watch_memory("aims_entry_seen", aims_entry_seen);
    std::size_t aims_entry_count = 0;
    for (const auto &aims_path : aims_paths)
    {
        std::ifstream aims_input(aims_path);
        if (!aims_input)
        {
            throw std::runtime_error("cannot open aims matrix: " + aims_path.string());
        }
        std::string aims_line;
        while (std::getline(aims_input, aims_line))
        {
            if (aims_line.empty() || aims_line[0] == '#')
            {
                continue;
            }
            const char *aims_cursor = aims_line.c_str();
            const int aims_iw = aims_read_integer(aims_cursor);
            const double aims_omega = aims_read_real(aims_cursor);
            if (aims_iw < 1 || aims_iw > aims_header.nfreq)
            {
                throw std::runtime_error("invalid aims frequency index: " + aims_path.string());
            }
            if (aims_iw != aims_node.first)
            {
                continue;
            }
            // A single-frequency file needs no preliminary full-file scan.
            // Every subsequent selected row must have the same physical omega.
            if (!std::isfinite(aims_node.second))
            {
                aims_node.second = aims_omega;
            }
            const int aims_mu = aims_read_integer(aims_cursor);
            const int aims_nu = aims_read_integer(aims_cursor);
            const double aims_real = aims_read_real(aims_cursor);
            const double aims_imag = aims_read_real(aims_cursor);
            if (aims_mu < 1 || aims_nu < 1 || aims_mu > aims_header.naux ||
                aims_nu > aims_header.naux || std::abs(aims_omega - aims_node.second) > 1.e-12)
            {
                throw std::runtime_error("invalid selected-frequency aims entry: " + aims_path.string());
            }
            const std::size_t aims_index =
                static_cast<std::size_t>(aims_mu - 1) * aims_naux + aims_nu - 1;
            if (aims_entry_seen[aims_index])
            {
                throw std::runtime_error("duplicate aims matrix entry: " + aims_path.string());
            }
            aims_entry_seen[aims_index] = true;
            aims_q_matrix[aims_index] = Complex(aims_real, aims_imag);
            ++aims_entry_count;
        }
        if (aims_input.bad())
        {
            throw std::runtime_error("failed reading aims matrix: " + aims_path.string());
        }
    }
    if (aims_entry_count != aims_q_matrix.size())
    {
        throw std::runtime_error("missing aims rank block/entries at q " +
                                 std::to_string(aims_header.iq));
    }
    aims_q_omega = aims_node.second;
}

// All ranks throw the same reader error before entering the next broadcast.
void check_aims_reader_error(const std::string &aims_local_error, MPI_Comm aims_comm)
{
    int aims_rank = 0;
    MPI_Comm_rank(aims_comm, &aims_rank);
    int aims_failed_rank = aims_local_error.empty() ? std::numeric_limits<int>::max() : aims_rank;
    MPI_Allreduce(MPI_IN_PLACE, &aims_failed_rank, 1, MPI_INT, MPI_MIN, aims_comm);
    if (aims_failed_rank == std::numeric_limits<int>::max())
    {
        return;
    }
    int aims_error_size = static_cast<int>(aims_local_error.size());
    MPI_Bcast(&aims_error_size, 1, MPI_INT, aims_failed_rank, aims_comm);
    std::string aims_shared_error = aims_local_error;
    aims_shared_error.resize(aims_error_size);
    MPI_Bcast(aims_shared_error.data(), aims_error_size, MPI_CHAR, aims_failed_rank, aims_comm);
    throw std::runtime_error("aims parallel reader: " + aims_shared_error);
}

void broadcast_aims_q_matrix(std::vector<Complex> &aims_q_matrix, int aims_owner,
                             MPI_Comm aims_comm)
{
    // Chunk counts avoid narrowing naux*naux into the MPI int count interface.
    const std::size_t aims_chunk_limit = 1048576;
    for (std::size_t aims_offset = 0; aims_offset < aims_q_matrix.size();)
    {
        const int aims_chunk_count = static_cast<int>(
            std::min(aims_chunk_limit, aims_q_matrix.size() - aims_offset));
        MPI_Bcast(aims_q_matrix.data() + aims_offset, aims_chunk_count,
                  MPI_C_DOUBLE_COMPLEX, aims_owner, aims_comm);
        aims_offset += aims_chunk_count;
    }
}

// Direct-W reader of the shared-interaction mode. W(q) of all atom pairs is
// kept once per compute node in MPI shared memory instead of once per rank.
// On every node, q point number n of the file list is parsed by node rank
// n mod node_size; the same rank applies the symmetry operations and writes
// the atom-pair blocks, so no matrix is sent between ranks. Then every
// W(R) block is built by its owner rank:
//   W(R,iw0) = (1/Nq) sum_q exp(-2*pi*i*q.R) W(q,iw0).
TensorMap<Complex> read_aims_w_node_shared(
    librpa_int::Dataset &dataset,
    const std::vector<librpa_int::Vector3_Order<double>> &grid,
    const std::map<int, std::vector<fs::path>> &files,
    const std::map<int, Header> &headers,
    bool use_symmetry_all,
    const std::map<int, std::vector<const AimsSymmetryQMapping *>> &symmetry_targets,
    const librpa_int::PeriodicBoundaryData &pbc,
    int restored,
    const InteractionOwnership &aims_screened_ownership)
{
    const std::size_t naux = dataset.basis_aux.nb_total;
    const int aims_atom_count = aims_screened_ownership.ownership_atom_count;
    const double aims_screened_q_loop_start_time = MPI_Wtime();

    // Grid indices of the q points whose W(q) is stored: every target of the
    // symmetry manifest, or else the q points of the files (the Fourier
    // transform supplies -q through pbc.map_irk_ks).
    std::vector<int> aims_stored_q_indices;
    if (use_symmetry_all)
    {
        for (const auto &aims_representative_targets : symmetry_targets)
        {
            for (const AimsSymmetryQMapping *q_mapping : aims_representative_targets.second)
            {
                aims_stored_q_indices.push_back(grid_index(q_mapping->target_q, grid));
            }
        }
        std::sort(aims_stored_q_indices.begin(), aims_stored_q_indices.end());
    }
    else
    {
        for (const auto &aims_q_files : files)
        {
            aims_stored_q_indices.push_back(aims_q_files.first);
        }
    }
    // Position of each grid q in the store, -1 when it is not stored.
    std::vector<long> aims_store_slot_of_grid_q(grid.size(), -1);
    for (std::size_t aims_store_slot = 0; aims_store_slot < aims_stored_q_indices.size();
         ++aims_store_slot)
    {
        aims_store_slot_of_grid_q[aims_stored_q_indices[aims_store_slot]] =
            static_cast<long>(aims_store_slot);
    }

    // Block list of the store: stored q (outer), atom I, atom J (inner).
    std::vector<CoulombBlockView> aims_screened_q_layout;
    for (const int aims_stored_iq : aims_stored_q_indices)
    {
        for (int iat = 0; iat < aims_atom_count; ++iat)
        {
            for (int jat = 0; jat < aims_atom_count; ++jat)
            {
                CoulombBlockView aims_screened_q_block;
                aims_screened_q_block.coulomb_iat = iat;
                aims_screened_q_block.coulomb_jat = jat;
                aims_screened_q_block.coulomb_q = grid[aims_stored_iq] * pbc.G;
                aims_screened_q_block.coulomb_rows = dataset.basis_aux[iat];
                aims_screened_q_block.coulomb_columns = dataset.basis_aux[jat];
                aims_screened_q_layout.push_back(aims_screened_q_block);
            }
        }
    }
    NodeSharedCoulomb aims_screened_q_store;
    aims_screened_q_store.allocate(dataset.comm_h.comm, aims_screened_q_layout,
                                   "node_shared_aims_screened_q_blocks");
    const int aims_node_rank = aims_screened_q_store.node_rank();
    const int aims_node_size = aims_screened_q_store.node_size();

    std::vector<int> aims_q_indices;
    for (const auto &aims_q_files : files)
    {
        aims_q_indices.push_back(aims_q_files.first);
    }

    double aims_local_parse_seconds = 0.;
    double aims_block_copy_seconds = 0.;
    double aims_local_omega_minimum = std::numeric_limits<double>::infinity();
    double aims_local_omega_maximum = -std::numeric_limits<double>::infinity();
    long aims_written_block_count = 0;
    std::string aims_read_error;
    try
    {
        for (std::size_t aims_q_position = static_cast<std::size_t>(aims_node_rank);
             aims_q_position < aims_q_indices.size();
             aims_q_position += static_cast<std::size_t>(aims_node_size))
        {
            const int iq = aims_q_indices[aims_q_position];
            std::vector<Complex> aims_screened_temp;
            auto aims_screened_temp_memory = watch_memory("aims_screened_temp", aims_screened_temp);
            double aims_q_omega = 0.;
            const double aims_parse_start = MPI_Wtime();
            read_aims_q_matrix(files.at(iq), headers.at(iq), aims_screened_temp, aims_q_omega);
            aims_local_parse_seconds += MPI_Wtime() - aims_parse_start;
            aims_local_omega_minimum = std::min(aims_local_omega_minimum, aims_q_omega);
            aims_local_omega_maximum = std::max(aims_local_omega_maximum, aims_q_omega);

            const double aims_copy_start = MPI_Wtime();
            std::vector<const AimsSymmetryQMapping *> q_targets;
            if (use_symmetry_all)
            {
                q_targets = symmetry_targets.at(iq);
            }
            else
            {
                q_targets.push_back(nullptr);
            }
            for (const auto *q_mapping : q_targets)
            {
                int target_iq = iq;
                std::vector<Complex> aims_reconstructed_operator;
                auto aims_reconstructed_operator_memory =
                    watch_memory("aims_reconstructed_operator", aims_reconstructed_operator);
                const std::vector<Complex> *aims_target_operator = &aims_screened_temp;
                if (q_mapping)
                {
                    // Rotate the complete auxiliary matrix to the target q
                    // before the atom-pair blocks are cut out.
                    target_iq = grid_index(q_mapping->target_q, grid);
                    auto aims_symmetry_delta = read_aims_symmetry_delta(*q_mapping, naux);
                    auto aims_symmetry_delta_memory =
                        watch_memory("aims_symmetry_delta", aims_symmetry_delta);
                    aims_reconstructed_operator =
                        reconstruct_symmetry_operator(aims_screened_temp, aims_symmetry_delta, naux,
                                                      q_mapping->conjugate_representative);
                    aims_target_operator = &aims_reconstructed_operator;
                }
                const long aims_store_slot = aims_store_slot_of_grid_q[target_iq];
                if (aims_store_slot < 0)
                {
                    throw std::runtime_error("aims W q point has no place in the node-shared store");
                }
                std::size_t aims_block_index = static_cast<std::size_t>(aims_store_slot) *
                                               static_cast<std::size_t>(aims_atom_count) *
                                               static_cast<std::size_t>(aims_atom_count);
                for (int iat = 0; iat < aims_atom_count; ++iat)
                {
                    for (int jat = 0; jat < aims_atom_count; ++jat)
                    {
                        const std::size_t ni = dataset.basis_aux[iat];
                        const std::size_t nj = dataset.basis_aux[jat];
                        Complex *aims_screened_block_values =
                            aims_screened_q_store.block_values(aims_block_index);
                        // W_IJ(q)[i, j] = W(q)[global(I, i), global(J, j)]
                        for (std::size_t i = 0; i < ni; ++i)
                        {
                            const Complex *aims_operator_row =
                                aims_target_operator->data() +
                                dataset.basis_aux.get_global_index(iat, i) * naux;
                            for (std::size_t j = 0; j < nj; ++j)
                            {
                                aims_screened_block_values[i * nj + j] =
                                    aims_operator_row[dataset.basis_aux.get_global_index(jat, j)];
                            }
                        }
                        ++aims_block_index;
                        ++aims_written_block_count;
                    }
                }
            }
            aims_block_copy_seconds += MPI_Wtime() - aims_copy_start;
        }
    }
    catch (const std::exception &aims_error)
    {
        aims_read_error = aims_error.what();
    }
    check_aims_reader_error(aims_read_error, dataset.comm_h.comm);

    // Sum over the ranks of the node; this also waits for all their writes.
    // Every block of the store must have been written exactly once.
    long aims_node_block_count = aims_written_block_count;
    MPI_Allreduce(MPI_IN_PLACE, &aims_node_block_count, 1, MPI_LONG, MPI_SUM,
                  aims_screened_q_store.node_comm());
    aims_read_error.clear();
    if (aims_node_block_count != static_cast<long>(aims_screened_q_store.block_count()))
    {
        aims_read_error = "aims W reader filled " + std::to_string(aims_node_block_count) +
                          " of " + std::to_string(aims_screened_q_store.block_count()) +
                          " W(q) blocks of a node";
    }
    check_aims_reader_error(aims_read_error, dataset.comm_h.comm);

    // All q points must give the same lowest frequency.
    double aims_omega_bounds[2] = {aims_local_omega_minimum, -aims_local_omega_maximum};
    MPI_Allreduce(MPI_IN_PLACE, aims_omega_bounds, 2, MPI_DOUBLE, MPI_MIN, dataset.comm_h.comm);
    const double selected_omega = aims_omega_bounds[0];
    if (-aims_omega_bounds[1] - aims_omega_bounds[0] > 1.e-12)
    {
        throw std::runtime_error("aims W lowest frequencies differ between q points");
    }
    double aims_reader_seconds[2] = {aims_local_parse_seconds, aims_block_copy_seconds};
    MPI_Allreduce(MPI_IN_PLACE, aims_reader_seconds, 2, MPI_DOUBLE, MPI_MAX, dataset.comm_h.comm);

    if (dataset.comm_h.myid == 0)
    {
        std::cout << "Finished reading FHI-aims w data and preparing full W(q).\n"
                  << "  Selected frequency: " << selected_omega
                  << " Ha (lowest available |omega|, used as a static approximation)\n"
                  << "  q-points read from files: " << files.size() << '\n'
                  << "  Additional q-points supplied by "
                  << (use_symmetry_all ? "Delta symmetry: " : "time reversal: ") << restored << '\n'
                  << "  Screening mesh: " << pbc.period.x << 'x' << pbc.period.y << 'x'
                  << pbc.period.z << '\n'
                  << "  BSE k-points: " << dataset.mf_band.get_n_kpoints() << '\n'
                  << "  | Time of q loop on rank 0: " << MPI_Wtime() - aims_screened_q_loop_start_time
                  << " s\n"
                  << "  | Node-shared reader: each q point parsed by one of " << aims_node_size
                  << " MPI ranks of a node; text parsing " << aims_reader_seconds[0]
                  << " s, symmetry and block copies " << aims_reader_seconds[1]
                  << " s (slowest rank); W(q) kept once per node\n";
    }

    // Do not add V: the aims writer exports W = Wc + v_cut, in Hartree.
    // W(R,iw0) = (1/Nq) sum_q exp(-2*pi*i*q.R) W(q,iw0), each (I,J,R) block
    // on its owner rank.
    const double aims_screened_fourier_start_time = MPI_Wtime();
    const std::vector<CoulombBlockView> aims_screened_q_views = aims_screened_q_store.list_blocks();
    auto aims_screened_real_space = LibRPA_API::transform_screened_q_to_r(
        dataset, pbc, aims_screened_q_views, &aims_screened_ownership);
    aims_screened_q_store.release();
    if (dataset.comm_h.myid == 0)
    {
        std::cout << "  | Time of W(q) -> W(R) Fourier transform on rank 0: "
                  << MPI_Wtime() - aims_screened_fourier_start_time << " s" << std::endl;
    }
    return aims_screened_real_space;
}
} // namespace

TensorMap<Complex> read_aims_screened_interaction(const InputParameters &options,
                                                  librpa_int::Dataset &dataset,
                                                  const std::vector<int> &local_i_atoms,
                                                  const std::vector<int> &local_j_atoms,
                                                  Chi0Screening *screening,
                                                  const InteractionOwnership *aims_screened_ownership)
{
    // Read aims W(q,iw) directly, or construct it from exported chi0(q,iw).
    // Both input paths return full W(R), restricted to this rank's atom pairs.
    // Reuse the caller's screening object when supplied; otherwise use owned.
    // The current implementation constructs owned even when screening is given.
    Chi0Screening owned(options, dataset);
    if (!screening)
    {
        screening = &owned;
    }

    // Matrix indices must refer to the same aims auxiliary basis as the RI/KS
    // dataset. Matching only the number of basis functions would not be enough.
    if (options.input_format != "fhi_aims")
    {
        throw std::runtime_error(
            "screened_format fhi_aims_w requires matching FHI-aims RI/KS input");
    }
    const std::string quantity = options.screened_format == "fhi_aims_chi0" ? "chi0" : "w";

    // This is the coarse GW/RI mesh, including every q point before symmetry
    // reduction. A finer BSE mesh does not change the screening mesh here.
    const auto grid = librpa_int::build_uniform_kmesh_frac(dataset.pbc.period);

    // An aims matrix is split across BLACS rank files. Group those files by
    // the uniform-grid index, so all pieces of one q matrix are read together.
    std::map<int, std::vector<fs::path>> files;
    std::map<int, Header> headers;
    const std::regex pattern("periodic_gw_" + quantity + "_q_([0-9]+)_rank_([0-9]+)\\.dat");

    // The matching files in sorted order, so that every rank holds the same
    // list, and the q index written in each file name.
    std::vector<fs::path> aims_file_paths;
    std::vector<int> aims_file_name_q_indices;
    std::string aims_discovery_error;
    try
    {
        for (const auto &entry : fs::directory_iterator(options.screened_dir))
        {
            const auto name = entry.path().filename().string();
            if (!std::regex_match(name, pattern) || !entry.is_regular_file())
            {
                continue;
            }
            aims_file_paths.push_back(entry.path());
        }
        std::sort(aims_file_paths.begin(), aims_file_paths.end());
        for (const auto &aims_file_path : aims_file_paths)
        {
            std::smatch match;
            const auto name = aims_file_path.filename().string();
            std::regex_match(name, match, pattern);
            aims_file_name_q_indices.push_back(std::stoi(match[1]));
        }
        if (aims_file_paths.empty())
        {
            throw std::runtime_error("no matching periodic_gw matrix rank files in " +
                                     options.screened_dir);
        }
    }
    catch (const std::exception &aims_error)
    {
        aims_discovery_error = aims_error.what();
    }
    check_aims_reader_error(aims_discovery_error, dataset.comm_h.comm);

    // The headers are gathered by file number, so the lists must agree.
    const std::size_t aims_file_count = aims_file_paths.size();
    long aims_file_count_bounds[2] = {static_cast<long>(aims_file_count),
                                      -static_cast<long>(aims_file_count)};
    MPI_Allreduce(MPI_IN_PLACE, aims_file_count_bounds, 2, MPI_LONG, MPI_MAX,
                  dataset.comm_h.comm);
    if (aims_file_count_bounds[0] != -aims_file_count_bounds[1])
    {
        throw std::runtime_error("MPI ranks see different lists of aims matrix files in " +
                                 options.screened_dir);
    }

    // Opening a file costs one round trip to the file server, and there is
    // one file per q point and aims MPI task. The headers are therefore split
    // over the ranks: rank r parses the headers of files r, r + nranks, ...
    int aims_header_rank_count = 1;
    MPI_Comm_size(dataset.comm_h.comm, &aims_header_rank_count);
    // Per file: naux, nfreq, producer q index; and the fractional q vector.
    std::vector<int> aims_header_integers(3 * aims_file_count, 0);
    std::vector<double> aims_header_q_fractional(3 * aims_file_count, 0.0);
    try
    {
        for (std::size_t aims_file_index = static_cast<std::size_t>(dataset.comm_h.myid);
             aims_file_index < aims_file_count;
             aims_file_index += static_cast<std::size_t>(aims_header_rank_count))
        {
            const Header aims_file_header = read_header(aims_file_paths[aims_file_index], quantity);
            aims_header_integers[3 * aims_file_index + 0] = aims_file_header.naux;
            aims_header_integers[3 * aims_file_index + 1] = aims_file_header.nfreq;
            aims_header_integers[3 * aims_file_index + 2] = aims_file_header.iq;
            for (int aims_axis = 0; aims_axis < 3; ++aims_axis)
            {
                aims_header_q_fractional[3 * aims_file_index + aims_axis] =
                    aims_file_header.q[aims_axis];
            }
        }
    }
    catch (const std::exception &aims_error)
    {
        aims_discovery_error = aims_error.what();
    }
    check_aims_reader_error(aims_discovery_error, dataset.comm_h.comm);
    // Each entry was filled by one rank and is zero on the others, so the
    // sum over the ranks is the complete header table.
    MPI_Allreduce(MPI_IN_PLACE, aims_header_integers.data(),
                  static_cast<int>(aims_header_integers.size()), MPI_INT, MPI_SUM,
                  dataset.comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, aims_header_q_fractional.data(),
                  static_cast<int>(aims_header_q_fractional.size()), MPI_DOUBLE, MPI_SUM,
                  dataset.comm_h.comm);

    try
    {
        for (std::size_t aims_file_index = 0; aims_file_index < aims_file_count; ++aims_file_index)
        {
            Header h;
            h.naux = aims_header_integers[3 * aims_file_index + 0];
            h.nfreq = aims_header_integers[3 * aims_file_index + 1];
            h.iq = aims_header_integers[3 * aims_file_index + 2];
            for (int aims_axis = 0; aims_axis < 3; ++aims_axis)
            {
                h.q[aims_axis] = aims_header_q_fractional[3 * aims_file_index + aims_axis];
            }
            if (h.naux != static_cast<int>(dataset.basis_aux.nb_total) ||
                h.iq != aims_file_name_q_indices[aims_file_index])
            {
                throw std::runtime_error("aims W auxiliary dimension/q index mismatch: " +
                                         aims_file_paths[aims_file_index].string());
            }
            // h.iq is the producer's index; iq is our grid index. Match fractional
            // coordinates modulo reciprocal lattice vectors, not file numbering.
            const int iq = grid_index(h.q, grid);
            const auto [it, inserted] = headers.emplace(iq, h);
            if (!inserted && (it->second.iq != h.iq || it->second.nfreq != h.nfreq))
            {
                throw std::runtime_error("inconsistent aims W rank-file headers");
            }
            files[iq].push_back(aims_file_paths[aims_file_index]);
        }
    }
    catch (const std::exception &aims_error)
    {
        aims_discovery_error = aims_error.what();
    }
    check_aims_reader_error(aims_discovery_error, dataset.comm_h.comm);

    // An explicit Delta manifest takes precedence over q/-q inference.
    // Its coordinates, not aims file IDs, are matched to the consumer mesh.
    // W and chi0 rotate the same way, so aims writes one manifest, aims_symmetry_all.dat.
    // Older aims runs wrote a separate aims_symmetry_chi0.dat; use it when present.
    const fs::path symmetry_manifest_all = fs::path(options.screened_dir) / "aims_symmetry_all.dat";
    const fs::path symmetry_manifest_chi0 = fs::path(options.screened_dir) / "aims_symmetry_chi0.dat";
    const bool use_legacy_chi0_manifest = quantity == "chi0" && fs::exists(symmetry_manifest_chi0);
    const fs::path symmetry_manifest =
        use_legacy_chi0_manifest ? symmetry_manifest_chi0 : symmetry_manifest_all;
    const bool use_symmetry_all = fs::exists(symmetry_manifest);
    AimsSymmetryAll symmetry_metadata;
    std::map<int, std::vector<const AimsSymmetryQMapping *>> symmetry_targets;
    auto pbc = dataset.pbc;
    pbc.map_irk_ks.clear();
    int restored = 0;
    if (use_symmetry_all)
    {
        symmetry_metadata =
            read_aims_symmetry_all(symmetry_manifest, dataset.basis_aux.nb_total, grid.size(),
                                   use_legacy_chi0_manifest ? "BARE_CHI0" : "FULL_W");
        std::vector<bool> symmetry_q_seen(grid.size(), false);
        for (const auto &q_mapping : symmetry_metadata.q_mappings)
        {
            const int target_iq = grid_index(q_mapping.target_q, grid);
            const int representative_iq = grid_index(q_mapping.representative_q, grid);
            if (symmetry_q_seen[target_iq] || files.count(representative_iq) == 0 ||
                headers.at(representative_iq).iq != q_mapping.representative_id)
            {
                throw std::runtime_error(
                    "aims symmetry duplicate target or missing/mismatched representative W");
            }
            symmetry_q_seen[target_iq] = true;
            symmetry_targets[representative_iq].push_back(&q_mapping);
            const auto target_q = grid[target_iq] * pbc.G;
            // W has already been rotated here; the subsequent FT must not rotate it again.
            pbc.map_irk_ks[target_q].push_back(target_q);
            if (target_iq != representative_iq)
            {
                ++restored;
            }
        }
        if (symmetry_targets.size() != files.size())
        {
            throw std::runtime_error("aims symmetry manifest has unreferenced W files");
        }
    }
    else
    {
        for (int iq = 0; iq < static_cast<int>(grid.size()); ++iq)
        {
            int ir = iq;
            if (files.count(ir) == 0)
            {
                ir = grid_index({-grid[iq].x, -grid[iq].y, -grid[iq].z}, grid);
                if (files.count(ir) == 0)
                {
                    throw std::runtime_error("incomplete aims W q mesh: use inverse/none or export "
                                             "aims_symmetry_all.dat and Delta");
                }
                ++restored;
            }
            pbc.map_irk_ks[grid[ir] * pbc.G].push_back(grid[iq] * pbc.G);
        }
    }

    if (aims_screened_ownership != nullptr && quantity == "w")
    {
        // Shared-interaction mode: W(q) is kept once per compute node and
        // each W(R) block is built by one rank of the node.
        screening->pbc = pbc;
        return read_aims_w_node_shared(dataset, grid, files, headers, use_symmetry_all,
                                       symmetry_targets, pbc, restored,
                                       *aims_screened_ownership);
    }

    LibRPA_API::ScreenedQBlocks aims_screened_q_blocks;

    std::cout << "Reading aims files..." << std::endl;

    auto aims_screened_q_blocks_memory =
        watch_memory("aims_screened_q_blocks", aims_screened_q_blocks);
    double selected_omega = std::numeric_limits<double>::quiet_NaN();
    const std::size_t naux = dataset.basis_aux.nb_total;
    double aims_screened_chi0_to_w_total_seconds = 0.0;
    std::size_t aims_screened_chi0_q_count = 0;
    // Wall time spent parsing the text files of all q points on this rank.
    double aims_screened_file_read_seconds = 0.0;
    const double aims_screened_q_loop_start_time = MPI_Wtime();

    int aims_reader_count = 1;
    MPI_Comm_size(dataset.comm_h.comm, &aims_reader_count);
    const int aims_reader_rank = dataset.comm_h.myid;
    std::vector<int> aims_q_indices;
    for (const auto &aims_q_files : files)
    {
        aims_q_indices.push_back(aims_q_files.first);
    }
    double aims_broadcast_seconds = 0.;
    double aims_local_parse_seconds = 0.;
    // At most one owned q and one incoming q per rank, independent of mesh size.
    for (std::size_t aims_batch_start = 0; aims_batch_start < aims_q_indices.size();
         aims_batch_start += aims_reader_count)
    {
        const double aims_batch_read_start = MPI_Wtime();
        const std::size_t aims_batch_size = std::min(
            static_cast<std::size_t>(aims_reader_count), aims_q_indices.size() - aims_batch_start);
        std::vector<Complex> aims_owned_q_matrix;
        auto aims_owned_q_matrix_memory = watch_memory("aims_owned_q_matrix", aims_owned_q_matrix);
        double aims_owned_omega = 0.;
        std::string aims_read_error;
        try
        {
            if (static_cast<std::size_t>(aims_reader_rank) < aims_batch_size)
            {
                const int aims_owned_iq = aims_q_indices[aims_batch_start + aims_reader_rank];
                read_aims_q_matrix(files.at(aims_owned_iq), headers.at(aims_owned_iq),
                                   aims_owned_q_matrix, aims_owned_omega);
            }
        }
        catch (const std::exception &aims_error)
        {
            aims_read_error = aims_error.what();
        }
        aims_local_parse_seconds += MPI_Wtime() - aims_batch_read_start;
        check_aims_reader_error(aims_read_error, dataset.comm_h.comm);
        aims_screened_file_read_seconds += MPI_Wtime() - aims_batch_read_start;

        // All ranks consume q in the original order, including collective screen().
        for (std::size_t aims_batch_offset = 0; aims_batch_offset < aims_batch_size;
             ++aims_batch_offset)
        {
            const int iq = aims_q_indices[aims_batch_start + aims_batch_offset];
            const int aims_owner = static_cast<int>(aims_batch_offset);
            const double aims_broadcast_start = MPI_Wtime();
            double aims_q_omega = aims_owned_omega;
            std::vector<Complex> aims_screened_temp;
            auto aims_screened_temp_memory = watch_memory("aims_screened_temp", aims_screened_temp);
            aims_read_error.clear();
            try
            {
                if (aims_reader_rank == aims_owner)
                {
                    aims_screened_temp.swap(aims_owned_q_matrix);
                }
                else
                {
                    aims_screened_temp.resize(naux * naux);
                }
            }
            catch (const std::exception &aims_error)
            {
                aims_read_error = aims_error.what();
            }
            check_aims_reader_error(aims_read_error, dataset.comm_h.comm);
            MPI_Bcast(&aims_q_omega, 1, MPI_DOUBLE, aims_owner, dataset.comm_h.comm);
            broadcast_aims_q_matrix(aims_screened_temp, aims_owner, dataset.comm_h.comm);
            aims_broadcast_seconds += MPI_Wtime() - aims_broadcast_start;
            if (std::isfinite(selected_omega) && std::abs(selected_omega - aims_q_omega) > 1.e-12)
            {
                throw std::runtime_error("aims W lowest frequencies differ between q points");
            }
            selected_omega = aims_q_omega;
            if (aims_reader_rank == 0)
            {
                std::cout << "Reading file blocks for q index " << iq << "/" << files.size()
                          << " (reader rank " << aims_owner << ")" << std::endl;
            }
            // Rotate the complete auxiliary matrix before selecting local atom pairs:
            // spatial symmetry can move atoms owned by another MPI rank into this block.
            std::vector<const AimsSymmetryQMapping *> q_targets;
            if (use_symmetry_all)
            {
                q_targets = symmetry_targets.at(iq);
            }
            else
            {
                q_targets.push_back(nullptr);
            }
            for (const auto *q_mapping : q_targets)
            {
                int target_iq = iq;
                std::vector<Complex> aims_reconstructed_operator;
                auto aims_reconstructed_operator_memory =
                    watch_memory("aims_reconstructed_operator", aims_reconstructed_operator);
                const std::vector<Complex> *aims_target_operator = &aims_screened_temp;
                if (q_mapping)
                {
                    target_iq = grid_index(q_mapping->target_q, grid);
                    auto aims_symmetry_delta = read_aims_symmetry_delta(*q_mapping, naux);
                    auto aims_symmetry_delta_memory =
                        watch_memory("aims_symmetry_delta", aims_symmetry_delta);
                    aims_reconstructed_operator =
                        reconstruct_symmetry_operator(aims_screened_temp, aims_symmetry_delta, naux,
                                                      q_mapping->conjugate_representative);
                    aims_target_operator = &aims_reconstructed_operator;
                }
                const auto q = grid[target_iq] * pbc.G;
                if (quantity == "chi0")
                {
                    // Restore bare chi0 before screening: target-q Coulomb and Gamma
                    // head/wing corrections must not be inferred by rotating screened W.
                    // The screening object combines chi0 with the matching Coulomb
                    // matrices and computes full W. Replace matrix so both input paths
                    // have the same full-W meaning in the following block extraction.
                    librpa_int::Matz aims_screened_chi0_temp(naux, naux, librpa_int::MAJOR::ROW);
                    auto aims_screened_chi0_temp_memory =
                        watch_memory("aims_screened_chi0_temp", aims_screened_chi0_temp);
                    std::copy(aims_target_operator->begin(), aims_target_operator->end(),
                              aims_screened_chi0_temp.ptr());
                    // Record the screening call separately from file reading and copies.
                    const double aims_screened_chi0_to_w_start_time = MPI_Wtime();
                    auto aims_screened_owned_w_temp =
                        screening->screen(aims_screened_chi0_temp, q, selected_omega);
                    auto aims_screened_owned_w_temp_memory =
                        watch_memory("aims_screened_owned_w_temp", aims_screened_owned_w_temp);
                    aims_screened_chi0_to_w_total_seconds +=
                        MPI_Wtime() - aims_screened_chi0_to_w_start_time;
                    ++aims_screened_chi0_q_count;
                    // Keep the W(q) atom pairs owned by this rank; W(R) is sent to
                    // the LibRI atom lists after the Fourier transform below.
                    for (auto &[aims_owned_pair, aims_owned_block] : aims_screened_owned_w_temp)
                    {
                        aims_screened_q_blocks[aims_owned_pair.first][aims_owned_pair.second][q] =
                            std::move(aims_owned_block);
                    }
                    continue;
                }
                for (int iat : local_i_atoms)
                {
                    for (int jat : local_j_atoms)
                    {
                        const auto ni = dataset.basis_aux[iat], nj = dataset.basis_aux[jat];
                        librpa_int::Matz aims_screened_atom_pair_temp(ni, nj, librpa_int::MAJOR::ROW);
                        for (std::size_t i = 0; i < ni; ++i)
                        {
                            for (std::size_t j = 0; j < nj; ++j)
                            {
                                aims_screened_atom_pair_temp(i, j) =
                                    (*aims_target_operator)[dataset.basis_aux.get_global_index(iat, i) *
                                                                naux +
                                                            dataset.basis_aux.get_global_index(jat, j)];
                            }
                        }
                        aims_screened_q_blocks[iat][jat][q] = std::move(aims_screened_atom_pair_temp);
                    }
                }
            }
        }

    } // batched q reads

    // Accumulate screening-call wall times across q points, then report once.
    // This is rank-0 elapsed time, excluding reading, copies and q-to-R FT.
    if (quantity == "chi0" && dataset.comm_h.myid == 0)
    {
        const auto aims_screened_output_flags = std::cout.flags();
        const auto aims_screened_output_precision = std::cout.precision();
        std::cout << std::fixed << std::setprecision(3) << "  | Time of aims chi0 -> W (total over "
                  << aims_screened_chi0_q_count
                  << " q points): " << aims_screened_chi0_to_w_total_seconds << " s\n";
        std::cout << std::flush;
        std::cout.flags(aims_screened_output_flags);
        std::cout.precision(aims_screened_output_precision);
    }

    if (dataset.comm_h.myid == 0)
    {
        std::cout << "Finished reading FHI-aims " << quantity << " data and preparing full W(q).\n"
                  << "  Selected frequency: " << selected_omega
                  << " Ha (lowest available |omega|, used as a static approximation)\n"
                  << "  q-points read from files: " << files.size() << '\n'
                  << "  Additional q-points supplied by "
                  << (use_symmetry_all ? "Delta symmetry: " : "time reversal: ") << restored << '\n'
                  << "  Screening mesh: " << pbc.period.x << 'x' << pbc.period.y << 'x'
                  << pbc.period.z << '\n'
                  << "  BSE k-points: " << dataset.mf_band.get_n_kpoints() << '\n'
                  << "  | Time of q loop on rank 0: " << MPI_Wtime() - aims_screened_q_loop_start_time
                  << " s, of which text parsing: " << aims_screened_file_read_seconds << " s\n"
                  << "  | Batched reader rank 0: local parsing " << aims_local_parse_seconds
                  << " s, matrix broadcasts " << aims_broadcast_seconds
                  << " s (text parsing above includes batch synchronization)\n";
    }
    // Do not add V: the aims writer exports W = Wc + v_cut, in Hartree.
    // W(R,iw0) = (1/Nq) sum_q exp(-2*pi*i*q.R) W(q,iw0).
    // LibBSE's existing nearest-cell remap and LibRI contraction subsequently
    // evaluate sum_R exp(+2*pi*i*q_fine.R) W(R,iw0). This is spatial Fourier
    // interpolation on the coarse BvK cell, not frequency interpolation or a
    // new dielectric calculation on the fine BSE mesh. Hartree->Ry conversion
    // remains in the existing BSE contraction and must not be applied here.
    // Keep the reconstructed q/-q map in the screening object for subsequent
    // use, then transform the selected-frequency W blocks to real space.
    screening->pbc = pbc;
    const double aims_screened_fourier_start_time = MPI_Wtime();
    // With an ownership, each W(R) block is built by one rank of the node.
    auto aims_screened_real_space = LibRPA_API::transform_screened_q_to_r(
        dataset, pbc, aims_screened_q_blocks, aims_screened_ownership);
    aims_screened_q_blocks.clear();
    if (dataset.comm_h.myid == 0)
    {
        std::cout << "  | Time of W(q) -> W(R) Fourier transform on rank 0: "
                  << MPI_Wtime() - aims_screened_fourier_start_time << " s" << std::endl;
    }
    if (quantity == "chi0")
    {
        // chi0 screening returns owner-distributed W; send W(R) to the LibRI lists.
        return distribute_screened_real_space(aims_screened_real_space, local_i_atoms,
                                              local_j_atoms, dataset.comm_h.comm);
    }
    return aims_screened_real_space;
}
} // namespace libbse
