#include "io/full_w_binary.h"
#include "io/aims_screened.h"
#include "io/chi0_screening.h"
#include "io/rpa_chi0.h"
#include "io/libbse_chi0.h"
#include "bse_calculation.h"

#include "distributed_amplitudes.h"
#include "elpa_solver.h"
#include "matrix_checks.h"
#include "molecular_lri.h"
#include "spectrum.h"
#include "io/bse_files.h"
#include "io/node_shared_coefficients.h"
#include "interface/librpa_api.h"
#include "utils/profiler.h"
#include "utils/memory_views.h"

#include <mpi.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{

void write_energies(const fs::path &file, const std::vector<double> &energies)
{
    std::ofstream output(file);
    if (!output) throw std::runtime_error("cannot write " + file.string());
    output << std::scientific << std::setprecision(8);
    for (const double energy : energies) output << energy << ' ';
    output << '\n';
}

std::vector<double> read_energies(const fs::path &file, int nstates)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot read " + file.string());
    std::vector<double> values(static_cast<std::size_t>(nstates));
    auto values_memory = libbse::watch_memory("bse_calculation.values", values);
    for (double &value : values)
        if (!(input >> value))
            throw std::runtime_error("truncated excitation-energy file "
                                     + file.string());
    return values;
}

void add_qp_diagonal(std::vector<Complex> &matrix,
                     const librpa_int::ArrayDesc &descriptor,
                     const QuasiparticleBands &qp,
                     const InputParameters &options, bool opposite = false)
{
    const int pair_dimension = options.nocc * options.nvirt;
    for (int ik = 0; ik != qp.nk; ++ik)
    {
        for (int i = 0; i != options.nocc; ++i)
        {
            for (int a = 0; a != options.nvirt; ++a)
            {
                const int global = ik * pair_dimension + i * options.nvirt + a;
                const int local_row = descriptor.indx_g2l_r(global);
                const int local_col = descriptor.indx_g2l_c(global);
                if (local_row < 0 || local_col < 0) continue;
                // A(±Q) diagonal: E_a(k±Q) - E_i(k).
                matrix[static_cast<std::size_t>(local_row)
                       + static_cast<std::size_t>(local_col) * descriptor.lld()]
                    += qp.transition_ry(ik, i, options.nocc + a, opposite);
            }
        }
    }
}

fs::path energy_file(const InputParameters &options,
                     const std::string &spin_type, bool full)
{
    return fs::path(options.output_dir)
           / ("Excitation_Energy_" + std::string(full ? "full_" : "")
              + spin_type + ".dat");
}

fs::path amplitude_file(const InputParameters &options,
                        const std::string &spin_type,
                        const std::string &component,
                        int rank)
{
    return fs::path(options.output_dir)
           / ("Excitation_Amplitude_" + component + spin_type + "_"
              + std::to_string(rank) + ".dat");
}

fs::path bse_matrix_file(const InputParameters &options,
                         const std::string &matrix_name,
                         const std::string &spin_type,
                         int rank)
{
    return fs::path(options.output_dir)
           / ("BSE_" + matrix_name + "_" + spin_type + "_"
              + std::to_string(rank) + ".dat");
}

// out_bse_ab: each rank writes the elements of its block-cyclic part of the
// channel matrix A or B, with global pair indices, so that the files of all
// ranks together hold the full matrix. No data are gathered on one rank.
//   pair index p = ik * nocc * nvirt + i * nvirt + a  (0-based)
//   A(p,q) = delta_pq (e_a(k+Q) - e_i(k)) + c_H * Hartree(p,q) + c_W * screened(p,q)
//   B(p,q) = c_H * Hartree_B(p,q) + c_W * screened_B(p,q)
//   full BSE: [[A_Q, B_Q], [-B_Q^H, -conj(A_-Q)]] (X_Q, Y_-Q) = E (X_Q, Y_-Q)
void write_bse_matrix_local(const fs::path &file,
                            const std::string &matrix_name,
                            const std::string &spin_type,
                            const InteractionCoefficients &coefficients,
                            const std::vector<Complex> &bse_channel_matrix,
                            const librpa_int::ArrayDesc &descriptor,
                            const QuasiparticleBands &qp,
                            const InputParameters &options,
                            int rank, int nranks)
{
    const std::size_t bse_channel_local_size =
        static_cast<std::size_t>(descriptor.lld()) * descriptor.n_loc();
    if (bse_channel_matrix.size() != bse_channel_local_size)
        throw std::runtime_error("out_bse_ab: invalid local storage of BSE matrix "
                                 + matrix_name);

    std::ofstream output(file);
    if (!output) throw std::runtime_error("cannot write " + file.string());

    const long long local_element_count =
        static_cast<long long>(descriptor.m_loc()) * descriptor.n_loc();
    output << "# LibBSE BSE matrix " << matrix_name
           << ", spin channel " << spin_type << '\n'
           << "# dimension " << descriptor.m()
           << " nk " << qp.nk
           << " nocc " << options.nocc
           << " nvirt " << options.nvirt
           << " mpi_rank " << rank << " of " << nranks
           << " local_elements " << local_element_count << '\n'
           << "# pair index p = ik*nocc*nvirt + i*nvirt + a (0-based);"
              " i, a count the occupied and empty bands of the BSE window"
              " from the lowest\n"
           << "# kernel coefficients: hartree " << coefficients.hartree
           << " screened " << coefficients.screened << '\n';
    if (options.finite_q())
    {
        const char *left = matrix_name == "Aminus" ? "k-Q" : "k+Q";
        const char *right = matrix_name == "A" ? "k+Q" : "k-Q";
        output << "# hole k, row electron " << left << ", column electron " << right
               << " (see exciton_momentum.dat)\n";
    }
    else
        output << "# full BSE: [[A, B], [-conj(B), -conj(A)]]\n";
    output << "# columns: row col real imag (Ry)\n";
    output << std::scientific << std::setprecision(16);

    for (int local_column = 0; local_column < descriptor.n_loc(); ++local_column)
    {
        const int global_column = descriptor.indx_l2g_c(local_column);
        for (int local_row = 0; local_row < descriptor.m_loc(); ++local_row)
        {
            const int global_row = descriptor.indx_l2g_r(local_row);
            const std::size_t local_index =
                static_cast<std::size_t>(local_column) * descriptor.lld()
                + local_row;
            const Complex bse_matrix_element = bse_channel_matrix[local_index];
            output << global_row << ' ' << global_column << ' '
                   << bse_matrix_element.real() << ' '
                   << bse_matrix_element.imag() << '\n';
        }
    }
    output.close();
    if (!output) throw std::runtime_error("failed while writing " + file.string());
}

enum class ChannelBlock { A, Aminus, B };

void assemble_channel_matrix(
    std::vector<Complex> &matrix,
    const librpa_int::ArrayDesc &descriptor,
    const QuasiparticleBands &qp,
    const InputParameters &options,
    const InteractionCoefficients &coefficients,
    const std::vector<Complex> &hartree,
    const std::vector<Complex> &screened, ChannelBlock block = ChannelBlock::A)
{
    matrix.assign(static_cast<std::size_t>(descriptor.lld())
                      * descriptor.n_loc(),
                  Complex{});
    if (block != ChannelBlock::B)
        add_qp_diagonal(matrix, descriptor, qp, options, block == ChannelBlock::Aminus);
    if (coefficients.hartree != 0.0 && hartree.size() != matrix.size())
        throw std::runtime_error("missing Hartree matrix for BSE channel");
    if (coefficients.screened != 0.0 && screened.size() != matrix.size())
        throw std::runtime_error("missing screened matrix for BSE channel");
    for (std::size_t index = 0; index < matrix.size(); ++index)
    {
        if (coefficients.hartree != 0.0)
            matrix[index] += coefficients.hartree * hartree[index];
        if (coefficients.screened != 0.0)
            matrix[index] += coefficients.screened * screened[index];
    }
}

IpaSolution solve_ipa_tda(const QuasiparticleBands &qp,
                          const InputParameters &options, int nstates,
                          MPI_Comm comm)
{
    const int pair_dimension = options.nocc * options.nvirt;
    const int dimension = qp.nk * pair_dimension;
    std::vector<double> gaps(static_cast<std::size_t>(dimension));
    auto gaps_memory = libbse::watch_memory("bse_calculation.gaps", gaps);
    for (int ik = 0; ik < qp.nk; ++ik)
    {
        for (int i = 0; i < options.nocc; ++i)
            for (int a = 0; a < options.nvirt; ++a)
            {
                const int pair = ik * pair_dimension + i * options.nvirt + a;
                gaps[pair] = qp.transition_ry(ik, i, options.nocc + a);
            }
    }

    std::vector<int> indices(static_cast<std::size_t>(dimension));
    auto indices_memory = libbse::watch_memory("bse_calculation.indices", indices);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [&gaps](int left, int right) { return gaps[left] < gaps[right]; });

    IpaSolution result;
    auto result_memory = watch_memory("result", result);
    result.energies.resize(static_cast<std::size_t>(nstates));
    result.amplitudes = make_distributed_amplitudes(
        comm, dimension, nstates);
    for (int state = 0; state < nstates; ++state)
    {
        const int pair = indices[state];
        result.energies[state] = gaps[pair];
        if (pair >= result.amplitudes.first_pair
            && pair < result.amplitudes.first_pair
                           + result.amplitudes.local_pairs)
            result.amplitudes(
                state, pair - result.amplitudes.first_pair) = Complex(1.0);
    }
    return result;
}

} // namespace

void run_bse(const InputParameters &options,
             const std::shared_ptr<librpa_int::Dataset> &dataset,
             NodeSharedCoulomb *shared_cut_coulomb,
             NodeSharedCoefficients *shared_real_coefficients)
{
    ScopedTimer run_timer(global::profiler, "run_bse", "BSE calculation", dataset->comm_h.comm);
    int rank = 0;
    MPI_Comm_rank(dataset->comm_h.comm, &rank);
    int nranks = 1;
    MPI_Comm_size(dataset->comm_h.comm, &nranks);
    fs::create_directories(options.output_dir);

    if (options.finite_q() && (options.spectrum_only() || options.bse_solver == "lanczos"))
        throw std::invalid_argument("finite bse_q does not support vertical optical spectra");

    const auto momentum_path = fs::path(options.output_dir) / "exciton_momentum.dat";
    if (!options.finite_q() && fs::exists(momentum_path))
        throw std::invalid_argument("finite-Q output found, use a separate output_dir for Q=0");

    // Read quasiparticle bands from the dataset and report the gaps.
    QuasiparticleBands qp;
    auto qp_memory = watch_memory("qp", qp);
    {
        ScopedTimer timer(global::profiler, "read_qp_bands",
                          "Read quasiparticle bands", dataset->comm_h.comm);
        qp = read_qp_bands(options, *dataset);
        if (rank == 0)
        {
            std::cout << "BSE quasiparticle bands\n"
                      << "  selected core offset: " << qp.ncore << '\n'
                      << "  indirect gap (eV): "
                      << qp.indirect_gap_ry * PARAM.constants.ry_to_ev << '\n'
                      << "  direct gap (eV): "
                      << qp.direct_gap_ry * PARAM.constants.ry_to_ev << '\n' << '\n';
            if (options.finite_q())
            {
                const auto &q = qp.momentum.q();
                std::cout << "  Q-sector gap (eV): "
                          << qp.transition_gap_ry * PARAM.constants.ry_to_ev
                          << "\n  Finite Q: skipping vertical optical spectra.\n";
                std::ofstream map(momentum_path);
                if (!map) throw std::runtime_error("cannot write exciton_momentum.dat");
                map << std::setprecision(17) << "# Q (fractional) "
                    << q[0] << ' ' << q[1] << ' ' << q[2]
                    << "\n# hole k, electron k+Q"
                    << (options.solve_full() ? ", electron k-Q" : "")
                    << " (zero-based BSE grid indices)\n";
                for (int k = 0; k < qp.nk; ++k)
                {
                    map << k << ' ' << qp.momentum.plus(k);
                    if (options.solve_full()) map << ' ' << qp.momentum.minus(k);
                    map << '\n';
                }
            }
        }

    }

    // Apply the band gauge once, before either Hamiltonian construction or a
    // spectrum-only restart.  Keep the phases so a separately supplied
    // same-grid velocity matrix can be transformed covariantly as well.
    std::vector<Complex> band_gauge_phases;
    auto gauge_memory = watch_memory("band_gauge_phases", band_gauge_phases);
    {
        ScopedTimer timer(global::profiler, "wavefunction_gauge", "Apply wavefunction gauge", dataset->comm_h.comm);
        band_gauge_phases = apply_wavefunction_gauge(*dataset, options, qp);
    }

    const int dimension = qp.nk * options.nocc * options.nvirt;
    const int nstates = options.bse_nstates < 0 ? dimension : options.bse_nstates;
    if (nstates > dimension)
        throw std::invalid_argument(
            "number of requested states exceeds the BSE dimension");

    //already have the velocity matrix in MO representation, just need to read it and calculate the spectrum
    if (options.spectrum_only())
    {

        FineVelocityMo velocity;
        auto velocity_memory = watch_memory("velocity", velocity);
        {
            if (rank == 0)
            {
                std::cout << "Preparing fine-grid velocity_mo for velocity gauge...\n";
            }
            ScopedTimer timer(global::profiler, "prepare_velocity_mo",
                              "Prepare fine-grid velocity_mo", dataset->comm_h.comm);
            velocity = prepare_fine_velocity_mo(options, qp, dataset, band_gauge_phases);
        }

        for (const std::string &spin_type : options.bse_spin_types)
        {
            if (options.solve_tda())
            {
                ChannelSolution channel;
                auto channel_memory = watch_memory("channel", channel);
                channel.spin_type = spin_type;
                {
                    ScopedTimer timer(global::profiler, "read_tda_eigenstates",
                                      "Read TDA eigenstates", dataset->comm_h.comm);
                    if (rank == 0)
                    {
                        channel.energies = read_energies(
                            energy_file(options, spin_type, false), nstates);
                    }
                }
                {
                    ScopedTimer timer(global::profiler,
                                      "read_tda_amplitudes",
                                      "Read distributed TDA amplitudes", dataset->comm_h.comm);
                    channel.amplitudes_x = read_distributed_amplitudes(
                        amplitude_file(options, spin_type, "", rank),
                        dataset->comm_h.comm, dimension, nstates);
                }
                {
                    ScopedTimer timer(global::profiler, "tda_spectrum",
                                      "Calculate TDA velocity-gauge spectrum", dataset->comm_h.comm);
                    write_velocity_gauge_outputs(
                        options, *dataset, velocity, channel.energies,
                        channel.amplitudes_x, nullptr, spin_type, "tda");
                }

            }
            if (options.solve_full())
            {
                ChannelSolution channel;
                auto channel_memory = watch_memory("channel", channel);
                channel.spin_type = spin_type;
                {
                    ScopedTimer timer(global::profiler, "read_full_eigenstates",
                                      "Read full-BSE eigenstates", dataset->comm_h.comm);
                    if (rank == 0)
                    {
                        channel.energies = read_energies(
                            energy_file(options, spin_type, true), nstates);
                    }
                }
                {
                    ScopedTimer timer(global::profiler,
                                      "read_full_amplitudes",
                                      "Read distributed full-BSE amplitudes", dataset->comm_h.comm);
                    channel.amplitudes_x = read_distributed_amplitudes(
                        amplitude_file(options, spin_type, "full_X_", rank),
                        dataset->comm_h.comm, dimension, nstates);
                    channel.amplitudes_y = read_distributed_amplitudes(
                        amplitude_file(options, spin_type, "full_Y_", rank),
                        dataset->comm_h.comm, dimension, nstates);
                }
                {
                    ScopedTimer timer(global::profiler, "full_spectrum",
                                      "Calculate full-BSE velocity-gauge spectrum", dataset->comm_h.comm);
                    write_velocity_gauge_outputs(
                        options, *dataset, velocity, channel.energies,
                        channel.amplitudes_x, &channel.amplitudes_y,
                        spin_type, "full");
                }

            }
        }
        return;
    }

    // ipa calculation
    if (options.ipa_only())
    {
        if (rank == 0)
            std::cout << "Independent particle approximation: "
                         "building sorted transition states directly...\n";
        ChannelSolution channel;
        auto channel_memory = watch_memory("channel", channel);
        channel.spin_type = "ipa";
        {
            ScopedTimer timer(global::profiler, "solve_ipa",
                              "Build independent-particle TDA states", dataset->comm_h.comm);
            auto solution = solve_ipa_tda(
                qp, options, nstates, dataset->comm_h.comm);
            channel.energies = std::move(solution.energies);
            channel.amplitudes_x = std::move(solution.amplitudes);
        }

        {
            ScopedTimer timer(global::profiler, "write_tda_results",
                              "Write TDA eigenstates", dataset->comm_h.comm);
            if (rank == 0)
            {
                write_energies(energy_file(options, "ipa", false),
                               channel.energies);
            }
        }
        if (options.out_bse_eigenvectors)
        {
            ScopedTimer timer(global::profiler,
                              "write_tda_amplitudes",
                              "Write distributed TDA amplitudes", dataset->comm_h.comm);
            write_distributed_amplitudes(
                amplitude_file(options, "ipa", "", rank),
                channel.amplitudes_x);
        }

        if (options.finite_q()) return;
        if (rank == 0)
            std::cout << "Preparing fine-grid velocity_mo for velocity gauge...\n";
        FineVelocityMo velocity;
        auto velocity_memory = watch_memory("velocity", velocity);
        {
            ScopedTimer timer(global::profiler, "prepare_velocity_mo",
                              "Prepare fine-grid velocity_mo", dataset->comm_h.comm);
            velocity = prepare_fine_velocity_mo(
                options, qp, dataset, band_gauge_phases);
        }

        {
            ScopedTimer timer(global::profiler, "tda_spectrum",
                              "Calculate TDA velocity-gauge spectrum", dataset->comm_h.comm);
            write_velocity_gauge_outputs(
                options, *dataset, velocity, channel.energies,
                channel.amplitudes_x, nullptr, "ipa", "tda");
        }

        return;
    }

    //full and tda calculation
    // 1. Transform the cut Coulomb interaction from q to R space (FT_Vq convention).
    const bool distinct_opposite = options.solve_full() && !qp.momentum.self_inverse();
    using Scope = MolecularLri::MomentumScope;
    MolecularLri molecular(*dataset, options, qp, distinct_opposite ? Scope::paired : Scope::single);
    // The reader may have left the cut Coulomb V(q) in a node-shared store.
    // Only the shared-interaction mode reads it there; every other path
    // takes it from dataset->vq_cut, one copy per rank.
    const bool cut_coulomb_in_shared_store =
        shared_cut_coulomb != nullptr && shared_cut_coulomb->allocated();
    if (cut_coulomb_in_shared_store && !molecular.shares_interactions())
    {
        shared_cut_coulomb->copy_to_blocks(dataset->vq_cut);
        shared_cut_coulomb->release();
    }
    // The reader may have left the real RI tensors in a node-shared store.
    // Only the shared kernel's own AO->MO transform reads them there; chi0
    // screening and every other path take them from dataset->cs_data, one
    // copy per rank.
    if (shared_real_coefficients != nullptr && shared_real_coefficients->allocated())
    {
        if (molecular.transforms_real_coefficients() && !options.screens_with_chi0())
        {
            molecular.set_shared_coefficients(shared_real_coefficients);
        }
        else
        {
            shared_real_coefficients->copy_to_coefficients(dataset->cs_data);
            shared_real_coefficients->release();
        }
    }
    // The blocks V_IJ(q) seen by the shared-interaction mode.
    std::vector<CoulombBlockView> cut_coulomb_views;
    if (molecular.shares_interactions())
    {
        if (cut_coulomb_in_shared_store)
            cut_coulomb_views = shared_cut_coulomb->list_blocks();
        else
            cut_coulomb_views = list_coulomb_blocks(dataset->vq_cut);
    }
    TensorMap<Complex> bare;
    auto bare_memory = watch_memory("bare", bare);
    {
        ScopedTimer timer(global::profiler, "transform_bare_coulomb",
                          "Transform bare Coulomb q to R", dataset->comm_h.comm);
        if (molecular.shares_interactions())
        {
            if (options.requires_hartree())
            {
                auto v = LibRPA_API::build_bare_coulomb_q(
                    *dataset, cut_coulomb_views, qp.momentum.q());
                if (!v.empty())
                    molecular.set_hartree_coulomb_q(std::move(v));
                else
                {
                    // Q between SCF mesh points: compute only this node rank's
                    // rows. The shared cell store centres the periodic images.
                    const LibRPA_API::BareCoulombCellTransform transform(*dataset, cut_coulomb_views);
                    for (int i : molecular.local_i_atoms())
                    {
                        if (!molecular.owns_cell_row(i)) continue;
                        for (int j : molecular.local_j_atoms())
                            for (const auto &r : dataset->pbc.Rlist)
                            {
                                const Cell cell{r.x, r.y, r.z};
                                RI::Tensor<Complex> block({dataset->basis_aux[i], dataset->basis_aux[j]});
                                transform.add_cell_block(i, j, cell, block);
                                bare[i][{j, cell}] = std::move(block);
                            }
                    }
                }
            }
            if (options.screened_format != "librpa_wc")
            {
                MemoryTracker::instance().checkpoint();
                cut_coulomb_views.clear();
                dataset->vq_cut.clear();
                if (cut_coulomb_in_shared_store) shared_cut_coulomb->release();
            }
        }
        else
        {
            bare = LibRPA_API::build_bare_coulomb(*dataset);
        }
    }
    Chi0Screening dielectric(options, *dataset);
    // 2. Every reader returns full W(R) on the coarse GW cell. Chi0 readers
    // first screen complete q-space matrices; only the legacy Wc reader adds V.
    if (rank == 0 && options.requires_screened())
        std::cout << "Reading screened interaction, format as " << options.screened_format << "...\n";
    TensorMap<Complex> screened;
    bool used_full_v_for_w = false;
    auto screened_memory = watch_memory("screened", screened);
    // BvK period of W(R). Only the built-in chi0 path can use a W grid coarser
    // than the SCF k grid; every file reader returns W on the SCF BvK cell.
    std::array<int, 3> screened_period = dataset->pbc.period_array;
    // Channels without a screened kernel should not require W files merely
    // because the common setup also serves screened BSE calculations.
    if (options.requires_screened())
    {
        ScopedTimer timer(global::profiler, "read_screened_interaction",
                          "Read and construct screened interaction", dataset->comm_h.comm);
        if (options.screened_format == "fhi_aims_w"
            || options.screened_format == "fhi_aims_chi0")
        {
            screened = read_aims_screened_interaction(
                options, *dataset, molecular.local_i_atoms(),
                molecular.local_j_atoms(), &dielectric,
                molecular.shares_interactions() ? &molecular.interaction_ownership()
                                                : nullptr);
        }
        else if (options.screened_format == "full_w_binary")
        {
            screened = read_full_w_binary(options, *dataset,
                molecular.local_i_atoms(), molecular.local_j_atoms());
        }
        else if (options.screened_format == "librpa_chi0")
        {
            screened = read_librpa_chi0(
                options, *dataset, molecular.local_i_atoms(),
                molecular.local_j_atoms(), &dielectric);
        }
        else if (options.builds_chi0())
        {
            // chi0 from the SCF-grid KS states and RI coefficients, then W on
            // the requested coarse q grid; no screening files are read.
            screened = build_libbse_chi0_screened_interaction(
                options, *dataset, molecular.local_i_atoms(),
                molecular.local_j_atoms(), dielectric, screened_period);
        }
        else
        {
            if (options.bse_2d_full_v_for_w)
            {
                if (dataset->vq.empty())
                    throw std::runtime_error(
                        "bse_2d_full_v_for_w requires untruncated coulomb_mat* files in input_dir");
                if (rank == 0)
                    std::cout << "Transforming full 2D Ewald Coulomb (vq_full) from q to R for W = V_full + Wc...\n";
                TensorMap<Complex> bare_full = LibRPA_API::build_bare_full_coulomb(*dataset);
                screened = read_screened_interaction(
                    options, bare_full, dataset->pbc.Rlist.size(),
                    molecular.local_i_atoms(), molecular.local_j_atoms());
                used_full_v_for_w = true;
            }
            else if (molecular.shares_interactions())
            {
                // Each Wc file is read by one rank of the node, which adds
                // V(R) of that cell from V(q); V(q) is dropped afterwards.
                const LibRPA_API::BareCoulombCellTransform bare_cell_transform(
                    *dataset, cut_coulomb_views);
                screened = read_screened_interaction(
                    options, bare, dataset->pbc.Rlist.size(),
                    molecular.local_i_atoms(), molecular.local_j_atoms(),
                    &molecular.interaction_ownership(), &bare_cell_transform);
            }
            else
            {
                screened = read_screened_interaction(
                    options, bare, dataset->pbc.Rlist.size(),
                    molecular.local_i_atoms(), molecular.local_j_atoms());
            }
        }
    }
    if (molecular.shares_interactions())
    {
        MemoryTracker::instance().checkpoint();
        cut_coulomb_views.clear();
        dataset->vq_cut.clear();
        if (cut_coulomb_in_shared_store) shared_cut_coulomb->release();
    }

    //3. Convert the LibRPA RI coefficients for the BSE contractions.
    if (rank == 0)
        std::cout << "Converting LibRPA Cs tensors for complex LibRI contractions...\n";
    TensorMap<Complex> coefficients;
    auto coefficients_memory = watch_memory("coefficients", coefficients);
    {
        ScopedTimer timer(global::profiler, "convert_ri_coefficients",
                          "Convert RI coefficients for LibRI", dataset->comm_h.comm);
        // The shared kernel transforms LibRPA's real tensors itself (see
        // MolecularLri::fill_kernel_coefficients_from_real), so the complex
        // copy for LibRI is only made for the other kernels.
        if (!molecular.transforms_real_coefficients())
            coefficients = convert_lri_coefficients(*dataset);
    }

    //4. Remap the interactions to the nearest BvK cells.

    {
        ScopedTimer timer(global::profiler, "remap_bvk_cells",
                          "Remap interactions to nearest BvK cells", dataset->comm_h.comm);
        remap_to_nearest_bvk_cell(coefficients, *dataset);
        remap_to_nearest_bvk_cell(bare, *dataset);
        if (molecular.shares_interactions())
        {
            // The node-shared W(R) store wraps every cell into the centred
            // BvK cell (as LibRI does after this remap), so no remap is needed.
        }
        else if (screened_period == dataset->pbc.period_array)
        {
            remap_to_nearest_bvk_cell(screened, *dataset);
        }
        else
        {
            // W(R) is periodic on its own, smaller BvK cell.
            remap_to_nearest_bvk_cell(screened, *dataset, screened_period);
        }
    }
    molecular.set_screened_period(screened_period);
    if (options.bse_2d_lr_correction && options.requires_screened())
    {
        ScopedTimer timer(global::profiler, "prepare_2d_lr",
                          "Prepare 2D long-range screened Coulomb separation", dataset->comm_h.comm);
        molecular.prepare_2d_lr(bare, screened, used_full_v_for_w);
    }
    if (options.bse_3d_lr_correction && options.requires_screened())
    {
        ScopedTimer timer(global::profiler, "prepare_3d_lr",
                          "Prepare 3D long-range screened Coulomb separation", dataset->comm_h.comm);
        molecular.prepare_3d_lr(bare, screened);
    }

    //5. Initialize the LibRI BSE contractions and construct the Hartree and screened contributions.
    if (rank == 0)
        std::cout << "Initializing external LibRI RI::LR...\n";
    {
        ScopedTimer timer(global::profiler, "initialize_libri",
                          "Initialize LibRI BSE contractions", dataset->comm_h.comm);
        molecular.initialize(coefficients, bare, screened);
    }

    librpa_int::ArrayDesc descriptor(dataset->blacs_h);
    // 72 and not 64: for a dimension 2^p on a grid with a power of two of rows, blocks of 64 give
    // local columns that lie a multiple of 128 KiB apart and compete for the same cache sets.
    const int block_size = dimension > 1000 ? 72 : (dimension > 500 ? 32 : 1);
    if (descriptor.init(dimension, dimension, block_size, block_size, 0, 0) != 0)
        throw std::runtime_error("failed to initialize BSE BLACS descriptor");
    const std::size_t local_size = static_cast<std::size_t>(descriptor.lld())
                                   * descriptor.n_loc();

    std::vector<Complex> hartree_a;
    auto hartree_a_memory = libbse::watch_memory("bse_calculation.hartree_a", hartree_a);
    std::vector<Complex> screened_a;
    auto screened_a_memory = libbse::watch_memory("bse_calculation.screened_a", screened_a);
    std::vector<Complex> hartree_b;
    auto hartree_b_memory = libbse::watch_memory("bse_calculation.hartree_b", hartree_b);
    std::vector<Complex> screened_b;
    auto screened_b_memory = libbse::watch_memory("bse_calculation.screened_b", screened_b);
    // One TDA channel on the shared-kernel path: the kernels go straight into
    // the channel matrix, so no separate Hartree and screened matrices (one
    // matrix each) are held:
    //   A = c_H K^H + (E_c - E_v) delta + c_W K^W
    // Every element gets the same terms in the same order as in
    // assemble_channel_matrix (c_H = 2 and c_W = -1 scale exactly).
    const bool tda_assemble_in_place =
        options.solve_tda() && !options.solve_full() && options.bse_memory_optimized
        && options.bse_spin_types.size() == 1 && options.bse_plasma_energy_ev <= 0.
        && molecular.uses_shared_kernel();
    std::vector<Complex> tda_channel_matrix;
    auto tda_channel_matrix_memory = watch_memory("tda_channel_matrix", tda_channel_matrix);
    if (tda_assemble_in_place)
    {
        if (rank == 0)
            std::cout << "TDA matrix: the Hartree and screened kernels are added in place "
                         "(no separate kernel matrices)\n";
        const InteractionCoefficients tda_channel_coefficients =
            interaction_coefficients(options.bse_spin_types.front());
        tda_channel_matrix.assign(local_size, Complex{});
        if (options.requires_hartree())
        {
            if (tda_channel_coefficients.hartree != 0.0)
            {
                ScopedTimer timer(global::profiler, "hartree_a", "LibRI Hartree A",
                                  dataset->comm_h.comm);
                molecular.add_hartree_a(tda_channel_matrix, descriptor,
                                        tda_channel_coefficients.hartree);
            }
            // The only Hartree kernel of this run: V(Q) is not held during
            // the screened kernel.
            molecular.release_hartree_coulomb();
        }
        add_qp_diagonal(tda_channel_matrix, descriptor, qp, options);
        if (options.requires_screened() && tda_channel_coefficients.screened != 0.0)
        {
            ScopedTimer timer(global::profiler, "screened_a", "LibRI screened A",
                              dataset->comm_h.comm);
            molecular.add_screened_a(tda_channel_matrix, descriptor,
                                     tda_channel_coefficients.screened);
        }
    }
    if (!tda_assemble_in_place && options.requires_hartree())
    {
        hartree_a.assign(local_size, Complex{});
        {
            ScopedTimer timer(global::profiler, "hartree_a", "LibRI Hartree A", dataset->comm_h.comm);
            molecular.add_hartree_a(hartree_a, descriptor, 1.0);
        }
        // TDA only: this was the last Hartree kernel, so V(Q) of the
        // shared-interaction mode is not held during the screened kernel.
        if (!options.solve_full())
            molecular.release_hartree_coulomb();

    }
    if (!tda_assemble_in_place && options.requires_screened())
    {
        screened_a.assign(local_size, Complex{});
        {
            ScopedTimer timer(global::profiler, "screened_a", "LibRI screened A", dataset->comm_h.comm);
            molecular.add_screened_a(screened_a, descriptor, 1.0);
        }

    }
    // Construct the B contributions only if the full BSE is requested, since they are not needed for TDA.
    if (options.solve_full() && options.requires_hartree())
    {
        hartree_b.assign(local_size, Complex{});
        {
            ScopedTimer timer(global::profiler, "hartree_b", "LibRI Hartree B", dataset->comm_h.comm);
            molecular.add_hartree_b(hartree_b, descriptor, 1.0);
        }
        if (!distinct_opposite) molecular.release_hartree_coulomb();

    }
    if (options.solve_full() && options.requires_screened())
    {
        screened_b.assign(local_size, Complex{});
        {
            ScopedTimer timer(global::profiler, "screened_b", "LibRI screened B", dataset->comm_h.comm);
            molecular.add_screened_b(screened_b, descriptor, 1.0);
        }

    }
    // The antiresonant block needs A(-Q). Reuse the AO-to-MO transform
    // and the same interactions. The lower-left block follows from B(Q)^H.
    std::vector<Complex> hartree_minus, screened_minus;
    auto hartree_minus_memory = watch_memory("bse_calculation.hartree_minus", hartree_minus);
    auto screened_minus_memory = watch_memory("bse_calculation.screened_minus", screened_minus);
    if (distinct_opposite)
    {
        ScopedTimer timer(global::profiler, "opposite_a", "LibRI A at -Q", dataset->comm_h.comm);
        auto opposite = qp.momentum.q();
        for (auto &component : opposite) component = -component;
        molecular.set_momentum(opposite);
        if (options.requires_hartree())
        {
            hartree_minus.assign(local_size, Complex{});
            molecular.add_hartree_a(hartree_minus, descriptor, 1.);
            molecular.release_hartree_coulomb();
        }
        if (options.requires_screened())
        {
            screened_minus.assign(local_size, Complex{});
            molecular.add_screened_a(screened_minus, descriptor, 1.);
        }
    }
    molecular.release_interactions();
    // A failed A(Q) check can stop the first TDA channel even in "both" mode.
    // Export all requested blocks first, reusing one rank-local buffer and the
    // existing RI kernels. Release the buffer before the checks and solves.
    if (options.out_bse_ab)
    {
        ScopedTimer timer(global::profiler, "write_bse_ab_matrices",
                          "Write BSE matrices (out_bse_ab)", dataset->comm_h.comm);
        std::vector<Complex> block;
        auto block_memory = watch_memory("bse_calculation.output_block", block);
        for (const auto &spin : options.bse_spin_types)
        {
            const auto coefficients = interaction_coefficients(spin);
            const auto write = [&](const char *name, const std::vector<Complex> &matrix) {
                write_bse_matrix_local(bse_matrix_file(options, name, spin, rank), name,
                                       spin, coefficients, matrix, descriptor, qp,
                                       options, rank, nranks);
            };
            if (tda_assemble_in_place)
            {
                write("A", tda_channel_matrix);
                continue;
            }
            assemble_channel_matrix(block, descriptor, qp, options, coefficients,
                                    hartree_a, screened_a);
            write("A", block);
            if (!options.solve_full()) continue;
            if (options.finite_q())
            {
                if (distinct_opposite)
                    assemble_channel_matrix(block, descriptor, qp, options, coefficients,
                                            hartree_minus, screened_minus, ChannelBlock::Aminus);
                write("Aminus", block);
            }
            assemble_channel_matrix(block, descriptor, qp, options, coefficients,
                                    hartree_b, screened_b, ChannelBlock::B);
            write("B", block);
        }
    }
    //6. Assemble the channel matrices, check their symmetry, and diagonalize them with ELPA.
    const auto validate_a = [&](const std::vector<Complex> &matrix, const char *name) {
        const auto check = check_hermitian(matrix, descriptor, PARAM.constants.matrix_symmetry_threshold);
        if (options.finite_q() && !check.passed)
        {
            std::string reason = std::string("finite-Q ") + name + " is not Hermitian";
            if (!options.bse_w_boundary_average)
                reason += ". For interpolation from even grids try bse_w_boundary_average true";
            throw std::runtime_error(reason);
        }
    };
    std::vector<ChannelSolution> tda_solutions;
    auto tda_solutions_memory = watch_memory("tda_solutions", tda_solutions);
    std::vector<ChannelSolution> full_solutions;
    auto full_solutions_memory = watch_memory("full_solutions", full_solutions);
    if (options.solve_tda())
    {
        for (const std::string &spin_type : options.bse_spin_types)
        {
            const auto channel_coefficients =
                interaction_coefficients(spin_type);
            std::vector<Complex> matrix;
            auto matrix_memory = watch_memory("matrix", matrix);
            {
                ScopedTimer timer(global::profiler, "assemble_tda_matrix",
                                  "Assemble channel TDA matrix", dataset->comm_h.comm);
                if (tda_assemble_in_place)
                    matrix.swap(tda_channel_matrix);
                else
                    assemble_channel_matrix(
                        matrix, descriptor, qp, options, channel_coefficients,
                        hartree_a, screened_a);
            }
            if (options.bse_memory_optimized && !options.solve_full()
                && options.bse_spin_types.size()==1 && options.bse_plasma_energy_ev<=0.)
            {
                std::vector<Complex>().swap(hartree_a);
                std::vector<Complex>().swap(screened_a);
            }
            {
                ScopedTimer timer(global::profiler, "check_tda_a_matrix",
                                  "Check TDA A-matrix Hermiticity", dataset->comm_h.comm);
                validate_a(matrix, "A(Q)");
            }

            if (options.bse_solver == "lanczos")
            {
                // Optical spectrum from matrix-vector products; no eigenstates.
                FineVelocityMo velocity;
                auto velocity_memory = watch_memory("velocity", velocity);
                {
                    ScopedTimer timer(global::profiler, "prepare_velocity_mo",
                                      "Prepare fine-grid velocity_mo", dataset->comm_h.comm);
                    velocity = prepare_fine_velocity_mo(options, qp, dataset, band_gauge_phases);
                }
                {
                    ScopedTimer timer(global::profiler, "tda_spectrum_lanczos",
                                      "TDA optics with Lanczos", dataset->comm_h.comm);
                    write_tda_lanczos_outputs(options, *dataset, velocity, matrix, descriptor,
                                              spin_type);
                }
                continue;
            }

            if (rank == 0)
                std::cout << "Diagonalizing " << spin_type
                          << " TDA matrix with ELPA...\n";
            EigenSolution solution;
            auto solution_memory = watch_memory("solution", solution);
            {
                ScopedTimer timer(global::profiler, "solve_tda_elpa",
                                  "Diagonalize TDA matrix with ELPA", dataset->comm_h.comm);
                solution = solve_tda_elpa(
                    matrix, descriptor, options.bse_nstates);
            }

            if (options.bse_plasma_energy_ev > 0 && channel_coefficients.screened != 0.)
            {
                ScopedTimer effective_timer(global::profiler, "effective_bse", "One-shot effective BSE", dataset->comm_h.comm);
                // Match the reference aims one-shot prescription: Eb=Eg-E_static.
                // Eg is the smallest DIRECT transition on the actual BSE QP grid,
                // not Si's indirect gap. The kernel targets the lowest static
                // exciton in this spin channel; higher levels share that kernel.
                const auto static_energies = solution.energies_ry;
                const double binding_ev = (qp.direct_gap_ry - static_energies.front())
                                          * PARAM.constants.ry_to_ev;
                if (binding_ev < 0.)
                    throw std::runtime_error("lowest static exciton is unbound: effective BSE requires Eb >= 0");
                auto effective_w = dielectric.effective(binding_ev,
                    molecular.local_i_atoms(), molecular.local_j_atoms());
                if (screened_period == dataset->pbc.period_array)
                {
                    remap_to_nearest_bvk_cell(effective_w, *dataset);
                }
                else
                {
                    remap_to_nearest_bvk_cell(effective_w, *dataset, screened_period);
                }
                molecular.replace_screened(effective_w);
                std::vector<Complex> effective_a(local_size, Complex{});
                auto effective_memory = watch_memory("effective_A", effective_a);
                molecular.add_screened_a(effective_a, descriptor, 1.0);
                molecular.release_interactions();
                assemble_channel_matrix(matrix, descriptor, qp, options,
                    channel_coefficients, hartree_a, effective_a);
                check_hermitian(matrix, descriptor, PARAM.constants.matrix_symmetry_threshold);
                // The written A is the one whose eigenvalues are reported:
                // here the effective (dynamical) kernel replaces the static A.
                if (options.out_bse_ab)
                    write_bse_matrix_local(
                        bse_matrix_file(options, "A", spin_type, rank), "A",
                        spin_type, channel_coefficients, matrix, descriptor, qp,
                        options, rank, nranks);
                solution = solve_tda_elpa(matrix, descriptor, options.bse_nstates);
                if(rank == 0)
                {
                    const auto static_file = fs::path(options.output_dir) / ("static_excitation_" + spin_type + ".dat");
                    write_energies(static_file, static_energies);
                    std::ofstream comparison(fs::path(options.output_dir) / ("dynamical_" + spin_type + ".dat"));
                    comparison << std::setprecision(16)
                        << "# One-shot spectral effective BSE; all energies in eV\n"
                        << "# plasma " << options.bse_plasma_energy_ev << "\n"
                        << "# direct_QP_gap " << qp.direct_gap_ry * PARAM.constants.ry_to_ev << "\n"
                        << "# binding_used " << binding_ev << "\n"
                        << "# state static effective shift\n";
                    for(std::size_t i=0;i<static_energies.size();++i)
                        comparison << i+1 << ' ' << static_energies[i]*PARAM.constants.ry_to_ev << ' '
                            << solution.energies_ry[i]*PARAM.constants.ry_to_ev << ' '
                            << (solution.energies_ry[i]-static_energies[i])*PARAM.constants.ry_to_ev << '\n';
                    std::cout << "Effective BSE: plasma = " << options.bse_plasma_energy_ev
                              << " eV, binding from static lowest " << spin_type << " = " << binding_ev << " eV\n";
                }
            }
            if (options.bse_memory_optimized)
                std::vector<Complex>().swap(matrix);
            if (options.bse_memory_optimized && !options.out_bse_eigenvectors)
            {
                {
                    ScopedTimer timer(global::profiler, "write_tda_results",
                                      "Write TDA eigenstates", dataset->comm_h.comm);
                    if (rank==0)
                    {
                        write_energies(energy_file(options, spin_type, false), solution.energies_ry);
                        std::cout << std::setprecision(10) << spin_type
                                  << " TDA lowest excitation (eV): "
                                  << solution.energies_ry.front()*PARAM.constants.ry_to_ev << '\n'
                                  << spin_type << " TDA binding energy (eV): "
                                  << (qp.transition_gap_ry-solution.energies_ry.front())*PARAM.constants.ry_to_ev << '\n';
                    }
                }
                if (options.finite_q()) continue;
                FineVelocityMo velocity;
                auto velocity_memory = watch_memory("velocity", velocity);
                {
                    ScopedTimer timer(global::profiler, "prepare_velocity_mo", "Prepare fine-grid velocity_mo", dataset->comm_h.comm);
                    velocity = prepare_fine_velocity_mo(options, qp, dataset, band_gauge_phases);
                }
                {
                    ScopedTimer timer(global::profiler, "tda_spectrum_block_cyclic",
                                      "TDA optics on block-cyclic eigenvectors", dataset->comm_h.comm);
                    write_tda_block_cyclic_outputs(options, *dataset, velocity,
                        solution.energies_ry, solution.vectors_local, descriptor, spin_type);
                }

                continue;
            }
            //7. Redistribute the eigenvectors to the BSE grid and write the results to disk.
            ChannelSolution channel;
            auto channel_memory = watch_memory("channel", channel);
            channel.spin_type = spin_type;
            channel.energies = solution.energies_ry;
            {
                ScopedTimer timer(global::profiler,
                                  "redistribute_tda_eigenvectors",
                                  "Redistribute TDA eigenvectors", dataset->comm_h.comm);
                channel.amplitudes_x = redistribute_amplitudes(
                    dataset->comm_h.comm, solution.vectors_local, descriptor,
                    0, 0, dimension, nstates);
            }
            {
                ScopedTimer timer(global::profiler, "write_tda_results",
                                  "Write TDA eigenstates", dataset->comm_h.comm);
                if (rank == 0)
                {
                    write_energies(energy_file(options, spin_type, false),
                                   channel.energies);
                    std::cout << std::setprecision(10)
                              << spin_type << " TDA lowest excitation (eV): "
                              << channel.energies.front()
                                     * PARAM.constants.ry_to_ev << '\n'
                              << spin_type << " TDA binding energy (eV): "
                              << (qp.transition_gap_ry - channel.energies.front())
                                     * PARAM.constants.ry_to_ev << '\n';
                }
            }
            if (options.out_bse_eigenvectors)
            {
                ScopedTimer timer(global::profiler,
                                  "write_tda_amplitudes",
                                  "Write distributed TDA amplitudes", dataset->comm_h.comm);
                write_distributed_amplitudes(
                    amplitude_file(options, spin_type, "", rank),
                    channel.amplitudes_x);
            }

            if (!options.finite_q()) tda_solutions.push_back(std::move(channel));
        }
    }
    // full BSE calculation
    if (options.solve_full())
    {
        librpa_int::ArrayDesc full_descriptor(dataset->blacs_h);
        if (full_descriptor.init(2 * dimension, 2 * dimension,
                                 block_size, block_size, 0, 0) != 0)
            throw std::runtime_error(
                "failed to initialize full-BSE BLACS descriptor");

        for (const std::string &spin_type : options.bse_spin_types)
        {
            const auto channel_coefficients =
                interaction_coefficients(spin_type);
            std::vector<Complex> matrix_a;
            auto matrix_a_memory = watch_memory("matrix_a", matrix_a);
            std::vector<Complex> matrix_b;
            auto matrix_b_memory = libbse::watch_memory("bse_calculation.matrix_b", matrix_b);
            std::vector<Complex> matrix_minus;
            auto minus_memory = watch_memory("bse_calculation.matrix_minus", matrix_minus);
            {
                ScopedTimer timer(global::profiler, "assemble_full_a_matrix",
                                  "Assemble channel full-BSE A matrix", dataset->comm_h.comm);
                assemble_channel_matrix(
                    matrix_a, descriptor, qp, options, channel_coefficients,
                    hartree_a, screened_a);
            }
            {
                ScopedTimer timer(global::profiler, "check_full_a_matrix",
                                  "Check full-BSE A-matrix Hermiticity", dataset->comm_h.comm);
                validate_a(matrix_a, "A(Q)");
            }
            if (distinct_opposite)
            {
                assemble_channel_matrix(matrix_minus, descriptor, qp, options, channel_coefficients,
                                        hartree_minus, screened_minus, ChannelBlock::Aminus);
                validate_a(matrix_minus, "A(-Q)");
            }
            else if (options.finite_q())
                matrix_minus = matrix_a;

            {
                ScopedTimer timer(global::profiler, "assemble_full_b_matrix",
                                  "Assemble channel full-BSE B matrix", dataset->comm_h.comm);
                assemble_channel_matrix(matrix_b, descriptor, qp, options, channel_coefficients,
                                        hartree_b, screened_b, ChannelBlock::B);
            }
            // B(Q) = B(-Q)^T. Only a self-inverse Q permits this single-block check.
            if (qp.momentum.self_inverse())
            {
                ScopedTimer timer(global::profiler, "check_full_b_matrix",
                                  "Check full-BSE B-matrix symmetry", dataset->comm_h.comm);
                check_symmetric(
                    matrix_b, descriptor,
                    PARAM.constants.matrix_symmetry_threshold);
            }

            if (rank == 0)
                std::cout << "Diagonalizing " << spin_type
                          << " full BSE Hamiltonian with ELPA...\n";
            EigenSolution solution;
            auto solution_memory = watch_memory("solution", solution);
            {
                ScopedTimer timer(global::profiler, "solve_full_elpa",
                                  "Solve full BSE with ELPA", dataset->comm_h.comm);
                if (options.finite_q())
                    solution = solve_full_finite_q_elpa(
                        matrix_a, matrix_minus, matrix_b, descriptor, full_descriptor, nstates);
                else
                    solution = solve_full_elpa(
                        matrix_a, matrix_b, descriptor, full_descriptor, nstates);
            }

            ChannelSolution channel;
            auto channel_memory = watch_memory("channel", channel);
            channel.spin_type = spin_type;
            channel.energies = solution.energies_ry;
            if (!options.finite_q() || options.out_bse_eigenvectors)
            {
                ScopedTimer timer(global::profiler,
                                  "redistribute_full_eigenvectors",
                                  "Redistribute full-BSE eigenvectors", dataset->comm_h.comm);
                channel.amplitudes_x = redistribute_amplitudes(
                    dataset->comm_h.comm, solution.vectors_local,
                    full_descriptor, 0, dimension, dimension, nstates);
                channel.amplitudes_y = redistribute_amplitudes(
                    dataset->comm_h.comm, solution.vectors_local,
                    full_descriptor, dimension, dimension,
                    dimension, nstates);
            }
            {
                ScopedTimer timer(global::profiler, "write_full_results",
                                  "Write full-BSE eigenstates", dataset->comm_h.comm);
                if (rank == 0)
                {
                    write_energies(energy_file(options, spin_type, true),
                                   channel.energies);
                    std::cout << std::setprecision(10)
                              << spin_type << " full-BSE lowest excitation (eV): "
                              << channel.energies.front()
                                     * PARAM.constants.ry_to_ev << '\n'
                              << spin_type << " full-BSE binding energy (eV): "
                              << (qp.transition_gap_ry - channel.energies.front())
                                     * PARAM.constants.ry_to_ev << '\n';
                }
            }
            if (options.out_bse_eigenvectors)
            {
                ScopedTimer timer(global::profiler,
                                  "write_full_amplitudes",
                                  "Write distributed full-BSE amplitudes", dataset->comm_h.comm);
                write_distributed_amplitudes(
                    amplitude_file(options, spin_type, "full_X_", rank),
                    channel.amplitudes_x);
                write_distributed_amplitudes(
                    amplitude_file(options, spin_type, "full_Y_", rank),
                    channel.amplitudes_y);
            }

            if (!options.finite_q()) full_solutions.push_back(std::move(channel));
        }
    }

    if (tda_solutions.empty() && full_solutions.empty()) return;
    if (rank == 0)
        std::cout << "Preparing fine-grid velocity_mo for velocity gauge...\n";
    FineVelocityMo velocity;
    auto velocity_memory = watch_memory("velocity", velocity);
    {
        ScopedTimer timer(global::profiler, "prepare_velocity_mo",
                          "Prepare fine-grid velocity_mo", dataset->comm_h.comm);
        velocity = prepare_fine_velocity_mo(
            options, qp, dataset, band_gauge_phases);
    }

    for (const ChannelSolution &channel : tda_solutions)
    {
        {
            ScopedTimer timer(global::profiler, "tda_spectrum",
                              "Calculate TDA velocity-gauge spectrum", dataset->comm_h.comm);
            write_velocity_gauge_outputs(
                options, *dataset, velocity, channel.energies,
                channel.amplitudes_x, nullptr, channel.spin_type, "tda");
        }

    }
    for (const ChannelSolution &channel : full_solutions)
    {
        {
            ScopedTimer timer(global::profiler, "full_spectrum",
                              "Calculate full-BSE velocity-gauge spectrum", dataset->comm_h.comm);
            write_velocity_gauge_outputs(
                options, *dataset, velocity, channel.energies,
                channel.amplitudes_x, &channel.amplitudes_y,
                channel.spin_type, "full");
        }

    }
}

} // namespace libbse
