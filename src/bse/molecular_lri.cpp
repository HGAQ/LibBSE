#include "auxiliary_compression.h"
#include "w_boundary_phase.h"
#include "utils/memory_views.h"
#include "utils/profiler.h"
#include "molecular_lri.h"
#include "uniform_qmesh.h"
#include "screened_hermitian.h"
#include "kernel_pairs.h"
#include "kernel_block_exchange.h"
#include "real_coefficient_transform.h"

#include <RI/global/Array_Operator.h>
#include <RI/global/Blas_Interface.h>
#include <RI/ri/LRI_Cal_Aux.h>
#include <RI/ri/RI_Tools.h>
#include <RI/distribute/Divide_Atoms.h>

#include <malloc.h>

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{

struct BlockHead
{
    int global_row;
    int global_column;
    int rows;
    int columns;
};

MPI_Datatype block_head_mpi_type()
{
    static MPI_Datatype datatype = MPI_DATATYPE_NULL;
    if (datatype == MPI_DATATYPE_NULL)
    {
        const int block_lengths[4] = {1, 1, 1, 1};
        const MPI_Aint displacements[4] = {
            static_cast<MPI_Aint>(offsetof(BlockHead, global_row)),
            static_cast<MPI_Aint>(offsetof(BlockHead, global_column)),
            static_cast<MPI_Aint>(offsetof(BlockHead, rows)),
            static_cast<MPI_Aint>(offsetof(BlockHead, columns))};
        const MPI_Datatype types[4] = {
            MPI_INT, MPI_INT, MPI_INT, MPI_INT};
        MPI_Type_create_struct(4, block_lengths, displacements, types,
                               &datatype);
        MPI_Type_commit(&datatype);
    }
    return datatype;
}

int checked_total(const std::vector<int> &counts,
                  const char *description)
{
    const long long total = std::accumulate(
        counts.begin(), counts.end(), 0LL);
    if (total > std::numeric_limits<int>::max())
        throw std::overflow_error(std::string(description)
                                  + " exceeds the MPI count limit");
    return static_cast<int>(total);
}

} // namespace


// Apply a wavefunction gauge to the dataset's wavefunctions, if requested by the options.
std::vector<Complex> apply_wavefunction_gauge(
    librpa_int::Dataset &dataset,
    const InputParameters &options,
    const QuasiparticleBands &qp)
{
    // The wavefunction gauge is applied to the dataset's wavefunctions in-place, and
    // the phases are returned for use in transforming a separately supplied velocity matrix.
    const int nk = dataset.mf_band.get_n_kpoints();
    const int selected_bands = options.nocc + options.nvirt;
    const int basis_size = dataset.mf_band.get_n_aos();
    std::vector<Complex> phases(
        static_cast<std::size_t>(nk) * selected_bands, Complex(1.0, 0.0));
    auto phases_memory = libbse::watch_memory("molecular_lri.phases", phases);
    // If the wavefunction gauge is not requested, return the default phases.
    const bool align_to_first_k = options.wavefunction_gauge == "first_k"
        || (options.wavefunction_gauge == "auto"
            && options.input_format != "fhi_aims");
    if (!align_to_first_k) return phases;

    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(dataset.comm_h.comm, &rank);
    MPI_Comm_size(dataset.comm_h.comm, &mpi_size);
    
    // Determine which MPI rank owns the wavefunction for each k-point,
    // and check that every k-point has an owner.
    std::vector<int> local_owners(static_cast<std::size_t>(nk), mpi_size);
    auto local_owners_memory = libbse::watch_memory("molecular_lri.local_owners", local_owners);
    for (int ik = 0; ik != nk; ++ik)
        if (dataset.mf_band.find_wfc(0, 0, ik) != nullptr)
            local_owners[static_cast<std::size_t>(ik)] = rank;
    std::vector<int> owners(static_cast<std::size_t>(nk), mpi_size);
    auto owners_memory = libbse::watch_memory("molecular_lri.owners", owners);
    MPI_Allreduce(local_owners.data(), owners.data(), nk, MPI_INT, MPI_MIN,
                  dataset.comm_h.comm);
    if (std::find(owners.begin(), owners.end(), mpi_size) != owners.end())
        throw std::runtime_error(
            "a fine-grid wavefunction is absent on every MPI rank");
    // Broadcast the k=0 wavefunction to all ranks, and align the phases of all other k-points
    // to the k=0 wavefunction.  
    // The phases are stored in the returned vector, which is indexed by (ik * selected_bands + ib).
    std::vector<Complex> reference(
        static_cast<std::size_t>(selected_bands) * basis_size, Complex{});
    auto reference_memory = libbse::watch_memory("molecular_lri.reference", reference);
    if (rank == owners[0]){
        const auto *wavefunctions = dataset.mf_band.find_wfc(0, 0, 0);
        if (wavefunctions == nullptr
            || qp.ncore + selected_bands > wavefunctions->nr
            || basis_size != wavefunctions->nc)
            throw std::runtime_error(
                "reference wavefunction dimensions do not cover BSE bands");
        // Copy the k=0 wavefunction for the selected bands into the reference array.
        for (int ib = 0; ib != selected_bands; ++ib)
            for (int iw = 0; iw != basis_size; ++iw)
                reference[static_cast<std::size_t>(ib) * basis_size + iw]
                    = (*wavefunctions)(qp.ncore + ib, iw);
    }
    // Broadcast the reference wavefunction to all ranks.
    MPI_Bcast(reference.data(), static_cast<int>(reference.size()),
              MPI_C_DOUBLE_COMPLEX, owners[0], dataset.comm_h.comm);

    std::vector<Complex> owner_phases(phases.size(), Complex{});
    auto owner_phases_memory = libbse::watch_memory("molecular_lri.owner_phases", owner_phases);
    for (int ik = 0; ik != nk; ++ik)
    {
        auto *wavefunctions = dataset.mf_band.find_wfc(0, 0, ik);
        if (wavefunctions == nullptr) continue;
        if (qp.ncore + selected_bands > wavefunctions->nr
            || basis_size != wavefunctions->nc)
            throw std::runtime_error(
                "fine-grid wavefunction dimensions do not cover BSE bands");
        for (int ib = 0; ib != selected_bands; ++ib)
        {
            Complex band_phase(1.0, 0.0);
            if (ik != 0)
            {
                // Align the phase of the wavefunction for this band to the reference wavefunction.
                // The formula is: band_phase = <psi|phi> / |<psi|phi>|, where |phi> is the reference wavefunction
                Complex overlap{};
                for (int iw = 0; iw != basis_size; ++iw)
                    overlap += std::conj((*wavefunctions)(qp.ncore + ib, iw))
                               * reference[static_cast<std::size_t>(ib)
                                           * basis_size + iw];
                const double magnitude = std::abs(overlap);
                if (magnitude == 0.0)
                    throw std::runtime_error(
                        "cannot align a BSE wavefunction with the k=0 phase reference");
                band_phase = overlap / magnitude;
                for (int iw = 0; iw != basis_size; ++iw)
                    (*wavefunctions)(qp.ncore + ib, iw) *= band_phase;
            }
            if (rank == owners[static_cast<std::size_t>(ik)])
                owner_phases[static_cast<std::size_t>(ik) * selected_bands + ib]
                    = band_phase;
        }
    }
    // Reduce the phases from the owner ranks to all ranks.
    MPI_Allreduce(owner_phases.data(), phases.data(),
                  static_cast<int>(phases.size()), MPI_C_DOUBLE_COMPLEX,
                  MPI_SUM, dataset.comm_h.comm);
    return phases;
}

MolecularLri::MolecularLri(librpa_int::Dataset &dataset,
                           const InputParameters &options,
                           const QuasiparticleBands &qp,
                           MomentumScope scope, InputSource source)
    : dataset_(dataset), options_(options), qp_(qp), scope_(scope)
{
    int rank = 0;
    MPI_Comm_rank(dataset_.comm_h.comm, &rank);
    nk_ = dataset_.mf_band.get_n_kpoints();
    screened_period_ = dataset_.pbc.period_array;
    pair_dimension_ = options_.nocc * options_.nvirt;
    // In-memory clients can leave the stream unopened to discard diagnostics.
    if (!options_.output_dir.empty())
    {
        log_.open(fs::path(options_.output_dir)
                  / ("libri_rank_" + std::to_string(rank) + ".log"));
        if (!log_) throw std::runtime_error("cannot create LibRI log file");
    }

    std::vector<KPoint> kpoints(static_cast<std::size_t>(nk_));
    auto kpoints_memory = libbse::watch_memory("molecular_lri.kpoints", kpoints);
    for (int ik = 0; ik != nk_; ++ik)
    {
        const auto &k = dataset_.kfrac_band_list.at(static_cast<std::size_t>(ik));
        kpoints[static_cast<std::size_t>(ik)] = {k.x, k.y, k.z};
    }
    momentum_ = ExcitonMomentum(kpoints, options_.bse_q);
    if ((momentum_.finite() || scope_ != MomentumScope::single)
        && (!options_.bse_memory_optimized || options_.bse_ri_batch_blocks <= 0))
        throw std::invalid_argument("finite bse_q or a momentum scan requires the batched RI path");
    lr_.init(std::move(kpoints), options_.nocc, options_.nvirt);
    lr_.set_parallel(dataset_.comm_h.comm, dataset_.atoms.size(),
                     static_cast<std::size_t>(nk_), dataset_.pbc.period_array);
    if (scope_ == MomentumScope::all)
    {
        // The union of k +/- Q over the fine mesh is the complete mesh.
        // Neither atom ownership nor the parallel (k1,k2) work list changes.
        if (!lr_.k_indices.empty())
        {
            lr_.k_indices.resize(nk_);
            std::iota(lr_.k_indices.begin(), lr_.k_indices.end(), 0);
        }
    }
    else if (momentum_.finite())
    {
        // The pair decomposition still owns (hole k1, hole k2). Also
        // transform the electron states needed by this rank, without
        // creating additional k pairs or changing the BLACS descriptors.
        std::set<int> needed(lr_.k_indices.begin(), lr_.k_indices.end());
        for (int k : lr_.k1_indices)
        {
            needed.insert(momentum_.plus(k));
            if (scope_ == MomentumScope::paired) needed.insert(momentum_.minus(k));
        }
        for (int k : lr_.k2_indices)
        {
            needed.insert(momentum_.plus(k));
            needed.insert(momentum_.minus(k));
        }
        lr_.k_indices.assign(needed.begin(), needed.end());
    }
    memory_ = std::make_unique<MemoryWatch>([this](MemoryVisitor &v) {
        visit_memory(v, w_boundary_tensors_, "LibRI.w_boundary_tensors");
        visit_memory(v, hartree_coulomb_, "hartree_coulomb");
        visit_memory(v, lr_.map_psi, "LibRI.wavefunctions");
        visit_memory(v, lr_.Csk_ao_mo, "LibRI.Csk_ao_mo");
        for (const auto &entry : lr_.lrik.data_pool)
            visit_memory(v, entry.second.Ds_ab, "LibRI." + entry.first);
    });
    // Correct W(q) after its Fourier transform and before the RI contraction.
    if (options_.bse_w_boundary_average || options_.bse_2d_lr_correction
        || options_.bse_3d_lr_correction)
        correct_w_ = [this](int i, int j, const KPoint &q, RI::Tensor<Complex> &w) {
            apply_w_boundary_correction(i, j, q, w);
        };
    build_exact_q_map();
    for (int kernel_atom = 0; kernel_atom != static_cast<int>(dataset_.atoms.size());
         ++kernel_atom)
        kernel_all_atoms_.push_back(kernel_atom);
    // The transformed coefficients depend on k but not on exciton momentum.
    const bool share_interactions = source == InputSource::dataset
        && interaction_options_allow_sharing();
    use_shared_kernel_ = select_shared_kernel(share_interactions);
    // The shared kernel transforms LibRPA's real RI tensors itself. Analytic
    // head and wings keep the complex LibRI copy: their tensors are owned by
    // single ranks and are gathered in initialize().
    use_real_coefficients_ =
        use_shared_kernel_ && source == InputSource::dataset
        && !(options_.screens_with_chi0() && options_.chi0_headwing);
    use_shared_interaction_ = use_shared_kernel_ && share_interactions;
    // A static screened interaction can be reused for all Q.
    share_screened_ = use_shared_kernel_ && options_.requires_screened()
        && !options_.bse_2d_lr_correction && !options_.bse_3d_lr_correction
        && !(options_.bse_plasma_energy_ev > 0);
    if (use_shared_kernel_)
        interaction_ownership_ = build_interaction_ownership(
            dataset_.comm_h.comm, static_cast<int>(dataset_.atoms.size()),
            dataset_.pbc.Rlist.size());
    if (rank == 0 && options_.bse_memory_optimized && options_.bse_ri_batch_blocks > 0)
    {
        std::cout << "RI kernel distribution: "
                  << (use_shared_kernel_
                          ? "k pairs by transfer q, node-shared AO->MO coefficients"
                          : "LibRI atom and k blocks")
                  << std::endl;
    }
}

bool MolecularLri::interaction_options_allow_sharing() const
{
    if (!options_.requires_screened()) return false;
    if (options_.screened_format != "librpa_wc" && options_.screened_format != "fhi_aims_w")
        return false;
    if (options_.screens_with_chi0() || options_.builds_chi0()) return false;
    if (options_.bse_2d_lr_correction || options_.bse_3d_lr_correction
        || options_.bse_2d_full_v_for_w)
        return false;
    if (options_.bse_plasma_energy_ev > 0) return false;
    return true;
}

void MolecularLri::set_hartree_coulomb_q(std::vector<Complex> &&values)
{
    if (scope_ == MomentumScope::all)
        throw std::logic_error("a momentum scan needs V(R) or a V(Q) lookup");
    hartree_coulomb_ = std::move(values);
}

void MolecularLri::set_bare_lookup(BareLookup lookup)
{
    if (!use_shared_kernel_)
        throw std::logic_error("a V(Q) lookup needs the shared kernel");
    bare_lookup_ = std::move(lookup);
}

bool MolecularLri::select_shared_kernel(bool shared_interactions) const
{
    if (!options_.bse_memory_optimized || options_.bse_ri_batch_blocks <= 0) return false;
    // q ownership needs integer transfers on a complete uniform k mesh.
    if (fine_qmesh_[0] <= 0) return false;

    int mpi_size = 1;
    MPI_Comm_size(dataset_.comm_h.comm, &mpi_size);
    // Every rank needs work: at least one retained k pair per rank.
    const unsigned long long kernel_retained_pairs =
        static_cast<unsigned long long>(nk_) * (static_cast<unsigned long long>(nk_) + 1) / 2;
    if (kernel_retained_pairs < static_cast<unsigned long long>(mpi_size)) return false;

    // The shared path sums all atom pairs on every rank and reads the
    // wavefunctions of all k points on every rank. With W(R) in the
    // node-shared store it takes nothing from LibRI's rank-local maps (real
    // RI tensors, V(Q) or shared V(R), W(R) store), so any number of atoms works. Every
    // other case reads LibRI's V(R)/W(R) maps or its complex coefficient
    // copy, which hold only the atoms LibRI gave to the rank: those cases
    // need all atoms on every rank (many k points, few atoms).
    int kernel_rank_is_complete = 1;
    const std::size_t kernel_atom_total = dataset_.atoms.size();
    if (!shared_interactions
        && (lr_.list_I.size() != kernel_atom_total || lr_.list_J.size() != kernel_atom_total))
        kernel_rank_is_complete = 0;
    for (int ik = 0; ik != nk_; ++ik)
        if (dataset_.mf_band.find_wfc(0, 0, ik) == nullptr) kernel_rank_is_complete = 0;
    int kernel_all_ranks_complete = 0;
    MPI_Allreduce(&kernel_rank_is_complete, &kernel_all_ranks_complete, 1, MPI_INT, MPI_MIN,
                  dataset_.comm_h.comm);
    return kernel_all_ranks_complete == 1;
}

void MolecularLri::set_momentum(const KPoint &q)
{
    if (scope_ == MomentumScope::single)
        throw std::logic_error("set_momentum requires paired or all momentum scope");
    // Validate first. An invalid request leaves the previous sector usable.
    ExcitonMomentum next(lr_.kindex_map, q);
    if (scope_ == MomentumScope::paired && !momentum_.same_pair(next))
        throw std::invalid_argument("paired momentum scope only covers Q and -Q");
    if (next.q() != momentum_.q())
    {
        // The native fixed-Q reader uses a real inverse transform so the
        // paired sector has V(-Q) = conj(V(Q)). Tensor input can be complex.
        if (bare_cells_.allocated()) hartree_coulomb_.clear();
        else for (auto &value : hartree_coulomb_) value = std::conj(value);
    }
    momentum_ = std::move(next);
}

// Add [averaged phase - original phase] * W_ij(R) for boundary cells.
// Use fractional q coordinates and the coarse BvK period.
void MolecularLri::prepare_2d_lr(
    const TensorMap<Complex> &bare_coulomb,
    TensorMap<Complex> &screened_interaction,
    bool used_full_v_for_w)
{
    if (!options_.bse_2d_lr_correction) return;
    lr_2d_.initialize_and_subtract_coarse(
        dataset_, options_, bare_coulomb, screened_interaction, fine_qmesh_,
        used_full_v_for_w, screened_period_);
}

void MolecularLri::prepare_3d_lr(
    const TensorMap<Complex> &bare_coulomb,
    TensorMap<Complex> &screened_interaction)
{
    if (!options_.bse_3d_lr_correction) return;
    lr_3d_.initialize_and_subtract_coarse(
        dataset_, options_, bare_coulomb, screened_interaction, fine_qmesh_, screened_period_);
}

void MolecularLri::apply_w_boundary_correction(
    int w_boundary_iatom, int w_boundary_jatom,
    const KPoint &w_boundary_qfrac,
    RI::Tensor<Complex> &w_boundary_pair) const
{
    if (lr_2d_.active)
        lr_2d_.add_fine_lr_to_w_pair(
            w_boundary_iatom, w_boundary_jatom, w_boundary_qfrac, w_boundary_pair);
    if (lr_3d_.active)
        lr_3d_.add_fine_lr_to_w_pair(
            w_boundary_iatom, w_boundary_jatom, w_boundary_qfrac, w_boundary_pair);
    if (!options_.bse_w_boundary_average) return;

    // Cache layout: iatom -> {(jatom, R) -> W_ij(R)}.
    const auto w_boundary_row = w_boundary_tensors_.find(w_boundary_iatom);
    if (w_boundary_row == w_boundary_tensors_.end()) return;

    for (const auto &[w_boundary_key, w_boundary_tensor] : w_boundary_row->second)
    {
        if (w_boundary_key.first != w_boundary_jatom) continue;

        // Average the +/-N/2 images on even boundary axes; coarse q is unchanged.
        const auto w_phase_delta = w_boundary_phase_delta(
            w_boundary_qfrac, w_boundary_key.second, screened_period_);
        if (std::abs(w_phase_delta) < 1.e-15) continue; // Negligible phase change.

        // Allocate zeros if needed; otherwise add to the existing W(q).
        if (w_boundary_pair.empty())
            w_boundary_pair = RI::Tensor<Complex>(w_boundary_tensor.shape);
        for (std::size_t w_entry = 0;
             w_entry < w_boundary_tensor.get_shape_all(); ++w_entry)
            w_boundary_pair.ptr()[w_entry]
                += w_phase_delta * w_boundary_tensor.ptr()[w_entry];
    }
}

void MolecularLri::initialize(TensorMap<Complex> &Cs_in,
                              TensorMap<Complex> &Vs_in,
                              TensorMap<Complex> &Ws_in,
                              const ScreenedWriter &write_screened)
{
    if (write_screened && !share_screened_)
        throw std::invalid_argument("direct W(R) writer needs the shared screened store");
    std::set<int> all_atoms;
    for (int iat = 0; iat != static_cast<int>(dataset_.atoms.size()); ++iat)
        all_atoms.insert(iat);
    const std::set<int> set_i(lr_.list_I.begin(), lr_.list_I.end());
    const std::set<int> set_j(lr_.list_J.begin(), lr_.list_J.end());
    const std::set<int> set_ij(lr_.list_IJ.begin(), lr_.list_IJ.end());

    if (options_.screens_with_chi0() && options_.chi0_headwing)
    {
        // Analytic wings need uniquely owned C(R) blocks. The LR interface
        // disables its own tensor communication, so gather the atom rows needed
        // by this rank before its AO->MO Fourier transform. Do this once, AFTER
        // head/wing construction; replicating earlier would overcount the wing.
        Cs_in = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
            dataset_.comm_h.comm, Cs_in, set_ij, all_atoms);
    }
    // With use_real_coefficients_ the AO->MO transform below reads the real
    // tensors of the dataset, so LibRI gets no coefficient map.
    if (!use_real_coefficients_)
        lr_.set_Cs(Cs_in, PARAM.constants.cs_threshold, set_ij, all_atoms);
    libbse::MemoryTracker::instance().checkpoint();
    Cs_in.clear();
    if (!use_shared_kernel_)
        lr_.set_Vs(Vs_in, PARAM.constants.coulomb_threshold, set_i, set_j);
    else if (!bare_lookup_ && hartree_coulomb_.empty() && options_.requires_hartree())
        fill_interaction_cells(bare_cells_, Vs_in, dataset_.pbc.period_array, false);
    if (use_shared_kernel_ && dataset_.comm_h.myid == 0)
    {
        std::cout << "RI interaction storage: "
                  << (share_screened_ ? "node-shared W(R)" : "local or unused W(R)")
                  << (!options_.requires_hartree() ? ", no Hartree kernel"
                      : bare_cells_.allocated() ? ", node-shared V(R)"
                      : ", direct V(Q)") << std::endl;
    }
    libbse::MemoryTracker::instance().checkpoint();
    Vs_in.clear();
    if (write_screened)
    {
        screened_cells_.allocate(dataset_.comm_h.comm, screened_period_,
                                 dataset_.basis_aux.get_atom_nbs());
        write_screened(screened_cells_);
        screened_cells_.wait_for_node();
    }
    else if (share_screened_)
        fill_interaction_cells(screened_cells_, Ws_in, screened_period_, use_shared_interaction_);
    else if (options_.requires_screened())
        lr_.set_Ws(Ws_in, PARAM.constants.coulomb_threshold, set_i, set_j);
    libbse::MemoryTracker::instance().checkpoint();
    // Retain only endpoint tensors needed by the phase correction. RI tensors
    // share their payload here; the original input map can still be cleared.
    // (The node-shared store averages the boundary phases itself.)
    if(options_.bse_w_boundary_average && options_.requires_screened()
       && !share_screened_) {
        w_boundary_tensors_.clear();
        for(const auto &[w_iatom,w_atom_pairs]:lr_.lrik.data_pool.at("Ws_").Ds_ab)
            for(const auto &[w_pair_key,w_pair_tensor]:w_atom_pairs) {
                bool w_is_boundary=false;
                for(int w_axis=0;w_axis<3;++w_axis)
                {
                    // Boundary cells of the W BvK cell: +N/2 or -N/2 on an even axis.
                    const int w_axis_period = screened_period_[w_axis];
                    const int w_axis_cell = std::abs(w_pair_key.second[w_axis]);
                    w_is_boundary = w_is_boundary
                                    || (w_axis_period % 2 == 0 && w_axis_cell == w_axis_period / 2);
                }
                if(w_is_boundary) w_boundary_tensors_[w_iatom][w_pair_key]=w_pair_tensor;
            }
    }
    Ws_in.clear();

    if (use_shared_kernel_)
    {
        ScopedTimer timer(global::profiler, "libri_Csk_ao_mo", "Transform RI coefficients AO to MO", dataset_.comm_h.comm);
        fill_kernel_coefficients();
    }
    else
    {
        {
            ScopedTimer timer(global::profiler, "libri_wavefunctions", "Prepare LibRI wavefunctions", dataset_.comm_h.comm);
            build_wavefunctions();
        }
        {
            ScopedTimer timer(global::profiler, "libri_Csk_ao_mo", "Transform RI coefficients AO to MO", dataset_.comm_h.comm);
            if (!lr_.k_indices.empty()) lr_.cal_Csk_ao_mo("Cs_", log_);
        }
    }
    MemoryTracker::instance().checkpoint();
    lr_.free_Cs();
}

void MolecularLri::fill_kernel_coefficients()
{
    const std::vector<std::size_t> kernel_atom_orbital_counts =
        dataset_.basis_wfc.get_atom_nbs();
    const std::vector<std::size_t> kernel_atom_auxiliary_counts =
        dataset_.basis_aux.get_atom_nbs();
    const std::size_t kernel_band_total =
        static_cast<std::size_t>(options_.nocc + options_.nvirt);
    std::size_t kernel_orbital_total = 0;
    std::size_t kernel_values_per_k = 0;
    for (std::size_t kernel_atom = 0; kernel_atom != kernel_atom_orbital_counts.size();
         ++kernel_atom)
    {
        kernel_orbital_total += kernel_atom_orbital_counts[kernel_atom];
        kernel_values_per_k += kernel_atom_auxiliary_counts[kernel_atom] * kernel_band_total
                               * kernel_atom_orbital_counts[kernel_atom];
    }
    kernel_coefficients_.allocate(dataset_.comm_h.comm, static_cast<std::size_t>(nk_),
                                  kernel_atom_auxiliary_counts, kernel_atom_orbital_counts,
                                  static_cast<std::size_t>(options_.nocc),
                                  static_cast<std::size_t>(options_.nvirt));

    // Selected wavefunctions c_k(m, s) of all k points (small, per rank).
    std::vector<Complex> kernel_k_wavefunctions(kernel_band_total * kernel_orbital_total);
    for (int ik = 0; ik != nk_; ++ik)
    {
        const auto *wavefunctions = dataset_.mf_band.find_wfc(0, 0, ik);
        if (wavefunctions == nullptr)
            throw std::runtime_error("fine-grid wavefunction is missing at k-point "
                                     + std::to_string(ik));
        if (qp_.ncore + options_.nocc + options_.nvirt > wavefunctions->nr
            || static_cast<int>(kernel_orbital_total) != wavefunctions->nc)
            throw std::runtime_error("fine-grid wavefunction dimensions do not cover BSE bands");
        for (std::size_t ib = 0; ib != kernel_band_total; ++ib)
            for (std::size_t iw = 0; iw != kernel_orbital_total; ++iw)
                kernel_k_wavefunctions[ib * kernel_orbital_total + iw] = (*wavefunctions)(
                    qp_.ncore + static_cast<int>(ib), static_cast<int>(iw));
        kernel_coefficients_.set_wavefunctions(ik, kernel_k_wavefunctions.data());
    }

    // AO->MO transform C_k(P, s, m) = sum_{nu R t} C_P(s, t; nu, R) e^{i 2 pi k.R} c_k(m, t)
    // of this rank's k range, in chunks through LibRI; each chunk is copied
    // into the node-shared store and dropped, so the rank-local copy stays small.
    int kernel_fill_first = 0;
    int kernel_fill_count = 0;
    kernel_coefficients_.fill_range(kernel_fill_first, kernel_fill_count);
    const std::size_t kernel_chunk_byte_target = static_cast<std::size_t>(256) << 20;
    const std::size_t kernel_bytes_per_k =
        std::max<std::size_t>(1, kernel_values_per_k * sizeof(Complex));
    const int kernel_fill_chunk = static_cast<int>(std::min<std::size_t>(
        64, std::max<std::size_t>(1, kernel_chunk_byte_target / kernel_bytes_per_k)));
    if (use_real_coefficients_)
    {
        fill_kernel_coefficients_from_real(kernel_fill_first, kernel_fill_count);
        kernel_coefficients_.finish_fill();
        return;
    }
    for (int kernel_chunk_first = kernel_fill_first;
         kernel_chunk_first < kernel_fill_first + kernel_fill_count;
         kernel_chunk_first += kernel_fill_chunk)
    {
        const int kernel_chunk_end = std::min(kernel_chunk_first + kernel_fill_chunk,
                                              kernel_fill_first + kernel_fill_count);
        lr_.k_indices.clear();
        for (int ik = kernel_chunk_first; ik < kernel_chunk_end; ++ik)
            lr_.k_indices.push_back(ik);
        lr_.map_psi.clear();
        build_wavefunctions();
        lr_.cal_Csk_ao_mo("Cs_", log_);
        MemoryTracker::instance().checkpoint();
        for (const int ik : lr_.k_indices)
            for (const int kernel_atom : lr_.list_IJ)
                kernel_coefficients_.store_atom_coefficients(
                    ik, kernel_atom, lr_.Csk_ao_mo.at(ik).at(kernel_atom));
        lr_.Csk_ao_mo.clear();
    }
    lr_.map_psi.clear();
    lr_.k_indices.clear();
    kernel_coefficients_.finish_fill();
}

void MolecularLri::fill_kernel_coefficients_from_real(int kernel_fill_first,
                                                      int kernel_fill_count)
{
    const std::vector<std::size_t> kernel_atom_orbital_counts =
        dataset_.basis_wfc.get_atom_nbs();
    const std::vector<std::size_t> kernel_atom_auxiliary_counts =
        dataset_.basis_aux.get_atom_nbs();
    const std::size_t kernel_atom_total = kernel_atom_orbital_counts.size();
    const std::size_t kernel_band_total =
        static_cast<std::size_t>(options_.nocc + options_.nvirt);
    std::vector<std::size_t> kernel_atom_orbital_offsets(kernel_atom_total, 0);
    std::size_t kernel_orbital_total = 0;
    std::size_t kernel_pair_value_maximum = 1;
    for (std::size_t kernel_atom = 0; kernel_atom != kernel_atom_total; ++kernel_atom)
    {
        kernel_atom_orbital_offsets[kernel_atom] = kernel_orbital_total;
        kernel_orbital_total += kernel_atom_orbital_counts[kernel_atom];
    }
    for (std::size_t kernel_row_atom = 0; kernel_row_atom != kernel_atom_total;
         ++kernel_row_atom)
        for (std::size_t kernel_column_atom = 0; kernel_column_atom != kernel_atom_total;
             ++kernel_column_atom)
            kernel_pair_value_maximum = std::max(
                kernel_pair_value_maximum,
                kernel_atom_auxiliary_counts[kernel_row_atom]
                    * kernel_atom_orbital_counts[kernel_row_atom]
                    * kernel_atom_orbital_counts[kernel_column_atom]);

    // k points per chunk: the Fourier sums C_k(P, s, t) of one atom pair and
    // all k of a chunk stay below 64 MiB, and at most 8 k are handled at once.
    const std::size_t kernel_fourier_byte_target = static_cast<std::size_t>(64) << 20;
    const int kernel_real_chunk = static_cast<int>(std::min<std::size_t>(
        8, std::max<std::size_t>(
               1, kernel_fourier_byte_target / (kernel_pair_value_maximum * sizeof(Complex)))));

    // The real tensors: once per node in the reader's store, or this rank's
    // own copies in the dataset. Both lists are ordered by (I, J, R).
    const bool kernel_reads_shared_coefficients =
        shared_real_coefficients_ != nullptr && shared_real_coefficients_->allocated();
    std::vector<RealCoefficientView> kernel_coefficient_views;
    if (kernel_reads_shared_coefficients)
        kernel_coefficient_views = shared_real_coefficients_->list_tensors();
    else
        kernel_coefficient_views = list_real_coefficients(dataset_.cs_data);

    // Real tensors C_P(s, t; nu, R) of every row atom, grouped by column atom.
    std::vector<std::vector<std::vector<KernelRealCoefficientCell>>> kernel_real_cells(
        kernel_atom_total);
    for (std::size_t kernel_row_atom = 0; kernel_row_atom != kernel_atom_total;
         ++kernel_row_atom)
        kernel_real_cells[kernel_row_atom] = list_real_coefficient_cells(
            dataset_, kernel_coefficient_views, static_cast<int>(kernel_row_atom));

    std::vector<Complex> kernel_fourier_work;
    std::vector<Complex> kernel_chunk_wavefunction_values;
    for (int kernel_chunk_first = kernel_fill_first;
         kernel_chunk_first < kernel_fill_first + kernel_fill_count;
         kernel_chunk_first += kernel_real_chunk)
    {
        const int kernel_chunk_end = std::min(kernel_chunk_first + kernel_real_chunk,
                                              kernel_fill_first + kernel_fill_count);
        const std::size_t kernel_chunk_count =
            static_cast<std::size_t>(kernel_chunk_end - kernel_chunk_first);

        // Fractional k and selected wavefunctions c_k(m, t) of the chunk.
        std::vector<KPoint> kernel_chunk_kpoints(kernel_chunk_count);
        kernel_chunk_wavefunction_values.resize(kernel_chunk_count * kernel_band_total
                                                * kernel_orbital_total);
        for (std::size_t kernel_chunk_k = 0; kernel_chunk_k != kernel_chunk_count;
             ++kernel_chunk_k)
        {
            const int ik = kernel_chunk_first + static_cast<int>(kernel_chunk_k);
            kernel_chunk_kpoints[kernel_chunk_k] = lr_.kindex_map[static_cast<std::size_t>(ik)];
            const auto *wavefunctions = dataset_.mf_band.find_wfc(0, 0, ik);
            Complex *kernel_k_wavefunction_values =
                kernel_chunk_wavefunction_values.data()
                + kernel_chunk_k * kernel_band_total * kernel_orbital_total;
            for (std::size_t ib = 0; ib != kernel_band_total; ++ib)
                for (std::size_t iw = 0; iw != kernel_orbital_total; ++iw)
                    kernel_k_wavefunction_values[ib * kernel_orbital_total + iw] =
                        (*wavefunctions)(qp_.ncore + static_cast<int>(ib),
                                         static_cast<int>(iw));
        }

        for (std::size_t kernel_row_atom = 0; kernel_row_atom != kernel_atom_total;
             ++kernel_row_atom)
        {
            const std::size_t kernel_pair_row_count =
                kernel_atom_auxiliary_counts[kernel_row_atom]
                * kernel_atom_orbital_counts[kernel_row_atom];
            // C_k(P, s, m) of the row atom for every k of the chunk, zero at first.
            std::vector<RI::Tensor<Complex>> kernel_chunk_atom_coefficients;
            std::vector<Complex *> kernel_chunk_coefficient_values(kernel_chunk_count);
            for (std::size_t kernel_chunk_k = 0; kernel_chunk_k != kernel_chunk_count;
                 ++kernel_chunk_k)
            {
                kernel_chunk_atom_coefficients.emplace_back(
                    RI::Shape_Vector{kernel_atom_auxiliary_counts[kernel_row_atom],
                                     kernel_atom_orbital_counts[kernel_row_atom],
                                     kernel_band_total});
                kernel_chunk_coefficient_values[kernel_chunk_k] =
                    kernel_chunk_atom_coefficients[kernel_chunk_k].ptr();
            }

            // C_k(P, s, m) = sum_{nu R t} C_P(s, t; nu, R) e^{i 2 pi k.R} c_k(m, t)
            for (std::size_t kernel_column_atom = 0; kernel_column_atom != kernel_atom_total;
                 ++kernel_column_atom)
            {
                std::vector<const Complex *> kernel_chunk_wavefunctions(kernel_chunk_count);
                for (std::size_t kernel_chunk_k = 0; kernel_chunk_k != kernel_chunk_count;
                     ++kernel_chunk_k)
                    kernel_chunk_wavefunctions[kernel_chunk_k] =
                        kernel_chunk_wavefunction_values.data()
                        + kernel_chunk_k * kernel_band_total * kernel_orbital_total
                        + kernel_atom_orbital_offsets[kernel_column_atom];
                add_real_coefficient_transform(
                    kernel_real_cells[kernel_row_atom][kernel_column_atom],
                    kernel_pair_row_count, kernel_atom_orbital_counts[kernel_column_atom],
                    kernel_chunk_kpoints, kernel_chunk_wavefunctions, kernel_orbital_total,
                    kernel_band_total, kernel_chunk_coefficient_values, kernel_fourier_work);
            }

            for (std::size_t kernel_chunk_k = 0; kernel_chunk_k != kernel_chunk_count;
                 ++kernel_chunk_k)
                kernel_coefficients_.store_atom_coefficients(
                    kernel_chunk_first + static_cast<int>(kernel_chunk_k),
                    static_cast<int>(kernel_row_atom),
                    kernel_chunk_atom_coefficients[kernel_chunk_k]);
        }
    }
    MemoryTracker::instance().checkpoint();
    // The real tensors are not needed after the transform (the complex-copy
    // route frees them in convert_lri_coefficients()).
    kernel_real_cells.clear();
    kernel_coefficient_views.clear();
    if (kernel_reads_shared_coefficients) shared_real_coefficients_->release();
    dataset_.cs_data.clear();
}

void MolecularLri::fill_interaction_cells(ScreenedCellStore &store,
                                           TensorMap<Complex> &screened_owned_blocks,
                                           const Cell &period, bool reader_owns_blocks)
{
    // Tensor maps can contain several images of the same (I,J,R).
    // Fold them as in LibRI before assigning one writer per destination.
    // The distributed reader already supplies a unique block for each cell.
    if (!reader_owns_blocks)
        screened_owned_blocks = RI::RI_Tools::cal_period(screened_owned_blocks, period);
    store.allocate(dataset_.comm_h.comm, period, dataset_.basis_aux.get_atom_nbs(),
                   &store == &bare_cells_ ? "bare_cell_values" : "screened_cell_values");
    store.zero_local_share();
    store.wait_for_node();

    // Flat list of this rank's blocks for the threaded copy.
    std::vector<int> screened_owned_row_atoms;
    std::vector<const AtomCell *> screened_owned_keys;
    std::vector<const RI::Tensor<Complex> *> screened_owned_tensors;
    for (const auto &[screened_iat, screened_atom_blocks] : screened_owned_blocks)
    {
        // The file reader already assigned a unique writer per (I,J,R).
        // With replicated maps, select a single writer per row instead.
        if (!reader_owns_blocks && !owns_cell_row(screened_iat)) continue;
        for (const auto &[screened_key, screened_tensor] : screened_atom_blocks)
        {
            screened_owned_row_atoms.push_back(screened_iat);
            screened_owned_keys.push_back(&screened_key);
            screened_owned_tensors.push_back(&screened_tensor);
        }
    }
    const long long screened_owned_count =
        static_cast<long long>(screened_owned_tensors.size());
    int screened_copy_error = 0;
    std::string screened_copy_error_message;
#pragma omp parallel for schedule(dynamic)
    for (long long screened_owned = 0; screened_owned < screened_owned_count; ++screened_owned)
    {
        const std::size_t screened_owned_index = static_cast<std::size_t>(screened_owned);
        // An exception must not leave the OpenMP region.
        try
        {
            store.store_pair_block(
                screened_owned_row_atoms[screened_owned_index],
                screened_owned_keys[screened_owned_index]->first,
                screened_owned_keys[screened_owned_index]->second,
                *screened_owned_tensors[screened_owned_index]);
        }
        catch (const std::exception &screened_copy_exception)
        {
#pragma omp critical(screened_cells_copy_error_report)
            {
                screened_copy_error = 1;
                screened_copy_error_message = screened_copy_exception.what();
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &screened_copy_error, 1, MPI_INT, MPI_MAX, dataset_.comm_h.comm);
    if (screened_copy_error)
    {
        store.release();
        throw std::runtime_error(screened_copy_error_message.empty()
                                     ? "invalid shared interaction block on another rank"
                                     : screened_copy_error_message);
    }
    screened_owned_blocks.clear();
    store.wait_for_node();
}

void MolecularLri::build_exact_q_map()
{
    using namespace RI::Array_Operator;
    const KPoint period{1.0, 1.0, 1.0};
    // Mathematically identical k2-k1 transfers can differ in their last floating
    // digits. Canonical fine-mesh keys let them share one Fourier transform;
    // they do not round transfers to the coarser screening mesh.
    const auto qmesh_shape=infer_uniform_qmesh(lr_.kindex_map);
    fine_qmesh_ = qmesh_shape;
    for (const int k1 : lr_.k1_indices)
    {
        for (const int k2 : lr_.k2_indices)
        {
            const KPoint q = canonical_uniform_q(
                (lr_.kindex_map[static_cast<std::size_t>(k2)]
                 - lr_.kindex_map[static_cast<std::size_t>(k1)]) % period,
                qmesh_shape);
            lr_.q2kpair[q].emplace_back(k1, k2);
        }
    }
    for (const auto &entry : lr_.q2kpair) lr_.q_list.push_back(entry.first);
    if (dataset_.comm_h.myid==0 && qmesh_shape[0]>0)
        std::cout << "Uniform fine q mesh: " << qmesh_shape[0] << ' '
                  << qmesh_shape[1] << ' ' << qmesh_shape[2]
                  << "; rank-0 transfer keys: " << lr_.q_list.size() << '\n';
}

void MolecularLri::build_wavefunctions()
{
    const auto atom_sizes = dataset_.basis_wfc.get_atom_nbs();
    std::vector<std::size_t> offsets(atom_sizes.size() + 1, 0);
    auto offsets_memory = libbse::watch_memory("molecular_lri.offsets", offsets);
    for (std::size_t i = 0; i != atom_sizes.size(); ++i)
        offsets[i + 1] = offsets[i] + atom_sizes[i];

    const int basis_size = static_cast<int>(offsets.back());

    for (const int ik : lr_.k_indices)
    {
        auto *wavefunctions = dataset_.mf_band.find_wfc(0, 0, ik);
        if (wavefunctions == nullptr)
            throw std::runtime_error("fine-grid wavefunction is missing at k-point "
                                     + std::to_string(ik));
        if (qp_.ncore + options_.nocc + options_.nvirt > wavefunctions->nr
            || static_cast<int>(offsets.back()) != wavefunctions->nc)
            throw std::runtime_error("fine-grid wavefunction dimensions do not cover BSE bands");
        for (std::size_t iat = 0; iat != atom_sizes.size(); ++iat)
        {
            RI::Tensor<Complex> tensor(
                {static_cast<std::size_t>(options_.nocc + options_.nvirt), atom_sizes[iat]});
            for (int ib = 0; ib != options_.nocc + options_.nvirt; ++ib)
                for (std::size_t iw = 0; iw != atom_sizes[iat]; ++iw)
                    tensor(ib, iw) = (*wavefunctions)(
                        qp_.ncore + ib, static_cast<int>(offsets[iat] + iw));
            lr_.map_psi[ik][static_cast<int>(iat)] = std::move(tensor);
        }
    }
}

void transform_k_2dlocal(
    std::vector<Complex> &matrix,
    const KMatrixMap &blocks,
    const librpa_int::ArrayDesc &descriptor,
    int nk, int pair_dimension, double coefficient, int k1_batch_size)
{
    if (matrix.size()
        != static_cast<std::size_t>(descriptor.lld()) * descriptor.n_loc())
        throw std::invalid_argument("invalid local BSE matrix storage");

    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(descriptor.comm(), &rank);
    MPI_Comm_size(descriptor.comm(), &mpi_size);
    // Only the two value buffers are memory-tracked here: every watch
    // attach/detach snapshots all tracked LibRI tensors, and this function
    // runs once per streaming batch. The per-rank count/offset vectors are tiny.
    const double factor = coefficient * PARAM.constants.ha_to_ry
                          / static_cast<double>(nk);
    if (k1_batch_size <= 0) throw std::invalid_argument("invalid k batch size");
    const MPI_Datatype block_head_type = block_head_mpi_type();
    std::vector<int> send_head_counts(static_cast<std::size_t>(mpi_size));
    std::vector<int> receive_head_counts(static_cast<std::size_t>(mpi_size));
    std::vector<int> send_value_counts(static_cast<std::size_t>(mpi_size));
    std::vector<int> receive_value_counts(static_cast<std::size_t>(mpi_size));
    std::vector<int> send_head_offsets(static_cast<std::size_t>(mpi_size));
    std::vector<int> receive_head_offsets(static_cast<std::size_t>(mpi_size));
    std::vector<int> send_value_offsets(static_cast<std::size_t>(mpi_size));
    std::vector<int> receive_value_offsets(static_cast<std::size_t>(mpi_size));

    const auto owner = [&](int global_row, int global_column)
    {
        return descriptor.get_pnum(descriptor.g2p_r()[global_row],
                                   descriptor.g2p_c()[global_column]);
    };

    for (int k1_start = 0; k1_start < nk; k1_start += k1_batch_size)
    {
        const int k1_end = std::min(k1_start + k1_batch_size, nk);
        std::fill(send_head_counts.begin(), send_head_counts.end(), 0);
        std::fill(send_value_counts.begin(), send_value_counts.end(), 0);

        for (const auto &[k1, k2_blocks] : blocks)
        {
            if (k1 < k1_start || k1 >= k1_end) continue;
            const int row_base = k1 * pair_dimension;
            for (const auto &[k2, tensor] : k2_blocks)
            {
                if (tensor.shape.get_shape_all()
                    != static_cast<std::size_t>(pair_dimension)
                           * pair_dimension)
                    throw std::runtime_error(
                        "LibRI returned a BSE block with unexpected dimensions");
                const int column_base = k2 * pair_dimension;
                for (int j = 0; j < pair_dimension;)
                {
                    const int global_column = column_base + j;
                    const int next_j = std::min(
                        ((global_column / descriptor.nb()) + 1)
                                * descriptor.nb()
                            - column_base,
                        pair_dimension);
                    for (int i = 0; i < pair_dimension;)
                    {
                        const int global_row = row_base + i;
                        const int next_i = std::min(
                            ((global_row / descriptor.mb()) + 1)
                                    * descriptor.mb()
                                - row_base,
                            pair_dimension);
                        const int destination = owner(global_row, global_column);
                        if (destination != rank)
                        {
                            ++send_head_counts[destination];
                            const std::size_t block_values =
                                static_cast<std::size_t>(next_i - i)
                                * (next_j - j);
                            if (block_values
                                > static_cast<std::size_t>(
                                      std::numeric_limits<int>::max()
                                      - send_value_counts[destination]))
                                throw std::overflow_error(
                                    "BSE matrix block message exceeds the MPI count limit");
                            send_value_counts[destination]
                                += static_cast<int>(block_values);
                        }
                        i = next_i;
                    }
                    j = next_j;
                }
            }
        }

        MPI_Alltoall(send_head_counts.data(), 1, MPI_INT,
                     receive_head_counts.data(), 1, MPI_INT,
                     descriptor.comm());
        MPI_Alltoall(send_value_counts.data(), 1, MPI_INT,
                     receive_value_counts.data(), 1, MPI_INT,
                     descriptor.comm());

        const int send_head_total = checked_total(
            send_head_counts, "BSE matrix block-head send buffer");
        const int receive_head_total = checked_total(
            receive_head_counts, "BSE matrix block-head receive buffer");
        const int send_value_total = checked_total(
            send_value_counts, "BSE matrix-value send buffer");
        const int receive_value_total = checked_total(
            receive_value_counts, "BSE matrix-value receive buffer");

        for (int process = 1; process < mpi_size; ++process)
        {
            send_head_offsets[process] = send_head_offsets[process - 1]
                                         + send_head_counts[process - 1];
            receive_head_offsets[process] = receive_head_offsets[process - 1]
                                            + receive_head_counts[process - 1];
            send_value_offsets[process] = send_value_offsets[process - 1]
                                          + send_value_counts[process - 1];
            receive_value_offsets[process] = receive_value_offsets[process - 1]
                                             + receive_value_counts[process - 1];
        }
        std::vector<BlockHead> send_heads(
            static_cast<std::size_t>(send_head_total));
            std::vector<BlockHead> receive_heads(
            static_cast<std::size_t>(receive_head_total));
            std::vector<Complex> send_values(
            static_cast<std::size_t>(send_value_total));
        auto send_values_memory = libbse::watch_memory("molecular_lri.send_values", send_values);
        std::vector<Complex> receive_values(
            static_cast<std::size_t>(receive_value_total));
        auto receive_values_memory = libbse::watch_memory("molecular_lri.receive_values", receive_values);
        std::vector<int> head_cursor = send_head_offsets;
            std::vector<int> value_cursor = send_value_offsets;
    
        for (const auto &[k1, k2_blocks] : blocks)
        {
            if (k1 < k1_start || k1 >= k1_end) continue;
            const int row_base = k1 * pair_dimension;
            for (const auto &[k2, tensor] : k2_blocks)
            {
                const int column_base = k2 * pair_dimension;
                for (int j = 0; j < pair_dimension;)
                {
                    const int global_column = column_base + j;
                    const int next_j = std::min(
                        ((global_column / descriptor.nb()) + 1)
                                * descriptor.nb()
                            - column_base,
                        pair_dimension);
                    for (int i = 0; i < pair_dimension;)
                    {
                        const int global_row = row_base + i;
                        const int next_i = std::min(
                            ((global_row / descriptor.mb()) + 1)
                                    * descriptor.mb()
                                - row_base,
                            pair_dimension);
                        const int destination = owner(global_row, global_column);
                        if (destination == rank)
                        {
                            const int local_row =
                                descriptor.indx_g2l_r(global_row);
                            const int local_column =
                                descriptor.indx_g2l_c(global_column);
                            for (int jj = j; jj < next_j; ++jj)
                                for (int ii = i; ii < next_i; ++ii)
                                    matrix[static_cast<std::size_t>(local_row + ii - i)
                                           + static_cast<std::size_t>(
                                                 local_column + jj - j)
                                                 * descriptor.lld()]
                                        += (*tensor.data)[static_cast<std::size_t>(
                                               ii + jj * pair_dimension)]
                                           * factor;
                        }
                        else
                        {
                            send_heads[head_cursor[destination]++] = {
                                global_row, global_column,
                                next_i - i, next_j - j};
                            for (int jj = j; jj < next_j; ++jj)
                                for (int ii = i; ii < next_i; ++ii)
                                    send_values[value_cursor[destination]++]
                                        = (*tensor.data)[static_cast<std::size_t>(
                                              ii + jj * pair_dimension)]
                                          * factor;
                        }
                        i = next_i;
                    }
                    j = next_j;
                }
            }
        }

        for (int process = 0; process < mpi_size; ++process)
            if (head_cursor[process]
                    != send_head_offsets[process]
                           + send_head_counts[process]
                || value_cursor[process]
                       != send_value_offsets[process]
                              + send_value_counts[process])
                throw std::runtime_error(
                    "inconsistent BSE matrix send-buffer packing");

        MPI_Alltoallv(send_heads.data(), send_head_counts.data(),
                      send_head_offsets.data(), block_head_type,
                      receive_heads.data(), receive_head_counts.data(),
                      receive_head_offsets.data(), block_head_type,
                      descriptor.comm());
        MPI_Alltoallv(send_values.data(), send_value_counts.data(),
                      send_value_offsets.data(), MPI_C_DOUBLE_COMPLEX,
                      receive_values.data(), receive_value_counts.data(),
                      receive_value_offsets.data(), MPI_C_DOUBLE_COMPLEX,
                      descriptor.comm());

        int receive_cursor = 0;
        for (const BlockHead &head : receive_heads)
        {
            const int local_row = descriptor.indx_g2l_r(head.global_row);
            const int local_column =
                descriptor.indx_g2l_c(head.global_column);
            if (local_row < 0 || local_column < 0)
                throw std::runtime_error(
                    "received a BSE matrix block on the wrong MPI rank");
            for (int j = 0; j < head.columns; ++j)
                for (int i = 0; i < head.rows; ++i)
                    matrix[static_cast<std::size_t>(local_row + i)
                           + static_cast<std::size_t>(local_column + j)
                                 * descriptor.lld()]
                        += receive_values[static_cast<std::size_t>(receive_cursor)
                                          + i + j * head.rows];
            receive_cursor += head.rows * head.columns;
        }
        if (receive_cursor != receive_value_total)
            throw std::runtime_error(
                "inconsistent BSE matrix block communication");
    }
}

namespace
{

// Rank-local stacking of the auxiliary functions of one atom list.
// Auxiliary function P of atom auxiliary_layout.atoms[i] is dense row
// auxiliary_layout.offsets[i] + P.
struct AuxiliaryLayout
{
    std::vector<int> atoms;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> sizes;
    std::size_t total = 0;
};

AuxiliaryLayout build_auxiliary_layout(
    const std::vector<int> &layout_atoms,
    const std::map<int, std::map<int, RI::Tensor<Complex>>> &layout_csk_ao_mo,
    const std::vector<int> &layout_k_indices)
{
    AuxiliaryLayout auxiliary_layout;
    auxiliary_layout.atoms = layout_atoms;
    if (layout_atoms.empty() || layout_k_indices.empty())
    {
        auxiliary_layout.atoms.clear();
        return auxiliary_layout;
    }
    const auto &layout_reference_k = layout_csk_ao_mo.at(layout_k_indices.front());
    for (const int layout_atom : layout_atoms)
    {
        // C^mu(P, s, m)[k]: shape[0] is the number of auxiliary functions of atom mu.
        const std::size_t layout_atom_auxiliary_count =
            layout_reference_k.at(layout_atom).shape[0];
        auxiliary_layout.offsets.push_back(auxiliary_layout.total);
        auxiliary_layout.sizes.push_back(layout_atom_auxiliary_count);
        auxiliary_layout.total += layout_atom_auxiliary_count;
    }
    return auxiliary_layout;
}

std::size_t mo_type_count(const std::string &mo_type,
                          std::size_t nocc, std::size_t nvirt)
{
    if (mo_type == "O") return nocc;
    if (mo_type == "V") return nvirt;
    throw std::invalid_argument("unknown MO type " + mo_type);
}

int checked_blas_dimension(std::size_t blas_dimension)
{
    if (blas_dimension > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("BLAS dimension exceeds the int range");
    return static_cast<int>(blas_dimension);
}

// interaction_dense_q[P][Q] = sum_R exp(i 2 pi q.R) X_{mu P, nu Q}(R), X = V or W.
// Rows P run over row_layout (list_I), columns Q over column_layout (list_J).
// The phase convention and the optional W(q) correction are those of LibRI
// LRI_k::cal_cvc_mo_k_onthefly; the correction is applied after the Fourier
// sum and before the contraction, also when the Fourier sum is empty.
void build_dense_interaction_q(
    const RI::LRI_k<int, int, 3, Complex> &interaction_lrik,
    const std::string &interaction_save_name,
    const KPoint &interaction_q,
    const std::function<void(int, int, const KPoint &, RI::Tensor<Complex> &)> &correct_w,
    const AuxiliaryLayout &interaction_row_layout,
    const AuxiliaryLayout &interaction_column_layout,
    std::vector<Complex> &interaction_dense_q,
    const Cell *bare_boundary_period = nullptr)
{
    using InteractionAtomCell = std::pair<int, std::array<int, 3>>;
    const auto &interaction_real_space =
        interaction_lrik.data_pool.at(interaction_save_name).Ds_ab;
    const std::size_t interaction_dense_columns = interaction_column_layout.total;
    interaction_dense_q.assign(
        interaction_row_layout.total * interaction_dense_columns, Complex(0.0, 0.0));
    const std::size_t interaction_column_atom_count = interaction_column_layout.atoms.size();
    const long long interaction_atom_pair_count =
        static_cast<long long>(interaction_row_layout.atoms.size())
        * static_cast<long long>(interaction_column_atom_count);
    int interaction_shape_error = 0;

#pragma omp parallel for schedule(dynamic)
    for (long long interaction_atom_pair = 0;
         interaction_atom_pair < interaction_atom_pair_count;
         ++interaction_atom_pair)
    {
        const std::size_t interaction_row_index =
            static_cast<std::size_t>(interaction_atom_pair) / interaction_column_atom_count;
        const std::size_t interaction_column_index =
            static_cast<std::size_t>(interaction_atom_pair) % interaction_column_atom_count;
        const int interaction_row_atom = interaction_row_layout.atoms[interaction_row_index];
        const int interaction_column_atom =
            interaction_column_layout.atoms[interaction_column_index];

        RI::Tensor<Complex> interaction_pair_q;
        const auto interaction_row_entry = interaction_real_space.find(interaction_row_atom);
        if (interaction_row_entry != interaction_real_space.end())
        {
            const std::vector<InteractionAtomCell> interaction_column_cells =
                RI::Divide_Atoms::traversal_atom_period(
                    std::vector<int>{interaction_column_atom}, interaction_lrik.period);
            for (const InteractionAtomCell &interaction_column_cell : interaction_column_cells)
            {
                const auto interaction_cell_entry =
                    interaction_row_entry->second.find(interaction_column_cell);
                if (interaction_cell_entry == interaction_row_entry->second.end()
                    || interaction_cell_entry->second.empty())
                    continue;
                const std::array<int, 3> &interaction_cell = interaction_column_cell.second;
                // X_{mu nu}(q) += exp(i 2 pi q.R) X_{mu nu}(R)
                const double interaction_phase_argument =
                    2.0 * M_PI
                    * (interaction_q[0] * interaction_cell[0]
                       + interaction_q[1] * interaction_cell[1]
                       + interaction_q[2] * interaction_cell[2]);
                Complex interaction_phase(std::cos(interaction_phase_argument),
                                          std::sin(interaction_phase_argument));
                // On a finer exciton mesh V(Q) needs the same even-grid
                // boundary convention as W(q), with V's own SCF period.
                if (bare_boundary_period)
                    interaction_phase += w_boundary_phase_delta(
                        interaction_q, interaction_cell, *bare_boundary_period);
                RI::LRI_Cal_Aux::add_Ds(interaction_cell_entry->second,
                                        interaction_pair_q, interaction_phase);
            }
        }
        if (correct_w)
            correct_w(interaction_row_atom, interaction_column_atom, interaction_q, interaction_pair_q);
        if (interaction_pair_q.empty()) continue;

        const std::size_t interaction_block_rows =
            interaction_row_layout.sizes[interaction_row_index];
        const std::size_t interaction_block_columns =
            interaction_column_layout.sizes[interaction_column_index];
        if (interaction_pair_q.shape.size() != 2
            || interaction_pair_q.shape[0] != interaction_block_rows
            || interaction_pair_q.shape[1] != interaction_block_columns)
        {
#pragma omp atomic write
            interaction_shape_error = 1;
            continue;
        }
        const Complex *interaction_pair_values = interaction_pair_q.ptr();
        for (std::size_t interaction_p = 0; interaction_p < interaction_block_rows; ++interaction_p)
        {
            Complex *interaction_dense_row =
                interaction_dense_q.data()
                + (interaction_row_layout.offsets[interaction_row_index] + interaction_p)
                      * interaction_dense_columns
                + interaction_column_layout.offsets[interaction_column_index];
            for (std::size_t interaction_c = 0; interaction_c < interaction_block_columns;
                 ++interaction_c)
                interaction_dense_row[interaction_c] =
                    interaction_pair_values[interaction_p * interaction_block_columns
                                            + interaction_c];
        }
    }
    if (interaction_shape_error)
        throw std::runtime_error(
            "interaction block does not match the auxiliary sizes of its atoms");
}

// stacked_coefficients[P][(m1 m2)] = C^mu_P(m1, m2)[k_left, k_right] from
// RI::Cs_ao_mo_to_Cs_mo, one row block per atom of the layout.
void build_stacked_mo_coefficients(
    const std::map<int, std::map<int, RI::Tensor<Complex>>> &stacked_csk_ao_mo,
    const std::map<int, std::map<int, RI::Tensor<Complex>>> &stacked_wavefunctions,
    const AuxiliaryLayout &stacked_layout,
    const int stacked_k_left, const int stacked_k_right,
    const std::string &stacked_first_type, const std::string &stacked_second_type,
    const std::size_t nocc, const std::size_t nvirt, const bool stacked_left_conj,
    std::vector<Complex> &stacked_coefficients)
{
    const std::size_t stacked_width = mo_type_count(stacked_first_type, nocc, nvirt)
                                      * mo_type_count(stacked_second_type, nocc, nvirt);
    stacked_coefficients.assign(stacked_layout.total * stacked_width, Complex(0.0, 0.0));
    const long long stacked_atom_count = static_cast<long long>(stacked_layout.atoms.size());
    int stacked_shape_error = 0;

#pragma omp parallel for schedule(dynamic)
    for (long long stacked_atom_index = 0; stacked_atom_index < stacked_atom_count;
         ++stacked_atom_index)
    {
        const RI::Tensor<Complex> stacked_atom_coefficients = RI::Cs_ao_mo_to_Cs_mo(
            stacked_csk_ao_mo, stacked_wavefunctions, stacked_k_left, stacked_k_right,
            stacked_layout.atoms[static_cast<std::size_t>(stacked_atom_index)],
            stacked_first_type, stacked_second_type, nocc, nvirt, stacked_left_conj);
        const std::size_t stacked_atom_values =
            stacked_layout.sizes[static_cast<std::size_t>(stacked_atom_index)] * stacked_width;
        if (stacked_atom_coefficients.get_shape_all() != stacked_atom_values)
        {
#pragma omp atomic write
            stacked_shape_error = 1;
            continue;
        }
        std::copy(stacked_atom_coefficients.ptr(),
                  stacked_atom_coefficients.ptr() + stacked_atom_values,
                  stacked_coefficients.data()
                      + stacked_layout.offsets[static_cast<std::size_t>(stacked_atom_index)]
                            * stacked_width);
    }
    if (stacked_shape_error)
        throw std::runtime_error("RI MO coefficients do not match the auxiliary layout");
}

// Row-major product product_out[m][n] = op(left)[m][k] op(right)[k][n]
// through LibRI's row-major BLAS wrapper. Called outside OpenMP regions, so
// the OpenMP OpenBLAS uses all threads of the rank.
void row_major_gemm(const char left_transpose, const char right_transpose,
                    std::size_t product_rows, std::size_t product_columns,
                    std::size_t product_inner,
                    const Complex *product_left, const Complex *product_right,
                    Complex *product_out)
{
    if (product_rows == 0 || product_columns == 0) return;
    if (product_inner == 0)
    {
        std::fill(product_out, product_out + product_rows * product_columns,
                  Complex(0.0, 0.0));
        return;
    }
    RI::Blas_Interface::gemm(left_transpose, right_transpose,
                             checked_blas_dimension(product_rows),
                             checked_blas_dimension(product_columns),
                             checked_blas_dimension(product_inner),
                             Complex(1.0, 0.0), product_left, product_right,
                             Complex(0.0, 0.0), product_out);
}

// Print progress at most about twenty times per stage and flush, so a long
// stage is visible in a redirected log.
void report_batch_progress(const char *progress_stage, unsigned long long progress_batch,
                           unsigned long long progress_rounds, double progress_start)
{
    const unsigned long long progress_stride =
        std::max<unsigned long long>(1, progress_rounds / 20);
    if ((progress_batch + 1) % progress_stride != 0 && progress_batch + 1 != progress_rounds)
        return;
    // Format in a local stream so std::cout keeps its default float format.
    std::ostringstream progress_line;
    progress_line << "RI streaming " << progress_stage << ": batch " << (progress_batch + 1)
                  << " / " << progress_rounds << ", elapsed " << std::fixed
                  << std::setprecision(1) << (MPI_Wtime() - progress_start) << " s";
    std::cout << progress_line.str() << std::endl;
}

// Row-major product with explicit row strides (LibRI wrapper):
//   product_out[m][n] = scale * op(left)[m][k] op(right)[k][n] + keep * product_out[m][n]
void row_major_gemm_strided(const char left_operation, const char right_operation,
                            std::size_t product_rows, std::size_t product_columns,
                            std::size_t product_inner,
                            const Complex product_scale,
                            const Complex *product_left, std::size_t product_left_stride,
                            const Complex *product_right, std::size_t product_right_stride,
                            const Complex product_keep,
                            Complex *product_out, std::size_t product_out_stride)
{
    if (product_rows == 0 || product_columns == 0 || product_inner == 0) return;
    RI::Blas_Interface::gemm(left_operation, right_operation,
                             checked_blas_dimension(product_rows),
                             checked_blas_dimension(product_columns),
                             checked_blas_dimension(product_inner),
                             product_scale,
                             product_left, checked_blas_dimension(product_left_stride),
                             product_right, checked_blas_dimension(product_right_stride),
                             product_keep,
                             product_out, checked_blas_dimension(product_out_stride));
}

// Auxiliary layout of all atoms in the order of the node-shared store.
AuxiliaryLayout build_store_auxiliary_layout(const KernelCoefficientStore &layout_store)
{
    AuxiliaryLayout auxiliary_layout;
    for (std::size_t layout_atom = 0; layout_atom < layout_store.atom_count(); ++layout_atom)
    {
        auxiliary_layout.atoms.push_back(static_cast<int>(layout_atom));
        auxiliary_layout.offsets.push_back(layout_store.auxiliary_offset(layout_atom));
        auxiliary_layout.sizes.push_back(layout_store.auxiliary_count(layout_atom));
    }
    auxiliary_layout.total = layout_store.auxiliary_total();
    return auxiliary_layout;
}

// Hartree coefficients of the local matrix indices [hartree_local_begin,
// hartree_local_end) of one dimension (rows or columns). Global index
// g = k * pair_width + (o * nvirt + v), so
//   hartree_local_coefficients[local - begin][P] = M^P_{ov}(k, k +/- Q)
// (or its conjugate). Local indices ascend with g, hence the indices of one
// k point are consecutive and each k point is transformed once.
void fill_hartree_local_coefficients(
    const KernelCoefficientStore &hartree_store,
    const ExcitonMomentum &momentum, bool opposite,
    const std::vector<int> &hartree_local_to_global,
    const std::size_t hartree_local_begin, const std::size_t hartree_local_end,
    const std::size_t hartree_pair_width, const bool hartree_conjugate,
    std::vector<Complex> &hartree_local_coefficients)
{
    const std::size_t hartree_auxiliary_total = hartree_store.auxiliary_total();
    hartree_local_coefficients.resize(
        (hartree_local_end - hartree_local_begin) * hartree_auxiliary_total);

    // Runs [run_begin, run_end) of consecutive local indices with the same k.
    std::vector<std::size_t> hartree_run_begins;
    for (std::size_t hartree_local = hartree_local_begin; hartree_local < hartree_local_end;
         ++hartree_local)
    {
        const std::size_t hartree_k =
            static_cast<std::size_t>(hartree_local_to_global[hartree_local]) / hartree_pair_width;
        if (hartree_local == hartree_local_begin
            || hartree_k
                   != static_cast<std::size_t>(hartree_local_to_global[hartree_local - 1])
                          / hartree_pair_width)
            hartree_run_begins.push_back(hartree_local);
    }
    const long long hartree_run_count = static_cast<long long>(hartree_run_begins.size());

#pragma omp parallel
    {
        // Work buffer of this thread for one hole k point, [P][(o v)].
        std::vector<Complex> hartree_k_coefficients(hartree_auxiliary_total * hartree_pair_width);
        std::vector<Complex> hartree_left_product_work;
        std::vector<Complex> hartree_right_product_work;
#pragma omp for schedule(dynamic)
        for (long long hartree_run = 0; hartree_run < hartree_run_count; ++hartree_run)
        {
            const std::size_t hartree_run_begin =
                hartree_run_begins[static_cast<std::size_t>(hartree_run)];
            const std::size_t hartree_run_end = hartree_run + 1 < hartree_run_count
                ? hartree_run_begins[static_cast<std::size_t>(hartree_run) + 1]
                : hartree_local_end;
            const int hartree_k = static_cast<int>(
                static_cast<std::size_t>(hartree_local_to_global[hartree_run_begin])
                / hartree_pair_width);
            const int electron = opposite ? momentum.minus(hartree_k) : momentum.plus(hartree_k);
            hartree_store.write_pair_coefficients(
                hartree_k, electron, false, true, hartree_conjugate,
                hartree_k_coefficients.data(), hartree_pair_width, 0,
                hartree_left_product_work, hartree_right_product_work);
            for (std::size_t hartree_local = hartree_run_begin; hartree_local < hartree_run_end;
                 ++hartree_local)
            {
                const std::size_t hartree_pair_in_k =
                    static_cast<std::size_t>(hartree_local_to_global[hartree_local])
                    % hartree_pair_width;
                Complex *hartree_local_row =
                    hartree_local_coefficients.data()
                    + (hartree_local - hartree_local_begin) * hartree_auxiliary_total;
                for (std::size_t hartree_p = 0; hartree_p < hartree_auxiliary_total; ++hartree_p)
                    hartree_local_row[hartree_p] =
                        hartree_k_coefficients[hartree_p * hartree_pair_width
                                               + hartree_pair_in_k];
            }
        }
    }
}

KPoint screened_transfer(KPoint transfer, bool is_a, const ExcitonMomentum &momentum,
                         const std::array<int, 3> &mesh)
{
    if (is_a || !momentum.finite()) return transfer;
    for (int d = 0; d < 3; ++d) transfer[d] -= momentum.q()[d];
    return canonical_uniform_q(transfer, mesh);
}

// A uses q = k2 - k1, B uses q = k2 - k1 - Q, a constant shift per group.
// With M the MO-pair coefficients of KernelCoefficientStore:
//   L: (j i) at (k2,k1) for A, (b i) at (k2-Q,k1) for B
//   R: conjugate of (b a) at (k2+Q,k1+Q) for A, (j a) at (k2,k1+Q) for B
//   T_p[(m1 m2)][(m3 m4)] = sum_{PQ} L[P][(p, m1 m2)] W_PQ(q) R[Q][(p, m3 m4)]
// for every pair p of the chunk. W is contracted with the narrower side, for
// all pairs of the chunk in one product:
//   right first: D[P][(p, m3 m4)] = sum_Q W_PQ R[Q][(p, m3 m4)],  T_p = L_p^T D_p
//   left first:  D[Q][(p, m1 m2)] = sum_P W_PQ L[P][(p, m1 m2)],  T_p = D_p^T R_p
// T_p is stored in the (j,b,i,a) block layout:
//   A: block(j,b,i,a) = T[(j i)][(b a)],  B: block(j,b,i,a) = T[(b i)][(j a)]
// and, for the Hermitian A reconstruction, the partner A(k2,k1) = A(k1,k2)^H.
// All work vectors belong to the calling thread; BLAS runs on that thread
// when the chunks are distributed over OpenMP threads.
void compute_screened_chunk_blocks(
    const KernelCoefficientStore &screened_store,
    const ExcitonMomentum &momentum,
    const std::vector<Complex> &screened_interaction_q,
    const KernelPair *screened_chunk_pairs, const std::size_t screened_chunk_size,
    const bool is_a, const bool screened_use_hermitian,
    std::vector<Complex> &screened_left_coefficients,
    std::vector<Complex> &screened_right_coefficients,
    std::vector<Complex> &screened_contracted,
    std::vector<Complex> &screened_pair_product,
    std::vector<Complex> &screened_left_product_work,
    std::vector<Complex> &screened_right_product_work,
    RI::Tensor<Complex> *screened_chunk_blocks,
    RI::Tensor<Complex> *screened_chunk_reverse_blocks,
    double &screened_seconds_coefficients,
    double &screened_seconds_gemm)
{
    const std::size_t nocc = screened_store.band_count(false);
    const std::size_t nvirt = screened_store.band_count(true);
    const std::size_t screened_auxiliary_total = screened_store.auxiliary_total();
    // Band types of (m1, m2) and (m3, m4): false = occupied, true = virtual.
    const bool screened_m1_is_virtual = !is_a;
    const bool screened_m2_is_virtual = false;
    const bool screened_m3_is_virtual = is_a;
    const bool screened_m4_is_virtual = true;
    const std::size_t screened_left_width =
        screened_store.band_count(screened_m1_is_virtual)
        * screened_store.band_count(screened_m2_is_virtual);
    const std::size_t screened_right_width =
        screened_store.band_count(screened_m3_is_virtual)
        * screened_store.band_count(screened_m4_is_virtual);
    const std::size_t screened_left_stride = screened_left_width * screened_chunk_size;
    const std::size_t screened_right_stride = screened_right_width * screened_chunk_size;

    const double screened_coefficients_start = MPI_Wtime();
    screened_left_coefficients.resize(screened_auxiliary_total * screened_left_stride);
    screened_right_coefficients.resize(screened_auxiliary_total * screened_right_stride);
    for (std::size_t screened_pair = 0; screened_pair < screened_chunk_size; ++screened_pair)
    {
        const int screened_k1 = screened_chunk_pairs[screened_pair].kernel_k1;
        const int screened_k2 = screened_chunk_pairs[screened_pair].kernel_k2;
        // L[P][(p, m1 m2)] = M^P_{m1 m2}(k2, k1)
        screened_store.write_pair_coefficients(
            is_a ? screened_k2 : momentum.minus(screened_k2), screened_k1,
            screened_m1_is_virtual, screened_m2_is_virtual, false,
            screened_left_coefficients.data(), screened_left_stride,
            screened_pair * screened_left_width,
            screened_left_product_work, screened_right_product_work);
        // R[Q][(p, m3 m4)] = conj(M^Q_{m3 m4}(k2, k1))
        screened_store.write_pair_coefficients(
            is_a ? momentum.plus(screened_k2) : screened_k2, momentum.plus(screened_k1),
            screened_m3_is_virtual, screened_m4_is_virtual, true,
            screened_right_coefficients.data(), screened_right_stride,
            screened_pair * screened_right_width,
            screened_left_product_work, screened_right_product_work);
    }
    screened_seconds_coefficients += MPI_Wtime() - screened_coefficients_start;

    const double screened_gemm_start = MPI_Wtime();
    const bool screened_contract_left = screened_left_width < screened_right_width;
    if (screened_contract_left)
    {
        screened_contracted.resize(screened_auxiliary_total * screened_left_stride);
        // D[Q][(p, m1 m2)] = sum_P W_PQ(q) L[P][(p, m1 m2)]
        row_major_gemm_strided('T', 'N', screened_auxiliary_total, screened_left_stride,
                               screened_auxiliary_total, Complex(1.0, 0.0),
                               screened_interaction_q.data(), screened_auxiliary_total,
                               screened_left_coefficients.data(), screened_left_stride,
                               Complex(0.0, 0.0),
                               screened_contracted.data(), screened_left_stride);
    }
    else
    {
        screened_contracted.resize(screened_auxiliary_total * screened_right_stride);
        // D[P][(p, m3 m4)] = sum_Q W_PQ(q) R[Q][(p, m3 m4)]
        row_major_gemm_strided('N', 'N', screened_auxiliary_total, screened_right_stride,
                               screened_auxiliary_total, Complex(1.0, 0.0),
                               screened_interaction_q.data(), screened_auxiliary_total,
                               screened_right_coefficients.data(), screened_right_stride,
                               Complex(0.0, 0.0),
                               screened_contracted.data(), screened_right_stride);
    }

    screened_pair_product.resize(screened_left_width * screened_right_width);
    const std::size_t screened_transition_count = nocc * nvirt;
    for (std::size_t screened_pair = 0; screened_pair < screened_chunk_size; ++screened_pair)
    {
        if (screened_contract_left)
            // T_p[(m1 m2)][(m3 m4)] = sum_Q D[Q][(p, m1 m2)] R[Q][(p, m3 m4)]
            row_major_gemm_strided(
                'T', 'N', screened_left_width, screened_right_width, screened_auxiliary_total,
                Complex(1.0, 0.0),
                screened_contracted.data() + screened_pair * screened_left_width,
                screened_left_stride,
                screened_right_coefficients.data() + screened_pair * screened_right_width,
                screened_right_stride,
                Complex(0.0, 0.0), screened_pair_product.data(), screened_right_width);
        else
            // T_p[(m1 m2)][(m3 m4)] = sum_P L[P][(p, m1 m2)] D[P][(p, m3 m4)]
            row_major_gemm_strided(
                'T', 'N', screened_left_width, screened_right_width, screened_auxiliary_total,
                Complex(1.0, 0.0),
                screened_left_coefficients.data() + screened_pair * screened_left_width,
                screened_left_stride,
                screened_contracted.data() + screened_pair * screened_right_width,
                screened_right_stride,
                Complex(0.0, 0.0), screened_pair_product.data(), screened_right_width);

        RI::Tensor<Complex> screened_block({nocc, nvirt, nocc, nvirt});
        Complex *screened_block_values = screened_block.ptr();
        const Complex *screened_product_values = screened_pair_product.data();
        // Reorder T into the (j,b,i,a) block:
        //   A: block(j,b,i,a) = T[(j,i)][(b,a)]
        //   B: block(j,b,i,a) = T[(b,i)][(j,a)]
        for (std::size_t screened_j = 0; screened_j < nocc; ++screened_j)
            for (std::size_t screened_b = 0; screened_b < nvirt; ++screened_b)
                for (std::size_t screened_i = 0; screened_i < nocc; ++screened_i)
                {
                    Complex *screened_block_row =
                        screened_block_values
                        + ((screened_j * nvirt + screened_b) * nocc + screened_i) * nvirt;
                    const Complex *screened_product_row = is_a
                        ? screened_product_values
                              + (screened_j * nocc + screened_i) * screened_right_width
                              + screened_b * nvirt
                        : screened_product_values
                              + (screened_b * nocc + screened_i) * screened_right_width
                              + screened_j * nvirt;
                    for (std::size_t screened_a = 0; screened_a < nvirt; ++screened_a)
                        screened_block_row[screened_a] = screened_product_row[screened_a];
                }
        if (screened_use_hermitian
            && screened_chunk_pairs[screened_pair].kernel_k1
                   != screened_chunk_pairs[screened_pair].kernel_k2)
        {
            // Partner block A(k2,k1) = A(k1,k2)^H.
            RI::Tensor<Complex> screened_reverse_block({nocc, nvirt, nocc, nvirt});
            conjugate_screened_k_block(screened_block.ptr(), screened_reverse_block.ptr(),
                                       screened_transition_count);
            screened_chunk_reverse_blocks[screened_pair] = std::move(screened_reverse_block);
        }
        screened_chunk_blocks[screened_pair] = std::move(screened_block);
    }
    screened_seconds_gemm += MPI_Wtime() - screened_gemm_start;
}

// Print the maximum and the mean over MPI ranks of per-rank stage seconds.
void report_rank_seconds(MPI_Comm report_comm, const char *report_title,
                         const std::vector<std::string> &report_stage_names,
                         const std::vector<double> &report_stage_seconds)
{
    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(report_comm, &rank);
    MPI_Comm_size(report_comm, &mpi_size);
    const int report_stage_count = static_cast<int>(report_stage_seconds.size());
    std::vector<double> report_maximum_seconds(report_stage_seconds.size(), 0.0);
    std::vector<double> report_total_seconds(report_stage_seconds.size(), 0.0);
    MPI_Reduce(report_stage_seconds.data(), report_maximum_seconds.data(), report_stage_count,
               MPI_DOUBLE, MPI_MAX, 0, report_comm);
    MPI_Reduce(report_stage_seconds.data(), report_total_seconds.data(), report_stage_count,
               MPI_DOUBLE, MPI_SUM, 0, report_comm);
    if (rank != 0) return;
    std::ostringstream report_line;
    report_line << report_title << " seconds, max / mean over " << mpi_size << " ranks:";
    for (std::size_t report_stage = 0; report_stage < report_stage_seconds.size();
         ++report_stage)
        report_line << (report_stage == 0 ? " " : ", ") << report_stage_names[report_stage]
                    << ' ' << std::fixed << std::setprecision(2)
                    << report_maximum_seconds[report_stage] << " / "
                    << report_total_seconds[report_stage] / mpi_size;
    std::cout << report_line.str() << std::endl;
}

} // namespace

void MolecularLri::add_batched(std::vector<Complex> &matrix,
                                const librpa_int::ArrayDesc &descriptor,
                                double coefficient, bool hartree, bool is_a)
{
    if (use_shared_kernel_)
    {
        if (hartree)
            add_shared_hartree(matrix, descriptor, coefficient, is_a);
        else
        {
            compress_screened_auxiliary();
            add_shared_screened(matrix, descriptor, coefficient, is_a);
        }
    }
    else
    {
        if (hartree)
            add_batched_hartree(matrix, descriptor, coefficient, is_a);
        else
            add_batched_screened(matrix, descriptor, coefficient, is_a);
    }
    malloc_trim(0);
}

void MolecularLri::add_batched_hartree(std::vector<Complex> &matrix,
                                       const librpa_int::ArrayDesc &descriptor,
                                       double coefficient, bool is_a)
{
    // Hartree kernel of this rank's atom pairs (summed over ranks later):
    // Rows are v(k1) c*(k1+Q). For A the columns are v*(k2) c(k2+Q),
    // for B they are v(k2) c*(k2-Q). Both contractions use V(Q).
    const std::size_t nocc = options_.nocc;
    const std::size_t nvirt = options_.nvirt;
    const std::size_t hartree_pair_width = nocc * nvirt;
    const std::size_t hartree_block_limit =
        static_cast<std::size_t>(options_.bse_ri_batch_blocks);
    const std::vector<int> &hartree_row_k = lr_.k1_indices;
    const std::vector<int> &hartree_column_k = lr_.k2_indices;

    // One batch = rows x columns k-pair blocks with rows * columns <= limit.
    // Many k1 rows per batch keep the per-batch work large and reuse D(k2).
    std::size_t hartree_rows_per_batch = 0;
    std::size_t hartree_columns_per_batch = 0;
    unsigned long long hartree_row_groups = 0;
    unsigned long long hartree_batches = 0;
    if (!hartree_row_k.empty() && !hartree_column_k.empty())
    {
        hartree_rows_per_batch = std::min(hartree_row_k.size(), hartree_block_limit);
        hartree_columns_per_batch = std::min(
            hartree_column_k.size(),
            std::max<std::size_t>(1, hartree_block_limit / hartree_rows_per_batch));
        hartree_row_groups =
            (hartree_row_k.size() + hartree_rows_per_batch - 1) / hartree_rows_per_batch;
        const unsigned long long hartree_column_groups =
            (hartree_column_k.size() + hartree_columns_per_batch - 1)
            / hartree_columns_per_batch;
        hartree_batches = hartree_row_groups * hartree_column_groups;
    }
    unsigned long long hartree_rounds = 0;
    MPI_Allreduce(&hartree_batches, &hartree_rounds, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                  descriptor.comm());
    int rank = 0;
    MPI_Comm_rank(descriptor.comm(), &rank);
    if (rank == 0)
        std::cout << "RI streaming: Hartree " << hartree_rows_per_batch << " k1 x "
                  << hartree_columns_per_batch << " k2 blocks per batch on rank 0, "
                  << hartree_rounds << " collective batches" << std::endl;

    const AuxiliaryLayout hartree_row_layout =
        build_auxiliary_layout(lr_.list_I, lr_.Csk_ao_mo, lr_.k_indices);
    const AuxiliaryLayout hartree_column_layout =
        build_auxiliary_layout(lr_.list_J, lr_.Csk_ao_mo, lr_.k_indices);

    std::vector<Complex> hartree_coulomb_q;
    auto hartree_coulomb_q_memory = watch_memory("hartree_coulomb_q", hartree_coulomb_q);
    std::vector<Complex> hartree_column_coefficients;
    auto hartree_column_coefficients_memory =
        watch_memory("hartree_column_coefficients", hartree_column_coefficients);
    std::vector<Complex> hartree_contracted_columns;
    auto hartree_contracted_columns_memory =
        watch_memory("hartree_contracted_columns", hartree_contracted_columns);
    std::vector<Complex> hartree_row_coefficients;
    auto hartree_row_coefficients_memory =
        watch_memory("hartree_row_coefficients", hartree_row_coefficients);
    KMatrixMap hartree_batch_blocks;
    auto hartree_batch_blocks_memory = watch_memory("hartree_batch_blocks", hartree_batch_blocks);

    const double hartree_start = MPI_Wtime();
    double hartree_seconds_interaction = 0.0;
    double hartree_seconds_coefficients = 0.0;
    double hartree_seconds_gemm = 0.0;
    double hartree_seconds_exchange = 0.0;

    if (hartree_batches > 0)
    {
        // V_PQ(Q) = sum_R exp(i 2 pi Q.R) V_PQ(R), built once for the whole stage.
        const double hartree_interaction_start = MPI_Wtime();
        build_dense_interaction_q(lr_.lrik, "Vs_", momentum_.q(), {},
                                  hartree_row_layout, hartree_column_layout,
                                  hartree_coulomb_q,
                                  options_.bse_w_boundary_average && momentum_.finite()
                                      ? &dataset_.pbc.period_array : nullptr);
        hartree_seconds_interaction += MPI_Wtime() - hartree_interaction_start;
    }
    MemoryTracker::instance().checkpoint();

    long long hartree_cached_column_group = -1;
    const std::size_t hartree_auxiliary_rows = hartree_row_layout.total;
    const std::size_t hartree_auxiliary_columns = hartree_column_layout.total;
    for (unsigned long long hartree_batch = 0; hartree_batch < hartree_rounds; ++hartree_batch)
    {
        hartree_batch_blocks.clear();
        if (hartree_batch < hartree_batches)
        {
            const unsigned long long hartree_column_group = hartree_batch / hartree_row_groups;
            const unsigned long long hartree_row_group = hartree_batch % hartree_row_groups;
            const std::size_t hartree_column_begin =
                hartree_column_group * hartree_columns_per_batch;
            const std::size_t hartree_column_end = std::min(
                hartree_column_begin + hartree_columns_per_batch, hartree_column_k.size());
            const std::size_t hartree_row_begin = hartree_row_group * hartree_rows_per_batch;
            const std::size_t hartree_row_end =
                std::min(hartree_row_begin + hartree_rows_per_batch, hartree_row_k.size());
            const std::size_t hartree_contracted_size =
                hartree_auxiliary_rows * hartree_pair_width;

            if (static_cast<long long>(hartree_column_group) != hartree_cached_column_group)
            {
                hartree_contracted_columns.assign(
                    (hartree_column_end - hartree_column_begin) * hartree_contracted_size,
                    Complex(0.0, 0.0));
                for (std::size_t hartree_column = hartree_column_begin;
                     hartree_column < hartree_column_end; ++hartree_column)
                {
                    const int hartree_k2 = hartree_column_k[hartree_column];
                    const double hartree_coefficients_start = MPI_Wtime();
                    // C^Q_{jb}(k2) (conjugated for A), rows over list_J
                    build_stacked_mo_coefficients(
                        lr_.Csk_ao_mo, lr_.map_psi, hartree_column_layout,
                        hartree_k2, is_a ? momentum_.plus(hartree_k2) : momentum_.minus(hartree_k2),
                        "O", "V", nocc, nvirt, is_a,
                        hartree_column_coefficients);
                    hartree_seconds_coefficients += MPI_Wtime() - hartree_coefficients_start;
                    const double hartree_gemm_start = MPI_Wtime();
                    // D[P][jb] = sum_Q V_PQ(Q) C^Q_{jb}(k2)
                    row_major_gemm('N', 'N', hartree_auxiliary_rows, hartree_pair_width,
                                   hartree_auxiliary_columns, hartree_coulomb_q.data(),
                                   hartree_column_coefficients.data(),
                                   hartree_contracted_columns.data()
                                       + (hartree_column - hartree_column_begin)
                                             * hartree_contracted_size);
                    hartree_seconds_gemm += MPI_Wtime() - hartree_gemm_start;
                }
                hartree_cached_column_group = static_cast<long long>(hartree_column_group);
            }

            for (std::size_t hartree_row = hartree_row_begin; hartree_row < hartree_row_end;
                 ++hartree_row)
            {
                const int hartree_k1 = hartree_row_k[hartree_row];
                const double hartree_coefficients_start = MPI_Wtime();
                // C^P_{ia}(k1), rows over list_I
                build_stacked_mo_coefficients(
                    lr_.Csk_ao_mo, lr_.map_psi, hartree_row_layout,
                    hartree_k1, momentum_.plus(hartree_k1), "O", "V", nocc, nvirt, false,
                    hartree_row_coefficients);
                hartree_seconds_coefficients += MPI_Wtime() - hartree_coefficients_start;
                for (std::size_t hartree_column = hartree_column_begin;
                     hartree_column < hartree_column_end; ++hartree_column)
                {
                    const int hartree_k2 = hartree_column_k[hartree_column];
                    RI::Tensor<Complex> hartree_block({nocc, nvirt, nocc, nvirt});
                    const double hartree_gemm_start = MPI_Wtime();
                    // A[jb][ia] = sum_P D[P][jb] C^P_{ia}(k1)
                    row_major_gemm('T', 'N', hartree_pair_width, hartree_pair_width,
                                   hartree_auxiliary_rows,
                                   hartree_contracted_columns.data()
                                       + (hartree_column - hartree_column_begin)
                                             * hartree_contracted_size,
                                   hartree_row_coefficients.data(), hartree_block.ptr());
                    hartree_seconds_gemm += MPI_Wtime() - hartree_gemm_start;
                    hartree_batch_blocks[hartree_k1][hartree_k2] = std::move(hartree_block);
                }
            }
        }
        MemoryTracker::instance().checkpoint();
        // Empty ranks participate too. Every rank uses the same global rounds.
        const double hartree_exchange_start = MPI_Wtime();
        transform_k_2dlocal(matrix, hartree_batch_blocks, descriptor, nk_, pair_dimension_,
                            coefficient, nk_);
        hartree_seconds_exchange += MPI_Wtime() - hartree_exchange_start;
        if (rank == 0)
            report_batch_progress("Hartree", hartree_batch, hartree_rounds, hartree_start);
    }
    hartree_batch_blocks.clear();
    if (rank == 0)
        std::cout << "RI streaming Hartree seconds on rank 0: V(Q) "
                  << hartree_seconds_interaction << ", MO coefficients "
                  << hartree_seconds_coefficients << ", gemm " << hartree_seconds_gemm
                  << ", block exchange " << hartree_seconds_exchange << std::endl;
}

void MolecularLri::add_batched_screened(std::vector<Complex> &matrix,
                                        const librpa_int::ArrayDesc &descriptor,
                                        double coefficient, bool is_a)
{
    // Screened kernel of this rank's atom pairs (summed over ranks later):
    // A pairs the holes (k2,k1) and electrons (k2+Q,k1+Q).
    // B pairs (k2-Q,k1) and (k2,k1+Q). With the left coefficient
    // conjugated on its first index, W takes q=k2-k1 and q=k2-k1-Q,
    // respectively. The constant shift preserves grouping by transfer.
    //   D[P][(m3 m4)] = sum_Q W_PQ(q) C^Q_{m3 m4}
    //   T[(m1 m2)][(m3 m4)] = sum_P C^P_{m1 m2} D[P][(m3 m4)]
    // and T is reordered into the (j,b,i,a) block layout.
    const std::size_t nocc = options_.nocc;
    const std::size_t nvirt = options_.nvirt;
    const std::size_t screened_block_limit =
        static_cast<std::size_t>(options_.bse_ri_batch_blocks);
    const bool screened_use_hermitian = is_a && options_.bse_screened_a_hermitian;
    // Count original and conjugate partner blocks against the memory limit.
    const std::size_t screened_pair_limit = screened_use_hermitian
        ? screened_block_limit / 2 : screened_block_limit;
    const std::vector<std::string> screened_mo_types = is_a
        ? std::vector<std::string>{"O", "O", "V", "V"}
        : std::vector<std::string>{"V", "O", "O", "V"};
    const std::size_t screened_left_width =
        mo_type_count(screened_mo_types[0], nocc, nvirt)
        * mo_type_count(screened_mo_types[1], nocc, nvirt);
    const std::size_t screened_right_width =
        mo_type_count(screened_mo_types[2], nocc, nvirt)
        * mo_type_count(screened_mo_types[3], nocc, nvirt);

    // k pairs in q order, so each W(q) is assembled once.
    std::vector<KPoint> screened_pair_q;
    auto screened_pair_q_memory = watch_memory("screened_pair_q", screened_pair_q);
    std::vector<std::pair<int, int>> screened_pair_k;
    auto screened_pair_k_memory = watch_memory("screened_pair_k", screened_pair_k);
    for (const auto &[screened_q, screened_q_pairs] : lr_.q2kpair)
        for (const auto &screened_k_pair : screened_q_pairs)
        {
            if (screened_use_hermitian
                && !retain_screened_k_pair(screened_k_pair.first, screened_k_pair.second))
                continue;
            screened_pair_q.push_back(screened_transfer(screened_q, is_a, momentum_, fine_qmesh_));
            screened_pair_k.push_back(screened_k_pair);
        }
    const unsigned long long screened_batches =
        (screened_pair_k.size() + screened_pair_limit - 1) / screened_pair_limit;
    unsigned long long screened_rounds = 0;
    MPI_Allreduce(&screened_batches, &screened_rounds, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                  descriptor.comm());
    int rank = 0;
    MPI_Comm_rank(descriptor.comm(), &rank);
    if (rank == 0)
        std::cout << "RI streaming: screened max " << screened_block_limit
                  << " k-pair blocks per batch, " << lr_.q2kpair.size()
                  << " q on rank 0, " << screened_rounds << " collective batches"
                  << std::endl;

    if (rank == 0 && screened_use_hermitian)
        std::cout << "Screened A Hermitian reconstruction enabled; "
                  << screened_pair_k.size() << " retained k pairs on rank 0" << std::endl;

    const AuxiliaryLayout screened_row_layout =
        build_auxiliary_layout(lr_.list_I, lr_.Csk_ao_mo, lr_.k_indices);
    const AuxiliaryLayout screened_column_layout =
        build_auxiliary_layout(lr_.list_J, lr_.Csk_ao_mo, lr_.k_indices);
    const std::size_t screened_auxiliary_rows = screened_row_layout.total;
    const std::size_t screened_auxiliary_columns = screened_column_layout.total;
    // The local W block can be rectangular. Compare the multiply counts
    // for (L^T W) R and L^T (W R), including the second product. For a
    // square block this contracts W with the narrower MO pair index first.
    const double rows = screened_auxiliary_rows, cols = screened_auxiliary_columns;
    const double left = screened_left_width, right = screened_right_width;
    const bool contract_left = rows * cols * left + cols * left * right
                             < rows * cols * right + rows * left * right;

    std::vector<Complex> screened_interaction_q;
    auto screened_interaction_q_memory =
        watch_memory("screened_interaction_q", screened_interaction_q);
    std::vector<Complex> screened_left_coefficients;
    auto screened_left_coefficients_memory =
        watch_memory("screened_left_coefficients", screened_left_coefficients);
    std::vector<Complex> screened_right_coefficients;
    auto screened_right_coefficients_memory =
        watch_memory("screened_right_coefficients", screened_right_coefficients);
    std::vector<Complex> screened_contracted;
    auto screened_contracted_memory = watch_memory("screened_contracted", screened_contracted);
    std::vector<Complex> screened_pair_product;
    auto screened_pair_product_memory =
        watch_memory("screened_pair_product", screened_pair_product);
    KMatrixMap screened_batch_blocks;
    auto screened_batch_blocks_memory =
        watch_memory("screened_batch_blocks", screened_batch_blocks);

    const double screened_start = MPI_Wtime();
    double screened_seconds_interaction = 0.0;
    double screened_seconds_coefficients = 0.0;
    double screened_seconds_gemm = 0.0;
    double screened_seconds_exchange = 0.0;
    bool screened_has_cached_q = false;
    KPoint screened_cached_q{0.0, 0.0, 0.0};

    for (unsigned long long screened_batch = 0; screened_batch < screened_rounds;
         ++screened_batch)
    {
        screened_batch_blocks.clear();
        if (screened_batch < screened_batches)
        {
            const std::size_t screened_pair_begin = screened_batch * screened_pair_limit;
            const std::size_t screened_pair_end =
                std::min(screened_pair_begin + screened_pair_limit, screened_pair_k.size());
            for (std::size_t screened_pair = screened_pair_begin;
                 screened_pair < screened_pair_end; ++screened_pair)
            {
                const KPoint &screened_q = screened_pair_q[screened_pair];
                const int screened_k1 = screened_pair_k[screened_pair].first;
                const int screened_k2 = screened_pair_k[screened_pair].second;
                if (!screened_has_cached_q || screened_q != screened_cached_q)
                {
                    const double screened_interaction_start = MPI_Wtime();
                    // W_PQ(q) = sum_R exp(i 2 pi q.R) W_PQ(R) (+ boundary correction)
                    build_dense_interaction_q(lr_.lrik, "Ws_", screened_q, correct_w_,
                                              screened_row_layout, screened_column_layout,
                                              screened_interaction_q);
                    screened_seconds_interaction += MPI_Wtime() - screened_interaction_start;
                    screened_cached_q = screened_q;
                    screened_has_cached_q = true;
                }

                const double screened_coefficients_start = MPI_Wtime();
                build_stacked_mo_coefficients(
                    lr_.Csk_ao_mo, lr_.map_psi, screened_row_layout,
                    is_a ? screened_k2 : momentum_.minus(screened_k2), screened_k1,
                    screened_mo_types[0], screened_mo_types[1], nocc, nvirt, true,
                    screened_left_coefficients);
                build_stacked_mo_coefficients(
                    lr_.Csk_ao_mo, lr_.map_psi, screened_column_layout,
                    is_a ? momentum_.plus(screened_k2) : screened_k2,
                    momentum_.plus(screened_k1), screened_mo_types[2], screened_mo_types[3], nocc, nvirt,
                    false, screened_right_coefficients);
                screened_seconds_coefficients += MPI_Wtime() - screened_coefficients_start;

                const double screened_gemm_start = MPI_Wtime();
                screened_pair_product.resize(screened_left_width * screened_right_width);
                if (contract_left)
                {
                    screened_contracted.resize(screened_auxiliary_columns * screened_left_width);
                    row_major_gemm('T', 'N', screened_left_width, screened_auxiliary_columns,
                                   screened_auxiliary_rows, screened_left_coefficients.data(),
                                   screened_interaction_q.data(), screened_contracted.data());
                    row_major_gemm('N', 'N', screened_left_width, screened_right_width,
                                   screened_auxiliary_columns, screened_contracted.data(),
                                   screened_right_coefficients.data(), screened_pair_product.data());
                }
                else
                {
                    screened_contracted.resize(screened_auxiliary_rows * screened_right_width);
                    row_major_gemm('N', 'N', screened_auxiliary_rows, screened_right_width,
                                   screened_auxiliary_columns, screened_interaction_q.data(),
                                   screened_right_coefficients.data(), screened_contracted.data());
                    row_major_gemm('T', 'N', screened_left_width, screened_right_width,
                                   screened_auxiliary_rows, screened_left_coefficients.data(),
                                   screened_contracted.data(), screened_pair_product.data());
                }
                screened_seconds_gemm += MPI_Wtime() - screened_gemm_start;

                RI::Tensor<Complex> screened_block({nocc, nvirt, nocc, nvirt});
                Complex *screened_block_values = screened_block.ptr();
                const Complex *screened_product_values = screened_pair_product.data();
                // Reorder T into the (j,b,i,a) block:
                //   A: block(j,b,i,a) = T[(j,i)][(b,a)]
                //   B: block(j,b,i,a) = T[(b,i)][(j,a)]
                const long long screened_occupied_count = static_cast<long long>(nocc);
#pragma omp parallel for schedule(static)
                for (long long screened_j = 0; screened_j < screened_occupied_count; ++screened_j)
                    for (std::size_t screened_b = 0; screened_b < nvirt; ++screened_b)
                        for (std::size_t screened_i = 0; screened_i < nocc; ++screened_i)
                        {
                            const std::size_t screened_j_index =
                                static_cast<std::size_t>(screened_j);
                            Complex *screened_block_row =
                                screened_block_values
                                + ((screened_j_index * nvirt + screened_b) * nocc + screened_i)
                                      * nvirt;
                            const Complex *screened_product_row = is_a
                                ? screened_product_values
                                      + (screened_j_index * nocc + screened_i)
                                            * screened_right_width
                                      + screened_b * nvirt
                                : screened_product_values
                                      + (screened_b * nocc + screened_i)
                                            * screened_right_width
                                      + screened_j_index * nvirt;
                            for (std::size_t screened_a = 0; screened_a < nvirt; ++screened_a)
                                screened_block_row[screened_a] = screened_product_row[screened_a];
                        }
                if (screened_use_hermitian && screened_k1 != screened_k2)
                {
                    RI::Tensor<Complex> screened_reverse_block({nocc, nvirt, nocc, nvirt});
                    const std::size_t screened_transition_count = nocc * nvirt;
                    // A(k2,k1) = A(k1,k2)^H after the atom-pair sum. Conjugate
                    // every partial contribution and use the additive MPI route
                    // for its partner too. Diagonal k blocks are never doubled.
                    conjugate_screened_k_block(screened_block_values,
                        screened_reverse_block.ptr(), screened_transition_count);
                    RI::LRI_Cal_Aux::add_Ds(std::move(screened_reverse_block),
                        screened_batch_blocks[screened_k2][screened_k1]);
                }
                RI::LRI_Cal_Aux::add_Ds(std::move(screened_block),
                                        screened_batch_blocks[screened_k1][screened_k2]);
            }
        }
        MemoryTracker::instance().checkpoint();
        // Empty ranks participate too. Every rank uses the same global rounds.
        const double screened_exchange_start = MPI_Wtime();
        transform_k_2dlocal(matrix, screened_batch_blocks, descriptor, nk_, pair_dimension_,
                            coefficient, nk_);
        screened_seconds_exchange += MPI_Wtime() - screened_exchange_start;
        if (rank == 0)
            report_batch_progress("screened", screened_batch, screened_rounds, screened_start);
    }
    screened_batch_blocks.clear();
    if (rank == 0)
        std::cout << "RI streaming screened seconds on rank 0: W(q) "
                  << screened_seconds_interaction << ", MO coefficients "
                  << screened_seconds_coefficients << ", gemm " << screened_seconds_gemm
                  << ", block exchange " << screened_seconds_exchange << std::endl;
}

void MolecularLri::add_shared_hartree(std::vector<Complex> &matrix,
                                      const librpa_int::ArrayDesc &descriptor,
                                      double coefficient, bool is_a)
{
    // Hartree kernel with all atoms on this rank, written directly into the
    // block-cyclic part owned by this rank (no block exchange between ranks).
    // Global row r = (k1, i a), global column c = (k2, j b):
    // Rows use conj(M(k1,k1+Q)). Columns use M(k2,k2+Q) for A,
    // conj(M(k2,k2-Q)) for B. Both contractions use V(Q).
    const std::size_t hartree_pair_width = static_cast<std::size_t>(pair_dimension_);
    const std::size_t hartree_auxiliary_total = kernel_coefficients_.auxiliary_total();
    const std::size_t hartree_local_rows = static_cast<std::size_t>(descriptor.m_loc());
    const std::size_t hartree_local_columns = static_cast<std::size_t>(descriptor.n_loc());
    const std::size_t hartree_local_stride = static_cast<std::size_t>(descriptor.lld());
    const double hartree_factor = coefficient * PARAM.constants.ha_to_ry
                                  / static_cast<double>(nk_);
    if (matrix.size() != hartree_local_stride * hartree_local_columns)
        throw std::invalid_argument("invalid local BSE matrix storage");

    int rank = 0;
    MPI_Comm_rank(descriptor.comm(), &rank);
    // Columns per batch: X and D of one batch stay below about 256 MiB each.
    const std::size_t hartree_batch_byte_target = static_cast<std::size_t>(256) << 20;
    const std::size_t hartree_columns_per_batch = std::max<std::size_t>(
        1, hartree_batch_byte_target
               / (std::max<std::size_t>(1, hartree_auxiliary_total) * sizeof(Complex)));
    if (rank == 0)
        std::cout << "RI shared Hartree: " << hartree_local_rows << " x "
                  << hartree_local_columns << " local matrix on rank 0, "
                  << hartree_columns_per_batch << " columns per batch" << std::endl;

    const Complex *hartree_coulomb_values = nullptr;
    std::vector<Complex> hartree_row_coefficients;
    auto hartree_row_coefficients_memory =
        watch_memory("hartree_row_coefficients", hartree_row_coefficients);
    std::vector<Complex> hartree_column_coefficients;
    auto hartree_column_coefficients_memory =
        watch_memory("hartree_column_coefficients", hartree_column_coefficients);
    std::vector<Complex> hartree_contracted_columns;
    auto hartree_contracted_columns_memory =
        watch_memory("hartree_contracted_columns", hartree_contracted_columns);

    double hartree_seconds_interaction = 0.0;
    double hartree_seconds_coefficients = 0.0;
    double hartree_seconds_gemm = 0.0;
    if (hartree_local_rows > 0 && hartree_local_columns > 0)
    {
        // Fourier transform the bare interaction once for this sector.
        const double hartree_interaction_start = MPI_Wtime();
        if (bare_lookup_)
            hartree_coulomb_values = bare_lookup_(momentum_.q());
        else
        {
            if (bare_cells_.allocated() && hartree_coulomb_.empty())
            {
                const auto &q = momentum_.q();
                bare_cells_.build_interaction_q_direct(q[0], q[1], q[2],
                    options_.bse_w_boundary_average && momentum_.finite(), hartree_coulomb_);
            }
            if (hartree_coulomb_.size() != hartree_auxiliary_total * hartree_auxiliary_total)
                throw std::runtime_error("missing Hartree V(Q)");
            hartree_coulomb_values = hartree_coulomb_.data();
        }
        if (!hartree_coulomb_values) throw std::runtime_error("invalid V(Q) lookup");
        hartree_seconds_interaction += MPI_Wtime() - hartree_interaction_start;

        // Step 1: Y[r][P] = conj(M^P_{ia}(k1,k1+Q))
        const double hartree_row_start = MPI_Wtime();
        fill_hartree_local_coefficients(kernel_coefficients_, momentum_, false, descriptor.l2g_r(), 0,
                                        hartree_local_rows, hartree_pair_width, true,
                                        hartree_row_coefficients);
        hartree_seconds_coefficients += MPI_Wtime() - hartree_row_start;
        MemoryTracker::instance().checkpoint();

        for (std::size_t hartree_column_begin = 0; hartree_column_begin < hartree_local_columns;
             hartree_column_begin += hartree_columns_per_batch)
        {
            const std::size_t hartree_column_end = std::min(
                hartree_column_begin + hartree_columns_per_batch, hartree_local_columns);
            const std::size_t hartree_batch_columns = hartree_column_end - hartree_column_begin;

            // Step 2: X[c][Q] = M^Q_{jb}(k2,k2+Q) for A, conj(M^Q_{jb}(k2,k2-Q)) for B
            const double hartree_column_start = MPI_Wtime();
            fill_hartree_local_coefficients(kernel_coefficients_, momentum_, !is_a, descriptor.l2g_c(),
                                            hartree_column_begin, hartree_column_end,
                                            hartree_pair_width, !is_a,
                                            hartree_column_coefficients);
            hartree_seconds_coefficients += MPI_Wtime() - hartree_column_start;

            const double hartree_gemm_start = MPI_Wtime();
            hartree_contracted_columns.resize(hartree_batch_columns * hartree_auxiliary_total);
            // Step 3: D[c][P] = sum_Q X[c][Q] V_PQ(Q_exc)
            row_major_gemm_strided('N', 'T', hartree_batch_columns, hartree_auxiliary_total,
                                   hartree_auxiliary_total, Complex(1.0, 0.0),
                                   hartree_column_coefficients.data(), hartree_auxiliary_total,
                                   hartree_coulomb_values, hartree_auxiliary_total,
                                   Complex(0.0, 0.0),
                                   hartree_contracted_columns.data(), hartree_auxiliary_total);
            // Step 4: matrix[r][c] += f sum_P D[c][P] Y[r][P]. The local matrix
            // is column-major, i.e. row-major in (c, r) with row stride lld.
            row_major_gemm_strided('N', 'T', hartree_batch_columns, hartree_local_rows,
                                   hartree_auxiliary_total, Complex(hartree_factor, 0.0),
                                   hartree_contracted_columns.data(), hartree_auxiliary_total,
                                   hartree_row_coefficients.data(), hartree_auxiliary_total,
                                   Complex(1.0, 0.0),
                                   matrix.data() + hartree_column_begin * hartree_local_stride,
                                   hartree_local_stride);
            hartree_seconds_gemm += MPI_Wtime() - hartree_gemm_start;
            MemoryTracker::instance().checkpoint();
        }
    }
    report_rank_seconds(descriptor.comm(), "RI shared Hartree",
                        {"V(Q)", "MO coefficients", "gemm"},
                        {hartree_seconds_interaction, hartree_seconds_coefficients,
                         hartree_seconds_gemm});
}

void MolecularLri::compress_screened_auxiliary()
{
    if (screened_auxiliary_compressed_ || options_.bse_ri_compression <= 0.0) return;
    if (!use_shared_interaction_)
        throw std::runtime_error(
            "bse_ri_compression needs the node-shared kernel (W read from files, static "
            "screening, no long-range correction)");
    ScopedTimer timer(global::profiler, "compress_screened_auxiliary",
                      "Compress auxiliary basis", dataset_.comm_h.comm);
    const std::size_t full_auxiliary_total = kernel_coefficients_.auxiliary_total();
    std::vector<std::vector<double>> screened_onsite_interactions;
    for (std::size_t kernel_atom = 0; kernel_atom < kernel_coefficients_.atom_count();
         ++kernel_atom)
        screened_onsite_interactions.push_back(screened_cells_.onsite_interaction(kernel_atom));
    const AuxiliaryCompression auxiliary_compression = build_auxiliary_compression(
        kernel_coefficients_, static_cast<std::size_t>(nk_), screened_onsite_interactions,
        options_.bse_ri_compression, dataset_.comm_h.comm);
    // C_k(a, s, m) = sum_P T(P, a) C_k(P, s, m) ,  W_ab(R) = sum_PQ B(P, a) W_PQ(R) B(Q, b)
    kernel_coefficients_.compress_auxiliary(auxiliary_compression.compressed_auxiliary_counts,
                                            auxiliary_compression.coefficient_vectors);
    screened_cells_.compress_auxiliary(auxiliary_compression.compressed_auxiliary_counts,
                                       auxiliary_compression.interaction_vectors);
    screened_auxiliary_compressed_ = true;

    int rank = 0;
    MPI_Comm_rank(dataset_.comm_h.comm, &rank);
    if (rank == 0)
        std::cout << "RI auxiliary compression: " << full_auxiliary_total << " -> "
                  << kernel_coefficients_.auxiliary_total()
                  << " functions (threshold " << options_.bse_ri_compression << ")"
                  << std::endl;
}

void MolecularLri::add_shared_screened(std::vector<Complex> &matrix,
                                       const librpa_int::ArrayDesc &descriptor,
                                       double coefficient, bool is_a)
{
    // Screened kernel with all atoms on this rank and "q ownership" of the
    // k pairs (build_local_kernel_pairs): each rank holds a contiguous slice
    // of the pairs ordered by (q, k1), so W(q) is built once per q.
    //   A: A^W_{ia,jb}(k1,k2) = sum_{PQ} M^P_{ji}(k2,k1) W_PQ(q) conj(M^Q_{ba}(k2,k1))
    //   B: B^W_{ia,jb}(k1,k2) = sum_{PQ} M^P_{bi}(k2,k1) W_PQ(q) conj(M^Q_{ja}(k2,k1))
    // (the same contraction as add_batched_screened; M from the node-shared
    // AO->MO coefficients). See compute_screened_chunk_blocks for the steps.
    const std::size_t nocc = options_.nocc;
    const std::size_t nvirt = options_.nvirt;
    const std::size_t screened_block_limit =
        static_cast<std::size_t>(options_.bse_ri_batch_blocks);
    const bool screened_use_hermitian = is_a && options_.bse_screened_a_hermitian;
    // Count original and conjugate partner blocks against the memory limit.
    const std::size_t screened_pair_limit = screened_use_hermitian
        ? screened_block_limit / 2 : screened_block_limit;

    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(descriptor.comm(), &rank);
    MPI_Comm_size(descriptor.comm(), &mpi_size);
    unsigned long long screened_global_pairs = 0;
    const std::vector<KernelPair> screened_pairs = build_local_kernel_pairs(
        lr_.kindex_map, fine_qmesh_, screened_use_hermitian, rank, mpi_size,
        screened_global_pairs);
    auto screened_pairs_memory = watch_memory("screened_pairs", screened_pairs);

    // Every rank runs its own batches. The blocks go to their owner ranks
    // through screened_block_exchange, which has no global rounds: a rank
    // never waits for the batch of another rank.
    const unsigned long long screened_batches =
        (screened_pairs.size() + screened_pair_limit - 1) / screened_pair_limit;
    if (rank == 0)
        std::cout << "RI shared screened: " << screened_global_pairs << " k pairs in total"
                  << (screened_use_hermitian ? " (Hermitian half)" : "") << ", "
                  << screened_pairs.size() << " on rank 0, max " << screened_block_limit
                  << " k-pair blocks per batch, " << screened_batches
                  << " batches on rank 0, block exchange without global rounds" << std::endl;
    KernelBlockExchange screened_block_exchange(matrix, descriptor, nk_, pair_dimension_,
                                                coefficient);

    const AuxiliaryLayout screened_layout = build_store_auxiliary_layout(kernel_coefficients_);
    // Pairs per chunk: about screened_chunk_column_target MO-pair columns in
    // one W(q) product, a width at which the BLAS-3 kernel runs efficiently.
    const std::size_t screened_chunk_column_target = 256;
    const std::size_t screened_widest_side = std::max(
        is_a ? nocc * nocc : nvirt * nocc, is_a ? nvirt * nvirt : nocc * nvirt);
    const std::size_t screened_chunk_pair_target = std::max<std::size_t>(
        1, screened_chunk_column_target / std::max<std::size_t>(1, screened_widest_side));

    std::vector<Complex> screened_interaction_q;
    auto screened_interaction_q_memory =
        watch_memory("screened_interaction_q", screened_interaction_q);
    // Shared-interaction mode: partial sums S(q1, q2; R3) of the W(R) store,
    // rebuilt only when (q1, q2) changes along this rank's q-ordered pairs.
    std::vector<Complex> screened_axis_sums;
    auto screened_axis_sums_memory = watch_memory("screened_axis_sums", screened_axis_sums);
    // The partial sums cost n3 * N_aux^2 values on every rank. Above this size
    // W(q) is summed over all cells in one pass instead (no buffer).
    const std::size_t screened_axis_sum_byte_limit =
        static_cast<std::size_t>(1024) * 1024 * 1024;
    const bool screened_use_axis_sums =
        share_screened_
        && screened_cells_.axis_sum_bytes() <= screened_axis_sum_byte_limit;
    int screened_cached_axis_sum_index = -1;
    unsigned long long screened_axis_sum_builds = 0;
    // One set of work buffers per OpenMP thread.
    const std::size_t screened_thread_count =
        static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
    std::vector<std::vector<Complex>> screened_left_coefficients(screened_thread_count);
    auto screened_left_coefficients_memory =
        watch_memory("screened_left_coefficients", screened_left_coefficients);
    std::vector<std::vector<Complex>> screened_right_coefficients(screened_thread_count);
    auto screened_right_coefficients_memory =
        watch_memory("screened_right_coefficients", screened_right_coefficients);
    std::vector<std::vector<Complex>> screened_contracted(screened_thread_count);
    auto screened_contracted_memory = watch_memory("screened_contracted", screened_contracted);
    std::vector<std::vector<Complex>> screened_pair_product(screened_thread_count);
    auto screened_pair_product_memory =
        watch_memory("screened_pair_product", screened_pair_product);
    std::vector<std::vector<Complex>> screened_left_product_work(screened_thread_count);
    auto screened_left_product_work_memory =
        watch_memory("screened_left_product_work", screened_left_product_work);
    std::vector<std::vector<Complex>> screened_right_product_work(screened_thread_count);
    auto screened_right_product_work_memory =
        watch_memory("screened_right_product_work", screened_right_product_work);
    // Blocks of the k pairs of the current q, in pair order; moved into
    // screened_batch_blocks after the threaded loop.
    std::vector<RI::Tensor<Complex>> screened_group_blocks;
    auto screened_group_blocks_memory =
        watch_memory("screened_group_blocks", screened_group_blocks);
    std::vector<RI::Tensor<Complex>> screened_group_reverse_blocks;
    auto screened_group_reverse_blocks_memory =
        watch_memory("screened_group_reverse_blocks", screened_group_reverse_blocks);
    KMatrixMap screened_batch_blocks;
    auto screened_batch_blocks_memory =
        watch_memory("screened_batch_blocks", screened_batch_blocks);

    const double screened_start = MPI_Wtime();
    double screened_seconds_interaction = 0.0;
    double screened_seconds_coefficients = 0.0;
    double screened_seconds_gemm = 0.0;
    double screened_seconds_exchange = 0.0;
    double screened_seconds_final_wait = 0.0;
    unsigned long long screened_interaction_builds = 0;
    int screened_cached_q_index = -1;
    // Steps between two looks at the incoming blocks. A step is one chunk on
    // every thread (threaded group) or one chunk (BLAS-threaded group). The
    // count follows the measured time of a step: about screened_poll_seconds
    // between two looks, at most screened_slice_step_limit steps.
    const double screened_poll_seconds = 0.25;
    const long long screened_slice_step_limit = 8;
    long long screened_slice_steps = 1;
    // Time of the last memory checkpoint in the batch loop.
    double screened_checkpoint_time = 0.0;

    for (unsigned long long screened_batch = 0; screened_batch < screened_batches;
         ++screened_batch)
    {
        screened_batch_blocks.clear();
        // The q groups of this batch.
        {
            const std::size_t screened_pair_begin = screened_batch * screened_pair_limit;
            const std::size_t screened_pair_end =
                std::min(screened_pair_begin + screened_pair_limit, screened_pairs.size());
            std::size_t screened_group_begin = screened_pair_begin;
            while (screened_group_begin < screened_pair_end)
            {
                // The pairs are in q order: [group_begin, group_end) share one W(q).
                const int screened_q_index = screened_pairs[screened_group_begin].kernel_q_index;
                std::size_t screened_group_end = screened_group_begin + 1;
                while (screened_group_end < screened_pair_end
                       && screened_pairs[screened_group_end].kernel_q_index == screened_q_index)
                    ++screened_group_end;
                const std::size_t screened_group_size =
                    screened_group_end - screened_group_begin;

                if (screened_q_index != screened_cached_q_index)
                {
                    const double screened_interaction_start = MPI_Wtime();
                    // W_PQ(q) = sum_R exp(i 2 pi q.R) W_PQ(R) (+ boundary correction)
                    const KPoint transfer = screened_transfer(
                        kernel_q_point(screened_q_index, fine_qmesh_), is_a, momentum_, fine_qmesh_);
                    if (share_screened_ && !screened_use_axis_sums)
                    {
                        // W(q) = sum_R f1 f2 f3 W(R), one pass over the cells
                        screened_cells_.build_interaction_q_direct(
                            transfer[0], transfer[1], transfer[2],
                            options_.bse_w_boundary_average, screened_interaction_q);
                    }
                    else if (share_screened_)
                    {
                        // A fixed Q shifts all groups equally. Equal unshifted
                        // (qx,qy) keys therefore still share the same partial sum.
                        const int screened_axis_sum_index = screened_q_index / fine_qmesh_[2];
                        if (screened_axis_sum_index != screened_cached_axis_sum_index)
                        {
                            // S(q1, q2; R3) = sum_{R1 R2} f1 f2 W(R)
                            screened_cells_.build_axis_sums(
                                transfer[0], transfer[1],
                                options_.bse_w_boundary_average, screened_axis_sums);
                            screened_cached_axis_sum_index = screened_axis_sum_index;
                            ++screened_axis_sum_builds;
                        }
                        // W(q) = sum_{R3} f3 S(q1, q2; R3)
                        screened_cells_.build_interaction_q(
                            transfer[2], options_.bse_w_boundary_average,
                            screened_axis_sums, screened_interaction_q);
                    }
                    else
                    {
                        build_dense_interaction_q(lr_.lrik, "Ws_", transfer, correct_w_,
                                                  screened_layout, screened_layout, screened_interaction_q);
                    }
                    screened_seconds_interaction += MPI_Wtime() - screened_interaction_start;
                    screened_cached_q_index = screened_q_index;
                    ++screened_interaction_builds;
                }

                screened_group_blocks.clear();
                screened_group_blocks.resize(screened_group_size);
                screened_group_reverse_blocks.clear();
                screened_group_reverse_blocks.resize(screened_group_size);

                // Chunks of pairs. A group with at least one pair per thread is
                // spread over the threads (one chunk per thread at a time, BLAS
                // on the calling thread). A smaller group is one chunk whose
                // BLAS products use all threads.
                const bool screened_group_threaded =
                    screened_group_size >= screened_thread_count;
                const std::size_t screened_chunk_pairs = screened_group_threaded
                    ? std::max<std::size_t>(
                          1, std::min(screened_chunk_pair_target,
                                      screened_group_size / screened_thread_count))
                    : std::min(screened_chunk_pair_target, screened_group_size);
                const long long screened_chunk_count = static_cast<long long>(
                    (screened_group_size + screened_chunk_pairs - 1) / screened_chunk_pairs);
                int screened_group_error = 0;
                std::string screened_group_error_message;
                // Seconds of this q group, summed over its threads.
                double screened_group_seconds_coefficients = 0.0;
                double screened_group_seconds_gemm = 0.0;
                // The chunks run in slices; between two slices this rank takes in
                // the blocks that other ranks have sent to it.
                long long screened_slice_begin = 0;
                while (screened_slice_begin < screened_chunk_count)
                {
                    const long long screened_step_chunks = screened_group_threaded
                        ? static_cast<long long>(screened_thread_count) : 1;
                    const long long screened_slice_chunks =
                        screened_slice_steps * screened_step_chunks;
                    const long long screened_slice_end = std::min(
                        screened_slice_begin + screened_slice_chunks, screened_chunk_count);
                    const double screened_slice_start = MPI_Wtime();
#pragma omp parallel for schedule(dynamic) if (screened_group_threaded) \
    reduction(+ : screened_group_seconds_coefficients, screened_group_seconds_gemm)
                    for (long long screened_chunk = screened_slice_begin;
                         screened_chunk < screened_slice_end; ++screened_chunk)
                    {
                        const std::size_t screened_chunk_begin =
                            static_cast<std::size_t>(screened_chunk) * screened_chunk_pairs;
                        const std::size_t screened_chunk_size = std::min(
                            screened_chunk_pairs, screened_group_size - screened_chunk_begin);
                        const std::size_t screened_thread =
                            static_cast<std::size_t>(omp_get_thread_num());
                        // An exception must not leave the OpenMP region.
                        try
                        {
                            compute_screened_chunk_blocks(
                                kernel_coefficients_, momentum_, screened_interaction_q,
                                screened_pairs.data() + screened_group_begin + screened_chunk_begin,
                                screened_chunk_size, is_a, screened_use_hermitian,
                                screened_left_coefficients[screened_thread],
                                screened_right_coefficients[screened_thread],
                                screened_contracted[screened_thread],
                                screened_pair_product[screened_thread],
                                screened_left_product_work[screened_thread],
                                screened_right_product_work[screened_thread],
                                screened_group_blocks.data() + screened_chunk_begin,
                                screened_group_reverse_blocks.data() + screened_chunk_begin,
                                screened_group_seconds_coefficients, screened_group_seconds_gemm);
                        }
                        catch (const std::exception &screened_chunk_exception)
                        {
#pragma omp critical(screened_shared_error_report)
                            {
                                screened_group_error = 1;
                                screened_group_error_message = screened_chunk_exception.what();
                            }
                        }
                    }
                    if (screened_group_error)
                        throw std::runtime_error(screened_group_error_message);
                    const double screened_poll_start = MPI_Wtime();
                    screened_block_exchange.receive_available();
                    screened_seconds_exchange += MPI_Wtime() - screened_poll_start;
                    // steps of the next slice = poll interval / (seconds of one step)
                    const double screened_slice_step_count = std::max(
                        1.0, static_cast<double>(screened_slice_end - screened_slice_begin)
                                 / static_cast<double>(screened_step_chunks));
                    const double screened_step_seconds =
                        (screened_poll_start - screened_slice_start) / screened_slice_step_count;
                    if (screened_step_seconds * static_cast<double>(screened_slice_step_limit)
                        <= screened_poll_seconds)
                        screened_slice_steps = screened_slice_step_limit;
                    else
                        screened_slice_steps = std::max<long long>(
                            1, static_cast<long long>(screened_poll_seconds
                                                      / screened_step_seconds));
                    screened_slice_begin = screened_slice_end;
                }
                // Wall-time share of each stage: thread sum / thread count
                // for a threaded group, the plain sum otherwise.
                const double screened_group_thread_divisor = screened_group_threaded
                    ? static_cast<double>(screened_thread_count) : 1.0;
                screened_seconds_coefficients +=
                    screened_group_seconds_coefficients / screened_group_thread_divisor;
                screened_seconds_gemm +=
                    screened_group_seconds_gemm / screened_group_thread_divisor;

                // Serial: the k-block map is not thread safe. Every (k1,k2)
                // block is produced exactly once in the whole job.
                for (std::size_t screened_group_index = 0;
                     screened_group_index < screened_group_size; ++screened_group_index)
                {
                    const KernelPair &screened_pair =
                        screened_pairs[screened_group_begin + screened_group_index];
                    if (!screened_group_reverse_blocks[screened_group_index].empty())
                        screened_batch_blocks[screened_pair.kernel_k2][screened_pair.kernel_k1] =
                            std::move(screened_group_reverse_blocks[screened_group_index]);
                    screened_batch_blocks[screened_pair.kernel_k1][screened_pair.kernel_k2] =
                        std::move(screened_group_blocks[screened_group_index]);
                }
                screened_group_begin = screened_group_end;
            }
        }
        // The memory checkpoint walks all tracked arrays: with many short
        // batches it runs for the first batch and then about once per second.
        const bool screened_checkpoint_due =
            screened_batch == 0 || MPI_Wtime() - screened_checkpoint_time >= 1.0;
        if (screened_checkpoint_due)
            MemoryTracker::instance().checkpoint();
        // A(k1 ia, k2 jb) += factor * block(k1, k2): local parts now, the
        // other parts as messages to their owner ranks.
        const double screened_exchange_start = MPI_Wtime();
        screened_block_exchange.send_blocks(screened_batch_blocks);
        screened_seconds_exchange += MPI_Wtime() - screened_exchange_start;
        if (screened_checkpoint_due)
        {
            MemoryTracker::instance().checkpoint();
            screened_checkpoint_time = MPI_Wtime();
        }
        if (rank == 0)
            report_batch_progress("screened", screened_batch, screened_batches,
                                  screened_start);
    }
    screened_batch_blocks.clear();
    // Take in the remaining blocks; returns when every rank is done.
    const double screened_final_wait_start = MPI_Wtime();
    screened_block_exchange.finish();
    screened_seconds_final_wait = MPI_Wtime() - screened_final_wait_start;
    unsigned long long screened_exchange_peak_bytes =
        static_cast<unsigned long long>(screened_block_exchange.peak_buffer_bytes());
    unsigned long long screened_largest_exchange_peak_bytes = 0;
    MPI_Reduce(&screened_exchange_peak_bytes, &screened_largest_exchange_peak_bytes, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, descriptor.comm());
    unsigned long long screened_total_interaction_builds = 0;
    MPI_Reduce(&screened_interaction_builds, &screened_total_interaction_builds, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, descriptor.comm());
    unsigned long long screened_total_axis_sum_builds = 0;
    MPI_Reduce(&screened_axis_sum_builds, &screened_total_axis_sum_builds, 1,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, descriptor.comm());
    if (rank == 0)
    {
        std::cout << "RI shared screened: " << screened_total_interaction_builds
                  << " W(q) builds over all ranks" << std::endl;
        if (share_screened_ && screened_use_axis_sums)
            std::cout << "RI shared screened: " << screened_total_axis_sum_builds
                      << " partial W(q) sums over all ranks, "
                      << screened_cells_.axis_sum_bytes() / (1024.0 * 1024.0)
                      << " MiB per rank" << std::endl;
        if (share_screened_ && !screened_use_axis_sums)
            std::cout << "RI shared screened: W(q) summed over all cells in one pass "
                      << "(partial sums would need "
                      << screened_cells_.axis_sum_bytes() / (1024.0 * 1024.0)
                      << " MiB per rank)" << std::endl;
    }
    if (rank == 0)
        std::cout << "RI shared screened: block exchange buffers at most "
                  << screened_largest_exchange_peak_bytes / (1024.0 * 1024.0)
                  << " MiB on a rank" << std::endl;
    report_rank_seconds(descriptor.comm(), "RI shared screened",
                        {"W(q)", "MO coefficients", "gemm", "block exchange",
                         "wait for the last rank"},
                        {screened_seconds_interaction, screened_seconds_coefficients,
                         screened_seconds_gemm, screened_seconds_exchange,
                         screened_seconds_final_wait});
    // Where the exchange seconds go ("take in" contains "wait for arrivals",
    // "add to matrix" and the wait for the last rank).
    report_rank_seconds(descriptor.comm(), "RI shared screened exchange",
                        {"wait for arrivals", "pack", "take in", "add to matrix"},
                        {screened_block_exchange.flow_wait_seconds(),
                         screened_block_exchange.pack_seconds(),
                         screened_block_exchange.receive_seconds(),
                         screened_block_exchange.add_seconds()});
    unsigned long long screened_exchange_counts[2] = {
        screened_block_exchange.sent_message_count(), screened_block_exchange.poll_count()};
    unsigned long long screened_total_exchange_counts[2] = {0, 0};
    MPI_Reduce(screened_exchange_counts, screened_total_exchange_counts, 2,
               MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, descriptor.comm());
    if (rank == 0)
        std::cout << "RI shared screened exchange: " << screened_total_exchange_counts[0]
                  << " messages and " << screened_total_exchange_counts[1]
                  << " looks at the incoming messages over all ranks" << std::endl;
}

void MolecularLri::add_hartree_a(std::vector<Complex> &matrix,
                                 const librpa_int::ArrayDesc &descriptor,
                                 double coefficient)
{
    if (options_.bse_memory_optimized && options_.bse_ri_batch_blocks > 0)
    {
        add_batched(matrix, descriptor, coefficient, true, true);
        return;
    }

    auto blocks = lr_.cal_cvc_mo_k_hartree_onthefly(
        {"O", "V", "O", "V"}, "Vs_", true);
    auto blocks_memory = watch_memory("LibRI.blocks", blocks);
    transform_k_2dlocal(
        matrix, blocks, descriptor, nk_, pair_dimension_, coefficient);
}

void MolecularLri::add_hartree_b(std::vector<Complex> &matrix,
                                 const librpa_int::ArrayDesc &descriptor,
                                 double coefficient)
{
    if (options_.bse_memory_optimized && options_.bse_ri_batch_blocks > 0)
    {
        add_batched(matrix, descriptor, coefficient, true, false);
        return;
    }

    auto blocks = lr_.cal_cvc_mo_k_hartree_onthefly(
        {"O", "V", "O", "V"}, "Vs_", false);
    auto blocks_memory = watch_memory("LibRI.blocks", blocks);
    transform_k_2dlocal(
        matrix, blocks, descriptor, nk_, pair_dimension_, coefficient);
}

// Only the legacy contraction builds W(q) inside LibRI. A stock LibRI
// without the optional hook can still run all batched contractions.
namespace
{
template<class LR, class Correction>
auto set_legacy_correction(LR &lr, const Correction &correction, int)
    -> decltype(lr.screened_q_correction = correction, void())
{
    lr.screened_q_correction = correction;
}

template<class LR, class Correction>
void set_legacy_correction(LR &, const Correction &, ...)
{
    throw std::invalid_argument("legacy W corrections need LibRI screened_q_correction; use batched RI");
}
}

void MolecularLri::prepare_legacy_screening()
{
    if (correct_w_) set_legacy_correction(lr_.lrik, correct_w_, 0);
}

void MolecularLri::add_screened_a(std::vector<Complex> &matrix,
                                  const librpa_int::ArrayDesc &descriptor,
                                  double coefficient)
{
    if (options_.bse_memory_optimized && options_.bse_ri_batch_blocks > 0)
    {
        add_batched(matrix, descriptor, coefficient, false, true);
        return;
    }

    prepare_legacy_screening();
    auto blocks = lr_.cal_cvc_mo_k_onthefly(
        {"O", "O", "V", "V"}, "Ws_", true);
    auto blocks_memory = watch_memory("LibRI.blocks", blocks);
    transform_k_2dlocal(
        matrix, blocks, descriptor, nk_, pair_dimension_, coefficient);
}

void MolecularLri::add_screened_b(std::vector<Complex> &matrix,
                                  const librpa_int::ArrayDesc &descriptor,
                                  double coefficient)
{
    if (options_.bse_memory_optimized && options_.bse_ri_batch_blocks > 0)
    {
        add_batched(matrix, descriptor, coefficient, false, false);
        return;
    }

    prepare_legacy_screening();
    auto blocks = lr_.cal_cvc_mo_k_onthefly(
        {"V", "O", "O", "V"}, "Ws_", false);
    auto blocks_memory = watch_memory("LibRI.blocks", blocks);
    transform_k_2dlocal(
        matrix, blocks, descriptor, nk_, pair_dimension_, coefficient);
}

void MolecularLri::replace_screened(TensorMap<Complex> &screened)
{
    if (options_.bse_2d_lr_correction || options_.bse_3d_lr_correction)
        throw std::runtime_error(
            "dynamical replace_screened cannot be combined with long-range W subtraction/addition");
    if (share_screened_)
        throw std::runtime_error("replace_screened needs the rank-local W(R) map");
    lr_.free_Ws();
    const std::set<int> rows(lr_.list_I.begin(), lr_.list_I.end());
    const std::set<int> cols(lr_.list_J.begin(), lr_.list_J.end());
    lr_.set_Ws(screened, PARAM.constants.coulomb_threshold, rows, cols);
    libbse::MemoryTracker::instance().checkpoint();
    screened.clear();
}

void MolecularLri::release_hartree_coulomb()
{
    bare_lookup_ = {};
    if (bare_cells_.allocated()) bare_cells_.release();
    std::vector<Complex>().swap(hartree_coulomb_);
}

void MolecularLri::release_interactions()
{
    lr_.free_Vs();
    lr_.free_Ws();
    // The one-shot effective BSE (bse_plasma_energy_ev > 0) builds another
    // screened kernel after this call; otherwise the node-shared coefficients
    // are no longer needed and must not stay allocated during the eigensolver.
    if (use_shared_kernel_ && !(options_.bse_plasma_energy_ev > 0))
        kernel_coefficients_.release();
    if (share_screened_) screened_cells_.release();
    release_hartree_coulomb();
}

} // namespace libbse
