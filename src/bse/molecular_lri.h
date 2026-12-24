#pragma once
#include "utils/memory.h"

#include "bse_types.h"
#include "interaction_ownership.h"
#include "kernel_coefficients.h"
#include "exciton_momentum.h"
#include "lr_2d.h"
#include "lr_3d.h"
#include "molecular_lri_comm.h"
#include "screened_cells.h"
#include "io/node_shared_coefficients.h"

#include <librpa_file_reader.hpp>

#include <RI/physics/LR.h>

#include <fstream>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#define LIBBSE_HAS_MOMENTUM_REUSE 1
#define LIBBSE_HAS_TENSOR_MAP_INPUT 1
#define LIBBSE_HAS_SHARED_CELL_INPUT 1

namespace libbse
{

// Put the fine-grid KS states in the producer-compatible band gauge and
// return p_n(k) for psi_n(k) -> p_n(k) psi_n(k).  The returned phases are
// replicated on every MPI rank in (k, selected-band) order so observables
// built from a separately supplied MO operator can be transformed with the
// same gauge.
std::vector<Complex> apply_wavefunction_gauge(
    librpa_int::Dataset &dataset,
    const InputParameters &options,
    const QuasiparticleBands &qp);

// A class that manages the LibRI LR object for molecular BSE calculations.
class MolecularLri
{
public:
    // Tensor maps may share the transformed coefficients, but supply
    // their own C, V and W instead of reading the dataset stores.
    enum class InputSource { dataset, tensor_maps };
    // Only a scan needs every electron k on ranks owning a hole pair.
    // A coupled solve needs the union for Q and -Q on the local pairs.
    enum class MomentumScope { single, all, paired };
    MolecularLri(librpa_int::Dataset &dataset,
                 const InputParameters &options,
                 const QuasiparticleBands &qp,
                 MomentumScope scope = MomentumScope::single,
                 InputSource source = InputSource::dataset);

    // Switch electron permutations without rebuilding the AO-to-MO or
    // interaction data. Paired mode accepts only the initial Q and -Q.
    void set_momentum(const KPoint &q);

    // Atoms whose interaction blocks this rank reads. Shared-interaction mode:
    // all atoms (interaction_ownership() then names the one rank of the node
    // that reads a block). Otherwise the atoms LibRI gave to this rank.
    const std::vector<int> &local_i_atoms() const
    {
        return use_shared_interaction_ ? kernel_all_atoms_ : lr_.list_I;
    }
    const std::vector<int> &local_j_atoms() const
    {
        return use_shared_interaction_ ? kernel_all_atoms_ : lr_.list_J;
    }

    // File-reader mode: one writer per (I,J,R) on each node. The static
    // W and bare V cell stores can also be used with tensor-map input.
    bool shares_interactions() const { return use_shared_interaction_; }
    bool shares_bare_cells() const { return bare_cells_.allocated(); }
    bool shares_screened_cells() const { return share_screened_; }
    // For tensor input and readers returning complete maps, supply at least
    // the indicated atom rows on this node rank. Extra rows are ignored.
    bool owns_cell_row(int atom) const
    {
        return atom % interaction_ownership_.ownership_node_size
               == interaction_ownership_.ownership_node_rank;
    }
    // True after initialize() if the kernels are built on the shared-kernel
    // path: every matrix element then gets one Hartree and one screened term.
    bool uses_shared_kernel() const { return use_shared_kernel_; }
    // True if fill_kernel_coefficients() transforms LibRPA's real RI tensors
    // (dataset.cs_data) itself. initialize() then needs no complex copy of
    // them and gets an empty coefficient map.
    bool transforms_real_coefficients() const { return use_real_coefficients_; }
    // The real RI tensors kept once per node by the reader. When set (and
    // allocated), fill_kernel_coefficients() reads them there instead of in
    // dataset.cs_data and releases the store afterwards.
    void set_shared_coefficients(NodeSharedCoefficients *shared_real_coefficients)
    {
        shared_real_coefficients_ = shared_real_coefficients;
    }
    const InteractionOwnership &interaction_ownership() const
    {
        return interaction_ownership_;
    }
    // Dense V(Q) in atom order, row major, Ha. A fixed sector and its
    // partner can share one matrix. Scans may instead borrow a matrix
    // at each Q from a lookup that remains alive until release.
    void set_hartree_coulomb_q(std::vector<Complex> &&values);
    using BareLookup = std::function<const Complex *(const KPoint &)>;
    void set_bare_lookup(BareLookup lookup);
    void release_hartree_coulomb();
    // Source compatibility for the original vertical interaction reader.
    void set_hartree_coulomb_gamma(std::vector<Complex> &&values)
    {
        set_hartree_coulomb_q(std::move(values));
    }
    void release_hartree_coulomb_gamma() { release_hartree_coulomb(); }

    void prepare_2d_lr(const TensorMap<Complex> &bare_coulomb,
                       TensorMap<Complex> &screened_interaction,
                       bool used_full_v_for_w = false);
    void prepare_3d_lr(const TensorMap<Complex> &bare_coulomb,
                       TensorMap<Complex> &screened_interaction);
    // An optional collective producer can write disjoint W(R) rows
    // directly into the node window instead of supplying a tensor map.
    using ScreenedWriter = std::function<void(ScreenedCellStore &)>;
    void initialize(TensorMap<Complex> &coefficients,
                    TensorMap<Complex> &bare_coulomb,
                    TensorMap<Complex> &screened_interaction,
                    const ScreenedWriter &write_screened = {});

    void add_hartree_a(std::vector<Complex> &matrix,
                       const librpa_int::ArrayDesc &descriptor,
                       double coefficient);
    void add_hartree_b(std::vector<Complex> &matrix,
                       const librpa_int::ArrayDesc &descriptor,
                       double coefficient);
    void add_screened_a(std::vector<Complex> &matrix,
                        const librpa_int::ArrayDesc &descriptor,
                        double coefficient);
    void add_screened_b(std::vector<Complex> &matrix,
                        const librpa_int::ArrayDesc &descriptor,
                        double coefficient);

    // Replace only W after the static solve; retain the already transformed
    // RI coefficients and fine-grid wave functions for the effective kernel.
    void replace_screened(TensorMap<Complex> &screened);
    // BvK period of the W(R) tensors when it differs from the SCF k grid (W built
    // on a coarser q grid); used by the even-grid boundary averaging. Call before
    // initialize().
    void set_screened_period(const std::array<int, 3> &screened_period)
    {
        screened_period_ = screened_period;
    }
    void release_interactions();

private:
    // Memory-bounded path (bse_ri_batch_blocks > 0). The interaction V(Q)
    // or W(q) is assembled once per q as a dense rank-local auxiliary matrix,
    // and each returned k-pair block is formed by two threaded BLAS-3 products.
    void add_batched(std::vector<Complex> &matrix,
                     const librpa_int::ArrayDesc &descriptor,
                     double coefficient, bool hartree, bool is_a);
    void add_batched_hartree(std::vector<Complex> &matrix,
                             const librpa_int::ArrayDesc &descriptor,
                             double coefficient, bool is_a);
    void add_batched_screened(std::vector<Complex> &matrix,
                              const librpa_int::ArrayDesc &descriptor,
                              double coefficient, bool is_a);
    void build_exact_q_map();
    void build_wavefunctions();

    // Shared-kernel path of the memory-bounded mode (use_shared_kernel_):
    // k pairs are distributed by their transfer q, and the AO->MO RI
    // coefficients of all k are stored once per node in shared memory.
    // Collective; true if every rank holds all wavefunctions and, where the
    // path still reads LibRI's rank-local maps, all atoms.
    bool select_shared_kernel(bool shared_interactions) const;
    // True if the input options allow W(R) in the node-shared store.
    bool interaction_options_allow_sharing() const;
    // AO->MO transform of this rank's share of k into kernel_coefficients_.
    void fill_kernel_coefficients();
    // The same transform for the k points [kernel_fill_first,
    // kernel_fill_first + kernel_fill_count), straight from LibRPA's real RI
    // tensors; releases those tensors afterwards.
    void fill_kernel_coefficients_from_real(int kernel_fill_first, int kernel_fill_count);
    // Move this rank's V(R) or W(R) blocks into a node window. Collective.
    void fill_interaction_cells(ScreenedCellStore &store, TensorMap<Complex> &blocks,
                                const Cell &period, bool reader_owns_blocks);
    void add_shared_hartree(std::vector<Complex> &matrix,
                            const librpa_int::ArrayDesc &descriptor,
                            double coefficient, bool is_a);
    // bse_ri_compression > 0: rewrite kernel_coefficients_ and
    // screened_cells_ in the smaller auxiliary basis of the BSE bands.
    // Collective; runs once, before the first screened kernel.
    void compress_screened_auxiliary();
    void add_shared_screened(std::vector<Complex> &matrix,
                             const librpa_int::ArrayDesc &descriptor,
                             double coefficient, bool is_a);

    std::function<void(int, int, const KPoint &, RI::Tensor<Complex> &)> correct_w_;
    void prepare_legacy_screening();

    // Add the boundary correction to w_boundary_pair in place.
    void apply_w_boundary_correction(
        int w_boundary_iatom, int w_boundary_jatom,
        const KPoint &w_boundary_qfrac,
        RI::Tensor<Complex> &w_boundary_pair) const;

    librpa_int::Dataset &dataset_;
    const InputParameters &options_;
    const QuasiparticleBands &qp_;
    TensorMap<Complex> w_boundary_tensors_;
    LongRange2DState lr_2d_;
    LongRange3DState lr_3d_;
    std::array<int, 3> fine_qmesh_{0, 0, 0};
    std::array<int, 3> screened_period_{};
    MomentumScope scope_;
    ExcitonMomentum momentum_;
    int nk_ = 0;
    int pair_dimension_ = 0;
    bool use_shared_kernel_ = false;
    // 0, 1, ..., number of atoms - 1.
    std::vector<int> kernel_all_atoms_;
    KernelCoefficientStore kernel_coefficients_;
    bool use_real_coefficients_ = false;
    NodeSharedCoefficients *shared_real_coefficients_ = nullptr;
    bool use_shared_interaction_ = false;
    bool share_screened_ = false;
    InteractionOwnership interaction_ownership_;
    ScreenedCellStore screened_cells_;
    bool screened_auxiliary_compressed_ = false;
    ScreenedCellStore bare_cells_;
    BareLookup bare_lookup_;
    std::vector<Complex> hartree_coulomb_;
    RI::LR<int, int, 3, Complex> lr_;
    std::ofstream log_;
    std::unique_ptr<MemoryWatch> memory_;
};

} // namespace libbse
