#pragma once

#include "bse/bse_types.h"
#include "io/node_shared_coefficients.h"
#include "io/node_shared_coulomb.h"

#include <librpa_file_reader.hpp>

#include <array>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace libbse
{
struct InteractionOwnership;
}

namespace LibRPA_API
{

void initialize();
void finalize();

struct ReaderOptions
{
    std::string input_dir;
    std::string output_dir;
    std::string input_format = "librpa";
    bool read_ri = true;
    bool read_band_data = true;
};

// With shared_cut_coulomb and several MPI ranks, the cut Coulomb blocks V(q)
// stay in that node-shared store and Dataset::vq_cut is left empty; the
// caller then either uses the store or copies it into Dataset::vq_cut.
// shared_real_coefficients does the same for the real RI tensors and
// Dataset::cs_data (not when the tensors are distributed for head and wings).
std::shared_ptr<librpa_int::Dataset> read_dataset(
    MPI_Comm comm, const ReaderOptions &options,
    libbse::NodeSharedCoulomb *shared_cut_coulomb = nullptr,
    libbse::NodeSharedCoefficients *shared_real_coefficients = nullptr);

libbse::TensorMap<libbse::Complex> build_bare_coulomb(
    librpa_int::Dataset &dataset);

libbse::TensorMap<libbse::Complex> build_bare_full_coulomb(
    librpa_int::Dataset &dataset);

// Dense cut Coulomb matrix in atom order (row major), or an empty
// vector if Q needs interpolation from the SCF cell.
std::vector<libbse::Complex> build_bare_coulomb_q(
    const librpa_int::Dataset &dataset,
    const std::vector<libbse::CoulombBlockView> &coulomb_block_views,
    const std::array<double, 3> &momentum);
std::vector<libbse::Complex> build_bare_coulomb_gamma(
    const librpa_int::Dataset &dataset,
    const std::vector<libbse::CoulombBlockView> &coulomb_block_views);

// V_IJ(R) of build_bare_coulomb for one atom pair and one cell at a time:
//   V_IJ(R) = Re[(1/N_q) * sum_q exp(-2*pi*i*q.R) * V_IJ(q)]
// A caller that needs V(R) only as a part of another quantity (W = V + Wc)
// then never holds the V(R) of all atom pairs and cells.
// Non-owning: the blocks behind coulomb_block_views must stay unchanged
// while this object is used.
class BareCoulombCellTransform
{
public:
    BareCoulombCellTransform(const librpa_int::Dataset &dataset,
                             const std::vector<libbse::CoulombBlockView> &coulomb_block_views);

    // coulomb_cell_block(P, Q) += V_{IJ,PQ}(R); the block is n_I x n_J.
    // Thread safe.
    void add_cell_block(int iat, int jat, const std::array<int, 3> &coulomb_cell,
                        RI::Tensor<libbse::Complex> &coulomb_cell_block) const;

private:
    // Brillouin-zone terms of one stored atom pair (I, J).
    struct CoulombPairTerms
    {
        std::size_t n_mu = 0;
        std::size_t n_nu = 0;
        std::vector<const libbse::Complex *> term_values;
        std::vector<librpa_int::Vector3_Order<double>> term_q_points;
        std::vector<int> term_is_stored_q;
    };

    const librpa_int::PeriodicBoundaryData &coulomb_pbc_;
    std::map<std::pair<int, int>, CoulombPairTerms> coulomb_pair_terms_;
};

// Local atom-pair blocks keyed by Cartesian q in LibRPA's reciprocal units.
using ScreenedQBlocks = librpa_int::atom_mapping<
    std::map<librpa_int::Vector3_Order<double>, librpa_int::Matz>>::pair_t_old;
// With screened_ownership, only the (atom pair, R) blocks owned by this rank
// are built and returned.
libbse::TensorMap<libbse::Complex> transform_screened_q_to_r(
    librpa_int::Dataset &dataset, const librpa_int::PeriodicBoundaryData &pbc,
    const ScreenedQBlocks &wq,
    const libbse::InteractionOwnership *screened_ownership = nullptr);
// The same transform for W(q) blocks given as views (row major), for example
// the blocks of a node-shared store.
libbse::TensorMap<libbse::Complex> transform_screened_q_to_r(
    librpa_int::Dataset &dataset, const librpa_int::PeriodicBoundaryData &pbc,
    const std::vector<libbse::CoulombBlockView> &screened_block_views,
    const libbse::InteractionOwnership *screened_ownership);

librpa_int::ComplexMatrix inverse(const librpa_int::ComplexMatrix &matrix);
librpa_int::ComplexMatrix conjugate(const librpa_int::ComplexMatrix &matrix);
librpa_int::ComplexMatrix transpose(const librpa_int::ComplexMatrix &matrix);
void scale_accumulate(libbse::Complex factor,
                      const librpa_int::ComplexMatrix &source,
                      librpa_int::ComplexMatrix &target);

void redistribute(int rows, int columns,
                  const libbse::Complex *source, int source_row, int source_column,
                  const librpa_int::ArrayDesc &source_descriptor,
                  libbse::Complex *target, int target_row, int target_column,
                  const librpa_int::ArrayDesc &target_descriptor);
void redistribute(int rows, int columns,
                  const double *source, int source_row, int source_column,
                  const librpa_int::ArrayDesc &source_descriptor,
                  double *target, int target_row, int target_column,
                  const librpa_int::ArrayDesc &target_descriptor);

// target(i, j) = source(first_source_row + j, i), or its complex conjugate:
// the rows of source that start at first_source_row become the columns of target.
void distributed_transpose_rows(
    int first_source_row, bool conjugate, const libbse::Complex *source,
    const librpa_int::ArrayDesc &source_descriptor, libbse::Complex *target,
    const librpa_int::ArrayDesc &target_descriptor);

void multiply(char trans_a, char trans_b, int m, int n, int k,
              double alpha,
              const double *a, const librpa_int::ArrayDesc &a_descriptor,
              const double *b, const librpa_int::ArrayDesc &b_descriptor,
              double beta,
              double *c, const librpa_int::ArrayDesc &c_descriptor);
void multiply(char trans_a, char trans_b, int m, int n, int k,
              libbse::Complex alpha,
              const libbse::Complex *a, const librpa_int::ArrayDesc &a_descriptor,
              const libbse::Complex *b, const librpa_int::ArrayDesc &b_descriptor,
              libbse::Complex beta,
              libbse::Complex *c, const librpa_int::ArrayDesc &c_descriptor);

} // namespace LibRPA_API
