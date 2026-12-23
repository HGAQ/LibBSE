#pragma once

#include <librpa_file_reader.hpp>

#include <mpi.h>

#include <memory>
#include <string>

namespace libbse
{
class NodeSharedCoulomb;
class NodeSharedCoefficients;

// What one LibBSE run needs from the producer files, beyond the always-read
// structure, basis, SCF energies and (optionally) RI data.
struct CalculationReadOptions
{
    librpa::FileReaderOptions librpa_files;
    // SCF-grid KS eigenvectors and velocity_matrix: coarse-grid optics or chi0 head/wing.
    bool read_scf_optics = true;
    // SCF-grid KS eigenvectors alone (no velocity_matrix): built-in chi0 (screened_format none).
    bool read_scf_eigenvectors = false;
    // Scratch directory for the distributed V(q) read: with several MPI ranks
    // every Coulomb file is parsed once per node (legacy text in byte ranges
    // by all ranks and threads, other files one file per rank) and the blocks
    // are summed over the ranks. Empty: every rank parses every file.
    // The node-shared RI coefficient read puts its file links here as well.
    std::string coulomb_view_dir;
    // With the distributed V(q) read: keep the cut Coulomb blocks in this
    // node-shared store and leave Dataset::vq_cut empty. nullptr: every rank
    // gets its own copy in Dataset::vq_cut.
    NodeSharedCoulomb *shared_cut_coulomb = nullptr;
    // With several MPI ranks and replicated RI coefficients (no
    // distribute_lri): every real RI tensor is read by one rank of a node and
    // kept in this node-shared store; Dataset::cs_data is left empty.
    // nullptr: every rank reads all tensors into Dataset::cs_data.
    NodeSharedCoefficients *shared_real_coefficients = nullptr;
};

// LibBSE's copy of LibRPA's read_dataset_from_files with on-demand SCF optics.
// The format parsers are LibRPA's, except for legacy V(q) text files in the
// distributed read (coulomb_text_reader.h; LibRPA's parser is the fallback).
std::shared_ptr<librpa_int::Dataset> read_calculation_files(
    MPI_Comm comm, const CalculationReadOptions &read_options);

} // namespace libbse
