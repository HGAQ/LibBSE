#pragma once

#include <librpa_file_reader.hpp>

#include <mpi.h>

#include <memory>
#include <string>

namespace libbse
{

// What one LibBSE run needs from the producer files, beyond the always-read
// structure, basis, SCF energies and (optionally) RI data.
struct CalculationReadOptions
{
    librpa::FileReaderOptions librpa_files;
    // SCF-grid KS eigenvectors and velocity_matrix: coarse-grid optics or chi0 head/wing.
    bool read_scf_optics = true;
    // SCF-grid KS eigenvectors alone (no velocity_matrix): built-in chi0 (screened_format none).
    bool read_scf_eigenvectors = false;
};

// LibBSE's copy of LibRPA's read_dataset_from_files with on-demand SCF optics.
// The format parsers themselves are LibRPA's.
std::shared_ptr<librpa_int::Dataset> read_calculation_files(
    MPI_Comm comm, const CalculationReadOptions &read_options);

} // namespace libbse
