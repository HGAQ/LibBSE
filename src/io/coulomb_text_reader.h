#pragma once

#include <../src/core/atomic_basis.h>
#include <../src/core/ri.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace libbse
{

// Bytes [coulomb_first_byte, coulomb_end_byte) of one Coulomb text file.
struct CoulombTextRange
{
    std::filesystem::path coulomb_text_file;
    std::uintmax_t coulomb_first_byte = 0;
    std::uintmax_t coulomb_end_byte = 0;
    std::uintmax_t coulomb_file_bytes = 0;
};

// Part coulomb_part_index of coulomb_part_count equal parts of the bytes of
// all files taken as one sequence (files in the given order), cut again into
// coulomb_thread_count ranges. A range never crosses a file boundary.
std::vector<CoulombTextRange> split_coulomb_text_ranges(
    const std::vector<std::filesystem::path> &coulomb_text_files,
    const std::vector<std::uintmax_t> &coulomb_text_file_bytes,
    std::size_t coulomb_part_index, std::size_t coulomb_part_count,
    std::size_t coulomb_thread_count);

// Parses the ranges of LibRPA's legacy Coulomb text files ("row files"):
//   n_irk_points
//   nbasbas  first_row  last_row  first_column  last_column     (1-based)
//   iq  q_weight                                                (1-based iq)
//   one line "Re Im" per element, row by row
//   (next block)
// A block belongs to the range that holds the first byte of its header line,
// so ranges that cut the files into disjoint pieces read every block once.
// The elements are stored as LibRPA's read_Vq_row stores them: for every q
// met, a zero block V_IJ(q) of every atom pair of coulomb_atom_pairs is
// created in coulomb_blocks under the key coulomb_q_points[iq - 1], and the
// elements read overwrite their places; elements of other atom pairs are
// skipped. The ranges are parsed by the OpenMP threads of the caller.
//
// Returns the number of bytes covered by the parsed blocks; over ranges that
// cut the files completely the sum is the total size of the files. Throws
// std::runtime_error when a file does not follow the layout above.
std::uintmax_t read_coulomb_text_ranges(
    const std::vector<CoulombTextRange> &coulomb_text_ranges,
    const librpa_int::AtomicBasis &coulomb_basis_aux,
    const std::vector<librpa_int::Vector3_Order<double>> &coulomb_q_points,
    const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
    librpa_int::atpair_k_cplx_mat_t &coulomb_blocks);

} // namespace libbse
