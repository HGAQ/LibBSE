// Byte-range parser of LibRPA's legacy Coulomb text files: every way of
// cutting the files into ranges must give the blocks of one whole-file parse.
#include "io/coulomb_text_reader.h"

#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

namespace
{

typedef std::complex<double> Complex;

// Test value of the global element (row, column) at q index iq (0-based).
Complex coulomb_test_value(std::size_t iq, std::size_t row, std::size_t column)
{
    return Complex(0.125 + 1.0e-3 * static_cast<double>(100 * iq + 10 * row + column),
                   -2.5e-7 * static_cast<double>(1 + iq + 3 * row + 7 * column));
}

// One block: rows [first_row, last_row] x columns [first_column, last_column], 0-based.
void write_coulomb_test_block(std::ofstream &coulomb_output, std::size_t coulomb_basis_total,
                              std::size_t iq, std::size_t first_row, std::size_t last_row,
                              std::size_t first_column, std::size_t last_column,
                              bool coulomb_final_newline)
{
    coulomb_output << coulomb_basis_total << "   " << first_row + 1 << "   " << last_row + 1
                   << "  " << first_column + 1 << "   " << last_column + 1 << "\n";
    coulomb_output << iq + 1 << "  " << std::setprecision(15) << 0.25 << "\n";
    for (std::size_t row = first_row; row <= last_row; ++row)
        for (std::size_t column = first_column; column <= last_column; ++column)
        {
            const Complex coulomb_value = coulomb_test_value(iq, row, column);
            coulomb_output << std::setw(25) << std::setprecision(15) << std::fixed
                           << coulomb_value.real() << std::setw(25) << std::scientific
                           << coulomb_value.imag();
            const bool coulomb_last_line = row == last_row && column == last_column;
            if (!coulomb_last_line || coulomb_final_newline) coulomb_output << "\n";
        }
    coulomb_output << std::defaultfloat;
}

std::vector<std::uintmax_t> list_coulomb_test_file_bytes(const std::vector<fs::path> &files)
{
    std::vector<std::uintmax_t> coulomb_file_bytes;
    for (const fs::path &file : files) coulomb_file_bytes.push_back(fs::file_size(file));
    return coulomb_file_bytes;
}

// Exact comparison of two block maps (same keys, sizes and values).
void require_same_coulomb_blocks(const librpa_int::atpair_k_cplx_mat_t &coulomb_reference_blocks,
                                 const librpa_int::atpair_k_cplx_mat_t &coulomb_parsed_blocks,
                                 const std::string &coulomb_case_name)
{
    if (coulomb_reference_blocks.size() != coulomb_parsed_blocks.size())
        throw std::runtime_error(coulomb_case_name + ": different first atoms");
    for (const auto &coulomb_i_entry : coulomb_reference_blocks)
    {
        const auto coulomb_i_found = coulomb_parsed_blocks.find(coulomb_i_entry.first);
        if (coulomb_i_found == coulomb_parsed_blocks.end()
            || coulomb_i_found->second.size() != coulomb_i_entry.second.size())
            throw std::runtime_error(coulomb_case_name + ": different second atoms");
        for (const auto &coulomb_j_entry : coulomb_i_entry.second)
        {
            const auto coulomb_j_found = coulomb_i_found->second.find(coulomb_j_entry.first);
            if (coulomb_j_found == coulomb_i_found->second.end()
                || coulomb_j_found->second.size() != coulomb_j_entry.second.size())
                throw std::runtime_error(coulomb_case_name + ": different q points");
            for (const auto &coulomb_q_entry : coulomb_j_entry.second)
            {
                const auto coulomb_q_found = coulomb_j_found->second.find(coulomb_q_entry.first);
                if (coulomb_q_found == coulomb_j_found->second.end())
                    throw std::runtime_error(coulomb_case_name + ": missing q point");
                const librpa_int::ComplexMatrix &coulomb_reference = *coulomb_q_entry.second;
                const librpa_int::ComplexMatrix &coulomb_parsed = *coulomb_q_found->second;
                if (coulomb_reference.nr != coulomb_parsed.nr
                    || coulomb_reference.nc != coulomb_parsed.nc)
                    throw std::runtime_error(coulomb_case_name + ": different block sizes");
                for (int coulomb_value = 0; coulomb_value < coulomb_reference.size;
                     ++coulomb_value)
                    if (coulomb_reference.c[coulomb_value] != coulomb_parsed.c[coulomb_value])
                        throw std::runtime_error(coulomb_case_name + ": different values");
            }
        }
    }
}

void expect_coulomb_text_failure(const fs::path &coulomb_bad_file,
                                 const librpa_int::AtomicBasis &coulomb_basis_aux,
                                 const std::vector<librpa_int::Vector3_Order<double>> &q_points,
                                 const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
                                 const std::string &coulomb_case_name)
{
    const std::vector<fs::path> coulomb_bad_files{coulomb_bad_file};
    const std::vector<libbse::CoulombTextRange> coulomb_bad_ranges =
        libbse::split_coulomb_text_ranges(coulomb_bad_files,
                                          list_coulomb_test_file_bytes(coulomb_bad_files), 0, 1, 1);
    librpa_int::atpair_k_cplx_mat_t coulomb_bad_blocks;
    bool coulomb_failed = false;
    try
    {
        libbse::read_coulomb_text_ranges(coulomb_bad_ranges, coulomb_basis_aux, q_points,
                                         coulomb_atom_pairs, coulomb_bad_blocks);
    }
    catch (const std::runtime_error &)
    {
        coulomb_failed = true;
    }
    if (!coulomb_failed)
        throw std::runtime_error(coulomb_case_name + ": a malformed file was accepted");
}

void test_coulomb_text_ranges(const fs::path &root)
{
    // Two atoms with 3 and 2 auxiliary functions; atom pairs with I <= J.
    const std::vector<std::size_t> coulomb_atom_sizes{3, 2};
    const librpa_int::AtomicBasis coulomb_basis_aux(coulomb_atom_sizes);
    const std::size_t coulomb_basis_total = 5;
    const std::vector<librpa_int::atpair_t> coulomb_atom_pairs{{0, 0}, {0, 1}, {1, 1}};
    std::vector<librpa_int::Vector3_Order<double>> coulomb_q_points;
    for (int iq = 0; iq < 4; ++iq)
        coulomb_q_points.push_back(librpa_int::Vector3_Order<double>(0.25 * iq, 0.0, 0.125 * iq));

    // File 0: several blocks, a blank line between two of them.
    const fs::path coulomb_file_0 = root / "coulomb_cut_0.txt";
    {
        std::ofstream coulomb_output(coulomb_file_0);
        coulomb_output << "4\n";
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 0, 0, 2, 0, 4, true);
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 1, 0, 1, 0, 4, true);
        coulomb_output << "\n";
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 3, 0, 4, 0, 2, true);
    }
    // File 1: only the number of q points.
    const fs::path coulomb_file_1 = root / "coulomb_cut_1.txt";
    {
        std::ofstream coulomb_output(coulomb_file_1);
        coulomb_output << "4\n";
    }
    // File 2: the other rows; the last line has no newline.
    const fs::path coulomb_file_2 = root / "coulomb_cut_2.txt";
    {
        std::ofstream coulomb_output(coulomb_file_2);
        coulomb_output << "4\n";
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 0, 3, 4, 0, 4, true);
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 1, 2, 4, 0, 4, true);
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 2, 0, 4, 0, 4, true);
        write_coulomb_test_block(coulomb_output, coulomb_basis_total, 3, 0, 4, 3, 4, false);
    }
    const std::vector<fs::path> coulomb_files{coulomb_file_0, coulomb_file_1, coulomb_file_2};
    const std::vector<std::uintmax_t> coulomb_file_bytes =
        list_coulomb_test_file_bytes(coulomb_files);
    std::uintmax_t coulomb_total_bytes = 0;
    for (const std::uintmax_t coulomb_bytes : coulomb_file_bytes)
        coulomb_total_bytes += coulomb_bytes;

    // Reference: every file as one range.
    librpa_int::atpair_k_cplx_mat_t coulomb_reference_blocks;
    const std::uintmax_t coulomb_reference_bytes = libbse::read_coulomb_text_ranges(
        libbse::split_coulomb_text_ranges(coulomb_files, coulomb_file_bytes, 0, 1, 1),
        coulomb_basis_aux, coulomb_q_points, coulomb_atom_pairs, coulomb_reference_blocks);
    if (coulomb_reference_bytes != coulomb_total_bytes)
        throw std::runtime_error("whole files: covered bytes differ from the file sizes");
    // The values written, for the kept atom pairs (I <= J).
    for (std::size_t iq = 0; iq < coulomb_q_points.size(); ++iq)
        for (std::size_t row = 0; row < coulomb_basis_total; ++row)
            for (std::size_t column = 0; column < coulomb_basis_total; ++column)
            {
                const std::size_t coulomb_row_atom = row < 3 ? 0 : 1;
                const std::size_t coulomb_column_atom = column < 3 ? 0 : 1;
                if (coulomb_row_atom > coulomb_column_atom) continue;
                const librpa_int::ComplexMatrix &coulomb_block =
                    *coulomb_reference_blocks.at(coulomb_row_atom).at(coulomb_column_atom)
                         .at(coulomb_q_points[iq]);
                const Complex coulomb_parsed = coulomb_block(
                    static_cast<int>(row - (coulomb_row_atom == 0 ? 0 : 3)),
                    static_cast<int>(column - (coulomb_column_atom == 0 ? 0 : 3)));
                // The text has 15 decimals.
                if (std::abs(coulomb_parsed - coulomb_test_value(iq, row, column)) > 1.0e-14)
                    throw std::runtime_error("whole files: a value differs from the written one");
            }
    if (coulomb_reference_blocks.count(1) != 0 && coulomb_reference_blocks.at(1).count(0) != 0)
        throw std::runtime_error("whole files: an atom pair outside the list was stored");

    // Every cut into parts x threads ranges, down to ranges of a few bytes.
    const std::size_t coulomb_part_counts[] = {1, 2, 3, 5, 8, 13, 64, 257, 1024};
    for (const std::size_t coulomb_part_count : coulomb_part_counts)
        for (std::size_t coulomb_thread_count = 1; coulomb_thread_count <= 3;
             ++coulomb_thread_count)
        {
            librpa_int::atpair_k_cplx_mat_t coulomb_parsed_blocks;
            std::uintmax_t coulomb_covered_bytes = 0;
            for (std::size_t coulomb_part = 0; coulomb_part < coulomb_part_count; ++coulomb_part)
                coulomb_covered_bytes += libbse::read_coulomb_text_ranges(
                    libbse::split_coulomb_text_ranges(coulomb_files, coulomb_file_bytes,
                                                      coulomb_part, coulomb_part_count,
                                                      coulomb_thread_count),
                    coulomb_basis_aux, coulomb_q_points, coulomb_atom_pairs,
                    coulomb_parsed_blocks);
            const std::string coulomb_case_name =
                std::to_string(coulomb_part_count) + " parts x "
                + std::to_string(coulomb_thread_count) + " threads";
            if (coulomb_covered_bytes != coulomb_total_bytes)
                throw std::runtime_error(coulomb_case_name
                                         + ": covered bytes differ from the file sizes");
            require_same_coulomb_blocks(coulomb_reference_blocks, coulomb_parsed_blocks,
                                        coulomb_case_name);
        }

    // Malformed files are rejected (the caller then uses LibRPA's reader).
    const fs::path coulomb_bad_file = root / "coulomb_bad.txt";
    {
        std::ofstream coulomb_output(coulomb_bad_file);
        coulomb_output << "4\n5 1 1 1 2\n1 0.25\n 1.0 0.0\n";
    }
    expect_coulomb_text_failure(coulomb_bad_file, coulomb_basis_aux, coulomb_q_points,
                                coulomb_atom_pairs, "file that ends inside a block");
    {
        std::ofstream coulomb_output(coulomb_bad_file);
        coulomb_output << "4\n5 1 1 1 2\n1 0.25\n 1.0 0.0 3.0\n 1.0 0.0\n";
    }
    expect_coulomb_text_failure(coulomb_bad_file, coulomb_basis_aux, coulomb_q_points,
                                coulomb_atom_pairs, "element line with three numbers");
    {
        std::ofstream coulomb_output(coulomb_bad_file);
        coulomb_output << "4\n5 1 6 1 1\n1 0.25\n";
        for (int row = 0; row < 6; ++row) coulomb_output << " 1.0 0.0\n";
    }
    expect_coulomb_text_failure(coulomb_bad_file, coulomb_basis_aux, coulomb_q_points,
                                coulomb_atom_pairs, "row outside the basis");
    {
        std::ofstream coulomb_output(coulomb_bad_file);
        coulomb_output << "4\n5 1 1 1 1\n9 0.25\n 1.0 0.0\n";
    }
    expect_coulomb_text_failure(coulomb_bad_file, coulomb_basis_aux, coulomb_q_points,
                                coulomb_atom_pairs, "q index outside the list");
    {
        std::ofstream coulomb_output(coulomb_bad_file);
        coulomb_output << "4\n5 1 1 1 1 1 0.25\n 1.0 0.0\n";
    }
    expect_coulomb_text_failure(coulomb_bad_file, coulomb_basis_aux, coulomb_q_points,
                                coulomb_atom_pairs, "header and q point on one line");
    {
        std::ofstream coulomb_output(coulomb_bad_file);
        coulomb_output << "4\n5 1 1 1 1\n1 0.25\n 1.0D+00 0.0\n";
    }
    expect_coulomb_text_failure(coulomb_bad_file, coulomb_basis_aux, coulomb_q_points,
                                coulomb_atom_pairs, "Fortran D exponent");
}

} // namespace

int main()
{
    const fs::path root =
        fs::temp_directory_path() / ("libbse_coulomb_text_test_" + std::to_string(getpid()));
    fs::create_directories(root);
    int coulomb_test_exit = 0;
    try
    {
        test_coulomb_text_ranges(root);
        std::cout << "test_coulomb_text_reader passed" << std::endl;
    }
    catch (const std::exception &coulomb_test_exception)
    {
        std::cerr << "test_coulomb_text_reader failed: " << coulomb_test_exception.what()
                  << std::endl;
        coulomb_test_exit = 1;
    }
    fs::remove_all(root);
    return coulomb_test_exit;
}
