#include "coulomb_text_reader.h"

#include <omp.h>

#include <algorithm>
#include <cerrno>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{

// Reads a text file from a byte position on, line by line, through one buffer.
class CoulombTextLines
{
public:
    CoulombTextLines(const fs::path &coulomb_text_file, std::uintmax_t coulomb_first_byte)
        : coulomb_text_file_(coulomb_text_file),
          coulomb_input_(coulomb_text_file, std::ios::binary),
          // One more character than is read, for the '\0' after a last line
          // that has no newline.
          coulomb_buffer_(coulomb_buffer_bytes_ + 1),
          coulomb_buffer_first_byte_(coulomb_first_byte)
    {
        if (!coulomb_input_)
            throw std::runtime_error("cannot open Coulomb file " + coulomb_text_file.string());
        coulomb_input_.seekg(static_cast<std::streamoff>(coulomb_first_byte), std::ios::beg);
        if (!coulomb_input_)
            throw std::runtime_error("cannot seek in Coulomb file " + coulomb_text_file.string());
    }

    // The next line as a '\0'-terminated string without its newline, and the
    // byte position of its first character. False at the end of the file.
    bool read_line(char *&coulomb_line, std::uintmax_t &coulomb_line_first_byte)
    {
        while (true)
        {
            char *coulomb_unread = coulomb_buffer_.data() + coulomb_unread_begin_;
            const std::size_t coulomb_unread_count = coulomb_unread_end_ - coulomb_unread_begin_;
            char *coulomb_newline = coulomb_unread_count == 0
                ? nullptr
                : static_cast<char *>(std::memchr(coulomb_unread, '\n', coulomb_unread_count));
            if (coulomb_newline != nullptr)
            {
                *coulomb_newline = '\0';
                coulomb_line = coulomb_unread;
                coulomb_line_first_byte = coulomb_buffer_first_byte_ + coulomb_unread_begin_;
                coulomb_unread_begin_ =
                    static_cast<std::size_t>(coulomb_newline - coulomb_buffer_.data()) + 1;
                return true;
            }
            if (coulomb_input_finished_)
            {
                if (coulomb_unread_count == 0) return false;
                // Last line of the file without a newline.
                coulomb_buffer_[coulomb_unread_end_] = '\0';
                coulomb_line = coulomb_unread;
                coulomb_line_first_byte = coulomb_buffer_first_byte_ + coulomb_unread_begin_;
                coulomb_unread_begin_ = coulomb_unread_end_;
                return true;
            }
            refill_buffer();
        }
    }

private:
    // Move the unread characters to the front and read more behind them.
    void refill_buffer()
    {
        const std::size_t coulomb_unread_count = coulomb_unread_end_ - coulomb_unread_begin_;
        if (coulomb_unread_count == coulomb_buffer_bytes_)
            throw std::runtime_error("a line of Coulomb file " + coulomb_text_file_.string()
                                     + " is longer than the read buffer");
        std::memmove(coulomb_buffer_.data(), coulomb_buffer_.data() + coulomb_unread_begin_,
                     coulomb_unread_count);
        coulomb_buffer_first_byte_ += coulomb_unread_begin_;
        coulomb_unread_begin_ = 0;
        coulomb_unread_end_ = coulomb_unread_count;
        const std::size_t coulomb_read_request = coulomb_buffer_bytes_ - coulomb_unread_end_;
        coulomb_input_.read(coulomb_buffer_.data() + coulomb_unread_end_,
                            static_cast<std::streamsize>(coulomb_read_request));
        const std::size_t coulomb_read_count = static_cast<std::size_t>(coulomb_input_.gcount());
        coulomb_unread_end_ += coulomb_read_count;
        if (coulomb_read_count < coulomb_read_request)
        {
            if (coulomb_input_.bad())
                throw std::runtime_error("failed reading Coulomb file "
                                         + coulomb_text_file_.string());
            coulomb_input_finished_ = true;
        }
    }

    static constexpr std::size_t coulomb_buffer_bytes_ = 4u * 1024u * 1024u;
    fs::path coulomb_text_file_;
    std::ifstream coulomb_input_;
    std::vector<char> coulomb_buffer_;
    // Unread characters: coulomb_buffer_[coulomb_unread_begin_ .. coulomb_unread_end_).
    std::size_t coulomb_unread_begin_ = 0;
    std::size_t coulomb_unread_end_ = 0;
    // File position of coulomb_buffer_[0].
    std::uintmax_t coulomb_buffer_first_byte_ = 0;
    bool coulomb_input_finished_ = false;
};

bool is_coulomb_text_space(char coulomb_character)
{
    return coulomb_character == ' ' || coulomb_character == '\t' || coulomb_character == '\r'
           || coulomb_character == '\n' || coulomb_character == '\v'
           || coulomb_character == '\f';
}

// Number of white-space separated tokens of a line.
std::size_t count_coulomb_line_tokens(const char *coulomb_line)
{
    std::size_t coulomb_token_count = 0;
    const char *coulomb_cursor = coulomb_line;
    while (true)
    {
        while (is_coulomb_text_space(*coulomb_cursor)) ++coulomb_cursor;
        if (*coulomb_cursor == '\0') return coulomb_token_count;
        ++coulomb_token_count;
        while (*coulomb_cursor != '\0' && !is_coulomb_text_space(*coulomb_cursor))
            ++coulomb_cursor;
    }
}

// One decimal integer token; the cursor moves behind it.
long read_coulomb_text_integer(const char *&coulomb_cursor, const fs::path &coulomb_text_file)
{
    char *coulomb_token_end = nullptr;
    errno = 0;
    const long coulomb_integer = std::strtol(coulomb_cursor, &coulomb_token_end, 10);
    if (coulomb_token_end == coulomb_cursor || errno == ERANGE
        || (*coulomb_token_end != '\0' && !is_coulomb_text_space(*coulomb_token_end)))
        throw std::runtime_error("expected an integer in Coulomb file "
                                 + coulomb_text_file.string());
    coulomb_cursor = coulomb_token_end;
    return coulomb_integer;
}

// One real number token; the cursor moves behind it. strtod rounds exactly as
// std::stod, which LibRPA's reader uses.
double read_coulomb_text_real(const char *&coulomb_cursor, const fs::path &coulomb_text_file)
{
    char *coulomb_token_end = nullptr;
    errno = 0;
    const double coulomb_real = std::strtod(coulomb_cursor, &coulomb_token_end);
    if (coulomb_token_end == coulomb_cursor || errno == ERANGE
        || (*coulomb_token_end != '\0' && !is_coulomb_text_space(*coulomb_token_end)))
        throw std::runtime_error("expected a real number in Coulomb file "
                                 + coulomb_text_file.string());
    coulomb_cursor = coulomb_token_end;
    return coulomb_real;
}

void require_coulomb_line_end(const char *coulomb_cursor, const fs::path &coulomb_text_file)
{
    while (is_coulomb_text_space(*coulomb_cursor)) ++coulomb_cursor;
    if (*coulomb_cursor != '\0')
        throw std::runtime_error("unexpected text at the end of a line of Coulomb file "
                                 + coulomb_text_file.string());
}

// The next line that is not blank. False at the end of the file.
bool read_coulomb_text_content_line(CoulombTextLines &coulomb_lines, char *&coulomb_line,
                                    std::uintmax_t &coulomb_line_first_byte,
                                    std::size_t &coulomb_line_tokens)
{
    while (coulomb_lines.read_line(coulomb_line, coulomb_line_first_byte))
    {
        coulomb_line_tokens = count_coulomb_line_tokens(coulomb_line);
        if (coulomb_line_tokens > 0) return true;
    }
    return false;
}

// Pointers to the values of the partial blocks V_IJ(q) of all atom pairs for
// one q, at coulomb_pair_values[I * (number of atoms) + J]. Missing blocks are
// created as zero matrices (LibRPA's reader creates them for every q it
// meets). The map is shared by the threads of this rank.
void find_or_create_coulomb_text_blocks(
    const librpa_int::AtomicBasis &coulomb_basis_aux,
    const librpa_int::Vector3_Order<double> &coulomb_q_point,
    const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
    librpa_int::atpair_k_cplx_mat_t &coulomb_blocks,
    std::vector<std::complex<double> *> &coulomb_pair_values)
{
    const std::size_t coulomb_atom_count = coulomb_basis_aux.n_atoms;
    coulomb_pair_values.assign(coulomb_atom_count * coulomb_atom_count, nullptr);
    bool coulomb_create_failed = false;
#pragma omp critical(coulomb_text_block_map)
    {
        // An exception must not leave the critical region.
        try
        {
            for (const librpa_int::atpair_t &coulomb_atom_pair : coulomb_atom_pairs)
            {
                const librpa_int::atom_t coulomb_iat = coulomb_atom_pair.first;
                const librpa_int::atom_t coulomb_jat = coulomb_atom_pair.second;
                std::shared_ptr<librpa_int::ComplexMatrix> &coulomb_block =
                    coulomb_blocks[coulomb_iat][coulomb_jat][coulomb_q_point];
                if (!coulomb_block)
                {
                    coulomb_block = std::make_shared<librpa_int::ComplexMatrix>();
                    coulomb_block->create(
                        static_cast<int>(coulomb_basis_aux[static_cast<int>(coulomb_iat)]),
                        static_cast<int>(coulomb_basis_aux[static_cast<int>(coulomb_jat)]));
                }
                coulomb_pair_values[coulomb_iat * coulomb_atom_count + coulomb_jat] =
                    coulomb_block->c;
            }
        }
        catch (const std::exception &)
        {
            coulomb_create_failed = true;
        }
    }
    if (coulomb_create_failed)
        throw std::runtime_error("cannot allocate the Coulomb blocks of one q point");
}

// Parses the blocks of one range; see read_coulomb_text_ranges. Returns the
// number of bytes from the first block of the range (from byte 0 for a range
// that starts the file) to the first block of the next range.
std::uintmax_t read_coulomb_text_range(
    const CoulombTextRange &coulomb_text_range,
    const librpa_int::AtomicBasis &coulomb_basis_aux,
    const std::vector<librpa_int::Vector3_Order<double>> &coulomb_q_points,
    const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
    librpa_int::atpair_k_cplx_mat_t &coulomb_blocks)
{
    const fs::path &coulomb_text_file = coulomb_text_range.coulomb_text_file;
    const std::uintmax_t coulomb_first_byte = coulomb_text_range.coulomb_first_byte;
    const std::uintmax_t coulomb_end_byte = coulomb_text_range.coulomb_end_byte;
    const bool coulomb_range_starts_file = coulomb_first_byte == 0;
    const std::size_t coulomb_atom_count = coulomb_basis_aux.n_atoms;
    const std::size_t coulomb_basis_total = coulomb_basis_aux.nb_total;
    // Number of auxiliary functions of every atom: the row length of V_IJ(q)
    // is the size of atom J.
    const std::vector<std::size_t> coulomb_atom_sizes = coulomb_basis_aux.get_atom_nbs();

    char *coulomb_line = nullptr;
    std::uintmax_t coulomb_line_first_byte = 0;
    std::size_t coulomb_line_tokens = 0;
    // Read from the byte before the range, so that the first read_line ends
    // at the first line start inside the range.
    CoulombTextLines coulomb_lines(coulomb_text_file,
                                   coulomb_range_starts_file ? 0 : coulomb_first_byte - 1);
    bool coulomb_have_header = false;
    if (coulomb_range_starts_file)
    {
        // First line: the number of irreducible q points (not used).
        if (!read_coulomb_text_content_line(coulomb_lines, coulomb_line, coulomb_line_first_byte,
                                            coulomb_line_tokens))
            throw std::runtime_error("Coulomb file " + coulomb_text_file.string() + " is empty");
        const char *coulomb_cursor = coulomb_line;
        if (coulomb_line_tokens != 1
            || read_coulomb_text_integer(coulomb_cursor, coulomb_text_file) < 0)
            throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                     + " does not start with the number of q points");
        coulomb_have_header = read_coulomb_text_content_line(
            coulomb_lines, coulomb_line, coulomb_line_first_byte, coulomb_line_tokens);
    }
    else
    {
        // The rest of the line that holds the byte before the range.
        if (coulomb_lines.read_line(coulomb_line, coulomb_line_first_byte))
        {
            // Skip the element lines ("Re Im") and the "iq weight" line of
            // the block that started before the range.
            while (true)
            {
                coulomb_have_header = read_coulomb_text_content_line(
                    coulomb_lines, coulomb_line, coulomb_line_first_byte, coulomb_line_tokens);
                if (!coulomb_have_header || coulomb_line_tokens != 2) break;
            }
        }
    }
    if (coulomb_have_header && coulomb_line_tokens != 5)
        throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                 + " has an unexpected line where a block header should be");

    std::uintmax_t coulomb_covered_first_byte = 0;
    if (!coulomb_range_starts_file)
        coulomb_covered_first_byte =
            coulomb_have_header ? coulomb_line_first_byte : coulomb_text_range.coulomb_file_bytes;

    std::vector<std::complex<double> *> coulomb_pair_values;
    std::vector<std::size_t> coulomb_column_atoms;
    std::vector<std::size_t> coulomb_column_locals;
    while (coulomb_have_header && coulomb_line_first_byte < coulomb_end_byte)
    {
        // Header: nbasbas first_row last_row first_column last_column (1-based).
        const char *coulomb_cursor = coulomb_line;
        read_coulomb_text_integer(coulomb_cursor, coulomb_text_file);
        const long coulomb_first_row =
            read_coulomb_text_integer(coulomb_cursor, coulomb_text_file) - 1;
        const long coulomb_last_row =
            read_coulomb_text_integer(coulomb_cursor, coulomb_text_file) - 1;
        const long coulomb_first_column =
            read_coulomb_text_integer(coulomb_cursor, coulomb_text_file) - 1;
        const long coulomb_last_column =
            read_coulomb_text_integer(coulomb_cursor, coulomb_text_file) - 1;
        if (coulomb_first_row < 0 || coulomb_last_row < coulomb_first_row
            || static_cast<std::size_t>(coulomb_last_row) >= coulomb_basis_total
            || coulomb_first_column < 0 || coulomb_last_column < coulomb_first_column
            || static_cast<std::size_t>(coulomb_last_column) >= coulomb_basis_total)
            throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                     + " has a block outside the auxiliary basis");

        // Second line: iq (1-based) and the q weight (not used).
        if (!read_coulomb_text_content_line(coulomb_lines, coulomb_line, coulomb_line_first_byte,
                                            coulomb_line_tokens)
            || coulomb_line_tokens != 2)
            throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                     + " has no q-point line after a block header");
        coulomb_cursor = coulomb_line;
        const long coulomb_iq = read_coulomb_text_integer(coulomb_cursor, coulomb_text_file) - 1;
        read_coulomb_text_real(coulomb_cursor, coulomb_text_file);
        if (coulomb_iq < 0 || static_cast<std::size_t>(coulomb_iq) >= coulomb_q_points.size())
            throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                     + " has a q-point index outside the q-point list");

        find_or_create_coulomb_text_blocks(
            coulomb_basis_aux, coulomb_q_points[static_cast<std::size_t>(coulomb_iq)],
            coulomb_atom_pairs, coulomb_blocks, coulomb_pair_values);

        // Atom J and index inside the atom of every column of the block.
        const std::size_t coulomb_column_count =
            static_cast<std::size_t>(coulomb_last_column - coulomb_first_column + 1);
        coulomb_column_atoms.resize(coulomb_column_count);
        coulomb_column_locals.resize(coulomb_column_count);
        for (std::size_t coulomb_column = 0; coulomb_column < coulomb_column_count;
             ++coulomb_column)
            coulomb_basis_aux.get_local_index(
                static_cast<std::size_t>(coulomb_first_column) + coulomb_column,
                coulomb_column_atoms[coulomb_column], coulomb_column_locals[coulomb_column]);

        for (long coulomb_row = coulomb_first_row; coulomb_row <= coulomb_last_row; ++coulomb_row)
        {
            std::size_t coulomb_row_atom = 0;
            std::size_t coulomb_row_local = 0;
            coulomb_basis_aux.get_local_index(static_cast<std::size_t>(coulomb_row),
                                              coulomb_row_atom, coulomb_row_local);
            for (std::size_t coulomb_column = 0; coulomb_column < coulomb_column_count;
                 ++coulomb_column)
            {
                if (!coulomb_lines.read_line(coulomb_line, coulomb_line_first_byte))
                    throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                             + " ends inside a block");
                coulomb_cursor = coulomb_line;
                const double coulomb_real_part =
                    read_coulomb_text_real(coulomb_cursor, coulomb_text_file);
                const double coulomb_imaginary_part =
                    read_coulomb_text_real(coulomb_cursor, coulomb_text_file);
                require_coulomb_line_end(coulomb_cursor, coulomb_text_file);
                const std::size_t coulomb_column_atom = coulomb_column_atoms[coulomb_column];
                std::complex<double> *coulomb_block_values =
                    coulomb_pair_values[coulomb_row_atom * coulomb_atom_count
                                        + coulomb_column_atom];
                // V_IJ(q)(mu, nu) of global element (row, column); atom pairs
                // outside coulomb_atom_pairs are not stored.
                if (coulomb_block_values != nullptr)
                    coulomb_block_values[coulomb_row_local * coulomb_atom_sizes[coulomb_column_atom]
                                         + coulomb_column_locals[coulomb_column]] =
                        std::complex<double>(coulomb_real_part, coulomb_imaginary_part);
            }
        }

        // The next block header, or the end of the file.
        coulomb_have_header = read_coulomb_text_content_line(
            coulomb_lines, coulomb_line, coulomb_line_first_byte, coulomb_line_tokens);
        if (coulomb_have_header && coulomb_line_tokens != 5)
            throw std::runtime_error("Coulomb file " + coulomb_text_file.string()
                                     + " has an unexpected line after a block");
    }
    const std::uintmax_t coulomb_covered_end_byte =
        coulomb_have_header ? coulomb_line_first_byte : coulomb_text_range.coulomb_file_bytes;
    return coulomb_covered_end_byte - coulomb_covered_first_byte;
}

// floor(coulomb_total_bytes * coulomb_piece / coulomb_piece_total) without
// forming the large product: with total = a n + b,
//   total p / n = a p + b p / n.
std::uintmax_t coulomb_piece_boundary(std::uintmax_t coulomb_total_bytes,
                                      std::uintmax_t coulomb_piece,
                                      std::uintmax_t coulomb_piece_total)
{
    const std::uintmax_t coulomb_quotient = coulomb_total_bytes / coulomb_piece_total;
    const std::uintmax_t coulomb_remainder = coulomb_total_bytes % coulomb_piece_total;
    return coulomb_quotient * coulomb_piece
           + coulomb_remainder * coulomb_piece / coulomb_piece_total;
}

} // namespace

std::vector<CoulombTextRange> split_coulomb_text_ranges(
    const std::vector<fs::path> &coulomb_text_files,
    const std::vector<std::uintmax_t> &coulomb_text_file_bytes,
    std::size_t coulomb_part_index, std::size_t coulomb_part_count,
    std::size_t coulomb_thread_count)
{
    if (coulomb_text_files.size() != coulomb_text_file_bytes.size() || coulomb_part_count == 0
        || coulomb_part_index >= coulomb_part_count || coulomb_thread_count == 0)
        throw std::invalid_argument("inconsistent split of the Coulomb text files");
    std::uintmax_t coulomb_total_bytes = 0;
    for (const std::uintmax_t coulomb_file_bytes : coulomb_text_file_bytes)
        coulomb_total_bytes += coulomb_file_bytes;

    std::vector<CoulombTextRange> coulomb_text_ranges;
    const std::size_t coulomb_piece_total = coulomb_part_count * coulomb_thread_count;
    for (std::size_t coulomb_thread = 0; coulomb_thread < coulomb_thread_count; ++coulomb_thread)
    {
        // Piece p of n of the byte sequence: [total p / n, total (p + 1) / n).
        const std::size_t coulomb_piece = coulomb_part_index * coulomb_thread_count + coulomb_thread;
        const std::uintmax_t coulomb_piece_first =
            coulomb_piece_boundary(coulomb_total_bytes, coulomb_piece, coulomb_piece_total);
        const std::uintmax_t coulomb_piece_end =
            coulomb_piece_boundary(coulomb_total_bytes, coulomb_piece + 1, coulomb_piece_total);
        std::uintmax_t coulomb_file_offset = 0;
        for (std::size_t coulomb_file = 0; coulomb_file < coulomb_text_files.size();
             ++coulomb_file)
        {
            const std::uintmax_t coulomb_file_bytes = coulomb_text_file_bytes[coulomb_file];
            const std::uintmax_t coulomb_overlap_first =
                std::max(coulomb_piece_first, coulomb_file_offset);
            const std::uintmax_t coulomb_overlap_end =
                std::min(coulomb_piece_end, coulomb_file_offset + coulomb_file_bytes);
            if (coulomb_overlap_first < coulomb_overlap_end)
            {
                CoulombTextRange coulomb_text_range;
                coulomb_text_range.coulomb_text_file = coulomb_text_files[coulomb_file];
                coulomb_text_range.coulomb_first_byte = coulomb_overlap_first - coulomb_file_offset;
                coulomb_text_range.coulomb_end_byte = coulomb_overlap_end - coulomb_file_offset;
                coulomb_text_range.coulomb_file_bytes = coulomb_file_bytes;
                coulomb_text_ranges.push_back(coulomb_text_range);
            }
            coulomb_file_offset += coulomb_file_bytes;
        }
    }
    return coulomb_text_ranges;
}

std::uintmax_t read_coulomb_text_ranges(
    const std::vector<CoulombTextRange> &coulomb_text_ranges,
    const librpa_int::AtomicBasis &coulomb_basis_aux,
    const std::vector<librpa_int::Vector3_Order<double>> &coulomb_q_points,
    const std::vector<librpa_int::atpair_t> &coulomb_atom_pairs,
    librpa_int::atpair_k_cplx_mat_t &coulomb_blocks)
{
    std::uintmax_t coulomb_covered_bytes = 0;
    bool coulomb_range_failed = false;
    std::string coulomb_range_error_message;
    const long long coulomb_range_count = static_cast<long long>(coulomb_text_ranges.size());
#pragma omp parallel for schedule(dynamic) reduction(+ : coulomb_covered_bytes)
    for (long long coulomb_range = 0; coulomb_range < coulomb_range_count; ++coulomb_range)
    {
        // An exception must not leave the OpenMP region.
        try
        {
            coulomb_covered_bytes += read_coulomb_text_range(
                coulomb_text_ranges[static_cast<std::size_t>(coulomb_range)], coulomb_basis_aux,
                coulomb_q_points, coulomb_atom_pairs, coulomb_blocks);
        }
        catch (const std::exception &coulomb_range_exception)
        {
#pragma omp critical(coulomb_text_range_error)
            {
                if (!coulomb_range_failed)
                    coulomb_range_error_message = coulomb_range_exception.what();
                coulomb_range_failed = true;
            }
        }
    }
    if (coulomb_range_failed) throw std::runtime_error(coulomb_range_error_message);
    return coulomb_covered_bytes;
}

} // namespace libbse
