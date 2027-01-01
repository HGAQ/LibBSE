#include "utils/memory_views.h"
#include "matrix_checks.h"

#include "interface/librpa_api.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace libbse
{
namespace
{

MatrixCheckSolution check_matrix(const std::vector<Complex> &matrix,
                               const librpa_int::ArrayDesc &descriptor,
                               double threshold, bool conjugate)
{
    if (descriptor.m() != descriptor.n())
        throw std::invalid_argument("matrix symmetry check requires a square matrix");
    const std::size_t local_size = static_cast<std::size_t>(descriptor.lld())
                                   * descriptor.n_loc();
    if (matrix.size() != local_size)
        throw std::invalid_argument("invalid distributed matrix storage for symmetry check");
    if (threshold < 0.0)
        throw std::invalid_argument("matrix symmetry threshold must be nonnegative");

    int rank = 0;
    MPI_Comm_rank(descriptor.comm(), &rank);
    if (local_size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        std::cerr << "Warning: distributed matrix on rank " << rank << " has "
                  << local_size << " local elements; use more MPI processes.\n";

    // The transposed matrix is formed in panels of about 1/16 of its columns,
    // so the check needs little memory beside the matrix. A panel starts at a
    // multiple of (block size x process columns): its columns then live on the
    // same process columns, in the same order, as in the matrix.
    const int column_cycle = descriptor.nb() * descriptor.npcols();
    const int panel_cycles = std::max(1, (descriptor.n() / 16 + column_cycle - 1) / column_cycle);
    const int panel_width = panel_cycles * column_cycle;
    std::vector<Complex> transposed_panel;
    auto transposed_panel_memory =
        libbse::watch_memory("matrix_checks.transposed_panel", transposed_panel);

    bool local_passed = true;
    double difference_squared = 0.0;
    double sum_squared = 0.0;
    std::size_t panel_first_local_column = 0;
    for (int panel_first_column = 0; panel_first_column < descriptor.n();
         panel_first_column += panel_width)
    {
        const int panel_columns = std::min(panel_width, descriptor.n() - panel_first_column);
        librpa_int::ArrayDesc panel_descriptor(descriptor.ictxt());
        if (panel_descriptor.init(descriptor.m(), panel_columns, descriptor.mb(),
                                  descriptor.nb(), descriptor.irsrc(), descriptor.icsrc()) != 0)
            throw std::runtime_error("failed to initialize the panel of the symmetry check");
        const std::size_t panel_local_columns =
            static_cast<std::size_t>(panel_descriptor.n_loc());
        transposed_panel.resize(static_cast<std::size_t>(panel_descriptor.lld())
                                * panel_local_columns);
        // T(i, j) = A(first + j, i), conjugated for the Hermitian check
        LibRPA_API::distributed_transpose_rows(panel_first_column, conjugate, matrix.data(),
                                               descriptor, transposed_panel.data(),
                                               panel_descriptor);
        MemoryTracker::instance().checkpoint();
        for (std::size_t panel_column = 0; panel_column < panel_local_columns; ++panel_column)
        {
            for (int local_row = 0; local_row < descriptor.m_loc(); ++local_row)
            {
                const Complex matrix_element =
                    matrix[(panel_first_local_column + panel_column) * descriptor.lld()
                           + local_row];
                const Complex transposed_element =
                    transposed_panel[panel_column * panel_descriptor.lld() + local_row];
                const Complex difference = matrix_element - transposed_element;
                if (std::abs(difference) > threshold) local_passed = false;
                difference_squared += std::norm(difference);
                sum_squared += std::norm(matrix_element + transposed_element);
            }
        }
        panel_first_local_column += panel_local_columns;
    }

    double norms[2]{difference_squared, sum_squared};
    MPI_Allreduce(MPI_IN_PLACE, norms, 2, MPI_DOUBLE, MPI_SUM,
                  descriptor.comm());
    int local_flag = local_passed ? 1 : 0;
    int global_flag = 0;
    MPI_Allreduce(&local_flag, &global_flag, 1, MPI_INT, MPI_LAND,
                  descriptor.comm());

    MatrixCheckSolution result;
    result.passed = global_flag != 0;
    result.difference_norm = std::sqrt(norms[0]);
    result.sum_norm = std::sqrt(norms[1]);
    if (result.sum_norm > 0.0)
        result.relative_error = result.difference_norm / result.sum_norm;
    else if (result.difference_norm > 0.0)
        result.relative_error = std::numeric_limits<double>::infinity();

    if (rank == 0)
    {
        const char *kind = conjugate ? "Hermitian" : "Symmetric";
        const char *symbol = conjugate ? "H" : "T";
        const char *matrix_name = conjugate ? "A" : "B";
        std::cout << "|  " << kind << " check: ||" << matrix_name << " - "
                  << matrix_name << '^' << symbol << "||_F = "
                  << result.difference_norm << ", ||" << matrix_name << " + "
                  << matrix_name << '^' << symbol << "||_F = "
                  << result.sum_norm << '\n'
                  << "|   ||" << matrix_name << " - " << matrix_name << '^'
                  << symbol << "||_F / ||" << matrix_name << " + "
                  << matrix_name << '^' << symbol << "||_F = "
                  << result.relative_error << '\n'
                  << "|  CHECK " << (result.passed ? "PASS" : "WARNING")
                  << ": Matrix " << matrix_name << (result.passed ? " is " : " is not ")
                  << (conjugate ? "Hermitian" : "symmetric")
                  << " under threshold " << threshold << '\n';
    }
    return result;
}

} // namespace

MatrixCheckSolution check_hermitian(
    const std::vector<Complex> &matrix,
    const librpa_int::ArrayDesc &descriptor, double threshold)
{
    return check_matrix(matrix, descriptor, threshold, true);
}

MatrixCheckSolution check_symmetric(
    const std::vector<Complex> &matrix,
    const librpa_int::ArrayDesc &descriptor, double threshold)
{
    return check_matrix(matrix, descriptor, threshold, false);
}

} // namespace libbse
