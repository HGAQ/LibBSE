#include "node_shared_coefficients.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <valarray>

namespace libbse
{
namespace
{

// Integers that describe one tensor in the key table exchanged between the
// ranks of a node: I, J, R1, R2, R3, and the three dimensions (P, s, t).
const std::size_t coefficient_key_width = 8;

// Strict order of two rows of a key table by (I, J, R1, R2, R3).
bool coefficient_key_precedes(const long long *coefficient_left_key,
                              const long long *coefficient_right_key)
{
    for (std::size_t coefficient_key_part = 0; coefficient_key_part < 5; ++coefficient_key_part)
    {
        if (coefficient_left_key[coefficient_key_part]
            != coefficient_right_key[coefficient_key_part])
            return coefficient_left_key[coefficient_key_part]
                   < coefficient_right_key[coefficient_key_part];
    }
    return false;
}

// Orders row indices of a key table by the keys of the rows.
struct CoefficientKeyRowOrder
{
    const std::vector<long long> *coefficient_key_table;

    bool operator()(std::size_t coefficient_left_row, std::size_t coefficient_right_row) const
    {
        return coefficient_key_precedes(
            coefficient_key_table->data() + coefficient_left_row * coefficient_key_width,
            coefficient_key_table->data() + coefficient_right_row * coefficient_key_width);
    }
};

int coefficient_mpi_count(std::size_t coefficient_count)
{
    if (coefficient_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("RI coefficient key table exceeds the MPI count range");
    return static_cast<int>(coefficient_count);
}

} // namespace

std::vector<RealCoefficientView> list_real_coefficients(
    const librpa_int::Cs_LRI &coefficient_source)
{
    std::vector<RealCoefficientView> coefficient_views;
    for (const auto &[coefficient_iat, coefficient_atom_tensors] : coefficient_source.data_libri)
    {
        for (const auto &[coefficient_tensor_key, coefficient_tensor] : coefficient_atom_tensors)
        {
            if (coefficient_tensor.shape.size() != 3)
                throw std::runtime_error("an RI coefficient tensor is not of rank three");
            RealCoefficientView coefficient_view;
            coefficient_view.coefficient_iat = static_cast<int>(coefficient_iat);
            coefficient_view.coefficient_jat = static_cast<int>(coefficient_tensor_key.first);
            coefficient_view.coefficient_cell = coefficient_tensor_key.second;
            coefficient_view.coefficient_auxiliary_count = coefficient_tensor.shape[0];
            coefficient_view.coefficient_row_orbitals = coefficient_tensor.shape[1];
            coefficient_view.coefficient_column_orbitals = coefficient_tensor.shape[2];
            coefficient_view.coefficient_values = coefficient_tensor.ptr();
            coefficient_views.push_back(coefficient_view);
        }
    }
    return coefficient_views;
}

bool NodeSharedCoefficients::take_tensors(MPI_Comm parent_comm,
                                          librpa_int::Cs_LRI &coefficient_source,
                                          const std::string &memory_name)
{
    release();

    // The ranks of one node exchange the keys of the tensors they hold.
    MPI_Comm coefficient_node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(parent_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &coefficient_node_comm);
    int coefficient_node_rank = 0;
    int coefficient_node_size = 1;
    MPI_Comm_rank(coefficient_node_comm, &coefficient_node_rank);
    MPI_Comm_size(coefficient_node_comm, &coefficient_node_size);

    const std::vector<RealCoefficientView> coefficient_local_views =
        list_real_coefficients(coefficient_source);
    std::vector<long long> coefficient_local_keys(
        coefficient_local_views.size() * coefficient_key_width);
    for (std::size_t coefficient_local = 0; coefficient_local < coefficient_local_views.size();
         ++coefficient_local)
    {
        const RealCoefficientView &coefficient_view = coefficient_local_views[coefficient_local];
        long long *coefficient_key =
            coefficient_local_keys.data() + coefficient_local * coefficient_key_width;
        coefficient_key[0] = coefficient_view.coefficient_iat;
        coefficient_key[1] = coefficient_view.coefficient_jat;
        coefficient_key[2] = coefficient_view.coefficient_cell[0];
        coefficient_key[3] = coefficient_view.coefficient_cell[1];
        coefficient_key[4] = coefficient_view.coefficient_cell[2];
        coefficient_key[5] = static_cast<long long>(coefficient_view.coefficient_auxiliary_count);
        coefficient_key[6] = static_cast<long long>(coefficient_view.coefficient_row_orbitals);
        coefficient_key[7] = static_cast<long long>(coefficient_view.coefficient_column_orbitals);
    }
    const int coefficient_local_key_count = coefficient_mpi_count(coefficient_local_keys.size());
    std::vector<int> coefficient_rank_key_counts(static_cast<std::size_t>(coefficient_node_size), 0);
    MPI_Allgather(&coefficient_local_key_count, 1, MPI_INT, coefficient_rank_key_counts.data(), 1,
                  MPI_INT, coefficient_node_comm);
    std::vector<int> coefficient_rank_key_offsets(static_cast<std::size_t>(coefficient_node_size), 0);
    std::size_t coefficient_node_key_count = 0;
    for (int coefficient_rank = 0; coefficient_rank < coefficient_node_size; ++coefficient_rank)
    {
        coefficient_rank_key_offsets[static_cast<std::size_t>(coefficient_rank)] =
            coefficient_mpi_count(coefficient_node_key_count);
        coefficient_node_key_count += static_cast<std::size_t>(
            coefficient_rank_key_counts[static_cast<std::size_t>(coefficient_rank)]);
    }
    coefficient_mpi_count(coefficient_node_key_count);
    std::vector<long long> coefficient_node_keys(coefficient_node_key_count);
    MPI_Allgatherv(coefficient_local_keys.data(), coefficient_local_key_count, MPI_LONG_LONG,
                   coefficient_node_keys.data(), coefficient_rank_key_counts.data(),
                   coefficient_rank_key_offsets.data(), MPI_LONG_LONG, coefficient_node_comm);

    // All tensors of the node in the order (I, J, R) of LibRPA's map.
    const std::size_t coefficient_tensor_total = coefficient_node_key_count / coefficient_key_width;
    std::vector<std::size_t> coefficient_sorted_rows(coefficient_tensor_total);
    for (std::size_t coefficient_row = 0; coefficient_row < coefficient_tensor_total;
         ++coefficient_row)
        coefficient_sorted_rows[coefficient_row] = coefficient_row;
    CoefficientKeyRowOrder coefficient_row_order;
    coefficient_row_order.coefficient_key_table = &coefficient_node_keys;
    std::sort(coefficient_sorted_rows.begin(), coefficient_sorted_rows.end(),
              coefficient_row_order);

    // Two equal neighbours in the sorted list: one tensor held by two ranks.
    int coefficient_duplicate_found = 0;
    for (std::size_t coefficient_position = 1; coefficient_position < coefficient_tensor_total;
         ++coefficient_position)
    {
        const long long *coefficient_previous_key =
            coefficient_node_keys.data()
            + coefficient_sorted_rows[coefficient_position - 1] * coefficient_key_width;
        const long long *coefficient_current_key =
            coefficient_node_keys.data()
            + coefficient_sorted_rows[coefficient_position] * coefficient_key_width;
        if (!coefficient_key_precedes(coefficient_previous_key, coefficient_current_key))
            coefficient_duplicate_found = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &coefficient_duplicate_found, 1, MPI_INT, MPI_MAX, parent_comm);
    if (coefficient_duplicate_found != 0)
    {
        MPI_Comm_free(&coefficient_node_comm);
        return false;
    }

    // Offsets of the tensors in the shared array, in real values.
    std::vector<std::size_t> coefficient_tensor_offsets(coefficient_tensor_total, 0);
    std::size_t coefficient_value_total = 0;
    shared_coefficient_tensors_.assign(coefficient_tensor_total, RealCoefficientView());
    for (std::size_t coefficient_position = 0; coefficient_position < coefficient_tensor_total;
         ++coefficient_position)
    {
        const long long *coefficient_key =
            coefficient_node_keys.data()
            + coefficient_sorted_rows[coefficient_position] * coefficient_key_width;
        RealCoefficientView &coefficient_view = shared_coefficient_tensors_[coefficient_position];
        coefficient_view.coefficient_iat = static_cast<int>(coefficient_key[0]);
        coefficient_view.coefficient_jat = static_cast<int>(coefficient_key[1]);
        coefficient_view.coefficient_cell = {static_cast<int>(coefficient_key[2]),
                                             static_cast<int>(coefficient_key[3]),
                                             static_cast<int>(coefficient_key[4])};
        coefficient_view.coefficient_auxiliary_count = static_cast<std::size_t>(coefficient_key[5]);
        coefficient_view.coefficient_row_orbitals = static_cast<std::size_t>(coefficient_key[6]);
        coefficient_view.coefficient_column_orbitals = static_cast<std::size_t>(coefficient_key[7]);
        coefficient_tensor_offsets[coefficient_position] = coefficient_value_total;
        coefficient_value_total += coefficient_view.coefficient_auxiliary_count
                                   * coefficient_view.coefficient_row_orbitals
                                   * coefficient_view.coefficient_column_orbitals;
    }
    // Two real values per complex element of the shared array.
    shared_coefficient_pairs_.allocate(parent_comm, (coefficient_value_total + 1) / 2,
                                       memory_name);
    double *coefficient_shared_values =
        reinterpret_cast<double *>(shared_coefficient_pairs_.data());
    for (std::size_t coefficient_position = 0; coefficient_position < coefficient_tensor_total;
         ++coefficient_position)
        shared_coefficient_tensors_[coefficient_position].coefficient_values =
            coefficient_shared_values + coefficient_tensor_offsets[coefficient_position];

    // Every rank copies the tensors it holds to their places: disjoint writes.
    const std::size_t coefficient_first_local_row = static_cast<std::size_t>(
        coefficient_rank_key_offsets[static_cast<std::size_t>(coefficient_node_rank)])
        / coefficient_key_width;
    for (std::size_t coefficient_position = 0; coefficient_position < coefficient_tensor_total;
         ++coefficient_position)
    {
        const std::size_t coefficient_row = coefficient_sorted_rows[coefficient_position];
        if (coefficient_row < coefficient_first_local_row
            || coefficient_row >= coefficient_first_local_row + coefficient_local_views.size())
            continue;
        const RealCoefficientView &coefficient_local_view =
            coefficient_local_views[coefficient_row - coefficient_first_local_row];
        const std::size_t coefficient_tensor_values =
            coefficient_local_view.coefficient_auxiliary_count
            * coefficient_local_view.coefficient_row_orbitals
            * coefficient_local_view.coefficient_column_orbitals;
        std::copy(coefficient_local_view.coefficient_values,
                  coefficient_local_view.coefficient_values + coefficient_tensor_values,
                  coefficient_shared_values + coefficient_tensor_offsets[coefficient_position]);
    }
    // The private tensors of this rank are no longer needed.
    coefficient_source.clear();
    MPI_Barrier(coefficient_node_comm);
    MPI_Comm_free(&coefficient_node_comm);
    return true;
}

void NodeSharedCoefficients::release()
{
    shared_coefficient_pairs_.release();
    shared_coefficient_tensors_.clear();
}

void NodeSharedCoefficients::copy_to_coefficients(librpa_int::Cs_LRI &coefficient_target) const
{
    for (const RealCoefficientView &coefficient_view : shared_coefficient_tensors_)
    {
        const std::size_t coefficient_tensor_values =
            coefficient_view.coefficient_auxiliary_count * coefficient_view.coefficient_row_orbitals
            * coefficient_view.coefficient_column_orbitals;
        std::shared_ptr<std::valarray<double>> coefficient_private_values =
            std::make_shared<std::valarray<double>>(coefficient_tensor_values);
        std::copy(coefficient_view.coefficient_values,
                  coefficient_view.coefficient_values + coefficient_tensor_values,
                  std::begin(*coefficient_private_values));
        const RI::Shape_Vector coefficient_shape{
            coefficient_view.coefficient_auxiliary_count, coefficient_view.coefficient_row_orbitals,
            coefficient_view.coefficient_column_orbitals};
        // As LibRPA's set_lri_coeff stores a tensor (LibRI routing).
        coefficient_target.data_libri[coefficient_view.coefficient_iat]
                                     [{coefficient_view.coefficient_jat,
                                       coefficient_view.coefficient_cell}] =
            RI::Tensor<double>(coefficient_shape, coefficient_private_values);
    }
    coefficient_target.use_libri = true;
}

} // namespace libbse
