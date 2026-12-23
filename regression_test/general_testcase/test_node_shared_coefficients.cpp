// Node-shared store of the real RI tensors: tensors spread over the MPI ranks
// of a node must come back as one list in LibRPA's map order, with the same
// values, and a tensor held by two ranks must be refused.
#include "io/node_shared_coefficients.h"

#include <mpi.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>

namespace
{

// Key and sizes of one test tensor C^I_P(s, t; J, R).
struct CoefficientTestKey
{
    int coefficient_iat = 0;
    int coefficient_jat = 0;
    std::array<int, 3> coefficient_cell{0, 0, 0};
};

// Auxiliary functions and orbitals of the two test atoms.
const std::size_t coefficient_test_auxiliary_counts[2] = {3, 2};
const std::size_t coefficient_test_orbital_counts[2] = {2, 3};

// Test value of element number coefficient_element of the tensor of one key.
double coefficient_test_value(const CoefficientTestKey &coefficient_key,
                              std::size_t coefficient_element)
{
    return 0.5 + 1.0e-2 * coefficient_key.coefficient_iat
           - 3.0e-3 * coefficient_key.coefficient_jat
           + 1.0e-4 * (coefficient_key.coefficient_cell[0]
                       + 7 * coefficient_key.coefficient_cell[1]
                       + 49 * coefficient_key.coefficient_cell[2])
           + 1.0e-7 * static_cast<double>(coefficient_element);
}

// The test keys, in an order that is not the map order.
std::vector<CoefficientTestKey> list_coefficient_test_keys()
{
    const std::array<int, 3> coefficient_test_cells[5] = {
        {1, 0, 0}, {0, 0, 0}, {-1, 2, 0}, {0, -1, 1}, {-2, -2, -2}};
    std::vector<CoefficientTestKey> coefficient_test_keys;
    for (int coefficient_cell = 0; coefficient_cell < 5; ++coefficient_cell)
    {
        for (int coefficient_jat = 1; coefficient_jat >= 0; --coefficient_jat)
        {
            for (int coefficient_iat = 1; coefficient_iat >= 0; --coefficient_iat)
            {
                CoefficientTestKey coefficient_key;
                coefficient_key.coefficient_iat = coefficient_iat;
                coefficient_key.coefficient_jat = coefficient_jat;
                coefficient_key.coefficient_cell = coefficient_test_cells[coefficient_cell];
                coefficient_test_keys.push_back(coefficient_key);
            }
        }
    }
    return coefficient_test_keys;
}

// Put the tensor of one key into a LibRPA coefficient map.
void add_coefficient_test_tensor(librpa_int::Cs_LRI &coefficient_map,
                                 const CoefficientTestKey &coefficient_key)
{
    const std::size_t coefficient_auxiliary_count =
        coefficient_test_auxiliary_counts[coefficient_key.coefficient_iat];
    const std::size_t coefficient_row_orbitals =
        coefficient_test_orbital_counts[coefficient_key.coefficient_iat];
    const std::size_t coefficient_column_orbitals =
        coefficient_test_orbital_counts[coefficient_key.coefficient_jat];
    const std::size_t coefficient_value_count =
        coefficient_auxiliary_count * coefficient_row_orbitals * coefficient_column_orbitals;
    std::shared_ptr<std::valarray<double>> coefficient_test_values =
        std::make_shared<std::valarray<double>>(coefficient_value_count);
    for (std::size_t coefficient_element = 0; coefficient_element < coefficient_value_count;
         ++coefficient_element)
        (*coefficient_test_values)[coefficient_element] =
            coefficient_test_value(coefficient_key, coefficient_element);
    const RI::Shape_Vector coefficient_shape{coefficient_auxiliary_count,
                                             coefficient_row_orbitals,
                                             coefficient_column_orbitals};
    coefficient_map.data_libri[coefficient_key.coefficient_iat]
                              [{coefficient_key.coefficient_jat, coefficient_key.coefficient_cell}] =
        RI::Tensor<double>(coefficient_shape, coefficient_test_values);
    coefficient_map.use_libri = true;
}

void require_coefficient_test(bool coefficient_condition, const std::string &coefficient_message)
{
    if (!coefficient_condition) throw std::runtime_error(coefficient_message);
}

// Two view lists must name the same tensors in the same order, with equal values.
void require_equal_coefficient_views(
    const std::vector<libbse::RealCoefficientView> &coefficient_reference_views,
    const std::vector<libbse::RealCoefficientView> &coefficient_candidate_views,
    const std::string &coefficient_case)
{
    require_coefficient_test(
        coefficient_reference_views.size() == coefficient_candidate_views.size(),
        coefficient_case + ": number of tensors differs");
    for (std::size_t coefficient_tensor = 0; coefficient_tensor < coefficient_reference_views.size();
         ++coefficient_tensor)
    {
        const libbse::RealCoefficientView &coefficient_reference =
            coefficient_reference_views[coefficient_tensor];
        const libbse::RealCoefficientView &coefficient_candidate =
            coefficient_candidate_views[coefficient_tensor];
        require_coefficient_test(
            coefficient_reference.coefficient_iat == coefficient_candidate.coefficient_iat
                && coefficient_reference.coefficient_jat == coefficient_candidate.coefficient_jat
                && coefficient_reference.coefficient_cell == coefficient_candidate.coefficient_cell,
            coefficient_case + ": tensor order differs from the map order");
        require_coefficient_test(
            coefficient_reference.coefficient_auxiliary_count
                    == coefficient_candidate.coefficient_auxiliary_count
                && coefficient_reference.coefficient_row_orbitals
                       == coefficient_candidate.coefficient_row_orbitals
                && coefficient_reference.coefficient_column_orbitals
                       == coefficient_candidate.coefficient_column_orbitals,
            coefficient_case + ": tensor shape differs");
        const std::size_t coefficient_value_count =
            coefficient_reference.coefficient_auxiliary_count
            * coefficient_reference.coefficient_row_orbitals
            * coefficient_reference.coefficient_column_orbitals;
        for (std::size_t coefficient_element = 0; coefficient_element < coefficient_value_count;
             ++coefficient_element)
            require_coefficient_test(
                coefficient_reference.coefficient_values[coefficient_element]
                    == coefficient_candidate.coefficient_values[coefficient_element],
                coefficient_case + ": tensor values differ");
    }
}

void run_coefficient_store_test()
{
    // Rank and number of ranks of this node, as the store sees them.
    MPI_Comm coefficient_node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &coefficient_node_comm);
    int coefficient_node_rank = 0;
    int coefficient_node_size = 1;
    MPI_Comm_rank(coefficient_node_comm, &coefficient_node_rank);
    MPI_Comm_size(coefficient_node_comm, &coefficient_node_size);
    MPI_Comm_free(&coefficient_node_comm);

    const std::vector<CoefficientTestKey> coefficient_test_keys = list_coefficient_test_keys();
    // All tensors on one rank: the reference of a full read.
    librpa_int::Cs_LRI coefficient_reference_map;
    for (const CoefficientTestKey &coefficient_key : coefficient_test_keys)
        add_coefficient_test_tensor(coefficient_reference_map, coefficient_key);
    const std::vector<libbse::RealCoefficientView> coefficient_reference_views =
        libbse::list_real_coefficients(coefficient_reference_map);
    require_coefficient_test(coefficient_reference_views.size() == coefficient_test_keys.size(),
                             "reference map lost a tensor");

    // 1. Tensor n is held by node rank n mod (ranks of the node).
    librpa_int::Cs_LRI coefficient_local_map;
    for (std::size_t coefficient_tensor = 0; coefficient_tensor < coefficient_test_keys.size();
         ++coefficient_tensor)
    {
        if (static_cast<int>(coefficient_tensor % static_cast<std::size_t>(coefficient_node_size))
            == coefficient_node_rank)
            add_coefficient_test_tensor(coefficient_local_map,
                                        coefficient_test_keys[coefficient_tensor]);
    }
    libbse::NodeSharedCoefficients coefficient_store;
    const bool coefficient_tensors_taken = coefficient_store.take_tensors(
        MPI_COMM_WORLD, coefficient_local_map, "test_node_shared_coefficients");
    require_coefficient_test(coefficient_tensors_taken, "disjoint tensors were refused");
    require_coefficient_test(coefficient_store.allocated(), "store is not allocated");
    require_coefficient_test(coefficient_local_map.n_keys() == 0,
                             "the source map was not cleared");
    require_coefficient_test(coefficient_store.tensor_count() == coefficient_test_keys.size(),
                             "store holds a wrong number of tensors");
    require_equal_coefficient_views(coefficient_reference_views, coefficient_store.list_tensors(),
                                    "store");

    // 2. Private copies of the store equal the full read.
    librpa_int::Cs_LRI coefficient_copied_map;
    coefficient_store.copy_to_coefficients(coefficient_copied_map);
    require_coefficient_test(coefficient_copied_map.use_libri, "copy does not use the LibRI map");
    require_equal_coefficient_views(coefficient_reference_views,
                                    libbse::list_real_coefficients(coefficient_copied_map),
                                    "copy");
    coefficient_store.release();
    require_coefficient_test(!coefficient_store.allocated(), "store survived release()");
    require_coefficient_test(coefficient_store.tensor_count() == 0,
                             "tensor list survived release()");

    // 3. A tensor held by two ranks of a node is refused; the sources stay.
    if (coefficient_node_size > 1)
    {
        librpa_int::Cs_LRI coefficient_overlap_map;
        for (std::size_t coefficient_tensor = 0; coefficient_tensor < coefficient_test_keys.size();
             ++coefficient_tensor)
        {
            const bool coefficient_is_own =
                static_cast<int>(coefficient_tensor
                                 % static_cast<std::size_t>(coefficient_node_size))
                == coefficient_node_rank;
            // Tensor 3 is held by node ranks 0 and 1 as well.
            const bool coefficient_is_overlap = coefficient_tensor == 3 && coefficient_node_rank < 2;
            if (coefficient_is_own || coefficient_is_overlap)
                add_coefficient_test_tensor(coefficient_overlap_map,
                                            coefficient_test_keys[coefficient_tensor]);
        }
        const std::size_t coefficient_overlap_keys = coefficient_overlap_map.n_keys();
        const bool coefficient_overlap_taken = coefficient_store.take_tensors(
            MPI_COMM_WORLD, coefficient_overlap_map, "test_node_shared_coefficients");
        require_coefficient_test(!coefficient_overlap_taken, "a duplicate tensor was accepted");
        require_coefficient_test(!coefficient_store.allocated(),
                                 "store allocated despite a duplicate tensor");
        require_coefficient_test(coefficient_overlap_map.n_keys() == coefficient_overlap_keys,
                                 "the source map changed despite a duplicate tensor");
    }

    // 4. No tensors at all: an empty store.
    librpa_int::Cs_LRI coefficient_empty_map;
    const bool coefficient_empty_taken = coefficient_store.take_tensors(
        MPI_COMM_WORLD, coefficient_empty_map, "test_node_shared_coefficients");
    require_coefficient_test(coefficient_empty_taken, "an empty set of tensors was refused");
    require_coefficient_test(coefficient_store.tensor_count() == 0, "empty store holds tensors");
    coefficient_store.release();
}

} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int coefficient_test_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &coefficient_test_rank);
    int coefficient_test_status = 0;
    try
    {
        run_coefficient_store_test();
    }
    catch (const std::exception &coefficient_test_error)
    {
        std::cerr << "test_node_shared_coefficients failed on rank " << coefficient_test_rank
                  << ": " << coefficient_test_error.what() << std::endl;
        coefficient_test_status = 1;
    }
    if (coefficient_test_status != 0) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Finalize();
    if (coefficient_test_rank == 0) std::cout << "test_node_shared_coefficients passed\n";
    return 0;
}
