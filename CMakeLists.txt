cmake_minimum_required(VERSION 3.16)

project(LibBSE LANGUAGES CXX Fortran)
set(CMAKE_CXX_EXTENSIONS OFF)
# GCC's GNU mode exposes the C99 imaginary-unit macro `I`, which collides with
# long-standing LibRPA atom-index names.  Request strict C++17 for this whole
# source tree, including the embedded LibRPA build.
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-std=c++17>)

set(CEREAL_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../LibRPA/thirdparty/cereal-1.3.0/include"
    CACHE PATH "Path to the cereal include directory")
set(LIBRPA_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../LibRPA/include"
    CACHE PATH "Path to the LibRPA include directory")
set(LIBRI_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/LibRI/include"
    CACHE PATH "Path to the LibRI include directory")
set(LIBCOMM_INCLUDE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../LibRPA/thirdparty/LibComm/include"
    CACHE PATH "Path to the LibComm include directory")
set(EXTERNAL_ELPA_DIR "/opt/elpa_2025.06.001-install" CACHE PATH
    "ELPA installation prefix")

foreach(required_dir IN ITEMS
    CEREAL_INCLUDE_DIR
    LIBRPA_INCLUDE_DIR
    LIBRI_INCLUDE_DIR
    LIBCOMM_INCLUDE_DIR
    EXTERNAL_ELPA_DIR)
  if(NOT IS_DIRECTORY "${${required_dir}}")
    message(FATAL_ERROR "${required_dir} does not exist: ${${required_dir}}")
  endif()
endforeach()

# LibRPA's FindLibRI caches the resolved path separately. Keep it synchronized
# with the shared selection, including when reconfiguring an existing build.
set(LibRI_INCLUDE_DIR "${LIBRI_INCLUDE_DIR}" CACHE PATH
    "Resolved LibRI include directory shared by LibBSE and LibRPA" FORCE)

# LibRPA is built from the checkout containing the requested public include
# directory. LibBSE itself consumes only headers reachable from that directory.
get_filename_component(LIBRPA_SOURCE_ROOT "${LIBRPA_INCLUDE_DIR}/.." ABSOLUTE)
if(NOT EXISTS "${LIBRPA_SOURCE_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR
    "LIBRPA_INCLUDE_DIR must belong to a LibRPA source checkout: ${LIBRPA_INCLUDE_DIR}")
endif()

set(LIBRPA_ENABLE_DRIVER OFF CACHE BOOL "" FORCE)
set(LIBRPA_ENABLE_TEST OFF CACHE BOOL "" FORCE)
set(LIBRPA_ENABLE_CPP_TEST OFF CACHE BOOL "" FORCE)
set(LIBRPA_ENABLE_FORTRAN_BIND OFF CACHE BOOL "" FORCE)
set(LIBRPA_ENABLE_FORTRAN_TEST OFF CACHE BOOL "" FORCE)
set(LIBRPA_USE_LIBRI ON CACHE BOOL "" FORCE)
set(LIBRPA_USE_EXTERNAL_ELPA ON CACHE BOOL "" FORCE)
set(LIBRPA_USE_BUNDLED_ELPA OFF CACHE BOOL "" FORCE)

add_subdirectory("${LIBRPA_SOURCE_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/librpa")

add_library(libbse_core
  src/bse/bse_calculation.cpp
  src/bse/distributed_amplitudes.cpp
  src/bse/elpa_solver.cpp
  src/bse/auxiliary_compression.cpp
  src/bse/kernel_coefficients.cpp
  src/bse/interaction_ownership.cpp
  src/bse/lanczos_spectrum.cpp
  src/bse/screened_cells.cpp
  src/bse/kernel_pairs.cpp
  src/bse/kernel_block_exchange.cpp
  src/bse/matrix_checks.cpp
  src/bse/molecular_lri.cpp
  src/bse/real_coefficient_transform.cpp
  src/bse/spectrum.cpp
  src/interface/librpa_api.cpp
  src/interface/distributed_linalg.cpp
  src/io/aims_screened.cpp
  src/io/aims_symmetry_all.cpp src/io/symmetry_matrix.cpp
  src/io/full_w_binary.cpp
  src/io/chi0_screening.cpp
  src/io/rpa_chi0.cpp
  src/io/libbse_chi0.cpp
  src/io/bse_files.cpp
  src/io/calculation_reader.cpp
  src/io/coulomb_text_reader.cpp
  src/io/node_shared_coulomb.cpp
  src/io/node_shared_coefficients.cpp
  src/io/aims_adapter.cpp
  src/parameter/parameter.cpp
  src/utils/profiler.cpp
  src/utils/memory.cpp
  src/utils/node_shared_array.cpp
)

target_compile_features(libbse_core PUBLIC cxx_std_17)
target_compile_definitions(libbse_core PRIVATE HAVE_SKEWSYMMETRIC)
target_include_directories(libbse_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(MPI REQUIRED COMPONENTS CXX)
target_link_libraries(libbse_core PUBLIC librpa_file_reader OpenMP::OpenMP_CXX)

add_executable(LibBSE driver/main.cpp)
target_link_libraries(LibBSE PRIVATE libbse_core)


option(LIBBSE_BUILD_TESTING "Build LibBSE tests" ON)
option(LIBBSE_TEST_EXCIVIEW "Run ExciView Python tests via CTest" OFF)
if(LIBBSE_BUILD_TESTING)
  enable_testing()

  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_test(NAME LibBSE_reject_command_line
    COMMAND $<TARGET_FILE:LibBSE> unexpected_argument)
  set_tests_properties(LibBSE_reject_command_line PROPERTIES WILL_FAIL TRUE)

  add_executable(test_velocity_gauge regression_test/general_testcase/test_velocity_gauge.cpp)
  target_link_libraries(test_velocity_gauge PRIVATE libbse_core)
  add_test(NAME LibBSE_velocity_gauge COMMAND test_velocity_gauge)

  add_executable(test_parameter regression_test/general_testcase/test_parameter.cpp)
  target_link_libraries(test_parameter PRIVATE libbse_core)
  add_test(NAME LibBSE_parameter COMMAND test_parameter)

  add_executable(test_profiler
    regression_test/general_testcase/test_profiler.cpp
    src/utils/profiler.cpp
    src/utils/memory.cpp)
  target_link_libraries(test_profiler PRIVATE MPI::MPI_CXX)
  target_compile_features(test_profiler PRIVATE cxx_std_17)
  target_include_directories(test_profiler PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
  add_test(NAME LibBSE_profiler COMMAND test_profiler)

  add_executable(test_memory regression_test/general_testcase/test_memory.cpp)
  target_link_libraries(test_memory PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 4)
    add_test(NAME LibBSE_memory_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:test_memory>)
    set_tests_properties(LibBSE_memory_${ranks} PROPERTIES TIMEOUT 30)
  endforeach()

  add_executable(test_finite_q regression_test/general_testcase/test_finite_q.cpp)
  target_link_libraries(test_finite_q PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 4)
    add_test(NAME LibBSE_finite_q_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} $<TARGET_FILE:test_finite_q>)
    set_tests_properties(LibBSE_finite_q_${ranks} PROPERTIES PROCESSORS ${ranks}
      ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")
  endforeach()

  add_executable(test_spectrum_mpi regression_test/general_testcase/test_spectrum_mpi.cpp)
  target_link_libraries(test_spectrum_mpi PRIVATE libbse_core)
  add_test(NAME LibBSE_spectrum_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:test_spectrum_mpi>)
  set_tests_properties(LibBSE_spectrum_mpi PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2")

  add_executable(test_chi0_screening regression_test/general_testcase/test_chi0_screening.cpp)
  target_link_libraries(test_chi0_screening PRIVATE libbse_core)
  add_test(NAME LibBSE_chi0_screening_serial COMMAND test_chi0_screening)
  add_test(NAME LibBSE_chi0_screening_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:test_chi0_screening>)
  set_tests_properties(LibBSE_chi0_screening_serial LibBSE_chi0_screening_mpi
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")

  add_executable(test_aims_text_parser regression_test/general_testcase/test_aims_text_parser.cpp)
  target_include_directories(test_aims_text_parser PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_features(test_aims_text_parser PRIVATE cxx_std_17)
  add_test(NAME LibBSE_aims_text_parser COMMAND test_aims_text_parser)

  add_executable(test_aims_screened regression_test/general_testcase/test_aims_screened.cpp)
  add_executable(test_aims_symmetry_all
    regression_test/general_testcase/test_aims_symmetry_all.cpp src/io/aims_symmetry_all.cpp src/io/symmetry_matrix.cpp)
  target_include_directories(test_aims_symmetry_all PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_features(test_aims_symmetry_all PRIVATE cxx_std_17)
  add_test(NAME LibBSE_aims_symmetry_all COMMAND test_aims_symmetry_all)
  add_executable(test_uniform_qmesh regression_test/general_testcase/test_uniform_qmesh.cpp)
  target_include_directories(test_uniform_qmesh PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME LibBSE_uniform_qmesh COMMAND test_uniform_qmesh)
  add_executable(test_libbse_chi0_kernels regression_test/general_testcase/test_libbse_chi0_kernels.cpp)
  target_include_directories(test_libbse_chi0_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_features(test_libbse_chi0_kernels PRIVATE cxx_std_17)
  add_test(NAME LibBSE_libbse_chi0_kernels COMMAND test_libbse_chi0_kernels)
  add_executable(test_screened_hermitian regression_test/general_testcase/test_screened_hermitian.cpp)
  target_include_directories(test_screened_hermitian PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME LibBSE_screened_hermitian COMMAND test_screened_hermitian)
  target_link_libraries(test_aims_screened PRIVATE libbse_core)
  add_test(NAME LibBSE_aims_screened_serial COMMAND test_aims_screened)
  add_test(NAME LibBSE_aims_screened_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:test_aims_screened>)
  add_test(NAME LibBSE_aims_screened_mpi3
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 $<TARGET_FILE:test_aims_screened>)
  set_tests_properties(LibBSE_aims_screened_mpi3 PROPERTIES TIMEOUT 120
    ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=2")
  set_tests_properties(LibBSE_aims_screened_serial LibBSE_aims_screened_mpi
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")

  add_executable(test_bse_files regression_test/general_testcase/test_bse_files.cpp)
  target_link_libraries(test_bse_files PRIVATE libbse_core)
  add_test(NAME LibBSE_bse_files COMMAND test_bse_files)

  add_executable(test_coulomb_text_reader
    regression_test/general_testcase/test_coulomb_text_reader.cpp)
  target_link_libraries(test_coulomb_text_reader PRIVATE libbse_core)
  add_test(NAME LibBSE_coulomb_text_reader COMMAND test_coulomb_text_reader)
  set_tests_properties(LibBSE_coulomb_text_reader PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=3")

  add_executable(test_node_shared_coefficients
    regression_test/general_testcase/test_node_shared_coefficients.cpp)
  target_link_libraries(test_node_shared_coefficients PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 3)
    add_test(NAME LibBSE_node_shared_coefficients_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
              $<TARGET_FILE:test_node_shared_coefficients>)
  endforeach()

  add_executable(test_screened_cell_store
    regression_test/general_testcase/test_screened_cell_store.cpp)
  target_link_libraries(test_screened_cell_store PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 3)
    add_test(NAME LibBSE_screened_cell_store_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
              $<TARGET_FILE:test_screened_cell_store>)
    set_tests_properties(LibBSE_screened_cell_store_${ranks}
      PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
  endforeach()

  add_executable(test_kernel_block_exchange
    regression_test/general_testcase/test_kernel_block_exchange.cpp)
  target_link_libraries(test_kernel_block_exchange PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 3 4)
    add_test(NAME LibBSE_kernel_block_exchange_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
              $<TARGET_FILE:test_kernel_block_exchange>)
    set_tests_properties(LibBSE_kernel_block_exchange_${ranks}
      PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
  endforeach()

  add_test(NAME LibBSE_aims_w_converter
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/general_testcase/test_aims_w_to_librpa.py)

  add_test(NAME LibBSE_aims_mommat_converter
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/general_testcase/test_aims_mommat_to_velocity.py)

  add_test(NAME LibBSE_exciview_converter_shim
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/general_testcase/test_exciview_converter_shim.py)
  if(LIBBSE_TEST_EXCIVIEW)
    add_test(NAME LibBSE_exciview_python
      COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests -p "test_*.py" -v
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tools/ExciView")
  endif()

  add_executable(test_molecular_lri_comm
    regression_test/general_testcase/test_molecular_lri_comm.cpp)
  target_link_libraries(test_molecular_lri_comm PRIVATE libbse_core)
  add_test(NAME LibBSE_molecular_lri_comm_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:test_molecular_lri_comm>)
  set_tests_properties(LibBSE_molecular_lri_comm_mpi PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2")

  add_executable(test_elpa_solver regression_test/general_testcase/test_elpa_solver.cpp)
  target_link_libraries(test_elpa_solver PRIVATE libbse_core)
  add_test(NAME LibBSE_elpa_solver_serial COMMAND test_elpa_solver)
  add_test(NAME LibBSE_elpa_solver_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:test_elpa_solver>)
  set_tests_properties(LibBSE_elpa_solver_serial LibBSE_elpa_solver_mpi PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2")
endif()

if(LIBBSE_BUILD_TESTING)
  add_executable(test_lanczos_spectrum regression_test/general_testcase/test_lanczos_spectrum.cpp)
  target_link_libraries(test_lanczos_spectrum PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 4)
    add_test(NAME LibBSE_lanczos_spectrum_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
              $<TARGET_FILE:test_lanczos_spectrum>)
    set_tests_properties(LibBSE_lanczos_spectrum_${ranks} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")
  endforeach()

  add_executable(test_auxiliary_compression regression_test/general_testcase/test_auxiliary_compression.cpp)
  target_link_libraries(test_auxiliary_compression PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 4)
    add_test(NAME LibBSE_auxiliary_compression_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
              $<TARGET_FILE:test_auxiliary_compression>)
    set_tests_properties(LibBSE_auxiliary_compression_${ranks} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")
  endforeach()

  add_executable(test_spectrum_block_cyclic regression_test/general_testcase/test_spectrum_block_cyclic.cpp)
  target_link_libraries(test_spectrum_block_cyclic PRIVATE libbse_core)
  foreach(ranks IN ITEMS 1 2 3 4)
    add_test(NAME LibBSE_block_cyclic_optics_${ranks}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
              $<TARGET_FILE:test_spectrum_block_cyclic>)
    set_tests_properties(LibBSE_block_cyclic_optics_${ranks} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")
  endforeach()
endif()

if(LIBBSE_BUILD_TESTING)
  add_executable(test_long_range regression_test/general_testcase/test_long_range.cpp)
  target_link_libraries(test_long_range PRIVATE libbse_core)
  add_test(NAME LibBSE_long_range COMMAND test_long_range)
  set_tests_properties(LibBSE_long_range PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2")
endif()

if(LIBBSE_BUILD_TESTING)
  # Needs real producer data; run explicitly from an integration-case directory.
  add_executable(test_ri_streaming regression_test/general_testcase/test_ri_streaming.cpp)
  target_link_libraries(test_ri_streaming PRIVATE libbse_core)
endif()

if(LIBBSE_BUILD_TESTING)
  add_test(NAME LibBSE_regression_comparator
    COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/general_testcase/test_compare_outputs.py)
  set_tests_properties(LibBSE_regression_comparator PROPERTIES
    ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
endif()

# Real producer files remain external; missing fixtures never become a silent pass.
set(LIBBSE_REGRESSION_FIXTURES "" CACHE PATH "Completed LibBSE template-test fixture root")
set(LIBBSE_REGRESSION_REFERENCE_EXE "" CACHE FILEPATH "Frozen reference LibBSE executable")
if(LIBBSE_BUILD_TESTING AND LIBBSE_REGRESSION_FIXTURES)
  if(NOT EXISTS "${LIBBSE_REGRESSION_REFERENCE_EXE}")
    message(FATAL_ERROR "Set LIBBSE_REGRESSION_REFERENCE_EXE for integration regression tests")
  endif()
  foreach(regression_case IN ITEMS
      abacus_wc_coarse aims_wc_coarse aims_w_coarse aims_chi0_coarse
      aims_dynamic abacus_dynamic abacus_w_interpolate aims_w_interpolate
      abacus_chi0_coarse aims_dynamic_p20)
    add_test(NAME LibBSE_regression_${regression_case}
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/backend/run_case.py
        --fixtures ${LIBBSE_REGRESSION_FIXTURES}
        --reference-exe ${LIBBSE_REGRESSION_REFERENCE_EXE}
        --candidate-exe $<TARGET_FILE:LibBSE>
        --work ${CMAKE_CURRENT_BINARY_DIR}/regression_runs
        --case ${regression_case})
    set_tests_properties(LibBSE_regression_${regression_case} PROPERTIES
      LABELS "regression;integration" PROCESSORS 2 TIMEOUT 7200
      ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1")
  endforeach()
endif()

option(LIBBSE_TEST_REAL_SI "Register bundled Si 222 2v2c regression tests" ON)
if(LIBBSE_BUILD_TESTING AND LIBBSE_TEST_REAL_SI)
  foreach(si_case IN ITEMS native_w chi0_headwing native_w_1v1c dynamic
      native_w_unbatched native_w_mpi2 chi0_headwing_mpi2 boundary
      native_w_all_symmetry native_w_all_symmetry_mpi2 native_w_ab_mpi2 finite_q finite_q_full)
    add_test(NAME LibBSE_real_Si222_${si_case}
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/backend/run_real_si.py
        --executable $<TARGET_FILE:LibBSE>
        --work ${CMAKE_CURRENT_BINARY_DIR}/real_si_runs --case ${si_case})
    set_tests_properties(LibBSE_real_Si222_${si_case} PROPERTIES
      LABELS "real_si" PROCESSORS 2 TIMEOUT 1200
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
  set_tests_properties(LibBSE_real_Si222_finite_q_full PROPERTIES PROCESSORS 4
    ENVIRONMENT "OMP_NUM_THREADS=2;OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")
endif()

# Real all-symmetry W export is too large to bundle. Register only when supplied;
# once registered, missing/incompatible files fail instead of skipping the test.
set(LIBBSE_W_ALL_SYMMETRY_FIXTURES "" CACHE PATH "Si 333 W all/none producer fixture root")
if(LIBBSE_BUILD_TESTING AND LIBBSE_W_ALL_SYMMETRY_FIXTURES)
  foreach(symmetry_ranks IN ITEMS 1 2)
    add_test(NAME LibBSE_regression_w_all_symmetry_mpi${symmetry_ranks}
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/regression_test/backend/run_w_all_symmetry.py
        --fixtures ${LIBBSE_W_ALL_SYMMETRY_FIXTURES}
        --executable $<TARGET_FILE:LibBSE>
        --work ${CMAKE_CURRENT_BINARY_DIR}/w_all_symmetry_runs
        --ranks ${symmetry_ranks})
    set_tests_properties(LibBSE_regression_w_all_symmetry_mpi${symmetry_ranks} PROPERTIES
      LABELS "regression;integration;w_all_symmetry" PROCESSORS ${symmetry_ranks} TIMEOUT 7200
      ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
  endforeach()
endif()
