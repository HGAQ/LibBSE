#include "io/bse_files.h"
#include "io/aims_adapter.h"

#include <../src/utils/constants.h>
#include <librpa_file_reader.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <stdexcept>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

namespace
{

void write_wc(const fs::path &file, int iat, int jat, double value)
{
    std::ofstream output(file);
    if (!output) throw std::runtime_error("cannot create Wc test file");
    output << "%%MatrixMarket matrix coordinate complex general\n"
           << "% atom pair " << iat << ' ' << jat << " R = (0 0 0)\n"
           << "1 1 1\n"
           << "1 1 " << value << " 0\n";
}

// Expected Wc entry of the multi-file test: distinct for every atom pair,
// cell, row and column, with exponent notation in the written text.
double wc_test_real(int iat, int jat, int ir, int row, int col)
{
    return 1.0e-3 * (1000 * iat + 100 * jat + 10 * ir + 2 * row + col) + 0.125;
}

double wc_test_imag(int iat, int jat, int ir, int row, int col)
{
    return -2.5e-9 * (1 + iat + 2 * jat + 3 * ir + row * col);
}

// 2 x 2 atom pairs, 3 cells, 2 x 2 blocks; entry (2,1) omitted (sparse,
// must stay zero). Cells are written with and without inner spaces.
void test_wc_reader_parallel_files(const fs::path &root)
{
    const fs::path wc_input_dir = root / "wc_parallel_input";
    const fs::path wc_dir = root / "wc_parallel_librpa.d";
    fs::create_directories(wc_input_dir);
    fs::create_directories(wc_dir);
    const std::vector<libbse::Cell> wc_test_cells{{0, 0, 0}, {-1, 0, 2}, {3, -2, 1}};

    libbse::TensorMap<libbse::Complex> wc_test_bare;
    for (int iat = 0; iat < 2; ++iat)
        for (int jat = 0; jat < 2; ++jat)
            for (int ir = 0; ir < 3; ++ir)
            {
                RI::Tensor<libbse::Complex> wc_test_bare_block({2, 2});
                wc_test_bare_block(0, 0) = libbse::Complex(10.0 * ir, 0.0);
                wc_test_bare[iat][{jat, wc_test_cells[ir]}] = std::move(wc_test_bare_block);

                std::ostringstream wc_test_name;
                wc_test_name << "Wc_Mu_" << iat << "_Nu_" << jat << "_iR_" << ir
                             << "_ifreq_0.mtx";
                std::ofstream wc_test_output(wc_dir / wc_test_name.str());
                if (!wc_test_output) throw std::runtime_error("cannot create Wc test file");
                const libbse::Cell &wc_test_cell = wc_test_cells[ir];
                wc_test_output << "%%MatrixMarket matrix coordinate complex general\n%\n";
                if (ir % 2 == 0)
                    wc_test_output << "% Wc at iR " << ir << " ( " << wc_test_cell[0] << ' '
                                   << wc_test_cell[1] << ' ' << wc_test_cell[2]
                                   << " ) and ifreq 0 ( 0.004152 a.u. )\n%\n";
                else
                    wc_test_output << "% R = (" << wc_test_cell[0] << ' ' << wc_test_cell[1]
                                   << ' ' << wc_test_cell[2] << ")\n";
                wc_test_output << "2 2 3\n" << std::scientific << std::setprecision(15);
                for (int row = 1; row <= 2; ++row)
                    for (int col = 1; col <= 2; ++col)
                    {
                        if (row == 2 && col == 1) continue;
                        wc_test_output << row << ' ' << col << ' '
                                       << wc_test_real(iat, jat, ir, row, col) << ' '
                                       << wc_test_imag(iat, jat, ir, row, col) << '\n';
                    }
            }

    libbse::InputParameters wc_test_options;
    wc_test_options.input_dir = wc_input_dir.string();
    wc_test_options.screened_dir = wc_dir.string();
    const auto wc_test_screened = libbse::read_screened_interaction(
        wc_test_options, wc_test_bare, 3, std::vector<int>{0, 1}, std::vector<int>{0, 1});
    for (int iat = 0; iat < 2; ++iat)
        for (int jat = 0; jat < 2; ++jat)
            for (int ir = 0; ir < 3; ++ir)
            {
                const auto &wc_test_block =
                    wc_test_screened.at(iat).at({jat, wc_test_cells[ir]});
                for (int row = 1; row <= 2; ++row)
                    for (int col = 1; col <= 2; ++col)
                    {
                        // W = V + Wc; V is 10*ir at (1,1) only.
                        libbse::Complex wc_test_expected(0.0, 0.0);
                        if (!(row == 2 && col == 1))
                            wc_test_expected = libbse::Complex(
                                wc_test_real(iat, jat, ir, row, col),
                                wc_test_imag(iat, jat, ir, row, col));
                        if (row == 1 && col == 1)
                            wc_test_expected += libbse::Complex(10.0 * ir, 0.0);
                        // The text round trip at 15 digits must reproduce the doubles.
                        if (std::abs(wc_test_block(row - 1, col - 1) - wc_test_expected)
                            > 1.0e-13)
                            throw std::runtime_error("multi-file Wc reader value is incorrect");
                    }
            }

    // A malformed entry anywhere must be reported, not skipped.
    {
        std::ofstream wc_bad_output(wc_dir / "Wc_Mu_1_Nu_0_iR_2_ifreq_0.mtx");
        wc_bad_output << "%%MatrixMarket matrix coordinate complex general\n"
                      << "% R = (3 -2 1)\n2 2 2\n1 1 0.5 0.0\n1 x 0.5 0.0\n";
    }
    bool wc_bad_rejected = false;
    try
    {
        libbse::read_screened_interaction(wc_test_options, wc_test_bare, 3,
                                          std::vector<int>{0, 1}, std::vector<int>{0, 1});
    }
    catch (const std::runtime_error &wc_bad_error)
    {
        wc_bad_rejected = std::string(wc_bad_error.what()).find("Wc_Mu_1_Nu_0_iR_2")
                          != std::string::npos;
    }
    if (!wc_bad_rejected)
        throw std::runtime_error("malformed Wc entry was not rejected with its file name");
}

// Distinct value of every velocity element in file units (eV*Angstrom).
libbse::Complex velocity_test_value(int ik, int direction, int row, int column)
{
    return libbse::Complex(1.0 + 1000 * ik + 100 * direction + 10 * row + column,
                           -0.5 - ik + 0.25 * row - 0.125 * column);
}

void write_velocity_text(const fs::path &velocity_path, int nk, int nbands)
{
    std::ofstream velocity_output(velocity_path);
    velocity_output << nk << "\n1\n" << nbands << '\n' << nbands << '\n'
                    << std::setprecision(17);
    for (int ik = 0; ik < nk; ++ik)
        for (int direction = 0; direction < 3; ++direction)
        {
            velocity_output << direction + 1 << ' ' << ik + 1 << " 1\n";
            for (int row = 0; row < nbands; ++row)
                for (int column = 0; column < nbands; ++column)
                {
                    const libbse::Complex velocity_test_element
                        = velocity_test_value(ik, direction, row, column);
                    velocity_output << velocity_test_element.real() << ' '
                                    << velocity_test_element.imag() << '\n';
                }
        }
}

// k blocks are written in reverse order, so the offset table must be honoured.
void write_velocity_binary(const fs::path &velocity_path, int nk, int nbands)
{
    std::ofstream velocity_output(velocity_path, std::ios::binary);
    const std::int32_t velocity_header[7] = {-12345680, 29, nk, 1, nbands, nbands, 3};
    velocity_output.write(reinterpret_cast<const char *>(velocity_header),
                          sizeof(velocity_header));
    const std::int64_t velocity_block_bytes = 3LL * nbands * nbands * sizeof(libbse::Complex);
    for (int ik = 0; ik < nk; ++ik)
    {
        const std::int32_t velocity_ik = ik + 1;
        const std::int64_t velocity_offset
            = sizeof(velocity_header) + 12LL * nk + (nk - 1 - ik) * velocity_block_bytes;
        velocity_output.write(reinterpret_cast<const char *>(&velocity_ik), sizeof(velocity_ik));
        velocity_output.write(reinterpret_cast<const char *>(&velocity_offset),
                              sizeof(velocity_offset));
    }
    for (int ik = nk - 1; ik >= 0; --ik)
        for (int direction = 0; direction < 3; ++direction)
            for (int row = 0; row < nbands; ++row)
                for (int column = 0; column < nbands; ++column)
                {
                    const libbse::Complex velocity_test_element
                        = velocity_test_value(ik, direction, row, column);
                    velocity_output.write(
                        reinterpret_cast<const char *>(&velocity_test_element),
                        sizeof(velocity_test_element));
                }
}

bool velocity_file_rejected(const fs::path &velocity_path, int fine_nk, int last_band)
{
    try
    {
        libbse::read_fine_velocity_window(velocity_path.string(), fine_nk, last_band, 0, fine_nk);
    }
    catch (const std::runtime_error &)
    {
        return true;
    }
    return false;
}

void test_fine_velocity_reader(const fs::path &root)
{
    const int velocity_nk = 4;
    const int velocity_nbands = 3;
    const fs::path velocity_text_path = root / "velocity_text";
    const fs::path velocity_binary_path = root / "velocity_binary";
    write_velocity_text(velocity_text_path, velocity_nk, velocity_nbands);
    write_velocity_binary(velocity_binary_path, velocity_nk, velocity_nbands);

    for (const fs::path &velocity_path : {velocity_text_path, velocity_binary_path})
    {
        const libbse::FineVelocityWindow velocity_window = libbse::read_fine_velocity_window(
            velocity_path.string(), velocity_nk, 2, 1, 2);
        for (int ik = 1; ik < 3; ++ik)
            for (int direction = 0; direction < 3; ++direction)
                for (int row = 0; row < velocity_nbands; ++row)
                    for (int column = 0; column < velocity_nbands; ++column)
                    {
                        const libbse::Complex velocity_expected = librpa_int::ANG2BOHR
                            * velocity_test_value(ik, direction, row, column)
                            / librpa_int::HA2EV;
                        if (velocity_window.element(ik, direction, row, column)
                            != velocity_expected)
                            throw std::runtime_error("fine velocity value is incorrect");
                    }
        // A coarse-grid file (wrong k count) or too few bands must not be accepted.
        if (!velocity_file_rejected(velocity_path, velocity_nk + 1, 2)
            || !velocity_file_rejected(velocity_path, velocity_nk, velocity_nbands + 1))
            throw std::runtime_error("mismatched fine velocity file was accepted");
        // An empty rank reads no k point.
        if (!libbse::read_fine_velocity_window(velocity_path.string(), velocity_nk, 2, 0, 0)
                 .velocity_elements.empty())
            throw std::runtime_error("empty fine velocity window is not empty");
        fs::resize_file(velocity_path, fs::file_size(velocity_path) - 20);
        if (!velocity_file_rejected(velocity_path, velocity_nk, 2))
            throw std::runtime_error("truncated fine velocity file was accepted");
    }
    if (!velocity_file_rejected(root / "velocity_missing", velocity_nk, 2))
        throw std::runtime_error("missing fine velocity file was accepted");
}

void test_coarse_qp_reader(const fs::path &input_dir)
{
    std::ofstream output(input_dir / "energy_qp");
    if (!output) throw std::runtime_error("cannot create energy_qp test file");
    output << "  state     occ_num        e_gs(Ha)        e_qp(Ha)\n"
           << "--------------------------------------------------\n"
           << "  K_point    1 :           0.0000          0.0000          0.0000\n"
           << "--------------------------------------------------\n"
           << "       1    2.0000   -1.1000000000E+00   -1.0000000000E+00\n"
           << "       2    2.0000   -3.0000000000E-01   -2.0000000000E-01\n"
           << "       3    0.0000    2.0000000000E-01    3.0000000000E-01\n"
           << "--------------------------------------------------\n\n"
           << "  K_point    2 :           0.1429          0.0000          0.0000\n"
           << "--------------------------------------------------\n"
           << "       1    2.0000   -1.0000000000E+00   -9.0000000000E-01\n"
           << "       2    2.0000   -2.0000000000E-01   -1.0000000000E-01\n"
           << "       3    0.0000    2.0000000000E-01    2.5000000000E-01\n"
           << "--------------------------------------------------\n";
    output.close();

    librpa_int::Dataset dataset(MPI_COMM_WORLD);
    dataset.mf_band = librpa_int::MeanField(1, 2, 3, 1);
    dataset.kfrac_band_list = {{0.0, 0.0, 0.0}, {1.0 / 7.0, 0.0, 0.0}};

    libbse::InputParameters options;
    options.input_dir = input_dir.string();
    options.nocc = 1;
    options.nvirt = 1;
    options.bse_use_fine_kgrid = 0;
    const auto qp = libbse::read_qp_bands(options, dataset);
    const std::vector<double> expected{-0.4, 0.6, -0.2, 0.5};
    if (qp.ncore != 1 || qp.nk != 2 || qp.nbands != 2
        || qp.energies_ry.size() != expected.size())
        throw std::runtime_error("coarse-grid quasiparticle dimensions are incorrect");
    for (std::size_t i = 0; i != expected.size(); ++i)
        if (std::abs(qp.energies_ry[i] - expected[i]) > 1.0e-13)
            throw std::runtime_error("coarse-grid quasiparticle energy is incorrect");
    if (std::abs(qp.direct_gap_ry - 0.7) > 1.0e-13
        || std::abs(qp.indirect_gap_ry - 0.7) > 1.0e-13)
        throw std::runtime_error("coarse-grid quasiparticle gap is incorrect");

    // Keep the rounded 1/7 input above for the nonuniform vertical case.
    std::ifstream input(input_dir / "energy_qp");
    std::string text((std::istreambuf_iterator<char>(input)), {});
    text.replace(text.find("0.1429"), 6, "0.5000");
    std::ofstream(input_dir / "energy_qp") << text;
    dataset.kfrac_band_list[1].x = 0.5;
    options.bse_q = {0.5, 0., 0.};
    const auto shifted = libbse::read_qp_bands(options, dataset);
    if (std::abs(shifted.transition_ry(0, 0, 1) - 0.9) > 1.e-13
        || std::abs(shifted.transition_ry(1, 0, 1) - 0.8) > 1.e-13
        || std::abs(shifted.transition_gap_ry - 0.8) > 1.e-13
        || std::abs(shifted.direct_gap_ry - 0.7) > 1.e-13)
        throw std::runtime_error("finite-Q quasiparticle gap is incorrect");
}

void test_aims_reader_view(const fs::path &input_dir, const fs::path &output_dir)
{
    {
        std::ofstream basis(input_dir / "basis_out");
        basis << "1 1 1 aims\n";
        std::ofstream band(input_dir / "band_out");
        band << "2\n1\n3\n1\n";
        std::ofstream coulomb(input_dir / "coulomb_cut_0.txt");
        coulomb << "test\n";
    }
    {
        std::ofstream velocity(input_dir / "velocity_matrix",
                               std::ios::binary);
        velocity << "canonical velocity fixture\n";
    }
    libbse::InputParameters options;
    options.input_dir = input_dir.string();
    options.output_dir = output_dir.string();
    libbse::resolve_input_format(options);
    if (options.input_format != "fhi_aims"
        || options.wavefunction_gauge != "native")
        throw std::runtime_error("FHI-aims input auto-detection failed");
    const fs::path view = libbse::prepare_fhi_aims_reader_view(
        MPI_COMM_WORLD, options, true);
    if (!fs::is_symlink(view / "coulomb_unshrinked_cut_0.txt")
        || !fs::is_symlink(view / "velocity_matrix")
        || fs::file_size(view / "velocity_matrix") == 0)
        throw std::runtime_error("FHI-aims reader compatibility view is incomplete");
}

void test_aims_reader_rejects_missing_velocity(
    const fs::path &input_dir, const fs::path &output_dir)
{
    fs::create_directories(input_dir);
    {
        std::ofstream basis(input_dir / "basis_out");
        basis << "1 1 1 aims\n";
        std::ofstream band(input_dir / "band_out");
        band << "1\n1\n2\n1\n";
    }
    libbse::InputParameters options;
    options.input_dir = input_dir.string();
    options.output_dir = output_dir.string();
    bool rejected = false;
    try
    {
        (void)libbse::prepare_fhi_aims_reader_view(MPI_COMM_WORLD, options, true);
    }
    catch (const std::runtime_error &)
    {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error(
            "FHI-aims input without velocity data was not rejected");
    // A run that uses no SCF-grid velocity must not require the file.
    (void)libbse::prepare_fhi_aims_reader_view(MPI_COMM_WORLD, options, false);
}

} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int status = 0;
    const fs::path root = fs::temp_directory_path()
                          / ("libbse_wc_local_"
                             + std::to_string(static_cast<long long>(::getpid())));
    try
    {
        const fs::path input_dir = root / "input";
        const fs::path wc_dir = root / "librpa.d";
        fs::create_directories(input_dir);
        fs::create_directories(wc_dir);

        test_coarse_qp_reader(input_dir);
        test_wc_reader_parallel_files(root);
        test_fine_velocity_reader(root);
        test_aims_reader_view(input_dir, root / "adapter_output");
        test_aims_reader_rejects_missing_velocity(
            root / "missing_velocity_input",
            root / "missing_velocity_output");

        libbse::TensorMap<libbse::Complex> bare;
        const libbse::Cell cell{0, 0, 0};
        for (int iat = 0; iat < 2; ++iat)
            for (int jat = 0; jat < 2; ++jat)
            {
                RI::Tensor<libbse::Complex> tensor({1, 1});
                tensor(0, 0) = 1.0;
                bare[iat][{jat, cell}] = std::move(tensor);
            }

        // Only this local LibRI atom pair is present. Any attempt to read a
        // nonlocal pair therefore makes the test fail with a missing file.
        write_wc(wc_dir / "Wc_Mu_0_Nu_1_iR_0_ifreq_0.mtx", 0, 1, 2.0);

        libbse::InputParameters options;
        options.input_dir = input_dir.string();
        const auto screened = libbse::read_screened_interaction(
            options, bare, 1, std::vector<int>{0}, std::vector<int>{1});
        if (screened.size() != 1 || screened.at(0).size() != 1
            || std::abs(screened.at(0).at({1, cell})(0, 0)
                        - libbse::Complex(3.0, 0.0)) > 1.0e-13)
            throw std::runtime_error(
                "local-pair screened interaction is incorrect");

        fs::remove_all(root);
    }
    catch (const std::exception &error)
    {
        fs::remove_all(root);
        std::cerr << error.what() << '\n';
        status = 1;
    }
    MPI_Finalize();
    return status;
}
