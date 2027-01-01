#include "utils/memory_views.h"
#include "bse_files.h"
#include "aims_text_parser.h"
#include "bse/interaction_ownership.h"
#include "interface/librpa_api.h"

#include <../src/utils/constants.h>
#include <librpa_file_reader.hpp>

#include <RI/global/Global_Func-2.h>
#include <RI/ri/Cell_Nearest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{

void move_tensor(TensorMap<Complex> &map, int iat, int jat, const Cell &old_cell,
                 const Cell &new_cell)
{
    auto outer = map.find(iat);
    if (outer == map.end())
    {
        return;
    }
    auto &blocks = outer->second;
    auto old_iter = blocks.find({jat, old_cell});
    if (old_iter == blocks.end())
    {
        return;
    }
    const AtomCell new_key{jat, new_cell};
    if (blocks.count(new_key) != 0)
    {
        throw std::runtime_error("nearest-cell remap produced a duplicate tensor key");
    }
    blocks.emplace(new_key, std::move(old_iter->second));
    blocks.erase(old_iter);
}

struct QpRecord
{
    KPoint k{};
    std::vector<double> occupations;
    std::vector<double> energies_ry;
    std::string source;
    double occupation_scale = 1.0;
};

double periodic_coordinate_distance(double left, double right)
{
    const double difference = left - right;
    return std::abs(difference - std::round(difference));
}

int match_kpoint(const KPoint &k, const std::vector<librpa_int::Vector3_Order<double>> &grid,
                 double tolerance, const std::string &source)
{
    int match = -1;
    for (int ik = 0; ik != static_cast<int>(grid.size()); ++ik)
    {
        const auto &candidate = grid[static_cast<std::size_t>(ik)];
        if (periodic_coordinate_distance(k[0], candidate.x) <= tolerance &&
            periodic_coordinate_distance(k[1], candidate.y) <= tolerance &&
            periodic_coordinate_distance(k[2], candidate.z) <= tolerance)
        {
            if (match >= 0)
            {
                throw std::runtime_error("ambiguous periodic k-point in " + source);
            }
            match = ik;
        }
    }
    if (match < 0)
    {
        throw std::runtime_error("QP k-point is absent from the BSE grid: " + source);
    }
    return match;
}

int wavefunction_core_offset(const librpa_int::Dataset &dataset, int ik, int nocc,
                             int record_offset)
{
    // LibRPA QP files may contain only the calculated valence/conduction
    // window, while band_out and KS eigenvectors also contain core states.
    // Mean-field occupations therefore determine the wavefunction row offset.
    // Synthetic inputs without occupations retain the QP-record offset.
    int highest_occupied = -1;
    const double stored_weight_tolerance =
        PARAM.constants.occupation_tolerance / dataset.mf_band.get_n_kpoints();
    const auto &qp_occupation_weights = dataset.mf_band.get_weight().at(0);
    for (int ib = 0; ib != dataset.mf_band.get_n_bands(); ++ib)
    {
        if (qp_occupation_weights(ik, ib) > stored_weight_tolerance)
        {
            highest_occupied = ib;
        }
    }
    if (highest_occupied < 0)
    {
        return record_offset;
    }
    const int offset = highest_occupied + 1 - nocc;
    if (offset < 0)
    {
        throw std::runtime_error("mean-field data contain fewer occupied bands than nocc");
    }
    return offset;
}

void store_requested_bands(QuasiparticleBands &qp_bands, int ik, const QpRecord &record,
                           const InputParameters &options, const librpa_int::Dataset &dataset)
{
    if (record.occupations.size() != record.energies_ry.size())
    {
        throw std::runtime_error("inconsistent QP record columns in " + record.source);
    }
    // The QP record must contain occupied bands followed by empty bands.
    auto first_virtual = record.occupations.begin();
    for (; first_virtual != record.occupations.end(); ++first_virtual)
    {
        if (*first_virtual * record.occupation_scale < PARAM.constants.occupation_tolerance)
        {
            break;
        }
    }
    const int occupied_count =
        static_cast<int>(std::distance(record.occupations.begin(), first_virtual));
    if (occupied_count < options.nocc ||
        static_cast<int>(record.energies_ry.size()) < occupied_count + options.nvirt)
    {
        throw std::runtime_error("not enough occupied/virtual QP bands in " + record.source);
    }
    for (auto occupation = first_virtual; occupation != record.occupations.end(); ++occupation)
    {
        if (*occupation * record.occupation_scale >= PARAM.constants.occupation_tolerance)
        {
            throw std::runtime_error("QP occupations are not an occupied-then-virtual window in " +
                                     record.source);
        }
    }

    const int record_offset = occupied_count - options.nocc;
    const int ncore_here = wavefunction_core_offset(dataset, ik, options.nocc, record_offset);
    if (qp_bands.ncore < 0)
    {
        qp_bands.ncore = ncore_here;
    }
    if (ncore_here != qp_bands.ncore)
    {
        throw std::runtime_error("inconsistent wavefunction core-band offset in QP data");
    }

    for (int ib = 0; ib != qp_bands.nbands; ++ib)
    {
        const std::size_t dst = static_cast<std::size_t>(ik) * qp_bands.nbands + ib;
        qp_bands.energies_ry[dst] =
            record.energies_ry[static_cast<std::size_t>(record_offset + ib)];
    }
}

QuasiparticleBands assign_qp_records(const std::vector<QpRecord> &records,
                                     const InputParameters &options,
                                     const librpa_int::Dataset &dataset, double tolerance)
{
    QuasiparticleBands qp_bands;
    qp_bands.ncore = -1;
    qp_bands.nk = dataset.mf_band.get_n_kpoints();
    qp_bands.nbands = options.nocc + options.nvirt;
    qp_bands.energies_ry.resize(static_cast<std::size_t>(qp_bands.nk) * qp_bands.nbands);
    std::vector<bool> assigned(static_cast<std::size_t>(qp_bands.nk), false);
    for (const QpRecord &record : records)
    {
        const int ik = match_kpoint(record.k, dataset.kfrac_band_list, tolerance, record.source);
        if (assigned[static_cast<std::size_t>(ik)])
        {
            throw std::runtime_error("duplicate QP data for BSE k-point " + std::to_string(ik + 1));
        }
        store_requested_bands(qp_bands, ik, record, options, dataset);
        assigned[static_cast<std::size_t>(ik)] = true;
    }
    const auto missing = std::find(assigned.begin(), assigned.end(), false);
    if (missing != assigned.end())
    {
        throw std::runtime_error("missing QP data for BSE k-point " +
                                 std::to_string(std::distance(assigned.begin(), missing) + 1));
    }
    return qp_bands;
}

fs::path data_file(const InputParameters &options, const char *default_name)
{
    const fs::path path(options.qp_data.empty() ? options.input_dir : options.qp_data);
    return fs::is_directory(path) ? path / default_name : path;
}

QuasiparticleBands read_qp_band_table(const InputParameters &options,
                                      const librpa_int::Dataset &dataset)
{
    const fs::path file = data_file(options, "GW_band_spin_1.dat");
    std::ifstream input(file);
    if (!input)
    {
        throw std::runtime_error("cannot open GW band file: " + file.string());
    }

    std::vector<QpRecord> records;
    std::string line;
    int line_number = 0;
    while (std::getline(input, line))
    {
        ++line_number;
        if (line.empty())
        {
            continue;
        }
        std::istringstream parser(line);
        int index = 0;
        QpRecord record;
        record.source = file.string() + ":" + std::to_string(line_number);
        // The historical GW_band_spin file stores occupations including the
        // uniform k weight.  Undo that convention only for this format.
        record.occupation_scale = dataset.mf_band.get_n_kpoints();
        if (!(parser >> index >> record.k[0] >> record.k[1] >> record.k[2]))
        {
            throw std::runtime_error("invalid k-point header in " + file.string());
        }
        double occupation = 0.0;
        double energy_ev = 0.0;
        while (parser >> occupation >> energy_ev)
        {
            record.occupations.push_back(occupation);
            record.energies_ry.push_back(energy_ev / PARAM.constants.ry_to_ev);
        }
        records.push_back(std::move(record));
    }
    return assign_qp_records(records, options, dataset, PARAM.constants.band_file_kpoint_tolerance);
}

QuasiparticleBands read_energy_qp_blocks(const InputParameters &options,
                                         const librpa_int::Dataset &dataset)
{
    const fs::path file = data_file(options, "energy_qp");
    std::ifstream input(file);
    if (!input)
    {
        throw std::runtime_error("cannot open energy_qp file: " + file.string());
    }

    std::vector<QpRecord> records;
    std::string line;
    int line_number = 0;
    while (std::getline(input, line))
    {
        ++line_number;
        if (line.find("K_point") == std::string::npos)
        {
            continue;
        }

        std::istringstream header(line);
        std::string label;
        char colon = '\0';
        int index = 0;
        QpRecord record;
        record.source = file.string() + ":" + std::to_string(line_number);
        if (!(header >> label >> index >> colon >> record.k[0] >> record.k[1] >> record.k[2]) ||
            label != "K_point" || colon != ':')
        {
            throw std::runtime_error("invalid k-point header in " + file.string());
        }
        bool saw_state = false;
        while (std::getline(input, line))
        {
            ++line_number;
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos)
            {
                continue;
            }
            if (line[first] == '-')
            {
                if (saw_state)
                {
                    break;
                }
                continue;
            }

            std::istringstream state_line(line);
            int state = 0;
            double occupation = 0.0;
            double ks_energy_ha = 0.0;
            double qp_energy_ha = 0.0;
            if (!(state_line >> state >> occupation >> ks_energy_ha >> qp_energy_ha))
            {
                continue;
            }
            saw_state = true;
            record.occupations.push_back(occupation);
            record.energies_ry.push_back(qp_energy_ha * PARAM.constants.ha_to_ry);
        }
        if (!saw_state)
        {
            throw std::runtime_error("empty QP block in " + record.source);
        }
        records.push_back(std::move(record));
    }
    return assign_qp_records(records, options, dataset, PARAM.constants.energy_qp_kpoint_tolerance);
}

void calculate_gaps(QuasiparticleBands &qp_bands, const InputParameters &options)
{
    double cbm = std::numeric_limits<double>::max();
    double vbm = -std::numeric_limits<double>::max();
    qp_bands.direct_gap_ry = std::numeric_limits<double>::max();
    qp_bands.transition_gap_ry = std::numeric_limits<double>::max();
    for (int ik = 0; ik != qp_bands.nk; ++ik)
    {
        const auto offset = static_cast<std::size_t>(ik) * qp_bands.nbands;
        double vk = qp_bands.energies_ry[offset];
        double ck = qp_bands.energies_ry[offset + options.nocc];
        for (int ib = 0; ib != options.nocc; ++ib)
        {
            vk = std::max(vk, qp_bands.energies_ry[offset + ib]);
        }
        for (int ib = options.nocc; ib != qp_bands.nbands; ++ib)
        {
            ck = std::min(ck, qp_bands.energies_ry[offset + ib]);
        }
        const auto electron = static_cast<std::size_t>(qp_bands.momentum.plus(ik)) * qp_bands.nbands;
        const auto begin = qp_bands.energies_ry.begin() + electron;
        const double cq = *std::min_element(begin + options.nocc, begin + qp_bands.nbands);
        qp_bands.transition_gap_ry = std::min(qp_bands.transition_gap_ry, cq - vk);
        vbm = std::max(vbm, vk);
        cbm = std::min(cbm, ck);
        qp_bands.direct_gap_ry = std::min(qp_bands.direct_gap_ry, ck - vk);
    }
    qp_bands.indirect_gap_ry = cbm - vbm;
}

} // namespace

QuasiparticleBands read_qp_bands(const InputParameters &options, const librpa_int::Dataset &dataset)
{
    std::string format = options.qp_format;
    if (format == "auto")
    {
        const fs::path path(options.qp_data.empty() ? options.input_dir : options.qp_data);
        if (fs::is_regular_file(path / "energy_qp") ||
            (fs::is_regular_file(path) && path.filename() == "energy_qp"))
        {
            format = "energy_qp";
        }
        else if (options.bse_use_fine_kgrid == 1)
        {
            format = "fine_band";
        }
        else
        {
            throw std::runtime_error("cannot find LibRPA energy_qp; FHI-aims quasiparticle files "
                                     "are intentionally unsupported");
        }
    }
    QuasiparticleBands qp_bands;
    int rank = 0;
    MPI_Comm_rank(dataset.comm_h.comm, &rank);
    if (format == "energy_qp")
    {
        if (rank == 0)
        {
            std::cout << "Reading quasiparticle data (energy_qp) from "
                      << data_file(options, "energy_qp").string() << '\n';
        }
        qp_bands = read_energy_qp_blocks(options, dataset);
    }
    else if (format == "fine_band")
    {
        if (rank == 0)
        {
            std::cout << "Reading quasiparticle data (fine_band) from "
                      << data_file(options, "GW_band_spin_1.dat").string() << '\n';
        }
        qp_bands = read_qp_band_table(options, dataset);
    }
    else
    {
        throw std::invalid_argument("unsupported quasiparticle format: " + format);
    }
    if (options.finite_q())
    {
        std::vector<KPoint> points;
        for (const auto &k : dataset.kfrac_band_list) points.push_back({k.x, k.y, k.z});
        qp_bands.momentum = ExcitonMomentum(points, options.bse_q);
    }
    calculate_gaps(qp_bands, options);
    if (rank == 0)
    {
        const auto flags = std::cout.flags();
        const auto precision = std::cout.precision();
        std::cout << "Read QP energies selected for BSE (eV)\n" << std::right << std::fixed;
        for (int ik = 0; ik < qp_bands.nk; ++ik)
        {
            const auto &k = dataset.kfrac_band_list[static_cast<std::size_t>(ik)];
            std::cout << "  K_point " << ik + 1 << " : " << std::setprecision(8) << k.x << ' '
                      << k.y << ' ' << k.z << '\n'
                      << "      Band           QP_energy(eV)\n";
            const auto offset = static_cast<std::size_t>(ik) * qp_bands.nbands;
            for (int ib = 0; ib < qp_bands.nbands; ++ib)
            {
                std::cout << std::setw(10) << qp_bands.ncore + ib + 1 << std::setw(24)
                          << std::setprecision(12)
                          << qp_bands.energies_ry[offset + ib] * PARAM.constants.ry_to_ev << '\n';
            }
        }
        std::cout << '\n';
        std::cout.flags(flags);
        std::cout.precision(precision);
    }
    return qp_bands;
}

namespace
{
// Same header constants as LibRPA's velocity_matrix binary v1 reader.
constexpr std::int32_t fine_velocity_v1_marker = -12345680;
constexpr std::int32_t fine_velocity_v1_complex_double = 29;

template <typename T>
T read_fine_velocity_binary_value(std::ifstream &velocity_input, const std::string &velocity_path)
{
    T velocity_header_value{};
    if (!velocity_input.read(reinterpret_cast<char *>(&velocity_header_value),
                             sizeof(velocity_header_value)))
        throw std::runtime_error("truncated fine-grid velocity file: " + velocity_path);
    return velocity_header_value;
}

void check_fine_velocity_dimensions(const std::string &velocity_path, int velocity_nk,
                                    int velocity_nspin, int velocity_nbands,
                                    int fine_nk, int last_band)
{
    if (velocity_nk != fine_nk || velocity_nspin != 1 || velocity_nbands < last_band)
        throw std::runtime_error(
            "fine-grid velocity dimensions do not match the BSE grid: file has "
            + std::to_string(velocity_nk) + " k points, " + std::to_string(velocity_nspin)
            + " spins, " + std::to_string(velocity_nbands) + " bands; needed "
            + std::to_string(fine_nk) + " k points, 1 spin, at least "
            + std::to_string(last_band) + " bands: " + velocity_path);
}

void read_fine_velocity_binary(const std::string &velocity_path, int fine_nk, int last_band,
                               FineVelocityWindow &velocity_window)
{
    std::ifstream velocity_input(velocity_path, std::ios::binary);
    std::int32_t velocity_header[7] = {};
    for (std::int32_t &velocity_header_entry : velocity_header)
        velocity_header_entry
            = read_fine_velocity_binary_value<std::int32_t>(velocity_input, velocity_path);
    // marker, value kind, n_k, n_spin, n_bands, n_aos, n_directions
    if (velocity_header[0] != fine_velocity_v1_marker
        || velocity_header[1] != fine_velocity_v1_complex_double || velocity_header[6] != 3)
        throw std::runtime_error("invalid fine-grid velocity header: " + velocity_path);
    check_fine_velocity_dimensions(velocity_path, velocity_header[2], velocity_header[3],
                                   velocity_header[4], fine_nk, last_band);
    velocity_window.nbands = velocity_header[4];

    // Offset table: one (1-based k index, byte offset) pair per k point.
    std::vector<std::int64_t> velocity_k_offsets(static_cast<std::size_t>(fine_nk), -1);
    for (int table_entry = 0; table_entry < fine_nk; ++table_entry)
    {
        const std::int32_t velocity_ik
            = read_fine_velocity_binary_value<std::int32_t>(velocity_input, velocity_path);
        const std::int64_t velocity_offset
            = read_fine_velocity_binary_value<std::int64_t>(velocity_input, velocity_path);
        if (velocity_ik < 1 || velocity_ik > fine_nk || velocity_offset < 0
            || velocity_k_offsets[velocity_ik - 1] >= 0)
            throw std::runtime_error("invalid fine-grid velocity k table: " + velocity_path);
        velocity_k_offsets[velocity_ik - 1] = velocity_offset;
    }

    const std::size_t velocity_block_size = static_cast<std::size_t>(3)
        * velocity_window.nbands * velocity_window.nbands;
    velocity_window.velocity_elements.resize(velocity_block_size * velocity_window.k_count);
    for (int window_k = 0; window_k < velocity_window.k_count; ++window_k)
    {
        velocity_input.seekg(velocity_k_offsets[velocity_window.first_k + window_k]);
        Complex *velocity_block
            = velocity_window.velocity_elements.data() + velocity_block_size * window_k;
        if (!velocity_input.read(reinterpret_cast<char *>(velocity_block),
                                 static_cast<std::streamsize>(velocity_block_size * sizeof(Complex))))
            throw std::runtime_error("truncated fine-grid velocity file: " + velocity_path);
    }
}

void read_fine_velocity_text(const std::string &velocity_path, int fine_nk, int last_band,
                             FineVelocityWindow &velocity_window)
{
    std::ifstream velocity_input(velocity_path);
    int velocity_nk = 0;
    int velocity_nspin = 0;
    int velocity_nbands = 0;
    int velocity_nao = 0;
    if (!(velocity_input >> velocity_nk >> velocity_nspin >> velocity_nbands >> velocity_nao))
        throw std::runtime_error("invalid fine-grid velocity header: " + velocity_path);
    check_fine_velocity_dimensions(velocity_path, velocity_nk, velocity_nspin,
                                   velocity_nbands, fine_nk, last_band);
    velocity_window.nbands = velocity_nbands;
    const std::size_t velocity_matrix_size
        = static_cast<std::size_t>(velocity_nbands) * velocity_nbands;
    velocity_window.velocity_elements.resize(3 * velocity_matrix_size * velocity_window.k_count);

    // Blocks "direction k spin" in fixed order; stop after the last k point needed.
    const int window_end = velocity_window.first_k + velocity_window.k_count;
    for (int ik = 0; ik < window_end; ++ik)
    {
        for (int direction = 0; direction < 3; ++direction)
        {
            int file_direction = 0;
            int file_k = 0;
            int file_spin = 0;
            if (!(velocity_input >> file_direction >> file_k >> file_spin)
                || file_direction != direction + 1 || file_k != ik + 1 || file_spin != 1)
                throw std::runtime_error("unexpected fine-grid velocity block: " + velocity_path);
            for (std::size_t matrix_element = 0; matrix_element < velocity_matrix_size;
                 ++matrix_element)
            {
                double velocity_real = 0.0;
                double velocity_imag = 0.0;
                if (!(velocity_input >> velocity_real >> velocity_imag))
                    throw std::runtime_error("truncated fine-grid velocity file: " + velocity_path);
                if (ik < velocity_window.first_k) continue;
                velocity_window.velocity_elements[
                    (static_cast<std::size_t>(ik - velocity_window.first_k) * 3 + direction)
                        * velocity_matrix_size + matrix_element]
                    = Complex(velocity_real, velocity_imag);
            }
        }
    }
}
} // namespace

const Complex &FineVelocityWindow::element(int ik, int direction, int row, int column) const
{
    const std::size_t velocity_matrix_index
        = static_cast<std::size_t>(ik - first_k) * 3 + direction;
    return velocity_elements[(velocity_matrix_index * nbands + row) * nbands + column];
}

FineVelocityWindow read_fine_velocity_window(const std::string &velocity_path, int fine_nk,
                                             int last_band, int first_k, int k_count)
{
    if (first_k < 0 || k_count < 0 || first_k + k_count > fine_nk)
        throw std::invalid_argument("fine-grid velocity k window is outside the BSE grid");
    FineVelocityWindow velocity_window;
    velocity_window.first_k = first_k;
    velocity_window.k_count = k_count;

    // Binary v1 starts with a negative marker; a text file starts with digits.
    std::ifstream velocity_probe(velocity_path, std::ios::binary);
    if (!velocity_probe)
        throw std::runtime_error("cannot open fine-grid velocity file: " + velocity_path);
    const std::int32_t velocity_marker
        = read_fine_velocity_binary_value<std::int32_t>(velocity_probe, velocity_path);
    velocity_probe.close();
    if (velocity_marker == fine_velocity_v1_marker)
        read_fine_velocity_binary(velocity_path, fine_nk, last_band, velocity_window);
    else
        read_fine_velocity_text(velocity_path, fine_nk, last_band, velocity_window);

    // File unit eV*Angstrom -> Hartree*Bohr, as in LibRPA read_velocity.
    for (Complex &velocity_element : velocity_window.velocity_elements)
        velocity_element = librpa_int::ANG2BOHR * velocity_element / librpa_int::HA2EV;
    return velocity_window;
}

TensorMap<Complex> convert_lri_coefficients(librpa_int::Dataset &dataset)
{
    TensorMap<Complex> ri_coefficients;
    auto ri_coefficients_memory = watch_memory("ri_coefficients", ri_coefficients);
    for (const auto &[iat, blocks] : dataset.cs_data.data_libri)
    {
        for (const auto &[key, tensor] : blocks)
        {
            ri_coefficients[static_cast<int>(iat)][{static_cast<int>(key.first), key.second}] =
                RI::Global_Func::convert<Complex>(tensor);
        }
    }
    MemoryTracker::instance().checkpoint();
    dataset.cs_data.clear();
    return ri_coefficients;
}

namespace
{
// One LibRPA Wc file to read: atom pair (iat, jat) and the index of its cell.
struct WcFileTask
{
    int iat = 0;
    int jat = 0;
    std::size_t ir = 0;
};

// Read the whole Wc file at once; the parser then walks one buffer instead of
// running one istream extraction per number.
std::string read_wc_file_text(const fs::path &wc_file)
{
    std::ifstream wc_input(wc_file, std::ios::binary);
    if (!wc_input)
    {
        throw std::runtime_error("cannot open screened interaction: " + wc_file.string());
    }
    wc_input.seekg(0, std::ios::end);
    const std::streamoff wc_file_size = wc_input.tellg();
    if (wc_file_size < 0)
    {
        throw std::runtime_error("cannot size screened interaction: " + wc_file.string());
    }
    wc_input.seekg(0, std::ios::beg);
    std::string wc_file_text(static_cast<std::size_t>(wc_file_size), '\0');
    if (wc_file_size > 0 && !wc_input.read(&wc_file_text[0], wc_file_size))
    {
        throw std::runtime_error("failed reading screened interaction: " + wc_file.string());
    }
    return wc_file_text;
}

// Parse the "( Rx Ry Rz )" cell written by LibRPA in a MatrixMarket comment line.
// Returns false when the line carries no complete cell.
bool parse_wc_comment_cell(const std::string &wc_comment_line, Cell &wc_cell)
{
    const std::size_t wc_left = wc_comment_line.find('(');
    if (wc_left == std::string::npos)
    {
        return false;
    }
    const std::size_t wc_right = wc_comment_line.find(')', wc_left);
    if (wc_right == std::string::npos)
    {
        return false;
    }
    // Copy the cell text so every integer token ends in whitespace or '\0'.
    const std::string wc_cell_text =
        wc_comment_line.substr(wc_left + 1, wc_right - wc_left - 1);
    const char *wc_cell_cursor = wc_cell_text.c_str();
    try
    {
        wc_cell[0] = aims_read_integer(wc_cell_cursor);
        wc_cell[1] = aims_read_integer(wc_cell_cursor);
        wc_cell[2] = aims_read_integer(wc_cell_cursor);
    }
    catch (const std::runtime_error &)
    {
        return false;
    }
    return true;
}

// Read one complex MatrixMarket Wc(R) file: the cell R from the comment
// header, then nnz entries "row col re im" (1-based) into a dense tensor.
void read_wc_matrix_market(const fs::path &wc_file, Cell &wc_cell,
                           RI::Tensor<Complex> &wc_tensor)
{
    const std::string wc_file_text = read_wc_file_text(wc_file);
    std::size_t wc_line_begin = 0;
    std::string wc_line;
    bool wc_found_cell = false;
    bool wc_found_dimensions = false;

    // Header: banner and '%' comments, then the "nrow ncol nnz" line.
    while (wc_line_begin < wc_file_text.size())
    {
        std::size_t wc_line_end = wc_file_text.find('\n', wc_line_begin);
        if (wc_line_end == std::string::npos)
        {
            wc_line_end = wc_file_text.size();
        }
        wc_line = wc_file_text.substr(wc_line_begin, wc_line_end - wc_line_begin);
        wc_line_begin = wc_line_end + 1;
        if (!wc_line.empty() && wc_line.front() == '%')
        {
            Cell wc_comment_cell{};
            if (parse_wc_comment_cell(wc_line, wc_comment_cell))
            {
                wc_cell = wc_comment_cell;
                wc_found_cell = true;
            }
            continue;
        }
        wc_found_dimensions = true;
        break;
    }
    if (!wc_found_cell)
    {
        throw std::runtime_error("missing R vector in " + wc_file.string());
    }
    if (!wc_found_dimensions)
    {
        throw std::runtime_error("invalid MatrixMarket dimensions in " + wc_file.string());
    }

    int wc_rows = 0;
    int wc_columns = 0;
    int wc_entries = 0;
    try
    {
        const char *wc_dimension_cursor = wc_line.c_str();
        wc_rows = aims_read_integer(wc_dimension_cursor);
        wc_columns = aims_read_integer(wc_dimension_cursor);
        wc_entries = aims_read_integer(wc_dimension_cursor);
    }
    catch (const std::runtime_error &)
    {
        throw std::runtime_error("invalid MatrixMarket dimensions in " + wc_file.string());
    }
    if (wc_rows < 0 || wc_columns < 0 || wc_entries < 0)
    {
        throw std::runtime_error("invalid MatrixMarket dimensions in " + wc_file.string());
    }

    const std::size_t wc_row_count = static_cast<std::size_t>(wc_rows);
    const std::size_t wc_column_count = static_cast<std::size_t>(wc_columns);
    wc_tensor = RI::Tensor<Complex>({wc_row_count, wc_column_count});
    // The entry lines start after the dimension line; the buffer is
    // '\0'-terminated, so a truncated file fails in the number parser.
    const char *wc_entry_cursor =
        wc_file_text.c_str() + std::min(wc_line_begin, wc_file_text.size());
    try
    {
        for (int wc_entry = 0; wc_entry < wc_entries; ++wc_entry)
        {
            const int wc_row = aims_read_integer(wc_entry_cursor);
            const int wc_column = aims_read_integer(wc_entry_cursor);
            const double wc_real = aims_read_real(wc_entry_cursor);
            const double wc_imag = aims_read_real(wc_entry_cursor);
            if (wc_row < 1 || wc_column < 1 || wc_row > wc_rows || wc_column > wc_columns)
            {
                throw std::runtime_error("entry index out of range");
            }
            wc_tensor(static_cast<std::size_t>(wc_row - 1),
                      static_cast<std::size_t>(wc_column - 1)) = Complex(wc_real, wc_imag);
        }
    }
    catch (const std::runtime_error &)
    {
        throw std::runtime_error("invalid MatrixMarket entry in " + wc_file.string());
    }
}
} // namespace

TensorMap<Complex> read_screened_interaction(
    const InputParameters &options,
    const TensorMap<Complex> &bare_coulomb,
    std::size_t cell_count,
    const std::vector<int> &local_i_atoms,
    const std::vector<int> &local_j_atoms,
    const InteractionOwnership *wc_ownership,
    const LibRPA_API::BareCoulombCellTransform *wc_bare_transform)
{
    TensorMap<Complex> screened;
    auto screened_memory = watch_memory("screening.W_R", screened);
    const fs::path wc_dir = options.screened_dir.empty()
                                ? fs::path(options.input_dir).parent_path() / "librpa.d"
                                : fs::path(options.screened_dir);

    // Every (local I, local J, R) file of this rank, in the former read order.
    std::vector<WcFileTask> wc_file_tasks;
    for (const int iat : local_i_atoms)
    {
        for (const int jat : local_j_atoms)
        {
            for (std::size_t ir = 0; ir != cell_count; ++ir)
            {
                // Each file is read by one rank of the node only.
                if (wc_ownership != nullptr && !wc_ownership->owns(iat, jat, ir))
                {
                    continue;
                }
                WcFileTask wc_file_task;
                wc_file_task.iat = iat;
                wc_file_task.jat = jat;
                wc_file_task.ir = ir;
                wc_file_tasks.push_back(wc_file_task);
            }
        }
    }

    // Read and parse the files in parallel. Each thread writes only its own
    // slots; errors are kept per file and rethrown below in file order, so the
    // reported error does not depend on the thread schedule.
    std::vector<RI::Tensor<Complex>> wc_file_tensors(wc_file_tasks.size());
    auto wc_file_tensors_memory = watch_memory("wc_file_tensors", wc_file_tensors);
    std::vector<Cell> wc_file_cells(wc_file_tasks.size());
    std::vector<std::string> wc_file_errors(wc_file_tasks.size());
    const long long wc_file_count = static_cast<long long>(wc_file_tasks.size());
#pragma omp parallel for schedule(dynamic)
    for (long long wc_file_index = 0; wc_file_index < wc_file_count; ++wc_file_index)
    {
        const WcFileTask &wc_file_task = wc_file_tasks[static_cast<std::size_t>(wc_file_index)];
        std::ostringstream wc_file_name;
        wc_file_name << "Wc_Mu_" << wc_file_task.iat << "_Nu_" << wc_file_task.jat
                     << "_iR_" << wc_file_task.ir << "_ifreq_0.mtx";
        try
        {
            read_wc_matrix_market(wc_dir / wc_file_name.str(),
                                  wc_file_cells[static_cast<std::size_t>(wc_file_index)],
                                  wc_file_tensors[static_cast<std::size_t>(wc_file_index)]);
            if (wc_bare_transform != nullptr)
            {
                // W(R,iw0) = V(R) + Wc(R,iw0), with V(R) of this cell only.
                wc_bare_transform->add_cell_block(
                    wc_file_task.iat, wc_file_task.jat,
                    wc_file_cells[static_cast<std::size_t>(wc_file_index)],
                    wc_file_tensors[static_cast<std::size_t>(wc_file_index)]);
            }
        }
        catch (const std::exception &wc_file_error)
        {
            wc_file_errors[static_cast<std::size_t>(wc_file_index)] = wc_file_error.what();
        }
    }
    for (const std::string &wc_file_error : wc_file_errors)
    {
        if (!wc_file_error.empty())
        {
            throw std::runtime_error(wc_file_error);
        }
    }

    for (std::size_t wc_file_index = 0; wc_file_index != wc_file_tasks.size(); ++wc_file_index)
    {
        const WcFileTask &wc_file_task = wc_file_tasks[wc_file_index];
        const Cell &wc_cell = wc_file_cells[wc_file_index];
        RI::Tensor<Complex> &wc_tensor = wc_file_tensors[wc_file_index];
        if (wc_bare_transform != nullptr)
        {
            // V(R) was already added when the file was read.
            screened[wc_file_task.iat][{wc_file_task.jat, wc_cell}] = std::move(wc_tensor);
            continue;
        }
        const auto bare_iter = bare_coulomb.at(wc_file_task.iat).find({wc_file_task.jat, wc_cell});
        if (bare_iter == bare_coulomb.at(wc_file_task.iat).end())
        {
            throw std::runtime_error("Wc R vector is absent from bare Coulomb map");
        }
        if (bare_iter->second.shape.size() != 2
            || bare_iter->second.shape[0] != wc_tensor.shape[0]
            || bare_iter->second.shape[1] != wc_tensor.shape[1])
        {
            std::ostringstream wc_file_name;
            wc_file_name << "Wc_Mu_" << wc_file_task.iat << "_Nu_" << wc_file_task.jat
                         << "_iR_" << wc_file_task.ir << "_ifreq_0.mtx";
            throw std::runtime_error("Wc and bare Coulomb dimensions differ in "
                                     + (wc_dir / wc_file_name.str()).string());
        }
        // LibRPA writes the correlation part Wc = W - V.  At the
        // lowest minimax imaginary-frequency node used here, Fourier
        // linearity gives W(R,iw0) = V(R) + Wc(R,iw0).  This is the
        // static-limit real-space interaction contracted by LibRI in
        // the direct electron-hole kernel.
        wc_tensor += bare_iter->second;
        screened[wc_file_task.iat][{wc_file_task.jat, wc_cell}] = std::move(wc_tensor);
    }
    return screened;
}

void remap_to_nearest_bvk_cell(TensorMap<Complex> &tensors, const librpa_int::Dataset &dataset)
{
    std::map<int, std::array<double, 3>> positions;
    for (const auto &[iat, position] : dataset.atoms.coords)
    {
        positions[static_cast<int>(iat)] = {position.x, position.y, position.z};
    }

    RI::Cell_Nearest<int, int, 3, double, 3> nearest;
    nearest.init(positions, dataset.pbc.latvec_array, dataset.pbc.period_array);
    for (int iat = 0; iat != static_cast<int>(dataset.atoms.size()); ++iat)
    {
        for (int jat = 0; jat != static_cast<int>(dataset.atoms.size()); ++jat)
        {
            for (const auto &rv : dataset.pbc.Rlist)
            {
                const Cell old_cell{rv.x, rv.y, rv.z};
                double distance = 0.0;
                const Cell new_cell = nearest.cell_nearest_direction(iat, jat, old_cell, distance);
                if (new_cell != old_cell)
                {
                    move_tensor(tensors, iat, jat, old_cell, new_cell);
                }
            }
        }
    }
}

void remap_to_nearest_bvk_cell(TensorMap<Complex> &tensors, const librpa_int::Dataset &dataset,
                               const std::array<int, 3> &tensor_period)
{
    std::map<int, std::array<double, 3>> positions;
    for (const auto &[iat, position] : dataset.atoms.coords)
    {
        positions[static_cast<int>(iat)] = {position.x, position.y, position.z};
    }

    RI::Cell_Nearest<int, int, 3, double, 3> nearest;
    nearest.init(positions, dataset.pbc.latvec_array, tensor_period);
    for (auto &[iat, tensor_blocks] : tensors)
    {
        // The keys change while moving: collect the moves first.
        std::vector<std::pair<AtomCell, Cell>> tensor_cell_moves;
        for (const auto &[tensor_key, tensor_block] : tensor_blocks)
        {
            double distance = 0.0;
            const Cell new_cell =
                nearest.cell_nearest_direction(iat, tensor_key.first, tensor_key.second, distance);
            if (new_cell != tensor_key.second)
            {
                tensor_cell_moves.emplace_back(tensor_key, new_cell);
            }
        }
        for (const auto &[tensor_old_key, tensor_new_cell] : tensor_cell_moves)
        {
            move_tensor(tensors, iat, tensor_old_key.first, tensor_old_key.second,
                        tensor_new_cell);
        }
    }
}

} // namespace libbse
