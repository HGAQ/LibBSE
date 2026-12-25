#include "utils/memory_views.h"
#include "spectrum.h"
#include "lanczos_spectrum.h"
#include "interface/librpa_api.h"
#include "io/bse_files.h"

#include <RI/ri/Cell_Nearest.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace libbse
{
namespace
{

Complex phase(const librpa_int::Vector3_Order<double> &k,
              const librpa_int::Vector3_Order<int> &r, double sign)
{
    const double argument = sign * 2.0 * PARAM.constants.pi
                            * (k.x * r.x + k.y * r.y + k.z * r.z);
    return std::exp(Complex(0.0, argument));
}

struct PairPartition
{
    int first = 0;
    int count = 0;
};

PairPartition pair_partition(int dimension, int mpi_size, int rank)
{
    const int base = dimension / mpi_size;
    const int remainder = dimension % mpi_size;
    return {rank * base + std::min(rank, remainder),
            base + (rank < remainder ? 1 : 0)};
}

int pair_owner(int pair, int dimension, int mpi_size)
{
    const int base = dimension / mpi_size;
    const int remainder = dimension % mpi_size;
    const int larger_end = (base + 1) * remainder;
    if (pair < larger_end) return pair / (base + 1);
    if (base == 0)
        throw std::logic_error("invalid owner for velocity-matrix pair");
    return remainder + (pair - larger_end) / base;
}

std::size_t velocity_index(int direction, int local_pair, int local_pairs)
{
    return static_cast<std::size_t>(direction) * local_pairs + local_pair;
}

double mean_squared(const std::array<Complex, 3> &dipole)
{
    return (std::norm(dipole[0]) + std::norm(dipole[1])
            + std::norm(dipole[2])) / 3.0;
}

bool oscillator_energy_is_lower(const OscillatorStrength &left, const OscillatorStrength &right)
{
    return left.energy_ev < right.energy_ev;
}

void write_dipoles(const fs::path &file, const std::vector<double> &energies,
                   const std::vector<std::array<Complex, 3>> &dipoles,
                   const std::vector<double> &mean_squared_dipoles)
{
    std::ofstream output(file);
    if (!output) throw std::runtime_error("cannot write " + file.string());
    output << "Transition dipole moment (a.u.)\n";
    output << std::setw(6) << "State" << std::setw(13) << "Energy (eV)"
           << std::setw(15) << "x" << std::setw(23) << "|x|^2"
           << std::setw(19) << "y" << std::setw(23) << "|y|^2"
           << std::setw(19) << "z" << std::setw(23) << "|z|^2"
           << std::setw(13) << "average" << '\n';
    for (std::size_t state = 0; state < energies.size(); ++state)
    {
        output << std::setw(4) << state << std::setw(13) << std::setprecision(6)
               << energies[state] * PARAM.constants.ry_to_ev
               << std::setw(29) << dipoles[state][0]
               << std::setw(13) << std::norm(dipoles[state][0])
               << std::setw(29) << dipoles[state][1]
               << std::setw(13) << std::norm(dipoles[state][1])
               << std::setw(29) << dipoles[state][2]
               << std::setw(13) << std::norm(dipoles[state][2])
               << std::setw(13) << mean_squared_dipoles[state] << '\n';
    }
}

void write_oscillator_strengths(
    const fs::path &file,
    const std::vector<OscillatorStrength> &strengths,
    const std::string &extra_comment = "")
{
    std::ofstream output(file);
    if (!output) throw std::runtime_error("cannot write " + file.string());
    output << "# Velocity-gauge oscillator strengths (ABACUS Ry convention)\n"
           << extra_comment
           << "# state energy_eV f_x f_y f_z f_isotropic\n"
           << std::scientific << std::setprecision(12);
    for (std::size_t state = 0; state != strengths.size(); ++state)
    {
        const auto &value = strengths[state];
        output << state << ' ' << value.energy_ev << ' '
               << value.directional[0] << ' ' << value.directional[1] << ' '
               << value.directional[2] << ' ' << value.isotropic << '\n';
    }
}

void write_spectrum(const fs::path &file,
                    const std::vector<SpectrumPoint> &spectrum,
                    double broadening_ev)
{
    std::ofstream output(file);
    if (!output) throw std::runtime_error("cannot write " + file.string());
    output << "# Lorentz-broadened oscillator-strength density (eV^-1)\n"
           << "# half_width_eV " << std::setprecision(12)
           << broadening_ev << '\n'
           << "# energy_eV S_x S_y S_z S_isotropic\n"
           << std::scientific << std::setprecision(12);
    for (const auto &point : spectrum)
        output << point.energy_ev << ' ' << point.directional[0] << ' '
               << point.directional[1] << ' ' << point.directional[2]
               << ' ' << point.isotropic << '\n';
}

void validate_velocity_mo(const InputParameters &options,
                          const FineVelocityMo &velocity_mo)
{
    const int dimension = velocity_mo.nk * options.nocc * options.nvirt;
    if (velocity_mo.nbands != options.nocc + options.nvirt
        || velocity_mo.first_pair < 0 || velocity_mo.local_pairs < 0
        || velocity_mo.first_pair + velocity_mo.local_pairs > dimension
        || velocity_mo.values.size()
               != static_cast<std::size_t>(3) * velocity_mo.local_pairs
        || velocity_mo.gaps_ha.size()
               != static_cast<std::size_t>(velocity_mo.local_pairs))
        throw std::invalid_argument("invalid fine-grid velocity_mo shape");
    for (const double gap : velocity_mo.gaps_ha)
        if (std::abs(gap) <= PARAM.constants.zero_gap_tolerance)
            throw std::runtime_error(
                "zero KS gap in velocity-gauge spectrum");
}

void validate_velocity_inputs(
    int nstates, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const std::vector<Complex> &amplitudes_x,
    const std::vector<Complex> *amplitudes_y)
{
    const int dimension = velocity_mo.nk * options.nocc * options.nvirt;
    if (nstates < 0
        || amplitudes_x.size() != static_cast<std::size_t>(nstates) * dimension
        || (amplitudes_y != nullptr && amplitudes_y->size() != amplitudes_x.size())
        || velocity_mo.first_pair != 0
        || velocity_mo.local_pairs != dimension)
        throw std::invalid_argument("invalid excitation amplitudes for velocity gauge");
    validate_velocity_mo(options, velocity_mo);
}

void validate_distributed_velocity_inputs(
    MPI_Comm comm, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const DistributedAmplitudes &amplitudes_x,
    const DistributedAmplitudes *amplitudes_y)
{
    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &mpi_size);
    const int dimension = velocity_mo.nk * options.nocc * options.nvirt;
    const int base = dimension / mpi_size;
    const int remainder = dimension % mpi_size;
    const int expected_first = rank * base + std::min(rank, remainder);
    const int expected_count = base + (rank < remainder ? 1 : 0);
    const auto shape_matches = [&](const DistributedAmplitudes &amplitudes)
    {
        return amplitudes.dimension == dimension
               && amplitudes.nstates > 0
               && amplitudes.first_pair == expected_first
               && amplitudes.local_pairs == expected_count
               && amplitudes.values.size()
                      == static_cast<std::size_t>(amplitudes.nstates)
                             * amplitudes.local_pairs;
    };
    if (!shape_matches(amplitudes_x)
        || (amplitudes_y != nullptr
            && (!shape_matches(*amplitudes_y)
                || amplitudes_y->nstates != amplitudes_x.nstates)))
        throw std::invalid_argument(
            "invalid distributed excitation amplitudes for velocity gauge");
    validate_velocity_mo(options, velocity_mo);
    if (velocity_mo.first_pair != expected_first
        || velocity_mo.local_pairs != expected_count)
        throw std::invalid_argument(
            "velocity_mo and excitation-amplitude ownership do not match");
}

// Copy of the three velocity vectors and of the gap vector on every rank.
FineVelocityMo replicate_fine_velocity_mo(const FineVelocityMo &local_velocity, int dimension,
                                          MPI_Comm comm)
{
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const PairPartition part = pair_partition(dimension, size, rank);
    FineVelocityMo velocity;
    auto velocity_memory = watch_memory("spectrum.velocity", velocity);
    velocity.nk = local_velocity.nk;
    velocity.nbands = local_velocity.nbands;
    velocity.first_pair = 0;
    velocity.local_pairs = dimension;
    velocity.values.resize(static_cast<std::size_t>(3) * dimension);
    velocity.gaps_ha.resize(dimension);
    std::vector<int> counts(size);
    std::vector<int> offsets(size);
    auto counts_memory = libbse::watch_memory("spectrum.counts", counts);
    auto offsets_memory = libbse::watch_memory("spectrum.offsets", offsets);
    for (int process = 0; process < size; ++process)
    {
        const PairPartition range = pair_partition(dimension, size, process);
        counts[process] = range.count;
        offsets[process] = range.first;
    }
    MPI_Allgatherv(local_velocity.gaps_ha.data(), part.count, MPI_DOUBLE,
                   velocity.gaps_ha.data(), counts.data(), offsets.data(), MPI_DOUBLE, comm);
    for (int axis = 0; axis < 3; ++axis)
    {
        const Complex *local_axis_values =
            part.count ? local_velocity.values.data() + static_cast<std::size_t>(axis) * part.count
                       : nullptr;
        MPI_Allgatherv(local_axis_values, part.count, MPI_C_DOUBLE_COMPLEX,
                       velocity.values.data() + static_cast<std::size_t>(axis) * dimension,
                       counts.data(), offsets.data(), MPI_C_DOUBLE_COMPLEX, comm);
    }
    return velocity;
}

std::array<Complex, 3> transition_dipole_slice(
    int state, int first_pair, int pair_stride,
    const InputParameters &options, const FineVelocityMo &velocity_mo,
    const std::vector<Complex> &amplitudes_x,
    const std::vector<Complex> *amplitudes_y)
{
    const int pair_dimension = options.nocc * options.nvirt;
    const int dimension = velocity_mo.nk * pair_dimension;
    std::array<Complex, 3> result{};
    for (int pair = first_pair; pair < dimension; pair += pair_stride)
    {
        const int velocity_pair = pair - velocity_mo.first_pair;
        if (velocity_pair < 0 || velocity_pair >= velocity_mo.local_pairs)
            throw std::invalid_argument(
                "serial velocity_mo does not cover all excitation pairs");
        const double gap = velocity_mo.gaps_ha[velocity_pair];
        if (std::abs(gap) <= PARAM.constants.zero_gap_tolerance)
            throw std::runtime_error("zero KS gap in velocity-gauge spectrum");
        const auto amplitude_index = static_cast<std::size_t>(state) * dimension + pair;
        for (int direction = 0; direction < 3; ++direction)
        {
            const Complex v = velocity_mo.values[velocity_index(
                direction, velocity_pair, velocity_mo.local_pairs)];
            result[direction] += v * amplitudes_x[amplitude_index] / gap;
            if (amplitudes_y != nullptr)
                result[direction] -= std::conj(v)
                                     * (*amplitudes_y)[amplitude_index] / gap;
        }
    }
    const Complex prefactor(0.0, std::sqrt(2.0));
    for (Complex &value : result) value *= prefactor;
    return result;
}

std::array<Complex, 3> distributed_transition_dipole(
    int state, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const DistributedAmplitudes &amplitudes_x,
    const DistributedAmplitudes *amplitudes_y)
{
    std::array<Complex, 3> result{};
    for (int local_index = 0; local_index < amplitudes_x.local_pairs;
         ++local_index)
    {
        const double gap = velocity_mo.gaps_ha[local_index];
        const Complex x = amplitudes_x(state, local_index);
        const Complex y = amplitudes_y == nullptr
                              ? Complex{}
                              : (*amplitudes_y)(state, local_index);
        for (int direction = 0; direction < 3; ++direction)
        {
            const Complex v = velocity_mo.values[velocity_index(
                direction, local_index, velocity_mo.local_pairs)];
            result[direction] += v * x / gap;
            if (amplitudes_y != nullptr)
                result[direction] -= std::conj(v) * y / gap;
        }
    }
    const Complex prefactor(0.0, std::sqrt(2.0));
    for (Complex &value : result) value *= prefactor;
    return result;
}

template <typename T>
void broadcast_vector(std::vector<T> &values, MPI_Datatype datatype,
                      int count, MPI_Comm comm)
{
    if (count < 0
        || static_cast<std::size_t>(count) > values.max_size())
        throw std::overflow_error("invalid MPI broadcast vector size");
    values.resize(static_cast<std::size_t>(count));
    MPI_Bcast(values.data(), count, datatype, 0, comm);
}

} // namespace

std::vector<OscillatorStrength> calculate_oscillator_strengths(
    const std::vector<double> &energies_ry,
    const std::vector<std::array<Complex, 3>> &dipoles,
    int kpoint_count)
{
    if (energies_ry.size() != dipoles.size() || kpoint_count <= 0)
        throw std::invalid_argument(
            "invalid excitation energies, dipoles, or k-point count");
    std::vector<OscillatorStrength> result(energies_ry.size());
    auto result_memory = libbse::watch_memory("spectrum.result", result);
    for (std::size_t state = 0; state != energies_ry.size(); ++state)
    {
        if (!std::isfinite(energies_ry[state]) || energies_ry[state] < 0.0)
            throw std::invalid_argument(
                "oscillator strength requires non-negative excitation energies");
        auto &strength = result[state];
        strength.energy_ev
            = energies_ry[state] * PARAM.constants.ry_to_ev;
        for (int direction = 0; direction != 3; ++direction)
        {
            // Match ABACUS trans_analysis: its reported per-state quantity is
            // 2 Omega_Ry |d_alpha|^2.  This is an extensive sampled-supercell
            // Ry convention, not the intensive dimensionless oscillator
            // strength.  The sum-rule normalization is applied separately.
            strength.directional[direction]
                = 2.0 * energies_ry[state]
                  * std::norm(dipoles[state][direction]);
        }
        strength.isotropic
            = (strength.directional[0] + strength.directional[1]
               + strength.directional[2]) / 3.0;
    }
    return result;
}

std::vector<SpectrumPoint> broaden_oscillator_spectrum(
    const InputParameters &options,
    const std::vector<OscillatorStrength> &strengths)
{
    const double gamma = options.spectrum_broadening_ev;
    const double minimum = options.spectrum_energy_min_ev;
    double maximum = options.spectrum_energy_max_ev;
    if (maximum < 0.0)
    {
        maximum = minimum;
        for (const auto &strength : strengths)
            maximum = std::max(maximum, strength.energy_ev);
        maximum += 5.0 * gamma;
    }
    if (gamma <= 0.0 || options.spectrum_energy_step_ev <= 0.0
        || maximum < minimum)
        throw std::invalid_argument("invalid optical-spectrum grid");

    const double span = maximum - minimum;
    const double raw_points = span / options.spectrum_energy_step_ev;
    if (raw_points > 1.0e7)
        throw std::overflow_error("optical-spectrum grid is too large");
    const std::size_t npoints
        = static_cast<std::size_t>(std::floor(raw_points + 1.0e-12)) + 1;
    std::vector<SpectrumPoint> result(npoints);
    auto result_memory = libbse::watch_memory("spectrum.result", result);
    for (std::size_t index = 0; index != npoints; ++index)
    {
        auto &point = result[index];
        point.energy_ev = minimum
                          + index * options.spectrum_energy_step_ev;
        for (const auto &strength : strengths)
        {
            const double difference = point.energy_ev - strength.energy_ev;
            const double lorentzian
                = gamma / (PARAM.constants.pi
                           * (difference * difference + gamma * gamma));
            for (int direction = 0; direction != 3; ++direction)
                point.directional[direction]
                    += strength.directional[direction] * lorentzian;
            point.isotropic += strength.isotropic * lorentzian;
        }
    }
    return result;
}

std::array<Complex, 3> velocity_gauge_transition_dipole(
    int state, const InputParameters &options, const FineVelocityMo &velocity_mo,
    const std::vector<Complex> &amplitudes_x,
    const std::vector<Complex> *amplitudes_y)
{
    const int pair_dimension = options.nocc * options.nvirt;
    const int dimension = velocity_mo.nk * pair_dimension;
    if (state < 0 || state >= static_cast<int>(amplitudes_x.size() / dimension))
        throw std::invalid_argument("invalid excitation state for velocity gauge");
    validate_velocity_inputs(static_cast<int>(amplitudes_x.size() / dimension),
                             options, velocity_mo, amplitudes_x, amplitudes_y);
    return transition_dipole_slice(state, 0, 1, options, velocity_mo,
                                   amplitudes_x, amplitudes_y);
}

std::vector<std::array<Complex, 3>> velocity_gauge_transition_dipoles_mpi(
    MPI_Comm comm, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const DistributedAmplitudes &amplitudes_x,
    const DistributedAmplitudes *amplitudes_y)
{
    validate_distributed_velocity_inputs(
        comm, options, velocity_mo, amplitudes_x, amplitudes_y);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    const int nstates = amplitudes_x.nstates;
    std::vector<std::array<Complex, 3>> local(static_cast<std::size_t>(nstates));
    auto local_memory = libbse::watch_memory("spectrum.local", local);
    for (int state = 0; state < nstates; ++state)
        local[state] = distributed_transition_dipole(
            state, options, velocity_mo, amplitudes_x, amplitudes_y);

    std::vector<std::array<Complex, 3>> result;
    auto result_memory = libbse::watch_memory("spectrum.result", result);
    if (rank == 0) result.resize(static_cast<std::size_t>(nstates));
    MPI_Reduce(local.data(), rank == 0 ? result.data() : nullptr,
               3 * nstates, MPI_C_DOUBLE_COMPLEX, MPI_SUM, 0, comm);
    return result;
}

std::vector<std::array<Complex, 3>> tda_transition_momenta_mpi(
    MPI_Comm comm, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const DistributedAmplitudes &amplitudes)
{
    validate_distributed_velocity_inputs(
        comm, options, velocity_mo, amplitudes, nullptr);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int nstates = amplitudes.nstates;
    std::vector<std::array<Complex, 3>> local(static_cast<std::size_t>(nstates));
    auto local_memory = libbse::watch_memory("spectrum.local", local);
#pragma omp parallel for schedule(static)
    for (int state = 0; state < nstates; ++state)
        for (int pair = 0; pair < amplitudes.local_pairs; ++pair)
            for (int axis = 0; axis < 3; ++axis)
                local[state][axis] += velocity_mo.values[velocity_index(
                    axis, pair, velocity_mo.local_pairs)] * amplitudes(state, pair);
    std::vector<std::array<Complex, 3>> result;
    auto result_memory = libbse::watch_memory("spectrum.result", result);
    if (rank == 0) result.resize(static_cast<std::size_t>(nstates));
    // FUNNELED: all MPI calls are outside the OpenMP parallel region.
    MPI_Reduce(local.data(), rank == 0 ? result.data() : nullptr,
               3 * nstates, MPI_C_DOUBLE_COMPLEX, MPI_SUM, 0, comm);
    return result;
}

FineVelocityMo prepare_fine_velocity_mo(
    const InputParameters &options, const QuasiparticleBands &qp,
    const std::shared_ptr<librpa_int::Dataset> &dataset,
    const std::vector<Complex> &band_gauge_phases)
{
    int rank = 0;
    int mpi_size = 1;
    MPI_Comm_rank(dataset->comm_h.comm, &rank);
    MPI_Comm_size(dataset->comm_h.comm, &mpi_size);
    const int nao = dataset->mf.get_n_aos();
    const int coarse_nk = dataset->mf.get_n_kpoints();
    const int fine_nk = dataset->mf_band.get_n_kpoints();
    const int pair_dimension = options.nocc * options.nvirt;
    const int dimension = fine_nk * pair_dimension;
    const int selected_bands = options.nocc + options.nvirt;
    const bool velocity_on_fine_grid = options.velocity_kgrid == "fine";
    if (!velocity_on_fine_grid
        && (dataset->velocity_matrix.size() != 1
            || static_cast<int>(dataset->velocity_matrix[0].size()) != coarse_nk))
        throw std::runtime_error("coarse-grid velocity matrix was not loaded");
    if (band_gauge_phases.size()
        != static_cast<std::size_t>(fine_nk) * selected_bands)
        throw std::invalid_argument("invalid fine-grid band-gauge phase table");

    const int last_band = qp.ncore + options.nocc + options.nvirt;
    const auto &eigenvalues = dataset->mf_band.get_eigenvals()[0];
    if (eigenvalues.nr != fine_nk || eigenvalues.nc < last_band)
        throw std::runtime_error(
            "fine-grid eigenvalues do not contain the selected BSE bands");

    const PairPartition partition = pair_partition(dimension, mpi_size, rank);
    FineVelocityMo fine_velocity;
    auto fine_velocity_memory = watch_memory("spectrum.fine_velocity", fine_velocity);
    fine_velocity.nk = fine_nk;
    fine_velocity.nbands = options.nocc + options.nvirt;
    fine_velocity.first_pair = partition.first;
    fine_velocity.local_pairs = partition.count;
    fine_velocity.values.assign(static_cast<std::size_t>(3) * partition.count,
                         Complex{});
    fine_velocity.gaps_ha.resize(static_cast<std::size_t>(partition.count));
    for (int local_pair = 0; local_pair < partition.count; ++local_pair)
    {
        const int pair = partition.first + local_pair;
        const int ik = pair / pair_dimension;
        const int pair_in_k = pair % pair_dimension;
        const int i = pair_in_k / options.nvirt;
        const int a = pair_in_k % options.nvirt;
        fine_velocity.gaps_ha[local_pair]
            = eigenvalues(ik, qp.ncore + options.nocc + a)
              - eigenvalues(ik, qp.ncore + i);
    }

    bool grids_match = coarse_nk == fine_nk;
    for (int ik = 0; grids_match && ik < coarse_nk; ++ik)
    {
        const auto &coarse = dataset->pbc.kfrac_list[ik];
        const auto &fine = dataset->kfrac_band_list[ik];
        grids_match = std::abs(coarse.x - fine.x) <= PARAM.constants.kpoint_tolerance
                      && std::abs(coarse.y - fine.y) <= PARAM.constants.kpoint_tolerance
                      && std::abs(coarse.z - fine.z) <= PARAM.constants.kpoint_tolerance;
    }
    if (velocity_on_fine_grid)
    {
        // velocity_file is on the BSE k list (band_kpath_info order): no interpolation.
        // Only the k points of this rank's pairs are read.
        const int velocity_first_k = partition.first / pair_dimension;
        const int velocity_k_count = partition.count == 0 ? 0
            : (partition.first + partition.count - 1) / pair_dimension - velocity_first_k + 1;
        const FineVelocityWindow velocity_window = read_fine_velocity_window(
            options.velocity_file, fine_nk, last_band, velocity_first_k, velocity_k_count);
        auto velocity_window_memory = libbse::watch_memory(
            "spectrum.velocity_window", velocity_window.velocity_elements);
        for (int local_pair = 0; local_pair < partition.count; ++local_pair)
        {
            const int pair = partition.first + local_pair;
            const int ik = pair / pair_dimension;
            const int pair_in_k = pair % pair_dimension;
            const int i = pair_in_k / options.nvirt;
            const int a = pair_in_k % options.nvirt;
            // Producer gauge -> gauged wavefunctions, as in the same-grid branch below:
            // <i|v|a> -> p_a conj(p_i) <i|v|a>.
            const Complex gauge_factor
                = band_gauge_phases[static_cast<std::size_t>(ik) * selected_bands
                                    + options.nocc + a]
                  * std::conj(band_gauge_phases[
                      static_cast<std::size_t>(ik) * selected_bands + i]);
            for (int direction = 0; direction < 3; ++direction)
                fine_velocity.values[velocity_index(direction, local_pair, partition.count)]
                    = gauge_factor * velocity_window.element(
                          ik, direction, qp.ncore + options.nocc + a, qp.ncore + i);
        }
        return fine_velocity;
    }
    if (grids_match)
    {
        for (int local_pair = 0; local_pair < partition.count; ++local_pair)
        {
            const int pair = partition.first + local_pair;
            const int ik = pair / pair_dimension;
            const int pair_in_k = pair % pair_dimension;
            const int i = pair_in_k / options.nvirt;
            const int a = pair_in_k % options.nvirt;
            for (int direction = 0; direction < 3; ++direction)
            {
                const auto &matrix = dataset->velocity_matrix[0][ik][direction];
                if (matrix.nr < last_band || matrix.nc < last_band)
                    throw std::runtime_error(
                        "velocity_mo does not contain the selected BSE bands");
                // velocity_mo stores <column|v|row>.
                // If psi_n -> p_n psi_n, then
                // <i|v|a> -> p_a conj(p_i) <i|v|a>.  The BSE amplitudes were
                // built from the gauged fine-grid wavefunctions, whereas the
                // supplied same-grid velocity matrix remains in its producer
                // gauge, so apply the missing covariant factor here.
                const Complex gauge_factor
                    = band_gauge_phases[
                          static_cast<std::size_t>(ik) * selected_bands
                          + options.nocc + a]
                      * std::conj(band_gauge_phases[
                          static_cast<std::size_t>(ik) * selected_bands + i]);
                fine_velocity.values[velocity_index(
                    direction, local_pair, partition.count)]
                    = gauge_factor
                      * matrix(qp.ncore + options.nocc + a, qp.ncore + i);
            }
        }
        return fine_velocity;
    }

    if (dataset->mf.get_n_states() != nao)
        throw std::runtime_error("velocity interpolation requires a complete square coarse KS basis");
    if (static_cast<int>(dataset->pbc.Rlist.size()) != coarse_nk)
        throw std::runtime_error("coarse k/R grids are incompatible for velocity interpolation");

    std::vector<std::array<librpa_int::ComplexMatrix, 3>> velocity_ao_k(
        static_cast<std::size_t>(coarse_nk));
    auto velocity_ao_k_memory = libbse::watch_memory("spectrum.velocity_ao_k", velocity_ao_k);
    for (int ik = 0; ik < coarse_nk; ++ik)
    {
        const auto *wavefunctions = dataset->mf.find_wfc(0, 0, ik);
        if (wavefunctions == nullptr || wavefunctions->nr != nao || wavefunctions->nc != nao)
            throw std::runtime_error("coarse-grid KS wavefunction is missing or incomplete");
        const auto inverse_wfc = LibRPA_API::inverse(*wavefunctions);
        const auto inverse_bra = LibRPA_API::conjugate(inverse_wfc);
        const auto inverse_ket = LibRPA_API::transpose(inverse_wfc);
        for (int direction = 0; direction < 3; ++direction)
        {
            // velocity_mo[p,q] as <q|v|p> (and its
            // spectrum code consequently addresses the virtual,occupied
            // element).  Convert that storage convention back to the usual
            // <p|v|q> matrix before undoing the AO-to-MO transformation.
            const auto velocity_mo = LibRPA_API::transpose(
                dataset->velocity_matrix[0][ik][direction]);
            velocity_ao_k[ik][direction]
                = inverse_bra * velocity_mo * inverse_ket;
        }
    }

    std::vector<std::array<librpa_int::ComplexMatrix, 3>> velocity_ao_r(
        dataset->pbc.Rlist.size());
    auto velocity_ao_r_memory = libbse::watch_memory("spectrum.velocity_ao_r", velocity_ao_r);
    // v_AO(R) = (1/Nk) sum_k exp(-i 2 pi k.R) v_AO(k). Every rank needs all
    // cells, so this sum does not shrink with the rank count; the cells are
    // independent and are shared among the OpenMP threads.
#pragma omp parallel for schedule(static)
    for (std::size_t ir = 0; ir < dataset->pbc.Rlist.size(); ++ir)
    {
        for (int direction = 0; direction < 3; ++direction)
            velocity_ao_r[ir][direction].create(nao, nao);
        for (int ik = 0; ik < coarse_nk; ++ik)
        {
            const Complex factor = phase(dataset->pbc.kfrac_list[ik],
                                         dataset->pbc.Rlist[ir], -1.0)
                                   / static_cast<double>(coarse_nk);
            for (int direction = 0; direction < 3; ++direction)
                LibRPA_API::scale_accumulate(factor, velocity_ao_k[ik][direction],
                                             velocity_ao_r[ir][direction]);
        }
    }
    libbse::MemoryTracker::instance().checkpoint();
    velocity_ao_k.clear();

    // The inverse FFT returns one representative of each coarse-grid BvK
    // equivalence class.  The physically local representative depends on the
    // two atoms carrying an AO matrix element; this is the same nearest-cell
    // remapping used by ABACUS/LibRI for real-space RI tensors.
    std::map<int, std::array<double, 3>> atom_positions;
    for (const auto &[iat, position] : dataset->atoms.coords)
        atom_positions[static_cast<int>(iat)] = {position.x, position.y, position.z};
    RI::Cell_Nearest<int, int, 3, double, 3> nearest;
    nearest.init(atom_positions, dataset->pbc.latvec_array, dataset->pbc.period_array);
    std::vector<std::vector<std::vector<Cell>>> nearest_cells(
        dataset->pbc.Rlist.size(),
        std::vector<std::vector<Cell>>(
            dataset->atoms.size(), std::vector<Cell>(dataset->atoms.size())));
    auto nearest_cells_memory = libbse::watch_memory("spectrum.nearest_cells", nearest_cells);
    for (std::size_t ir = 0; ir < dataset->pbc.Rlist.size(); ++ir)
    {
        const Cell canonical{dataset->pbc.Rlist[ir].x,
                             dataset->pbc.Rlist[ir].y,
                             dataset->pbc.Rlist[ir].z};
        for (int iat = 0; iat < static_cast<int>(dataset->atoms.size()); ++iat)
            for (int jat = 0; jat < static_cast<int>(dataset->atoms.size()); ++jat)
            {
                double distance = 0.0;
                nearest_cells[ir][iat][jat]
                    = nearest.cell_nearest_direction(iat, jat, canonical, distance);
            }
    }

    std::vector<int> local_sources(static_cast<std::size_t>(fine_nk), mpi_size);
    auto local_sources_memory = libbse::watch_memory("spectrum.local_sources", local_sources);
    // The source rank of a k point interpolates its velocity. Prefer the rank
    // that owns the first pair of that k point, so the work is spread over
    // the ranks like the pairs; otherwise take the lowest rank that holds the
    // wavefunction. A preferred rank votes with (rank - mpi_size) < 0, which
    // wins the MPI_MIN reduction.
    for (int ik = 0; ik < fine_nk; ++ik)
        if (dataset->mf_band.find_wfc(0, 0, ik) != nullptr)
        {
            const int velocity_preferred_rank =
                pair_owner(ik * pair_dimension, dimension, mpi_size);
            local_sources[ik] = rank == velocity_preferred_rank ? rank - mpi_size : rank;
        }
    std::vector<int> sources(static_cast<std::size_t>(fine_nk), mpi_size);
    auto sources_memory = libbse::watch_memory("spectrum.sources", sources);
    MPI_Allreduce(local_sources.data(), sources.data(), fine_nk, MPI_INT,
                  MPI_MIN, dataset->comm_h.comm);
    for (int ik = 0; ik < fine_nk; ++ik)
    {
        if (sources[ik] == mpi_size)
            throw std::runtime_error(
                "fine-grid KS wavefunction is absent on every MPI rank");
        if (sources[ik] < 0) sources[ik] += mpi_size;
    }

    // Atom of every orbital, and exp(i 2 pi k.R) of every (cell, atom pair):
    // the phase depends on the orbitals only through their atoms.
    const int velocity_atom_count = static_cast<int>(dataset->atoms.size());
    std::vector<int> velocity_orbital_atoms(static_cast<std::size_t>(nao));
    for (int orbital = 0; orbital < nao; ++orbital)
        velocity_orbital_atoms[orbital] = dataset->basis_wfc.get_i_atom(orbital);
    std::vector<Complex> velocity_cell_phases(
        dataset->pbc.Rlist.size() * velocity_atom_count * velocity_atom_count);
    auto velocity_cell_phases_memory =
        libbse::watch_memory("spectrum.velocity_cell_phases", velocity_cell_phases);

    std::vector<int> send_pair_counts(static_cast<std::size_t>(mpi_size), 0);
    auto send_pair_counts_memory = libbse::watch_memory("spectrum.send_pair_counts", send_pair_counts);
    for (int ik = 0; ik < fine_nk; ++ik)
        if (sources[ik] == rank)
            for (int pair_in_k = 0; pair_in_k < pair_dimension; ++pair_in_k)
            {
                const int pair = ik * pair_dimension + pair_in_k;
                ++send_pair_counts[pair_owner(pair, dimension, mpi_size)];
            }
    std::vector<int> receive_pair_counts(static_cast<std::size_t>(mpi_size), 0);
    auto receive_pair_counts_memory = libbse::watch_memory("spectrum.receive_pair_counts", receive_pair_counts);
    MPI_Alltoall(send_pair_counts.data(), 1, MPI_INT,
                 receive_pair_counts.data(), 1, MPI_INT,
                 dataset->comm_h.comm);

    std::vector<int> send_pair_offsets(static_cast<std::size_t>(mpi_size), 0);
    auto send_pair_offsets_memory = libbse::watch_memory("spectrum.send_pair_offsets", send_pair_offsets);
    std::vector<int> receive_pair_offsets(static_cast<std::size_t>(mpi_size), 0);
    auto receive_pair_offsets_memory = libbse::watch_memory("spectrum.receive_pair_offsets", receive_pair_offsets);
    for (int process = 1; process < mpi_size; ++process)
    {
        send_pair_offsets[process] = send_pair_offsets[process - 1]
                                     + send_pair_counts[process - 1];
        receive_pair_offsets[process] = receive_pair_offsets[process - 1]
                                        + receive_pair_counts[process - 1];
    }
    const int total_send = std::accumulate(
        send_pair_counts.begin(), send_pair_counts.end(), 0);
    const int total_receive = std::accumulate(
        receive_pair_counts.begin(), receive_pair_counts.end(), 0);
    if (total_receive != partition.count)
        throw std::runtime_error(
            "incomplete distributed velocity_mo ownership");
    if (total_send > std::numeric_limits<int>::max() / 3
        || total_receive > std::numeric_limits<int>::max() / 3)
        throw std::overflow_error(
            "distributed velocity_mo exchange exceeds the MPI count limit");

    std::vector<int> send_pairs(static_cast<std::size_t>(total_send));
    auto send_pairs_memory = libbse::watch_memory("spectrum.send_pairs", send_pairs);
    std::vector<Complex> send_values(static_cast<std::size_t>(3) * total_send);
    auto send_values_memory = libbse::watch_memory("spectrum.send_values", send_values);
    std::vector<int> send_cursor = send_pair_offsets;
    auto send_cursor_memory = libbse::watch_memory("spectrum.send_cursor", send_cursor);
    for (int ik = 0; ik < fine_nk; ++ik)
    {
        if (sources[ik] != rank) continue;
        const auto *wavefunctions = dataset->mf_band.find_wfc(0, 0, ik);
        if (wavefunctions->nr != dataset->mf_band.get_n_states()
            || wavefunctions->nc != nao)
            throw std::runtime_error("fine-grid KS wavefunction is incomplete");

        std::vector<int> pair_slots(static_cast<std::size_t>(pair_dimension));
        auto pair_slots_memory = libbse::watch_memory("spectrum.pair_slots", pair_slots);
        for (int pair_in_k = 0; pair_in_k < pair_dimension; ++pair_in_k)
        {
            const int pair = ik * pair_dimension + pair_in_k;
            const int destination = pair_owner(pair, dimension, mpi_size);
            const int slot = send_cursor[destination]++;
            send_pairs[slot] = pair;
            pair_slots[pair_in_k] = slot;
        }
        // exp(i 2 pi k.R) with R the nearest cell of (canonical cell, atom pair).
        for (std::size_t ir = 0; ir < dataset->pbc.Rlist.size(); ++ir)
            for (int iat = 0; iat < velocity_atom_count; ++iat)
                for (int jat = 0; jat < velocity_atom_count; ++jat)
                {
                    const auto &cell = nearest_cells[ir][iat][jat];
                    const librpa_int::Vector3_Order<int> r(cell[0], cell[1], cell[2]);
                    velocity_cell_phases[(ir * velocity_atom_count + iat) * velocity_atom_count
                                         + jat] =
                        phase(dataset->kfrac_band_list[ik], r, 1.0);
                }
        for (int direction = 0; direction < 3; ++direction)
        {
            librpa_int::ComplexMatrix velocity_ao(nao, nao);
            // v_AO(k)[row][column] = sum_R exp(i 2 pi k.R) v_AO(R)[row][column]
            for (std::size_t ir = 0; ir < dataset->pbc.Rlist.size(); ++ir)
                for (int row = 0; row < nao; ++row)
                {
                    const Complex *velocity_row_phases =
                        velocity_cell_phases.data()
                        + (ir * velocity_atom_count + velocity_orbital_atoms[row])
                              * velocity_atom_count;
                    for (int column = 0; column < nao; ++column)
                        velocity_ao(row, column)
                            += velocity_row_phases[velocity_orbital_atoms[column]]
                               * velocity_ao_r[ir][direction](row, column);
                }
            const auto velocity_mo = LibRPA_API::conjugate(*wavefunctions) * velocity_ao
                                     * LibRPA_API::transpose(*wavefunctions);
            for (int i = 0; i < options.nocc; ++i)
                for (int a = 0; a < options.nvirt; ++a)
                {
                    const int pair_in_k = i * options.nvirt + a;
                    const int slot = pair_slots[pair_in_k];
                    send_values[static_cast<std::size_t>(3) * slot + direction]
                        = velocity_mo(qp.ncore + i,
                                      qp.ncore + options.nocc + a);
                }
        }
    }
    for (int process = 0; process < mpi_size; ++process)
        if (send_cursor[process]
            != send_pair_offsets[process] + send_pair_counts[process])
            throw std::runtime_error(
                "inconsistent distributed velocity_mo packing");

    std::vector<int> receive_pairs(static_cast<std::size_t>(total_receive));
    auto receive_pairs_memory = libbse::watch_memory("spectrum.receive_pairs", receive_pairs);
    std::vector<Complex> receive_values(
        static_cast<std::size_t>(3) * total_receive);
    auto receive_values_memory = libbse::watch_memory("spectrum.receive_values", receive_values);
    MPI_Alltoallv(send_pairs.data(), send_pair_counts.data(),
                  send_pair_offsets.data(), MPI_INT,
                  receive_pairs.data(), receive_pair_counts.data(),
                  receive_pair_offsets.data(), MPI_INT,
                  dataset->comm_h.comm);
    std::vector<int> send_value_counts(static_cast<std::size_t>(mpi_size));
    auto send_value_counts_memory = libbse::watch_memory("spectrum.send_value_counts", send_value_counts);
    std::vector<int> receive_value_counts(static_cast<std::size_t>(mpi_size));
    auto receive_value_counts_memory = libbse::watch_memory("spectrum.receive_value_counts", receive_value_counts);
    std::vector<int> send_value_offsets(static_cast<std::size_t>(mpi_size));
    auto send_value_offsets_memory = libbse::watch_memory("spectrum.send_value_offsets", send_value_offsets);
    std::vector<int> receive_value_offsets(static_cast<std::size_t>(mpi_size));
    auto receive_value_offsets_memory = libbse::watch_memory("spectrum.receive_value_offsets", receive_value_offsets);
    for (int process = 0; process < mpi_size; ++process)
    {
        send_value_counts[process] = 3 * send_pair_counts[process];
        receive_value_counts[process] = 3 * receive_pair_counts[process];
        send_value_offsets[process] = 3 * send_pair_offsets[process];
        receive_value_offsets[process] = 3 * receive_pair_offsets[process];
    }
    MPI_Alltoallv(send_values.data(), send_value_counts.data(),
                  send_value_offsets.data(), MPI_C_DOUBLE_COMPLEX,
                  receive_values.data(), receive_value_counts.data(),
                  receive_value_offsets.data(), MPI_C_DOUBLE_COMPLEX,
                  dataset->comm_h.comm);

    std::vector<unsigned char> assigned(
        static_cast<std::size_t>(partition.count), 0);
    auto assigned_memory = libbse::watch_memory("spectrum.assigned", assigned);
    for (int received = 0; received < total_receive; ++received)
    {
        const int local_pair = receive_pairs[received] - partition.first;
        if (local_pair < 0 || local_pair >= partition.count
            || assigned[local_pair] != 0)
            throw std::runtime_error(
                "invalid distributed velocity_mo pair ownership");
        assigned[local_pair] = 1;
        for (int direction = 0; direction < 3; ++direction)
            fine_velocity.values[velocity_index(
                direction, local_pair, partition.count)]
                = receive_values[static_cast<std::size_t>(3) * received
                                 + direction];
    }
    return fine_velocity;
}

template<class Visit>
void write_velocity_gauge_outputs_impl(
    const InputParameters &options, const librpa_int::Dataset &dataset,
    const FineVelocityMo &velocity, const std::vector<double> &energies_ry,
    int supplied_states, bool has_y, const std::string &spin_type,
    const std::string &solution_type, const Visit &visit)
{
    int rank = 0, mpi_size = 1;
    MPI_Comm_rank(dataset.comm_h.comm, &rank);
    MPI_Comm_size(dataset.comm_h.comm, &mpi_size);
    int nstates = rank == 0 ? static_cast<int>(energies_ry.size()) : 0;
    MPI_Bcast(&nstates, 1, MPI_INT, 0, dataset.comm_h.comm);
    if (supplied_states != nstates || nstates > std::numeric_limits<int>::max()/3)
        throw std::invalid_argument("invalid optical state count");
    const int pair_dimension = options.nocc * options.nvirt;
    const int dimension = velocity.nk * pair_dimension;
    std::vector<double> all_energies = energies_ry;
    auto all_energies_memory = libbse::watch_memory("spectrum.all_energies", all_energies);
    broadcast_vector(all_energies, MPI_DOUBLE, nstates, dataset.comm_h.comm);

    std::vector<std::array<Complex,3>> local_dipoles(nstates), local_momenta(nstates);
    auto local_dipoles_memory = libbse::watch_memory("spectrum.local_dipoles", local_dipoles);
    auto local_momenta_memory = libbse::watch_memory("spectrum.local_momenta", local_momenta);
    std::vector<std::array<Complex,3>> dipoles(nstates), momenta(nstates);
    auto dipoles_memory = libbse::watch_memory("spectrum.dipoles", dipoles);
    auto momenta_memory = libbse::watch_memory("spectrum.momenta", momenta);
    std::vector<double> local_weight1(static_cast<std::size_t>(velocity.nk), 0.0);
    auto local_weight1_memory = libbse::watch_memory("spectrum.local_weight1", local_weight1);
    std::vector<double> local_weight2(static_cast<std::size_t>(velocity.nk), 0.0);
    auto local_weight2_memory = libbse::watch_memory("spectrum.local_weight2", local_weight2);
    std::vector<long long> local_contribution_indices;
    auto local_contribution_indices_memory = libbse::watch_memory("spectrum.local_contribution_indices", local_contribution_indices);
    std::vector<Complex> local_contribution_values;
    auto local_contribution_values_memory = libbse::watch_memory("spectrum.local_contribution_values", local_contribution_values);
    visit([&](int state, int pair, Complex x, Complex y)
        {
            const int local_index = pair - velocity.first_pair;
            const int ik = pair / pair_dimension;
            local_weight1[ik] += std::norm(x) + std::norm(y);
            if (std::abs(x) > 0.3)
            {
                local_contribution_indices.push_back(
                    static_cast<long long>(state) * dimension + pair);
                local_contribution_values.push_back(x);
            }
            const double gap = velocity.gaps_ha[local_index];
            if (std::abs(gap) <= PARAM.constants.zero_gap_tolerance)
                throw std::runtime_error("zero KS gap in velocity-gauge spectrum");
            for (int direction = 0; direction < 3; ++direction)
            {
                const Complex v = velocity.values[velocity_index(
                    direction, local_index, velocity.local_pairs)];
                local_dipoles[state][direction] +=
                    Complex(0.,std::sqrt(2.)) * (v*x - std::conj(v)*y) / gap;
                if (!has_y) local_momenta[state][direction] += v*x;
                local_weight2[ik] += 2.0 * std::norm(v * x / gap)
                                     + 2.0 * std::norm(std::conj(v) * y / gap);
            }
         });
    MPI_Reduce(local_dipoles.data(), dipoles.data(), 3*nstates,
               MPI_C_DOUBLE_COMPLEX, MPI_SUM, 0, dataset.comm_h.comm);
    if (!has_y)
        MPI_Reduce(local_momenta.data(), momenta.data(), 3*nstates,
                   MPI_C_DOUBLE_COMPLEX, MPI_SUM, 0, dataset.comm_h.comm);
    std::vector<double> weight1(static_cast<std::size_t>(velocity.nk), 0.0);
    auto weight1_memory = libbse::watch_memory("spectrum.weight1", weight1);
    std::vector<double> weight2(static_cast<std::size_t>(velocity.nk), 0.0);
    auto weight2_memory = libbse::watch_memory("spectrum.weight2", weight2);
    MPI_Reduce(local_weight1.data(), rank == 0 ? weight1.data() : nullptr,
               velocity.nk, MPI_DOUBLE, MPI_SUM, 0, dataset.comm_h.comm);
    MPI_Reduce(local_weight2.data(), rank == 0 ? weight2.data() : nullptr,
               velocity.nk, MPI_DOUBLE, MPI_SUM, 0, dataset.comm_h.comm);

    const int local_count_valid = local_contribution_indices.size()
                                           <= static_cast<std::size_t>(
                                               std::numeric_limits<int>::max())
                                       ? 1
                                       : 0;
    int all_counts_valid = 0;
    MPI_Allreduce(&local_count_valid, &all_counts_valid, 1, MPI_INT,
                  MPI_MIN, dataset.comm_h.comm);
    if (!all_counts_valid)
        throw std::overflow_error(
            "local transition analysis exceeds the MPI count limit");
    const int local_contribution_count =
        static_cast<int>(local_contribution_indices.size());
    std::vector<int> contribution_counts;
    auto contribution_counts_memory = libbse::watch_memory("spectrum.contribution_counts", contribution_counts);
    if (rank == 0) contribution_counts.resize(static_cast<std::size_t>(mpi_size));
    MPI_Gather(&local_contribution_count, 1, MPI_INT,
               rank == 0 ? contribution_counts.data() : nullptr,
               1, MPI_INT, 0, dataset.comm_h.comm);
    std::vector<int> contribution_offsets;
    auto contribution_offsets_memory = libbse::watch_memory("spectrum.contribution_offsets", contribution_offsets);
    std::vector<long long> contribution_indices;
    auto contribution_indices_memory = libbse::watch_memory("spectrum.contribution_indices", contribution_indices);
    std::vector<Complex> contribution_values;
    auto contribution_values_memory = libbse::watch_memory("spectrum.contribution_values", contribution_values);
    int total_count_valid = 1;
    if (rank == 0)
    {
        contribution_offsets.resize(static_cast<std::size_t>(mpi_size), 0);
        long long total = 0;
        for (int process = 0; process < mpi_size; ++process)
        {
            if (total > std::numeric_limits<int>::max())
                total_count_valid = 0;
            if (total_count_valid)
                contribution_offsets[process] = static_cast<int>(total);
            total += contribution_counts[process];
        }
        if (total > std::numeric_limits<int>::max())
            total_count_valid = 0;
        if (total_count_valid)
        {
            contribution_indices.resize(static_cast<std::size_t>(total));
            contribution_values.resize(static_cast<std::size_t>(total));
        }
    }
    MPI_Bcast(&total_count_valid, 1, MPI_INT, 0, dataset.comm_h.comm);
    if (!total_count_valid)
        throw std::overflow_error(
            "transition analysis exceeds the MPI count limit");
    MPI_Gatherv(local_contribution_indices.data(), local_contribution_count,
                MPI_LONG_LONG,
                rank == 0 ? contribution_indices.data() : nullptr,
                rank == 0 ? contribution_counts.data() : nullptr,
                rank == 0 ? contribution_offsets.data() : nullptr,
                MPI_LONG_LONG, 0, dataset.comm_h.comm);
    MPI_Gatherv(local_contribution_values.data(), local_contribution_count,
                MPI_C_DOUBLE_COMPLEX,
                rank == 0 ? contribution_values.data() : nullptr,
                rank == 0 ? contribution_counts.data() : nullptr,
                rank == 0 ? contribution_offsets.data() : nullptr,
                MPI_C_DOUBLE_COMPLEX, 0, dataset.comm_h.comm);
    if (rank != 0) return;

    // The electric-dipole operator is spin independent. From a singlet ground
    // state, every triplet excitation is therefore optically forbidden. Keep
    // the output files present for the uniform all-calculations contract, but
    // write the physically required zero strengths instead of the spatial
    // contraction that omits the spin factor.
    if (spin_type == "triplet")
    {
        for (auto &dipole : dipoles) dipole = {};
        std::fill(weight2.begin(), weight2.end(), 0.0);
    }

    std::vector<double> means(static_cast<std::size_t>(nstates));
    auto means_memory = libbse::watch_memory("spectrum.means", means);
    for (int state = 0; state < nstates; ++state)
        means[state] = mean_squared(dipoles[state]);
    const auto oscillator_strengths
        = calculate_oscillator_strengths(all_energies, dipoles, velocity.nk);
    const double oscillator_sum = std::accumulate(
        oscillator_strengths.begin(), oscillator_strengths.end(), 0.0,
        [](double sum, const OscillatorStrength &value)
        { return sum + value.isotropic; })
        / (4.0 * velocity.nk * options.nocc);
    const std::string label = spin_type + "_" + solution_type;
    std::cout << "Total oscillator strength (" << label << ") = "
              << std::setprecision(10) << oscillator_sum << '\n';

    const fs::path output_dir(options.output_dir);
    if (!has_y)
    {
        const auto file = output_dir / ("momentum_strength_" + label + ".dat");
        std::ofstream output(file);
        if (!output) throw std::runtime_error("cannot write " + file.string());
        output << "# TDA P_S = sum_(kvc) p_cv X_S; atomic units; no KS-gap denominator\n"
               << "# No spin or k-point weights; Nk = " << velocity.nk
               << "; optically forbidden triplet strengths are zero\n"
               << "# state energy_eV |P_x|^2 |P_y|^2 |P_z|^2\n"
               << std::scientific << std::setprecision(16);
        for (int state = 0; state < nstates; ++state)
        {
            output << state + 1 << ' ' << all_energies[state] * PARAM.constants.ry_to_ev;
            for (int axis = 0; axis < 3; ++axis)
                output << ' ' << (spin_type == "triplet" ? 0.0 : std::norm(momenta[state][axis]));
            output << '\n';
        }
        if (!output) throw std::runtime_error("cannot write " + file.string());
    }
    write_dipoles(output_dir / ("trans_dipole_" + label + ".dat"),
                  all_energies, dipoles, means);
    write_oscillator_strengths(
        output_dir / ("oscillator_strength_" + label + ".dat"),
        oscillator_strengths);
    write_spectrum(
        output_dir / ("spectrum_" + label + ".dat"),
        broaden_oscillator_spectrum(options, oscillator_strengths),
        options.spectrum_broadening_ev);

    std::ofstream analysis(output_dir / ("trans_analysis_" + label + ".dat"));
    std::ofstream kweight(output_dir / ("trans_kweight_" + label + ".dat"));
    if (!analysis || !kweight) throw std::runtime_error("cannot write transition analysis");
    analysis << "==================================================================== \n"
             << std::setw(40) << label << '\n'
             << "==================================================================== \n"
             << std::setw(8) << "State" << std::setw(30) << "Excitation Energy (Ry, eV)"
             << std::setw(90) << "Transition dipole x, y, z (a.u.)"
             << std::setw(30) << "Oscillator strength(a.u.)" << '\n'
             << "------------------------------------------------------------------------------------ \n";
    for (int state = 0; state < nstates; ++state)
        analysis << std::setw(8) << state << std::setw(15) << std::setprecision(6)
                 << all_energies[state] << std::setw(15)
                 << all_energies[state] * PARAM.constants.ry_to_ev
                 << std::setprecision(4) << std::setw(30) << dipoles[state][0]
                 << std::setw(30) << dipoles[state][1] << std::setw(30) << dipoles[state][2]
                 << std::setprecision(6) << std::setw(30)
                 << oscillator_strengths[state].isotropic << '\n';
    analysis << "------------------------------------------------------------------------------------ \n"
             << std::setw(8) << "State" << std::setw(20) << "Occupied orbital"
             << std::setw(20) << "Virtual orbital" << std::setw(30) << "Excitation amplitude"
             << std::setw(30) << "Excitation rate" << std::setw(10) << "k-point" << '\n'
             << "------------------------------------------------------------------------------------ \n";
    std::vector<std::vector<std::pair<int, Complex>>> contributions_by_state(
        static_cast<std::size_t>(nstates));
    auto contributions_by_state_memory = libbse::watch_memory("spectrum.contributions_by_state", contributions_by_state);
    for (std::size_t index = 0; index < contribution_indices.size(); ++index)
    {
        const int state = static_cast<int>(contribution_indices[index]
                                           / dimension);
        const int pair = static_cast<int>(contribution_indices[index]
                                          % dimension);
        if (state < 0 || state >= nstates || pair < 0 || pair >= dimension)
            throw std::runtime_error(
                "invalid distributed transition-analysis index");
        contributions_by_state[state].emplace_back(
            pair, contribution_values[index]);
    }
    for (int state = 0; state < nstates; ++state)
    {
        auto &contributions = contributions_by_state[state];
        std::sort(contributions.begin(), contributions.end(),
                  [](const auto &left, const auto &right)
                  { return std::abs(left.second) > std::abs(right.second); });
        for (auto iterator = contributions.begin(); iterator != contributions.end(); ++iterator)
        {
            const int ik = iterator->first / pair_dimension;
            const int local_pair = iterator->first % pair_dimension;
            const int i = local_pair / options.nvirt;
            const int a = local_pair % options.nvirt;
            analysis << std::setw(8)
                     << (iterator == contributions.begin() ? std::to_string(state) : " ")
                     << std::setw(20) << i + 1 << std::setw(20) << options.nocc + a + 1
                     << std::setw(30) << iterator->second
                     << std::setw(30) << std::norm(iterator->second)
                     << std::setw(10) << ik + 1 << '\n';
        }
    }

    kweight << "# Sum of exciton contribution of k-point.\n"
            << "# weight1(k) = sum_{state,spin,occ,virt} |X(state,spin,k,occ,virt)|^2+|Y(state,spin,k,occ,virt)|^2.\n"
            << "# weight2(k) = sum_{state,spin,direction,occ,virt} |td * X|^2 + |td *Y|^2, where td index as (spin,dir,k,occ,virt).\n"
            << "# \n"
            << "k-point" << std::setw(10) << "kx" << std::setw(12) << "ky"
            << std::setw(12) << "kz" << std::setw(12) << "weight1"
            << std::setw(12) << "weight2" << '\n'
            << std::fixed << std::setprecision(5);
    for (int ik = 0; ik < velocity.nk; ++ik)
    {
        const auto &k = dataset.kfrac_band_list[ik];
        kweight << std::setw(5) << ik + 1 << std::setw(12) << k.x
                << std::setw(12) << k.y << std::setw(12) << k.z
                << std::setw(12) << weight1[ik] << std::setw(12) << weight2[ik] << '\n';
    }
}

void write_velocity_gauge_outputs(
    const InputParameters &options, const librpa_int::Dataset &dataset,
    const FineVelocityMo &velocity, const std::vector<double> &energies,
    const DistributedAmplitudes &x, const DistributedAmplitudes *y,
    const std::string &spin, const std::string &kind)
{
    validate_distributed_velocity_inputs(dataset.comm_h.comm, options, velocity, x, y);
    const auto visit = [&](const auto &consume) {
        for (int state=0; state<x.nstates; ++state)
            for (int pair=0; pair<x.local_pairs; ++pair)
                consume(state, x.first_pair+pair, x(state,pair),
                        y ? (*y)(state,pair) : Complex{});
    };
    write_velocity_gauge_outputs_impl(options,dataset,velocity,energies,
                                     x.nstates,y!=nullptr,spin,kind,visit);
}

void write_tda_block_cyclic_outputs(
    const InputParameters &options, const librpa_int::Dataset &dataset,
    const FineVelocityMo &local_velocity, const std::vector<double> &energies,
    const std::vector<Complex> &vectors, const librpa_int::ArrayDesc &desc,
    const std::string &spin)
{
    const int dimension = desc.m();
    const int nstates = static_cast<int>(energies.size());
    int rank=0,size=1;
    MPI_Comm_rank(desc.comm(), &rank); MPI_Comm_size(desc.comm(), &size);
    const auto part=pair_partition(dimension,size,rank);
    int valid = dimension==local_velocity.nk*options.nocc*options.nvirt
        && desc.n()>=nstates && nstates>0
        && local_velocity.first_pair==part.first && local_velocity.local_pairs==part.count
        && vectors.size()==static_cast<std::size_t>(desc.lld())*desc.n_loc();
    int all_valid=0; MPI_Allreduce(&valid,&all_valid,1,MPI_INT,MPI_MIN,desc.comm());
    if (!all_valid) throw std::invalid_argument("invalid block-cyclic optical input");
    validate_velocity_mo(options,local_velocity);
    // Replicate only 3 velocity vectors and the gap vector: O(D), not O(D^2).
    FineVelocityMo velocity = replicate_fine_velocity_mo(local_velocity, dimension, desc.comm());
    auto velocity_memory = watch_memory("spectrum.velocity", velocity);
    const auto visit = [&](const auto &consume) {
        for(int col=0;col<desc.n_loc();++col) {
            const int state=desc.indx_l2g_c(col);
            if(state>=nstates) continue;
            for(int row=0;row<desc.m_loc();++row)
                consume(state,desc.indx_l2g_r(row),
                        vectors[static_cast<std::size_t>(col)*desc.lld()+row],Complex{});
        }
    };
    write_velocity_gauge_outputs_impl(options,dataset,velocity,energies,
                                     nstates,false,spin,"tda",visit);
}

void write_tda_lanczos_outputs(
    const InputParameters &options, const librpa_int::Dataset &dataset,
    const FineVelocityMo &local_velocity, const std::vector<Complex> &matrix,
    const librpa_int::ArrayDesc &descriptor, const std::string &spin_type)
{
    const MPI_Comm comm = dataset.comm_h.comm;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int dimension = descriptor.m();
    if (dimension != local_velocity.nk * options.nocc * options.nvirt)
        throw std::invalid_argument("invalid optical input for the Lanczos spectrum");
    validate_velocity_mo(options, local_velocity);
    FineVelocityMo velocity = replicate_fine_velocity_mo(local_velocity, dimension, comm);
    auto velocity_memory = watch_memory("spectrum.velocity", velocity);

    // With the eigenstates A X_S = W_S X_S of the TDA matrix:
    //   dipole    d_S = i sqrt(2) sum_p v_p X_S(p) / gap_p = i <u|X_S> , u_p = sqrt(2) conj(v_p) / gap_p
    //   momentum  P_S = sum_p v_p X_S(p) = <w|X_S> ,                      w_p = conj(v_p)
    //   sum_S |d_S|^2 delta(E - W_S) = <u| delta(E - A) |u> , and the same for P and w.
    // Start vectors 0, 1, 2 are u for x, y, z; 3, 4, 5 are w for x, y, z.
    const int start_vector_count = 6;
    std::vector<Complex> lanczos_start_vectors(static_cast<std::size_t>(start_vector_count)
                                               * dimension);
    auto lanczos_start_vectors_memory =
        watch_memory("spectrum.lanczos_start_vectors", lanczos_start_vectors);
    for (int direction = 0; direction < 3; ++direction)
    {
        for (int pair = 0; pair < dimension; ++pair)
        {
            const Complex conjugate_velocity =
                std::conj(velocity.values[velocity_index(direction, pair, dimension)]);
            lanczos_start_vectors[velocity_index(direction, pair, dimension)] =
                std::sqrt(2.0) * conjugate_velocity / velocity.gaps_ha[pair];
            lanczos_start_vectors[velocity_index(direction + 3, pair, dimension)] =
                conjugate_velocity;
        }
    }

    const LanczosSolution lanczos_solution = solve_lanczos_poles(
        matrix, descriptor, lanczos_start_vectors, start_vector_count,
        options.spectrum_broadening_ev / PARAM.constants.ry_to_ev, options.bse_lanczos_tolerance,
        options.bse_lanczos_max_steps);
    if (rank != 0) return;

    std::cout << "Lanczos spectrum: " << lanczos_solution.lanczos_steps
              << " steps, relative change of the broadened spectrum "
              << std::setprecision(3) << lanczos_solution.lanczos_spectrum_change
              << " (tolerance " << options.bse_lanczos_tolerance << ")\n"
              << "  matrix products " << lanczos_solution.lanczos_product_seconds
              << " s, MPI sums " << lanczos_solution.lanczos_reduction_seconds << " s\n";
    if (!lanczos_solution.lanczos_converged)
        std::cout << "WARNING: the Lanczos spectrum did not converge; raise "
                     "bse_lanczos_max_steps or spectrum_broadening_ev\n";

    // One entry per dipole pole and direction, in ascending energy:
    //   f = 2 W |d|^2 , the convention of calculate_oscillator_strengths.
    std::vector<OscillatorStrength> lanczos_strengths;
    auto lanczos_strengths_memory =
        watch_memory("spectrum.lanczos_strengths", lanczos_strengths);
    double oscillator_sum = 0.0;
    for (int direction = 0; direction < 3; ++direction)
    {
        const LanczosPoles &dipole_poles = lanczos_solution.lanczos_poles[direction];
        for (std::size_t pole = 0; pole < dipole_poles.energies_ry.size(); ++pole)
        {
            OscillatorStrength pole_strength;
            pole_strength.energy_ev = dipole_poles.energies_ry[pole] * PARAM.constants.ry_to_ev;
            pole_strength.directional[direction] =
                2.0 * dipole_poles.energies_ry[pole] * dipole_poles.weights[pole];
            pole_strength.isotropic = pole_strength.directional[direction] / 3.0;
            oscillator_sum += pole_strength.isotropic;
            lanczos_strengths.push_back(pole_strength);
        }
    }
    std::stable_sort(lanczos_strengths.begin(), lanczos_strengths.end(),
                     oscillator_energy_is_lower);
    const std::string label = spin_type + "_tda";
    std::cout << "Total oscillator strength (" << label << ") = " << std::setprecision(10)
              << oscillator_sum / (4.0 * velocity.nk * options.nocc) << '\n';
    if (!lanczos_strengths.empty())
        std::cout << "Lowest Lanczos pole of the dipole vectors (" << label
                  << ", eV): " << lanczos_strengths.front().energy_ev << '\n';

    const fs::path output_dir(options.output_dir);
    const std::string pole_comment =
        "# bse_solver lanczos: the rows are Lanczos poles (one direction each), not eigenstates\n";
    write_oscillator_strengths(output_dir / ("oscillator_strength_" + label + ".dat"),
                               lanczos_strengths, pole_comment);
    write_spectrum(output_dir / ("spectrum_" + label + ".dat"),
                   broaden_oscillator_spectrum(options, lanczos_strengths),
                   options.spectrum_broadening_ev);

    const fs::path momentum_file = output_dir / ("momentum_strength_" + label + ".dat");
    std::ofstream momentum_output(momentum_file);
    if (!momentum_output) throw std::runtime_error("cannot write " + momentum_file.string());
    momentum_output << "# TDA P = sum_(kvc) p_cv X; atomic units; no KS-gap denominator\n"
                    << "# No spin or k-point weights; Nk = " << velocity.nk << '\n'
                    << pole_comment
                    << "# state energy_eV |P_x|^2 |P_y|^2 |P_z|^2\n"
                    << std::scientific << std::setprecision(16);
    int momentum_row = 0;
    for (int direction = 0; direction < 3; ++direction)
    {
        const LanczosPoles &momentum_poles = lanczos_solution.lanczos_poles[direction + 3];
        for (std::size_t pole = 0; pole < momentum_poles.energies_ry.size(); ++pole)
        {
            ++momentum_row;
            momentum_output << momentum_row << ' '
                            << momentum_poles.energies_ry[pole] * PARAM.constants.ry_to_ev;
            for (int axis = 0; axis < 3; ++axis)
                momentum_output << ' ' << (axis == direction ? momentum_poles.weights[pole] : 0.0);
            momentum_output << '\n';
        }
    }
    if (!momentum_output) throw std::runtime_error("cannot write " + momentum_file.string());
}

} // namespace libbse
