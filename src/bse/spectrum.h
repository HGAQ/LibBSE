#pragma once

#include "bse_types.h"

#include <mpi.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace librpa_int
{
class Dataset;
class ArrayDesc;
}

namespace libbse
{

struct FineVelocityMo
{
    int nk = 0;
    int nbands = 0;
    int first_pair = 0;
    int local_pairs = 0;
    // Direction-major velocity elements for the locally owned (k,i,a) pairs.
    // Only <i|v|a>, which enters the velocity-gauge spectrum, is retained.
    std::vector<Complex> values;
    std::vector<double> gaps_ha;
};

struct OscillatorStrength
{
    double energy_ev = 0.0;
    // Cartesian ABACUS-Ry oscillator strengths and orientational average.
    std::array<double, 3> directional{};
    double isotropic = 0.0;
};

struct SpectrumPoint
{
    double energy_ev = 0.0;
    // Lorentz-broadened oscillator-strength density in eV^-1.
    std::array<double, 3> directional{};
    double isotropic = 0.0;
};

std::vector<OscillatorStrength> calculate_oscillator_strengths(
    const std::vector<double> &energies_ry,
    const std::vector<std::array<Complex, 3>> &dipoles,
    int kpoint_count);

std::vector<SpectrumPoint> broaden_oscillator_spectrum(
    const InputParameters &options,
    const std::vector<OscillatorStrength> &strengths);

// Return the velocity matrix elements needed by the locally owned BSE pairs.
// When the SCF and BSE grids coincide this selects the supplied velocity_mo
// directly; otherwise it interpolates the operator through its localized
// AO/R form and sends each pair only to its excitation-amplitude owner.
FineVelocityMo prepare_fine_velocity_mo(
    const InputParameters &options, const QuasiparticleBands &qp,
    const std::shared_ptr<librpa_int::Dataset> &dataset,
    const std::vector<Complex> &band_gauge_phases);

std::array<Complex, 3> velocity_gauge_transition_dipole(
    int state, const InputParameters &options, const FineVelocityMo &velocity_mo,
    const std::vector<Complex> &amplitudes_x,
    const std::vector<Complex> *amplitudes_y);

// Contract each rank's local electron-hole-pair block and reduce the
// transition dipoles to rank 0. Excitation amplitudes remain distributed.
std::vector<std::array<Complex, 3>> velocity_gauge_transition_dipoles_mpi(
    MPI_Comm comm, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const DistributedAmplitudes &amplitudes_x,
    const DistributedAmplitudes *amplitudes_y);

// TDA P_S = sum_(kvc) p_cv(k) X_S(kvc), in atomic units. Reduce complex
// amplitudes before taking squared magnitudes; no KS-gap, spin or k weights.
// Results are returned on rank 0, like velocity_gauge_transition_dipoles_mpi.
std::vector<std::array<Complex, 3>> tda_transition_momenta_mpi(
    MPI_Comm comm, const InputParameters &options,
    const FineVelocityMo &velocity_mo,
    const DistributedAmplitudes &amplitudes);

// Contract directly on ELPA's block-cyclic eigenvectors; no full amplitude copy.
void write_tda_block_cyclic_outputs(
    const InputParameters &options, const librpa_int::Dataset &dataset,
    const FineVelocityMo &velocity, const std::vector<double> &energies,
    const std::vector<Complex> &vectors, const librpa_int::ArrayDesc &descriptor,
    const std::string &spin_type);

// TDA optics without eigenstates: Lanczos recursions of the BSE matrix from the
// dipole and the momentum vectors. Writes spectrum_, oscillator_strength_ and
// momentum_strength_ files in the formats of the diagonalization; their rows are
// Lanczos poles, one per pole and direction.
void write_tda_lanczos_outputs(
    const InputParameters &options, const librpa_int::Dataset &dataset,
    const FineVelocityMo &velocity, const std::vector<Complex> &matrix,
    const librpa_int::ArrayDesc &descriptor, const std::string &spin_type);

void write_velocity_gauge_outputs(
    const InputParameters &options,
    const librpa_int::Dataset &dataset,
    const FineVelocityMo &velocity_mo,
    const std::vector<double> &energies_ry,
    const DistributedAmplitudes &amplitudes_x,
    const DistributedAmplitudes *amplitudes_y,
    const std::string &spin_type,
    const std::string &solution_type);

} // namespace libbse
