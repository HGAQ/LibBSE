#pragma once

#include <array>
#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace libbse
{

struct Constants
{
    static constexpr double pi = 3.141592653589793238462643383279502884;
    static constexpr double ry_to_ev = 13.605693122994;
    static constexpr double ha_to_ry = 2.0;
    static constexpr double cs_threshold = 1.0e-12;
    static constexpr double coulomb_threshold = 1.0e-12;
    static constexpr double kpoint_tolerance = 1.0e-10;
    static constexpr double band_file_kpoint_tolerance = 1.0e-6;
    static constexpr double energy_qp_kpoint_tolerance = 5.1e-5;
    static constexpr double occupation_tolerance = 0.1;
    static constexpr double matrix_symmetry_threshold = 1.0e-6;
    static constexpr double output_zero_tolerance = 1.0e-10;
    static constexpr double zero_gap_tolerance = 1.0e-14;
    static constexpr const char *input_filename = "libbse.in";
};

struct InputParameters
{
    // Names exposed in libbse.in
    std::string input_dir;
    std::string output_dir = "libbse.d";
    std::string input_format = "auto";
    std::string qp_data;
    std::string qp_format = "auto";
    std::string screened_dir;
    // librpa_wc: Wc(R); fhi_aims_w: full W(q,iw).
    // chi0 paths use full V inside epsilon and cut V outside, as in LibRPA GW.
    std::string screened_format = "librpa_wc";
    std::string chi0_coulomb_metric = "full";
    // Eigensolver for the Coulomb square root in chi0 screening:
    // elpa (two-stage, OpenMP) or scalapack (LibRPA pzheev/pdsyev, former path).
    std::string chi0_coulomb_eigensolver = "elpa";
    bool chi0_headwing = true;
    // screened_format none: no screening files; chi0 is built inside LibBSE from the SCF-grid
    // KS states and RI coefficients. Both coarse grids must divide the SCF k grid;
    // 0 0 0 selects the SCF grid for chi0 and the chi0 grid for W. When they differ,
    // chi0 is interpolated (multilinear in q, atom-centred phases) to the W grid
    // before screening.
    std::array<int, 3> chi0_coarse_grid{0, 0, 0};
    std::array<int, 3> w_coarse_grid{0, 0, 0};
    // Imaginary frequency of the built chi0 in Hartree; 0 is the static BSE screening.
    double chi0_frequency_ha = 0.0;
    // Number of lowest KS states summed in chi0; -1 uses every state in the files.
    int chi0_nstates = -1;
    bool bse_w_boundary_average = false; // symmetric even-grid endpoint images for W and finite-Q V
    bool bse_2d_lr_correction = false;
    std::string bse_2d_lr_mode = "full"; // full | gamma_only
    // Required when 2D LR correction is on: the 2D polarizability alpha
    // (Bohr) is either isotropic or the positive-definite in-plane tensor.
    double bse_2d_alpha_bohr = 0.0;
    double bse_2d_alpha_xx_bohr = 0.0;
    double bse_2d_alpha_yy_bohr = 0.0;
    double bse_2d_alpha_xy_bohr = 0.0;
    // Positive head scale; 0 reads strict_2d_sheet_to_raw_scale from
    // input_dir/librpa_2d_coulomb_head.txt.
    double bse_2d_head_scale = 0.0;
    // Explicitly request the untruncated 2D Ewald Coulomb (coulomb_mat*) to
    // build W = V_full + Wc. Only valid for librpa_wc inputs whose Wc was
    // generated with the full-Coulomb metric (use_fullcoul_wc = t).
    bool bse_2d_full_v_for_w = false;
    // 3D long-range separation of the screened interaction: subtract the
    // monopole W_LR = (A_LR/q^2) exp(-alpha q^2) on the coarse mesh and add
    // it back on the fine mesh (see src/bse/lr_3d.h). bse_3d_eps_inf > 0
    // overrides the head dielectric constant derived from the data.
    bool bse_3d_lr_correction = false;
    double bse_3d_eps_inf = 0.0;
    bool out_screening_matrices = false;
    // Positive plasma energy enables a one-shot effective kernel. Eb is computed
    // from the lowest STATIC excitation and the minimum direct QP transition.
    // Other states are eigenstates of this same target-exciton kernel.
    double bse_plasma_energy_ev = 0.0;
    // Storage/scheduling controls only: do not change the transition space.
    bool bse_memory_optimized = true;
    int bse_ri_batch_blocks = 64; // maximum returned k-pair blocks/rank; 0 = legacy
    // Screened kernel in a smaller auxiliary basis made for the BSE bands.
    // The value is the allowed relative error of the RI coefficients of the
    // band pairs (for example 1e-5). 0 = off: the full auxiliary basis.
    double bse_ri_compression = 0.0;
    // Build each screened-A k-pair block once and fill its partner by
    // A(k2,k1) = A(k1,k2)^H. On by default; it needs the batched path with
    // bse_ri_batch_blocks >= 2. If the key is not given and that path is off,
    // the parser turns it off (an explicit true is an error there).
    bool bse_screened_a_hermitian = true;
    int bse_nstates = -1;
    int nocc = 4;
    int nvirt = 4;
    // elpa: all eigenstates. lanczos: only the TDA optical spectrum, from matrix-vector
    // products (no eigenstates). spectrum: optics from the files of an earlier run.
    std::string bse_solver = "elpa";
    // Lanczos: stop when the broadened spectrum changes by less than this fraction of
    // its maximum between two checks, or after the maximum number of steps.
    double bse_lanczos_tolerance = 1.0e-6;
    int bse_lanczos_max_steps = 5000;
    std::vector<std::string> bse_spin_types{"singlet", "triplet"};
    std::string bse_tda = "both";
    // Total exciton momentum in fractional reciprocal coordinates.
    std::array<double, 3> bse_q{};
    bool finite_q() const noexcept;
    int bse_use_fine_kgrid = 1;
    // Write the assembled BSE matrices A (and B for the full BSE) of every
    // spin channel: one text file per MPI rank with its local block-cyclic
    // elements, global pair indices and values in Ry.
    bool out_bse_ab = false;
    // Disable only text eigenvector output; all states are still solved and
    // contracted for spectra. Existing spectrum-only restarts need these files.
    bool out_bse_eigenvectors = true;
    // k list of the velocity/momentum matrix used for optics: "coarse" = the SCF k
    // list of input_dir (interpolated to the fine BSE grid when they differ),
    // "fine" = the BSE fine k list in band_kpath_info order (used directly).
    std::string velocity_kgrid = "coarse";
    // Fine-grid velocity file for velocity_kgrid fine; default <input_dir>/velocity_matrix.
    // Must be given when the chi0 head/wing needs the SCF-grid file in input_dir.
    std::string velocity_file;
    std::string wavefunction_gauge = "auto";
    double spectrum_broadening_ev = 0.10;
    double spectrum_energy_step_ev = 0.01;
    double spectrum_energy_min_ev = 0.0;
    // A negative maximum selects max(excitation energy) + 5*broadening.
    double spectrum_energy_max_ev = -1.0;

    bool solve_tda() const noexcept;
    bool solve_full() const noexcept;
    bool spectrum_only() const noexcept;
    bool has_spin_type(const std::string &spin_type) const noexcept;
    bool requires_hartree() const noexcept;
    bool requires_screened() const noexcept;
    bool ipa_only() const noexcept;
    bool requires_chi0_headwing() const noexcept;
    bool builds_chi0() const noexcept;
    bool screens_with_chi0() const noexcept;
};

struct InteractionCoefficients
{
    double hartree = 0.0;
    double screened = 0.0;
};

InteractionCoefficients interaction_coefficients(const std::string &spin_type);

class Parameter
{
  public:
    InputParameters inp; // store all input parameters read from libbse.in
    const Constants constants{};

    void read(const std::filesystem::path &filename = Constants::input_filename);// then prase 
    void parse(const std::string &contents,
               const std::filesystem::path &base_directory = ".");
    void print(std::ostream &output) const;

  private:
    void validate_and_resolve(const std::filesystem::path &base_directory); // add rule that check the input parameters and resolve the relative path to absolute path
};

extern Parameter PARAM;

} // namespace libbse
