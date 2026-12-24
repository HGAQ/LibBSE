#include "parameter/parameter.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{

void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

void test_whitespace_separated_parameters()
{
    libbse::Parameter parameter;
    parameter.parse(R"(
INPUT_PARAMETERS
input_dir relative/OUT.librpa
output_dir results/test_bse
input_format fhi_aims
qp_data ../gw
qp_format energy_qp
screened_dir ../screening
bse_nstates 8
bse_screened_a_hermitian true
nocc 2
nvirt 3
bse_solver spectrum
bse_spin_types singlet triplet rpa ipa
bse_tda full
bse_use_fine_kgrid 1
out_bse_ab 0
out_bse_eigenvectors false
wavefunction_gauge native
spectrum_broadening_ev 0.15
spectrum_energy_step_ev 0.02
spectrum_energy_min_ev 0.5
spectrum_energy_max_ev 8.0
)", "/tmp/libbse-parameter-base");

    require(parameter.inp.bse_nstates == 8, "bse_nstates was not parsed");
    require(parameter.inp.bse_screened_a_hermitian, "screened Hermitian option was not parsed");
    require(!parameter.inp.out_bse_eigenvectors, "eigenvector output was not disabled");
    require(parameter.inp.spectrum_only(), "bse_solver was not parsed");
    require(parameter.inp.nocc == 2 && parameter.inp.nvirt == 3,
            "BSE band counts were not parsed");
    require(!parameter.inp.solve_tda() && parameter.inp.solve_full(),
            "bse_tda full was not interpreted correctly");
    require(parameter.inp.bse_spin_types
                == std::vector<std::string>({"singlet", "triplet", "rpa", "ipa"}),
            "bse_spin_types list was not parsed");
    require(parameter.inp.input_dir
                == "/tmp/libbse-parameter-base/relative/OUT.librpa",
            "relative input_dir was not resolved against libbse.in");
    require(parameter.inp.output_dir
                == "/tmp/libbse-parameter-base/results/test_bse",
            "relative output_dir was not resolved against libbse.in");
    require(parameter.inp.input_format == "fhi_aims"
                && parameter.inp.qp_format == "energy_qp",
            "FHI-aims format selectors were not parsed");
    require(parameter.inp.qp_data == "/tmp/gw"
                && parameter.inp.screened_dir == "/tmp/screening",
            "FHI-aims data paths were not resolved against libbse.in");
    require(parameter.inp.wavefunction_gauge == "native"
                && parameter.inp.spectrum_broadening_ev == 0.15
                && parameter.inp.spectrum_energy_step_ev == 0.02
                && parameter.inp.spectrum_energy_min_ev == 0.5
                && parameter.inp.spectrum_energy_max_ev == 8.0,
            "FHI-aims spectrum/gauge options were not parsed");
}

void test_librpa_style_assignments_and_last_value_wins()
{
    libbse::Parameter parameter;
    parameter.parse(R"(
input_dir = first
input_dir = second # the last assignment must win
bse_tda = tda
out_bse_ab = false
)", "/tmp");

    require(parameter.inp.input_dir == "/tmp/second",
            "key=value parsing or last-value semantics failed");
    require(parameter.inp.output_dir == "/tmp/libbse.d",
            "default output_dir was not resolved against libbse.in");
    require(parameter.inp.out_bse_eigenvectors, "legacy eigenvector-output default changed");
    require(parameter.inp.bse_memory_optimized, "memory-optimized default changed");
    require(parameter.inp.bse_ri_batch_blocks == 64, "RI batch default changed");
    require(parameter.inp.bse_screened_a_hermitian, "Hermitian screened-A default is not on");
    require(!parameter.inp.out_bse_ab, "out_bse_ab default is not off");
    require(parameter.inp.qp_data == "/tmp/second"
                && parameter.inp.screened_dir == "/tmp/librpa.d",
            "default QP or screened-interaction path is incorrect");
    require(parameter.inp.solve_tda() && !parameter.inp.solve_full(),
            "bse_tda tda was not interpreted correctly");
    require(parameter.inp.bse_spin_types
                == std::vector<std::string>({"singlet", "triplet"}),
            "bse_spin_types defaults were not applied");
}

// out_bse_ab is accepted for a matrix build; the Hermitian screened-A
// default switches itself off where its batched path is not available.
void test_out_bse_ab_and_hermitian_default()
{
    libbse::Parameter bse_ab_parameter;
    bse_ab_parameter.parse("input_dir data\nbse_tda both\nout_bse_ab true\n", "/tmp");
    require(bse_ab_parameter.inp.out_bse_ab, "out_bse_ab true was not parsed");

    libbse::Parameter hermitian_unbatched_parameter;
    hermitian_unbatched_parameter.parse("input_dir data\nbse_ri_batch_blocks 1\n", "/tmp");
    require(!hermitian_unbatched_parameter.inp.bse_screened_a_hermitian,
            "default Hermitian build was not switched off for bse_ri_batch_blocks 1");

    libbse::Parameter hermitian_legacy_parameter;
    hermitian_legacy_parameter.parse("input_dir data\nbse_memory_optimized false\n", "/tmp");
    require(!hermitian_legacy_parameter.inp.bse_screened_a_hermitian,
            "default Hermitian build was not switched off on the legacy path");

    libbse::Parameter hermitian_off_parameter;
    hermitian_off_parameter.parse("input_dir data\nbse_screened_a_hermitian false\n", "/tmp");
    require(!hermitian_off_parameter.inp.bse_screened_a_hermitian,
            "bse_screened_a_hermitian false was not honoured");
}

void test_coarse_kgrid_mode()
{
    libbse::Parameter parameter;
    parameter.parse(
        "input_dir data\nbse_use_fine_kgrid 0\n",
        "/tmp");
    require(parameter.inp.bse_use_fine_kgrid == 0,
            "coarse-k-grid mode was not accepted");
}

// velocity_kgrid: coarse is the default; fine keeps the given file path.
void test_velocity_kgrid_options()
{
    libbse::Parameter velocity_default_parameter;
    velocity_default_parameter.parse("input_dir data\n", "/tmp");
    require(velocity_default_parameter.inp.velocity_kgrid == "coarse"
                && velocity_default_parameter.inp.velocity_file.empty(),
            "velocity_kgrid default changed");

    libbse::Parameter velocity_fine_parameter;
    velocity_fine_parameter.parse(
        "input_dir data\nvelocity_kgrid FINE\nvelocity_file ../fine/velocity_matrix\n", "/tmp");
    require(velocity_fine_parameter.inp.velocity_kgrid == "fine",
            "velocity_kgrid fine was not parsed case-insensitively");
    require(velocity_fine_parameter.inp.velocity_file == "/fine/velocity_matrix",
            "velocity_file was not resolved against libbse.in");
    require(!velocity_fine_parameter.inp.requires_chi0_headwing(),
            "a Wc input does not need chi0 head/wing");

    // Without velocity_file the fine velocity is the one in input_dir.
    libbse::Parameter velocity_input_dir_parameter;
    velocity_input_dir_parameter.parse("input_dir data\nvelocity_kgrid fine\n", "/tmp");
    require(velocity_input_dir_parameter.inp.velocity_file == "/tmp/data/velocity_matrix",
            "default fine velocity file is not input_dir/velocity_matrix");

    // IPA computes no screening, so no head/wing needs the SCF-grid velocity.
    libbse::Parameter velocity_ipa_parameter;
    velocity_ipa_parameter.parse(
        "input_dir data\nscreened_format librpa_chi0\nchi0_coulomb_metric full\n"
        "chi0_headwing true\nbse_spin_types ipa\nbse_tda tda\nvelocity_kgrid fine\n", "/tmp");
    require(!velocity_ipa_parameter.inp.requires_chi0_headwing(),
            "IPA was treated as needing chi0 head/wing");
}

void test_exciton_momentum()
{
    libbse::Parameter parameter;
    parameter.parse("input_dir data\nbse_q 1/3, -0.25, 0\n", "/tmp");
    require(parameter.inp.finite_q() && !parameter.inp.solve_full() && parameter.inp.solve_tda()
            && parameter.inp.bse_q == std::array<double,3>{1./3, -.25, 0.},
            "finite bse_q or the TDA default was not parsed correctly");
    for (const std::string mode : {"full", "both"})
    {
        libbse::Parameter coupled;
        coupled.parse("input_dir data\nbse_q 1/3 0 0\nbse_tda " + mode + "\n", "/tmp");
        require(coupled.inp.solve_full() && coupled.inp.solve_tda() == (mode == "both"),
                "finite-Q full BSE mode was not parsed correctly");
    }
    libbse::Parameter gamma;
    gamma.parse("input_dir data\nbse_q 1 -1 0\nbse_tda both\n", "/tmp");
    require(!gamma.inp.finite_q() && gamma.inp.solve_full(),
            "reciprocal translations should retain the vertical solver");
}

void test_invalid_or_unsupported_parameters_are_rejected()
{
    const auto rejected = [](const std::string &contents)
    {
        try
        {
            libbse::Parameter parameter;
            parameter.parse("input_dir data\n" + contents, "/tmp");
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        return false;
    };

    for (const char *value : {"1/3 0", "0 0 0 0", "nan 0 0", "1/0 0 0", "1/2/3 0 0"})
        require(rejected(std::string("bse_q ") + value + "\n"), "invalid bse_q was accepted");
    for (const char *option : {"bse_solver spectrum", "bse_solver spectrum\nbse_tda both",
                               "bse_ri_batch_blocks 0", "bse_memory_optimized false"})
        require(rejected(std::string("bse_q 1/3 0 0\n") + option + "\n"),
                std::string("finite bse_q accepted ") + option);
    require(rejected("screened_format librpa_chi0\nbse_plasma_energy_ev 15\nbse_tda tda\nbse_spin_types ipa\n"), "IPA silently accepted an effective screening model");
    require(rejected("bse_plasma_energy_ev nan\n"), "nonfinite plasma energy was accepted");
    require(rejected("bse_plasma_energy_ev 15\nbse_tda tda\n"), "dynamic model accepted a W-only input");
    require(rejected("screened_format librpa_chi0\nchi0_coulomb_metric single_cut\nchi0_headwing true\n"), "head/wing accepted a cut-only dielectric metric");
    require(rejected("abs_gauge velocity\n"), "removed abs_gauge key was not rejected as unknown");
    require(rejected("bse_spin_types unsupported\n"),
            "unsupported spin type was not rejected");
    require(rejected("bse_spin_types singlet singlet\n"),
            "duplicate spin types were not rejected");
    require(rejected("bse_spin_types ipa\nbse_tda full\n"),
            "full-BSE pure IPA was not rejected");
    for (const std::string &removed_legacy_option : {"bse_ri_hartree 1",
             "bse_continue 0", "bse_q_approx_mode 0", "abs_gauge velocity"})
        require(rejected(removed_legacy_option + "\n"),
                "removed legacy option was accepted: " + removed_legacy_option);
    require(rejected("bse_solver spectrum\nout_bse_ab true\n"),
            "out_bse_ab was accepted for a spectrum-only restart");
    require(rejected("bse_spin_types ipa\nbse_tda tda\nout_bse_ab true\n"),
            "out_bse_ab was accepted for an IPA-only run");
    require(rejected("unknown_parameter 1\n"), "unknown parameter was not rejected");
    for (const std::string &removed_option : {"bse_head_treatment none",
             "bse_head_fine_reference_file cache", "bse_head_direction_file charge",
             "bse_head_eta_scale 1", "bse_exchange_gamma_file gamma",
             "bse_fixed_operator_dir cache", "out_fixed_operators false"})
        require(rejected(removed_option + "\n"), "removed diagnostic option was accepted");
    require(rejected("bse_ri_batch_blocks -1\n"), "negative RI batch was not rejected");
    require(rejected("bse_screened_a_hermitian true\nbse_ri_batch_blocks 1\n"),
            "Hermitian reconstruction without room for a partner was accepted");
    require(rejected("bse_screened_a_hermitian true\nbse_memory_optimized false\n"),
            "Hermitian reconstruction on the legacy path was accepted");
    require(rejected("bse_memory_optimized unknown\n"), "malformed memory flag was not rejected");
    require(rejected("velocity_kgrid band\n"), "unknown velocity_kgrid was accepted");
    require(rejected("velocity_kgrid fine\nbse_use_fine_kgrid 0\n"),
            "fine velocity on a single-grid run was accepted");
    require(rejected("velocity_file fine/velocity_matrix\n"),
            "velocity_file without velocity_kgrid fine was accepted");
    require(rejected("screened_format librpa_chi0\nchi0_coulomb_metric full\nchi0_headwing true\nvelocity_kgrid fine\n"),
            "chi0 head/wing without an SCF-grid velocity was accepted");
    require(rejected("bse_nstates zero\n"), "malformed integer was not rejected");
    const std::string lanczos_input =
        "bse_solver lanczos\nbse_spin_types singlet\nbse_tda tda\nout_bse_eigenvectors false\n";
    require(!rejected(lanczos_input), "a valid Lanczos input was rejected");
    require(rejected(lanczos_input + "bse_q 1/3 0 0\n"),
            "the vertical Lanczos spectrum was accepted at finite momentum");
    require(rejected("bse_solver lanczos\nbse_spin_types singlet\nbse_tda tda\n"),
            "bse_solver lanczos was accepted with eigenvector output");
    require(rejected("bse_solver lanczos\nbse_spin_types singlet triplet\nbse_tda tda\nout_bse_eigenvectors false\n"),
            "bse_solver lanczos was accepted with a triplet channel");
    require(rejected("bse_solver lanczos\nbse_spin_types singlet\nbse_tda full\nout_bse_eigenvectors false\n"),
            "bse_solver lanczos was accepted for the full BSE");
    require(rejected(lanczos_input + "bse_nstates 8\n"),
            "bse_solver lanczos was accepted with a number of states");
    require(rejected(lanczos_input + "bse_lanczos_tolerance 0\n"),
            "a zero Lanczos tolerance was accepted");
    require(!rejected("bse_tda tda\nbse_ri_compression 3e-3\n"),
            "a valid auxiliary compression was rejected");
    require(rejected("bse_tda full\nbse_ri_compression 3e-3\n"),
            "bse_ri_compression was accepted for the full BSE");
    require(rejected("bse_tda tda\nbse_ri_compression -1e-3\n"),
            "a negative bse_ri_compression was accepted");
    require(rejected("suffix old_output\n"), "obsolete suffix parameter was not rejected");
    require(rejected("read_file_dir old_input\n"),
            "obsolete read_file_dir parameter was not rejected");
    require(rejected("bse_use_fine_kgrid 2\n"),
            "unsupported fine-k-grid mode was not rejected");
    require(rejected("input_format unknown\n"),
            "unsupported input format was not rejected");
    require(rejected("qp_format unknown\n"),
            "unsupported QP format was not rejected");
    require(rejected("wavefunction_gauge random\n"),
            "unsupported wavefunction gauge was not rejected");
    require(rejected("bse_compute_spectrum 0\n"),
            "removed velocity-optional mode was not rejected");
    require(rejected("qp_format aims_gw\n"),
            "FHI-aims quasiparticle format was not rejected");
    require(rejected("spectrum_broadening_ev 0\n"),
            "zero spectrum broadening was not rejected");
    require(rejected("spectrum_energy_step_ev word\n"),
            "malformed spectrum step was not rejected");
    require(rejected("spectrum_broadening_ev nan\n"),
            "non-finite spectrum broadening was not rejected");
}

void test_long_range_parameter_validation_accepts_valid_combinations()
{
    libbse::Parameter isotropic;
    isotropic.parse(
        "input_dir data\n"
        "bse_2d_lr_correction t\n"
        "bse_2d_lr_mode GAMMA_ONLY\n"
        "bse_2d_alpha_bohr 85.5\n"
        "bse_2d_head_scale 15.73\n", "/tmp");
    require(isotropic.inp.bse_2d_lr_correction,
            "2D LR correction was not parsed");
    require(isotropic.inp.bse_2d_lr_mode == "gamma_only",
            "bse_2d_lr_mode was not parsed case-insensitively");
    require(isotropic.inp.bse_2d_alpha_bohr == 85.5
                && isotropic.inp.bse_2d_head_scale == 15.73,
            "2D isotropic alpha or head scale was not parsed");

    libbse::Parameter tensor;
    tensor.parse(
        "input_dir data\n"
        "bse_2d_lr_correction true\n"
        "bse_2d_alpha_xx_bohr 80\n"
        "bse_2d_alpha_yy_bohr 90\n"
        "bse_2d_alpha_xy_bohr 10\n"
        "bse_2d_head_scale 1\n", "/tmp");
    require(tensor.inp.bse_2d_alpha_xx_bohr == 80
                && tensor.inp.bse_2d_alpha_yy_bohr == 90
                && tensor.inp.bse_2d_alpha_xy_bohr == 10,
            "2D anisotropic alpha tensor was not parsed");

    libbse::Parameter three_d;
    three_d.parse(
        "input_dir data\n"
        "bse_3d_lr_correction true\n"
        "bse_3d_eps_inf 2.5\n", "/tmp");
    require(three_d.inp.bse_3d_lr_correction
                && three_d.inp.bse_3d_eps_inf == 2.5,
            "3D LR correction or eps_inf override was not parsed");

    libbse::Parameter full_v;
    full_v.parse(
        "input_dir data\n"
        "bse_2d_lr_correction true\n"
        "bse_2d_alpha_bohr 85.5\n"
        "bse_2d_head_scale 1\n"
        "bse_2d_full_v_for_w true\n", "/tmp");
    require(full_v.inp.bse_2d_full_v_for_w,
            "explicit full-V request was not parsed");
}

void test_long_range_sidecar_is_validated_early()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path()
        / ("libbse-parameter-lr-"
           + std::to_string(std::chrono::steady_clock::now()
                                .time_since_epoch().count()));
    const fs::path data_dir = root / "data";
    fs::create_directories(data_dir);
    struct Cleanup
    {
        fs::path path;
        ~Cleanup()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{root};

    const auto rejected_in = [](const fs::path &base,
                                const std::string &contents)
    {
        try
        {
            libbse::Parameter parameter;
            parameter.parse("input_dir data\n" + contents, base.string());
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        return false;
    };
    const std::string lr_base =
        "bse_2d_lr_correction true\n"
        "bse_2d_alpha_bohr 85.5\n";

    require(rejected_in(root, lr_base),
            "missing 2D sidecar was not rejected while parsing");
    {
        std::ofstream sidecar(data_dir / "librpa_2d_coulomb_head.txt");
        sidecar << "# produced by LibRPA\n"
                << "strict_2d_sheet_to_raw_scale = 15.730463\n";
    }
    libbse::Parameter with_sidecar;
    with_sidecar.parse("input_dir data\n" + lr_base, root.string());
    require(with_sidecar.inp.bse_2d_lr_correction,
            "valid 2D sidecar was not accepted during parsing");

    {
        std::ofstream sidecar(data_dir / "librpa_2d_coulomb_head.txt");
        sidecar << "strict_2d_sheet_to_raw_scale = -1.0\n";
    }
    require(rejected_in(root, lr_base),
            "negative strict_2d_sheet_to_raw_scale was accepted");

    {
        std::ofstream sidecar(data_dir / "librpa_2d_coulomb_head.txt");
        sidecar << "strict_2d_sheet_to_raw_scale = nan\n";
    }
    require(rejected_in(root, lr_base),
            "non-finite strict_2d_sheet_to_raw_scale was accepted");

    // An explicit head scale bypasses the sidecar requirement.
    require(!rejected_in(root, lr_base + "bse_2d_head_scale 1\n"),
            "explicit bse_2d_head_scale still required the sidecar");
}

void test_long_range_invalid_combinations_are_rejected()
{
    const auto rejected = [](const std::string &contents)
    {
        try
        {
            libbse::Parameter parameter;
            parameter.parse("input_dir data\n" + contents, "/tmp");
        }
        catch (const std::invalid_argument &)
        {
            return true;
        }
        return false;
    };

    const std::string valid_2d =
        "bse_2d_lr_correction true\n"
        "bse_2d_alpha_bohr 85.5\n"
        "bse_2d_head_scale 1\n";
    require(rejected(valid_2d + "bse_3d_lr_correction true\n"),
            "2D and 3D LR corrections were accepted together");
    require(rejected(valid_2d + "bse_plasma_energy_ev 15\n"),
            "2D LR with dynamical kernel was accepted");
    require(rejected("bse_3d_lr_correction true\n"
                     "bse_plasma_energy_ev 15\n"),
            "3D LR with dynamical kernel was accepted");
    require(rejected(valid_2d + "bse_2d_lr_mode invalid\n"),
            "unknown bse_2d_lr_mode was accepted");
    require(rejected("bse_2d_lr_correction true\n"
                     "bse_2d_head_scale 1\n"),
            "2D LR without alpha was accepted");

    const std::string lr_without_alpha =
        "bse_2d_lr_correction true\n"
        "bse_2d_head_scale 1\n";
    require(rejected(lr_without_alpha + "bse_2d_alpha_bohr -1\n"),
            "negative isotropic alpha was accepted");
    require(rejected(lr_without_alpha + "bse_2d_alpha_bohr nan\n"),
            "non-finite isotropic alpha was accepted");
    require(rejected(lr_without_alpha
                     + "bse_2d_alpha_bohr 85\n"
                       "bse_2d_alpha_xx_bohr 80\n"
                       "bse_2d_alpha_yy_bohr 90\n"),
            "mixed isotropic and tensor alpha was accepted");
    require(rejected(lr_without_alpha
                     + "bse_2d_alpha_xx_bohr 1\n"
                       "bse_2d_alpha_yy_bohr 1\n"
                       "bse_2d_alpha_xy_bohr 2\n"),
            "non-positive-definite alpha tensor was accepted");
    require(rejected(lr_without_alpha
                     + "bse_2d_alpha_xx_bohr -1\n"
                       "bse_2d_alpha_yy_bohr 2\n"),
            "negative alpha tensor diagonal was accepted");

    require(rejected("bse_2d_lr_correction true\n"
                     "bse_2d_alpha_bohr 85.5\n"
                     "bse_2d_head_scale -1\n"),
            "negative bse_2d_head_scale was accepted");
    require(rejected("bse_2d_lr_correction true\n"
                     "bse_2d_alpha_bohr 85.5\n"
                     "bse_2d_head_scale nan\n"),
            "non-finite bse_2d_head_scale was accepted");
    require(rejected("bse_3d_lr_correction true\nbse_3d_eps_inf -1\n"),
            "negative bse_3d_eps_inf was accepted");
    require(rejected("bse_3d_lr_correction true\nbse_3d_eps_inf nan\n"),
            "non-finite bse_3d_eps_inf was accepted");

    require(rejected("bse_2d_full_v_for_w true\n"),
            "bse_2d_full_v_for_w was accepted without 2D LR correction");
    require(rejected(valid_2d
                     + "screened_format fhi_aims_w\n"
                       "bse_2d_full_v_for_w true\n"),
            "bse_2d_full_v_for_w was accepted for fhi_aims_w input");
    require(rejected(valid_2d
                     + "bse_spin_types ipa\n"
                       "bse_tda tda\n"
                       "bse_2d_full_v_for_w true\n"),
            "bse_2d_full_v_for_w was accepted without a screened channel");

    require(rejected("bse_3d_delta_ev 0.1\n"),
            "removed bse_3d_delta_ev key was accepted");
    require(rejected("bse_3d_delta_trunc_ev 0.1\n"),
            "removed bse_3d_delta_trunc_ev key was accepted");
    require(rejected("bse_3d_delta_ev 0\n"),
            "removed bse_3d_delta_ev key with zero value was accepted");
}

bool builtin_chi0_input_is_rejected(const std::string &contents)
{
    libbse::Parameter parameter;
    try
    {
        parameter.parse("input_dir data\n" + contents, "/tmp");
    }
    catch (const std::invalid_argument &)
    {
        return true;
    }
    return false;
}

void test_builtin_chi0_options()
{
    libbse::Parameter builtin_chi0_parameter;
    builtin_chi0_parameter.parse(R"(
input_dir data
screened_format none
chi0_coarse_grid 2 2 2
w_coarse_grid 4, 4, 2
chi0_frequency_ha 0.0025
chi0_nstates 40
)", "/tmp");
    const libbse::InputParameters &builtin_chi0_input = builtin_chi0_parameter.inp;
    require(builtin_chi0_input.builds_chi0(), "screened_format none was not recognised");
    require(builtin_chi0_input.requires_chi0_headwing(),
            "screened_format none must use the chi0 head/wing by default");
    require(builtin_chi0_input.chi0_coarse_grid == (std::array<int, 3>{2, 2, 2})
                && builtin_chi0_input.w_coarse_grid == (std::array<int, 3>{4, 4, 2}),
            "coarse grids were not parsed");
    require(builtin_chi0_input.chi0_frequency_ha == 0.0025
                && builtin_chi0_input.chi0_nstates == 40,
            "built-in chi0 options were not parsed");

    libbse::Parameter builtin_chi0_default_parameter;
    builtin_chi0_default_parameter.parse("input_dir data\nscreened_format none\n", "/tmp");
    require(builtin_chi0_default_parameter.inp.chi0_coarse_grid == (std::array<int, 3>{0, 0, 0})
                && builtin_chi0_default_parameter.inp.chi0_frequency_ha == 0.0,
            "built-in chi0 defaults changed");

    require(builtin_chi0_input_is_rejected("chi0_coarse_grid 2 2 2\n"),
            "coarse grid without screened_format none was not rejected");
    require(builtin_chi0_input_is_rejected("screened_format none\nw_coarse_grid 2 2\n"),
            "incomplete grid was not rejected");
    require(builtin_chi0_input_is_rejected("screened_format none\nchi0_coarse_grid 2 0 2\n"),
            "zero grid dimension was not rejected");
    require(builtin_chi0_input_is_rejected("screened_format none\nchi0_energy_source ks\n"),
            "removed chi0_energy_source key was not rejected");
    require(builtin_chi0_input_is_rejected("screened_format libbse_chi0\n"),
            "old libbse_chi0 format name was not rejected");
    require(builtin_chi0_input_is_rejected("screened_format none\nchi0_frequency_ha -1\n"),
            "negative chi0 frequency was not rejected");
}

} // namespace

int main()
{
    try
    {
        test_builtin_chi0_options();
        test_whitespace_separated_parameters();
        test_librpa_style_assignments_and_last_value_wins();
        test_out_bse_ab_and_hermitian_default();
        test_coarse_kgrid_mode();
        test_velocity_kgrid_options();
        test_exciton_momentum();
        test_invalid_or_unsupported_parameters_are_rejected();
        test_long_range_parameter_validation_accepts_valid_combinations();
        test_long_range_sidecar_is_validated_early();
        test_long_range_invalid_combinations_are_rejected();
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
