#include "bse/lr_2d.h"
#include "bse/lr_3d.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using libbse::Complex;

void require(bool condition, const std::string &message)
{
    if (!condition) throw std::runtime_error(message);
}

void require_near(double actual, double expected, double tolerance,
                  const std::string &message)
{
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error(
            message + ": actual=" + std::to_string(actual)
            + " expected=" + std::to_string(expected));
}

void require_complex_near(const Complex &actual, const Complex &expected,
                          double tolerance, const std::string &message)
{
    if (!(std::abs(actual - expected) <= tolerance))
        throw std::runtime_error(
            message + ": actual=(" + std::to_string(actual.real()) + ","
            + std::to_string(actual.imag()) + ") expected=("
            + std::to_string(expected.real()) + ","
            + std::to_string(expected.imag()) + ")");
}

using QRFunction = std::function<double(const std::array<double, 3> &)>;

// Build the R-space map used by the LR tests from a q-space function on the
// coarse mesh, with the same Fourier convention as LibRI:
//   A(q) = sum_R exp(+2 pi i q.R) A(R).
libbse::TensorMap<Complex> build_r_map(
    const librpa_int::Dataset &dataset,
    const QRFunction &q_function)
{
    const auto &period = dataset.pbc.period_array;
    const int n_tot = period[0] * period[1] * period[2];
    libbse::TensorMap<Complex> result;
    const double two_pi = 2.0 * std::acos(-1.0);
    for (const auto &r : dataset.pbc.Rlist)
    {
        const std::array<int, 3> cell{r.x, r.y, r.z};
        Complex sum{0.0, 0.0};
        for (int i1 = 0; i1 < period[0]; ++i1)
            for (int i2 = 0; i2 < period[1]; ++i2)
                for (int i3 = 0; i3 < period[2]; ++i3)
                {
                    const std::array<double, 3> qfrac{
                        static_cast<double>(i1) / static_cast<double>(period[0]),
                        static_cast<double>(i2) / static_cast<double>(period[1]),
                        static_cast<double>(i3) / static_cast<double>(period[2])};
                    const double arg = two_pi
                        * (qfrac[0] * static_cast<double>(cell[0])
                           + qfrac[1] * static_cast<double>(cell[1])
                           + qfrac[2] * static_cast<double>(cell[2]));
                    sum += q_function(qfrac) * std::polar(1.0, -arg);
                }
        sum /= static_cast<double>(n_tot);
        RI::Tensor<Complex> tensor({1, 1});
        tensor(0, 0) = sum;
        result[0][{0, cell}] = tensor;
    }
    return result;
}

Complex evaluate_r_map_at_q(const libbse::TensorMap<Complex> &r_map,
                            const std::array<double, 3> &qfrac)
{
    const double two_pi = 2.0 * std::acos(-1.0);
    Complex sum{0.0, 0.0};
    for (const auto &[iatom, jmap] : r_map)
        for (const auto &[key, tensor] : jmap)
        {
            (void)iatom;
            const auto &cell = key.second;
            const double arg = two_pi
                * (qfrac[0] * static_cast<double>(cell[0])
                   + qfrac[1] * static_cast<double>(cell[1])
                   + qfrac[2] * static_cast<double>(cell[2]));
            sum += std::polar(1.0, arg) * tensor(0, 0);
        }
    return sum;
}

void test_3d_gamma_cell_normalization()
{
    // fcc primitive reciprocal lattice (2*pi times (-1,1,1), etc.).
    const double two_pi = 2.0 * std::acos(-1.0);
    const std::array<std::array<double, 3>, 3> fcc_b{{
        {{two_pi * -1.0, two_pi * 1.0, two_pi * 1.0}},
        {{two_pi * 1.0, two_pi * -1.0, two_pi * 1.0}},
        {{two_pi * 1.0, two_pi * 1.0, two_pi * -1.0}},
    }};
    // Hexagonal reciprocal lattice with c != a.
    const double sq3 = std::sqrt(3.0);
    const std::array<std::array<double, 3>, 3> hex_b{{
        {{two_pi, -two_pi / sq3, 0.0}},
        {{0.0, 2.0 * two_pi / sq3, 0.0}},
        {{0.0, 0.0, two_pi / 1.6}},
    }};

    const auto check_mesh = [](const std::array<std::array<double, 3>, 3> &b,
                               const std::array<int, 3> &mesh,
                               const std::string &label)
    {
        const double actual = libbse::LongRange3DState::avg_1_over_q2(
            b, mesh[0], mesh[1], mesh[2]);
        std::array<std::array<double, 3>, 3> scaled{};
        for (int i = 0; i < 3; ++i)
            for (int c = 0; c < 3; ++c)
                scaled[i][c] = b[i][c] / static_cast<double>(mesh[i]);
        // By definition the n1 x n2 x n3 Gamma-cell average is the unit-mesh
        // average of the reciprocal lattice scaled column-wise by n_i.
        const double expected = libbse::LongRange3DState::avg_1_over_q2(
            scaled, 1, 1, 1);
        require_near(actual, expected, 1.0e-11,
                     "3D Gamma-cell shape normalization failed for " + label);
    };

    check_mesh(fcc_b, {12, 12, 6}, "fcc 12x12x6");
    check_mesh(hex_b, {12, 6, 4}, "hexagonal 12x6x4");
    check_mesh(fcc_b, {4, 4, 4}, "fcc cubic 4x4x4");
}

void test_3d_fold_images_and_inversion()
{
    libbse::LongRange3DState state;
    const double two_pi = 2.0 * std::acos(-1.0);
    state.rec_b = {{
        {{two_pi * -1.0, two_pi * 1.0, two_pi * 1.0}},
        {{two_pi * 1.0, two_pi * -1.0, two_pi * 1.0}},
        {{two_pi * 1.0, two_pi * 1.0, two_pi * -1.0}},
    }};
    int tied_points = 0;
    for (int i1 = 0; i1 < 4; ++i1)
        for (int i2 = 0; i2 < 4; ++i2)
            for (int i3 = 0; i3 < 4; ++i3)
            {
                const std::array<double, 3> q{
                    static_cast<double>(i1) / 4.0,
                    static_cast<double>(i2) / 4.0,
                    static_cast<double>(i3) / 4.0};
                const std::array<double, 3> qneg{-q[0], -q[1], -q[2]};
                const auto images = state.fold_q_ws_3d_images(q[0], q[1], q[2]);
                const auto neg_images = state.fold_q_ws_3d_images(qneg[0], qneg[1], qneg[2]);
                require(images.size() == neg_images.size(),
                        "3D fold image count differs under inversion");
                if (images.size() > 1) ++tied_points;
                std::vector<std::array<double, 3>> reflected;
                for (const auto &image : images)
                    reflected.push_back({-image[0], -image[1], -image[2]});
                std::sort(reflected.begin(), reflected.end());
                for (std::size_t k = 0; k < reflected.size(); ++k)
                    for (int c = 0; c < 3; ++c)
                        require_near(reflected[k][c], neg_images[k][c], 1.0e-12,
                                     "3D fold image set is not inversion symmetric");
                const auto folded = state.fold_q_ws_3d(q[0], q[1], q[2]);
                const auto folded_neg = state.fold_q_ws_3d(qneg[0], qneg[1], qneg[2]);
                for (int c = 0; c < 3; ++c)
                    require_near(folded_neg[c], -folded[c], 1.0e-12,
                                 "3D fold(-q) != -fold(q)");
            }
    require(tied_points > 0, "3D fold test did not include zone-boundary ties");
}

void test_2d_fold_images_and_inversion()
{
    libbse::LongRange2DState state;
    const double two_pi = 2.0 * std::acos(-1.0);
    const double sq3 = std::sqrt(3.0);
    state.rec_b_2d = {{
        {{two_pi, -two_pi / sq3}},
        {{0.0, 2.0 * two_pi / sq3}},
    }};
    int tied_points = 0;
    for (int i1 = 0; i1 < 6; ++i1)
        for (int i2 = 0; i2 < 6; ++i2)
        {
            const std::array<double, 2> q{
                static_cast<double>(i1) / 6.0,
                static_cast<double>(i2) / 6.0};
            const std::array<double, 2> qneg{-q[0], -q[1]};
            const auto images = state.fold_q_ws_2d_images(q[0], q[1]);
            const auto neg_images = state.fold_q_ws_2d_images(qneg[0], qneg[1]);
            require(images.size() == neg_images.size(),
                    "2D fold image count differs under inversion");
            if (images.size() > 1) ++tied_points;
            std::vector<std::array<double, 2>> reflected;
            for (const auto &image : images)
                reflected.push_back({-image[0], -image[1]});
            std::sort(reflected.begin(), reflected.end());
            for (std::size_t k = 0; k < reflected.size(); ++k)
                for (int c = 0; c < 2; ++c)
                    require_near(reflected[k][c], neg_images[k][c], 1.0e-12,
                                 "2D fold image set is not inversion symmetric");
            const auto folded = state.fold_q_ws_2d(q[0], q[1]);
            const auto folded_neg = state.fold_q_ws_2d(qneg[0], qneg[1]);
            for (int c = 0; c < 2; ++c)
                require_near(folded_neg[c], -folded[c], 1.0e-12,
                             "2D fold(-q) != -fold(q)");
        }
    require(tied_points > 0, "2D fold test did not include zone-boundary ties");
}

void test_2d_regression_preserves_coarse_w()
{
    librpa_int::Dataset dataset(MPI_COMM_WORLD);
    dataset.atoms.types[0] = 1;
    dataset.atoms.coords[0] = librpa_int::coord_t(0.0, 0.0, 0.0);
    dataset.basis_aux = librpa_int::AtomicBasis(std::vector<std::size_t>{1});
    dataset.pbc.set_latvec({10.0, 0.0, 0.0,
                            0.0, 10.0, 0.0,
                            0.0, 0.0, 20.0});
    dataset.pbc.set_period(2, 2, 1);

    const double two_pi = 2.0 * std::acos(-1.0);
    const auto bare_q = [two_pi](const std::array<double, 3> &q)
    {
        return 1.2 + 0.4 * (std::cos(two_pi * q[0]) + std::cos(two_pi * q[1]));
    };
    const auto screened_q = [&](const std::array<double, 3> &q)
    {
        return 0.3 + bare_q(q) / 2.5;
    };

    auto bare_r = build_r_map(dataset, bare_q);
    auto screened_r = build_r_map(dataset, screened_q);
    // SCF period differs from the W BvK period (as with screened_format none
    // and a coarser w_coarse_grid); LR must use the coarse_qmesh argument.
    dataset.pbc.set_period(4, 4, 1);

    libbse::InputParameters options;
    options.input_dir = "/tmp";
    options.bse_2d_lr_correction = true;
    options.bse_2d_lr_mode = "full";
    options.bse_2d_alpha_bohr = 4.0;
    options.bse_2d_head_scale = 1.0;

    libbse::LongRange2DState state;
    // used_full_v_for_w = true selects the W = V_full + Wc path, where the
    // modeled W_LR is subtracted and added at the same q != 0.
    state.initialize_and_subtract_coarse(
        dataset, options, bare_r, screened_r, {4, 4, 1}, true, {2, 2, 1});
    require(state.active, "2D LR state was not activated");
    require(state.n_layers == 1, "2D synthetic monolayer was split into layers");
    require(state.w_lr_fine_gamma_mat[0] > 0.0,
            "2D fine Gamma-cell average is non-positive");

    for (int i1 = 0; i1 < 2; ++i1)
        for (int i2 = 0; i2 < 2; ++i2)
        {
            if (i1 == 0 && i2 == 0) continue;
            const std::array<double, 3> q{
                static_cast<double>(i1) / 2.0,
                static_cast<double>(i2) / 2.0, 0.0};
            RI::Tensor<Complex> w_pair({1, 1});
            w_pair(0, 0) = evaluate_r_map_at_q(screened_r, q);
            state.add_fine_lr_to_w_pair(0, 0, q, w_pair);
            require_complex_near(
                w_pair(0, 0), Complex{screened_q(q), 0.0}, 1.0e-10,
                "2D LR correction changed W at a nonzero coarse q point");
        }
}

void test_3d_regression_preserves_coarse_w()
{
    librpa_int::Dataset dataset(MPI_COMM_WORLD);
    dataset.atoms.types[0] = 1;
    dataset.atoms.coords[0] = librpa_int::coord_t(0.0, 0.0, 0.0);
    dataset.basis_aux = librpa_int::AtomicBasis(std::vector<std::size_t>{1});
    dataset.pbc.set_latvec({8.0, 0.0, 0.0,
                            0.0, 8.0, 0.0,
                            0.0, 0.0, 8.0});
    dataset.pbc.set_period(2, 2, 2);

    const double two_pi = 2.0 * std::acos(-1.0);
    const auto bare_q = [two_pi](const std::array<double, 3> &q)
    {
        return 1.2 + 0.4 * (std::cos(two_pi * q[0]) + std::cos(two_pi * q[1])
                            + std::cos(two_pi * q[2]));
    };
    const auto screened_q = [&](const std::array<double, 3> &q)
    {
        return 0.3 + bare_q(q) / 2.5;
    };

    auto bare_r = build_r_map(dataset, bare_q);
    auto screened_r = build_r_map(dataset, screened_q);
    // SCF period differs from the W BvK period (as with screened_format none
    // and a coarser w_coarse_grid); LR must use the coarse_qmesh argument.
    dataset.pbc.set_period(4, 4, 4);

    libbse::InputParameters options;
    options.input_dir = "/tmp";
    options.bse_3d_lr_correction = true;
    options.bse_3d_eps_inf = 0.0;

    libbse::LongRange3DState state;
    state.initialize_and_subtract_coarse(
        dataset, options, bare_r, screened_r, {4, 4, 4}, {2, 2, 2});
    require(state.active, "3D LR state was not activated");
    require(state.a_bare > 0.0 && state.a_lr > 0.0,
            "3D bare/screened long-range head coefficients are non-positive");
    require_near(state.eps_inf_3d, 2.5, 1.0e-9,
                 "3D truncation-matched eps_inf was not reproduced");
    require(state.w_lr_fine_gamma > 0.0,
            "3D fine Gamma-cell average is non-positive");

    for (int i1 = 0; i1 < 2; ++i1)
        for (int i2 = 0; i2 < 2; ++i2)
            for (int i3 = 0; i3 < 2; ++i3)
            {
                if (i1 == 0 && i2 == 0 && i3 == 0) continue;
                const std::array<double, 3> q{
                    static_cast<double>(i1) / 2.0,
                    static_cast<double>(i2) / 2.0,
                    static_cast<double>(i3) / 2.0};
                RI::Tensor<Complex> w_pair({1, 1});
                w_pair(0, 0) = evaluate_r_map_at_q(screened_r, q);
                state.add_fine_lr_to_w_pair(0, 0, q, w_pair);
                require_complex_near(
                    w_pair(0, 0), Complex{screened_q(q), 0.0}, 1.0e-10,
                    "3D LR correction changed W at a nonzero coarse q point");
            }
}


void test_2d_default_path_two_atom_zone_boundary_normalization()
{
    // Two-atom hexagonal cell with atoms at (0,0) and (a1+a2)/3.  A smooth
    // scalar kernel W(q) is placed on the 6x6 coarse grid with the atom-pair
    // translation phases.  The monopole projection is pure rank one, so after
    // subtracting the exact coarse projection the pair-(0,0) block must vanish
    // both inside the zone and at zone-boundary tie points (M and K').
    librpa_int::Dataset dataset(MPI_COMM_WORLD);
    const double a = 10.0;
    const double sq3 = std::sqrt(3.0);
    dataset.atoms.types[0] = 1;
    dataset.atoms.types[1] = 1;
    dataset.atoms.coords[0] = librpa_int::coord_t(0.0, 0.0, 0.0);
    dataset.atoms.coords[1] = librpa_int::coord_t(0.5 * a, a * sq3 / 6.0, 0.0);
    dataset.basis_aux = librpa_int::AtomicBasis(std::vector<std::size_t>{1, 1});
    dataset.pbc.set_latvec({a, 0.0, 0.0,
                            0.5 * a, 0.5 * sq3 * a, 0.0,
                            0.0, 0.0, 20.0});
    dataset.pbc.set_period(6, 6, 1);

    const std::array<std::array<double, 3>, 2> atom_frac{{
        {{0.0, 0.0, 0.0}},
        {{1.0 / 3.0, 1.0 / 3.0, 0.0}},
    }};

    libbse::TensorMap<Complex> bare_r;
    const libbse::Cell zero_cell{0, 0, 0};
    for (int iat = 0; iat < 2; ++iat)
        for (int jat = 0; jat < 2; ++jat)
        {
            RI::Tensor<Complex> tensor({1, 1});
            tensor(0, 0) = iat == jat ? 2.0 : 1.0;
            bare_r[iat][{jat, zero_cell}] = tensor;
        }

    const auto coarse_w = [](double qf0, double qf1)
    {
        const double two_pi = 2.0 * std::acos(-1.0);
        return 1.5 + 0.5 * std::cos(two_pi * qf0)
                   + 0.25 * std::cos(two_pi * qf1);
    };

    libbse::TensorMap<Complex> screened_r;
    const double two_pi = 2.0 * std::acos(-1.0);
    const int nc = 6;
    const int n_tot = nc * nc;
    for (const auto &r : dataset.pbc.Rlist)
    {
        const std::array<int, 3> cell{r.x, r.y, r.z};
        for (int iat = 0; iat < 2; ++iat)
            for (int jat = 0; jat < 2; ++jat)
            {
                Complex sum{0.0, 0.0};
                for (int i1 = 0; i1 < nc; ++i1)
                    for (int i2 = 0; i2 < nc; ++i2)
                    {
                        const double qf0 = static_cast<double>(i1) / nc;
                        const double qf1 = static_cast<double>(i2) / nc;
                        const double sx = atom_frac[static_cast<std::size_t>(jat)][0]
                                        - atom_frac[static_cast<std::size_t>(iat)][0];
                        const double sy = atom_frac[static_cast<std::size_t>(jat)][1]
                                        - atom_frac[static_cast<std::size_t>(iat)][1];
                        const double arg = -two_pi
                            * (qf0 * (static_cast<double>(cell[0]) + sx)
                               + qf1 * (static_cast<double>(cell[1]) + sy));
                        sum += coarse_w(qf0, qf1) * std::polar(1.0, arg);
                    }
                sum /= static_cast<double>(n_tot);
                RI::Tensor<Complex> tensor({1, 1});
                tensor(0, 0) = sum;
                screened_r[iat][{jat, cell}] = tensor;
            }
    }

    // SCF period differs from the W BvK period (as with screened_format none
    // and a coarser w_coarse_grid); LR must use the coarse_qmesh argument.
    dataset.pbc.set_period(12, 12, 1);

    libbse::InputParameters options;
    options.input_dir = "/tmp";
    options.bse_2d_lr_correction = true;
    options.bse_2d_lr_mode = "full";
    options.bse_2d_alpha_bohr = 4.0;
    options.bse_2d_head_scale = 1.0;

    libbse::LongRange2DState state;
    state.initialize_and_subtract_coarse(
        dataset, options, bare_r, screened_r, {6, 6, 1}, false, {6, 6, 1});
    require(state.active, "2D two-atom LR state was not activated");
    require(state.n_layers == 1, "2D two-atom monolayer was split into layers");
    require_near(state.u_layer_atom[0][0] * state.u_layer_atom[0][0], 0.5, 1.0e-12,
                 "2D two-atom monopole weight was not equal");

    const auto pair_00_at = [&](double qf0, double qf1)
    {
        Complex sum{0.0, 0.0};
        for (const auto &[key, tensor] : screened_r[0])
        {
            if (key.first != 0) continue;
            const auto &r = key.second;
            const double arg = two_pi * (qf0 * static_cast<double>(r[0])
                                         + qf1 * static_cast<double>(r[1]));
            sum += std::polar(1.0, arg) * tensor(0, 0);
        }
        return sum;
    };

    // Interior point, M = (1/2,0) with two tied images (normalization
    // factor 0.625), and K' = (2/3,1/3) with three tied images (0.5).
    for (const auto &q : std::vector<std::array<double, 2>>{
             {{1.0 / 6.0, 1.0 / 6.0}}, {{0.5, 0.0}}, {{2.0 / 3.0, 1.0 / 3.0}}})
    {
        require_complex_near(
            pair_00_at(q[0], q[1]), Complex{0.0, 0.0}, 1.0e-10,
            "2D two-atom default-path projection was not normalized at q");
    }
}

} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    try
    {
        test_3d_gamma_cell_normalization();
        test_3d_fold_images_and_inversion();
        test_2d_fold_images_and_inversion();
        test_2d_default_path_two_atom_zone_boundary_normalization();
        test_2d_regression_preserves_coarse_w();
        test_3d_regression_preserves_coarse_w();
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        MPI_Finalize();
        return 1;
    }
    MPI_Finalize();
    std::cout << "Long-range 2D/3D separation checks passed\n";
    return 0;
}
