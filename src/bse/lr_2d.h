#pragma once

#include "bse_types.h"
#include "parameter/parameter.h"

#include <librpa_file_reader.hpp>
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace libbse
{

struct LongRange2DState
{
    bool active = false;
    bool gamma_only = false;
    double area_bohr2 = 0.0;
    double head_scale = 0.0;
    double a_xx = 0.0;
    double a_yy = 0.0;
    double a_xy = 0.0;
    std::array<std::array<double, 2>, 2> rec_b_2d{}; // b1, b2 in Bohr^-1 (with 2*pi)
    std::vector<std::array<double, 2>> atom_xy;      // atomic (x, y) in Bohr
    std::vector<double> atom_z;                      // atomic z in Bohr

    // Layer-resolved rank-N_L monopole subspace (N_L = 1 reduces identically to monolayer rank-1).
    int n_layers = 1;
    std::vector<int> atom_layer;                     // atom -> layer index in [0, n_layers)
    std::vector<double> layer_z;                     // monopole-weighted z_l per layer (Bohr)
    std::vector<double> layer_norm;                  // N_l per layer with sum_l N_l^2 = 1
    std::vector<std::vector<double>> u_layer_atom;   // per-atom block of layer-normalized u_l

    std::vector<double> w_lr_fine_gamma_mat;         // N_L x N_L Voronoi Gamma-cell avg (Ha)
    double delta_2d_fine_ev = 0.0;

    static double read_head_scale_from_file(const std::filesystem::path &input_dir)
    {
        const auto path = input_dir / "librpa_2d_coulomb_head.txt";
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("bse_2d_lr_correction: cannot open " + path.string()
                                     + " and bse_2d_head_scale <= 0");
        std::string line;
        while (std::getline(in, line))
        {
            if (line.find("strict_2d_sheet_to_raw_scale") != std::string::npos)
            {
                const auto eq = line.find('=');
                if (eq != std::string::npos)
                {
                    std::istringstream iss(line.substr(eq + 1));
                    double val = 0.0;
                    if (iss >> val && val > 0.0) return val;
                }
            }
        }
        throw std::runtime_error("bse_2d_lr_correction: strict_2d_sheet_to_raw_scale not found in "
                                 + path.string());
    }

    // Solve A * X = B for small n x n matrices (row-major) via partial-pivoting Gaussian elimination.
    static void solve_small_linear(int n, std::vector<double> A, std::vector<double> &B)
    {
        for (int col = 0; col < n; ++col)
        {
            int piv = col;
            double maxv = std::abs(A[static_cast<std::size_t>(col) * n + col]);
            for (int r = col + 1; r < n; ++r)
            {
                const double v = std::abs(A[static_cast<std::size_t>(r) * n + col]);
                if (v > maxv)
                {
                    maxv = v;
                    piv = r;
                }
            }
            if (!(maxv > 1.0e-30))
                throw std::runtime_error("bse_2d_lr_correction: singular layer matrix");
            if (piv != col)
            {
                for (int j = col; j < n; ++j)
                    std::swap(A[static_cast<std::size_t>(col) * n + j],
                              A[static_cast<std::size_t>(piv) * n + j]);
                for (int j = 0; j < n; ++j)
                    std::swap(B[static_cast<std::size_t>(col) * n + j],
                              B[static_cast<std::size_t>(piv) * n + j]);
            }
            const double inv_diag = 1.0 / A[static_cast<std::size_t>(col) * n + col];
            for (int j = col; j < n; ++j) A[static_cast<std::size_t>(col) * n + j] *= inv_diag;
            for (int j = 0; j < n; ++j) B[static_cast<std::size_t>(col) * n + j] *= inv_diag;
            for (int r = 0; r < n; ++r)
            {
                if (r == col) continue;
                const double fac = A[static_cast<std::size_t>(r) * n + col];
                if (fac == 0.0) continue;
                for (int j = col; j < n; ++j)
                    A[static_cast<std::size_t>(r) * n + j] -=
                        fac * A[static_cast<std::size_t>(col) * n + j];
                for (int j = 0; j < n; ++j)
                    B[static_cast<std::size_t>(r) * n + j] -=
                        fac * B[static_cast<std::size_t>(col) * n + j];
            }
        }
    }

    // All shortest reciprocal-lattice images of fractional q inside the first
    // 2D Wigner-Seitz cell. Zone-boundary ties are averaged in the model kernel
    // and atom phase so the result does not depend on an arbitrary tie choice.
    std::vector<std::array<double, 2>> fold_q_ws_2d_images(double qf0, double qf1) const
    {
        const double f0 = qf0 - std::round(qf0);
        const double f1 = qf1 - std::round(qf1);
        double best_q2 = std::numeric_limits<double>::max();
        for (int g0 = -2; g0 <= 2; ++g0)
            for (int g1 = -2; g1 <= 2; ++g1)
            {
                const double s0 = f0 + static_cast<double>(g0);
                const double s1 = f1 + static_cast<double>(g1);
                const double qx = s0 * rec_b_2d[0][0] + s1 * rec_b_2d[1][0];
                const double qy = s0 * rec_b_2d[0][1] + s1 * rec_b_2d[1][1];
                const double q2 = qx * qx + qy * qy;
                if (q2 < best_q2) best_q2 = q2;
            }
        const double tie_tolerance = 1.0e-10 * best_q2 + 1.0e-16;
        std::vector<std::array<double, 2>> images;
        for (int g0 = -2; g0 <= 2; ++g0)
            for (int g1 = -2; g1 <= 2; ++g1)
            {
                const double s0 = f0 + static_cast<double>(g0);
                const double s1 = f1 + static_cast<double>(g1);
                const double qx = s0 * rec_b_2d[0][0] + s1 * rec_b_2d[1][0];
                const double qy = s0 * rec_b_2d[0][1] + s1 * rec_b_2d[1][1];
                const double q2 = qx * qx + qy * qy;
                if (q2 <= best_q2 + tie_tolerance)
                    images.push_back({qx, qy});
            }
        std::sort(images.begin(), images.end());
        return images;
    }

    // Fold fractional 2D q into the 1st 2D Wigner-Seitz BZ and return physical (qx, qy) in Bohr^-1.
    std::array<double, 2> fold_q_ws_2d(double qf0, double qf1) const
    {
        const auto images = fold_q_ws_2d_images(qf0, qf1);
        const double f0 = qf0 - std::round(qf0);
        const double f1 = qf1 - std::round(qf1);
        const double cx = f0 * rec_b_2d[0][0] + f1 * rec_b_2d[1][0];
        const double cy = f0 * rec_b_2d[0][1] + f1 * rec_b_2d[1][1];
        std::array<double, 2> best = images.front();
        double best_projection = -std::numeric_limits<double>::max();
        for (const auto &q : images)
        {
            const double projection = q[0] * cx + q[1] * cy;
            if (projection > best_projection)
            {
                best_projection = projection;
                best = q;
            }
        }
        return best;
    }

    std::vector<double> average_w_lr_layer(
        const std::vector<std::array<double, 2>> &qimages) const
    {
        const int nl2 = n_layers * n_layers;
        std::vector<double> averaged(static_cast<std::size_t>(nl2), 0.0);
        for (const auto &qimg : qimages)
        {
            const auto w = eval_w_lr_layer_finite_q(qimg[0], qimg[1]);
            for (int m = 0; m < nl2; ++m)
                averaged[static_cast<std::size_t>(m)] += w[static_cast<std::size_t>(m)];
        }
        const double inv = 1.0 / static_cast<double>(qimages.size());
        for (double &value : averaged) value *= inv;
        return averaged;
    }

    double alpha_along(double qx, double qy) const
    {
        const double q2 = qx * qx + qy * qy;
        if (q2 < 1.0e-24) return 0.5 * (a_xx + a_yy);
        const double nx = qx / std::sqrt(q2);
        const double ny = qy / std::sqrt(q2);
        return nx * nx * a_xx + 2.0 * nx * ny * a_xy + ny * ny * a_yy;
    }

    // Smooth non-singular q * W_layer(q, alpha) in Ha * Bohr^-1:
    //   Vtilde_{ll'}(q) = 2*pi * s^2 * N_l * N_{l'} * exp(-q |z_l - z_{l'}|)
    //   q * W_layer(q)  = (I + (q*a / (2*pi*s^2)) * Vtilde(q))^{-1} * Vtilde(q)
    // Exact for N_L = 1: q * W = 2*pi*s^2 / (1 + a*q).
    std::vector<double> eval_q_times_w_layer(double q, double a) const
    {
        const double two_pi = 2.0 * Constants::pi;
        const double c0 = two_pi * head_scale * head_scale;
        if (n_layers == 1)
        {
            return {c0 / (1.0 + a * q)};
        }
        const int nl = n_layers;
        std::vector<double> vt(static_cast<std::size_t>(nl * nl), 0.0);
        std::vector<double> lhs(static_cast<std::size_t>(nl * nl), 0.0);
        const double gamma = q * a / c0;
        for (int i = 0; i < nl; ++i)
        {
            for (int j = 0; j < nl; ++j)
            {
                const double dz = std::abs(layer_z[static_cast<std::size_t>(i)]
                                         - layer_z[static_cast<std::size_t>(j)]);
                const double v_ij = c0 * layer_norm[static_cast<std::size_t>(i)]
                                       * layer_norm[static_cast<std::size_t>(j)]
                                       * std::exp(-q * dz);
                vt[static_cast<std::size_t>(i * nl + j)] = v_ij;
                lhs[static_cast<std::size_t>(i * nl + j)] = (i == j ? 1.0 : 0.0) + gamma * v_ij;
            }
        }
        solve_small_linear(nl, lhs, vt);
        // Symmetrize explicitly against tiny roundoff.
        for (int i = 0; i < nl; ++i)
        {
            for (int j = i + 1; j < nl; ++j)
            {
                const double avg = 0.5 * (vt[static_cast<std::size_t>(i * nl + j)]
                                        + vt[static_cast<std::size_t>(j * nl + i)]);
                vt[static_cast<std::size_t>(i * nl + j)] = avg;
                vt[static_cast<std::size_t>(j * nl + i)] = avg;
            }
        }
        return vt;
    }

    std::vector<double> eval_w_lr_layer_finite_q(double qx, double qy) const
    {
        const double q = std::hypot(qx, qy);
        const double a = alpha_along(qx, qy);
        auto qw = eval_q_times_w_layer(q, a);
        const double inv_q = 1.0 / q;
        for (double &v : qw) v *= inv_q;
        return qw;
    }

    std::vector<double> compute_voronoi_gamma_avg_layer(int n1, int n2, double &delta_ev_out) const
    {
        // Enclosing 8 reciprocal vectors of the fine (n1 x n2) sub-grid around Gamma.
        std::array<std::array<double, 2>, 8> g_env{};
        int idx = 0;
        for (int ia = -1; ia <= 1; ++ia)
        {
            for (int ib = -1; ib <= 1; ++ib)
            {
                if (ia == 0 && ib == 0) continue;
                g_env[idx][0] = rec_b_2d[0][0] * ia / static_cast<double>(n1)
                              + rec_b_2d[1][0] * ib / static_cast<double>(n2);
                g_env[idx][1] = rec_b_2d[0][1] * ia / static_cast<double>(n1)
                              + rec_b_2d[1][1] * ib / static_cast<double>(n2);
                ++idx;
            }
        }
        const double two_pi = 2.0 * Constants::pi;
        const double bz_area = std::abs(rec_b_2d[0][0] * rec_b_2d[1][1]
                                        - rec_b_2d[0][1] * rec_b_2d[1][0]);
        const double gamma_area = bz_area / static_cast<double>(n1 * n2);

        const int n_ang = 3600;
        const double dtheta = two_pi / static_cast<double>(n_ang);
        const int nl = n_layers;
        std::vector<double> w_avg(static_cast<std::size_t>(nl * nl), 0.0);

        if (nl == 1)
        {
            double w_pw_avg = 0.0;
            double delta_ha = 0.0;
            for (int ia = 0; ia < n_ang; ++ia)
            {
                const double th = dtheta * ia;
                const double nx = std::cos(th);
                const double ny = std::sin(th);
                double qmax = 1.0e10;
                for (int ig = 0; ig < 8; ++ig)
                {
                    const double denom = nx * g_env[ig][0] + ny * g_env[ig][1];
                    if (denom > 1.0e-12)
                    {
                        const double g2 = g_env[ig][0] * g_env[ig][0] + g_env[ig][1] * g_env[ig][1];
                        qmax = std::min(qmax, 0.5 * g2 / denom);
                    }
                }
                const double a = nx * nx * a_xx + 2.0 * nx * ny * a_xy + ny * ny * a_yy;
                double radial_int = 0.0;
                if (a * qmax < 1.0e-6)
                    radial_int = qmax * (1.0 - 0.5 * a * qmax + (a * qmax) * (a * qmax) / 3.0);
                else
                    radial_int = std::log(1.0 + a * qmax) / a;
                w_pw_avg += (dtheta / gamma_area) * two_pi * radial_int;
                delta_ha += (dtheta / two_pi) * radial_int;
            }
            delta_ev_out = delta_ha * Constants::ha_to_ry * Constants::ry_to_ev;
            w_avg[0] = (head_scale * head_scale) * w_pw_avg;
            return w_avg;
        }

        // 16-point Gauss-Legendre nodes & weights on [0, 1] for smooth q * W_layer(q, theta).
        static constexpr std::array<double, 16> gl_x = {
            0.005299532504175034, 0.027712488463383712, 0.06718439880608414, 0.12229779582249848,
            0.19106187779867812,  0.27099161117138630,  0.35919822461037054, 0.45249374508118130,
            0.54750625491881870,  0.64080177538962946,  0.72900838882861370, 0.80893812220132188,
            0.87770220417750152,  0.93281560119391586,  0.97228751153661629, 0.99470046749582497
        };
        static constexpr std::array<double, 16> gl_w = {
            0.013576229705877047, 0.031126761969323946, 0.047579255841246392, 0.062314485627766936,
            0.07479799440828837,  0.08457825969750127,  0.09130170752246179,  0.09472530522753425,
            0.09472530522753425,  0.09130170752246179,  0.08457825969750127,  0.07479799440828837,
            0.062314485627766936, 0.047579255841246392, 0.031126761969323946, 0.013576229705877047
        };

        for (int ia = 0; ia < n_ang; ++ia)
        {
            const double th = dtheta * ia;
            const double nx = std::cos(th);
            const double ny = std::sin(th);
            double qmax = 1.0e10;
            for (int ig = 0; ig < 8; ++ig)
            {
                const double denom = nx * g_env[ig][0] + ny * g_env[ig][1];
                if (denom > 1.0e-12)
                {
                    const double g2 = g_env[ig][0] * g_env[ig][0] + g_env[ig][1] * g_env[ig][1];
                    qmax = std::min(qmax, 0.5 * g2 / denom);
                }
            }
            const double a = nx * nx * a_xx + 2.0 * nx * ny * a_xy + ny * ny * a_yy;
            const double w_ang = (dtheta / gamma_area) * qmax;
            for (int igl = 0; igl < 16; ++igl)
            {
                const double q = qmax * gl_x[static_cast<std::size_t>(igl)];
                const double wq = w_ang * gl_w[static_cast<std::size_t>(igl)];
                const auto qw_mat = eval_q_times_w_layer(q, a);
                for (int k = 0; k < nl * nl; ++k)
                    w_avg[static_cast<std::size_t>(k)] += wq * qw_mat[static_cast<std::size_t>(k)];
            }
        }
        // Effective global monopole diagonal shift Delta_2D (eV) for diagnostics:
        // sum_{l,l'} N_l W_avg_{ll'} N_{l'} / (N_f * s^2 * A_parallel)
        double w_glob = 0.0;
        for (int i = 0; i < nl; ++i)
            for (int j = 0; j < nl; ++j)
                w_glob += layer_norm[static_cast<std::size_t>(i)]
                        * w_avg[static_cast<std::size_t>(i * nl + j)]
                        * layer_norm[static_cast<std::size_t>(j)];
        const double delta_ha = w_glob / (static_cast<double>(n1 * n2) * head_scale * head_scale * area_bohr2);
        delta_ev_out = delta_ha * Constants::ha_to_ry * Constants::ry_to_ev;
        return w_avg;
    }

    void initialize_and_subtract_coarse(
        const librpa_int::Dataset &dataset,
        const InputParameters &options,
        const TensorMap<Complex> &bare_r,
        TensorMap<Complex> &screened_r,
        const std::array<int, 3> &fine_qmesh,
        bool used_full_v_for_w,
        const std::array<int, 3> &coarse_qmesh)
    {
        if (!options.bse_2d_lr_correction)
        {
            active = false;
            return;
        }
        int rank = 0;
        MPI_Comm_rank(dataset.comm_h.comm, &rank);

        active = true;
        gamma_only = (options.bse_2d_lr_mode == "gamma_only");

        const bool alpha_isotropic_set = options.bse_2d_alpha_bohr != 0.0;
        const bool alpha_tensor_set = options.bse_2d_alpha_xx_bohr != 0.0
                                      || options.bse_2d_alpha_yy_bohr != 0.0
                                      || options.bse_2d_alpha_xy_bohr != 0.0;
        if (alpha_isotropic_set && alpha_tensor_set)
            throw std::invalid_argument(
                "bse_2d_lr_correction accepts either bse_2d_alpha_bohr or the xx/yy/xy tensor, not both");
        if (alpha_tensor_set)
        {
            if (!(options.bse_2d_alpha_xx_bohr > 0.0)
                || !(options.bse_2d_alpha_yy_bohr > 0.0)
                || !(options.bse_2d_alpha_xx_bohr * options.bse_2d_alpha_yy_bohr
                     - options.bse_2d_alpha_xy_bohr * options.bse_2d_alpha_xy_bohr > 0.0))
                throw std::invalid_argument(
                    "bse_2d_lr_correction requires positive xx/yy and a positive-definite alpha tensor");
            a_xx = options.bse_2d_alpha_xx_bohr;
            a_yy = options.bse_2d_alpha_yy_bohr;
            a_xy = options.bse_2d_alpha_xy_bohr;
        }
        else if (alpha_isotropic_set)
        {
            if (!(options.bse_2d_alpha_bohr > 0.0))
                throw std::invalid_argument(
                    "bse_2d_lr_correction requires a positive bse_2d_alpha_bohr");
            a_xx = options.bse_2d_alpha_bohr;
            a_yy = options.bse_2d_alpha_bohr;
            a_xy = 0.0;
        }
        else
        {
            throw std::invalid_argument(
                "bse_2d_lr_correction requires positive bse_2d_alpha_bohr (or xx/yy)");
        }

        head_scale = options.bse_2d_head_scale > 0.0
                         ? options.bse_2d_head_scale
                         : read_head_scale_from_file(options.input_dir);

        // Extract 2D lattice vectors from dataset.pbc.latvec (in Bohr).
        const auto &lv = dataset.pbc.latvec;
        const double a1x = lv.e11, a1y = lv.e12;
        const double a2x = lv.e21, a2y = lv.e22;
        const double det = a1x * a2y - a1y * a2x;
        area_bohr2 = std::abs(det);
        if (!(area_bohr2 > 0.0))
            throw std::runtime_error("bse_2d_lr_correction: zero in-plane cell area");
        const double two_pi = 2.0 * Constants::pi;
        rec_b_2d[0] = { two_pi * a2y / det, -two_pi * a2x / det };
        rec_b_2d[1] = {-two_pi * a1y / det,  two_pi * a1x / det };

        const int natoms = static_cast<int>(dataset.atoms.size());
        atom_xy.resize(static_cast<std::size_t>(natoms));
        atom_z.resize(static_cast<std::size_t>(natoms));
        std::vector<int> atom_nb(static_cast<std::size_t>(natoms), 0);
        std::vector<int> atom_off(static_cast<std::size_t>(natoms) + 1, 0);
        for (int iat = 0; iat < natoms; ++iat)
        {
            const auto &c = dataset.atoms.coords.at(iat);
            atom_xy[static_cast<std::size_t>(iat)] = {c.x, c.y};
            atom_z[static_cast<std::size_t>(iat)] = c.z;
            atom_nb[static_cast<std::size_t>(iat)] =
                static_cast<int>(dataset.basis_aux.get_atom_nb(iat));
            atom_off[static_cast<std::size_t>(iat) + 1] =
                atom_off[static_cast<std::size_t>(iat)] + atom_nb[static_cast<std::size_t>(iat)];
        }
        const int nabf = atom_off.back();

        // 0. Automatic vdW layer clustering along z (gap threshold = 4.2 Bohr ~ 2.22 Angstrom).
        //    Monolayer (e.g. MoS2 with Mo-S dz = 2.95 Bohr) automatically yields n_layers = 1.
        std::vector<int> z_order(static_cast<std::size_t>(natoms));
        for (int i = 0; i < natoms; ++i) z_order[static_cast<std::size_t>(i)] = i;
        std::sort(z_order.begin(), z_order.end(),
                  [&](int a, int b) { return atom_z[static_cast<std::size_t>(a)] < atom_z[static_cast<std::size_t>(b)]; });
        atom_layer.assign(static_cast<std::size_t>(natoms), 0);
        n_layers = 1;
        const double layer_gap_bohr = 4.2;
        for (int k = 1; k < natoms; ++k)
        {
            const double dz = atom_z[static_cast<std::size_t>(z_order[static_cast<std::size_t>(k)])]
                            - atom_z[static_cast<std::size_t>(z_order[static_cast<std::size_t>(k - 1)])];
            if (dz > layer_gap_bohr) ++n_layers;
            atom_layer[static_cast<std::size_t>(z_order[static_cast<std::size_t>(k)])] = n_layers - 1;
        }

        // 1. Assemble global V(q=0) = sum_R bare_r(R) across ranks.
        std::vector<int> pair_owners(static_cast<std::size_t>(natoms * natoms), 0);
        for (const auto &[iat, jmap] : bare_r)
        {
            for (const auto &[key, tensor] : jmap)
            {
                (void)tensor;
                pair_owners[static_cast<std::size_t>(iat * natoms + key.first)] = 1;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, pair_owners.data(), natoms * natoms,
                      MPI_INT, MPI_SUM, dataset.comm_h.comm);

        std::vector<double> v0(static_cast<std::size_t>(nabf) * nabf, 0.0);
        for (const auto &[iat, jmap] : bare_r)
        {
            const int r0 = atom_off[static_cast<std::size_t>(iat)];
            const int nr = atom_nb[static_cast<std::size_t>(iat)];
            for (const auto &[key, tensor] : jmap)
            {
                const int jat = key.first;
                const int c0 = atom_off[static_cast<std::size_t>(jat)];
                const int nc = atom_nb[static_cast<std::size_t>(jat)];
                const double inv_own =
                    1.0 / static_cast<double>(std::max(1, pair_owners[static_cast<std::size_t>(iat * natoms + jat)]));
                for (int i = 0; i < nr; ++i)
                    for (int j = 0; j < nc; ++j)
                        v0[static_cast<std::size_t>(r0 + i) * nabf + (c0 + j)] +=
                            inv_own * tensor(i, j).real();
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, v0.data(), nabf * nabf,
                      MPI_DOUBLE, MPI_SUM, dataset.comm_h.comm);
        for (int i = 0; i < nabf; ++i)
        {
            for (int j = i + 1; j < nabf; ++j)
            {
                const double avg = 0.5 * (v0[static_cast<std::size_t>(i) * nabf + j]
                                        + v0[static_cast<std::size_t>(j) * nabf + i]);
                v0[static_cast<std::size_t>(i) * nabf + j] = avg;
                v0[static_cast<std::size_t>(j) * nabf + i] = avg;
            }
        }

        // 2. Extract orthonormal per-layer monopole eigenvector u_l from each layer's OWN isolated
        //    V_{ll}(0) block (eliminates center-layer V_cut bias in thick slabs; identical to global
        //    power iteration when n_layers == 1).
        u_layer_atom.resize(static_cast<std::size_t>(natoms));
        layer_z.assign(static_cast<std::size_t>(n_layers), 0.0);
        layer_norm.assign(static_cast<std::size_t>(n_layers), 0.0);
        std::vector<double> layer_v0_eig(static_cast<std::size_t>(n_layers), 0.0);

        for (int l = 0; l < n_layers; ++l)
        {
            std::vector<int> layer_atoms;
            std::vector<int> layer_idx;
            for (int iat = 0; iat < natoms; ++iat)
            {
                if (atom_layer[static_cast<std::size_t>(iat)] != l) continue;
                layer_atoms.push_back(iat);
                const int off = atom_off[static_cast<std::size_t>(iat)];
                const int nb = atom_nb[static_cast<std::size_t>(iat)];
                for (int k = 0; k < nb; ++k) layer_idx.push_back(off + k);
            }
            const int n_l = static_cast<int>(layer_idx.size());
            std::vector<double> ul(static_cast<std::size_t>(n_l), 1.0 / std::sqrt(static_cast<double>(n_l)));
            std::vector<double> tmp(static_cast<std::size_t>(n_l), 0.0);
            double eig_l = 0.0;
            for (int it = 0; it < 200; ++it)
            {
                std::fill(tmp.begin(), tmp.end(), 0.0);
                for (int i = 0; i < n_l; ++i)
                {
                    const int gi = layer_idx[static_cast<std::size_t>(i)];
                    const double *row = v0.data() + static_cast<std::size_t>(gi) * nabf;
                    double s = 0.0;
                    for (int j = 0; j < n_l; ++j)
                        s += row[layer_idx[static_cast<std::size_t>(j)]] * ul[static_cast<std::size_t>(j)];
                    tmp[static_cast<std::size_t>(i)] = s;
                }
                double nrm = 0.0;
                eig_l = 0.0;
                for (int i = 0; i < n_l; ++i)
                {
                    nrm += tmp[static_cast<std::size_t>(i)] * tmp[static_cast<std::size_t>(i)];
                    eig_l += ul[static_cast<std::size_t>(i)] * tmp[static_cast<std::size_t>(i)];
                }
                nrm = std::sqrt(nrm);
                if (!(nrm > 0.0)) throw std::runtime_error("bse_2d_lr_correction: zero layer V(0) norm");
                for (int i = 0; i < n_l; ++i) ul[static_cast<std::size_t>(i)] = tmp[static_cast<std::size_t>(i)] / nrm;
            }
            double u_sum = 0.0;
            for (double v : ul) u_sum += v;
            if (u_sum < 0.0) for (double &v : ul) v = -v;

            layer_v0_eig[static_cast<std::size_t>(l)] = eig_l;
            int pos = 0;
            double z_num = 0.0, z_den = 0.0;
            for (int iat : layer_atoms)
            {
                const int nb = atom_nb[static_cast<std::size_t>(iat)];
                u_layer_atom[static_cast<std::size_t>(iat)].assign(ul.begin() + pos, ul.begin() + pos + nb);
                double w_at = 0.0;
                for (int k = 0; k < nb; ++k)
                    w_at += ul[static_cast<std::size_t>(pos + k)] * ul[static_cast<std::size_t>(pos + k)];
                z_num += w_at * atom_z[static_cast<std::size_t>(iat)];
                z_den += w_at;
                pos += nb;
            }
            layer_z[static_cast<std::size_t>(l)] = z_den > 0.0 ? (z_num / z_den) : 0.0;
        }

        // Normalize layer weights N_l so sum_l N_l^2 = 1 (for identical homostructure layers, N_l = 1/sqrt(N_L)).
        double eig_sum = 0.0;
        for (double e : layer_v0_eig) eig_sum += std::max(0.0, e);
        for (int l = 0; l < n_layers; ++l)
            layer_norm[static_cast<std::size_t>(l)] =
                std::sqrt(std::max(0.0, layer_v0_eig[static_cast<std::size_t>(l)]) / eig_sum);

        // 3. Build coarse q-grid and project W_coarse(q_c) onto the N_L x N_L layer-monopole basis.
        //    The coarse grid is the BvK period of W(R), which can be coarser than
        //    the SCF k grid when W was built by the built-in chi0 path.
        if (coarse_qmesh[0] <= 0 || coarse_qmesh[1] <= 0 || coarse_qmesh[2] <= 0)
            throw std::runtime_error("bse_2d_lr_correction: coarse q mesh must be positive");
        const int nc1 = coarse_qmesh[0];
        const int nc2 = coarse_qmesh[1];
        const int nc3 = coarse_qmesh[2];
        const int nc_tot = nc1 * nc2 * nc3;

        std::vector<int> w_owners(static_cast<std::size_t>(natoms * natoms), 0);
        for (const auto &[iat, jmap] : screened_r)
            for (const auto &[key, tensor] : jmap)
                w_owners[static_cast<std::size_t>(iat * natoms + key.first)] = 1;
        MPI_Allreduce(MPI_IN_PLACE, w_owners.data(), natoms * natoms,
                      MPI_INT, MPI_SUM, dataset.comm_h.comm);

        struct PairRProj { int iat; int jat; int li; int lj; Cell r; Complex val; };
        std::vector<PairRProj> local_projs;
        for (const auto &[iat, jmap] : screened_r)
        {
            const auto &ui = u_layer_atom[static_cast<std::size_t>(iat)];
            const int li = atom_layer[static_cast<std::size_t>(iat)];
            for (const auto &[key, tensor] : jmap)
            {
                const int jat = key.first;
                const auto &uj = u_layer_atom[static_cast<std::size_t>(jat)];
                const int lj = atom_layer[static_cast<std::size_t>(jat)];
                const double inv_own =
                    1.0 / static_cast<double>(std::max(1, w_owners[static_cast<std::size_t>(iat * natoms + jat)]));
                Complex s{0.0, 0.0};
                for (std::size_t i = 0; i < ui.size(); ++i)
                    for (std::size_t j = 0; j < uj.size(); ++j)
                        s += ui[i] * tensor(i, j) * uj[j];
                local_projs.push_back({iat, jat, li, lj, key.second, s * inv_own});
            }
        }

        const int nl2 = n_layers * n_layers;
        struct CoarseQInfo {
            double qf0, qf1, qf2;
            double qx, qy, qabs;
            std::vector<std::array<double, 2>> q_images;
            std::vector<double> w_coarse;
            std::vector<double> w_lr;
            std::vector<double> w_sub;
        };
        std::vector<CoarseQInfo> qlist;
        qlist.reserve(static_cast<std::size_t>(nc_tot));
        std::vector<double> w_coarse_all(static_cast<std::size_t>(nc_tot * nl2), 0.0);
        std::vector<double> projection_norm_all(static_cast<std::size_t>(nc_tot * nl2), 0.0);

        // Tie-averaged atom phases shrink the projected monopole amplitude at
        // zone-boundary q-points.  The weight |u_i|^2 |u_j|^2 |<phase_ij>|^2
        // is the fraction of each atom-pair projector retained by the average;
        // dividing the projection by its sum restores the normalization.
        struct AtomPairPhase
        {
            int li, lj;
            double dx, dy;
            double weight;
        };
        std::vector<double> atom_u_weight(static_cast<std::size_t>(natoms), 0.0);
        for (int iat = 0; iat < natoms; ++iat)
        {
            for (double v : u_layer_atom[static_cast<std::size_t>(iat)])
                atom_u_weight[static_cast<std::size_t>(iat)] += v * v;
        }
        std::vector<AtomPairPhase> atom_pair_phases;
        atom_pair_phases.reserve(static_cast<std::size_t>(natoms * natoms));
        for (int iat = 0; iat < natoms; ++iat)
            for (int jat = 0; jat < natoms; ++jat)
                atom_pair_phases.push_back({
                    atom_layer[static_cast<std::size_t>(iat)],
                    atom_layer[static_cast<std::size_t>(jat)],
                    atom_xy[static_cast<std::size_t>(iat)][0] - atom_xy[static_cast<std::size_t>(jat)][0],
                    atom_xy[static_cast<std::size_t>(iat)][1] - atom_xy[static_cast<std::size_t>(jat)][1],
                    atom_u_weight[static_cast<std::size_t>(iat)] * atom_u_weight[static_cast<std::size_t>(jat)]});

        int iq = 0;
        for (int i1 = 0; i1 < nc1; ++i1)
        {
            for (int i2 = 0; i2 < nc2; ++i2)
            {
                for (int i3 = 0; i3 < nc3; ++i3)
                {
                    const double qf0 = static_cast<double>(i1) / static_cast<double>(nc1);
                    const double qf1 = static_cast<double>(i2) / static_cast<double>(nc2);
                    const double qf2 = static_cast<double>(i3) / static_cast<double>(nc3);
                    const auto qimages = fold_q_ws_2d_images(qf0, qf1);
                    const auto &qws = qimages.front();
                    const double qabs = std::hypot(qws[0], qws[1]);

                    std::vector<Complex> acc(static_cast<std::size_t>(nl2), Complex{0.0, 0.0});
                    for (const auto &p : local_projs)
                    {
                        const double arg_r = two_pi * (qf0 * p.r[0] + qf1 * p.r[1] + qf2 * p.r[2]);
                        const double dx = atom_xy[static_cast<std::size_t>(p.iat)][0]
                                        - atom_xy[static_cast<std::size_t>(p.jat)][0];
                        const double dy = atom_xy[static_cast<std::size_t>(p.iat)][1]
                                        - atom_xy[static_cast<std::size_t>(p.jat)][1];
                        Complex phase_sum{0.0, 0.0};
                        for (const auto &qimg : qimages)
                            phase_sum += std::polar(1.0, -(qimg[0] * dx + qimg[1] * dy));
                        phase_sum /= static_cast<double>(qimages.size());
                        acc[static_cast<std::size_t>(p.li * n_layers + p.lj)] +=
                            std::polar(1.0, arg_r) * phase_sum * p.val;
                    }
                    for (int k = 0; k < nl2; ++k)
                        w_coarse_all[static_cast<std::size_t>(iq * nl2 + k)] = acc[static_cast<std::size_t>(k)].real();

                    std::vector<double> projection_norm(static_cast<std::size_t>(nl2), 0.0);
                    for (const auto &pair : atom_pair_phases)
                    {
                        Complex phase_sum{0.0, 0.0};
                        for (const auto &qimg : qimages)
                            phase_sum += std::polar(1.0, -(qimg[0] * pair.dx + qimg[1] * pair.dy));
                        phase_sum /= static_cast<double>(qimages.size());
                        projection_norm[static_cast<std::size_t>(pair.li * n_layers + pair.lj)] +=
                            pair.weight * (phase_sum.real() * phase_sum.real()
                                           + phase_sum.imag() * phase_sum.imag());
                    }
                    for (int k = 0; k < nl2; ++k)
                        projection_norm_all[static_cast<std::size_t>(iq * nl2 + k)] =
                            projection_norm[static_cast<std::size_t>(k)];

                    qlist.push_back({qf0, qf1, qf2, qws[0], qws[1], qabs, qimages,
                                     std::vector<double>(static_cast<std::size_t>(nl2), 0.0),
                                     std::vector<double>(static_cast<std::size_t>(nl2), 0.0),
                                     std::vector<double>(static_cast<std::size_t>(nl2), 0.0)});
                    ++iq;
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, w_coarse_all.data(), nc_tot * nl2,
                      MPI_DOUBLE, MPI_SUM, dataset.comm_h.comm);

        double q_min_nz = std::numeric_limits<double>::max();
        for (int k = 0; k < nc_tot; ++k)
        {
            auto &qi = qlist[static_cast<std::size_t>(k)];
            for (int m = 0; m < nl2; ++m)
            {
                const double norm = projection_norm_all[static_cast<std::size_t>(k * nl2 + m)];
                qi.w_coarse[static_cast<std::size_t>(m)] =
                    norm > 1.0e-14
                        ? w_coarse_all[static_cast<std::size_t>(k * nl2 + m)] / norm
                        : w_coarse_all[static_cast<std::size_t>(k * nl2 + m)];
            }
            if (qi.qabs > 1.0e-10)
            {
                q_min_nz = std::min(q_min_nz, qi.qabs);
                qi.w_lr = average_w_lr_layer(qi.q_images);
            }
        }

        // Estimate smooth short-range residual matrix w_SR(0)_{ll'} from the first nonzero shell.
        std::vector<double> w_sr_gamma_est(static_cast<std::size_t>(nl2), 0.0);
        int w_sr_shell_cnt = 0;
        for (const auto &qi : qlist)
        {
            if (qi.qabs > 1.0e-10 && qi.qabs <= 1.05 * q_min_nz)
            {
                for (int m = 0; m < nl2; ++m)
                    w_sr_gamma_est[static_cast<std::size_t>(m)] +=
                        (qi.w_coarse[static_cast<std::size_t>(m)] - qi.w_lr[static_cast<std::size_t>(m)]);
                ++w_sr_shell_cnt;
            }
        }
        if (w_sr_shell_cnt > 0)
            for (double &v : w_sr_gamma_est) v /= static_cast<double>(w_sr_shell_cnt);

        for (auto &qi : qlist)
        {
            for (int m = 0; m < nl2; ++m)
            {
                if (used_full_v_for_w)
                {
                    if (qi.qabs <= 1.0e-10)
                        qi.w_sub[static_cast<std::size_t>(m)] =
                            qi.w_coarse[static_cast<std::size_t>(m)] - w_sr_gamma_est[static_cast<std::size_t>(m)];
                    else
                        qi.w_sub[static_cast<std::size_t>(m)] =
                            gamma_only ? 0.0 : qi.w_lr[static_cast<std::size_t>(m)];
                }
                else
                {
                    if (qi.qabs <= 1.0e-10)
                        qi.w_sub[static_cast<std::size_t>(m)] = qi.w_coarse[static_cast<std::size_t>(m)];
                    else
                        qi.w_sub[static_cast<std::size_t>(m)] =
                            gamma_only ? 0.0 : qi.w_coarse[static_cast<std::size_t>(m)];
                }
            }
        }

        // Compute fine-grid Voronoi Gamma-cell average N_L x N_L matrix.
        const int nf1 = fine_qmesh[0] > 0 ? fine_qmesh[0] : nc1;
        const int nf2 = fine_qmesh[1] > 0 ? fine_qmesh[1] : nc2;
        double delta_coarse_ev = 0.0;
        const auto w_lr_coarse_gamma = compute_voronoi_gamma_avg_layer(nc1, nc2, delta_coarse_ev);
        w_lr_fine_gamma_mat = compute_voronoi_gamma_avg_layer(nf1, nf2, delta_2d_fine_ev);

        if (rank == 0)
        {
            std::cout << std::endl
                      << "=== 2D Long-Range Screened Coulomb Separation (Rank-N_L Layer-Resolved) ===" << std::endl
                      << std::fixed << std::setprecision(6)
                      << "  n_layers: " << n_layers
                      << ", mode: " << (gamma_only ? "gamma_only" : "full")
                      << ", W_bare_source: " << (used_full_v_for_w ? "V_full (2D Ewald)" : "V_cut (fallback)") << std::endl
                      << "  in-plane area (Bohr^2): " << area_bohr2 << std::endl
                      << "  head_scale s: " << head_scale << " (s^2 = " << head_scale * head_scale << ")" << std::endl
                      << "  alpha_2D tensor (a_xx, a_yy, a_xy) [Bohr]: ("
                      << a_xx << ", " << a_yy << ", " << a_xy << ")" << std::endl
                      << "  coarse mesh: " << nc1 << "x" << nc2 << "x" << nc3
                      << ", fine mesh: " << nf1 << "x" << nf2 << std::endl;
            for (int l = 0; l < n_layers; ++l)
                std::cout << "  layer " << l << ": z=" << layer_z[static_cast<std::size_t>(l)]
                          << " Bohr, N_l=" << layer_norm[static_cast<std::size_t>(l)]
                          << ", V_ll(0)_max=" << layer_v0_eig[static_cast<std::size_t>(l)] << " Ha" << std::endl;
            std::cout << "  W_LR_2D Voronoi Gamma avg [0,0] (coarse " << nc1 << "x" << nc2 << "): "
                      << w_lr_coarse_gamma[0] << " Ha (Delta_2D = " << delta_coarse_ev << " eV)" << std::endl
                      << "  W_LR_2D Voronoi Gamma avg [0,0] (fine   " << nf1 << "x" << nf2 << "): "
                      << w_lr_fine_gamma_mat[0] << " Ha (Delta_2D = " << delta_2d_fine_ev << " eV)" << std::endl
                      << "  First-shell diagnostics (q [Bohr^-1], pair (0,0) and (0,N_L-1)):" << std::endl;
            std::vector<std::size_t> order(qlist.size());
            for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
            std::sort(order.begin(), order.end(),
                      [&](std::size_t a, std::size_t b) { return qlist[a].qabs < qlist[b].qabs; });
            int printed = 0;
            double last_q = -1.0;
            const int last_l = n_layers - 1;
            for (std::size_t idx_q : order)
            {
                const auto &qi = qlist[idx_q];
                if (qi.qabs <= 1.0e-10) continue;
                if (std::abs(qi.qabs - last_q) < 1.0e-6) continue;
                last_q = qi.qabs;
                std::cout << "    q=" << qi.qabs
                          << "  [0,0]: w_c=" << qi.w_coarse[0]
                          << " w_LR=" << qi.w_lr[0]
                          << " ratio=" << (qi.w_lr[0] > 0.0 ? qi.w_coarse[0] / qi.w_lr[0] : 0.0)
                          << " w_SR=" << (qi.w_coarse[0] - qi.w_lr[0]);
                if (n_layers > 1)
                {
                    const int m0n = last_l;
                    std::cout << "  |  [0," << last_l << "]: w_c=" << qi.w_coarse[static_cast<std::size_t>(m0n)]
                              << " w_LR=" << qi.w_lr[static_cast<std::size_t>(m0n)]
                              << " w_SR=" << (qi.w_coarse[static_cast<std::size_t>(m0n)] - qi.w_lr[static_cast<std::size_t>(m0n)]);
                }
                std::cout << std::endl;
                if (++printed >= 6) break;
            }
            std::cout << "===========================================================================" << std::endl << std::endl;
        }

        // 4. Subtract coarse W_sub(R) in layer-resolved monopole basis.
        const double inv_nc = 1.0 / static_cast<double>(nc_tot);
        for (auto &[iat, jmap] : screened_r)
        {
            const auto &ui = u_layer_atom[static_cast<std::size_t>(iat)];
            const int li = atom_layer[static_cast<std::size_t>(iat)];
            for (auto &[key, tensor] : jmap)
            {
                const int jat = key.first;
                const Cell &r = key.second;
                const auto &uj = u_layer_atom[static_cast<std::size_t>(jat)];
                const int lj = atom_layer[static_cast<std::size_t>(jat)];
                const int m_idx = li * n_layers + lj;
                const double dx = atom_xy[static_cast<std::size_t>(iat)][0]
                                - atom_xy[static_cast<std::size_t>(jat)][0];
                const double dy = atom_xy[static_cast<std::size_t>(iat)][1]
                                - atom_xy[static_cast<std::size_t>(jat)][1];
                Complex c_sub{0.0, 0.0};
                for (const auto &qi : qlist)
                {
                    const double arg_r = -two_pi * (qi.qf0 * r[0] + qi.qf1 * r[1] + qi.qf2 * r[2]);
                    Complex orbital_sub{0.0, 0.0};
                    if (used_full_v_for_w && qi.qabs > 1.0e-10 && !gamma_only)
                    {
                        for (const auto &qimg : qi.q_images)
                        {
                            const auto w_lr = eval_w_lr_layer_finite_q(qimg[0], qimg[1]);
                            orbital_sub += std::polar(w_lr[static_cast<std::size_t>(m_idx)],
                                                      qimg[0] * dx + qimg[1] * dy);
                        }
                        orbital_sub /= static_cast<double>(qi.q_images.size());
                    }
                    else
                    {
                        const double ws = qi.w_sub[static_cast<std::size_t>(m_idx)];
                        if (ws == 0.0) continue;
                        Complex phase_sum{0.0, 0.0};
                        for (const auto &qimg : qi.q_images)
                            phase_sum += std::polar(1.0, qimg[0] * dx + qimg[1] * dy);
                        orbital_sub = ws * phase_sum / static_cast<double>(qi.q_images.size());
                    }
                    c_sub += std::polar(1.0, arg_r) * orbital_sub;
                }
                c_sub *= inv_nc;
                for (std::size_t i = 0; i < ui.size(); ++i)
                    for (std::size_t j = 0; j < uj.size(); ++j)
                        tensor(i, j) -= c_sub * (ui[i] * uj[j]);
            }
        }
    }

    void add_fine_lr_to_w_pair(
        int iatom, int jatom, const KPoint &qfrac,
        RI::Tensor<Complex> &w_pair) const
    {
        if (!active) return;
        const auto qimages = fold_q_ws_2d_images(qfrac[0], qfrac[1]);
        const auto &qws = qimages.front();
        const double qabs = std::hypot(qws[0], qws[1]);
        const int li = atom_layer[static_cast<std::size_t>(iatom)];
        const int lj = atom_layer[static_cast<std::size_t>(jatom)];
        const int m_idx = li * n_layers + lj;

        const double dx = atom_xy[static_cast<std::size_t>(iatom)][0]
                        - atom_xy[static_cast<std::size_t>(jatom)][0];
        const double dy = atom_xy[static_cast<std::size_t>(iatom)][1]
                        - atom_xy[static_cast<std::size_t>(jatom)][1];

        Complex coeff{0.0, 0.0};
        if (qabs <= 1.0e-10)
        {
            coeff = w_lr_fine_gamma_mat[static_cast<std::size_t>(m_idx)];
        }
        else if (!gamma_only)
        {
            for (const auto &qimg : qimages)
            {
                const auto w_mat = eval_w_lr_layer_finite_q(qimg[0], qimg[1]);
                coeff += std::polar(w_mat[static_cast<std::size_t>(m_idx)],
                                    qimg[0] * dx + qimg[1] * dy);
            }
            coeff /= static_cast<double>(qimages.size());
        }
        else
        {
            return;
        }

        const auto &ui = u_layer_atom[static_cast<std::size_t>(iatom)];
        const auto &uj = u_layer_atom[static_cast<std::size_t>(jatom)];
        if (w_pair.empty())
            w_pair = RI::Tensor<Complex>({ui.size(), uj.size()});
        for (std::size_t i = 0; i < ui.size(); ++i)
        {
            const Complex ci = coeff * ui[i];
            for (std::size_t j = 0; j < uj.size(); ++j)
                w_pair(i, j) += ci * uj[j];
        }
    }
};

} // namespace libbse
