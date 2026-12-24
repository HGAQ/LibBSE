#include "bse/molecular_lri.h"
#include "interface/librpa_api.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
using libbse::Complex;
using Blocks = libbse::TensorMap<Complex>;

// One translated, asymmetric RI block on a shuffled, shifted k mesh.
// The complex phases distinguish the two orientations of a pair product.
constexpr int nk = 4;
constexpr double x[nk]{0.375, -0.125, 0.125, -0.375};
constexpr double coeff[2][2]{{0.21, 0.63}, {-0.42, 0.95}};
constexpr double tau = 2 * libbse::Constants::pi;

Complex orbital(int k, int band, int i)
{
    const double a = 0.35 + k * 0.17;
    if (i == 0) return band == 0 ? std::cos(a) : -std::sin(a);
    return std::polar(band == 0 ? std::sin(a) : std::cos(a), 0.42 * k);
}

Complex product(int k, int m, int l, int n)
{
    Complex value{};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            value += coeff[i][j] * (
                std::conj(orbital(k,m,i)) * orbital(l,n,j) * std::polar(1., tau*x[l])
              + std::conj(orbital(k,m,j)) * orbital(l,n,i) * std::polar(1., -tau*x[k]));
    return value;
}

int shifted(int k, double q)
{
    for (int l = 0; l < nk; ++l)
        if (std::abs(std::remainder(x[l] - x[k] - q, 1.)) < 1.e-12) return l;
    throw std::runtime_error("missing reference k point");
}

Blocks interaction(double onsite, double neighbor)
{
    Blocks out;
    for (int r : {-1, 0, 1})
    {
        RI::Tensor<Complex> t({1, 1});
        t(0,0) = r == 0 ? onsite : neighbor;
        out[0][{0, {r,0,0}}] = t;
    }
    return out;
}

using Scope = libbse::MolecularLri::MomentumScope;
void check(librpa_int::Dataset &ds, double q, bool interpolate = false,
           Scope scope = Scope::single)
{
    libbse::InputParameters options;
    options.output_dir.clear();
    options.nocc = options.nvirt = 1;
    options.bse_q = {q, 0, 0};
    options.bse_ri_batch_blocks = 3;
    options.bse_w_boundary_average = interpolate;
    libbse::QuasiparticleBands qp;
    qp.nk = nk;
    qp.nbands = 2;
    libbse::MolecularLri lri(ds, options, qp, scope,
                             libbse::MolecularLri::InputSource::tensor_maps);
    int ranks = 0;
    MPI_Comm_size(ds.comm_h.comm, &ranks);
    if (ranks <= nk && !lri.uses_shared_kernel())
        throw std::runtime_error("complete mesh did not share transformed coefficients");
    if (lri.shares_interactions() || lri.transforms_real_coefficients())
        throw std::runtime_error("tensor input was replaced by a dataset store");
    if (lri.uses_shared_kernel() && !lri.shares_screened_cells())
        throw std::runtime_error("static W(R) was not shared");
    Blocks cs, vs = interaction(2., 0.3), ws = interaction(1., 0.2);
    if (!interpolate && scope == Scope::all)
    {
        // Two equivalent cells must add to the original onsite value,
        // even when different threads copy the blocks to a shared store.
        for (Blocks *blocks : {&vs, &ws})
        {
            RI::Tensor<Complex> image({1, 1});
            image(0,0) = .25;
            blocks->at(0).at({0, {0,0,0}})(0,0) -= image(0,0);
            (*blocks)[0][{0, {nk,0,0}}] = image;
        }
    }
    if (interpolate)
    {
        // Coarse W(0)=1.4, W(1/2)=0.6. The two-cell inverse transform has
        // a single Nyquist image. Averaging its phase recovers W(+/-1/4)=1.
        lri.set_screened_period({2,1,1});
        ws[0].erase({0, {-1,0,0}});
        ws[0].at({0, {1,0,0}})(0,0) = 0.4;
    }
    RI::Tensor<Complex> t({1,2,2});
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            t(0,i,j) = coeff[i][j];
    cs[0][{0,{1,0,0}}] = t;
    // A writer may be the only node rank holding a row.
    if (lri.shares_screened_cells() && !lri.owns_cell_row(0)) ws.clear();
    if (lri.uses_shared_kernel() && !lri.owns_cell_row(0)) vs.clear();
    if (lri.shares_screened_cells() && interpolate && scope == Scope::all)
    {
        ws.clear();
        lri.initialize(cs, vs, ws, [](libbse::ScreenedCellStore &cells) {
            const Complex w[] = {1., .4};
            for (int r = 0; r < 2; ++r)
                if (r % cells.node_size() == cells.node_rank())
                    cells.store_rows({r, 0, 0}, 0, 1, w + r);
        });
    }
    else lri.initialize(cs, vs, ws);

    if (lri.uses_shared_kernel() && !lri.shares_bare_cells())
        throw std::runtime_error("tensor input did not share V(R)");
    auto verify = [&](double q) {
        librpa_int::ArrayDesc desc(ds.blacs_h);
        if (desc.init(nk,nk,1,1,0,0)) throw std::runtime_error("descriptor failed");
        std::vector<Complex> xa(static_cast<std::size_t>(desc.lld()) * desc.n_loc());
        auto xb = xa, da = xa, db = xa;
        // LibBSE's matrix output is in Ry. Compare in the input unit (Ha).
        lri.add_hartree_a(xa, desc, 0.5);
        lri.add_hartree_b(xb, desc, 0.5);
        lri.add_screened_a(da, desc, 0.5);
        lri.add_screened_b(db, desc, 0.5);
        const double v = 2. + 0.6 * std::cos(tau*q);
        auto w = [](double p) { return 1. + 0.4 * std::cos(tau*p); };
        for (int col = 0; col < desc.n_loc(); ++col)
            for (int row = 0; row < desc.m_loc(); ++row)
            {
                const int k = desc.indx_l2g_r(row), l = desc.indx_l2g_c(col);
                const int a = shifted(k,q), b = shifted(l,q), d = shifted(l,-q);
                const auto idx = row + col * desc.lld();
                auto expect = [&](const char *name, Complex actual, Complex ref) {
                    if (!(std::abs(actual - ref/double(nk)) < 1.e-11))
                    {
                        std::cerr << name << " Q=" << q << " k,l=" << k << ',' << l
                                  << " got " << actual << " expected " << ref/double(nk) << '\n';
                        throw std::runtime_error("finite-Q RI matrix mismatch");
                    }
                };
                const auto p = std::conj(product(k,0,a,1));
                expect("XA", xa[idx], p * v * product(l,0,b,1));
                expect("XB", xb[idx], p * v * std::conj(product(l,0,d,1)));
                expect("DA", da[idx], std::conj(product(k,0,l,0)) * w(x[l]-x[k]) * product(a,1,b,1));
                expect("DB", db[idx], std::conj(product(l,0,a,1) * product(k,0,d,1)) * w(x[a]-x[l]));
            }
    };
    verify(q);
    if (scope == Scope::paired)
    {
        lri.set_momentum({-q, 0, 0});
        verify(-q);
        try { lri.set_momentum({0., 0, 0}); }
        catch (const std::invalid_argument &) { verify(-q); return; }
        throw std::runtime_error("paired mode accepted an unrelated Q");
    }
    if (scope == Scope::all)
    {
        for (double next : {0.25, -0.25, 0.5, 1.25, 0.})
        {
            lri.set_momentum({next, 0, 0});
            verify(next);
        }
        try { lri.set_momentum({1./3, 0, 0}); }
        catch (const std::invalid_argument &) { verify(0.); return; }
        throw std::runtime_error("scan accepted incommensurate Q");
    }
    try { lri.set_momentum({0., 0, 0}); }
    catch (const std::logic_error &) { return; }
    throw std::runtime_error("single-momentum state allowed a scan");
}

void check_coulomb_mesh()
{
    librpa_int::Dataset ds(MPI_COMM_WORLD);
    ds.basis_aux = librpa_int::AtomicBasis(std::vector<std::size_t>{1, 1});
    ds.pbc.set_latvec({8.,0.,0.,0.,8.,0.,0.,0.,8.});
    ds.pbc.set_period(4, 1, 1);
    const librpa_int::Vector3_Order<double> plus(.25/8., 0., 0.), minus(-.25/8., 0., 0.);
    ds.pbc.map_irk_ks[plus] = {plus, minus};
    const Complex a(2.), b(.2, .4);
    const std::vector<libbse::CoulombBlockView> v{
        {0, 0, plus, 1, 1, &a}, {0, 1, plus, 1, 1, &b}, {1, 1, plus, 1, 1, &a}};
    for (double q : {.25, -.25})
    {
        const auto result = LibRPA_API::build_bare_coulomb_q(ds, v, {q, 0., 0.});
        const Complex off = q > 0 ? b : std::conj(b);
        if (result != std::vector<Complex>{a, off, std::conj(off), a})
            throw std::runtime_error("complex bare Coulomb star or reverse pair is incorrect");
    }
    if (!LibRPA_API::build_bare_coulomb_q(ds, v, {.125, 0., 0.}).empty())
        throw std::runtime_error("off-mesh Q must interpolate V(R)");
    const librpa_int::Vector3_Order<double> zero(0., 0., 0.);
    ds.pbc.map_irk_ks[zero] = {zero};
    auto gamma = v;
    for (auto &block : gamma) block.coulomb_q = zero;
    if (LibRPA_API::build_bare_coulomb_gamma(ds, gamma)
        != std::vector<Complex>{a, b.real(), b.real(), a})
        throw std::runtime_error("Gamma Coulomb must retain the real part");
}

void run()
{
    check_coulomb_mesh();
    librpa_int::Dataset ds(MPI_COMM_WORLD);
    ds.atoms.types[0] = 1;
    ds.atoms.coords[0] = librpa_int::coord_t(0,0,0);
    ds.basis_aux = librpa_int::AtomicBasis(std::vector<std::size_t>{1});
    ds.basis_wfc = librpa_int::AtomicBasis(std::vector<std::size_t>{2});
    ds.pbc.set_latvec({8.,0.,0.,0.,8.,0.,0.,0.,8.});
    ds.pbc.set_period(nk,1,1);
    ds.mf_band = librpa_int::MeanField(1,nk,2,2);
    for (int k = 0; k < nk; ++k)
    {
        ds.kfrac_band_list.emplace_back(x[k],0,0);
        auto &u = ds.mf_band.get_eigenvectors()[0][0][k];
        u.create(2,2);
        for (int m = 0; m < 2; ++m)
            for (int i = 0; i < 2; ++i)
                u(m,i) = orbital(k,m,i);
    }
    for (double q : {0., 0.25, -0.25, 0.5, 1.25}) check(ds, q);
    check(ds, 0.25, true);
    check(ds, 0., false, Scope::all);
    check(ds, -0.25, true, Scope::all);
    check(ds, 0.25, true, Scope::paired);
    try { check(ds, 1./3); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("incommensurate Q was accepted");
}
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    LibRPA_API::initialize();
    try { run(); }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    LibRPA_API::finalize();
    MPI_Finalize();
}
