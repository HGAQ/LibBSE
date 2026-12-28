"""Independent scalar NAO checks on small synthetic files and skew grids."""

import itertools
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from abacus_fixture import write_full_bse
from exciview.analysis import nto
from exciview.analysis.conditional import compute_conditional_density, load_conditional_state
from exciview.analysis.volumetric import sum_abacus_average_density
from exciview.data import ExcitonState
from exciview.io.abacus import AbacusCubeProvider
from exciview.io.abacus_binding import validate_nao_binding
from exciview.io.abacus_nao import BOHR, NaoProvider, _spline, harmonics, read_orb, read_stru
from exciview.io.cube_tools import read_cube_grid_fast, write_bvk_cube
from exciview.results import sha256_file
from test_conditional import _coefficients, _state


ORB = """Element Si
Radius Cutoff(a.u.) 2.5
Lmax 2
Number of Sorbital--> 2
Number of Porbital--> 1
Number of Dorbital--> 1
Mesh 6
dr 0.5
Type L N
0 0 0
1 .8 .6 .4 .2 .1
Type L N
0 0 1
1 .7 .2 -.1 -.2 -.15
Type L N
0 1 0
0 .2 .4 .6 .8 1
Type L N
0 2 0
0 .2 .4 .6 .8 1
"""

STRU = """ATOMIC_SPECIES
Si 28 Si.upf
NUMERICAL_ORBITAL
Si.orb
LATTICE_CONSTANT
2
LATTICE_VECTORS
1.4 0 0
1.1 1.2 0
0 .25 1.2
ATOMIC_POSITIONS
Direct
Si
0
1
1.1 -.2 0 m 0 1 0
"""


class RadialAngular(unittest.TestCase):
    def test_cubic_and_end_conditions(self):
        r = np.linspace(0, 1, 31)
        y = np.linspace(0, 1, 5)
        f, df = _spline(3*y**2-2*y**3, .25, False, r)
        np.testing.assert_allclose(f, 3*r**2-2*r**3, atol=1e-15)
        np.testing.assert_allclose(df, 6*r-6*r**2, atol=1e-15)
        f, df = _spline(2*y+1, .25, True, r)
        np.testing.assert_allclose(f, 2*r+1)
        np.testing.assert_allclose(df, 2.)

    def test_padded_mesh_and_slopes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"Si.orb"
            path.write_text(ORB)
            basis = read_orb(path, .01)
            self.assertEqual((basis.rcut, basis.psi.shape), (3., (310, 4)))
            r = np.arange(7)*.5
            y = np.array([0, .2, .4, .6, .8, 1, 0])
            y /= np.sqrt(np.dot([1, 4, 2, 4, 2, 4, 1], (y*r)**2)/6)
            for col in (2, 3):
                np.testing.assert_allclose(basis.psi[0:301:50, col], y, atol=1e-15)
                # Independent dense system for the seven knot curvatures.
                a = np.diag([2., 4, 4, 4, 4, 4, 2])+np.eye(7, k=1)+np.eye(7, k=-1)
                b = np.r_[y[1], np.diff(y, 2), y[-2]]*24
                if col == 2:
                    a[0, 1] = a[-1, -2] = b[0] = b[-1] = 0
                d = np.linalg.solve(a, b)
                u = .004/.5
                ref = u*y[-2]+((u**3-u)*d[-2]+((1-u)**3-(1-u))*d[-1])/24
                self.assertAlmostEqual(basis.radial(np.array([2.996]))[0, col], ref, places=12)
                self.assertNotAlmostEqual(.4*basis.psi[299, col], ref, places=8)
                self.assertNotEqual(basis.dpsi[301, col], 0)
            self.assertNotEqual(basis.dpsi[300, 2], 0)
            np.testing.assert_array_equal(basis.psi[300:], 0)
            np.testing.assert_array_equal(basis.radial(np.array([3.001])), 0)
            for wrong in (ORB.replace("0 1 0", "0 0 1"), ORB.replace("Mesh 6", "Mesh 5"),
                          ORB.replace("Lmax 2", "Lmax 5"), ORB.replace(".8 1", "nan 1")):
                path.write_text(wrong)
                with self.assertRaises(ValueError):
                    read_orb(path)

    def test_reduced_basis_with_unused_tables(self):
        reduced = ORB.replace("Sorbital--> 2", "Sorbital--> 1").replace("Dorbital--> 1", "Dorbital--> 0")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"Si.orb"
            path.write_text(ORB)
            full = read_orb(path)
            for lmax in (1, 2):
                path.write_text(reduced.replace("Lmax 2", f"Lmax {lmax}"))
                basis = read_orb(path)
                self.assertEqual(basis.size, 4)
                np.testing.assert_array_equal(basis.psi, full.psi[:, [0, 2]])
            for wrong in (reduced.replace("0 1 0", "0 1 1"),  # missing required p
                          reduced.replace("0 2 0", "0 0 1"),  # duplicate unused s
                          reduced.replace("orbital--> 1", "orbital--> 0"),
                          reduced.replace("0 2 0", "0 -1 0"),
                          reduced.replace("0 2 0", "0 2 -1"), reduced.rstrip()[:-1]):
                path.write_text(wrong)
                with self.assertRaises(ValueError):
                    read_orb(path)

    def test_real_harmonics_against_legendre(self):
        xyz = np.random.default_rng(17).normal(size=(29, 3))
        xyz /= np.linalg.norm(xyz, axis=1)[:, None]
        h = harmonics(xyz, 4)
        phi = np.arctan2(xyz[:, 1], xyz[:, 0])
        z = xyz[:, 2]
        for l in range(5):
            ref = []
            for m in range(l+1):
                norm = math.sqrt((2*l+1)*math.factorial(l-m)/(4*np.pi*math.factorial(l+m)))
                p = np.polynomial.Legendre.basis(l).deriv(m)(z)*(-np.sqrt(1-z**2))**m
                if m:
                    ref.extend([np.sqrt(2)*norm*p*f(m*phi) for f in (np.cos, np.sin)])
                else:
                    ref.append(norm*p)
            block = h[:, l*l:(l+1)**2]
            np.testing.assert_allclose(block, np.array(ref).T, atol=2e-14)
            np.testing.assert_allclose((block**2).sum(1), (2*l+1)/(4*np.pi))
        origin = harmonics(np.zeros((1, 3)), 4)[0]
        self.assertAlmostEqual(origin[4], -math.sqrt(5/(16*np.pi)))
        self.assertAlmostEqual(origin[7], -math.sqrt(15/(16*np.pi)))
        self.assertFalse(origin[1:4].any())
        with self.assertRaises(ValueError):
            harmonics(xyz, 5)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stru = self.root/"STRU"
        self.stru.write_text(STRU)
        self.orb = self.root/"Si.orb"
        self.orb.write_text(ORB)
        self.cell = read_stru(self.stru)[1]
        rng = np.random.default_rng(628)
        self.c = np.linalg.qr(rng.normal(size=(3, 10, 4))+1j*rng.normal(size=(3, 10, 4)))[0]
        self.ks = self.root/"KS_eigenvector_0.txt"
        self.bands = self.root/"band_out"
        self.blocks = []
        band = "3\n1\n4\n10\n0\n"
        for i, c in enumerate(self.c, 1):
            self.blocks.append(f"{i}\n"+"".join(f"{v.real} {v.imag}\n" for v in c.flat))
            band += f"{i} 1\n1 2 -2 -54\n2 2 -1 -27\n3 0 1 27\n4 0 2 54\n"
        self.ks.write_text("".join(self.blocks))
        self.bands.write_text(band)
        self.overlaps = np.tile(np.eye(10), (3, 1, 1))
        self.state = ExcitonState(0, 3, 2, 2, (3, 1, 1))
        self.state.wavefunction_gauge = "native"
        self.state.amplitude_convention = "pv_pc_conj"
        self.state.v_start, self.state.c_start = 1, 3
        self.state.coefficients = rng.normal(size=(3, 2, 2))+1j*rng.normal(size=(3, 2, 2))
        self.state.coefficients /= np.linalg.norm(self.state.coefficients)

    def provider(self, **kwargs):
        return NaoProvider.from_directory(self.root, stru=self.stru, mesh=(3, 1, 1),
                                          grid=(5, 4, 3), **kwargs)

    def test_stru_modes_no_wrapping(self):
        for mode, transform in (("Direct", self.cell), ("Cartesian", 2*np.eye(3)),
                                ("Cartesian_au", np.eye(3)), ("Cartesian_angstrom", np.eye(3)/.529177)):
            self.stru.write_text(STRU.replace("Direct", mode))
            np.testing.assert_allclose(read_stru(self.stru)[2][0], [1.1, -.2, 0] @ transform)
        for bad in ("Cartesian_angstrom_center_xy", "DirectExtra"):
            self.stru.write_text(STRU.replace("Direct", bad))
            with self.assertRaises(ValueError):
                read_stru(self.stru)

    def test_skew_images_order_and_phase(self):
        store = self.provider()
        xyz = np.array([[1.7, -.4, .6], [-1.2, 1.8, .1]]) @ self.cell
        ref = np.zeros((2, 10), complex)
        k = store.structure.kpoints[1]
        for image in itertools.product(range(-6, 7), repeat=3):
            d = xyz-store.structure.positions[0]-image @ self.cell
            r = np.linalg.norm(d, axis=1)
            if min(r) > 3:
                continue
            y = harmonics(d/r[:, None], 2)
            radial = store.bases[0].radial(r)
            local = np.column_stack([radial[:, :2]*y[:, :1], radial[:, 2:3]*y[:, 1:4],
                                     radial[:, 3:]*y[:, 4:]])
            ref += local*np.exp(2j*np.pi*(image @ k))
        actual = store.evaluate(xyz*BOHR, 2, [1, 2, 3, 4])
        np.testing.assert_allclose(actual*BOHR**1.5, ref @ self.c[1], atol=1e-14)
        translated = store.evaluate((xyz+self.cell[0])*BOHR, 2, [1, 2, 3, 4])
        np.testing.assert_allclose(translated, actual*np.exp(2j*np.pi/3), atol=1e-14)
        for i, j in ((0, 1), (2, 3)):
            wrong = ref.copy()
            wrong[:, [i, j]] = wrong[:, [j, i]]
            self.assertGreater(abs((wrong-ref) @ self.c[1]).max(), 1e-3)
        wrong = ref.copy()
        wrong[:, [3, 4, 6, 7]] *= -1
        self.assertGreater(abs((wrong-ref) @ self.c[1]).max(), 1e-3)
        self.assertGreater(abs(ref[1]).max(), 1e-3)  # no central image at this point

    def test_conditional_fft_and_crop(self):
        store = self.provider(overlaps=self.overlaps)
        fixed = np.array([.17, -.12, .33])
        xyz = np.indices(store.shape).reshape(3, -1).T @ store.spacing
        x = self.state.coefficients
        for particle in ("hole", "electron"):
            ref = np.zeros((3, len(xyz)), complex)
            for i, k in enumerate(store.structure.kpoints):
                v = store.evaluate(xyz, i+1, [1, 2])
                c = store.evaluate(xyz, i+1, [3, 4])
                if particle == "hole":
                    v = store.evaluate(fixed[None], i+1, [1, 2])
                else:
                    c = store.evaluate(fixed[None], i+1, [3, 4])
                for a, b in np.ndindex(2, 2):
                    field = x[i, a, b]*v[:, a].conj()*c[:, b]
                    sign = 1 if particle == "hole" else -1
                    ref += np.exp(sign*2j*np.pi*k[0]*np.arange(-1, 2))[:, None]*field
            options = dict(position=fixed, fix_particle=particle)
            with patch("exciview.analysis.conditional._phi_chunks", side_effect=AssertionError):
                full = compute_conditional_density(self.state, store, save_wavefunction=True, **options)
                crop = compute_conditional_density(self.state, store, crop_npz=True, crop_cells=(1, 1, 1),
                                                   output_prefix=self.root/particle, write_cube=True, **options)
            np.testing.assert_allclose(full["arrays"]["amplitude"].reshape(ref.shape), ref, atol=1e-13)
            self.assertLess(full["document"]["parseval_relative_error"], 1e-11)
            for key in full["document"]["descriptors"]:
                np.testing.assert_allclose(full["document"]["descriptors"][key],
                                           crop["document"]["descriptors"][key], atol=1e-11)
            np.testing.assert_allclose(read_cube_grid_fast(crop["cube"])[0],
                                       crop["arrays"]["density"]*BOHR**3)
        store.shape = (324, 324, 324)
        with self.assertRaisesRegex(ValueError, "budget"):
            compute_conditional_density(self.state, store, position=fixed)

    def test_nto_columns_and_marginals(self):
        store = self.provider()
        bands = dict(v_start=1, c_start=3)
        r = nto.from_state(self.state)
        expected = [np.zeros(store.shape), np.zeros(store.shape)]
        for k, i, h, e in nto.iter_fields(r, store, **bands):
            for side, (density, columns, start) in enumerate(((h, r.hole, 1), (e, r.electron, 3))):
                field = sum(z*store.read_orbital(k+1, b)[0] for b, z in enumerate(columns[k, :, i], start))
                np.testing.assert_allclose(density, abs(field)**2, atol=1e-13)
                expected[side] += density*r.weights[k, i]
        np.testing.assert_allclose(nto.coherent_marginals(self.state.coefficients, store, **bands),
                                   expected, atol=1e-12)

    def test_ks_scatter_overlap_and_hashes(self):
        store = self.provider()
        evidence = validate_nao_binding(store, self.bands, self.ks)
        manifest = self.root/"binding.json"
        evidence.pop("solver_frame")
        evidence.pop("overlap_error")
        manifest.write_text(json.dumps(evidence))
        bound = self.provider(binding_manifest=manifest)
        validate_nao_binding(bound, self.bands, self.ks)
        evidence["grid"][0] += 1
        manifest.write_text(json.dumps(evidence))
        with self.assertRaisesRegex(ValueError, "manifest"):
            validate_nao_binding(bound, self.bands, self.ks)
        with self.assertRaisesRegex(ValueError, "C†SC"):
            self.provider(overlaps=2*self.overlaps)
        self.ks.write_text(self.blocks[2])
        shard = self.root/"KS_eigenvector_1.txt"
        shard.write_text(self.blocks[1]+self.blocks[0])
        np.testing.assert_array_equal(self.provider().coefficients, self.c)
        shard.write_text(self.blocks[2])
        with self.assertRaises(ValueError):
            self.provider()
        self.orb.write_text(ORB+"\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            validate_nao_binding(store, None, None)

    def test_restart_coefficient_budget(self):
        self.bands.unlink()
        for k in range(1, 4):
            (self.root/f"wfk{k}_nao.dat").write_bytes(struct.pack("<i3dii", k, 0., 0., 0., 2048, 2048))
            (self.root/f"wfk{k}_nao.txt").write_text(
                f"{k} (index of k points)\n0 0 0\n2048 (number of bands)\n2048 (number of orbitals)\n")
        (self.root/"wf_nao.dat").write_bytes(struct.pack("<ii", 3072, 3072))
        (self.root/"wf_nao.txt").write_text("3072 (number of bands)\n3072 (number of orbitals)\n")
        for source in ("dat", "txt", "gamma-dat", "gamma-txt"):
            nk = 1 if source.startswith("gamma") else 3
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "memory budget"):
                NaoProvider.from_directory(self.root, stru=self.stru, grid=(5, 4, 3),
                                           mesh=(nk, 1, 1), source=source)

    def test_text_and_binary_restarts(self):
        # The same coefficient rounds up in %.8e and down after a %.15f round trip.
        self.c[0, 0, 0] = math.nextafter(.1234567855, 1.)
        self.ks.write_text("".join(f"{k}\n"+"".join(f"{v.real:.15f} {v.imag:.15f}\n" for v in c.flat)
                                   for k, c in enumerate(self.c, 1)))
        for i, c in enumerate(self.c):
            k = i+1
            p = np.array([i/3, 0, 0]) @ np.linalg.inv(self.cell).T*2
            text = (f"# ABACUS version: v3\n# Written at 2026\n# Ionic_Step 1\n{k} (index of k points)\n"
                    + " ".join(map(str, p))+"\n4 (number of bands)\n10 (number of orbitals)\n")
            binary = struct.pack("<i3dii", k, *p, 4, 10)
            for b, col in enumerate(c.T):
                e, w = [-4, -2, 2, 4][b], (2 if b < 2 else 0)/3
                text += f"{b+1} (band)\n{e} (Ry)\n{w} (Occupations)\n"
                text += "".join(f"{v.real:.8e} {v.imag:.8e}\n" for v in col)
                binary += struct.pack("<idd", b+1, e, w)+col.astype("<c16").tobytes()
            (self.root/f"wfk{k}_nao.txt").write_text(text)
            (self.root/f"wfk{k}_nao.dat").write_bytes(binary)
        with self.assertRaisesRegex(ValueError, "source"):
            self.provider()
        for source in ("dat", "txt"):
            store = self.provider(source=source)
            np.testing.assert_allclose(store.coefficients, self.c, atol=1e-9)
            validate_nao_binding(store, self.bands, self.ks)
            store.coefficients[0, 0, 0] += 1e-8 if source == "txt" else 1e-9
            with self.assertRaisesRegex(ValueError, "coefficients differ"):
                validate_nao_binding(store, self.bands, self.ks)
        (self.root/"wfk3_nao.txt").write_text(text+text)
        with self.assertRaises(ValueError):
            self.provider(source="txt")
        (self.root/"wfk3_nao.dat").write_bytes(binary[:4]+struct.pack("<d", 3.)+binary[12:])
        with self.assertRaisesRegex(ValueError, "k vector"):
            self.provider(source="dat")

    def test_gamma_requires_explicit_format(self):
        self.ks.unlink()
        self.bands.unlink()
        c = np.arange(10.)
        (self.root/"wf_nao.dat").write_bytes(struct.pack("<iiidd", 1, 10, 1, -1., 2.)+c.tobytes())
        options = dict(stru=self.stru, grid=(3, 3, 3), mesh=(1, 1, 1))
        with self.assertRaises(ValueError):
            NaoProvider.from_directory(self.root, **options)
        (self.root/"wf_nao.txt").write_text("1 (number of bands)\n10 (number of orbitals)\n"
                                             "1 (band)\n-1 (Ry)\n2 (Occupations)\n0 1 2 3 4\n5 6 7 8 9\n")
        for source in ("gamma-dat", "gamma-txt"):
            store = NaoProvider.from_directory(self.root, source=source, **options)
            np.testing.assert_array_equal(store.coefficients[0, :, 0], c)

    def test_streamed_norms_nodes_and_binding(self):
        store = self.provider()
        expected = [[store.read_orbital(k, b)[1] for b in (2, 4)] for k in (1, 2, 3)]
        np.testing.assert_allclose(store.orbital_norms([2, 4]), expected)
        with self.assertRaises(ValueError):
            store.evaluate([[0, 0, 0]], 0, [1])
        store.coefficients[1, :, 0] *= -1
        with self.assertRaisesRegex(ValueError, "solver"):
            validate_nao_binding(store, self.bands, self.ks)
        store = self.provider(overlaps=self.overlaps)
        with self.assertRaisesRegex(ValueError, "negligible"):
            compute_conditional_density(self.state, store, position=[0, 0, 0], min_node_ratio=1e12)
        with self.assertRaisesRegex(ValueError, "overlap|overwrite|input"):
            compute_conditional_density(self.state, store, position=[0, 0, 0],
                                        write_cube=self.orb, output_prefix=self.root/"test", force=True)
        self.assertEqual(self.orb.read_text(), ORB)

    def write_stru_out(self):
        def rows(array):
            return "".join(" ".join(map(str, row))+"\n" for row in array)

        reciprocal = 2*np.pi*np.linalg.inv(self.cell).T
        pos = read_stru(self.stru)[2]
        (self.root/"stru_out").write_text(
            rows(self.cell)+rows(reciprocal)+"1\n"+rows(np.c_[pos, [1]])+"3 1 1\n"
            + rows(np.arange(3)[:, None]*reciprocal[0]/3)+"1\n2\n3\n")
        return self.root/"stru_out"

    def average_providers(self):
        geometry = self.write_stru_out()
        nao = self.provider()
        nao.coefficients /= np.sqrt(nao.orbital_norms([1, 2, 3, 4]))[:, None, :]
        for k, b in itertools.product(range(1, 4), range(1, 5)):
            psi = nao.read_orbital(k, b)[0]*BOHR**1.5
            for part, values in (("re", psi.real), ("im", psi.imag)):
                write_bvk_cube(self.root/f"wfi{b}s1k{k}{part}.cube", values, nao.origin,
                               nao.spacing, *nao.atoms, cube_output_unit="angstrom^-3")
        return nao, AbacusCubeProvider(self.root, geometry)

    def test_average_density_matches_cubes(self):
        nao, cube = self.average_providers()
        reports = [sum_abacus_average_density(self.state, store, output_directory=self.root/name)
                   for name, store in (("nao", nao), ("cube", cube))]
        for label in ("hole", "electron"):
            a, b = (read_cube_grid_fast(report[label]["output"])[0] for report in reports)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)

    def test_full_bse_nao_and_cube_fields(self):
        nao, cube = self.average_providers()
        # Keep the cube contraction and interpolation, bypass text rounding only.
        psi = np.array([[nao.read_orbital(k, b)[0] for b in range(1, 5)] for k in range(1, 4)])

        def read_orbital(k, band):
            grid = psi[k-1, band-1].copy()
            return grid, float(np.vdot(grid, grid).real*cube.voxel_volume)

        cube.read_orbital = read_orbital
        rng = np.random.default_rng(365)

        def bound_provider(coefficients):
            self.ks.write_text("".join(f"{k}\n"+"".join(f"{z.real} {z.imag}\n" for z in c.flat)
                                        for k, c in enumerate(coefficients, 1)))
            return self.provider()

        nao = bound_provider(nao.coefficients)
        x, y = _coefficients(rng, 3, 2, 1, True)
        write_full_bse(self.root, x, y)
        state = load_conditional_state(self.root, 0, bse_mode="full")
        weights = abs(x)**2 + abs(y)**2
        nplus = weights.sum()
        weights /= nplus
        for name, store in (("cube", cube), ("nao", nao)):
            bundle = sum_abacus_average_density(
                state, store, output_directory=self.root/name, density_unit="angstrom^-3",
            )["bundle"]
            self.assertAlmostEqual(bundle["document"]["promotion_number"], nplus)
            with np.load(bundle["npz"]) as arrays:
                for label, bands, axis in (("hole", psi[:, :2], 2), ("electron", psi[:, 2:3], 1)):
                    expected = np.einsum("kb,kbxyz->xyz", weights.sum(axis), abs(bands)**2)
                    np.testing.assert_allclose(arrays[label+"_density"], expected, rtol=0, atol=1e-14)

        index = (2, 1, 1)
        fixed = index @ nao.spacing
        phases = np.exp(2j*np.pi*rng.random((3, 4)))
        p = phases[:, :2, None]*phases[:, None, 2:3].conj()
        for particle in ("hole", "electron"):
            def fields(a, b):
                if b is None:
                    current = _state((3, 1, 1), a)
                else:
                    write_full_bse(self.root, a, b)
                    current = load_conditional_state(self.root, 0, bse_mode="full")
                results = [compute_conditional_density(
                    current, store, position=fixed, fix_particle=particle, save_wavefunction=True,
                ) for store in (cube, nao)]
                for result in results:
                    doc = result["document"]
                    self.assertAlmostEqual(doc["normalized_integral"], 1., places=14)
                    expected = 3*(np.linalg.norm(a)**2 + (0 if b is None else np.linalg.norm(b)**2))
                    self.assertAlmostEqual(doc["cell_average_integral_angstrom_inv3"],
                                           expected / abs(np.linalg.det(nao.cell)), places=13)
                for key in ("amplitude", "density", "fixed_orbital_values"):
                    np.testing.assert_allclose(results[0]["arrays"][key], results[1]["arrays"][key],
                                               atol=1e-14, rtol=0)
                return [r["arrays"]["density"] for r in results]

            # Sum over the three translated primitive cells without the FFT or AO reduction.
            ref = np.zeros((3, *nao.shape), complex)
            for k, i, a in np.ndindex(x.shape):
                v, c = psi[k, i], psi[k, a+2]
                if particle == "hole":
                    term = x[k, i, a]*c*v[index].conj() + y[k, i, a]*v*c[index].conj()
                    sign = 1
                else:
                    term = x[k, i, a]*c[index]*v.conj() + y[k, i, a]*v[index]*c.conj()
                    sign = -1
                for j, cell in enumerate((-1, 0, 1)):
                    ref[j] += term*np.exp(sign*2j*np.pi*k*cell/3)
            rho = (abs(ref)**2).reshape(-1, *nao.shape[1:])
            base = fields(x, y)
            np.testing.assert_allclose(base[0], rho/(rho.sum()*nao.voxel_volume), rtol=0, atol=1e-14)
            self.assertGreater(abs(base[0]-fields(x, -y)[0]).max(), 1e-3)
            with self.assertRaisesRegex(ValueError, "symplectic norm"):
                fields(y, x)
            tda = x / np.linalg.norm(x)
            for orig, limit in zip(fields(tda, None), fields(tda, np.zeros_like(y))):
                np.testing.assert_allclose(orig, limit, rtol=0, atol=1e-14)
            original = nao.coefficients
            nao = bound_provider(original*phases[:, None])
            grids = psi
            psi = grids*phases[:, :, None, None, None]
            rotated = fields(x*p, y*p.conj())
            psi = grids
            nao = bound_provider(original)
            np.testing.assert_allclose(rotated, base, rtol=0, atol=1e-14)

    def test_cli_fields(self):
        from exciview.conditional_cli import main as conditional
        from exciview.nto_cli import main as natural

        self.write_stru_out()
        np.save(self.root/"s.npy", self.overlaps)
        args = ["run", "--source", str(self.root), "--orbitals", str(self.root), "--state", "0",
                "--orbital-format", "abacus-nao", "--stru", str(self.stru), "--grid", "5", "4", "3",
                "--overlaps", str(self.root/"s.npy"), "--orb", "Si", str(self.orb)]
        with patch("exciview.conditional_cli.load_conditional_states", return_value=[self.state]):
            conditional([*args, "--atom", "1", "--output-prefix", str(self.root/"cond")])
        self.state.run_metadata = SimpleNamespace(
            to_run_summary=lambda: {}, source_kind="abacus_lr", bse_channel="singlet",
            ks_dir=self.root, gauge="native", mode="tda", spin="singlet", v_start=1, c_start=3,
            nc=2, ks_hash=sha256_file(self.ks),
        )
        with patch("exciview.nto_cli.load_conditional_state", return_value=self.state):
            natural([*args, "--pair", "0", "0", "--output-prefix", str(self.root/"nto")])
        for label in ("cond", "nto"):
            doc = json.loads((self.root/f"{label}.json").read_text())
            self.assertEqual(doc["orbital_format"], "abacus-nao")
            self.assertEqual(doc["normalization_evidence"], "C†SC")
            self.assertIn(str(self.orb.resolve()), doc["abacus_binding"]["sha256"])
        self.assertEqual(len(list(self.root.glob("nto.*.cube"))), 4)
