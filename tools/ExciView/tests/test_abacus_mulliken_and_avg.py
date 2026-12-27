"""Independent diagonal-band contractions on synthetic native ABACUS exports."""

import json
import os
from unittest.mock import patch

import numpy as np

from abacus_fixture import CELL, Fixture, POINTS, X, structure, write_full_bse
from exciview._constants import BOHR_TO_ANGSTROM as BOHR
from exciview.analysis.conditional import load_conditional_state
from exciview.analysis.mulliken import analyze_abacus_mulliken
from exciview.analysis.volumetric import sum_abacus_average_density
from exciview.io.abacus import AbacusCubeProvider
from exciview.io.abacus_binding import validate_energy_qp_strict
from exciview.io.cube_tools import read_cube_grid_fast
from exciview.main import main
from exciview.results import sha256_file
from test_conditional import _state


def projected_xml(energies, weights):
    nk, nb = energies.shape
    xml = ('<pband>\n<!-- Ionic_Step 1 -->\n<nspin>1</nspin>\n<norbitals> 4</norbitals>\n'
           f'<band_structure nkpoints="{nk}" nbands="{nb}" units="eV">\n')
    for row in energies:
        xml += "".join(f" {e:.6g}" for e in row)+"\n"
    xml += "</band_structure>\n"
    layout = [(1, "Si", 0, 0), (1, "Si", 1, 0), (1, "Si", 1, 1), (2, "H", 2, 2)]
    for i, (atom, species, l, m) in enumerate(layout, 1):
        xml += (f'<orbital\nindex="{i:40}"\natom_index="{atom:40}"\nspecies="{species}"\n'
                f'l="{l:40}"\nm="{m:40}"\nz="{1:40}"\n>\n<data>\n')
        for row in weights[i-1]:
            xml += "".join(f"{v:13.6g}" for v in row)+"\n"
        xml += "</data>\n</orbital>\n"
    return xml+"</pband>\n"


class MullikenTests(Fixture):
    def setUp(self):
        super().setUp()
        self.xml = self.root/"pbands1.xml"
        self.output = self.root/"exciton_analysis_state_0.dat"
        self.x = np.arange(1, 13).reshape(3, 2, 2) * (1+2j)
        self.x /= np.linalg.norm(self.x)
        self.state = _state((3, 1, 1), self.x, points=POINTS)
        self.energy = np.array([-17.123456, -2., 3., 10.]) + np.arange(3)[:, None]/8
        t = np.arange(12).reshape(3, 4)/100
        self.weights = np.array([.1+t, .2-t, -.02+t, .72-t])
        self.write()

    def write(self):
        self.xml.write_text(projected_xml(self.energy, self.weights))
        rows = f"{len(self.energy)}\n1\n4\n4\n0\n"
        for k, row in enumerate(self.energy, 1):
            rows += f"{k} 1\n"
            for i, e in enumerate(row, 1):
                rows += f"{i} {2 if i <= 2 else 0} {e/27.211396} {e}\n"
        self.bands.write_text(rows)

    def analyze(self):
        return analyze_abacus_mulliken(self.state, self.xml, self.stru, self.bands,
                                        output_file=self.output)

    def test_signed_ao_contraction_and_bundle(self):
        result = self.analyze()
        doc = json.loads((self.root/"mulliken_state_0.json").read_text())
        self.assertEqual(doc["approximation"], "diagonal_band_approximation")
        self.assertEqual(doc["species"], ["Si", "H"])
        for path in (self.xml, self.stru, self.bands):
            self.assertEqual(doc["source_sha256"][str(path.resolve())], sha256_file(path))
        with np.load(self.root/"mulliken_state_0.npz") as arrays:
            for label in ("hole", "electron"):
                expected = np.zeros((2, 3))
                for k, v, c in np.ndindex(self.x.shape):
                    b = v if label == "hole" else c+2
                    s, p, p2, d = self.weights[:, k, b]
                    expected += abs(self.x[k, v, c])**2 * np.array([[s, p+p2, 0], [0, 0, d]])
                np.testing.assert_allclose(arrays[label+"_orbitals"], expected, atol=1e-14, rtol=0)
                np.testing.assert_allclose(result[label+"_atoms"], expected.sum(axis=1))
                self.assertAlmostEqual(doc["population_sums"][label], 1.)
                self.assertAlmostEqual(doc["weights"][label+"_retained"], 1.)
                self.assertEqual(doc["weights"][label+"_omitted"], 0.)
                self.assertIn(f"{expected[1, 2]:.8f}", self.output.read_text())

    def test_full_bse_mulliken_weights(self):
        x, y = 1.25*self.x, .75*self.x[::-1].conj()
        self.qp.unlink()
        write_full_bse(self.root, x, y)
        self.state = load_conditional_state(self.root, 0, bse_mode="full")
        result = self.analyze()
        doc = result["bundle"]["document"]
        self.assertAlmostEqual(doc["symplectic_norm"], 1.)
        self.assertAlmostEqual(doc["promotion_number"], 2.125)
        self.assertIn("bse_approximation=full", self.output.read_text())
        weights = (abs(x)**2 + abs(y)**2) / 2.125
        with np.load(result["bundle"]["npz"]) as arrays:
            for label, axis, bands in (("hole", 2, slice(2)), ("electron", 1, slice(2, 4))):
                expected = np.sum(weights.sum(axis)*self.weights[3, :, bands])
                self.assertAlmostEqual(arrays[label+"_atoms"][1], expected)
                self.assertAlmostEqual(doc["population_sums"][label], 1.)

    def test_gamma_single_row(self):
        self.stru.write_text(self.stru.read_text().split("3 1 1\n")[0]+"1 1 1\n0 0 0\n1\n")
        self.energy = self.energy[:1]
        self.weights = self.weights[:, :1]
        self.write()
        self.state = _state((1, 1, 1), np.ones((1, 2, 2))/2, points=POINTS[:1])
        self.assertAlmostEqual(self.analyze()["hole_orbitals"][0, 0], .105)

    def test_projection_rejections(self):
        original = self.xml.read_text()
        for old, new in (("nspin>1", "nspin>2"), ("nspin>1", "nspin>4"), ("</pband>", ""),
                         ('nkpoints="3"', 'nkpoints="2"'), ('nbands="4"', 'nbands="3"'),
                         ('units="eV"', 'units="Ha"'), ("<norbitals> 4", "<norbitals> 3"),
                         (f'index="{2:40}"', 'index="1"'), ('species="Si"', 'species="O"'),
                         ("          0.1", "          nan"), ("          0.1", "          0.9"),
                         (" -2 3 ", " -2 3.0001 "), (" -2 3 ", " -2 inf ")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.assertIn(old, original)
                self.xml.write_text(original.replace(old, new, 1))
                self.analyze()
        self.xml.write_text(projected_xml(self.energy[::-1], self.weights[:, ::-1]))
        with self.assertRaisesRegex(ValueError, "energies"):
            self.analyze()
        self.xml.write_text(original)
        self.state = _state((3, 1, 1), self.x, points=POINTS[::-1])
        with self.assertRaisesRegex(ValueError, "order"):
            self.analyze()
        structure(self.stru, POINTS[::-1])
        with self.assertRaisesRegex(ValueError, "reordered"):
            self.analyze()
        self.assertFalse(self.output.exists())


class AverageTests(Fixture):
    def setUp(self):
        super().setUp()
        self.state = _state((3, 1, 1), X[:, None, None], points=POINTS)
        header = ("ABACUS\nOUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z\n2 0 0 0\n"
                  "4 2 0.25 0\n1 0 6 1\n1 1 0 6\n14 4 0 0 0\n1 1 1 2 3\n")
        self.rho = np.zeros((3, 2, 4))
        for k, b in np.ndindex(3, 2):
            x = np.arange(4)/4
            self.rho[k, b] = (1 + (k+1)*(-1)**b*.2*np.cos(2*np.pi*x))/np.linalg.det(CELL)
            psi = np.sqrt(self.rho[k, b])*np.exp(2j*np.pi*(k/3+b)*x)
            for part, values in (("re", psi.real), ("im", psi.imag)):
                path = self.root/f"wfi{b+1}s1k{k+1}{part}.cube"
                path.write_text(header+" ".join(map(str, values))+"\n")

    def average(self, unit="bohr^-3"):
        return sum_abacus_average_density(
            self.state, AbacusCubeProvider(self.root, self.stru), output_directory=self.root/unit,
            density_unit=unit,
        )

    def test_cli_native_libbse_run(self):
        (self.root/"libbse.in").write_text(
            "nocc 1\nnvirt 1\ninput_dir .\noutput_dir .\ninput_format librpa\n"
            "bse_nstates 1\nbse_spin_types singlet\nbse_tda tda\n"
            "bse_use_fine_kgrid 0\nwavefunction_gauge native\n")
        (self.root/"bz_sampling_out").write_text("3 1 1\n3\n"+"".join(
            f"{i+1} {1/3} {k} 0 0\n" for i, k in enumerate(POINTS[:, 0])))
        (self.root/"Excitation_Energy_singlet.dat").write_text(".2\n")
        amplitude = self.root/"Excitation_Amplitude_singlet_0.dat"
        amplitude.write_text("(0,0) (0.6,0) (0,0.8)\n")
        self.bands.write_text(self.bands.read_text().replace("3\n1\n2\n2\n", "3\n1\n2\n4\n"))
        xml = self.root/"pbands1.xml"
        xml.write_text(projected_xml(np.tile([-13.6057, 13.6057], (3, 1)),
                                     np.full((4, 3, 2), .25)))
        answers = ["0", "", "", "", "2", xml.name, self.stru.name, self.bands.name,
                   "4", ".", self.stru.name, "", "", "0"]
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        with patch("builtins.input", side_effect=answers):
            main([".", "--orbital-format", "abacus"])
        for kind in ("mulliken", "average_density"):
            doc = json.loads((self.root/f"{kind}_state_0.json").read_text())
            self.assertEqual(doc["source_sha256"][str(amplitude.resolve())], sha256_file(amplitude))
            self.assertEqual(doc["run"]["bse_channel"], "singlet")
            if kind == "average_density":
                self.assertEqual(doc["density_unit"], "bohr^-3")

    def test_primitive_densities_and_units(self):
        for unit, scale in (("bohr^-3", 1.), ("angstrom^-3", BOHR**-3)):
            report = self.average(unit)
            doc = report["bundle"]["document"]
            self.assertEqual(doc["approximation"], "diagonal_band_approximation")
            self.assertEqual(doc["density_unit"], unit)
            self.assertEqual(len(doc["cube_files"]), 12)
            for item in doc["cube_files"]:
                self.assertEqual(item["sha256"], sha256_file(self.root/item["file"]))
            with np.load(report["bundle"]["npz"]) as arrays:
                for b, label in enumerate(("hole", "electron")):
                    expected = sum(abs(X[k])**2*self.rho[k, b] for k in range(3))*scale
                    cube, header = read_cube_grid_fast(report[label]["output"])
                    self.assertIn(unit, header.comments[1])
                    for value in (cube, arrays[label+"_density"]):
                        np.testing.assert_allclose(value[:, 0, 0], expected, rtol=0, atol=1e-12)
                    self.assertAlmostEqual(doc["integrals"][label], 1.)
                    self.assertAlmostEqual(doc["weights"][label]["retained"], 1.)
                    self.assertEqual(doc["weights"][label]["omitted"], 0.)

    def test_gauge_norm_and_missing_active_pair(self):
        self.state.wavefunction_gauge = "first_k"
        with self.assertRaisesRegex(ValueError, "native"):
            self.average()
        self.state.wavefunction_gauge = "native"
        path = self.root/"wfi2s1k3re.cube"
        path.write_text(path.read_text().rsplit("\n", 2)[0]+"\n0 0 0 0\n")
        with self.assertRaisesRegex(ValueError, "norm"):
            self.average()
        path.unlink()
        (self.root/"wfi2s1k3im.cube").unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.average()


class QPTests(Fixture):
    def test_superset_and_invalid_surplus_rows(self):
        bands, qp = "3\n1\n10\n10\n0\n", ""
        for k, point in enumerate(POINTS, 1):
            bands += f"{k} 1\n"
            qp += f"K_point {k} : {point[0]} 0 0\n"
            for i in range(1, 11):
                row = f"{i} {2 if i <= 4 else 0} {i-5} {i}\n"
                bands += row
                qp += row
        self.bands.write_text(bands)

        def check(text, **options):
            self.qp.write_text(text)
            return validate_energy_qp_strict(self.qp, self.bands, POINTS, nocc=2, nvirt=4, **options)

        self.assertEqual(check(qp)["c_start"], 5)
        self.assertEqual(check(qp.replace("10 0 5 10\n", ""))["v_start"], 3)
        with self.assertRaises(ValueError):
            check(qp, nstates=8)
        for bad in ("", "9 0 5 10\n", "11 0 5 10\n", "10 0 4 10\n", "10 0 5 junk\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(qp.replace("10 0 5 10\n", bad, 1))
