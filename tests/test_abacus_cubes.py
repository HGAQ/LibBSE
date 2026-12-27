import json
import shutil
from copy import copy

import numpy as np

from abacus_fixture import CELL, Fixture, POINTS, X, structure, write_full_bse
from exciview._constants import BOHR_TO_ANGSTROM as BOHR
from exciview.analysis import nto
from exciview.analysis.conditional import compute_conditional_density, load_conditional_state
from exciview.analysis.volumetric import sum_abacus_average_density
from exciview.conditional_cli import main
from exciview.io.abacus import AbacusCubeProvider
from exciview.io.abacus_binding import validate_binding
from exciview.io.cube_tools import read_cube_grid_fast
from exciview.report_cli import main as report_main
from test_conditional import _state


SHAPE = (32, 8, 8)
VOLUME = np.linalg.det(CELL)
F = np.arange(SHAPE[0])[:, None, None]/SHAPE[0]


def orbital(k, band, fraction):
    return np.exp(2j*np.pi*(k+band-1)*fraction)/np.sqrt(VOLUME)


class CubeTests(Fixture):
    def setUp(self):
        super().setUp()
        self.header = ("ABACUS\nOUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z\n2 0 0 0\n"
                       "32 0.25 0.03125 0\n8 0 0.75 0.125\n8 0.125 0 0.75\n"
                       "14 4 0 0 0\n1 1 1 2 3\n")
        self.write()
        self.state = _state((3, 1, 1), X[:, None, None], points=POINTS)

    def write(self, points=POINTS, phases=None, node=False):
        for k, (kx, _, _) in enumerate(points, 1):
            for b in (1, 2):
                psi = orbital(kx, b, F)*np.ones(SHAPE)
                if node and b == 1:
                    psi *= np.sqrt(2)*np.sin(2*np.pi*F)
                if phases is not None:
                    psi *= phases[k-1, b-1]
                for name, grid in (("re", psi.real), ("im", psi.imag)):
                    path = self.root/f"wfi{b}s1k{k}{name}.cube"
                    path.write_text(self.header+" ".join(f"{v:.11e}" for v in grid.flat)+"\n")

    def store(self):
        return AbacusCubeProvider(self.root, self.stru, type_to_z={1: "Si", 2: 1})

    def compute(self, state=None, **kwargs):
        kwargs.setdefault("position", [0, 0, 0])
        return compute_conditional_density(state or self.state, self.store(), **kwargs)

    def test_complex_units_direct_sum_fft_and_crop(self):
        store = self.store()
        grid, norm = store.read_orbital(3, 2)
        self.assertAlmostEqual(norm, 1., places=10)
        np.testing.assert_allclose(grid[:, :1, :1], orbital(2/3, 2, F)*BOHR**-1.5, atol=1e-11)
        for fixed in ("hole", "electron"):
            for x0 in (0., 1.25):
                options = dict(position=x0*CELL[0]*BOHR, fix_particle=fixed)
                result = self.compute(save_wavefunction=True, **options)
                x = np.arange(-32, 64)[:, None, None]/32
                h, e = (x0, x) if fixed == "hole" else (x, x0)
                direct = sum(w*orbital(k, 1, h).conj()*orbital(k, 2, e)
                             for w, k in zip(X, POINTS[:, 0]))*BOHR**-3
                direct = np.broadcast_to(direct, (96, 8, 8))
                np.testing.assert_allclose(result["arrays"]["amplitude"], direct, atol=1e-12)
                np.testing.assert_allclose(result["arrays"]["density"], abs(direct)**2 /
                                           (abs(direct)**2).sum()/store.voxel_volume, atol=1e-12)
                self.assertLess(result["document"]["parseval_relative_error"], 1e-12)
                cropped = self.compute(crop_cells=(1, 1, 1), crop_npz=True, **options)
                start = 32*(1+int(x0))
                np.testing.assert_allclose(cropped["arrays"]["density"],
                                           result["arrays"]["density"][start:start+32])

    def test_phases_conjugation_and_first_k(self):
        reference = self.compute()["arrays"]["density"]
        state = copy(self.state)
        phases = np.exp(1j*np.array([[0., 0.], [.3, 1.4], [-.2, -.7]]))
        rotated = X*phases[:, 0]*phases[:, 1].conj()
        for wrong in (X.conj(), rotated):
            state.coefficients = wrong[:, None, None]
            self.assertGreater(abs(self.compute(state)["arrays"]["density"]-reference).sum()
                               * self.store().voxel_volume, .1)
        self.write(phases=phases)
        np.testing.assert_allclose(self.compute(state)["arrays"]["density"], reference, atol=1e-12)

    def test_negative_representative_and_node(self):
        points = POINTS.copy()
        points[2, 0] = -1/3
        structure(self.stru, points)
        self.write(points)
        state = _state((3, 1, 1), X[:, None, None], points=points)
        self.compute(state)
        with self.assertRaises(ValueError):
            self.compute()
        self.write(points, node=True)
        with self.assertRaisesRegex(ValueError, "negligible"):
            self.compute(state)

    def test_cube_rejections(self):
        path = self.root/"wfi1s1k1im.cube"
        original = path.read_text()
        path.unlink()
        with self.assertRaises(ValueError):
            self.store()
        path.write_text(original)
        duplicate = self.root/"wfi01s1k1im.cube"
        shutil.copyfile(path, duplicate)
        with self.assertRaises(ValueError):
            self.store()
        duplicate.unlink()
        for old, new in (("14 4", "0 4"), ("14 4", "8 4"), ("2 0 0 0", "2 1 0 0"),
                         ("32 0.25", "32 0.26"), ("1 1 1 2 3", "1 1 2 3 1"),
                         ("INNER LOOP: Z", "INNER LOOP: Y"), ("0.00000000000e+00", "nan"),
                         ("14 4 0 0 0\n1 1 1 2 3", "1 1 1 2 3\n14 4 0 0 0")):
            path.write_text(original.replace(old, new, 1))
            with self.subTest(change=new), self.assertRaises(ValueError):
                self.store().read_orbital(1, 1)
        path.write_text(original)
        for options in (dict(cube_unit="angstrom^-3/2"), dict(type_to_z={1: "Si_a", 2: "H"})):
            with self.assertRaises(ValueError):
                AbacusCubeProvider(self.root, self.stru, **options)

    def run_files(self):
        control = self.root/"libbse.in"
        control.write_text("nocc 1\nnvirt 1\ninput_dir .\noutput_dir .\ninput_format librpa\n"
                           "bse_nstates 2\nbse_spin_types singlet\nbse_tda tda\n"
                           "bse_use_fine_kgrid 0\nwavefunction_gauge native\n")
        (self.root/"bz_sampling_out").write_text("3 1 1\n3\n"+"".join(
            f"{i+1} {1/3} {k} 0 0\n" for i, k in enumerate(POINTS[:, 0])))
        (self.root/"Excitation_Energy_singlet.dat").write_text(".2\n.20000001\n")
        for rank, text in enumerate(("(0,0) (0.6,0)\n(0,0) (0.8,0)\n", "(0,0.8)\n(0,-0.6)\n")):
            (self.root/f"Excitation_Amplitude_singlet_{rank}.dat").write_text(text)
        return control

    def test_cli_rank_shards_near_degenerate_sum_and_protection(self):
        self.run_files()
        manifest = self.root/"binding.json"
        manifest.write_text('{"type_to_z":{"1":"Si","2":"H"}}')
        args = ["run", "--source", str(self.root), "--orbitals", str(self.root), "--orbital-format",
                "abacus", "--stru-out", str(self.stru), "--binding-manifest", str(manifest),
                "--atom", "1", "--states", "0", "1", "--write-cube", "--output-prefix",
                str(self.root/"result")]
        self.assertEqual(main(args), 0)
        doc = json.loads((self.root/"result.json").read_text())
        self.assertEqual(doc["abacus_binding"]["status"], "incomplete")
        self.assertIn("binding.json", doc["orbital_cube_provenance"])
        self.assertEqual(doc["states"], [0, 1])
        with np.load(self.root/"result.npz") as arrays:
            np.testing.assert_allclose(arrays["density"], 1/(3*VOLUME*BOHR**3), atol=1e-12)
        self.assertEqual(read_cube_grid_fast(self.root/"result.cube")[0].shape, (96, 8, 8))
        with self.assertRaises(ValueError):
            self.compute(output_prefix=self.root/"more", write_cube=self.stru, force=True)

    def test_staged_tda_weights_do_not_require_native_orbitals(self):
        control = self.run_files()
        original = control.read_text()
        (self.root/"abacus_stage.json").write_text("{}")
        for path in self.root.glob("Excitation_*singlet*"):
            shutil.copyfile(path, path.with_name(path.name.replace("singlet", "rpa")))
        for old, new, spin, gauge in (
            ("native", "first_k", "singlet", "first_k"),
            ("wavefunction_gauge native", "", "singlet", "first_k"),
            ("bse_spin_types singlet\nbse_tda tda", "", "singlet", "native"),
            ("singlet", "singlet rpa", "rpa", "native"),
        ):
            with self.subTest(setting=old):
                control.write_text(original.replace(old, new))
                state = load_conditional_state(self.root, 0, spin=spin)
                self.assertEqual(state.run_metadata.bse_channel, spin)
                self.assertEqual(state.wavefunction_gauge, gauge)
                np.testing.assert_allclose(nto.from_state(state).weights[:, 0], abs(X)**2)
                if spin == "singlet":
                    prefix = self.root/"report"
                    self.assertEqual(report_main([str(self.root), "0", str(prefix),
                                                  "--retained-mass", "1", "--force"]), 0)
                    with np.load(prefix.with_suffix(".npz")) as arrays:
                        np.testing.assert_allclose(arrays["k_weights"], abs(X)**2)
                if gauge == "first_k":
                    with self.assertRaisesRegex(ValueError, "native"):
                        sum_abacus_average_density(state, self.store(), output_directory=self.root)
                if spin == "rpa":
                    with self.assertRaisesRegex(ValueError, "matching BSE mode and spin"):
                        sum_abacus_average_density(state, self.store(), output_directory=self.root)

    def test_libbse_full_mode_and_spin_binding(self):
        x = 1.25*X[:, None, None]
        y = .75*X[::-1, None, None]
        for spin in ("singlet", "triplet"):
            control = write_full_bse(self.root, x, y, spin)
            template = control.read_text()
            for mode in ("full", "both"):
                for channels in (spin, "singlet triplet", "singlet, triplet", "singlet triplet rpa"):
                    with self.subTest(mode=mode, channels=channels, spin=spin):
                        control.write_text(template.replace("full", mode).replace(spin, channels))
                        state = load_conditional_state(self.root, 0, spin=spin, bse_mode="full")
                        self.assertEqual(state.run_metadata.bse_channel, spin)
                        self.assertEqual(self.compute(state)["document"]["observable"],
                                         "conditional_transition_density_intensity")
                        with self.assertRaisesRegex(ValueError, "TDA"):
                            nto.from_state(state)
        control = write_full_bse(self.root, x, y)
        template = control.read_text()
        control.write_text(template.replace("full", "both"))
        (self.root/"Excitation_Energy_singlet.dat").write_text(".2\n")
        (self.root/"Excitation_Amplitude_singlet_0.dat").write_text("(0,0) (0.6,0) (0,0.8)\n")
        tda = load_conditional_state(self.root, 0, spin="singlet", bse_mode="tda")
        self.assertEqual(self.compute(tda)["document"]["bse_approximation"], "tda")

        (self.root/"abacus_stage.json").write_text("{}")
        for old, new in (("native", "first_k"), ("native", "native\nnspin 2"),
                         ("kgrid 0", "kgrid 1"), ("full", "tda"), ("singlet", "triplet"),
                         ("singlet", "both")):
            control.write_text(template.replace(old, new))
            with self.subTest(change=new), self.assertRaises(ValueError):
                load_conditional_state(self.root, 0, bse_mode="full")
        control.write_text(template)
        bz = self.root/"bz_sampling_out"
        original = bz.read_text()
        for bad in (original.replace(" 0.0 0 0", " 0.1 0 0"), original.replace("\n3\n", "\n2\n")):
            bz.write_text(bad)
            with self.assertRaisesRegex(ValueError, "mesh|grid"):
                load_conditional_state(self.root, 0, bse_mode="full")

    def test_production_restrictions(self):
        control = self.run_files()
        original = control.read_text()
        for old, new in (("native", "first_k"), ("native", "auto"), ("tda", "full"),
                         ("singlet", "triplet"), ("kgrid 0", "kgrid 1"), ("native", "native\nsoc 1"),
                         ("native", "native\nnspin 2"), ("native", "native\nlspinorb true")):
            control.write_text(original.replace(old, new))
            with self.subTest(change=new), self.assertRaises(ValueError):
                self.compute(load_conditional_state(self.root, 0))

    def test_bound_evidence_and_incomplete_ao(self):
        manifest = self.root/"binding.json"
        (self.root/"echo").write_text("  wavefunction_gauge: native\n")
        (self.root/"KPT").write_text("K_POINTS\n0\nGamma\n3 1 1 0 0 0\n")
        np.save(self.root/"overlap.npy", np.tile(np.eye(2), (3, 1, 1)))
        files = dict(control=self.run_files().name, echo="echo", scf_log="scf.log", get_wf_log="get_wf.log",
                     scf_input="scf.log", get_wf_input="get_wf.log", overlaps="overlap.npy",
                     scf_kpt="KPT", get_wf_kpt="KPT", band_out=self.bands.name, ks=self.ks.name)
        data = dict(lat0=8., restart_dir=".", files=files)
        manifest.write_text(json.dumps(data))
        self.assertEqual(validate_binding(manifest, self.store())["status"], "incomplete")
        samples = {}
        for k, (kx, _, _) in enumerate(POINTS, 1):
            for b in (1, 2):
                group = samples[f"{k},{b}"] = []
                for i in range(12):
                    for j in (i, i+32):
                        z = orbital(kx, b, j/32)*BOHR**-1.5
                        group.append([j, 1, 2, z.real, z.imag])
        (self.root/"points").write_text(json.dumps(samples))
        files["points"] = "points"
        manifest.write_text(json.dumps(data))
        result = validate_binding(manifest, self.store())
        self.assertEqual(result["status"], "producer_verified")
        self.assertEqual(result["solver_frame"], "unverified")
        store = AbacusCubeProvider(self.root, self.stru, type_to_z={1: 14, 2: 1},
                                   binding_manifest=manifest)
        states = [load_conditional_state(self.root, i) for i in (0, 1)]
        doc = compute_conditional_density(states, store, atom_index=1)["document"]
        self.assertEqual(doc["abacus_binding"]["status"], "producer_verified")
        (self.root/"echo").write_text("wavefunction_gauge: first_k")
        with self.assertRaisesRegex(ValueError, "gauge echo"):
            validate_binding(manifest, self.store())
        (self.root/"echo").write_text("wavefunction_gauge: native")
        data["sha256"] = {"scf.log": "invalid"}
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_binding(manifest, self.store())


    def test_route_rejects_shifted_reduced_and_full_states(self):
        shifted = POINTS.copy()
        shifted[:, 0] += 1/6
        for state in (_state((3, 1, 1), X[:, None, None], points=shifted),
                      _state((1, 1, 1), np.ones((1, 1, 1)), points=POINTS[:1]),
                      _state((3, 1, 1), X[:, None, None], np.zeros((3, 1, 1)), points=POINTS)):
            with self.assertRaises(ValueError):
                self.compute(state)
