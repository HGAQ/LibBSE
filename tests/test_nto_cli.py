"""End-to-end NTO bundles on the conditional and ABACUS producer fixtures."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

import test_abacus_cubes
from exciview.analysis import nto
from exciview.analysis.conditional import OrbitalCubeStore, load_conditional_state
from exciview.io.cube_tools import BOHR_TO_ANGSTROM, read_cube_grid_fast
from exciview.io.libbse import convert_libbse_to_npz
from exciview.nto_cli import main
from exciview.results import sha256_file
from test_conditional import _cube_path, _geometry, _native_run, _orbital_cubes, _unit_orbitals
from test_libbse_io import write_libbse_run


class NTOCommand(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prefix = self.root / "out" / "s0"

    def invoke(self, source, *options, error=None):
        args = ["run", "--source", str(source), "--state", "0", "--output-prefix",
                str(self.prefix), *map(str, options)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            if error:
                with self.assertRaises(SystemExit):
                    main(args)
                self.assertIn(error, stderr.getvalue())
                return
            self.assertEqual(main(args), 0)
        doc = json.loads(Path(f"{self.prefix}.json").read_text())
        self.assertEqual(doc["arrays"]["sha256"], sha256_file(f"{self.prefix}.npz"))
        return doc

    def check_fields(self, source, store, *options):
        state = load_conditional_state(source, 0)
        result = nto.from_state(state)
        bands = dict(v_start=state.v_start, c_start=state.c_start)
        densities = nto.coherent_marginals(state.canonical_x_coefficients(), store, **bands)
        doc = self.invoke(source, "--orbitals", store.directory, "--pair", 1, 0, *options)
        self.assertAlmostEqual(doc["pair_retained_mass"], result.weights[1, 0])
        self.assertAlmostEqual(doc["pair_omitted_mass"], result.norm2 - result.weights[1, 0])
        self.assertEqual(doc["amplitude_convention"], state.amplitude_convention)
        self.assertEqual(doc["kpoints"], [list(state.get_k_coords(k)) for k in range(state.nk)])
        with np.load(f"{self.prefix}.npz", allow_pickle=False) as arrays:
            x = (arrays["hole"].conj()*arrays["sigma"][:, None]) @ arrays["electron"].transpose(0, 2, 1)
            np.testing.assert_allclose(x, state.canonical_x_coefficients(), rtol=0, atol=1e-14)
            np.testing.assert_allclose(arrays["fractions"].sum(), 1.)
        self.assertEqual(len(doc["cube_files"]), 4)
        pair = [abs(store.read_orbital(2, b)[0])**2 for b in (1, 2)]
        for item, ref in zip(doc["cube_files"], (*densities, *pair)):
            path = self.prefix.parent/item["file"]
            self.assertEqual(sha256_file(path), item["sha256"])
            values, header = read_cube_grid_fast(path)
            self.assertIn("bohr^-3", header.comments[1])
            np.testing.assert_allclose(values, ref * BOHR_TO_ANGSTROM**3, rtol=0, atol=1e-14)
            self.assertAlmostEqual(item["integral"], 1., places=9)
        return doc

    def test_fhiaims_reordered_and_grid_guards(self):
        _native_run(self.root, np.array([0.6j, 0.48, -0.64j]))
        rng = np.random.default_rng(8)
        grids = _unit_orbitals(rng.normal(size=(3, 2, 4, 3, 2)) + 1j)
        _orbital_cubes(self.root, grids)
        self.prefix = self.root / "scan_0.5"
        doc = self.check_fields(self.root, OrbitalCubeStore(self.root), "--producer", "fhiaims")
        self.assertEqual(doc["cube_files"][0]["file"], "scan_0.5.coherent.hole.cube")
        self.assertEqual(doc["cube_files"][-1]["file"], "scan_0.5.k1.i0.electron.cube")
        self.assertEqual(doc["kpoints"][1][0], -0.333333)
        self.invoke(self.root, "--producer", "libbse", error="producer")
        self.invoke(self.root, "--pair", 0, 0, error="require --orbitals")
        self.invoke(self.root, "--v-start", 2, error="band window")
        self.invoke(self.root, "--orbitals", self.root, "--pair", 3, 0, error="Invalid")
        cube = _cube_path(self.root, 2, 1)
        lines = cube.read_text().splitlines()
        lines[2] = "1 9 9 9"
        cube.write_text("\n".join(lines) + "\n")
        self.invoke(self.root, "--orbitals", self.root, "--force", error="common primitive")
        cube.unlink()
        self.invoke(self.root, "--orbitals", self.root, "--force", error="Missing orbital cube")

    def test_libbse_interference_and_invalid_norm(self):
        run = self.root/"run"
        write_libbse_run(run, [[0.6, 0.8j]], nc=2)
        _geometry(run)
        # Band 1 is outside the window. Virtuals interfere only at the first two voxels.
        grids = np.zeros((1, 4, 4, 3, 2), complex)
        grids[0, 1, 0, 1, 0] = 1
        grids[0, 2, 0, 0] = np.array([1, 1])/np.sqrt(2)
        grids[0, 3, 0, 0] = np.array([-1j, 1j])/np.sqrt(2)
        _orbital_cubes(run, grids)
        options = ["--orbitals", run, "--cube-output-unit", "angstrom^-3"]
        doc = self.invoke(run, *options)
        self.assertEqual(len(doc["cube_files"]), 2)
        values, _ = read_cube_grid_fast(self.prefix.with_suffix(".coherent.electron.cube"))
        np.testing.assert_allclose(values[0, 0], [.98, .02], atol=1e-14, rtol=0)
        digest = sha256_file(self.prefix.with_suffix(".json"))
        _orbital_cubes(run, grids * 2)
        self.invoke(run, *options, "--force", error="Invalid orbital norm")
        self.assertEqual(sha256_file(self.prefix.with_suffix(".json")), digest)

    def test_libbse_and_archive_protection(self):
        run = self.root/"run"
        write_libbse_run(run, [[0.6j, 0.8]])
        archive = self.root/"stored.npz"
        convert_libbse_to_npz(run, archive, 2, 3)
        doc = self.invoke(run, "--producer", "libbse", "--spin", "singlet", "--bse-mode", "tda")
        self.assertEqual(doc["amplitude_convention"], "pv_pc_conj")
        self.invoke(archive, error="already exists")
        exported = self.invoke(archive, "--force")
        self.assertEqual(exported["source_sha256"][str(archive.resolve())], sha256_file(archive))
        self.assertEqual(doc["participation"], exported["participation"])
        self.prefix = archive.with_suffix("")
        self.invoke(archive, "--force", error="overlaps an input")

    def test_legacy_gauges_weights_only(self):
        archive = self.root/"legacy.npz"
        for gauge in ("first_k", "unknown"):
            np.savez(archive, coefficients=np.array([[[[1j]]]]), kmesh=[1, 1, 1],
                     v_start=1, c_start=2, kpoints=np.zeros((1, 3)), energies_ry=[0.1],
                     wavefunction_gauge=gauge)
            doc = self.invoke(archive, "--force")
            self.assertEqual(doc["wavefunction_gauge"], gauge)
            self.assertEqual(doc["participation"], 1.)
            self.invoke(archive, "--orbitals", self.root, "--force", error="native")

    def test_abacus_native_and_first_k(self):
        fixture = test_abacus_cubes.CubeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        control = fixture.run_files()
        manifest = fixture.root/"binding.json"
        manifest.write_text('{"type_to_z":{"1":"Si","2":"H"}}')
        options = ["--orbital-format", "abacus", "--stru-out", fixture.stru,
                   "--binding-manifest", manifest]
        doc = self.check_fields(fixture.root, fixture.store(), *options)
        self.assertEqual(doc["abacus_binding"]["status"], "incomplete")
        self.assertEqual(doc["source_sha256"][str(manifest.resolve())], sha256_file(manifest))
        control.write_text(control.read_text().replace("native", "first_k"))
        self.invoke(fixture.root, "--orbitals", fixture.root, *options, error="native")
