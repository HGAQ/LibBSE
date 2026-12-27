"""Independent ABACUS response writers, routing and negative controls."""

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

import test_abacus_cubes
from exciview import conditional_cli, nto_cli
from exciview._constants import RYDBERG_TO_EV
from exciview.main import main
from exciview.analysis.conditional import (
    _verified_provenance, compute_conditional_density, load_conditional_states,
)
from exciview.io.abacus_lr import (
    convert_first_k_to_native, read_abacus_lr, read_abacus_lr_metadata, read_abacus_lr_states,
)


def write_run(root, *, grid=(1, 1), nb=1, nv=3, nc=5, core=2, nk=3, gamma=False,
              bse=False, full=False, spin="singlet", step=None, ns=2):
    """Emit writer order by walking occupied and virtual blocks on each rank."""
    root.mkdir()
    h = core+nv
    bands = h+nc
    nr, npcol = grid
    solver = "ks-lr" if nb > 1 else "lr"
    (root/"INPUT.info").write_text(f"""INPUT_PARAMETERS
esolver_type {solver}
calculation nscf
xc_kernel {'bse' if bse else 'pbe'}
lr_solver {'elpa' if bse else 'dav'}
out_wfc_lr 1
kpar 1
nspin 1
gamma_only {int(gamma)}
nb2d {nb if nb > 1 else 0}
nelec 0
nbands {bands}
nocc {nv}
nvirt {nc}
lr_nstates {ns} # resolved
lr_target_spin {spin}
bse_spin_types {spin}
bse_tda {'full' if full else 'tda'}
abs_gauge none
""")
    (root/"running_nscf.log").write_text(f"""DSIZE = {nr*npcol}
Autoset the number of electrons = {2*h}
nkstot = {nk}
nspin = 1
Setting LR-TDDFT parameters:
full occupied bands in largest spin channel: {h}
shared core bands omitted from LR window: {core}
number of occupied bands: {nv}
number of virtual bands: {nc}
number of Atom orbitals (LCAO-basis size): {bands}
number of KS bands: {bands}
number of KS bands in LR window: {nv+nc}
number of excited states to be solved: {ns}
Finish Time  : Wednesday
""")
    (root/"KPT.info").write_text(f"nkstot now = {nk}\nKPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT\n"
                                 + "".join(f"{k+1} {k/nk:.8f} 0 0 {1/nk:.4f}\n" for k in range(nk)))
    suffix = spin + ("" if step is None else f"_step{step}")
    energy = root/f"Excitation_Energy_{'full_' if full else ''}{suffix}.dat"
    energy.write_text(" ".join(f"{.3+i/10:.{8 if bse else 16}e}" for i in range(ns))+" \n")
    rng = np.random.default_rng(160)
    expected = []
    for sector in (("full_X_", "full_Y_") if full else ("",)):
        x = rng.normal(size=(ns, nk, nv, nc))
        if not gamma:
            x = x + 1j*rng.normal(size=x.shape)
        x *= ({"": 1., "full_X_": 1.25, "full_Y_": .75}[sector]
              /np.linalg.norm(x.reshape(ns, -1), axis=1))[:, None, None, None]
        rounded = np.empty_like(x)
        for r in range(nr*npcol):
            a, b = divmod(r, npcol)
            path = root/f"Excitation_Amplitude_{sector}{suffix}_{r+1}.dat"
            with path.open("w") as out:
                for i in range(ns):
                    for k in range(nk):
                        for j in range(b*nb, nv, npcol*nb):
                            for v in range(j, min(j+nb, nv)):
                                for l in range(a*nb, nc, nr*nb):
                                    for c in range(l, min(l+nb, nc)):
                                        z = x[i, k, v, c]
                                        re, im = f"{z.real:.8e}", f"{z.imag:.8e}"
                                        out.write(re+" " if gamma else f"({re},{im}) ")
                                        rounded[i, k, v, c] = float(re) if gamma else complex(float(re), float(im))
                    out.write("\n")
                out.write("\n")
        expected.append(rounded)
    return expected


class Reader(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.out = self.base/"OUT.lr"

    def test_prepare_rejects_lr_before_writing_aims_snippets(self):
        write_run(self.out)
        for command in ("mulliken", "average"):
            output = self.base / command
            with self.subTest(command=command), redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main([command, "prepare", "--source", str(self.out),
                                       "--output", str(output)]), 1)
                self.assertIn("ABACUS LR", err.getvalue())
                self.assertFalse(output.exists())

    def test_grids_and_windows(self):
        for i, (grid, nb, nv, nc) in enumerate([
            ((1, 1), 1, 3, 5), ((1, 2), 1, 3, 5), ((2, 2), 1, 3, 5),
            ((2, 3), 1, 4, 3), ((2, 3), 2, 5, 3), ((2, 3), 2, 2, 1),
        ]):
            with self.subTest(grid=grid, nb=nb, nv=nv):
                root = self.base/f"OUT.lr{i}"
                x, = write_run(root, grid=grid, nb=nb, nv=nv, nc=nc)
                layout = None
                if nb == 2:
                    with self.assertRaisesRegex(ValueError, "layout"):
                        read_abacus_lr(root, 0)
                    layout = dict(nprows=2, npcols=3, nb=2)
                states = load_conditional_states(root, [1, 0], lr_layout=layout)
                self.assertIs(states[0].run_metadata, states[1].run_metadata)
                for s in states:
                    np.testing.assert_array_equal(s.coefficients, x[s.id])
                    self.assertEqual((s.v_start, s.c_start), (3, nv+3))
                    self.assertEqual(s.get_k_coords(2), (2/3, 0, 0))
                    self.assertEqual(s.k_points[0].weight, 1/3)
                    self.assertEqual(s.wavefunction_gauge, "native")

    def test_gamma_and_optics(self):
        for gamma in (True, False):
            root = self.base/f"OUT.{gamma}"
            x, = write_run(root, nk=1, gamma=gamma, spin="triplet", step=4)
            path = root/"trans_analysis_triplet_tda.dat"
            path.write_text("State   Excitation Energy (Ry, eV)   Transition dipole    Oscillator strength\n---\n"
                            + "".join(f"{i} {w:.17g} {w*13.605698:.17g} 1 2 3 0.1\n"
                                      for i, w in enumerate((.3, .4)))+"---\nState  Occupied orbital\nignored\n")
            s = read_abacus_lr(root, 0, step=4, spin="triplet")
            np.testing.assert_array_equal(s.coefficients, x[0])
            self.assertEqual(np.isrealobj(s.coefficients), gamma)
            self.assertEqual(s.run_metadata.energies_ev[0], .3*RYDBERG_TO_EV)
            self.assertEqual(s.run_metadata.oscillator_strengths[1], .1)
            self.assertFalse(s.run_metadata.energies_ry.flags.writeable)
            original = path.read_text()
            for bad in (original.replace(" 0.1\n", " nan\n"), original.replace("1 2 3", "1 1e999 3"),
                        original.replace(f"{.3*13.605698:.17g}", f"{.3*RYDBERG_TO_EV:.17g}"),
                        original.replace("\n1 ", "\n0 ")):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_abacus_lr(root, 0)

    def test_both_and_truncated_y(self):
        x, y = write_run(self.out, bse=True, full=True, grid=(1, 2))
        tda = self.base/"OUT.tda"
        write_run(tda, bse=True, grid=(1, 2))
        for p in tda.glob("Excitation*"):
            shutil.copy(p, self.out)
        settings = self.out/"INPUT.info"
        settings.write_text(settings.read_text().replace("bse_tda full", "bse_tda both"))
        with self.assertRaisesRegex(ValueError, "mode"):
            read_abacus_lr(self.out, 1)
        s = read_abacus_lr(self.out, 1, mode="full")
        np.testing.assert_array_equal(s.coefficients, x[1])
        np.testing.assert_array_equal(s.coefficients_y, y[1])
        self.assertIsNone(s.weights)
        self.assertIsNone(s.run_metadata.oscillator_strengths)
        self.assertEqual(s.run_metadata.to_run_summary()["optics"], "unavailable")
        with self.assertRaisesRegex(ValueError, "TDA"):
            compute_conditional_density(s, self.base, position=[0, 0, 0])
        path = self.out/"Excitation_Amplitude_full_Y_singlet_2.dat"
        path.write_text(path.read_text().splitlines()[0]+"\n")
        with self.assertRaises(ValueError):
            read_abacus_lr(self.out, 0, mode="full")

    def test_gauge_and_orientation(self):
        write_run(self.out, bse=True, grid=(1, 2))
        s = read_abacus_lr(self.out, 1)
        x = s.coefficients.copy()
        phases = np.exp(1j*np.arange(30).reshape(3, 10)**2)
        c = np.eye(10)*phases[:, None, :]
        p = phases[0]/phases
        expected = x*p[:, 2:5, None].conj()*p[:, None, 5:]
        native = convert_first_k_to_native(s, c)
        np.testing.assert_allclose(native.coefficients, expected, atol=1e-15)
        self.assertGreater(np.linalg.norm(native.coefficients-x), .1)
        self.assertGreater(np.linalg.norm(native.coefficients-x*p[:, 2:5, None]*p[:, None, 5:].conj()), .1)
        np.testing.assert_array_equal(s.coefficients, x)
        self.assertEqual(s.wavefunction_gauge, "first_k")
        self.assertEqual(native.wavefunction_gauge, "native")
        with self.assertRaises(ValueError):
            convert_first_k_to_native(native, c)
        c[1, :, 5] *= 1e-11
        with self.assertRaisesRegex(ValueError, "overlap"):
            convert_first_k_to_native(s, c)

    def test_rank_and_token_failures(self):
        write_run(self.out, grid=(1, 2))
        a = self.out/"Excitation_Amplitude_singlet_1.dat"
        b = self.out/"Excitation_Amplitude_singlet_2.dat"
        first, second = a.read_text(), b.read_text()
        b.unlink()
        with self.assertRaises(ValueError):
            read_abacus_lr(self.out, 0)
        b.write_text(second)
        for suffix in ("02", "3", "4", "0"):
            extra = self.out/f"Excitation_Amplitude_singlet_{suffix}.dat"
            extra.write_text(second)
            with self.assertRaises(ValueError):
                read_abacus_lr(self.out, 0)
            extra.unlink()
        a.write_text(second)
        b.write_text(first)
        with self.assertRaisesRegex(ValueError, "width"):
            read_abacus_lr(self.out, 0)
        b.write_text(second)
        for token in ("(nan,0)", "1", "(1,2)garbage", "(1,2", "(1e999,1)", "(0,0)"):
            a.write_text(first.replace(first.split()[0], token))
            with self.assertRaises(ValueError):
                read_abacus_lr(self.out, 1)

    def test_equal_width_permutation_requires_reference(self):
        write_run(self.out, grid=(1, 2), nv=4, nc=4)
        s = read_abacus_lr(self.out, 0)
        a, b = s.run_metadata.shards[0]
        first, second = a.read_bytes(), b.read_bytes()
        a.write_bytes(second)
        b.write_bytes(first)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            _verified_provenance(s, None, s.provenance)
        wrong = read_abacus_lr(self.out, 0)
        self.assertGreater(np.linalg.norm(wrong.coefficients-s.coefficients), 1)
        self.assertGreater(np.linalg.norm(s.coefficients.swapaxes(1, 2)-s.coefficients), .1)

    def test_layout_and_producer_failures(self):
        write_run(self.out, grid=(1, 2))
        for layout in ({}, [1, 2, 1], *(dict(nprows=a, npcols=b, nb=n) for a, b, n in
                                         [(2, 1, 1), (1, 1, 1), (1, 2, 2), (1, 2, 0),
                                          (True, 2, 1), (1, 2., 1), (-1, -2, 1)])):
            with self.assertRaises(ValueError):
                read_abacus_lr_metadata(self.out, layout=layout)
        for filename in ("INPUT.info", "running_nscf.log", "KPT.info"):
            path = self.out/filename
            text = path.read_text()
            path.unlink()
            with self.assertRaises(ValueError):
                read_abacus_lr(self.out, 0)
            path.write_text(text)
        for file, old, new in [
            ("INPUT.info", "nspin 1", "nspin 2"), ("INPUT.info", "dav", "plot"),
            ("INPUT.info", "dav", "spectrum"), ("INPUT.info", "kpar 1", "kpar 2"),
            ("INPUT.info", "kpar 1", "kpar 1\nbse_use_fine_kgrid 1"),
            ("INPUT.info", "nocc 3", "nocc 2"), ("INPUT.info", "nocc 3", "nocc 3\nnocc 2"),
            ("running_nscf.log", "Finish", "Stopped"), ("running_nscf.log", "window: 2", "window: 3"),
            ("KPT.info", "0.66666667", "0.33333333"), ("KPT.info", "0.66666667", "0.70000000"),
        ]:
            path = self.out/file
            text = path.read_text()
            path.write_text(text.replace(old, new))
            with self.assertRaises(ValueError, msg=new):
                read_abacus_lr(self.out, 0)
            path.write_text(text)
        (self.out/"libbse.in").touch()
        with self.assertRaises(ValueError):
            load_conditional_states(self.out, [0])

    def test_coarse_and_step(self):
        write_run(self.out, step=2)
        path = self.out/"kpts_coarse.dat"
        path.write_text("kpts_coarse:3 rows\n0 0 0 0 | 0 0 0 | 1\n1 0 0 0 | .333333 0 0 | 1\n"
                        "2 0 0 0 | -.333333 0 0 | 1\n")
        for p in self.out.glob("Excitation*"):
            shutil.copy(p, self.out/p.name.replace("step2", "step3"))
        with self.assertRaisesRegex(ValueError, "step"):
            read_abacus_lr(self.out, 0)
        s, = read_abacus_lr_states(self.out, [0], mesh=[3, 1, 1], step=2)
        self.assertEqual(s.run_metadata.step, 2)
        path.write_text(path.read_text().replace("-.333333", ".333333"))
        with self.assertRaises(ValueError):
            read_abacus_lr(self.out, 0, step=2)

    def test_resolved_defaults_and_ordered_log(self):
        write_run(self.out, nv=1, nc=2, nk=1, core=0)
        settings = self.out/"INPUT.info"
        settings.write_text(settings.read_text().replace("nocc 1", "nocc -1").replace("nvirt 2", "nvirt 9")
                            .replace("lr_nstates 2", "lr_nstates -1").replace("nbands 3", "nbands 0"))
        log = self.out/"running_nscf.log"
        log.write_text(log.read_text().replace("electrons = 2", "electrons = 2.000000015"))
        meta = read_abacus_lr_metadata(self.out)
        self.assertEqual((meta.nv, meta.nc, meta.nstates), (1, 2, 2))
        with log.open("a") as stream:
            stream.write("KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT\n1 0.5 0 0 1\n")
        with self.assertRaisesRegex(ValueError, "mesh"):
            read_abacus_lr(self.out, 0)

    def test_native_lr_restart_and_layout_proof(self):
        fixture = test_abacus_cubes.CubeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        root = fixture.root
        out = root/"OUT.lr"
        write_run(out, nv=1, nc=1, core=0, grid=(1, 2))
        shutil.copy(fixture.stru, root/"stru_out")
        with (out/"INPUT.info").open("a") as stream:
            stream.write("read_file_dir .\n")
        log = out/"running_nscf.log"
        log.write_text(log.read_text().replace("DSIZE = 2", ""))
        with self.assertRaisesRegex(ValueError, "layout"):
            read_abacus_lr(out, 0)
        layout = dict(nprows=1, npcols=2, nb=1)
        state = read_abacus_lr(out, 0, layout=layout, ks_dir=root)
        self.assertEqual(state.run_metadata.source_kind, "abacus_lr")
        self.assertEqual(state.wavefunction_gauge, "native")
        with self.assertRaisesRegex(ValueError, "manifest"):
            fixture.compute(state)
        fixture.ks.write_text(fixture.ks.read_text().replace("0.6 ", "-0.6 ", 1))
        with self.assertRaisesRegex(ValueError, "coefficient"):
            read_abacus_lr(out, 0, layout=layout, ks_dir=root)

    def test_multiple_channels_and_layout_json(self):
        write_run(self.out, bse=True)
        second = self.base/"OUT.triplet"
        write_run(second, spin="triplet", bse=True)
        for path in second.glob("Excitation*"):
            shutil.copy(path, self.out)
        settings = self.out/"INPUT.info"
        settings.write_text(settings.read_text().replace("bse_spin_types singlet", "bse_spin_types singlet triplet"))
        with self.assertRaisesRegex(ValueError, "spin"):
            read_abacus_lr(self.out, 0)
        self.assertEqual(read_abacus_lr(self.out, 0, spin="triplet").run_metadata.spin, "triplet")
        path = self.base/"layout.json"
        for text in ("null", '{"nprows":1,"npcols":1,"nb":1,"nb":1}', '{"nprows":1,"npcols":1,"nb":1,"P":1}'):
            path.write_text(text)
            with self.assertRaises(ValueError):
                read_abacus_lr(self.out, 0, spin="triplet", layout=path)

    def test_cli_binding(self):
        fixture = test_abacus_cubes.CubeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        root = fixture.root
        out = root/"OUT.lr"
        write_run(out, bse=True, nv=1, nc=1, core=0)
        shutil.copy(fixture.stru, root/"stru_out")
        original = root/"librpa.d"
        original.mkdir()
        for path, name in [(fixture.bands, "band_out"), (fixture.ks, "KS_eigenvector"), (fixture.stru, "stru_out")]:
            shutil.copy(path, original/(name+".txt"))
        raw = read_abacus_lr(out, 0)
        with self.assertRaisesRegex(ValueError, "native"):
            fixture.compute(raw)
        manifest = root/"binding.json"
        manifest.write_text(json.dumps(dict(type_to_z={"1": "Si", "2": "H"}, restart_dir=".", lat0=8,
                                            files=dict(scf_log="scf.log", get_wf_log="get_wf.log"))))
        layout = root/"layout.json"
        layout.write_text('{"nprows":1,"npcols":1,"nb":1}')
        args = list(map(str, ["run", "--source", out, "--producer", "abacus-lr", "--state", 0,
                              "--lr-layout", layout, "--ks-dir", root, "--orbitals", root,
                              "--orbital-format", "abacus", "--stru-out", fixture.stru,
                              "--binding-manifest", manifest]))
        with redirect_stdout(io.StringIO()):
            for cli, name, extra in [(conditional_cli, "cond", ["--position", "0", "0", "0"]),
                                     (nto_cli, "nto", ["--pair", "1", "0"])]:
                self.assertEqual(cli.main([*args, "--output-prefix", str(root/name), *extra]), 0)
                doc = json.loads((root/(name+".json")).read_text())
                self.assertEqual(doc["run"]["original_gauge"], "first_k")
                self.assertEqual(doc["wavefunction_gauge"], "native")
                self.assertIn("G1", doc["abacus_binding"])
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            nto_cli.main([*args, "--output-prefix", str(root/"bad"), "--pair", "-1", "0",
                          "--orbitals", str(root/"missing")])
        self.assertIn("Invalid or zero-weight", err.getvalue())
        fixture.ks.write_text(fixture.ks.read_text()+"\n")
        with self.assertRaises(ValueError):
            read_abacus_lr(out, 0, ks_dir=root)
