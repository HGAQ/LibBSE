import json
import shutil
import subprocess
import sys
from pathlib import Path

from abacus_fixture import Fixture
from exciview.io.abacus_binding import convert_eband_vxc, stage_abacus_librpa_v0
from exciview.results import sha256_file


# Pinned ABACUS c99da0f0c5, tests/08_RI/60_LIBRPA_RPA_READER_V1/eband_vxc.ref
VXC = """# ABACUS version: v3.11.0-beta15
# Written at 2026-12-13 16:40:01
# Ionic_Step 1, Energy: -34.21719072 eV
# e_{ikn} = <psi_{ikn} | V_xc | psi_{ikn}> in the KS orbital basis
# units: columns are e/2 in Hartree and e in eV; data rows follow nk, nspin0, nbands
2
1
2
-4.0271632676489633e-01 -1.0958473443264992e+01
-5.2768632121966796e-01 -1.4359081450491589e+01
-4.4995197208391907e-01 -1.2243821293356467e+01
-4.4995197207830134e-01 -1.2243821293203601e+01
"""


class StagingTests(Fixture):
    def setUp(self):
        super().setUp()
        self.scf_dir = self.root/"OUT.scf"
        self.raw = self.root/"OUT.librpa"
        self.solver = self.root/"solver"
        self.analysis = self.root/"analysis"
        self.scf_dir.mkdir()
        self.raw.mkdir()
        self.vxc = self.scf_dir/"eband_vxc.txt"
        self.vxc.write_text("# raw\n3\n1\n2\n"+"1 27.2114\n"*6)
        shutil.copyfile(self.stru, self.raw/"stru_out.txt")
        shutil.copyfile(self.bands, self.raw/"band_out.txt")
        shutil.copyfile(self.ks, self.raw/"KS_eigenvector.txt")
        velocity = "3\n1\n2\n2\n"+"".join(f"{d} {k} 1\n"+"0 0\n"*4
                                            for k in (1, 2, 3) for d in (1, 2, 3))
        (self.raw/"velocity_matrix.txt").write_text(velocity)
        for name, n in (("Cs_data", 2), ("Cs_shrinked_data", 1)):
            (self.raw/f"{name}_1.txt").write_text("2 0\n"+"".join(
                f"{i} {i} 0 0 0 1\n1 {n}\n"+"1\n"*n for i in (1, 2)))
        for name, dims, count in (("shrink_sinvS_0", "2 4 1 1 1 2", 2),
                                  ("coulomb_mat_1", "2 1 1 1 1", 1),
                                  ("coulomb_cut_1", "2 1 1 1 1", 1),
                                  ("coulomb_unshrinked_cut_1", "4 1 2 1 2", 4)):
            second = {"2 4 1 1 1 2": "2 4 2 2 3 4", "2 1 1 1 1": "2 2 2 2 2",
                      "4 1 2 1 2": "4 3 4 3 4"}[dims]
            (self.raw/f"{name}.txt").write_text("3\n"+"".join(
                f"{block}\n{k} 0.333333\n"+"1 0\n"*count
                for k in (1, 2, 3) for block in (dims, second)))

    def stage(self):
        return stage_abacus_librpa_v0(self.scf_dir, self.raw, self.solver, self.analysis)

    def test_real_header_and_invalid_frames(self):
        output = self.root/"vxc_out"
        self.vxc.write_text("\n"+VXC.rstrip())
        convert_eband_vxc(self.vxc, output, nk=2, nb=2)
        self.assertEqual(output.read_text(), VXC[VXC.index("\n2\n")+1:])
        output.unlink()
        for bad in (VXC*2, VXC+"0 0\n", VXC+"# tail", VXC.replace("-1.095", "-2.095"),
                    VXC.replace("2\n1\n2", "2\n2\n2"), VXC.replace("-1.0958473443264992e+01", "nan")):
            self.vxc.write_text(bad)
            with self.assertRaises(ValueError):
                convert_eband_vxc(self.vxc, output, nk=2, nb=2)
            self.assertFalse(output.exists())

    def test_cli_views_and_hashes(self):
        before = {p: sha256_file(p) for p in [*self.raw.iterdir(), self.vxc]}
        script = Path(__file__).resolve().parents[1]/"tools/stage_abacus_librpa.py"
        subprocess.run([sys.executable, str(script), "--scf", self.scf_dir, "--librpa", self.raw,
                        "--solver", self.solver, "--analysis", self.analysis],
                       cwd=self.root, check=True, capture_output=True)
        self.assertEqual(before, {p: sha256_file(p) for p in before})
        manifest = json.loads((self.analysis/"abacus_stage.json").read_text())
        for path, item in manifest["aliases"].items():
            self.assertEqual(sha256_file(path), item["sha256"])
            self.assertEqual(sha256_file(item["source"]), item["source_sha256"])
        self.assertEqual(list(self.solver.glob("KS*")), [self.solver/self.ks.name])
        self.assertTrue(all((self.solver/name).is_file() for name in
                            ("band_out", "stru_out", "velocity_matrix", "vxc_out")))
        self.assertFalse((self.solver/"bz_sampling_out").exists())
        self.assertEqual((self.analysis/"bz_sampling_out").read_text().splitlines()[-1].split(),
                         ["3", str(1/3), str(2/3), "0.0", "0.0"])
        with self.assertRaises(ValueError):
            self.stage()

    def test_ri_rank_and_auxiliary_mismatch(self):
        duplicate = self.raw/"Cs_data_01.txt"
        shutil.copyfile(self.raw/"Cs_data_1.txt", duplicate)
        with self.assertRaises(ValueError):
            self.stage()
        duplicate.unlink()
        shutil.copyfile(self.raw/"coulomb_mat_1.txt", self.raw/"coulomb_unshrinked_cut_1.txt")
        with self.assertRaisesRegex(ValueError, "auxiliary"):
            self.stage()
        self.assertFalse(self.solver.exists())


    def test_current_one_based_overlap_and_invalid_vxc(self):
        (self.raw/"shrink_sinvS_0.txt").rename(self.raw/"shrink_sinvS_1.txt")
        raw = self.vxc.read_text()
        self.vxc.write_text(raw*2)
        with self.assertRaises(ValueError):
            self.stage()
        self.assertFalse(self.solver.exists())
        self.assertFalse(self.analysis.exists())
        self.vxc.write_text(raw)
        self.stage()
        self.assertTrue((self.solver/"shrink_sinvS_1.txt").is_file())
