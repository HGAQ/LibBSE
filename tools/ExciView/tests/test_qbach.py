"""Synthetic QBACH stdout matching the producer's non-XML projection tables."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exciview.dto_cli import main
from exciview.io.qbach import parse_qbach_log, qbach_amplitude_cube_to_density

SET = """ <nto_set size="2">
   <occupancy="0.5000000000 "/>
   <occupancy="0.7500000000 "/>
 </nto_set>
"""
SINGLE = """ <hole_projection index="1">
   <population="    0.900000 "/>
   <population="    0.100000 "/>
 </hole_projection>
 <electron_projection index="0">
   <population="    0.300000 "/>
 </elec_projection>
"""
TABLE = """ <sorted_hole size="2">
   <population="0.7500000000 "/>
   <population="0.5000000000 "/>
 </sorted_hole>
 <hole_projection index="0\t1\t
   <population="    0.900000    0.200000 "/>
   <population="    0.100000    0.800000 "/>
 <elec_projection index="0\t1\t
   <population="    0.200000    0.400000 "/>
"""
CUBE = """

1 -1 -.5 -.5
2 1 0 0
1 0 1 0
1 0 0 1
1 1 0 0 0
  6.00000e-01  8.00000e-01
"""


class QBACHTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "qbach.out"
        self.cube = self.root / "hole.0000001.cube"
        self.cube.write_text(CUBE)

    def parse(self, text):
        self.log.write_text(text)
        return parse_qbach_log(self.log)

    def test_steps(self):
        result = self.parse(
            '<iteration count="5">\n' + SET + SINGLE + "</iteration>\n"
            '<iteration count="6">\n' + SET + TABLE + "</iteration>\n"
        )
        a, b = result["frames"]
        self.assertEqual([a["iteration"], b["iteration"]], [5, 6])
        self.assertEqual(a["elec_projection"]["populations"], [[0.3]])
        self.assertEqual(b["sorted_hole"], [0.75, 0.5])
        self.assertEqual(b["hole_projection"]["indices"], [0, 1])
        self.assertEqual(b["hole_projection"]["populations"], [[0.9, 0.2], [0.1, 0.8]])
        self.assertEqual(b["elec_projection"]["populations"], [[0.2, 0.4]])
        np.testing.assert_array_equal(result["weights"][:, 0], [[0.5, 0.25]] * 2)

    def test_precision_and_alias(self):
        with self.assertWarnsRegex(UserWarning, "unity"):
            result = self.parse(
                SET.replace("0.7500000000", "1.0000000000")
                + SINGLE.replace("electron_projection", "elec_projection")
            )
        self.assertEqual(result["weights"][0, 0, 1], 0)

    def test_reject_corrupt(self):
        for bad in (
            "",
            SET.replace("2", "3"),
            SET.replace("</nto_set>", ""),
            SET.replace("0.5000000000", "nan"),
            SET.replace("0.5000000000", "1.5"),
            SINGLE,
            SET + SINGLE.replace("</elec_projection>", ""),
            SET + SINGLE.replace('   <population="    0.100000 "/>', ""),
            SET + TABLE,
            SET + TABLE.replace("0.200000    0.400000", "0.5") + "</iteration>",
            SET + TABLE.replace('size="2"', 'size="1"') + "</iteration>",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(bad)

    def test_fft_volume_scaling(self):
        # Two voxels of 3 bohr³ each, with a constant unit FFT modulus.
        self.cube.write_text(
            CUBE.replace("2 1 0 0", "2 3 0 0").replace(
                "6.00000e-01  8.00000e-01", "1.00000e+00  1.00000e+00"
            )
        )
        rho, info = qbach_amplitude_cube_to_density(self.cube)
        self.assertAlmostEqual(info["cell_volume_bohr3"], 6.0)
        self.assertAlmostEqual(info["raw_squared_integral"], 1.0)
        np.testing.assert_allclose(rho, 1 / 6)
        self.assertAlmostEqual(3 * rho.sum(), 1.0)

    def test_hole(self):
        for kwargs in ({"normalize": True}, {"cos2_theta": 0.5}):
            rho, info = qbach_amplitude_cube_to_density(self.cube, **kwargs)
            self.assertAlmostEqual(info["raw_squared_integral"], 0.5)
            self.assertAlmostEqual(rho.sum(), 1.0)
        for kwargs in ({"normalize": True, "cos2_theta": 0.5}, {"cos2_theta": 0}):
            with self.assertRaises(ValueError):
                qbach_amplitude_cube_to_density(self.cube, **kwargs)
        self.cube.write_text(CUBE.replace("6.00000", "-6.00000"))
        with self.assertRaises(ValueError):
            qbach_amplitude_cube_to_density(self.cube)

    def test_invalid_cube_leaves_no_directory(self):
        self.log.write_text(SET)
        self.cube.write_text(CUBE.replace("6.00000", "-6.00000"))
        prefix = self.root / "missing" / "out"
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(
                [
                    "import-qbach",
                    "--log",
                    str(self.log),
                    "--cubes-dir",
                    str(self.root),
                    "--output-prefix",
                    str(prefix),
                    "--write-density-cubes",
                ]
            )
        self.assertFalse(prefix.parent.exists())

    def test_import(self):
        from exciview.io.cube_tools import read_cube_grid_fast

        self.log.write_text(SET + SINGLE)
        main(
            [
                "import-qbach",
                "--log",
                str(self.log),
                "--cubes-dir",
                str(self.root),
                "--output-prefix",
                str(self.root / "out.npz"),
                "--write-density-cubes",
            ]
        )
        doc = json.loads((self.root / "out.json").read_text())
        self.assertEqual(doc["precision_mode"], "qbach_cos2")
        self.assertEqual(doc["excited_electrons"], [1.5])
        (entry,) = doc["cubes"]
        self.assertEqual(entry["field_representation"], "modulus")
        self.assertEqual(entry["output"]["field_representation"], "density")
        self.assertEqual(entry["output"]["file"], "out.hole.0000001.density.cube")
        path = self.root / entry["output"]["file"]
        density, header = read_cube_grid_fast(path)
        np.testing.assert_allclose(density.ravel(), [0.18, 0.32])
        np.testing.assert_array_equal(
            header.origin_angstrom, read_cube_grid_fast(self.cube)[1].origin_angstrom
        )
        self.assertEqual(self.cube.read_text(), CUBE)
        with self.assertRaises(ValueError):
            qbach_amplitude_cube_to_density(path)
        with np.load(self.root / "out.npz") as out:
            np.testing.assert_array_equal(out["cos2_theta"], [[[0.5, 0.75]]])
            np.testing.assert_array_equal(out["weights"], [[[0.5, 0.25]]])
