import tempfile
import unittest
from pathlib import Path

import numpy as np

from exciview.analysis.mulliken import analyze_mulliken_output, generate_mulliken_inputs
from exciview.data import Exciton
from exciview.io.aims_parser import parse_mulliken_file, parse_snippet_for_mapping


def make_exciton():
    state = Exciton(0, 2, 1, 1, (2, 1, 1))
    state.v_start = 2
    state.c_start = 3
    state.weights = np.array([[[0.75]], [[0.25]]])
    return state


def write_mulliken(path, point, populations):
    lines = []
    for point_number in (1, 2):
        lines.append(
            f"k point number: {point_number}: ( {point[0]:.8f} {point[1]:.8f} {point[2]:.8f} )"
        )
        lines.append("    State       eigenvalue  occ.number atom       total")
        for band, atom_values in populations.items():
            lines.append(f"    State {band}")
            for atom, (total, orbitals) in atom_values.items():
                values = " ".join(f"{value:.8f}" for value in orbitals)
                lines.append(f"{band} 0.0 0.0 {atom} {total:.8f} {values}")
    Path(path).write_text("\n".join(lines) + "\n")


class MullikenTests(unittest.TestCase):
    def test_retained_mass_mapping_and_fail_closed_population_analysis(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            state = make_exciton()
            snippet = directory / "mulliken_snippet.in"
            generation = generate_mulliken_inputs(state, 1.0, snippet)
            self.assertEqual(generation["count"], 2)
            self.assertEqual(parse_snippet_for_mapping(snippet), [0, 1])

            write_mulliken(
                directory / "bandmlk1001.out",
                (0.0, 0.0, 0.0),
                {
                    2: {1: (0.8, [0.8, 0.0]), 2: (0.2, [0.2, 0.0])},
                    3: {1: (0.3, [0.0, 0.3]), 2: (0.7, [0.0, 0.7])},
                },
            )
            write_mulliken(
                directory / "bandmlk1002.out",
                (0.5, 0.0, 0.0),
                {
                    2: {1: (0.4, [0.4, 0.0]), 2: (0.6, [0.6, 0.0])},
                    3: {1: (0.9, [0.0, 0.9]), 2: (0.1, [0.0, 0.1])},
                },
            )
            output = directory / "analysis.dat"
            report = analyze_mulliken_output(
                state,
                str(directory / "bandmlk{:04d}.out"),
                1001,
                snippet,
                output_file=output,
                bundle_prefix=directory / "mulliken-result",
            )
            np.testing.assert_allclose(report["hole_atoms"], [0.7, 0.3])
            np.testing.assert_allclose(report["electron_atoms"], [0.45, 0.55])
            self.assertAlmostEqual(report["hole_population_sum"], 1.0)
            self.assertAlmostEqual(report["electron_population_sum"], 1.0)
            self.assertTrue(output.is_file())
            self.assertEqual(report["bundle"]["document"]["kind"], "periodic_bse_mulliken")
            with np.load(report["bundle"]["npz"]) as arrays:
                np.testing.assert_allclose(arrays["hole_atoms"], [0.7, 0.3])
            original = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "already exists"):
                analyze_mulliken_output(
                    state,
                    str(directory / "bandmlk{:04d}.out"),
                    1001,
                    snippet,
                    output_file=output,
                )
            self.assertEqual(output.read_bytes(), original)

            (directory / "bandmlk1002.out").unlink()
            output.unlink()
            with self.assertRaises(FileNotFoundError):
                analyze_mulliken_output(
                    state,
                    str(directory / "bandmlk{:04d}.out"),
                    1001,
                    snippet,
                    output_file=output,
                )
            self.assertFalse(output.exists())

    def test_rejects_conflicting_duplicate_rows_and_bad_snippets(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            path = directory / "bad.out"
            write_mulliken(
                path,
                (0.0, 0.0, 0.0),
                {2: {1: (1.0, [1.0, 0.0])}},
            )
            text = path.read_text().replace(
                "2 0.0 0.0 1 1.00000000 1.00000000 0.00000000\n",
                "2 0.0 0.0 1 1.00000000 1.00000000 0.00000000\n",
                1,
            )
            lines = text.splitlines()
            lines[-1] = "2 0.0 0.0 1 0.90000000 0.90000000 0.00000000"
            path.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                parse_mulliken_file(path)

            snippet = directory / "bad.in"
            snippet.write_text("output band_mulliken 0 0 0 0 0 0 2 K_0 K_1\n")
            with self.assertRaisesRegex(ValueError, "label"):
                parse_snippet_for_mapping(snippet)

            state = make_exciton()
            snippet = directory / "coordinates.in"
            generate_mulliken_inputs(state, 1.0, snippet)
            snippet.write_text(snippet.read_text().replace("0.50000000", "0.25000000"))
            with self.assertRaisesRegex(ValueError, "coordinates do not match"):
                analyze_mulliken_output(
                    state,
                    str(directory / "bandmlk{:04d}.out"),
                    1001,
                    snippet,
                    output_file=directory / "coordinates.dat",
                )
            self.assertFalse((directory / "coordinates.dat").exists())

            generate_mulliken_inputs(state, 1.0, snippet)
            with self.assertRaisesRegex(ValueError, "ranges overlap"):
                analyze_mulliken_output(
                    state,
                    str(directory / "bandmlk{:04d}.out"),
                    1001,
                    snippet,
                    v_start=2,
                    c_start=2,
                    output_file=directory / "overlap.dat",
                )


if __name__ == "__main__":
    unittest.main()
