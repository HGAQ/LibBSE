import tempfile
import unittest
from pathlib import Path

import numpy as np

from exciview.analysis.mulliken import analyze_mulliken_output, generate_mulliken_inputs
from exciview.data import Exciton
from exciview.io.aims_parser import parse_mulliken_file, parse_snippet_for_mapping
from exciview.io.libbse import _read_mulliken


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
    def test_many_atoms_allow_accumulated_decimal_roundoff(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            state = make_exciton()
            snippet = directory / "mulliken_snippet.in"
            generate_mulliken_inputs(state, 1.0, snippet)
            count = 301
            rounded = round(1 / count, 7)
            self.assertGreater(rounded * count - 1, 1e-5)
            populations = {band: {atom: (rounded, [rounded, 0]) for atom in range(1, count + 1)}
                           for band in (2, 3)}
            pattern = str(directory / "bandmlk{:04d}.out")
            for index, point in enumerate(((0, 0, 0), (0.5, 0, 0)), 1001):
                write_mulliken(pattern.format(index), point, populations)
            report = analyze_mulliken_output(state, pattern, 1001, snippet,
                                             output_file=directory / "analysis.dat")
            self.assertAlmostEqual(report["hole_population_sum"], rounded * count)
            populations[2][1] = (rounded + 0.0002, [rounded + 0.0002, 0])
            write_mulliken(pattern.format(1001), (0, 0, 0), populations)
            with self.assertRaisesRegex(ValueError, "do not sum to one"):
                analyze_mulliken_output(state, pattern, 1001, snippet,
                                        output_file=directory / "bad.dat")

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
                (-0.5, 0.0, 0.0),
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
                bundle_prefix=directory / "scan_0.5",
            )
            np.testing.assert_allclose(report["hole_atoms"], [0.7, 0.3])
            np.testing.assert_allclose(report["electron_atoms"], [0.45, 0.55])
            self.assertAlmostEqual(report["hole_population_sum"], 1.0)
            self.assertAlmostEqual(report["electron_population_sum"], 1.0)
            self.assertTrue(output.is_file())
            self.assertEqual(report["bundle"]["document"]["kind"], "periodic_bse_mulliken")
            self.assertEqual(report["bundle"]["json"].name, "scan_0.5.json")
            self.assertEqual(report["bundle"]["npz"].name, "scan_0.5.npz")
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
            input_file = directory / "bandmlk1001.out"
            alias = directory / "scan_0.7.json"
            alias.symlink_to(input_file)
            with self.assertRaisesRegex(ValueError, "overlaps an input"):
                analyze_mulliken_output(
                    state, str(directory / "bandmlk{:04d}.out"), 1001, snippet,
                    output_file=output, bundle_prefix=directory / "scan_0.7", force=True,
                )
            self.assertTrue(alias.is_symlink())
            before = input_file.read_bytes()
            with self.assertRaisesRegex(ValueError, "overlaps an input"):
                analyze_mulliken_output(
                    state, str(directory / "bandmlk{:04d}.out"), 1001, snippet,
                    output_file=input_file, force=True,
                )
            self.assertEqual(input_file.read_bytes(), before)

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

    def test_shared_mulliken_parser_handles_multiple_k_points_and_rejects_bad_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bandmlk1001.out"
            first = {2: {1: (1, [1, 0])}, 3: {1: (1, [0, 1])}}
            second = {2: {1: (1, [0, 1])}, 3: {1: (1, [1, 0])}}
            write_mulliken(path, (1, 0, 0), first)
            contents = path.read_text()
            write_mulliken(path, (-0.5, 0, 0), second)
            contents += path.read_text()
            points = np.array([[0, 0, 0], [0.5, 0, 0]])
            path.write_text(contents)
            result = _read_mulliken([path], points, (2, 3))
            np.testing.assert_array_equal(
                result["mulliken_populations"][:, :, 0], [[[1, 1, 0], [1, 0, 1]], [[1, 0, 1], [1, 1, 0]]],
            )
            for old, new, message in (
                ("State 2\n", "State 7\n", "Inconsistent Mulliken row"),
                ("1.00000000 1.00000000 0.00000000", "nan 1.00000000 0.00000000", "Nonfinite"),
                ("1.00000000 0.00000000 1.00000000", "1.00000000 1.00000000", "orbital columns"),
            ):
                with self.subTest(invalid=message):
                    path.write_text(contents.replace(old, new, 1))
                    with self.assertRaisesRegex(ValueError, message):
                        _read_mulliken([path], points, (2, 3))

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
