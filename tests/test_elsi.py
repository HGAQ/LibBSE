import struct
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from exciview.data import Exciton
from exciview.io.elsi import (
    read_elsi_dimension, read_elsi_state, read_elsi_state_dense, read_elsi_state_norms,
)


def write_elsi(path, columns, *, endian="<", complex_values=True, version=170915):
    n_basis = len(columns)
    pointers = []
    rows = []
    values = []
    for column in columns:
        pointers.append(len(rows) + 1)
        for row, value in column:
            rows.append(row + 1)
            values.append(value)

    header = [version, -910910, int(complex_values), n_basis, 2, len(rows)] + [0] * 10
    data = struct.pack(f"{endian}16q", *header)
    data += struct.pack(f"{endian}{n_basis}q", *pointers)
    if rows:
        data += struct.pack(f"{endian}{len(rows)}i", *rows)
        if complex_values:
            pairs = [part for value in values for part in (value.real, value.imag)]
            data += struct.pack(f"{endian}{len(pairs)}d", *pairs)
        else:
            data += struct.pack(f"{endian}{len(values)}d", *values)
    path.write_bytes(data)


class ElsiReaderTests(unittest.TestCase):
    def test_state_index_requires_an_integer_other_than_bool(self):
        for index in (True, False, 0.0):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "index must be an integer"):
                read_elsi_state_dense("unused.csc", index)

    def test_reads_real_and_complex_files_in_both_byte_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for endian in ("<", ">"):
                with self.subTest(endian=endian):
                    path = directory / f"complex-{ord(endian)}.csc"
                    write_elsi(path, [[(0, 1 + 0j)], [(1, 0 + 1j)], [(2, -1 + 0j)]], endian=endian)
                    self.assertEqual(read_elsi_state_dense(path, 1).tolist(), [0j, 1j, 0j])
                    self.assertEqual(read_elsi_state_norms(path).tolist(), [1.0, 1.0, 1.0])

                    path = directory / f"real-{ord(endian)}.csc"
                    write_elsi(path, [[(0, 1.0)], [], [(2, -1.0)]], endian=endian, complex_values=False)
                    self.assertEqual(read_elsi_state_dense(path, 2).tolist(), [0.0, 0.0, -1.0])
                    self.assertEqual(read_elsi_state_dense(path, 1).tolist(), [0.0] * 3)
                    self.assertEqual(read_elsi_dimension(path), 3)
                    self.assertEqual(read_elsi_state_norms(path).tolist(), [1.0, 0.0, 1.0])

    def test_sparse_api_or_clear_optional_dependency_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.csc"
            write_elsi(path, [[(0, 1j)], []], endian=">")
            if find_spec("scipy") is None:
                with self.assertRaisesRegex(ImportError, r"exciview\[scipy\]"):
                    read_elsi_state(path, 0)
            else:
                from scipy.sparse import csc_matrix

                for index in range(2):
                    state = read_elsi_state(path, index)
                    self.assertIsInstance(state, csc_matrix)
                    self.assertEqual(state.shape, (2, 1))
                    self.assertEqual(state.toarray().ravel().tolist(),
                                     read_elsi_state_dense(path, index).tolist())

    def test_rejects_bad_header_size_and_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.csc"
            write_elsi(path, [[(0, 1.0)]], complex_values=False)
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                read_elsi_state_dense(path, 1)

            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "file size"):
                read_elsi_state_dense(path, 0)

            path.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "header"):
                read_elsi_state_dense(path, 0)

    def test_rejects_unknown_version_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-version.csc"
            write_elsi(path, [[(0, 1.0)]], complex_values=False, version=1)
            with self.assertRaisesRegex(ValueError, "header"):
                read_elsi_state_dense(path, 0)

            path = Path(directory) / "duplicate.csc"
            write_elsi(path, [[(0, 0.5), (0, 0.5)], []], complex_values=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_elsi_state_dense(path, 0)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_elsi_state_norms(path)

    def test_exciton_rejects_non_unit_norm(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-normalized.csc"
            write_elsi(path, [[(0, 0.5)], []], complex_values=False)
            with self.assertRaisesRegex(ValueError, "normalization"):
                Exciton(0, 2, 1, 1, (2, 1, 1)).load_from_aims(path)


if __name__ == "__main__":
    unittest.main()
